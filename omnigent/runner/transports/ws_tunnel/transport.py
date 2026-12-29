"""Server-side ``WSTunnelTransport`` — httpx transport that tunnels
HTTP through a runner's WebSocket (Phase 4).

Per ``designs/RUNNER.md`` §3 "Sketch of the adapters", this is an
``httpx.AsyncBaseTransport`` subclass. Every existing call site
that uses ``httpx.AsyncClient`` keeps working unchanged — only the
transport object handed to the client differs.

Wire flow per request:
1. Allocate a fresh ``req_id`` (uuid4 hex).
2. Open reassembly state in the registry.
3. Send a :class:`RequestFrame` over the runner's WebSocket.
4. Await the :class:`ResponseHeadFrame` for status + headers.
5. Stream :class:`ResponseBodyFrame` chunks until
   :class:`ResponseEndFrame` or session abort.
6. Close the request in the registry.

If the runner is offline (no session in registry) → raise
``httpx.ConnectError``. If the tunnel closes mid-request → the
abort propagates as a ``ConnectionError`` from the body iterator.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import uuid
from collections.abc import AsyncIterator

import httpx

from omnigent.runner.transports.ws_tunnel.frames import (
    RequestCancelFrame,
    RequestFrame,
    ResponseBodyFrame,
    decode_body,
    encode_body,
    encode_frame,
)
from omnigent.runner.transports.ws_tunnel.registry import (
    RequestState,
    RunnerSession,
    TunnelRegistry,
)

# A session event sent to the runner: a user message, approval, or other input
# that can start work there.
_SESSION_EVENTS_PATH = re.compile(r"^/v1/sessions/[^/]+/events$")
# Bound best-effort RequestCancelFrame sends so a wedged tunnel cannot hang
# timeout or cancellation cleanup.
_CANCEL_SEND_TIMEOUT_S = 1.0
# Attribute set to True on exceptions proven to fail before the frame was
# enqueued onto the runner WebSocket (consumed by _forward_event_to_runner).
REQUEST_NOT_SENT_ATTR = "request_not_sent"


def _timeout_value(request: httpx.Request, key: str) -> float | None:
    """Return one httpx timeout component from request.extensions if numeric."""
    timeout = request.extensions.get("timeout")
    if isinstance(timeout, dict):
        value = timeout.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


async def _best_effort_send_cancel(
    registry: TunnelRegistry,
    session: RunnerSession,
    req_id: str,
    reason: str,
) -> None:
    """Send a bounded RequestCancelFrame without masking caller errors or cancellation."""
    with contextlib.suppress(Exception):
        await asyncio.wait_for(
            registry.send_text(
                session,
                encode_frame(RequestCancelFrame(id=req_id, reason=reason)),
            ),
            timeout=_CANCEL_SEND_TIMEOUT_S,
        )


class _TunneledByteStream(httpx.AsyncByteStream):
    """Adapts the registry's body queue into an ``httpx.AsyncByteStream``."""

    def __init__(
        self,
        registry: TunnelRegistry,
        runner_id: str,
        req_id: str,
        state: RequestState,
        *,
        read_timeout: float | None = None,
        request: httpx.Request | None = None,
    ) -> None:
        self._registry = registry
        self._runner_id = runner_id
        self._req_id = req_id
        self._state = state
        self._read_timeout = read_timeout
        self._request = request

    async def __aiter__(self) -> AsyncIterator[bytes]:
        state = self._state
        timed_out = False
        try:
            while True:
                if self._read_timeout is not None:
                    try:
                        item = await asyncio.wait_for(
                            state.body_queue.get(),
                            timeout=self._read_timeout,
                        )
                    except TimeoutError as exc:
                        timed_out = True
                        raise httpx.ReadTimeout(
                            f"timed out waiting for response body from runner {self._runner_id!r}",
                            request=self._request,
                        ) from exc
                else:
                    item = await state.body_queue.get()
                if state.aborted_with is not None:
                    raise state.aborted_with
                if item is None:
                    # Sentinel: end-event signalled, no more chunks.
                    break
                # Mypy/runtime: item must be a ResponseBodyFrame here.
                if isinstance(item, ResponseBodyFrame):
                    yield decode_body(item.body, item.encoding)
        finally:
            still_open = self._registry.request_is_open(state.session, self._req_id)
            self._registry.close_request(
                self._runner_id,
                self._req_id,
                session=state.session,
            )
            if timed_out and still_open:
                await _best_effort_send_cancel(
                    self._registry,
                    state.session,
                    self._req_id,
                    "timeout",
                )

    async def aclose(self) -> None:
        # Close the request from the caller side — typically called
        # when the consumer's ``async with`` exits early (e.g. SSE
        # client disconnect). The transport translates this into a
        # request.cancel frame so the runner aborts.
        state = self._state
        still_open = self._registry.request_is_open(state.session, self._req_id)
        try:
            self._registry.close_request(
                self._runner_id,
                self._req_id,
                session=state.session,
            )
            if still_open:
                await _best_effort_send_cancel(
                    self._registry,
                    state.session,
                    self._req_id,
                    "client_disconnected",
                )
        finally:
            self._registry.close_request(
                self._runner_id,
                self._req_id,
                session=state.session,
            )


class WSTunnelTransport(httpx.AsyncBaseTransport):
    """httpx transport that tunnels each request through a runner WebSocket.

    Construct one transport per (registry, runner_id) pair (or share
    one via a thin lookup that resolves runner_id per request — that's
    a higher-level routing concern, not this transport's).

    :param registry: The :class:`TunnelRegistry` that owns the runner's
        live WebSocket and reassembly state.
    :param runner_id: Which runner this transport routes to.
    """

    def __init__(self, registry: TunnelRegistry, runner_id: str) -> None:
        self._registry = registry
        self._runner_id = runner_id

    async def wait_for_runner(self, timeout_s: float) -> bool:
        """
        Wait until this transport's runner has a live tunnel or the timeout expires.

        Lets a caller that just saw the runner go offline park until it
        re-registers, instead of retrying requests on a fixed interval.

        :param timeout_s: Maximum seconds to wait, e.g. ``90.0``.
        :returns: ``True`` when the runner is registered when the wait ends.
        """
        return (
            await self._registry.wait_for_runner(self._runner_id, timeout_s=timeout_s) is not None
        )

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        session = self._registry.get(self._runner_id)
        if session is None:
            # The runner is offline. Raising ConnectError matches
            # what httpx would emit for a TCP connect failure, so
            # the call site's exception handling for "runner went
            # away" is identical to "TCP connect refused."
            raise httpx.ConnectError(f"runner {self._runner_id!r} is offline")

        req_id = uuid.uuid4().hex
        # Read the request body up front. Streaming request bodies
        # would need a multi-frame send; v1 sends the whole body in
        # the request frame because all our request bodies are
        # tiny JSON.
        body = await request.aread() if request.content else b""
        content_type = request.headers.get("content-type", "application/json")
        body_str, encoding = encode_body(body, content_type) if body else (None, "utf-8")

        try:
            state = self._registry.open_request(
                self._runner_id,
                req_id,
                generation=request.extensions.get("runner_tunnel_generation"),
            )
        except KeyError as exc:
            raise httpx.ConnectError(f"runner {self._runner_id!r} is offline") from exc
        except ConnectionError as exc:
            # Generation changed before the request was opened or enqueued.
            with contextlib.suppress(AttributeError, TypeError):
                setattr(exc, REQUEST_NOT_SENT_ATTR, True)
            raise
        write_timeout = _timeout_value(request, "write")
        read_timeout = _timeout_value(request, "read")
        request_frame = encode_frame(
            RequestFrame(
                id=req_id,
                method=request.method,
                path=request.url.path,
                query_string=request.url.query.decode("utf-8"),
                headers=[[k, v] for k, v in request.headers.items()],
                body=body_str,
                encoding=encoding,
                # Best-effort hint for streaming responses;
                # not load-bearing on the runner side.
                stream=True,
            )
        )
        request_sent = False
        try:
            if write_timeout is not None:
                try:
                    await asyncio.wait_for(
                        self._registry.send_text(
                            state.session,
                            request_frame,
                            only_if_request_open=req_id,
                        ),
                        timeout=write_timeout,
                    )
                except TimeoutError as exc:
                    raise httpx.WriteTimeout(
                        f"timed out sending request to runner {self._runner_id!r}",
                        request=request,
                    ) from exc
            else:
                await self._registry.send_text(
                    state.session,
                    request_frame,
                    only_if_request_open=req_id,
                )
            request_sent = True
            if request.method == "POST" and _SESSION_EVENTS_PATH.match(request.url.path):
                self._registry.note_work_dispatched(self._runner_id)
            # Block until the response head arrives (or the tunnel aborts the request).
            if read_timeout is not None:
                try:
                    head = await asyncio.wait_for(state.head_future, timeout=read_timeout)
                except TimeoutError as exc:
                    raise httpx.ReadTimeout(
                        f"timed out waiting for response head from runner {self._runner_id!r}",
                        request=request,
                    ) from exc
            else:
                head = await state.head_future
        except BaseException as exc:
            still_open = self._registry.request_is_open(state.session, req_id)
            # Close the slot before sending cancel so late response heads are ignored
            # and any deferred owner-loop enqueue skips sending the timed-out request.
            self._registry.close_request(self._runner_id, req_id, session=state.session)
            if not request_sent and not state.request_enqueued:
                # After close_request pops req_id under the registry lock, a False
                # request_enqueued guarantees the frame was never placed on the socket.
                with contextlib.suppress(AttributeError, TypeError):
                    setattr(exc, REQUEST_NOT_SENT_ATTR, True)
            elif still_open:
                cancel_reason = (
                    "timeout"
                    if isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout))
                    else "client_disconnected"
                    if isinstance(exc, asyncio.CancelledError)
                    else None
                )
                if cancel_reason is not None:
                    await _best_effort_send_cancel(
                        self._registry,
                        state.session,
                        req_id,
                        cancel_reason,
                    )
            raise

        # Wrap the body queue as an httpx AsyncByteStream. The stream
        # owns close_request() — cleanup happens when the response
        # iterator finishes or the consumer's `async with` exits.
        stream = _TunneledByteStream(
            self._registry,
            self._runner_id,
            req_id,
            state,
            read_timeout=read_timeout,
            request=request,
        )
        return httpx.Response(
            status_code=head.status,
            headers=[(k, v) for k, v in head.headers],
            stream=stream,
            request=request,
            extensions={
                "omnigent_runner_connection": {
                    "runner_id": state.session.runner_id,
                    "runner_version": state.session.hello.runner_version,
                    "connection_id": state.session.hello.connection_id,
                    "generation": state.session.generation,
                }
            },
        )

    async def aclose(self) -> None:
        # Nothing to close — the transport doesn't own connections;
        # the registry does. Implementing this lets httpx call it
        # without exploding.
        pass
