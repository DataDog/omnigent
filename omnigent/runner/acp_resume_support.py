"""Runner-side ACP report-subscriber and resume support helpers.

Keeps bounded transport retries, pre-stream/stream opted-session client
acquisition, cancel grace waits, and ``acp_extension_session_lost`` error
projection outside ``omnigent/runner/app.py`` so fork hook diffs stay minimal.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable, Coroutine, Mapping
from typing import Any, cast

import httpx
from fastapi.responses import JSONResponse

import omnigent.acp_extensions as _acp
from omnigent.runner.app_support import _client_safe_error_detail

_logger = logging.getLogger(__name__)


async def _wait_for_recovery(
    task: asyncio.Task[Any],
    *,
    deadline: float,
    loop: asyncio.AbstractEventLoop,
    session_id: str,
) -> None:
    remaining = deadline - loop.time()
    if remaining <= 0:
        raise RuntimeError("Timed out waiting for ACP report readiness recovery")
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=remaining)
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and current.cancelling():
            raise
    except TimeoutError as exc:
        raise RuntimeError("Timed out waiting for ACP report readiness recovery") from exc
    except Exception:
        _logger.warning(
            "ACP report recovery task failed before readiness; retrying initialization",
            exc_info=True,
            extra={"session_id": session_id},
        )


class RunnerAcpReportSupport:
    """Bounded ACP report-subscriber and opted-session pre-stream/stream coordinator."""

    def __init__(
        self,
        core: tuple[Any, type[BaseException], Any],
        tracking: tuple[
            dict[str, Any], dict[str, Any], Callable[[str, Mapping[str, object]], None]
        ],
        session_state: tuple[
            dict[str, Any], dict[str, dict[str, Any]], Callable[..., None], set[str]
        ],
        wait_seconds: Callable[[], float],
        *,
        turn_live_model_switch: dict[str, tuple[str | None, httpx.AsyncClient]] | None = None,
    ) -> None:
        self._ensure_once, self._recovery_pending_cls, self._process_manager = core
        self._recovery_tasks, self._readiness_barriers, self._publish_event = tracking
        (
            self._subscribers,
            self._acp_cfg,
            self._on_proxy_stream_end,
            self._desynced_sessions,
        ) = session_state
        self._turn_live_model_switch = turn_live_model_switch
        self._wait_seconds = wait_seconds
        self._verified_handoffs: dict[tuple[int, str], int] = {}
        self._broken_report_channels: set[str] = set()

    def mark_report_channel_broken(self, session_id: str) -> None:
        """Record that *session_id* hit a broken report channel and must not idle out."""
        self._broken_report_channels.add(session_id)

    def clear_report_channel_broken(self, session_id: str) -> None:
        """Clear broken-report-channel idle protection once recovered or deleted."""
        self._broken_report_channels.discard(session_id)

    def has_broken_report_channel(self) -> bool:
        """Return True if any session currently has an unresolved broken report channel."""
        return bool(self._broken_report_channels)

    def _record_verified_handoff(self, session_id: str, client: Any) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._verified_handoffs[(id(task), session_id)] = id(client)

    def _pop_verified_handoff(self, session_id: str, client: Any) -> bool:
        task = asyncio.current_task()
        if task is None:
            return False
        key = (id(task), session_id)
        if self._verified_handoffs.get(key) == id(client):
            self._verified_handoffs.pop(key, None)
            return True
        return False

    async def _ensure_subscriber_impl(
        self,
        session_id: str,
        harness_client: httpx.AsyncClient,
        spawn_env: Mapping[str, str],
        harness_name: str,
        *,
        expected_generation: str | None = None,
        deadline: float | None = None,
    ) -> httpx.AsyncClient:
        process_manager = self._process_manager
        if process_manager is None:
            return harness_client
        loop = asyncio.get_running_loop()
        if deadline is None:
            deadline = loop.time() + self._wait_seconds()
        opted = _acp._is_opted_acp_harness(self._acp_cfg, session_id, {}, harness_name)
        retry = (
            _acp.SubscriberRetry(process_manager, session_id, harness_name, spawn_env, deadline)
            if opted
            else None
        )

        async def _reacquire() -> httpx.AsyncClient:
            if retry is not None:
                return await retry.get_client()
            return await process_manager.get_client(session_id, harness_name, env=dict(spawn_env))

        while True:
            if loop.time() >= deadline:
                raise RuntimeError("Timed out waiting for ACP report subscriber readiness")
            generation_before = process_manager.get_session_report_subscriber_generation(
                session_id
            )
            if expected_generation is not None and generation_before != expected_generation:
                raise RuntimeError(
                    "ACP report recovery lost ownership of the replacement generation"
                )

            recovery = self._recovery_tasks.get(session_id)
            current_task = asyncio.current_task()
            barrier = self._readiness_barriers.get(session_id)
            if barrier is not None and barrier is not current_task and not barrier.done():
                await _wait_for_recovery(
                    barrier, deadline=deadline, loop=loop, session_id=session_id
                )
                continue
            if recovery is not None and recovery[1] is not current_task and not recovery[1].done():
                await _wait_for_recovery(
                    recovery[1], deadline=deadline, loop=loop, session_id=session_id
                )
                continue

            try:
                coro = self._ensure_once(
                    session_id,
                    harness_client,
                    spawn_env,
                    harness_name,
                    expected_generation=expected_generation,
                )
                result = await retry.run(coro) if retry is not None else await coro
            except self._recovery_pending_cls as pending:
                pending_any: Any = pending
                await _wait_for_recovery(
                    pending_any.task, deadline=deadline, loop=loop, session_id=session_id
                )
                continue
            except _acp.transient_client_errors() as exc:
                if retry is None:
                    raise
                harness_client = await retry.retry(
                    exc, generation_before, expected_generation, harness_client
                )
                continue
            except RuntimeError:
                generation_after = process_manager.get_session_report_subscriber_generation(
                    session_id
                )
                if expected_generation is not None:
                    raise
                if generation_after != generation_before:
                    harness_client = await _reacquire()
                    continue
                raise

            generation_after = process_manager.get_session_report_subscriber_generation(session_id)
            if expected_generation is not None and generation_after != expected_generation:
                raise RuntimeError(
                    "ACP report recovery lost ownership of the replacement generation"
                )
            if generation_after is None:
                self.clear_report_channel_broken(session_id)
                return result
            reporter = self._subscribers.get(session_id)
            if (
                reporter is not None
                and reporter.generation == generation_after
                and reporter.is_ready
            ):
                if getattr(reporter, "report_channel_broken", False):
                    self.mark_report_channel_broken(session_id)
                    raise RuntimeError("ACP session-report channel is broken")
                self.clear_report_channel_broken(session_id)
                return result
            if expected_generation is None and generation_after != generation_before:
                harness_client = await _reacquire()
                continue
            raise RuntimeError("ACP report subscriber did not become capability-ready")

    async def ensure_subscriber(
        self,
        session_id: str,
        harness_client: httpx.AsyncClient,
        spawn_env: Mapping[str, str],
        harness_name: str,
        *,
        expected_generation: str | None = None,
    ) -> httpx.AsyncClient:
        reporter = self._subscribers.get(session_id)
        if (
            expected_generation is None
            and not (reporter is not None and getattr(reporter, "report_channel_broken", False))
            and self._pop_verified_handoff(session_id, harness_client)
        ):
            return harness_client
        return await self._ensure_subscriber_impl(
            session_id,
            harness_client,
            spawn_env,
            harness_name,
            expected_generation=expected_generation,
        )

    async def wrap_init_task(self, coro: Coroutine[Any, Any, JSONResponse]) -> JSONResponse:
        """Convert opted-ACP InitSessionLostError inside shared init tasks into HTTP 503."""
        try:
            return await coro
        except _acp.InitSessionLostError as exc:
            return JSONResponse(status_code=503, content=exc.payload)

    async def init_client(
        self,
        session_id: str,
        harness_name: str,
        *,
        env: Any = None,
    ) -> httpx.AsyncClient:
        """Acquire session-init harness client with bounded opted ACP startup retry."""
        manager = self._process_manager
        if manager is None:
            raise RuntimeError("Harness process manager is not configured")
        if not _acp._is_opted_acp_harness(self._acp_cfg, session_id, {}, harness_name):
            return await manager.get_client(session_id, harness_name, env=env)
        client, err = await self._prestream_raw(manager, session_id, harness_name, env, {})
        if err is not None:
            raise _acp.InitSessionLostError(err)
        return client

    async def prestream(
        self,
        manager: Any,
        conv_id: str,
        harness_name: str,
        spawn_env: Any,
        body: Mapping[str, Any],
    ) -> httpx.AsyncClient | JSONResponse:
        """Acquire pre-stream client, or return a 503 JSONResponse on opted-ACP failure."""
        client, err = await self._prestream_raw(manager, conv_id, harness_name, spawn_env, body)
        if err is not None:
            return JSONResponse(status_code=503, content=err)
        return client

    async def _prestream_raw(
        self,
        manager: Any,
        conv_id: str,
        harness_name: str,
        spawn_env: Any,
        body: Mapping[str, Any],
    ) -> tuple[httpx.AsyncClient, dict[str, str] | None]:
        """Acquire pre-stream client and (for opted ACP) verify report-subscriber readiness."""
        if harness_name == "acp" or harness_name.startswith("acp:"):
            set_acp_opted = getattr(manager, "set_acp_opted_session", None)
            if set_acp_opted is not None:
                await set_acp_opted(
                    conv_id,
                    bool(
                        body.get("_omnigent_acp_extensions")
                        or self._acp_cfg.get(conv_id, {}).get("_omnigent_acp_extensions")
                    ),
                )
        if not _acp._is_opted_acp_harness(self._acp_cfg, conv_id, body, harness_name):
            return await manager.get_client(conv_id, harness_name, env=spawn_env), None

        deadline, client, err = await _acp.acquire_prestream_client(
            manager,
            conv_id,
            harness_name,
            spawn_env,
            self._acp_cfg,
            body,
            _client_safe_error_detail,
            self._wait_seconds(),
        )
        if err is not None:
            return cast(httpx.AsyncClient, None), err
        env_map: Mapping[str, str] = spawn_env if isinstance(spawn_env, Mapping) else {}
        try:
            ready_client = await _acp.bound_subscriber(
                deadline,
                self._ensure_subscriber_impl(
                    conv_id, client, env_map, harness_name, deadline=deadline
                ),
            )
        except (httpx.HTTPError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
            self.mark_report_channel_broken(conv_id)
            _logger.error(
                "ACP session-report channel is unavailable for %s",
                conv_id,
                exc_info=True,
                extra={"session_id": conv_id},
            )
            return (
                cast(httpx.AsyncClient, None),
                _acp.runner_report_unavailable_payload(
                    self._acp_cfg,
                    conv_id,
                    body,
                    _client_safe_error_detail(exc, context="ACP session reporting"),
                ),
            )
        self._record_verified_handoff(conv_id, ready_client)
        return ready_client, None

    async def stream(
        self,
        manager: Any,
        conv_id: str,
        harness_name: str,
        spawn_env: Any,
        body: Mapping[str, Any],
    ) -> httpx.AsyncClient | bytes:
        """Reacquire client + report subscriber inside a live proxy stream."""
        if not _acp._is_opted_acp_harness(self._acp_cfg, conv_id, body, harness_name):
            return await manager.get_client(conv_id, harness_name, env=spawn_env)

        stream_client, err = await _acp.ensure_stream_report_subscriber(
            manager,
            self._ensure_subscriber_impl,
            conv_id,
            harness_name,
            spawn_env,
            self._acp_cfg,
            body,
            _client_safe_error_detail,
            readiness_timeout=self._wait_seconds(),
        )
        if err is not None:
            self.mark_report_channel_broken(conv_id)
            from omnigent.runner.app import (
                _input_identity,
                _response_failed_event,
                _response_failed_payload,
            )

            input_identity = _input_identity(body)
            self._publish_event(
                conv_id, _response_failed_payload(err, input_identity=input_identity)
            )
            self._on_proxy_stream_end(conv_id, error=err)
            return _response_failed_event(err, input_identity=input_identity)
        self._record_verified_handoff(conv_id, stream_client)
        return stream_client

    def settle_model(self, conv_id: str, succeeded: bool) -> None:
        """Settle any in-flight live model switch tracking when a turn ends."""
        if self._turn_live_model_switch is None:
            return
        live_switch = self._turn_live_model_switch.pop(conv_id, None)
        settle = getattr(self._process_manager, "settle_live_model_switch", None)
        if settle is not None and live_switch is not None:
            target_model, turn_client = live_switch
            settle(conv_id, succeeded=succeeded, target_model=target_model, client=turn_client)

    def needs_cancel_drain(
        self,
        conv_id: str,
        session_harness_name: Callable[[str], str | None],
    ) -> bool:
        """Return True when an opted, non-desynced ACP session should drain on cancel."""
        is_opted = bool((self._acp_cfg.get(conv_id) or {}).get("_omnigent_acp_extensions"))
        if not is_opted or conv_id in self._desynced_sessions:
            return False
        harness = session_harness_name(conv_id)
        return isinstance(harness, str) and (harness == "acp" or harness.startswith("acp:"))

    async def bounded_forward(
        self,
        coro: Coroutine[Any, Any, bool],
        *,
        deadline: float,
        background_tasks: set[asyncio.Task[Any]],
        conv_id: str,
    ) -> bool:
        """Run a single bounded interrupt-forward coroutine within *deadline*."""
        loop = asyncio.get_running_loop()

        def _finish(task: asyncio.Task[bool]) -> None:
            background_tasks.discard(task)
            if not task.cancelled():
                with contextlib.suppress(Exception):
                    task.exception()

        forward_task = asyncio.create_task(coro)
        forward_task.add_done_callback(_finish)
        background_tasks.add(forward_task)
        done, _ = await asyncio.wait({forward_task}, timeout=max(0.0, deadline - loop.time()))
        if (
            forward_task in done
            and not forward_task.cancelled()
            and forward_task.exception() is None
        ):
            return forward_task.result()
        if forward_task not in done:
            forward_task.cancel()
            _logger.warning(
                "Timed out forwarding interrupt to harness for %s",
                conv_id,
                extra={"session_id": conv_id},
            )
        return False

    async def resolve_turn_start_404(
        self,
        *,
        forwarded: bool,
        had_live: bool,
        target: asyncio.Task[Any],
        turn_active: Callable[[], bool],
        became_live: Callable[[], bool],
        retry_forward: Callable[[], Coroutine[Any, Any, bool]],
        deadline: float,
        background_tasks: set[asyncio.Task[Any]],
        conv_id: str,
    ) -> bool:
        """Re-forward once if a turn-start 404 raced with startup; else cancel synchronously."""
        if forwarded or had_live or not turn_active():
            return forwarded
        if became_live():
            forwarded = await self.bounded_forward(
                retry_forward(),
                deadline=deadline,
                background_tasks=background_tasks,
                conv_id=conv_id,
            )
            if forwarded:
                return True
        if turn_active():
            target.cancel()
        return False

    async def shield_bind(
        self,
        server_client: Any,
        conv_id: str,
        token: str,
        generation: str,
        origin_generations: dict[str, dict[str, tuple[str, bool]]],
        settle_origin: Callable[..., Coroutine[Any, Any, bool]],
        background_tasks: set[asyncio.Task[Any]],
    ) -> Any:
        """POST /action-origins/{token}/bind without leaking a committed bind on cancel."""
        bind_task = asyncio.create_task(
            server_client.post(
                f"/v1/sessions/{conv_id}/action-origins/{token}/bind",
                json={"generation": generation},
                timeout=10.0,
            ),
            name=f"acp-action-origin-bind:{conv_id}:{token[:8]}",
        )
        background_tasks.add(bind_task)

        def _forget_bind(task: asyncio.Task[Any]) -> None:
            background_tasks.discard(task)
            if not task.cancelled():
                with contextlib.suppress(Exception):
                    task.exception()

        bind_task.add_done_callback(_forget_bind)
        try:
            return await asyncio.shield(bind_task)
        except asyncio.CancelledError:
            cleanup = asyncio.create_task(
                self._cleanup_cancelled_bind(
                    bind_task,
                    server_client=server_client,
                    conv_id=conv_id,
                    token=token,
                    generation=generation,
                    origin_generations=origin_generations,
                    settle_origin=settle_origin,
                ),
                name=f"acp-action-origin-bind-cleanup:{conv_id}:{token[:8]}",
            )
            background_tasks.add(cleanup)
            cleanup.add_done_callback(background_tasks.discard)
            raise

    async def _cleanup_cancelled_bind(
        self,
        bind_task: asyncio.Task[Any],
        *,
        server_client: Any,
        conv_id: str,
        token: str,
        generation: str,
        origin_generations: dict[str, dict[str, tuple[str, bool]]],
        settle_origin: Callable[..., Coroutine[Any, Any, bool]],
    ) -> None:
        """Settle or discard an in-flight /bind whose owning turn was cancelled."""
        bound = False
        bind_failed = False
        try:
            resp = await bind_task
            resp.raise_for_status()
            payload = resp.json()
            bound = isinstance(payload, dict) and payload.get("bound") is True
        except asyncio.CancelledError:
            return
        except Exception:
            bind_failed = True
            _logger.warning(
                "Cancelled ACP action-origin bind did not return a confirmed response",
                exc_info=True,
                extra={"session_id": conv_id},
            )
        # Retain the origin as finished until /settle or /discard confirms cleanup
        # so transient server errors (e.g. 503) cannot strand a committed bind.
        origin_generations.setdefault(conv_id, {})[token] = (generation, True)

        def _forget_local_origin() -> None:
            states = origin_generations.get(conv_id)
            if states is not None and states.get(token, (None, False))[0] == generation:
                states.pop(token, None)
                if not states:
                    origin_generations.pop(conv_id, None)

        delay = 0.0
        known_bound = bound
        while True:
            states = origin_generations.get(conv_id)
            if states is None or states.get(token, (None, False))[0] != generation:
                return
            if delay > 0.0:
                await asyncio.sleep(delay)
                states = origin_generations.get(conv_id)
                if states is None or states.get(token, (None, False))[0] != generation:
                    return
            delay = 0.2 if delay == 0.0 else min(delay * 2.0, 30.0)
            if known_bound:
                if await settle_origin(conv_id, token, generation, handlers_drained=True):
                    return
                continue
            try:
                discard_resp = await server_client.post(
                    f"/v1/sessions/{conv_id}/action-origins/{token}/discard",
                    json={},
                    timeout=10.0,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                _logger.warning(
                    "ACP action-origin discard after cancelled bind failed; retrying",
                    exc_info=True,
                    extra={"session_id": conv_id},
                )
                continue
            status_code = getattr(discard_resp, "status_code", 200)
            if status_code == 403 and bind_failed:
                # Server committed /bind before transport dropped; switch to /settle.
                known_bound = True
                if await settle_origin(conv_id, token, generation, handlers_drained=True):
                    return
                continue
            if 200 <= status_code < 300 or status_code == 404:
                _forget_local_origin()
                return
            if status_code >= 500 or status_code in (409, 429):
                _logger.warning(
                    "Retryable HTTP %s discarding cancelled ACP action-origin bind; retrying",
                    status_code,
                    extra={"session_id": conv_id},
                )
                continue
            _logger.warning(
                "Non-retryable HTTP %s discarding cancelled ACP action-origin bind",
                status_code,
                extra={"session_id": conv_id},
            )
            _forget_local_origin()
            return

    async def grace(
        self,
        target: asyncio.Task[Any],
        conv_id: str,
        session_harness_name: Callable[[str], str | None],
    ) -> None:
        """Wait briefly for an opted ACP turn task to unwind after session/cancel."""
        await _acp.await_cancel_grace(
            target,
            self._acp_cfg,
            conv_id,
            session_harness_name(conv_id),
            desynced=conv_id in self._desynced_sessions,
        )


def make_child_lease_callback(
    process_manager: Any,
) -> Callable[..., Coroutine[Any, Any, bool]]:
    """Build a child-lease callback supporting atomic can_clear gating."""
    from omnigent.runner.acp_session_reports import _accepts_can_clear

    clear_fn = getattr(process_manager, "clear_background_activity", None)
    supports_can_clear = _accepts_can_clear(clear_fn)

    async def _set_child_lease(
        session_id: str,
        child_key: str,
        running: bool,
        *,
        can_clear: Callable[[], bool] | None = None,
    ) -> bool:
        if process_manager is None:
            return True
        if running:
            registered = await process_manager.register_background_activity(session_id, child_key)
            if registered is False:
                raise RuntimeError("parent harness is no longer available for ACP child reporting")
            return True
        if can_clear is None:
            result = await process_manager.clear_background_activity(session_id, child_key)
            return result is not False
        if supports_can_clear:
            result = await process_manager.clear_background_activity(
                session_id, child_key, can_clear=can_clear
            )
            return result is not False
        if not can_clear():
            return False
        result = await process_manager.clear_background_activity(session_id, child_key)
        return result is not False

    return _set_child_lease
