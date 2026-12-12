"""Integration tests for mid-message restart recovery across runner and server relay."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from types import TracebackType
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from omnigent.entities import MessageData
from omnigent.runner.app import create_runner_app
from omnigent.runtime import inflight_text, session_stream
from omnigent.stores.conversation_store.sqlalchemy_store import (
    SqlAlchemyConversationStore,
)
from tests.runner.test_acp_elicitation_ledger import (
    _extract_publish_event,
    _find_stream_endpoint,
)
from tests.server.helpers import start_session_stream_collector

_TASK_TIMEOUT_S = 10.0


class _MinimalServerClient:
    """Minimal stub answering runner HTTP calls without network."""

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        del kwargs
        return httpx.Response(200, json={"data": []}, request=httpx.Request("GET", url))

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        del kwargs
        return httpx.Response(202, request=httpx.Request("POST", url))


def _parse_sse_chunk(chunk: bytes) -> dict[str, Any] | None:
    text = chunk.decode("utf-8").strip()
    if not text.startswith("data: "):
        return None
    payload = text[len("data: ") :]
    if payload == "[DONE]":
        return None
    return json.loads(payload)


class _RunnerEndpointStreamContext:
    """Async context manager streaming live SSE chunks from a real runner app endpoint."""

    def __init__(
        self,
        endpoint: Any,
        session_id: str,
        params: dict[str, list[str]],
        *,
        drop_after_frames: int | None = None,
        on_frame: Any | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._session_id = session_id
        self._params = params
        self._drop_after_frames = drop_after_frames
        self._on_frame = on_frame
        self._iterator: AsyncIterator[bytes] | None = None

    async def __aenter__(self) -> _RunnerEndpointStreamContext:
        kwargs: dict[str, Any] = {}
        if "accepts_inferred_status" in self._params:
            kwargs["accepts_inferred_status"] = (
                self._params["accepts_inferred_status"][-1].lower() == "true"
            )
        if "accepts_relay_sync" in self._params:
            kwargs["accepts_relay_sync"] = self._params["accepts_relay_sync"][-1].lower() == "true"
        try:
            response = await self._endpoint(self._session_id, **kwargs)
        except TypeError:
            kwargs.pop("accepts_relay_sync", None)
            response = await self._endpoint(self._session_id, **kwargs)
        self._iterator = response.body_iterator
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc, traceback
        if self._iterator is not None:
            aclose = getattr(self._iterator, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(Exception):
                    await aclose()

    def raise_for_status(self) -> None:
        """Real endpoint returns 200 StreamingResponse."""

    async def aiter_text(self) -> AsyncIterator[str]:
        assert self._iterator is not None
        delivered = 0
        async for chunk in self._iterator:
            text = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
            if self._on_frame is not None:
                self._on_frame(text)
            yield text
            if '"session.heartbeat"' not in text and "[DONE]" not in text:
                delivered += 1
                if self._drop_after_frames is not None and delivered >= self._drop_after_frames:
                    raise ConnectionError("simulated runner transport drop")


class _LiveRunnerClient:
    """Minimal httpx-compatible client wired directly to a real runner app stream endpoint."""

    def __init__(self, app: Any, *, drop_on_attempts: dict[int, int] | None = None) -> None:
        self._endpoint = _find_stream_endpoint(app)
        self._drop_on_attempts = drop_on_attempts or {}
        self.attempt = 0
        self.requested_urls: list[str] = []
        self.raw_frames_by_attempt: list[list[str]] = []

    def stream(
        self,
        method: str,
        url: str,
        *,
        timeout: Any = None,
    ) -> _RunnerEndpointStreamContext:
        del timeout
        assert method == "GET"
        self.attempt += 1
        self.requested_urls.append(url)
        parsed = urlsplit(url)
        parts = [part for part in parsed.path.split("/") if part]
        session_id = parts[2]
        frames: list[str] = []
        self.raw_frames_by_attempt.append(frames)
        return _RunnerEndpointStreamContext(
            self._endpoint,
            session_id,
            parse_qs(parsed.query),
            drop_after_frames=self._drop_on_attempts.get(self.attempt),
            on_frame=frames.append,
        )


class _ScriptedReconnectRunnerClient:
    """Old-runner stand-in that never emits session.relay_sync across reconnects."""

    def __init__(self, attempts: list[tuple[list[dict[str, Any]], bool]]) -> None:
        self._attempts = attempts
        self.requested_urls: list[str] = []
        self._idx = 0

    def stream(self, method: str, url: str, *, timeout: Any = None) -> Any:
        del timeout
        assert method == "GET"
        self.requested_urls.append(url)
        events, drop = self._attempts[self._idx]
        self._idx += 1

        class _Ctx:
            async def __aenter__(self) -> _Ctx:
                return self

            async def __aexit__(self, *args: Any) -> None:
                del args

            def raise_for_status(self) -> None:
                pass

            async def aiter_text(self) -> AsyncIterator[str]:
                yield 'data: {"type": "session.heartbeat"}\n\n'
                for ev in events:
                    yield f"data: {json.dumps(ev)}\n\n"
                if drop:
                    raise ConnectionError("old runner transport drop")
                yield "data: [DONE]\n\n"

        return _Ctx()


def _wipe_server_memory(session_id: str) -> None:
    """Simulate a full Omnigent server process restart (all RAM state lost, DB intact)."""
    from omnigent.server.routes import sessions as sessions_module
    from omnigent.server.routes._sessions import common as sessions_common

    inflight_text.reset_for_tests()
    session_stream.close(session_id)
    sessions_module._runner_relay_tasks.clear()
    sessions_module._session_status_cache.pop(session_id, None)
    sessions_module._session_active_response_cache.pop(session_id, None)
    sessions_common._llm_response_denied_turns.pop(session_id, None)
    sessions_module._interrupt_fenced_sessions.discard(session_id)


async def _collect_until(
    collector: Any, predicate: Any, *, timeout: float = _TASK_TIMEOUT_S
) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate(seen):
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise TimeoutError(f"predicate not met; seen={seen!r}")
        seen.append(await collector.next_event(timeout=remaining))
    return seen


def _drain_collector(collector: Any) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    while not collector.queue.empty():
        items.append(collector.queue.get_nowait())
    return items


def _message_text(item: Any) -> str:
    assert isinstance(item.data, MessageData)
    return "".join(
        block["text"]
        for block in item.data.content
        if isinstance(block, dict) and block.get("type") == "output_text"
    )


async def _wait_for(predicate: Any, *, timeout: float = _TASK_TIMEOUT_S) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise TimeoutError("condition not met before timeout")
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_mid_message_server_restart_preserves_full_text_and_ids(db_uri: str) -> None:
    """Mid-message server restart merges pre/post-restart text and keeps original ids."""
    from omnigent.server.routes._sessions.orchestration import _relay_runner_stream_once

    store = SqlAlchemyConversationStore(db_uri)
    conv = store.create_conversation()
    session_id = conv.id
    runner_app = create_runner_app(
        process_manager=None,  # type: ignore[arg-type]
        server_client=_MinimalServerClient(),  # type: ignore[arg-type]
    )
    publish_event = _extract_publish_event(runner_app)
    runner_queue = runner_app.state.session_event_queues.setdefault(session_id, asyncio.Queue())
    acp_meta_a = {"com.example/ext": {"v": 1, "segment": "a"}}
    acp_meta_b = {"com.example/ext": {"v": 1, "segment": "b"}}

    try:
        # Pass 1 (before server restart): start turn and stream A01-A02.
        client1 = _LiveRunnerClient(runner_app)
        ready1 = asyncio.Event()
        collector1 = await start_session_stream_collector(session_id)
        relay1 = asyncio.create_task(
            _relay_runner_stream_once(session_id, client1, store, ready1)  # type: ignore[arg-type]
        )
        await asyncio.wait_for(ready1.wait(), timeout=_TASK_TIMEOUT_S)

        publish_event(session_id, {"type": "session.status", "status": "running"})
        publish_event(
            session_id,
            {
                "type": "response.in_progress",
                "response": {
                    "id": "resp_005f_real",
                    "model": "agent-alpha",
                    "status": "in_progress",
                },
            },
        )
        publish_event(
            session_id,
            {
                "type": "response.output_text.delta",
                "delta": "A01-alpha ",
                "message_id": "msg_6bcb1606",
                "acp_meta": acp_meta_a,
            },
        )
        publish_event(
            session_id,
            {
                "type": "response.output_text.delta",
                "delta": "A02-beta ",
                "message_id": "msg_6bcb1606",
            },
        )

        # Wait until Server 1 has received A02 and the runner queue has drained.
        await _collect_until(
            collector1,
            lambda evs: any(
                ev.get("type") == "response.output_text.delta" and ev.get("delta") == "A02-beta "
                for ev in evs
            ),
        )
        await _wait_for(runner_queue.empty)
        await asyncio.sleep(0.02)

        # Simulate abrupt server restart: cancel relay 1 and wipe all server RAM caches.
        relay1.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await relay1
        await collector1.stop()
        _wipe_server_memory(session_id)
        assert store.list_items(session_id).data == []

        # Pass 2 (restarted server): reconnect to the live runner and stream A03..end.
        client2 = _LiveRunnerClient(runner_app)
        ready2 = asyncio.Event()
        collector2 = await start_session_stream_collector(session_id)
        relay2 = asyncio.create_task(
            _relay_runner_stream_once(session_id, client2, store, ready2)  # type: ignore[arg-type]
        )
        await asyncio.wait_for(ready2.wait(), timeout=_TASK_TIMEOUT_S)

        publish_event(
            session_id,
            {
                "type": "response.output_text.delta",
                "delta": "A03-gamma ",
                "message_id": "msg_6bcb1606",
            },
        )
        pass2_events = await _collect_until(
            collector2,
            lambda evs: any(
                ev.get("type") == "response.output_text.delta" and ev.get("delta") == "A03-gamma "
                for ev in evs
            ),
        )

        # While Message A is still streaming post-restart, inflight_text must hold
        # the full merged text under the response-scoped buffer (not native_inflight).
        snap = inflight_text.snapshot_for(session_id)
        assert [ev["type"] for ev in snap] == ["response.created", "response.output_text.delta"]
        assert snap[0]["response"]["id"] == "resp_005f_real"
        assert snap[1]["delta"] == "A01-alpha A02-beta A03-gamma "
        assert snap[1]["message_id"] == "msg_6bcb1606"
        assert snap[1]["acp_meta"] == acp_meta_a

        # Finish Message A via tool call boundary, then emit Message B and complete turn.
        publish_event(
            session_id,
            {
                "type": "response.output_text.delta",
                "delta": "A04-delta",
                "message_id": "msg_6bcb1606",
            },
        )
        publish_event(
            session_id,
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "status": "completed",
                    "agent": "agent-alpha",
                    "call_id": "call_1",
                    "name": "lookup",
                    "arguments": "{}",
                },
            },
        )
        publish_event(
            session_id,
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "ok",
                },
            },
        )
        publish_event(
            session_id,
            {
                "type": "response.output_text.delta",
                "delta": "B01-post ",
                "message_id": "msg_second_b",
                "acp_meta": acp_meta_b,
            },
        )
        publish_event(
            session_id,
            {
                "type": "response.output_text.delta",
                "delta": "B02-done",
                "message_id": "msg_second_b",
            },
        )
        publish_event(
            session_id,
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_005f_real",
                    "model": "agent-alpha",
                    "status": "completed",
                },
            },
        )
        runner_queue.put_nowait(None)
        await asyncio.wait_for(relay2, timeout=_TASK_TIMEOUT_S)
        await collector2.stop()
        pass2_events.extend(_drain_collector(collector2))

        # Verify session.relay_sync NEVER leaks to external session_stream subscribers.
        assert not any(ev.get("type") == "session.relay_sync" for ev in pass2_events)

        # Verify live response.output_item.done events carry full merged text and original ids.
        done_messages = [
            ev
            for ev in pass2_events
            if ev.get("type") == "response.output_item.done"
            and isinstance(ev.get("item"), dict)
            and ev["item"].get("type") == "message"
        ]
        assert len(done_messages) == 2

        done_a, done_b = done_messages
        assert done_a.get("message_id") == "msg_6bcb1606"
        assert done_a["item"]["stream_message_id"] == "msg_6bcb1606"
        assert done_a["item"]["response_id"] == "resp_005f_real"
        assert not done_a["item"]["response_id"].startswith("turn_")
        assert done_a["item"]["content"] == [
            {"type": "output_text", "text": "A01-alpha A02-beta A03-gamma A04-delta"}
        ]

        assert done_b.get("message_id") == "msg_second_b"
        assert done_b["item"]["stream_message_id"] == "msg_second_b"
        assert done_b["item"]["response_id"] == "resp_005f_real"
        assert done_b["item"]["content"] == [{"type": "output_text", "text": "B01-post B02-done"}]

        # Verify persisted /items in SQLite store match the full text and original ids.
        persisted = store.list_items(session_id).data
        assert [item.type for item in persisted] == [
            "message",
            "function_call",
            "function_call_output",
            "message",
        ]
        msg_a, fc_item, fco_item, msg_b = persisted
        assert _message_text(msg_a) == "A01-alpha A02-beta A03-gamma A04-delta"
        assert msg_a.response_id == "resp_005f_real"
        assert isinstance(msg_a.data, MessageData)
        assert msg_a.data.stream_message_id == "msg_6bcb1606"

        assert fc_item.response_id == "resp_005f_real"
        assert fco_item.response_id == "resp_005f_real"

        assert _message_text(msg_b) == "B01-post B02-done"
        assert msg_b.response_id == "resp_005f_real"
        assert isinstance(msg_b.data, MessageData)
        assert msg_b.data.stream_message_id == "msg_second_b"
    finally:
        _wipe_server_memory(session_id)
        runner_app.state.session_event_queues.pop(session_id, None)


@pytest.mark.asyncio
async def test_mid_message_repeated_restarts_and_running_status_no_duplication(
    db_uri: str,
) -> None:
    """Two consecutive restarts plus re-asserted running status keep exact text."""
    from omnigent.server.routes._sessions.orchestration import _relay_runner_stream_once

    store = SqlAlchemyConversationStore(db_uri)
    session_id = store.create_conversation().id
    runner_app = create_runner_app(
        process_manager=None,  # type: ignore[arg-type]
        server_client=_MinimalServerClient(),  # type: ignore[arg-type]
    )
    publish_event = _extract_publish_event(runner_app)
    runner_queue = runner_app.state.session_event_queues.setdefault(session_id, asyncio.Queue())

    try:
        # Pass 1: response.in_progress + part1.
        ready1 = asyncio.Event()
        col1 = await start_session_stream_collector(session_id)
        t1 = asyncio.create_task(
            _relay_runner_stream_once(session_id, _LiveRunnerClient(runner_app), store, ready1)  # type: ignore[arg-type]
        )
        await asyncio.wait_for(ready1.wait(), timeout=_TASK_TIMEOUT_S)
        publish_event(
            session_id,
            {"type": "response.in_progress", "response": {"id": "resp_multi", "model": "m1"}},
        )
        publish_event(
            session_id,
            {"type": "response.output_text.delta", "delta": "part1-", "message_id": "msg_multi"},
        )
        await _collect_until(col1, lambda evs: any(e.get("delta") == "part1-" for e in evs))
        await asyncio.sleep(0.02)
        t1.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await t1
        await col1.stop()
        _wipe_server_memory(session_id)

        # Pass 2: part2, then second restart.
        ready2 = asyncio.Event()
        col2 = await start_session_stream_collector(session_id)
        t2 = asyncio.create_task(
            _relay_runner_stream_once(session_id, _LiveRunnerClient(runner_app), store, ready2)  # type: ignore[arg-type]
        )
        await asyncio.wait_for(ready2.wait(), timeout=_TASK_TIMEOUT_S)
        publish_event(
            session_id,
            {"type": "response.output_text.delta", "delta": "part2-", "message_id": "msg_multi"},
        )
        await _collect_until(col2, lambda evs: any(e.get("delta") == "part2-" for e in evs))
        await asyncio.sleep(0.02)
        t2.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await t2
        await col2.stop()
        _wipe_server_memory(session_id)

        # Pass 3: re-asserted session.status=running + part3 + completed.
        ready3 = asyncio.Event()
        col3 = await start_session_stream_collector(session_id)
        t3 = asyncio.create_task(
            _relay_runner_stream_once(session_id, _LiveRunnerClient(runner_app), store, ready3)  # type: ignore[arg-type]
        )
        await asyncio.wait_for(ready3.wait(), timeout=_TASK_TIMEOUT_S)
        publish_event(session_id, {"type": "session.status", "status": "running"})
        publish_event(
            session_id,
            {"type": "response.output_text.delta", "delta": "part3", "message_id": "msg_multi"},
        )
        publish_event(
            session_id,
            {"type": "response.completed", "response": {"id": "resp_multi", "model": "m1"}},
        )
        runner_queue.put_nowait(None)
        await asyncio.wait_for(t3, timeout=_TASK_TIMEOUT_S)
        await col3.stop()

        [msg] = store.list_items(session_id, type="message").data
        assert _message_text(msg) == "part1-part2-part3"
        assert msg.response_id == "resp_multi"
        assert isinstance(msg.data, MessageData)
        assert msg.data.stream_message_id == "msg_multi"
    finally:
        _wipe_server_memory(session_id)
        runner_app.state.session_event_queues.pop(session_id, None)


@pytest.mark.asyncio
async def test_mid_message_in_process_relay_reconnect_preserves_state(
    db_uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In-process relay transport drop reconnects without truncating or duplicating text."""
    from omnigent.server.routes._sessions import orchestration

    monkeypatch.setattr(orchestration, "_RELAY_RETRY_INTERVAL_S", 0.01)

    store = SqlAlchemyConversationStore(db_uri)
    session_id = store.create_conversation().id
    runner_app = create_runner_app(
        process_manager=None,  # type: ignore[arg-type]
        server_client=_MinimalServerClient(),  # type: ignore[arg-type]
    )
    publish_event = _extract_publish_event(runner_app)
    runner_queue = runner_app.state.session_event_queues.setdefault(session_id, asyncio.Queue())

    # Drop attempt 1 after 3 non-heartbeat frames (response.in_progress + before1 + before2)
    # so before1 is confirmed delivered before the transport drop.
    runner_client = _LiveRunnerClient(runner_app, drop_on_attempts={1: 3})

    try:
        collector = await start_session_stream_collector(session_id)
        ready = asyncio.Event()
        relay = asyncio.create_task(
            orchestration._relay_runner_stream(
                session_id,
                runner_client,  # type: ignore[arg-type]
                store,
                ready,
                runner_id="runner_reconn",
            )
        )
        await asyncio.wait_for(ready.wait(), timeout=_TASK_TIMEOUT_S)

        publish_event(
            session_id,
            {"type": "response.in_progress", "response": {"id": "resp_reconn", "model": "m1"}},
        )
        publish_event(
            session_id,
            {"type": "response.output_text.delta", "delta": "before1-", "message_id": "msg_rec"},
        )
        publish_event(
            session_id,
            {"type": "response.output_text.delta", "delta": "before2-", "message_id": "msg_rec"},
        )
        await _wait_for(lambda: runner_client.attempt >= 2)
        publish_event(
            session_id,
            {"type": "response.output_text.delta", "delta": "after", "message_id": "msg_rec"},
        )
        publish_event(
            session_id,
            {"type": "response.completed", "response": {"id": "resp_reconn", "model": "m1"}},
        )
        runner_queue.put_nowait(None)
        await asyncio.wait_for(relay, timeout=_TASK_TIMEOUT_S)
        await collector.stop()
        collected_events = _drain_collector(collector)

        assert not any(ev.get("type") == "session.relay_sync" for ev in collected_events)
        [msg] = store.list_items(session_id, type="message").data
        assert _message_text(msg) == "before1-before2-after"
        assert msg.response_id == "resp_reconn"
        assert isinstance(msg.data, MessageData)
        assert msg.data.stream_message_id == "msg_rec"
    finally:
        _wipe_server_memory(session_id)
        runner_app.state.session_event_queues.pop(session_id, None)


@pytest.mark.asyncio
async def test_mixed_version_old_server_new_runner_emits_no_relay_sync() -> None:
    """Old server (no accepts_relay_sync query param) receives zero session.relay_sync frames."""
    session_id = "conv_old_server_new_runner"
    runner_app = create_runner_app(
        process_manager=None,  # type: ignore[arg-type]
        server_client=_MinimalServerClient(),  # type: ignore[arg-type]
    )
    publish_event = _extract_publish_event(runner_app)
    stream_session = _find_stream_endpoint(runner_app)
    runner_queue = runner_app.state.session_event_queues.setdefault(session_id, asyncio.Queue())

    try:
        resp1 = await stream_session(session_id, accepts_inferred_status=True)
        it1 = resp1.body_iterator
        assert _parse_sse_chunk(await anext(it1)) == {"type": "session.heartbeat"}

        publish_event(
            session_id,
            {"type": "response.in_progress", "response": {"id": "resp_old_srv", "model": "m1"}},
        )
        publish_event(
            session_id,
            {"type": "response.output_text.delta", "delta": "pre", "message_id": "msg_old_srv"},
        )
        publish_event(
            session_id,
            {"type": "response.output_text.delta", "delta": "post", "message_id": "msg_old_srv"},
        )
        publish_event(
            session_id,
            {"type": "response.output_text.delta", "delta": "tail", "message_id": "msg_old_srv"},
        )
        ev_ip = _parse_sse_chunk(await anext(it1))
        ev_pre = _parse_sse_chunk(await anext(it1))
        ev_post = _parse_sse_chunk(await anext(it1))
        assert ev_ip is not None and ev_ip["type"] == "response.in_progress"
        assert ev_pre is not None and ev_pre["delta"] == "pre"
        assert ev_post is not None and ev_post["delta"] == "post"
        # Closing while paused at post's yield confirms pre in relay_sync_tracker
        # and re-queues post at the front ahead of tail.
        await it1.aclose()

        snap = runner_app.state.relay_sync_tracker.snapshot_event(session_id)
        assert snap is not None
        assert snap["segment"]["text"] == "pre"

        # Reconnect WITHOUT accepts_relay_sync (old server contract): zero relay_sync frames,
        # and post then tail arrive in exact order.
        resp2 = await stream_session(session_id, accepts_inferred_status=True)
        it2 = resp2.body_iterator
        assert _parse_sse_chunk(await anext(it2)) == {"type": "session.heartbeat"}
        first_frame = _parse_sse_chunk(await anext(it2))
        second_frame = _parse_sse_chunk(await anext(it2))
        assert first_frame is not None
        assert first_frame["type"] == "response.output_text.delta"
        assert first_frame["delta"] == "post"
        assert second_frame is not None
        assert second_frame["type"] == "response.output_text.delta"
        assert second_frame["delta"] == "tail"
        await it2.aclose()
    finally:
        runner_queue.put_nowait(None)
        runner_app.state.session_event_queues.pop(session_id, None)


@pytest.mark.asyncio
async def test_mixed_version_new_server_old_runner_preserves_hoisted_state(
    db_uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New server talking to old runner (no relay_sync) keeps hoisted state across reconnect."""
    from omnigent.server.routes._sessions import orchestration

    monkeypatch.setattr(orchestration, "_RELAY_RETRY_INTERVAL_S", 0.01)

    store = SqlAlchemyConversationStore(db_uri)
    session_id = store.create_conversation().id
    old_runner = _ScriptedReconnectRunnerClient(
        [
            (
                [
                    {
                        "type": "response.in_progress",
                        "response": {"id": "resp_old_run", "model": "m1"},
                    },
                    {
                        "type": "response.output_text.delta",
                        "delta": "A01-",
                        "message_id": "msg_old_run",
                    },
                    {
                        "type": "response.output_text.delta",
                        "delta": "A02-",
                        "message_id": "msg_old_run",
                    },
                ],
                True,
            ),
            (
                [
                    {
                        "type": "response.output_text.delta",
                        "delta": "A03",
                        "message_id": "msg_old_run",
                    },
                    {
                        "type": "response.completed",
                        "response": {"id": "resp_old_run", "model": "m1"},
                    },
                ],
                False,
            ),
        ]
    )

    try:
        collector = await start_session_stream_collector(session_id)
        await asyncio.wait_for(
            orchestration._relay_runner_stream(
                session_id,
                old_runner,  # type: ignore[arg-type]
                store,
                runner_id="runner_old",
            ),
            timeout=_TASK_TIMEOUT_S,
        )
        await collector.stop()
        collected = _drain_collector(collector)

        assert len(old_runner.requested_urls) == 2
        assert all("accepts_relay_sync=true" in url for url in old_runner.requested_urls)

        [msg] = store.list_items(session_id, type="message").data
        assert _message_text(msg) == "A01-A02-A03"
        assert msg.response_id == "resp_old_run"
        assert isinstance(msg.data, MessageData)
        assert msg.data.stream_message_id == "msg_old_run"

        done_msgs = [
            ev
            for ev in collected
            if ev.get("type") == "response.output_item.done"
            and isinstance(ev.get("item"), dict)
            and ev["item"].get("type") == "message"
        ]
        assert len(done_msgs) == 1
        assert done_msgs[0].get("message_id") == "msg_old_run"
        assert done_msgs[0]["item"]["response_id"] == "resp_old_run"
    finally:
        _wipe_server_memory(session_id)


@pytest.mark.asyncio
async def test_disconnect_at_yield_requeues_front_exact_once_in_order() -> None:
    """Disconnecting while paused at yield puts the unconfirmed event at the front of the queue."""
    session_id = "conv_yield_order"
    runner_app = create_runner_app(
        process_manager=None,  # type: ignore[arg-type]
        server_client=_MinimalServerClient(),  # type: ignore[arg-type]
    )
    publish_event = _extract_publish_event(runner_app)
    stream_session = _find_stream_endpoint(runner_app)
    runner_queue = runner_app.state.session_event_queues.setdefault(session_id, asyncio.Queue())

    try:
        resp1 = await stream_session(
            session_id, accepts_inferred_status=True, accepts_relay_sync=True
        )
        it1 = resp1.body_iterator
        assert _parse_sse_chunk(await anext(it1)) == {"type": "session.heartbeat"}

        publish_event(
            session_id,
            {"type": "response.in_progress", "response": {"id": "resp_ord", "model": "m1"}},
        )
        publish_event(
            session_id,
            {"type": "response.output_text.delta", "delta": "A01", "message_id": "msg_ord"},
        )
        publish_event(
            session_id,
            {"type": "response.output_text.delta", "delta": "A02", "message_id": "msg_ord"},
        )
        publish_event(
            session_id,
            {"type": "response.output_text.delta", "delta": "A03", "message_id": "msg_ord"},
        )

        # Pull response.in_progress, A01, and A02; closing while paused at A02 yield
        # confirms A01 delivered and re-queues A02 at the front ahead of A03.
        ev0 = _parse_sse_chunk(await anext(it1))
        ev1 = _parse_sse_chunk(await anext(it1))
        ev2 = _parse_sse_chunk(await anext(it1))
        assert ev0 is not None and ev0["type"] == "response.in_progress"
        assert ev1 is not None and ev1["delta"] == "A01"
        assert ev2 is not None and ev2["delta"] == "A02"
        await it1.aclose()

        resp2 = await stream_session(
            session_id, accepts_inferred_status=True, accepts_relay_sync=True
        )
        it2 = resp2.body_iterator
        assert _parse_sse_chunk(await anext(it2)) == {"type": "session.heartbeat"}
        sync_frame = _parse_sse_chunk(await anext(it2))
        assert sync_frame is not None
        assert sync_frame["type"] == "session.relay_sync"
        assert sync_frame["response_id"] == "resp_ord"
        assert sync_frame["segment"]["message_id"] == "msg_ord"
        assert sync_frame["segment"]["text"] == "A01"

        first_after = _parse_sse_chunk(await anext(it2))
        second_after = _parse_sse_chunk(await anext(it2))
        assert first_after is not None and first_after["delta"] == "A02"
        assert second_after is not None and second_after["delta"] == "A03"
        await it2.aclose()
    finally:
        runner_queue.put_nowait(None)
        runner_app.state.session_event_queues.pop(session_id, None)


@pytest.mark.asyncio
async def test_delete_session_discards_relay_sync_tracker_state() -> None:
    """DELETE /v1/sessions/{id} clears app.state.relay_sync_tracker for that session."""
    session_id = "conv_delete_discards_sync"
    runner_app = create_runner_app(
        process_manager=None,  # type: ignore[arg-type]
        server_client=_MinimalServerClient(),  # type: ignore[arg-type]
    )
    publish_event = _extract_publish_event(runner_app)
    stream_session = _find_stream_endpoint(runner_app)

    try:
        resp1 = await stream_session(
            session_id, accepts_inferred_status=True, accepts_relay_sync=True
        )
        it1 = resp1.body_iterator
        assert _parse_sse_chunk(await anext(it1)) == {"type": "session.heartbeat"}

        publish_event(
            session_id,
            {"type": "response.in_progress", "response": {"id": "resp_del", "model": "m1"}},
        )
        publish_event(
            session_id,
            {"type": "response.output_text.delta", "delta": "buffered", "message_id": "msg_del"},
        )
        publish_event(
            session_id,
            {"type": "response.output_text.delta", "delta": "pending", "message_id": "msg_del"},
        )
        assert _parse_sse_chunk(await anext(it1)) is not None
        assert _parse_sse_chunk(await anext(it1)) is not None
        assert _parse_sse_chunk(await anext(it1)) is not None
        await it1.aclose()

        snap_before = runner_app.state.relay_sync_tracker.snapshot_event(session_id)
        assert snap_before is not None
        assert snap_before["response_id"] == "resp_del"
        assert snap_before["segment"]["text"] == "buffered"

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=runner_app), base_url="http://runner"
        ) as client:
            del_resp = await client.delete(f"/v1/sessions/{session_id}")
            assert del_resp.status_code == 200

        assert runner_app.state.relay_sync_tracker.snapshot_event(session_id) is None

        # A fresh stream for the same id receives no stale session.relay_sync frame.
        resp2 = await stream_session(
            session_id, accepts_inferred_status=True, accepts_relay_sync=True
        )
        it2 = resp2.body_iterator
        assert _parse_sse_chunk(await anext(it2)) == {"type": "session.heartbeat"}
        publish_event(session_id, {"type": "session.status", "status": "running"})
        next_ev = _parse_sse_chunk(await anext(it2))
        assert next_ev == {"type": "session.status", "status": "running"}
        await it2.aclose()
    finally:
        runner_app.state.session_event_queues.pop(session_id, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message_id", ["msg_ctrl_1", None], ids=["with-message-id", "no-message-id"]
)
async def test_control_non_restart_message_unchanged(db_uri: str, message_id: str | None) -> None:
    """A normal non-restart turn persists and emits unchanged behavior with no relay_sync."""
    from omnigent.server.routes._sessions.orchestration import _relay_runner_stream_once

    store = SqlAlchemyConversationStore(db_uri)
    session_id = store.create_conversation().id
    runner_app = create_runner_app(
        process_manager=None,  # type: ignore[arg-type]
        server_client=_MinimalServerClient(),  # type: ignore[arg-type]
    )
    publish_event = _extract_publish_event(runner_app)
    runner_queue = runner_app.state.session_event_queues.setdefault(session_id, asyncio.Queue())
    client = _LiveRunnerClient(runner_app)

    try:
        collector = await start_session_stream_collector(session_id)
        ready = asyncio.Event()
        relay = asyncio.create_task(
            _relay_runner_stream_once(session_id, client, store, ready)  # type: ignore[arg-type]
        )
        await asyncio.wait_for(ready.wait(), timeout=_TASK_TIMEOUT_S)

        publish_event(session_id, {"type": "session.status", "status": "running"})
        publish_event(
            session_id,
            {"type": "response.in_progress", "response": {"id": "resp_ctrl", "model": "m-ctrl"}},
        )
        d1: dict[str, Any] = {"type": "response.output_text.delta", "delta": "Hello "}
        d2: dict[str, Any] = {"type": "response.output_text.delta", "delta": "world"}
        if message_id is not None:
            d1["message_id"] = message_id
            d2["message_id"] = message_id
        publish_event(session_id, d1)
        publish_event(session_id, d2)
        publish_event(
            session_id,
            {"type": "response.completed", "response": {"id": "resp_ctrl", "model": "m-ctrl"}},
        )
        runner_queue.put_nowait(None)
        await asyncio.wait_for(relay, timeout=_TASK_TIMEOUT_S)
        await collector.stop()
        collected = _drain_collector(collector)

        assert not any(
            '"session.relay_sync"' in frame for frame in client.raw_frames_by_attempt[0]
        )
        [msg] = store.list_items(session_id, type="message").data
        assert _message_text(msg) == "Hello world"
        assert msg.response_id == "resp_ctrl"
        assert isinstance(msg.data, MessageData)
        assert msg.data.stream_message_id == message_id

        [done_msg] = [
            ev
            for ev in collected
            if ev.get("type") == "response.output_item.done"
            and isinstance(ev.get("item"), dict)
            and ev["item"].get("type") == "message"
        ]
        if message_id is not None:
            assert done_msg.get("message_id") == message_id
            assert done_msg["item"]["stream_message_id"] == message_id
        else:
            assert "message_id" not in done_msg
            assert done_msg["item"].get("stream_message_id") is None
    finally:
        _wipe_server_memory(session_id)
        runner_app.state.session_event_queues.pop(session_id, None)


@pytest.mark.asyncio
async def test_control_restart_between_messages_no_cross_message_merging(db_uri: str) -> None:
    """Restarts between messages (tool boundary, turn boundary, delegation) never merge."""
    from omnigent.server.routes._sessions.orchestration import _relay_runner_stream_once

    store = SqlAlchemyConversationStore(db_uri)
    session_id = store.create_conversation().id
    runner_app = create_runner_app(
        process_manager=None,  # type: ignore[arg-type]
        server_client=_MinimalServerClient(),  # type: ignore[arg-type]
    )
    publish_event = _extract_publish_event(runner_app)
    runner_queue = runner_app.state.session_event_queues.setdefault(session_id, asyncio.Queue())

    async def _run_pass(
        emit_events: list[dict[str, Any]],
        wait_predicate: Any,
        *,
        finish_stream: bool = False,
    ) -> tuple[_LiveRunnerClient, list[dict[str, Any]]]:
        client = _LiveRunnerClient(runner_app)
        ready = asyncio.Event()
        col = await start_session_stream_collector(session_id)
        task = asyncio.create_task(
            _relay_runner_stream_once(session_id, client, store, ready)  # type: ignore[arg-type]
        )
        await asyncio.wait_for(ready.wait(), timeout=_TASK_TIMEOUT_S)
        for ev in emit_events:
            publish_event(session_id, ev)
        if finish_stream:
            runner_queue.put_nowait(None)
            await asyncio.wait_for(task, timeout=_TASK_TIMEOUT_S)
            await col.stop()
            events = _drain_collector(col)
        else:
            events = await _collect_until(col, wait_predicate)
            await _wait_for(runner_queue.empty)
            await asyncio.sleep(0.02)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            await col.stop()
            events.extend(_drain_collector(col))
        if not finish_stream:
            _wipe_server_memory(session_id)
        return client, events

    try:
        # (a) Restart right after function_call(completed) between Message A and Message B.
        await _run_pass(
            [
                {"type": "response.in_progress", "response": {"id": "resp_t1", "model": "m1"}},
                {"type": "response.output_text.delta", "delta": "MsgA", "message_id": "msg_a"},
                {
                    "type": "response.output_item.done",
                    "item": {
                        "type": "function_call",
                        "status": "completed",
                        "agent": "m1",
                        "call_id": "c1",
                        "name": "tool",
                        "arguments": "{}",
                    },
                },
            ],
            lambda evs: any(
                e.get("type") == "response.output_item.done"
                and isinstance(e.get("item"), dict)
                and e["item"].get("type") == "function_call"
                for e in evs
            ),
        )

        # (b) Message B completes Turn 1, then restart between Turn 1 and Turn 2.
        await _run_pass(
            [
                {
                    "type": "response.output_item.done",
                    "item": {"type": "function_call_output", "call_id": "c1", "output": "res"},
                },
                {"type": "response.output_text.delta", "delta": "MsgB", "message_id": "msg_b"},
                {"type": "response.completed", "response": {"id": "resp_t1", "model": "m1"}},
            ],
            lambda evs: any(e.get("type") == "response.completed" for e in evs),
        )

        # (c) Turn 2 starts after turn-boundary restart (must emit NO relay_sync), flushes
        # Message C at a child-session delegation boundary, restarts, then finishes Message D
        # (including interleaved message_ids without a flush boundary, which coalesce into D).
        client_t2_part1, _ = await _run_pass(
            [
                {"type": "response.in_progress", "response": {"id": "resp_t2", "model": "m1"}},
                {"type": "response.output_text.delta", "delta": "MsgC", "message_id": "msg_c"},
                {"type": "session.created", "child_session_id": "conv_child_boundary"},
            ],
            lambda evs: any(
                e.get("type") == "session.created"
                and e.get("child_session_id") == "conv_child_boundary"
                for e in evs
            ),
        )
        assert not any(
            '"session.relay_sync"' in frame for frame in client_t2_part1.raw_frames_by_attempt[0]
        )

        # Restart right after the delegation boundary: Message D must not merge with Message C.
        await _run_pass(
            [
                {"type": "response.output_text.delta", "delta": "MsgD-1-", "message_id": "msg_d"},
            ],
            lambda evs: any(e.get("delta") == "MsgD-1-" for e in evs),
        )
        await _run_pass(
            [
                {"type": "response.output_text.delta", "delta": "MsgD-2", "message_id": "msg_d2"},
                {"type": "response.completed", "response": {"id": "resp_t2", "model": "m1"}},
            ],
            lambda evs: True,
            finish_stream=True,
        )

        msgs = store.list_items(session_id, type="message").data
        assert [
            (_message_text(m), m.response_id, m.data.stream_message_id)  # type: ignore[union-attr]
            for m in msgs
        ] == [
            ("MsgA", "resp_t1", "msg_a"),
            ("MsgB", "resp_t1", "msg_b"),
            ("MsgC", "resp_t2", "msg_c"),
            ("MsgD-1-MsgD-2", "resp_t2", "msg_d"),
        ]
    finally:
        _wipe_server_memory(session_id)
        runner_app.state.session_event_queues.pop(session_id, None)
