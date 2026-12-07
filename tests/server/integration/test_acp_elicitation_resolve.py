"""Integration tests for ACP elicitation 409 tombstones vs non-ACP 404 preservation."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from typing import Any, cast

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from starlette.responses import Response, StreamingResponse

from omnigent.runner import create_runner_app
from omnigent.runtime import pending_elicitations, session_stream
from omnigent.runtime.harnesses._scaffold import HarnessApp, TurnContext
from omnigent.server.routes import sessions as sessions_routes
from omnigent.server.routes._sessions import orchestration as sessions_orchestration
from omnigent.server.schemas import (
    CreateResponseRequest,
    ElicitationRequestParams,
    ElicitationResult,
)
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore
from tests._helpers.polling import poll_until_async
from tests.runner.conftest import _FakeProcessManager
from tests.runner.helpers import NullServerClient
from tests.server.helpers import create_test_agent
from tests.server.integration.test_sessions_elicitation_resolve_url import _create_session

pytestmark = pytest.mark.asyncio


class _StubScaffold(HarnessApp):
    """Minimal HarnessApp exposing the real /events approval and interrupt endpoints."""

    async def run_turn(self, request: CreateResponseRequest, ctx: TurnContext) -> None:
        return None


class _ElicitingStubScaffold(HarnessApp):
    """Real HarnessApp whose run_turn parks sequential ACP form elicitations."""

    def __init__(self, elicitation_ids: list[str]) -> None:
        super().__init__()
        self._elicitation_ids = list(elicitation_ids)
        self.results: dict[str, ElicitationResult] = {}

    async def run_turn(self, request: CreateResponseRequest, ctx: TurnContext) -> None:
        for index, eid in enumerate(self._elicitation_ids, start=1):
            self.results[eid] = await ctx.elicit(
                eid,
                ElicitationRequestParams(mode="form", message=f"Question {index}"),
                hold_absolute=True,
            )


class _RecordingHarnessClient:
    """Proxy over the real HarnessApp AsyncClient recording forwarded events and statuses."""

    def __init__(self, inner: httpx.AsyncClient) -> None:
        self._inner = inner
        self.sent_events: list[dict[str, Any]] = []
        self.statuses: list[tuple[int, dict[str, Any] | None]] = []

    def stream(self, method: str, url: str, **kwargs: Any) -> Any:
        return self._inner.stream(method, url, **kwargs)

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self._inner.get(url, **kwargs)

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        payload = kwargs.get("json")
        if isinstance(payload, dict):
            self.sent_events.append(dict(payload))
        resp = await self._inner.post(url, **kwargs)
        parsed = resp.json() if resp.content else None
        self.statuses.append((resp.status_code, parsed))
        return resp


def _build_runner_bridge(
    scaffold: HarnessApp,
    session_id: str,
) -> tuple[httpx.AsyncClient, httpx.AsyncClient, _RecordingHarnessClient]:
    """Wire the real runner app to the real HarnessApp in-process."""
    harness_app = scaffold.build()
    harness_app.state.conversation_id = session_id
    harness_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=harness_app),
        base_url="http://harness.test",
    )
    recording_harness = _RecordingHarnessClient(harness_client)
    runner_app = create_runner_app(
        process_manager=cast(Any, _FakeProcessManager(cast(Any, recording_harness))),
        server_client=cast(Any, NullServerClient()),
    )
    runner_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=runner_app),
        base_url="http://runner.test",
    )
    return runner_client, harness_client, recording_harness


async def test_second_resolve_409(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Duplicate ACP decline hits 409 without interrupting the live turn or sibling waits."""
    agent = await create_test_agent(client, "test-acp-elicit-409")
    session_id = await _create_session(client, agent["id"])

    scaffold = _StubScaffold()
    ctx = TurnContext(
        "resp_acp_409",
        asyncio.Queue(),
        asyncio.Event(),
        session_id=session_id,
        on_acp_elicitation_settled=scaffold._record_settled_acp_elicitation,
    )
    scaffold._in_flight["resp_acp_409"] = ctx

    runner_client, harness_client, recording = _build_runner_bridge(scaffold, session_id)

    async def _fake_get_runner_client(*_args: Any, **_kwargs: Any) -> httpx.AsyncClient:
        return runner_client

    monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)

    eid = "elicit_acp_deadbeef01"
    sibling_eid = "elicit_acp_sibling02"
    elicit_task: asyncio.Task[ElicitationResult] | None = None
    sibling_task: asyncio.Task[ElicitationResult] | None = None
    try:
        elicit_task = asyncio.create_task(
            ctx.elicit(
                eid,
                ElicitationRequestParams(mode="form", message="Confirm"),
                hold_absolute=True,
            )
        )
        sibling_task = asyncio.create_task(
            ctx.elicit(
                sibling_eid,
                ElicitationRequestParams(mode="form", message="Sibling prompt"),
                hold_absolute=True,
            )
        )
        await poll_until_async(
            lambda: eid in ctx._pending_elicitations and sibling_eid in ctx._pending_elicitations,
            timeout_s=2.0,
            interval_s=0.005,
        )

        first = await client.post(
            f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
            json={"action": "accept", "content": {"answer": "yes"}},
        )
        assert first.status_code == 202, first.text
        result = await asyncio.wait_for(elicit_task, timeout=2.0)
        assert result == ElicitationResult(action="accept", content={"answer": "yes"})
        assert recording.statuses[-1] == (204, None)

        # Duplicate decline must hit the 409 tombstone and never interrupt the live turn.
        second = await client.post(
            f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
            json={"action": "decline"},
        )
        assert second.status_code == 409, second.text
        body = second.json()
        assert body["error"]["code"] == "elicitation_already_resolved"
        assert recording.statuses[-1][0] == 409
        assert recording.statuses[-1][1] is not None
        assert recording.statuses[-1][1]["error"]["code"] == "elicitation_already_resolved"
        assert all(ev.get("type") != "interrupt" for ev in recording.sent_events)
        assert not ctx.cancelled.is_set()
        assert not sibling_task.done()
        assert sibling_eid in ctx._pending_elicitations

        # A live ACP form decline also delivers action="decline" without interrupting the turn.
        sibling_decline = await client.post(
            f"/v1/sessions/{session_id}/elicitations/{sibling_eid}/resolve",
            json={"action": "decline"},
        )
        assert sibling_decline.status_code == 202, sibling_decline.text
        sibling_result = await asyncio.wait_for(sibling_task, timeout=2.0)
        assert sibling_result == ElicitationResult(action="decline")
        assert all(ev.get("type") != "interrupt" for ev in recording.sent_events)
        assert not ctx.cancelled.is_set()
    finally:
        for task in (elicit_task, sibling_task):
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        await runner_client.aclose()
        await harness_client.aclose()


async def test_non_acp_second_resolve_still_404(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-ACP elicitations are not tombstoned: scaffold returns 404, never 409."""
    agent = await create_test_agent(client, "test-non-acp-elicit-404")
    session_id = await _create_session(client, agent["id"])

    scaffold = _StubScaffold()
    ctx = TurnContext(
        "resp_plain_404",
        asyncio.Queue(),
        asyncio.Event(),
        session_id=session_id,
        on_acp_elicitation_settled=scaffold._record_settled_acp_elicitation,
    )
    scaffold._in_flight["resp_plain_404"] = ctx

    runner_client, harness_client, recording = _build_runner_bridge(scaffold, session_id)

    async def _fake_get_runner_client(*_args: Any, **_kwargs: Any) -> httpx.AsyncClient:
        return runner_client

    monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)

    eid = "elicit_regular_01"
    elicit_task: asyncio.Task[ElicitationResult] | None = None
    try:
        elicit_task = asyncio.create_task(
            ctx.elicit(eid, ElicitationRequestParams(mode="form", message="Approve?"))
        )
        await poll_until_async(
            lambda: eid in ctx._pending_elicitations,
            timeout_s=2.0,
            interval_s=0.005,
        )

        first = await client.post(
            f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
            json={"action": "accept"},
        )
        assert first.status_code == 202, first.text
        result = await asyncio.wait_for(elicit_task, timeout=2.0)
        assert result == ElicitationResult(action="accept")
        assert recording.statuses[-1] == (204, None)
        assert eid not in scaffold._settled_acp_elicitations

        second = await client.post(
            f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
            json={"action": "accept"},
        )
        # Server keeps existing non-ACP idempotent 202 while scaffold returns 404 (never 409).
        assert second.status_code == 202, second.text
        assert recording.statuses[-1][0] == 404
        assert recording.statuses[-1][1] is not None
        assert recording.statuses[-1][1]["error"]["code"] == "not_found"
    finally:
        if elicit_task is not None and not elicit_task.done():
            elicit_task.cancel()
            await asyncio.gather(elicit_task, return_exceptions=True)
        await runner_client.aclose()
        await harness_client.aclose()


@contextlib.asynccontextmanager
async def _serve_asgi_loopback(asgi_app: Any) -> AsyncIterator[str]:
    """Serve a FastAPI app on an ephemeral loopback port for real SSE streaming."""
    config = uvicorn.Config(asgi_app, host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config)
    serve_task = asyncio.create_task(server.serve())
    try:
        await poll_until_async(
            lambda: server.started and bool(server.servers),
            timeout_s=5.0,
            interval_s=0.01,
        )
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}"
    finally:
        drain = getattr(getattr(asgi_app, "state", None), "drain_session_streams", None)
        if callable(drain):
            drain()
        server.should_exit = True
        await asyncio.wait_for(serve_task, timeout=5.0)


def _start_stream_collector(
    session_id: str,
) -> tuple[list[dict[str, Any]], asyncio.Task[None], asyncio.Event]:
    """Subscribe to session_stream and collect published events into a list."""
    events: list[dict[str, Any]] = []
    subscribed = asyncio.Event()

    async def _collect() -> None:
        async for event in session_stream.subscribe(session_id, on_subscribed=subscribed.set):
            events.append(event)

    task = asyncio.create_task(_collect())
    return events, task, subscribed


async def test_acp_resolve_emits_single_sequenced_elicitation_resolved_live_and_on_reconnect(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real HarnessApp → runner → server relay emits one sequenced resolved event per answer."""
    agent = await create_test_agent(client, "test-acp-single-resolved")
    session_id = await _create_session(client, agent["id"])
    conv_store = SqlAlchemyConversationStore(db_uri)

    q1 = "elicit_acp_real_turn_q1"
    q2 = "elicit_acp_real_turn_q2"
    scaffold = _ElicitingStubScaffold([q1, q2])
    harness_app = scaffold.build()
    harness_app.state.conversation_id = session_id

    stream_timeout = httpx.Timeout(30.0, read=None)
    async with _serve_asgi_loopback(harness_app) as harness_url:
        harness_client = httpx.AsyncClient(base_url=harness_url, timeout=stream_timeout)
        recording_harness = _RecordingHarnessClient(harness_client)
        runner_app = create_runner_app(
            process_manager=cast(Any, _FakeProcessManager(cast(Any, recording_harness))),
            server_client=cast(Any, NullServerClient()),
        )
        async with _serve_asgi_loopback(runner_app) as runner_url:
            runner_client = httpx.AsyncClient(base_url=runner_url, timeout=stream_timeout)
            await _run_live_and_reconnect_assertions(
                client,
                conv_store,
                monkeypatch,
                session_id,
                agent["id"],
                scaffold,
                runner_client,
                harness_client,
                q1,
                q2,
            )


async def _run_live_and_reconnect_assertions(
    client: httpx.AsyncClient,
    conv_store: SqlAlchemyConversationStore,
    monkeypatch: pytest.MonkeyPatch,
    session_id: str,
    agent_id: str,
    scaffold: _ElicitingStubScaffold,
    runner_client: httpx.AsyncClient,
    harness_client: httpx.AsyncClient,
    q1: str,
    q2: str,
) -> None:
    async def _fake_get_runner_client(*_args: Any, **_kwargs: Any) -> httpx.AsyncClient:
        return runner_client

    monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)

    relay_handle = None
    sub_task: asyncio.Task[None] | None = None
    reconnect_task: asyncio.Task[None] | None = None
    live_events: list[dict[str, Any]] = []
    try:
        create_resp = await runner_client.post(
            "/v1/sessions",
            json={"session_id": session_id, "agent_id": agent_id},
        )
        assert create_resp.status_code in (200, 201), create_resp.text

        relay_handle = sessions_routes._ensure_runner_relay(
            session_id,
            "runner_test_acp",
            runner_client,
            conv_store,
        )
        assert relay_handle is not None
        await asyncio.wait_for(relay_handle.ready.wait(), timeout=5.0)

        live_events, sub_task, subscribed = _start_stream_collector(session_id)
        await asyncio.wait_for(subscribed.wait(), timeout=2.0)

        start_resp = await runner_client.post(
            f"/v1/sessions/{session_id}/events",
            json={
                "type": "message",
                "role": "user",
                "model": "test-agent",
                "content": [{"type": "input_text", "text": "ask two questions"}],
                "harness": "acp",
            },
        )
        assert start_resp.status_code == 202, start_resp.text

        await poll_until_async(
            lambda: any(
                ev.get("type") == "response.elicitation_request" and ev.get("elicitation_id") == q1
                for ev in live_events
            ),
            timeout_s=5.0,
            interval_s=0.01,
        )

        # Snapshot reflects q1 while parked.
        snap_before = await client.get(f"/v1/sessions/{session_id}")
        assert snap_before.status_code == 200
        assert any(
            p.get("elicitation_id") == q1 for p in snap_before.json()["pending_elicitations"]
        )

        # Resolve q1 through the real server resolve endpoint.
        r1 = await client.post(
            f"/v1/sessions/{session_id}/elicitations/{q1}/resolve",
            json={"action": "accept", "content": {"answer": "yes"}},
        )
        assert r1.status_code == 202, r1.text

        # Snapshot immediately clears q1 right after HTTP 202 (no stale pending window).
        snap_after_q1 = await client.get(f"/v1/sessions/{session_id}")
        assert snap_after_q1.status_code == 200
        assert all(
            p.get("elicitation_id") != q1 for p in snap_after_q1.json()["pending_elicitations"]
        )
        state_q1 = await client.get(f"/v1/sessions/{session_id}/elicitations/{q1}")
        assert state_q1.status_code == 200
        assert state_q1.json()["status"] == "resolved"

        # Wait for q2 to open, proving q1's harness->runner->relay stream flushed completely.
        await poll_until_async(
            lambda: any(
                ev.get("type") == "response.elicitation_request" and ev.get("elicitation_id") == q2
                for ev in live_events
            ),
            timeout_s=5.0,
            interval_s=0.01,
        )

        q1_resolved = [
            ev
            for ev in live_events
            if ev.get("type") == "response.elicitation_resolved" and ev.get("elicitation_id") == q1
        ]
        assert len(q1_resolved) == 1, f"Expected 1 resolved event for {q1}, got {q1_resolved}"
        assert isinstance(q1_resolved[0].get("sequence_number"), int)
        assert q1_resolved[0].get("action") == "accept"
        assert q1_resolved[0].get("reason") is None

        # Resolve q2 and wait for the real turn to complete.
        r2 = await client.post(
            f"/v1/sessions/{session_id}/elicitations/{q2}/resolve",
            json={"action": "decline"},
        )
        assert r2.status_code == 202, r2.text
        await poll_until_async(
            lambda: any(ev.get("type") == "response.completed" for ev in live_events),
            timeout_s=5.0,
            interval_s=0.01,
        )

        q2_resolved = [
            ev
            for ev in live_events
            if ev.get("type") == "response.elicitation_resolved" and ev.get("elicitation_id") == q2
        ]
        assert len(q2_resolved) == 1, f"Expected 1 resolved event for {q2}, got {q2_resolved}"
        assert isinstance(q2_resolved[0].get("sequence_number"), int)
        assert q2_resolved[0].get("action") == "decline"
        assert q2_resolved[0].get("reason") is None

        all_resolved = [
            ev for ev in live_events if ev.get("type") == "response.elicitation_resolved"
        ]
        assert len(all_resolved) == 2, all_resolved
        assert scaffold.results[q1] == ElicitationResult(
            action="accept", content={"answer": "yes"}
        )
        assert scaffold.results[q2] == ElicitationResult(action="decline")

        # Stream-first + snapshot reconnect: no pending elicitations and no replayed cards.
        reconnected_events, reconnect_task, reconnected = _start_stream_collector(session_id)
        await asyncio.wait_for(reconnected.wait(), timeout=2.0)
        snap_final = await client.get(f"/v1/sessions/{session_id}")
        assert snap_final.status_code == 200
        assert snap_final.json()["pending_elicitations"] == []
        for eid in (q1, q2):
            st = await client.get(f"/v1/sessions/{session_id}/elicitations/{eid}")
            assert st.status_code == 200
            assert st.json()["status"] == "resolved"
        sentinel_type = "test.reconnect_flush_marker"
        session_stream.publish(session_id, {"type": sentinel_type})
        await poll_until_async(
            lambda: any(ev.get("type") == sentinel_type for ev in reconnected_events),
            timeout_s=2.0,
            interval_s=0.005,
        )
        reconnect_task.cancel()
        await asyncio.gather(reconnect_task, return_exceptions=True)
        reconnect_task = None
        assert [
            ev
            for ev in reconnected_events
            if ev.get("type") in {"response.elicitation_request", "response.elicitation_resolved"}
        ] == []

        # Runner-side reconnect stream also does not replay settled ACP cards.
        relay_handle.task.cancel()
        await asyncio.gather(relay_handle.task, return_exceptions=True)
        relay_handle = None
        runner_replay: list[dict[str, Any]] = []
        async with runner_client.stream(
            "GET", f"/v1/sessions/{session_id}/stream"
        ) as runner_stream:
            async for line in runner_stream.aiter_lines():
                if line.startswith("data: "):
                    payload = line[6:]
                    if payload == "[DONE]":
                        break
                    ev = json.loads(payload)
                    runner_replay.append(ev)
                    if ev.get("type") == "session.heartbeat":
                        break
        assert [
            ev
            for ev in runner_replay
            if ev.get("type") in {"response.elicitation_request", "response.elicitation_resolved"}
        ] == []
    finally:
        if relay_handle is not None and not relay_handle.task.done():
            relay_handle.task.cancel()
            await asyncio.gather(relay_handle.task, return_exceptions=True)
        for task in (sub_task, reconnect_task):
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        await runner_client.aclose()
        await harness_client.aclose()


async def test_acp_resolve_without_live_relay_still_publishes_resolved_immediately(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When no live runner relay is registered, server resolve still publishes immediately."""
    agent = await create_test_agent(client, "test-acp-fallback-no-relay")
    session_id = await _create_session(client, agent["id"])

    scaffold = _StubScaffold()
    ctx = TurnContext(
        "resp_acp_no_relay",
        asyncio.Queue(),
        asyncio.Event(),
        session_id=session_id,
        on_acp_elicitation_settled=scaffold._record_settled_acp_elicitation,
    )
    scaffold._in_flight["resp_acp_no_relay"] = ctx
    runner_client, harness_client, _recording = _build_runner_bridge(scaffold, session_id)

    async def _fake_get_runner_client(*_args: Any, **_kwargs: Any) -> httpx.AsyncClient:
        return runner_client

    monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)

    eid = "elicit_acp_no_relay_01"
    elicit_task: asyncio.Task[ElicitationResult] | None = None
    try:
        elicit_task = asyncio.create_task(
            ctx.elicit(
                eid,
                ElicitationRequestParams(mode="form", message="Confirm without relay"),
                hold_absolute=True,
            )
        )
        await poll_until_async(
            lambda: eid in ctx._pending_elicitations,
            timeout_s=2.0,
            interval_s=0.005,
        )
        pending_elicitations.record_publish(
            session_id,
            {
                "type": "response.elicitation_request",
                "elicitation_id": eid,
                "params": {"mode": "form", "message": "Confirm without relay"},
            },
        )

        received, sub_task, subscribed = _start_stream_collector(session_id)
        await asyncio.wait_for(subscribed.wait(), timeout=2.0)
        try:
            resp = await client.post(
                f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                json={"action": "accept"},
            )
            assert resp.status_code == 202, resp.text
            result = await asyncio.wait_for(elicit_task, timeout=2.0)
            assert result == ElicitationResult(action="accept")
            session_stream.publish(session_id, {"type": "test.no_relay_flush"})
            await poll_until_async(
                lambda: any(ev.get("type") == "test.no_relay_flush" for ev in received),
                timeout_s=2.0,
                interval_s=0.005,
            )
        finally:
            sub_task.cancel()
            await asyncio.gather(sub_task, return_exceptions=True)

        resolved = [
            ev
            for ev in received
            if ev.get("type") == "response.elicitation_resolved"
            and ev.get("elicitation_id") == eid
        ]
        assert len(resolved) == 1, resolved
        assert resolved[0].get("action") == "accept"
        assert pending_elicitations.snapshot_for(session_id) == []
    finally:
        if elicit_task is not None and not elicit_task.done():
            elicit_task.cancel()
            await asyncio.gather(elicit_task, return_exceptions=True)
        await runner_client.aclose()
        await harness_client.aclose()


async def _collect_public_sse(
    http_client: httpx.AsyncClient,
    session_id: str,
    ready_event: asyncio.Event,
    stop_type: str,
) -> list[dict[str, Any]]:
    """Read frames from the public GET /v1/sessions/{id}/stream SSE route."""
    events: list[dict[str, Any]] = []
    async with http_client.stream("GET", f"/v1/sessions/{session_id}/stream") as resp:
        assert resp.status_code == 200
        async for line in resp.aiter_lines():
            if line.startswith(":"):
                ready_event.set()
                continue
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            events.append(ev)
            ready_event.set()
            if ev.get("type") == stop_type:
                break
    return events


async def test_late_resolved_does_not_swallow_reparked_elicitation_resolution(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Delayed HTTP ack for answer #1 must not clear a same-ID elicit_acp_* re-park."""
    agent = await create_test_agent(client, "test-repark-same-acp-id")
    session_id = await _create_session(client, agent["id"])
    conv_store = SqlAlchemyConversationStore(db_uri)
    eid = "elicit_acp_repark_same_id"

    # Real runner-like ASGI server streaming controlled SSE frames over loopback.
    stream_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    approval_received = asyncio.Event()
    release_first_ack = asyncio.Event()
    approval_calls = 0

    fake_runner = FastAPI()

    @fake_runner.get("/v1/sessions/{sid}/stream")
    async def _runner_stream(sid: str) -> StreamingResponse:
        assert sid == session_id

        async def _gen() -> AsyncIterator[str]:
            yield f"data: {json.dumps({'type': 'session.heartbeat'})}\n\n"
            while True:
                item = await stream_queue.get()
                if item is None:
                    yield "data: [DONE]\n\n"
                    return
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @fake_runner.post("/v1/sessions/{sid}/events")
    async def _runner_events(sid: str) -> Response:
        nonlocal approval_calls
        assert sid == session_id
        approval_calls += 1
        if approval_calls == 1:
            approval_received.set()
            # Deliver #1 resolved AND immediately re-park #2 with the same ID before ack!
            await stream_queue.put(
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": "accept",
                    "sequence_number": 3,
                }
            )
            await stream_queue.put(
                {
                    "type": "response.elicitation_request",
                    "elicitation_id": eid,
                    "params": {"mode": "form", "message": "Re-parked second prompt"},
                    "sequence_number": 4,
                }
            )
            await release_first_ack.wait()
        else:
            await stream_queue.put(
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": "decline",
                    "sequence_number": 5,
                }
            )
        return Response(
            status_code=204,
            headers={"x-omnigent-acp-elicitation-relayed": "1"},
        )

    stream_timeout = httpx.Timeout(30.0, read=None)
    relay_handle = None
    sub_task: asyncio.Task[None] | None = None
    async with _serve_asgi_loopback(fake_runner) as runner_url:
        runner_client = httpx.AsyncClient(base_url=runner_url, timeout=stream_timeout)

        async def _fake_get_runner_client(*_args: Any, **_kwargs: Any) -> httpx.AsyncClient:
            return runner_client

        monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)
        try:
            relay_handle = sessions_routes._ensure_runner_relay(
                session_id, "runner_repark", runner_client, conv_store
            )
            assert relay_handle is not None
            await asyncio.wait_for(relay_handle.ready.wait(), timeout=5.0)

            events, sub_task, subscribed = _start_stream_collector(session_id)
            await asyncio.wait_for(subscribed.wait(), timeout=2.0)

            # 1. Park prompt #1 via relay.
            await stream_queue.put(
                {
                    "type": "response.elicitation_request",
                    "elicitation_id": eid,
                    "params": {"mode": "form", "message": "First prompt"},
                    "sequence_number": 2,
                }
            )
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_request"
                    and ev.get("params", {}).get("message") == "First prompt"
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            # 2. Start answer #1 whose HTTP ack is delayed until after #2 is parked.
            r1_task = asyncio.create_task(
                client.post(
                    f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                    json={"action": "accept"},
                )
            )
            await asyncio.wait_for(approval_received.wait(), timeout=5.0)

            # Wait deterministically for relay to deliver #1 resolved AND #2 request.
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_request"
                    and ev.get("params", {}).get("message") == "Re-parked second prompt"
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            # 3. Now release answer #1's delayed HTTP ack.
            release_first_ack.set()
            r1 = await asyncio.wait_for(r1_task, timeout=5.0)
            assert r1.status_code == 202, r1.text

            # Prompt #2 must still be pending in the snapshot (not wiped by delayed ack #1).
            snap_mid = await client.get(f"/v1/sessions/{session_id}")
            assert snap_mid.status_code == 200
            pending_mid = snap_mid.json()["pending_elicitations"]
            assert len(pending_mid) == 1, pending_mid
            assert pending_mid[0]["elicitation_id"] == eid
            assert pending_mid[0]["params"]["message"] == "Re-parked second prompt"

            # 4. Answer re-parked prompt #2 with a distinct verdict.
            r2 = await client.post(
                f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                json={"action": "decline"},
            )
            assert r2.status_code == 202, r2.text
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_resolved"
                    and ev.get("action") == "decline"
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )
            await stream_queue.put(None)
        finally:
            if relay_handle is not None and not relay_handle.task.done():
                relay_handle.task.cancel()
                await asyncio.gather(relay_handle.task, return_exceptions=True)
            if sub_task is not None and not sub_task.done():
                sub_task.cancel()
                await asyncio.gather(sub_task, return_exceptions=True)
            await runner_client.aclose()

    resolved = [
        ev
        for ev in events
        if ev.get("type") == "response.elicitation_resolved" and ev.get("elicitation_id") == eid
    ]
    assert len(resolved) == 2, resolved
    assert [ev.get("action") for ev in resolved] == ["accept", "decline"]
    assert all(isinstance(ev.get("sequence_number"), int) for ev in resolved)


async def test_acp_resolve_deferred_flushes_on_relay_drop_and_dedupes_on_reconnect(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deferred ACP resolution flushes if relay drops before delivery, and reconnect dedupes."""
    agent = await create_test_agent(client, "test-acp-drop-and-reconnect")
    session_id = await _create_session(client, agent["id"])
    conv_store = SqlAlchemyConversationStore(db_uri)
    eid = "elicit_acp_drop_recover_01"

    monkeypatch.setattr(sessions_orchestration, "_RELAY_RETRY_INTERVAL_S", 0.01)

    stream_attempt = 0
    drop_first_stream = asyncio.Event()
    allow_second_stream = asyncio.Event()
    second_stream_connected = asyncio.Event()

    fake_runner = FastAPI()

    @fake_runner.get("/v1/sessions/{sid}/stream")
    async def _runner_stream(sid: str) -> StreamingResponse:
        nonlocal stream_attempt
        assert sid == session_id
        stream_attempt += 1
        attempt = stream_attempt

        async def _gen() -> AsyncIterator[str]:
            if attempt == 1:
                hb = json.dumps({"type": "session.heartbeat"})
                req = json.dumps(
                    {
                        "type": "response.elicitation_request",
                        "elicitation_id": eid,
                        "params": {"mode": "form", "message": "Approve?"},
                    }
                )
                yield f"data: {hb}\n\n"
                yield f"data: {req}\n\n"
                await drop_first_stream.wait()
                # Bare EOF without [DONE] triggers _RelayTransportLost.
                return
            await allow_second_stream.wait()
            hb = json.dumps({"type": "session.heartbeat"})
            yield f"data: {hb}\n\n"
            second_stream_connected.set()
            # Runner replays/flushes the queued resolved copy after reconnect.
            resolved_frame = json.dumps(
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": "accept",
                    "sequence_number": 7,
                }
            )
            marker = json.dumps({"type": "test.after_reconnect_resolved"})
            yield f"data: {resolved_frame}\n\n"
            yield f"data: {marker}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @fake_runner.post("/v1/sessions/{sid}/events")
    async def _runner_events(sid: str) -> Response:
        assert sid == session_id
        return Response(
            status_code=204,
            headers={"x-omnigent-acp-elicitation-relayed": "1"},
        )

    stream_timeout = httpx.Timeout(30.0, read=None)
    relay_handle = None
    sub_task: asyncio.Task[None] | None = None
    async with _serve_asgi_loopback(fake_runner) as runner_url:
        runner_client = httpx.AsyncClient(base_url=runner_url, timeout=stream_timeout)

        async def _fake_get_runner_client(*_args: Any, **_kwargs: Any) -> httpx.AsyncClient:
            return runner_client

        monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)
        try:
            events, sub_task, subscribed = _start_stream_collector(session_id)
            await asyncio.wait_for(subscribed.wait(), timeout=2.0)

            relay_handle = sessions_routes._ensure_runner_relay(
                session_id, "runner_drop_recover", runner_client, conv_store
            )
            assert relay_handle is not None
            await asyncio.wait_for(relay_handle.ready.wait(), timeout=5.0)
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_request"
                    and ev.get("elicitation_id") == eid
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            # Answer while relay #1 is live -> deferred (0 resolved yet), snapshot cleared.
            resp = await client.post(
                f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                json={"action": "accept"},
            )
            assert resp.status_code == 202, resp.text
            assert pending_elicitations.snapshot_for(session_id) == []
            assert not any(ev.get("type") == "response.elicitation_resolved" for ev in events)

            # Drop relay #1 before it delivers the resolved event -> fallback flushes immediately.
            drop_first_stream.set()
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_resolved"
                    and ev.get("elicitation_id") == eid
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            # Reconnect relay #2 which delivers the queued resolved event + sentinel.
            allow_second_stream.set()
            await asyncio.wait_for(second_stream_connected.wait(), timeout=5.0)
            await poll_until_async(
                lambda: any(ev.get("type") == "test.after_reconnect_resolved" for ev in events),
                timeout_s=5.0,
                interval_s=0.005,
            )
        finally:
            if relay_handle is not None and not relay_handle.task.done():
                relay_handle.task.cancel()
                await asyncio.gather(relay_handle.task, return_exceptions=True)
            if sub_task is not None and not sub_task.done():
                sub_task.cancel()
                await asyncio.gather(sub_task, return_exceptions=True)
            await runner_client.aclose()

    resolved = [
        ev
        for ev in events
        if ev.get("type") == "response.elicitation_resolved" and ev.get("elicitation_id") == eid
    ]
    assert len(resolved) == 1, resolved
    assert resolved[0].get("action") == "accept"


async def test_acp_resolve_during_backoff_cancelling_or_no_waiter_204_falls_back_and_dedupes(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backoff, cancelling relay, and bare 204 (no waiter) never strand or duplicate resolved."""
    agent = await create_test_agent(client, "test-acp-backoff-cancel-204")
    session_id = await _create_session(client, agent["id"])
    conv_store = SqlAlchemyConversationStore(db_uri)
    eid = "elicit_acp_backoff_01"

    monkeypatch.setattr(sessions_orchestration, "_RELAY_RETRY_INTERVAL_S", 0.01)

    stream_attempt = 0
    drop_first_stream = asyncio.Event()
    entered_second_attempt = asyncio.Event()
    allow_second_heartbeat = asyncio.Event()
    stream_queue_2: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    fake_runner = FastAPI()

    @fake_runner.get("/v1/sessions/{sid}/stream")
    async def _runner_stream(sid: str) -> StreamingResponse:
        nonlocal stream_attempt
        assert sid == session_id
        stream_attempt += 1
        attempt = stream_attempt

        async def _gen() -> AsyncIterator[str]:
            if attempt == 1:
                hb = json.dumps({"type": "session.heartbeat"})
                req = json.dumps(
                    {
                        "type": "response.elicitation_request",
                        "elicitation_id": eid,
                        "params": {"mode": "form", "message": "Backoff prompt"},
                    }
                )
                yield f"data: {hb}\n\n"
                yield f"data: {req}\n\n"
                await drop_first_stream.wait()
                return
            entered_second_attempt.set()
            await allow_second_heartbeat.wait()
            yield f"data: {json.dumps({'type': 'session.heartbeat'})}\n\n"
            while True:
                item = await stream_queue_2.get()
                if item is None:
                    yield "data: [DONE]\n\n"
                    return
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @fake_runner.post("/v1/sessions/{sid}/events")
    async def _runner_events(sid: str) -> Response:
        assert sid == session_id
        return Response(
            status_code=204,
            headers={"x-omnigent-acp-elicitation-relayed": "1"},
        )

    stream_timeout = httpx.Timeout(30.0, read=None)
    relay_handle = None
    sub_task: asyncio.Task[None] | None = None
    async with _serve_asgi_loopback(fake_runner) as runner_url:
        runner_client = httpx.AsyncClient(base_url=runner_url, timeout=stream_timeout)

        async def _fake_get_runner_client(*_args: Any, **_kwargs: Any) -> httpx.AsyncClient:
            return runner_client

        monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)
        try:
            events, sub_task, subscribed = _start_stream_collector(session_id)
            await asyncio.wait_for(subscribed.wait(), timeout=2.0)

            relay_handle = sessions_routes._ensure_runner_relay(
                session_id, "runner_backoff", runner_client, conv_store
            )
            assert relay_handle is not None
            await asyncio.wait_for(relay_handle.ready.wait(), timeout=5.0)
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_request"
                    and ev.get("elicitation_id") == eid
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            # Drop stream #1 so relay enters reconnect backoff while ready is STILL set.
            drop_first_stream.set()
            await asyncio.wait_for(entered_second_attempt.wait(), timeout=5.0)
            assert relay_handle.ready.is_set()
            assert not relay_handle.task.done()

            # Answer during backoff -> must NOT defer; publishes ephemeral fallback immediately.
            r1 = await client.post(
                f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                json={"action": "accept"},
            )
            assert r1.status_code == 202, r1.text
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_resolved"
                    and ev.get("elicitation_id") == eid
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            # Relay recovers and forwards queued resolved copy -> suppressed (no duplicate).
            allow_second_heartbeat.set()
            await stream_queue_2.put(
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": "accept",
                    "sequence_number": 9,
                }
            )
            # A subsequent same-ID request resets handoff state cleanly.
            await stream_queue_2.put(
                {
                    "type": "response.elicitation_request",
                    "elicitation_id": eid,
                    "params": {"mode": "form", "message": "After reconnect"},
                    "sequence_number": 10,
                }
            )
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_request"
                    and ev.get("params", {}).get("message") == "After reconnect"
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )
            resolved_after_reconnect = [
                ev
                for ev in events
                if ev.get("type") == "response.elicitation_resolved"
                and ev.get("elicitation_id") == eid
            ]
            assert len(resolved_after_reconnect) == 1, resolved_after_reconnect

            # Cancel relay task (task.cancelling() > 0) BEFORE answering prompt #2 -> no defer.
            relay_handle.task.cancel()
            assert relay_handle.task.cancelling() > 0
            r2 = await client.post(
                f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                json={"action": "decline"},
            )
            assert r2.status_code == 202, r2.text
            await asyncio.gather(relay_handle.task, return_exceptions=True)
            relay_handle = None
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_resolved"
                    and ev.get("action") == "decline"
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )
        finally:
            if relay_handle is not None and not relay_handle.task.done():
                relay_handle.task.cancel()
                await asyncio.gather(relay_handle.task, return_exceptions=True)
            if sub_task is not None and not sub_task.done():
                sub_task.cancel()
                await asyncio.gather(sub_task, return_exceptions=True)
            await runner_client.aclose()


async def test_acp_resolve_bare_204_without_waiter_header_does_not_defer(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A runner 204 without the relayed-waiter header never strands an ACP resolution."""
    agent = await create_test_agent(client, "test-acp-bare-204")
    session_id = await _create_session(client, agent["id"])
    conv_store = SqlAlchemyConversationStore(db_uri)
    eid = "elicit_acp_bare_204_no_waiter"

    close_stream = asyncio.Event()
    fake_runner = FastAPI()

    @fake_runner.get("/v1/sessions/{sid}/stream")
    async def _runner_stream(sid: str) -> StreamingResponse:
        assert sid == session_id

        async def _gen() -> AsyncIterator[str]:
            hb = json.dumps({"type": "session.heartbeat"})
            req = json.dumps(
                {
                    "type": "response.elicitation_request",
                    "elicitation_id": eid,
                    "params": {"mode": "form", "message": "Orphaned ask"},
                }
            )
            yield f"data: {hb}\n\n"
            yield f"data: {req}\n\n"
            await close_stream.wait()
            yield "data: [DONE]\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @fake_runner.post("/v1/sessions/{sid}/events")
    async def _runner_events(sid: str) -> Response:
        assert sid == session_id
        # Bare 204 (e.g. runner had no live waiter) omits x-omnigent-acp-elicitation-relayed.
        return Response(status_code=204)

    stream_timeout = httpx.Timeout(30.0, read=None)
    relay_handle = None
    sub_task: asyncio.Task[None] | None = None
    async with _serve_asgi_loopback(fake_runner) as runner_url:
        runner_client = httpx.AsyncClient(base_url=runner_url, timeout=stream_timeout)

        async def _fake_get_runner_client(*_a: Any, **_k: Any) -> httpx.AsyncClient:
            return runner_client

        monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)
        try:
            events, sub_task, subscribed = _start_stream_collector(session_id)
            await asyncio.wait_for(subscribed.wait(), timeout=2.0)
            relay_handle = sessions_routes._ensure_runner_relay(
                session_id, "runner_bare_204", runner_client, conv_store
            )
            assert relay_handle is not None
            await asyncio.wait_for(relay_handle.ready.wait(), timeout=5.0)
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_request"
                    and ev.get("elicitation_id") == eid
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            resp = await client.post(
                f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                json={"action": "accept"},
            )
            assert resp.status_code == 202, resp.text
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_resolved"
                    and ev.get("elicitation_id") == eid
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )
            close_stream.set()
        finally:
            if relay_handle is not None and not relay_handle.task.done():
                relay_handle.task.cancel()
                await asyncio.gather(relay_handle.task, return_exceptions=True)
            if sub_task is not None and not sub_task.done():
                sub_task.cancel()
                await asyncio.gather(sub_task, return_exceptions=True)
            await runner_client.aclose()

    resolved = [
        ev
        for ev in events
        if ev.get("type") == "response.elicitation_resolved" and ev.get("elicitation_id") == eid
    ]
    assert len(resolved) == 1, resolved
    assert resolved[0].get("action") == "accept"


async def test_acp_public_sse_inflight_reconnect_and_snapshot_reconciliation(
    app: FastAPI,
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Public GET /v1/sessions/{id}/stream reconnect mid-resolution + snapshot reconciliation."""
    agent = await create_test_agent(client, "test-acp-public-sse-inflight")
    session_id = await _create_session(client, agent["id"])
    conv_store = SqlAlchemyConversationStore(db_uri)
    q1 = "elicit_acp_public_sse_inflight_q1"

    # Gate the runner's emission of the sequenced resolved event so a public SSE client
    # reconnects and reconciles the snapshot while the resolution is genuinely in flight.
    allow_emit_resolved = asyncio.Event()
    approval_accepted = asyncio.Event()
    stream_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    bg_tasks: set[asyncio.Task[None]] = set()

    fake_runner = FastAPI()

    @fake_runner.get("/v1/sessions/{sid}/stream")
    async def _runner_stream(sid: str) -> StreamingResponse:
        assert sid == session_id

        async def _gen() -> AsyncIterator[str]:
            yield f"data: {json.dumps({'type': 'session.heartbeat'})}\n\n"
            while True:
                item = await stream_queue.get()
                if item is None:
                    yield "data: [DONE]\n\n"
                    return
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @fake_runner.post("/v1/sessions/{sid}/events")
    async def _runner_events(sid: str) -> Response:
        assert sid == session_id
        approval_accepted.set()

        async def _emit_after_gate() -> None:
            await allow_emit_resolved.wait()
            await stream_queue.put(
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": q1,
                    "action": "accept",
                    "sequence_number": 3,
                }
            )
            await stream_queue.put(
                {
                    "type": "response.completed",
                    "response": {"id": "resp_public_sse", "status": "completed", "output": []},
                    "sequence_number": 4,
                }
            )
            await stream_queue.put(None)

        emit_task = asyncio.create_task(_emit_after_gate())
        bg_tasks.add(emit_task)
        emit_task.add_done_callback(bg_tasks.discard)
        return Response(
            status_code=204,
            headers={"x-omnigent-acp-elicitation-relayed": "1"},
        )

    stream_timeout = httpx.Timeout(30.0, read=None)
    relay_handle = None
    async with (
        _serve_asgi_loopback(app) as server_url,
        _serve_asgi_loopback(fake_runner) as runner_url,
    ):
        public_client = httpx.AsyncClient(base_url=server_url, timeout=stream_timeout)
        runner_client = httpx.AsyncClient(base_url=runner_url, timeout=stream_timeout)

        async def _fake_get_runner_client(*_args: Any, **_kwargs: Any) -> httpx.AsyncClient:
            return runner_client

        monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)
        sse_primary_task: asyncio.Task[list[dict[str, Any]]] | None = None
        sse_reconnect_task: asyncio.Task[list[dict[str, Any]]] | None = None
        try:
            relay_handle = sessions_routes._ensure_runner_relay(
                session_id, "runner_public_sse", runner_client, conv_store
            )
            assert relay_handle is not None
            await asyncio.wait_for(relay_handle.ready.wait(), timeout=5.0)

            primary_ready = asyncio.Event()
            sse_primary_task = asyncio.create_task(
                _collect_public_sse(public_client, session_id, primary_ready, "response.completed")
            )
            await asyncio.wait_for(primary_ready.wait(), timeout=5.0)

            # Park q1 and wait until snapshot reflects it.
            await stream_queue.put(
                {
                    "type": "response.elicitation_request",
                    "elicitation_id": q1,
                    "params": {"mode": "form", "message": "Public SSE prompt"},
                    "sequence_number": 2,
                }
            )
            await poll_until_async(
                lambda: any(
                    p.get("elicitation_id") == q1
                    for p in pending_elicitations.snapshot_for(session_id)
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            # Resolve q1: server returns 202 and clears snapshot while resolved is in flight.
            r1 = await public_client.post(
                f"/v1/sessions/{session_id}/elicitations/{q1}/resolve",
                json={"action": "accept"},
            )
            assert r1.status_code == 202, r1.text
            await asyncio.wait_for(approval_accepted.wait(), timeout=5.0)

            # Reconnect through public GET /v1/sessions/{id}/stream WHILE resolution is in flight.
            reconnect_ready = asyncio.Event()
            sse_reconnect_task = asyncio.create_task(
                _collect_public_sse(
                    public_client, session_id, reconnect_ready, "response.completed"
                )
            )
            await asyncio.wait_for(reconnect_ready.wait(), timeout=5.0)

            # Reconcile snapshot while in flight: card is already cleared, status is resolved.
            snap_inflight = await public_client.get(f"/v1/sessions/{session_id}")
            assert snap_inflight.status_code == 200
            assert snap_inflight.json()["pending_elicitations"] == []
            st_inflight = await public_client.get(f"/v1/sessions/{session_id}/elicitations/{q1}")
            assert st_inflight.status_code == 200
            assert st_inflight.json()["status"] == "resolved"

            # Release the in-flight sequenced resolved event + response.completed.
            allow_emit_resolved.set()
            primary_events = await asyncio.wait_for(sse_primary_task, timeout=5.0)
            reconnect_events = await asyncio.wait_for(sse_reconnect_task, timeout=5.0)
            sse_primary_task = None
            sse_reconnect_task = None

            # Final snapshot remains reconciled with zero pending cards.
            snap_final = await public_client.get(f"/v1/sessions/{session_id}")
            assert snap_final.status_code == 200
            assert snap_final.json()["pending_elicitations"] == []
        finally:
            if relay_handle is not None and not relay_handle.task.done():
                relay_handle.task.cancel()
                await asyncio.gather(relay_handle.task, return_exceptions=True)
            for task in (sse_primary_task, sse_reconnect_task):
                if task is not None and not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            await public_client.aclose()
            await runner_client.aclose()

    for stream_events in (primary_events, reconnect_events):
        resolved = [
            ev
            for ev in stream_events
            if ev.get("type") == "response.elicitation_resolved" and ev.get("elicitation_id") == q1
        ]
        assert len(resolved) == 1, resolved
        assert resolved[0].get("sequence_number") == 3
        assert resolved[0].get("action") == "accept"
