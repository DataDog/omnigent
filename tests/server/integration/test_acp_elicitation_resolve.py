"""Integration tests for ACP elicitation resolution, outage handling, and 409 tombstones."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Callable
from typing import Any, cast

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from starlette.responses import Response, StreamingResponse

from omnigent.db.db_models import workspace_scope
from omnigent.runner import create_runner_app
from omnigent.runtime import pending_elicitations, session_stream
from omnigent.runtime.harnesses._scaffold import HarnessApp, TurnContext
from omnigent.server import acp_elicitation_handoff as _acp_handoff
from omnigent.server import acp_session_settings as _acp_set
from omnigent.server._elicitation_registry import _harness_pre_resolved_elicitations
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
            # Re-park #2 with the same ID WITHOUT emitting #1 resolved first, so
            # attempt.relayed stays False and only the generation guard protects #2.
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

            # Wait deterministically for relay to park #2 BEFORE any resolved event.
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_request"
                    and ev.get("params", {}).get("message") == "Re-parked second prompt"
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )
            assert not any(ev.get("type") == "response.elicitation_resolved" for ev in events)

            # 3. Release answer #1's delayed HTTP ack; attempt.relayed is False,
            # so the generation guard alone must preserve prompt #2 in pending.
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
    assert len(resolved) == 1, resolved
    assert resolved[0].get("action") == "decline"
    assert isinstance(resolved[0].get("sequence_number"), int)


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

            # Hold relay teardown on a gate so the task stays in cancelling() WITH its
            # live stream token still registered throughout r2's ACK; proves the
            # task.cancelling() guard itself forces immediate fallback.
            allow_disconnect_cleanup = asyncio.Event()
            orig_disconnected = _acp_set.on_relay_stream_disconnected

            async def _gated_disconnected(*args: Any, **kwargs: Any) -> None:
                await allow_disconnect_cleanup.wait()
                await orig_disconnected(*args, **kwargs)

            monkeypatch.setattr(_acp_set, "on_relay_stream_disconnected", _gated_disconnected)
            relay_handle.task.cancel()
            assert relay_handle.task.cancelling() > 0
            assert _acp_handoff._live_relay_streams.get(session_id)
            r2 = await client.post(
                f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                json={"action": "decline"},
            )
            assert r2.status_code == 202, r2.text
            # Still cancelling and stream token still registered before cleanup releases.
            assert relay_handle.task.cancelling() > 0
            assert not relay_handle.task.done()
            assert _acp_handoff._live_relay_streams.get(session_id)
            # Fallback published immediately without waiting for disconnect cleanup.
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_resolved"
                    and ev.get("action") == "decline"
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )
            allow_disconnect_cleanup.set()
            await asyncio.gather(relay_handle.task, return_exceptions=True)
            relay_handle = None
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


async def test_acp_fallback_then_same_id_repark_then_late_relay_copy_keeps_new_prompt(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback answer #1 -> same-ID re-park -> late relay frame keeps prompt #2 pending."""
    agent = await create_test_agent(client, "test-acp-fallback-repark-late")
    session_id = await _create_session(client, agent["id"])
    conv_store = SqlAlchemyConversationStore(db_uri)
    eid = "elicit_acp_fallback_repark_01"

    monkeypatch.setattr(sessions_orchestration, "_RELAY_RETRY_INTERVAL_S", 0.01)

    stream_attempt = 0
    drop_first_stream = asyncio.Event()
    entered_second_attempt = asyncio.Event()
    allow_second_heartbeat = asyncio.Event()
    stream_queue_2: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    approval_count = 0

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
                        "params": {"mode": "form", "message": "Prompt 1"},
                    }
                )
                yield f"data: {hb}\n\n"
                yield f"data: {req}\n\n"
                await drop_first_stream.wait()
                return
            entered_second_attempt.set()
            await allow_second_heartbeat.wait()
            hb = json.dumps({"type": "session.heartbeat"})
            yield f"data: {hb}\n\n"
            while True:
                item = await stream_queue_2.get()
                if item is None:
                    yield "data: [DONE]\n\n"
                    return
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @fake_runner.post("/v1/sessions/{sid}/events")
    async def _runner_events(sid: str) -> Response:
        nonlocal approval_count
        assert sid == session_id
        approval_count += 1
        if approval_count == 2:
            await stream_queue_2.put(
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": "accept",
                    "sequence_number": 12,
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

        async def _fake_get_runner_client(*_a: Any, **_k: Any) -> httpx.AsyncClient:
            return runner_client

        monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)
        try:
            events, sub_task, subscribed = _start_stream_collector(session_id)
            await asyncio.wait_for(subscribed.wait(), timeout=2.0)
            relay_handle = sessions_routes._ensure_runner_relay(
                session_id, "runner_fb_repark", runner_client, conv_store
            )
            assert relay_handle is not None
            await asyncio.wait_for(relay_handle.ready.wait(), timeout=5.0)
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_request"
                    and ev.get("params", {}).get("message") == "Prompt 1"
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            # Drop into backoff so answer #1 publishes an ephemeral fallback twin.
            drop_first_stream.set()
            await asyncio.wait_for(entered_second_attempt.wait(), timeout=5.0)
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

            # Reconnect: prompt #2 re-parks with the SAME ID, THEN answer #1's late relay
            # frame arrives. The late frame must be suppressed without clearing prompt #2.
            allow_second_heartbeat.set()
            await stream_queue_2.put(
                {
                    "type": "response.elicitation_request",
                    "elicitation_id": eid,
                    "params": {"mode": "form", "message": "Prompt 2"},
                    "sequence_number": 8,
                }
            )
            await stream_queue_2.put(
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": "accept",
                    "sequence_number": 9,
                }
            )
            await stream_queue_2.put({"type": "test.after_late_copy"})
            await poll_until_async(
                lambda: any(ev.get("type") == "test.after_late_copy" for ev in events),
                timeout_s=5.0,
                interval_s=0.005,
            )

            # Pending count stays 1 (prompt #2 intact) and no duplicate resolved was emitted.
            snap_mid = await client.get(f"/v1/sessions/{session_id}")
            assert snap_mid.status_code == 200
            pending_mid = snap_mid.json()["pending_elicitations"]
            assert len(pending_mid) == 1, pending_mid
            assert pending_mid[0]["params"]["message"] == "Prompt 2"
            resolved_mid = [
                ev
                for ev in events
                if ev.get("type") == "response.elicitation_resolved"
                and ev.get("elicitation_id") == eid
            ]
            assert len(resolved_mid) == 1, resolved_mid

            # Answer prompt #2 (even with the same action) -> relay frame publishes normally.
            r2 = await client.post(
                f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                json={"action": "accept"},
            )
            assert r2.status_code == 202, r2.text
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_resolved"
                    and ev.get("sequence_number") == 12
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )
            await stream_queue_2.put(None)
        finally:
            if relay_handle is not None and not relay_handle.task.done():
                relay_handle.task.cancel()
                await asyncio.gather(relay_handle.task, return_exceptions=True)
            if sub_task is not None and not sub_task.done():
                sub_task.cancel()
                await asyncio.gather(sub_task, return_exceptions=True)
            await runner_client.aclose()

    resolved_final = [
        ev
        for ev in events
        if ev.get("type") == "response.elicitation_resolved" and ev.get("elicitation_id") == eid
    ]
    assert len(resolved_final) == 2, resolved_final
    assert resolved_final[1].get("sequence_number") == 12


async def test_acp_concurrent_resolve_attempts_winner_relayed_before_ack_no_dup_on_drop(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent resolve attempts: if attempt 2 wins and relays before ACK, drop emits 0."""
    agent = await create_test_agent(client, "test-acp-concurrent-resolve")
    session_id = await _create_session(client, agent["id"])
    conv_store = SqlAlchemyConversationStore(db_uri)
    eid = "elicit_acp_concurrent_01"

    stream_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    both_entered = asyncio.Event()
    winner_entered = asyncio.Event()
    loser_finished = asyncio.Event()
    release_winner_ack = asyncio.Event()
    entered_count = 0

    fake_runner = FastAPI()

    @fake_runner.get("/v1/sessions/{sid}/stream")
    async def _runner_stream(sid: str) -> StreamingResponse:
        assert sid == session_id

        async def _gen() -> AsyncIterator[str]:
            hb = json.dumps({"type": "session.heartbeat"})
            yield f"data: {hb}\n\n"
            while True:
                item = await stream_queue.get()
                if item is None:
                    # Bare EOF simulates unexpected relay drop.
                    return
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @fake_runner.post("/v1/sessions/{sid}/events")
    async def _runner_events(sid: str) -> Response:
        nonlocal entered_count
        assert sid == session_id
        entered_count += 1
        my_call = entered_count
        if my_call == 1:
            # Attempt 1 is registered first in _acp_forwarding_attempts and wins.
            winner_entered.set()
            # Wait until identical-action loser (Attempt 2) finishes its 409 cleanup
            # BEFORE relaying the sequenced resolved event, exercising identity removal.
            await loser_finished.wait()
            await stream_queue.put(
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": "accept",
                    "sequence_number": 5,
                }
            )
            await release_winner_ack.wait()
            return Response(
                status_code=204,
                headers={"x-omnigent-acp-elicitation-relayed": "1"},
            )
        # Attempt 2 (identical action='accept') loses and gets 409 first.
        both_entered.set()
        return Response(
            status_code=409,
            content=json.dumps({"error": {"code": "elicitation_already_resolved"}}),
            media_type="application/json",
        )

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
                session_id, "runner_concurrent", runner_client, conv_store
            )
            assert relay_handle is not None
            await asyncio.wait_for(relay_handle.ready.wait(), timeout=5.0)

            await stream_queue.put(
                {
                    "type": "response.elicitation_request",
                    "elicitation_id": eid,
                    "params": {"mode": "form", "message": "Race prompt"},
                    "sequence_number": 2,
                }
            )
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_request"
                    and ev.get("elicitation_id") == eid
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            t1 = asyncio.create_task(
                client.post(
                    f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                    json={"action": "accept"},
                )
            )
            await asyncio.wait_for(winner_entered.wait(), timeout=5.0)
            t2 = asyncio.create_task(
                client.post(
                    f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                    json={"action": "accept"},
                )
            )
            await asyncio.wait_for(both_entered.wait(), timeout=5.0)
            r2 = await asyncio.wait_for(t2, timeout=5.0)
            assert r2.status_code == 409
            # Loser cleanup has completed; now let relay deliver winner's resolved event.
            loser_finished.set()
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_resolved"
                    and ev.get("sequence_number") == 5
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )
            release_winner_ack.set()
            r1 = await asyncio.wait_for(t1, timeout=5.0)
            assert r1.status_code == 202

            # Now drop the relay; attempt 2 must NOT have registered a stale deferral.
            await stream_queue.put(None)
            relay_handle.task.cancel()
            await asyncio.gather(relay_handle.task, return_exceptions=True)
            relay_handle = None
            session_stream.publish(session_id, {"type": "test.after_concurrent_drop"})
            await poll_until_async(
                lambda: any(ev.get("type") == "test.after_concurrent_drop" for ev in events),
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
    assert resolved[0].get("sequence_number") == 5


async def test_acp_active_deferrals_survive_cross_workspace_lru_churn() -> None:
    """Active deferrals and per-workspace LRUs are immune to cross-workspace churn."""
    ws_a_session = "sess_ws_a_churn"
    ws_a_deferred_eid = "elicit_acp_ws_a_deferred"
    ws_a_twin_eid = "elicit_acp_ws_a_twin"
    token_a = _acp_set.next_relay_stream_token()

    ready_a = asyncio.Event()
    ready_a.set()
    hold_a = asyncio.Event()
    task_a = asyncio.create_task(hold_a.wait())

    class _FakeRelay:
        task = task_a
        ready = ready_a

    try:
        with workspace_scope(101):
            _acp_set.mark_relay_stream_connected(ws_a_session, token_a)
            _acp_set.on_acp_elicitation_request(ws_a_session, ws_a_deferred_eid)
            skip = await _acp_set.forward_acp_elicitation_resolve(
                ws_a_session,
                ws_a_deferred_eid,
                action="accept",
                forward=lambda: asyncio.sleep(0, result="relayed"),
                get_relay_handle=lambda: _FakeRelay(),
            )
            assert skip is True
            # Also record a fallback twin in workspace A.
            skip_twin = await _acp_set.forward_acp_elicitation_resolve(
                ws_a_session,
                ws_a_twin_eid,
                action="accept",
                forward=lambda: asyncio.sleep(0, result="relayed"),
                get_relay_handle=lambda: None,
            )
            assert skip_twin is False

        # Heavy churn in workspace B exceeding LRU capacity.
        with workspace_scope(202):
            for idx in range(2500):
                _acp_set.on_acp_elicitation_request("sess_ws_b", f"elicit_acp_churn_{idx}")
                await _acp_set.forward_acp_elicitation_resolve(
                    "sess_ws_b",
                    f"elicit_acp_churn_{idx}",
                    action="accept",
                    forward=lambda: asyncio.sleep(0, result="relayed"),
                    get_relay_handle=lambda: None,
                )

        # Workspace A's active deferral AND fallback twin both survived workspace B churn.
        flushed: list[tuple[str, str, str | None]] = []
        with workspace_scope(101):
            await _acp_set.on_relay_stream_disconnected(
                ws_a_session,
                token_a,
                lambda sid, eid, action=None: flushed.append((sid, eid, action)),
                lambda *_a: None,
                None,
            )
            suppressed_twin = _acp_set.should_suppress_relayed_acp_elicitation_resolved(
                ws_a_session,
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": ws_a_twin_eid,
                    "action": "accept",
                },
            )
        assert flushed == [(ws_a_session, ws_a_deferred_eid, "accept")]
        assert suppressed_twin is True
    finally:
        hold_a.set()
        await asyncio.gather(task_a, return_exceptions=True)


async def test_acp_mid_flush_cancellation_does_not_suppress_unemitted_items() -> None:
    """Disconnect flush publishes live before mirroring; sync errors do not suppress."""
    session_id = "sess_mid_flush_cancel"
    eid_1 = "elicit_acp_flush_item_1"
    eid_2 = "elicit_acp_flush_item_2"
    stream_token = _acp_set.next_relay_stream_token()
    ready_ev = asyncio.Event()
    ready_ev.set()
    hold = asyncio.Event()
    relay_task = asyncio.create_task(hold.wait())

    class _FakeRelay:
        task = relay_task
        ready = ready_ev

    try:
        _acp_set.mark_relay_stream_connected(session_id, stream_token)
        for eid in (eid_1, eid_2):
            _acp_set.on_acp_elicitation_request(session_id, eid)
            skip = await _acp_set.forward_acp_elicitation_resolve(
                session_id,
                eid,
                action="accept",
                forward=lambda: asyncio.sleep(0, result="relayed"),
                get_relay_handle=lambda: _FakeRelay(),
            )
            assert skip is True

        published: list[str] = []
        in_first_ancestor_publish = asyncio.Event()
        release_ancestor_thread = asyncio.Event()
        loop = asyncio.get_running_loop()

        mirrored: list[str] = []
        all_mirrored = asyncio.Event()

        def _blocking_ancestors(_store: Any, _sid: str, eid: str, _act: Any) -> None:
            loop.call_soon_threadsafe(in_first_ancestor_publish.set)
            fut = asyncio.run_coroutine_threadsafe(release_ancestor_thread.wait(), loop)
            fut.result(timeout=5.0)
            mirrored.append(eid)
            if len(mirrored) == 2:
                loop.call_soon_threadsafe(all_mirrored.set)

        flush_task = asyncio.create_task(
            _acp_set.on_relay_stream_disconnected(
                session_id,
                stream_token,
                lambda _sid, eid, action=None: published.append(eid),
                _blocking_ancestors,
                object(),
            )
        )
        await asyncio.wait_for(in_first_ancestor_publish.wait(), timeout=5.0)
        # Both live publishes already completed BEFORE ancestor mirroring awaited.
        assert published == [eid_1, eid_2]
        flush_task.cancel()
        release_ancestor_thread.set()
        with pytest.raises(asyncio.CancelledError):
            await flush_task
        await asyncio.wait_for(all_mirrored.wait(), timeout=5.0)
        assert mirrored == [eid_1, eid_2]

        # Neither item was stranded; both were published live and are suppressed on recovery.
        for eid in (eid_1, eid_2):
            assert (
                _acp_set.should_suppress_relayed_acp_elicitation_resolved(
                    session_id,
                    {
                        "type": "response.elicitation_resolved",
                        "elicitation_id": eid,
                        "action": "accept",
                    },
                )
                is True
            )

        # Synchronous publish failure on item 1 leaves un-emitted item 2 un-suppressed.
        token_err = _acp_set.next_relay_stream_token()
        eid_a = "elicit_acp_sync_err_1"
        eid_b = "elicit_acp_sync_err_2"
        _acp_set.mark_relay_stream_connected(session_id, token_err)
        for eid in (eid_a, eid_b):
            _acp_set.on_acp_elicitation_request(session_id, eid)
            await _acp_set.forward_acp_elicitation_resolve(
                session_id,
                eid,
                action="accept",
                forward=lambda: asyncio.sleep(0, result="relayed"),
                get_relay_handle=lambda: _FakeRelay(),
            )

        def _fail_first(_sid: str, _eid: str, action: Any = None) -> None:
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            await _acp_set.on_relay_stream_disconnected(
                session_id,
                token_err,
                _fail_first,
                lambda *_a: None,
                None,
            )
        assert (
            _acp_set.should_suppress_relayed_acp_elicitation_resolved(
                session_id,
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid_b,
                    "action": "accept",
                },
            )
            is False
        )
    finally:
        hold.set()
        await asyncio.gather(relay_task, return_exceptions=True)


async def test_runner_approval_header_scoped_to_acp_elicitation_ids() -> None:
    """Runner sets x-omnigent-acp-elicitation-relayed only for elicit_acp_* approvals."""
    session_id = "sess_header_scope"
    acp_eid = "elicit_acp_header_yes"
    non_acp_eid = "elicit_policy_header_no"
    scaffold = _StubScaffold()
    harness_app = scaffold.build()
    harness_app.state.conversation_id = session_id

    stream_timeout = httpx.Timeout(30.0, read=None)
    async with _serve_asgi_loopback(harness_app) as harness_url:
        harness_client = httpx.AsyncClient(base_url=harness_url, timeout=stream_timeout)
        runner_app = create_runner_app(
            process_manager=cast(
                Any, _FakeProcessManager(cast(Any, _RecordingHarnessClient(harness_client)))
            ),
            server_client=cast(Any, NullServerClient()),
        )
        async with _serve_asgi_loopback(runner_app) as runner_url:
            runner_client = httpx.AsyncClient(base_url=runner_url, timeout=stream_timeout)
            try:
                await runner_client.post(
                    "/v1/sessions",
                    json={"session_id": session_id, "agent_id": "agent_hdr"},
                )
                ctx = TurnContext(
                    "resp_hdr_scope",
                    asyncio.Queue(),
                    asyncio.Event(),
                    session_id=session_id,
                )
                scaffold._in_flight["resp_hdr_scope"] = ctx
                w_acp = asyncio.create_task(
                    ctx.elicit(
                        acp_eid,
                        ElicitationRequestParams(mode="form", message="ACP"),
                        hold_absolute=True,
                    )
                )
                w_other = asyncio.create_task(
                    ctx.elicit(
                        non_acp_eid,
                        ElicitationRequestParams(mode="form", message="Other"),
                        hold_absolute=True,
                    )
                )
                await poll_until_async(
                    lambda: (
                        acp_eid in ctx._pending_elicitations
                        and non_acp_eid in ctx._pending_elicitations
                    ),
                    timeout_s=5.0,
                    interval_s=0.005,
                )
                r_acp = await runner_client.post(
                    f"/v1/sessions/{session_id}/events",
                    json={"type": "approval", "elicitation_id": acp_eid, "action": "accept"},
                )
                r_other = await runner_client.post(
                    f"/v1/sessions/{session_id}/events",
                    json={
                        "type": "approval",
                        "elicitation_id": non_acp_eid,
                        "action": "accept",
                    },
                )
                await asyncio.wait_for(asyncio.gather(w_acp, w_other), timeout=5.0)
                assert r_acp.status_code == 204
                assert r_acp.headers.get("x-omnigent-acp-elicitation-relayed") == "1"
                assert r_other.status_code == 204
                assert "x-omnigent-acp-elicitation-relayed" not in r_other.headers
            finally:
                scaffold._in_flight.pop("resp_hdr_scope", None)
                await runner_client.aclose()
                await harness_client.aclose()


async def test_acp_stale_fallback_twin_does_not_swallow_new_active_answer() -> None:
    """A stale fallback twin from a dropped relay frame never swallows a new active answer."""
    session_id = "sess_stale_twin_new_answer"
    eid = "elicit_acp_reused_stale_twin"
    stream_token = _acp_set.next_relay_stream_token()
    ready_ev = asyncio.Event()
    ready_ev.set()
    hold = asyncio.Event()
    relay_task = asyncio.create_task(hold.wait())

    class _FakeRelay:
        task = relay_task
        ready = ready_ev

    try:
        # Path A (deferred): answer 1 falls back without relay (frame permanently dropped),
        # same ID re-parks, answer 2 is deferred on healthy relay -> answer 2 MUST publish.
        _acp_set.on_acp_elicitation_request(session_id, eid)
        skip_1 = await _acp_set.forward_acp_elicitation_resolve(
            session_id,
            eid,
            action="accept",
            forward=lambda: asyncio.sleep(0, result="relayed"),
            get_relay_handle=lambda: None,
        )
        assert skip_1 is False
        _acp_set.on_acp_elicitation_request(session_id, eid)
        _acp_set.mark_relay_stream_connected(session_id, stream_token)
        skip_2 = await _acp_set.forward_acp_elicitation_resolve(
            session_id,
            eid,
            action="accept",
            forward=lambda: asyncio.sleep(0, result="relayed"),
            get_relay_handle=lambda: _FakeRelay(),
        )
        assert skip_2 is True
        assert (
            _acp_set.should_suppress_relayed_acp_elicitation_resolved(
                session_id,
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": "accept",
                },
            )
            is False
        )

        # Path B (in-flight): stale fallback twin exists, same ID re-parks, answer 2's
        # sequenced frame arrives WHILE answer 2's forward is still in-flight -> MUST publish.
        skip_3 = await _acp_set.forward_acp_elicitation_resolve(
            session_id,
            eid,
            action="accept",
            forward=lambda: asyncio.sleep(0, result="relayed"),
            get_relay_handle=lambda: None,
        )
        assert skip_3 is False
        _acp_set.on_acp_elicitation_request(session_id, eid)
        entered_forward = asyncio.Event()
        release_forward = asyncio.Event()

        async def _held_forward() -> _acp_set.AcpForwardOutcome:
            entered_forward.set()
            await release_forward.wait()
            return "relayed"

        in_flight_task = asyncio.create_task(
            _acp_set.forward_acp_elicitation_resolve(
                session_id,
                eid,
                action="accept",
                forward=_held_forward,
                get_relay_handle=lambda: _FakeRelay(),
            )
        )
        await asyncio.wait_for(entered_forward.wait(), timeout=5.0)
        assert (
            _acp_set.should_suppress_relayed_acp_elicitation_resolved(
                session_id,
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": "accept",
                },
            )
            is False
        )
        release_forward.set()
        assert await asyncio.wait_for(in_flight_task, timeout=5.0) is True
    finally:
        hold.set()
        await asyncio.gather(relay_task, return_exceptions=True)


async def test_acp_active_attempt_not_superseded_by_4096_unrelated_requests() -> None:
    """4,096+ unrelated same-workspace requests during a held ACK never supersede it."""
    session_id = "sess_no_gen_eviction"
    target_eid = "elicit_acp_held_ack_target"
    stream_token = _acp_set.next_relay_stream_token()
    ready_ev = asyncio.Event()
    ready_ev.set()
    hold = asyncio.Event()
    relay_task = asyncio.create_task(hold.wait())

    class _FakeRelay:
        task = relay_task
        ready = ready_ev

    entered_forward = asyncio.Event()
    release_forward = asyncio.Event()

    async def _held_forward() -> _acp_set.AcpForwardOutcome:
        entered_forward.set()
        await release_forward.wait()
        return "relayed"

    try:
        _acp_set.mark_relay_stream_connected(session_id, stream_token)
        _acp_set.on_acp_elicitation_request(session_id, target_eid)
        resolve_task = asyncio.create_task(
            _acp_set.forward_acp_elicitation_resolve(
                session_id,
                target_eid,
                action="accept",
                forward=_held_forward,
                get_relay_handle=lambda: _FakeRelay(),
            )
        )
        await asyncio.wait_for(entered_forward.wait(), timeout=5.0)
        # Fire >4096 unrelated ACP requests in the same workspace while ACK is held.
        for idx in range(4200):
            _acp_set.on_acp_elicitation_request(session_id, f"elicit_acp_unrelated_{idx}")
        release_forward.set()
        skip = await asyncio.wait_for(resolve_task, timeout=5.0)
        assert skip is True
        # Verify the deferral actually registered (not silently dropped as superseded).
        flushed: list[tuple[str, str, str | None]] = []
        await _acp_set.on_relay_stream_disconnected(
            session_id,
            stream_token,
            lambda sid, eid, action=None: flushed.append((sid, eid, action)),
            lambda *_a: None,
            None,
        )
        assert flushed == [(session_id, target_eid, "accept")]
    finally:
        hold.set()
        await asyncio.gather(relay_task, return_exceptions=True)


async def test_acp_disconnect_flush_claims_one_by_one_without_clobbering_replacement_relay() -> (
    None
):
    """Old disconnect flush claims one entry at a time so replacement relay state is safe."""
    session_id = "sess_one_by_one_flush"
    eid_1 = "elicit_acp_flush_first"
    eid_2 = "elicit_acp_flush_second"
    token_1 = _acp_set.next_relay_stream_token()
    token_2 = _acp_set.next_relay_stream_token()
    ready_ev = asyncio.Event()
    ready_ev.set()
    hold = asyncio.Event()
    relay_task = asyncio.create_task(hold.wait())

    class _FakeRelay:
        task = relay_task
        ready = ready_ev

    try:
        _acp_set.mark_relay_stream_connected(session_id, token_1)
        for eid in (eid_1, eid_2):
            _acp_set.on_acp_elicitation_request(session_id, eid)
            skip = await _acp_set.forward_acp_elicitation_resolve(
                session_id,
                eid,
                action="accept",
                forward=lambda: asyncio.sleep(0, result="relayed"),
                get_relay_handle=lambda: _FakeRelay(),
            )
            assert skip is True

        published_by_old_flush: list[str] = []
        in_first_mirror = asyncio.Event()
        release_first_mirror = asyncio.Event()
        loop = asyncio.get_running_loop()

        def _blocking_ancestors(_store: Any, _sid: str, _eid: str, _act: Any) -> None:
            loop.call_soon_threadsafe(in_first_mirror.set)
            fut = asyncio.run_coroutine_threadsafe(release_first_mirror.wait(), loop)
            fut.result(timeout=5.0)

        old_flush_task = asyncio.create_task(
            _acp_set.on_relay_stream_disconnected(
                session_id,
                token_1,
                lambda _sid, eid, action=None: published_by_old_flush.append(eid),
                _blocking_ancestors,
                object(),
            )
        )
        await asyncio.wait_for(in_first_mirror.wait(), timeout=5.0)

        # While old flush is blocked mirroring eid_1, a replacement relay connects,
        # re-parks eid_2, and defers a new resolution for eid_2 under token_2.
        _acp_set.mark_relay_stream_connected(session_id, token_2)
        _acp_set.on_acp_elicitation_request(session_id, eid_2)
        skip_new = await _acp_set.forward_acp_elicitation_resolve(
            session_id,
            eid_2,
            action="decline",
            forward=lambda: asyncio.sleep(0, result="relayed"),
            get_relay_handle=lambda: _FakeRelay(),
        )
        assert skip_new is True

        # Release old flush; token_1 already completed its synchronous live publishes
        # before mirroring and must NOT clobber eid_2's new deferral owned by token_2.
        release_first_mirror.set()
        await asyncio.wait_for(old_flush_task, timeout=5.0)
        assert published_by_old_flush == [eid_1, eid_2]

        # token_2's deferral for eid_2 survived intact and flushes only when token_2 drops.
        published_by_new_flush: list[tuple[str, str | None]] = []
        await _acp_set.on_relay_stream_disconnected(
            session_id,
            token_2,
            lambda _sid, eid, action=None: published_by_new_flush.append((eid, action)),
            lambda *_a: None,
            None,
        )
        assert published_by_new_flush == [(eid_2, "decline")]
    finally:
        hold.set()
        await asyncio.gather(relay_task, return_exceptions=True)


async def test_acp_resolve_read_timeout_fails_503_and_delivers_late_relay_frame(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ReadTimeout returns 503 without premature resolve, then delivers a late relay frame once."""
    agent = await create_test_agent(client, "test-acp-read-timeout")
    session_id = await _create_session(client, agent["id"])
    conv_store = SqlAlchemyConversationStore(db_uri)
    eid = "elicit_acp_read_timeout_01"

    stream_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    fake_runner = FastAPI()

    @fake_runner.get("/v1/sessions/{sid}/stream")
    async def _runner_stream(sid: str) -> StreamingResponse:
        assert sid == session_id

        async def _gen() -> AsyncIterator[str]:
            hb = json.dumps({"type": "session.heartbeat"})
            yield f"data: {hb}\n\n"
            while True:
                item = await stream_queue.get()
                if item is None:
                    return
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    class _TimeoutOnApprovalPostClient:
        """Delegates stream GETs to real runner client, raises ReadTimeout on approval POST."""

        def __init__(self, inner: httpx.AsyncClient) -> None:
            self._inner = inner

        def stream(self, *args: Any, **kwargs: Any) -> Any:
            return self._inner.stream(*args, **kwargs)

        async def post(self, url: str, *args: Any, **kwargs: Any) -> httpx.Response:
            if url.endswith("/events"):
                raise httpx.ReadTimeout("simulated approval ack timeout")
            return await self._inner.post(url, *args, **kwargs)

        async def aclose(self) -> None:
            await self._inner.aclose()

    stream_timeout = httpx.Timeout(30.0, read=None)
    relay_handle = None
    sub_task: asyncio.Task[None] | None = None
    async with _serve_asgi_loopback(fake_runner) as runner_url:
        raw_runner = httpx.AsyncClient(base_url=runner_url, timeout=stream_timeout)
        runner_client = _TimeoutOnApprovalPostClient(raw_runner)

        async def _fake_get_runner_client(*_a: Any, **_k: Any) -> Any:
            return runner_client

        monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)
        try:
            events, sub_task, subscribed = _start_stream_collector(session_id)
            await asyncio.wait_for(subscribed.wait(), timeout=2.0)
            relay_handle = sessions_routes._ensure_runner_relay(
                session_id, "runner_timeout", cast(Any, runner_client), conv_store
            )
            assert relay_handle is not None
            await asyncio.wait_for(relay_handle.ready.wait(), timeout=5.0)

            await stream_queue.put(
                {
                    "type": "response.elicitation_request",
                    "elicitation_id": eid,
                    "params": {"mode": "form", "message": "Timeout prompt"},
                    "sequence_number": 2,
                }
            )
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_request"
                    and ev.get("elicitation_id") == eid
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            # POST /resolve hits ReadTimeout -> returns 503 and emits no premature resolved event.
            resp = await client.post(
                f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                json={"action": "accept"},
            )
            assert resp.status_code == 503, resp.text
            assert resp.json()["error"]["code"] == "runner_unavailable"
            session_stream.publish(session_id, {"type": "test.after_read_timeout_flush"})
            await poll_until_async(
                lambda: any(ev.get("type") == "test.after_read_timeout_flush" for ev in events),
                timeout_s=5.0,
                interval_s=0.005,
            )
            assert not any(
                ev.get("type") == "response.elicitation_resolved"
                and ev.get("elicitation_id") == eid
                for ev in events
            )
            assert pending_elicitations.lookup(eid, conversation_id=session_id) is not None

            # Runner actually accepted it and later relays the sequenced resolved frame.
            await stream_queue.put(
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": "accept",
                    "sequence_number": 4,
                }
            )
            await stream_queue.put(
                {
                    "type": "response.output_text.delta",
                    "delta": "after-timeout",
                    "sequence_number": 5,
                }
            )
            await poll_until_async(
                lambda: any(ev.get("type") == "response.output_text.delta" for ev in events),
                timeout_s=5.0,
                interval_s=0.005,
            )
        finally:
            await stream_queue.put(None)
            if relay_handle is not None and not relay_handle.task.done():
                relay_handle.task.cancel()
                await asyncio.gather(relay_handle.task, return_exceptions=True)
            if sub_task is not None and not sub_task.done():
                sub_task.cancel()
                await asyncio.gather(sub_task, return_exceptions=True)
            await runner_client.aclose()

    live_resolved = [
        ev
        for ev in events
        if ev.get("type") == "response.elicitation_resolved" and ev.get("elicitation_id") == eid
    ]
    assert len(live_resolved) == 1, live_resolved
    assert live_resolved[0].get("action") == "accept"
    # Elicitation state and session snapshot reflect the single resolved prompt.
    st = await client.get(f"/v1/sessions/{session_id}/elicitations/{eid}")
    assert st.status_code == 200
    assert st.json()["status"] == "resolved"
    snap = await client.get(f"/v1/sessions/{session_id}")
    assert snap.status_code == 200
    assert snap.json()["pending_elicitations"] == []


async def test_acp_delayed_different_action_frame_consumes_twin_without_claiming_new_attempt() -> (
    None
):
    """Delayed answer-1 frame with different action consumes twin, never claims answer-2."""
    session_id = "sess_diff_action_twin"
    eid = "elicit_acp_diff_action_01"
    stream_token = _acp_set.next_relay_stream_token()
    ready_ev = asyncio.Event()
    ready_ev.set()
    hold = asyncio.Event()
    relay_task = asyncio.create_task(hold.wait())

    class _FakeRelay:
        task = relay_task
        ready = ready_ev

    try:
        # Part A (in-flight): answer 1 ('accept') fell back, re-parked, answer 2 ('decline')
        # is in-flight when delayed 'accept' frame from answer 1 arrives.
        _acp_set.on_acp_elicitation_request(session_id, eid)
        skip_1 = await _acp_set.forward_acp_elicitation_resolve(
            session_id,
            eid,
            action="accept",
            forward=lambda: asyncio.sleep(0, result="relayed"),
            get_relay_handle=lambda: None,
        )
        assert skip_1 is False
        _acp_set.on_acp_elicitation_request(session_id, eid)
        _acp_set.mark_relay_stream_connected(session_id, stream_token)
        entered_decline = asyncio.Event()
        release_decline = asyncio.Event()

        async def _held_decline() -> _acp_set.AcpForwardOutcome:
            entered_decline.set()
            await release_decline.wait()
            return "relayed"

        decline_task = asyncio.create_task(
            _acp_set.forward_acp_elicitation_resolve(
                session_id,
                eid,
                action="decline",
                forward=_held_decline,
                get_relay_handle=lambda: _FakeRelay(),
            )
        )
        await asyncio.wait_for(entered_decline.wait(), timeout=5.0)
        # Delayed 'accept' frame from answer 1 must be suppressed (consumes accept twin)
        # and must NOT mark answer 2's 'decline' attempt as relayed.
        assert (
            _acp_set.should_suppress_relayed_acp_elicitation_resolved(
                session_id,
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": "accept",
                },
            )
            is True
        )
        release_decline.set()
        assert await asyncio.wait_for(decline_task, timeout=5.0) is True
        # Answer 2's own 'decline' frame now arrives and publishes normally.
        assert (
            _acp_set.should_suppress_relayed_acp_elicitation_resolved(
                session_id,
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": "decline",
                },
            )
            is False
        )

        # Part B (deferred): answer 1 ('accept') fell back, re-parked, answer 2 ('decline')
        # is already deferred when delayed 'accept' arrives -> twin consumed, deferral intact.
        skip_b1 = await _acp_set.forward_acp_elicitation_resolve(
            session_id,
            eid,
            action="accept",
            forward=lambda: asyncio.sleep(0, result="relayed"),
            get_relay_handle=lambda: None,
        )
        assert skip_b1 is False
        _acp_set.on_acp_elicitation_request(session_id, eid)
        skip_b2 = await _acp_set.forward_acp_elicitation_resolve(
            session_id,
            eid,
            action="decline",
            forward=lambda: asyncio.sleep(0, result="relayed"),
            get_relay_handle=lambda: _FakeRelay(),
        )
        assert skip_b2 is True
        assert (
            _acp_set.should_suppress_relayed_acp_elicitation_resolved(
                session_id,
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": "accept",
                },
            )
            is True
        )
        # Deferral for 'decline' is still intact and flushes on disconnect.
        flushed: list[tuple[str, str | None]] = []
        await _acp_set.on_relay_stream_disconnected(
            session_id,
            stream_token,
            lambda _sid, eid_out, action=None: flushed.append((eid_out, action)),
            lambda *_a: None,
            None,
        )
        assert flushed == [(eid, "decline")]
    finally:
        hold.set()
        await asyncio.gather(relay_task, return_exceptions=True)


async def test_acp_bare_204_loser_skips_fallback_when_sibling_active() -> None:
    """A losing bare-204 (not_relayed) resolve skips fallback while a sibling owns the key."""
    session_id = "sess_bare_204_sibling"
    eid = "elicit_acp_sibling_loser"
    stream_token = _acp_set.next_relay_stream_token()
    ready_ev = asyncio.Event()
    ready_ev.set()
    hold = asyncio.Event()
    relay_task = asyncio.create_task(hold.wait())

    class _FakeRelay:
        task = relay_task
        ready = ready_ev

    try:
        _acp_set.mark_relay_stream_connected(session_id, stream_token)
        _acp_set.on_acp_elicitation_request(session_id, eid)
        entered_winner = asyncio.Event()
        release_winner = asyncio.Event()

        async def _winner_forward() -> _acp_set.AcpForwardOutcome:
            entered_winner.set()
            await release_winner.wait()
            return "relayed"

        winner_task = asyncio.create_task(
            _acp_set.forward_acp_elicitation_resolve(
                session_id,
                eid,
                action="accept",
                forward=_winner_forward,
                get_relay_handle=lambda: _FakeRelay(),
            )
        )
        await asyncio.wait_for(entered_winner.wait(), timeout=5.0)

        # Case A: sibling attempt is in-flight -> bare 204 loser skips ephemeral fallback.
        loser_inflight_skip = await _acp_set.forward_acp_elicitation_resolve(
            session_id,
            eid,
            action="decline",
            forward=lambda: asyncio.sleep(0, result="not_relayed"),
            get_relay_handle=lambda: _FakeRelay(),
        )
        assert loser_inflight_skip is True

        release_winner.set()
        assert await asyncio.wait_for(winner_task, timeout=5.0) is True

        # Case B: sibling deferral is active -> bare 204 loser also skips ephemeral fallback.
        loser_deferred_skip = await _acp_set.forward_acp_elicitation_resolve(
            session_id,
            eid,
            action="decline",
            forward=lambda: asyncio.sleep(0, result="not_relayed"),
            get_relay_handle=lambda: _FakeRelay(),
        )
        assert loser_deferred_skip is True
    finally:
        hold.set()
        await asyncio.gather(relay_task, return_exceptions=True)


@pytest.mark.parametrize("late_relay_action", ["accept", "decline"])
async def test_acp_bare_204_success_publishes_when_overlapping_sibling_fails_502(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
    late_relay_action: str,
) -> None:
    """A bare 204 resolves once if its held sibling fails 502, deduping either late action."""
    agent = await create_test_agent(client, f"test-acp-bare-204-sibling-502-{late_relay_action}")
    session_id = await _create_session(client, agent["id"])
    conv_store = SqlAlchemyConversationStore(db_uri)
    eid = f"elicit_acp_bare_204_sibling_502_{late_relay_action}"

    stream_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    sibling_b_entered = asyncio.Event()
    release_sibling_b = asyncio.Event()
    fake_runner = FastAPI()

    @fake_runner.get("/v1/sessions/{sid}/stream")
    async def _runner_stream(sid: str) -> StreamingResponse:
        assert sid == session_id

        async def _gen() -> AsyncIterator[str]:
            hb = json.dumps({"type": "session.heartbeat"})
            yield f"data: {hb}\n\n"
            while True:
                item = await stream_queue.get()
                if item is None:
                    return
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @fake_runner.post("/v1/sessions/{sid}/events")
    async def _runner_events(sid: str, body: dict[str, Any]) -> Response:
        assert sid == session_id
        action = (body.get("data") or {}).get("action")
        if action == "decline":
            sibling_b_entered.set()
            await release_sibling_b.wait()
            return Response(
                status_code=502,
                content=json.dumps({"error": {"code": "harness_forward_failed"}}),
                media_type="application/json",
            )
        # Confirmed headerless 204 (not_relayed) for sibling A ("accept").
        return Response(status_code=204)

    stream_timeout = httpx.Timeout(30.0, read=None)
    relay_handle = None
    sub_task: asyncio.Task[None] | None = None
    sibling_b_task: asyncio.Task[httpx.Response] | None = None
    async with _serve_asgi_loopback(fake_runner) as runner_url:
        runner_client = httpx.AsyncClient(base_url=runner_url, timeout=stream_timeout)

        async def _fake_get_runner_client(*_a: Any, **_k: Any) -> httpx.AsyncClient:
            return runner_client

        monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)
        try:
            events, sub_task, subscribed = _start_stream_collector(session_id)
            await asyncio.wait_for(subscribed.wait(), timeout=2.0)
            relay_handle = sessions_routes._ensure_runner_relay(
                session_id, "runner_bare204_502", runner_client, conv_store
            )
            assert relay_handle is not None
            await asyncio.wait_for(relay_handle.ready.wait(), timeout=5.0)

            await stream_queue.put(
                {
                    "type": "response.elicitation_request",
                    "elicitation_id": eid,
                    "params": {"mode": "form", "message": "Overlapping bare-204 prompt"},
                    "sequence_number": 2,
                }
            )
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_request"
                    and ev.get("elicitation_id") == eid
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            # Hold sibling B ("decline") inside the runner POST.
            sibling_b_task = asyncio.create_task(
                client.post(
                    f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                    json={"action": "decline"},
                )
            )
            await asyncio.wait_for(sibling_b_entered.wait(), timeout=5.0)

            # Complete sibling A ("accept") with a headerless 204 -> 202 Accepted.
            resp_a = await client.post(
                f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                json={"action": "accept"},
            )
            assert resp_a.status_code == 202, resp_a.text

            # Release sibling B to fail with 502 -> 503 runner_unavailable, while
            # sibling A's confirmed verdict is published so the card never strands.
            release_sibling_b.set()
            resp_b = await asyncio.wait_for(sibling_b_task, timeout=5.0)
            assert resp_b.status_code == 503, resp_b.text
            assert resp_b.json()["error"]["code"] == "runner_unavailable"

            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_resolved"
                    and ev.get("elicitation_id") == eid
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )
            # Whether a late relay copy carries sibling A's action or sibling B's, suppress it.
            await stream_queue.put(
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": late_relay_action,
                    "sequence_number": 4,
                }
            )
            await stream_queue.put(
                {"type": "response.output_text.delta", "delta": "done", "sequence_number": 5}
            )
            await poll_until_async(
                lambda: any(ev.get("type") == "response.output_text.delta" for ev in events),
                timeout_s=5.0,
                interval_s=0.005,
            )
        finally:
            release_sibling_b.set()
            if sibling_b_task is not None and not sibling_b_task.done():
                await asyncio.gather(sibling_b_task, return_exceptions=True)
            await stream_queue.put(None)
            if relay_handle is not None and not relay_handle.task.done():
                relay_handle.task.cancel()
                await asyncio.gather(relay_handle.task, return_exceptions=True)
            if sub_task is not None and not sub_task.done():
                sub_task.cancel()
                await asyncio.gather(sub_task, return_exceptions=True)
            await runner_client.aclose()

    live_resolved = [
        ev
        for ev in events
        if ev.get("type") == "response.elicitation_resolved" and ev.get("elicitation_id") == eid
    ]
    assert len(live_resolved) == 1, live_resolved
    assert live_resolved[0].get("action") == "accept"
    st = await client.get(f"/v1/sessions/{session_id}/elicitations/{eid}")
    assert st.status_code == 200
    assert st.json()["status"] == "resolved"
    snap = await client.get(f"/v1/sessions/{session_id}")
    assert snap.status_code == 200
    assert snap.json()["pending_elicitations"] == []


async def test_acp_resolve_502_fails_503_and_delivers_late_relay_frame(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runner 502 returns 503 without premature resolve, then delivers a late relay frame once."""
    agent = await create_test_agent(client, "test-acp-502-unknown")
    session_id = await _create_session(client, agent["id"])
    conv_store = SqlAlchemyConversationStore(db_uri)
    eid = "elicit_acp_502_unknown_01"

    stream_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    fake_runner = FastAPI()

    @fake_runner.get("/v1/sessions/{sid}/stream")
    async def _runner_stream(sid: str) -> StreamingResponse:
        assert sid == session_id

        async def _gen() -> AsyncIterator[str]:
            hb = json.dumps({"type": "session.heartbeat"})
            yield f"data: {hb}\n\n"
            while True:
                item = await stream_queue.get()
                if item is None:
                    return
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @fake_runner.post("/v1/sessions/{sid}/events")
    async def _runner_events(sid: str) -> Response:
        assert sid == session_id
        return Response(
            status_code=502,
            content=json.dumps({"error": {"code": "harness_forward_failed"}}),
            media_type="application/json",
        )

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
                session_id, "runner_502", runner_client, conv_store
            )
            assert relay_handle is not None
            await asyncio.wait_for(relay_handle.ready.wait(), timeout=5.0)

            await stream_queue.put(
                {
                    "type": "response.elicitation_request",
                    "elicitation_id": eid,
                    "params": {"mode": "form", "message": "502 prompt"},
                    "sequence_number": 2,
                }
            )
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_request"
                    and ev.get("elicitation_id") == eid
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            # Runner returns 502 -> returns 503 and emits no premature resolved event.
            resp = await client.post(
                f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                json={"action": "accept"},
            )
            assert resp.status_code == 503, resp.text
            assert resp.json()["error"]["code"] == "runner_unavailable"
            session_stream.publish(session_id, {"type": "test.after_502_flush"})
            await poll_until_async(
                lambda: any(ev.get("type") == "test.after_502_flush" for ev in events),
                timeout_s=5.0,
                interval_s=0.005,
            )
            assert not any(
                ev.get("type") == "response.elicitation_resolved"
                and ev.get("elicitation_id") == eid
                for ev in events
            )
            assert pending_elicitations.lookup(eid, conversation_id=session_id) is not None

            # Harness actually accepted it before the 502 and later relays the sequenced frame.
            await stream_queue.put(
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": "accept",
                    "sequence_number": 4,
                }
            )
            await stream_queue.put(
                {"type": "response.output_text.delta", "delta": "after-502", "sequence_number": 5}
            )
            await poll_until_async(
                lambda: any(ev.get("type") == "response.output_text.delta" for ev in events),
                timeout_s=5.0,
                interval_s=0.005,
            )
        finally:
            await stream_queue.put(None)
            if relay_handle is not None and not relay_handle.task.done():
                relay_handle.task.cancel()
                await asyncio.gather(relay_handle.task, return_exceptions=True)
            if sub_task is not None and not sub_task.done():
                sub_task.cancel()
                await asyncio.gather(sub_task, return_exceptions=True)
            await runner_client.aclose()

    live_resolved = [
        ev
        for ev in events
        if ev.get("type") == "response.elicitation_resolved" and ev.get("elicitation_id") == eid
    ]
    assert len(live_resolved) == 1, live_resolved
    assert live_resolved[0].get("action") == "accept"
    st = await client.get(f"/v1/sessions/{session_id}/elicitations/{eid}")
    assert st.status_code == 200
    assert st.json()["status"] == "resolved"


@pytest.mark.parametrize("failure_mode", ["read_timeout", "http_502"])
async def test_acp_resolve_timeout_or_502_then_repark_suppresses_old_resolution(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    """Late frame from a timed-out/502 resolve must never clear a newer same-ID park."""
    agent = await create_test_agent(client, f"test-acp-repark-after-{failure_mode}")
    session_id = await _create_session(client, agent["id"])
    conv_store = SqlAlchemyConversationStore(db_uri)
    eid = f"elicit_acp_repark_{failure_mode}"

    stream_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    fail_next_post = True
    fake_runner = FastAPI()

    @fake_runner.get("/v1/sessions/{sid}/stream")
    async def _runner_stream(sid: str) -> StreamingResponse:
        assert sid == session_id

        async def _gen() -> AsyncIterator[str]:
            hb = json.dumps({"type": "session.heartbeat"})
            yield f"data: {hb}\n\n"
            while True:
                item = await stream_queue.get()
                if item is None:
                    return
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @fake_runner.post("/v1/sessions/{sid}/events")
    async def _runner_events(sid: str) -> Response:
        nonlocal fail_next_post
        assert sid == session_id
        if fail_next_post and failure_mode == "http_502":
            fail_next_post = False
            return Response(
                status_code=502,
                content=json.dumps({"error": {"code": "harness_forward_failed"}}),
                media_type="application/json",
            )
        return Response(
            status_code=204,
            headers={"x-omnigent-acp-elicitation-relayed": "1"},
        )

    class _FirstPostTimeoutClient:
        def __init__(self, inner: httpx.AsyncClient) -> None:
            self._inner = inner

        def stream(self, *args: Any, **kwargs: Any) -> Any:
            return self._inner.stream(*args, **kwargs)

        async def post(self, url: str, *args: Any, **kwargs: Any) -> httpx.Response:
            nonlocal fail_next_post
            if fail_next_post and failure_mode == "read_timeout" and url.endswith("/events"):
                fail_next_post = False
                raise httpx.ReadTimeout("simulated approval ack timeout")
            return await self._inner.post(url, *args, **kwargs)

        async def aclose(self) -> None:
            await self._inner.aclose()

    stream_timeout = httpx.Timeout(30.0, read=None)
    relay_handle = None
    sub_task: asyncio.Task[None] | None = None
    async with _serve_asgi_loopback(fake_runner) as runner_url:
        raw_runner = httpx.AsyncClient(base_url=runner_url, timeout=stream_timeout)
        runner_client = _FirstPostTimeoutClient(raw_runner)

        async def _fake_get_runner_client(*_a: Any, **_k: Any) -> Any:
            return runner_client

        monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)
        try:
            events, sub_task, subscribed = _start_stream_collector(session_id)
            await asyncio.wait_for(subscribed.wait(), timeout=2.0)
            relay_handle = sessions_routes._ensure_runner_relay(
                session_id, f"runner_repark_{failure_mode}", cast(Any, runner_client), conv_store
            )
            assert relay_handle is not None
            await asyncio.wait_for(relay_handle.ready.wait(), timeout=5.0)

            # Original prompt seq 2.
            await stream_queue.put(
                {
                    "type": "response.elicitation_request",
                    "elicitation_id": eid,
                    "params": {"mode": "form", "message": "Original prompt"},
                    "sequence_number": 2,
                }
            )
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_request"
                    and ev.get("params", {}).get("message") == "Original prompt"
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            # First resolve fails ambiguously with 503 runner_unavailable.
            resp_1 = await client.post(
                f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                json={"action": "accept"},
            )
            assert resp_1.status_code == 503, resp_1.text
            assert resp_1.json()["error"]["code"] == "runner_unavailable"

            # Newer same-ID prompt seq 3 parks before the old resolution arrives.
            await stream_queue.put(
                {
                    "type": "response.elicitation_request",
                    "elicitation_id": eid,
                    "params": {"mode": "form", "message": "Newer prompt"},
                    "sequence_number": 3,
                }
            )
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_request"
                    and ev.get("params", {}).get("message") == "Newer prompt"
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            # Old resolution seq 4 from the timed-out/502 attempt arrives -> must be suppressed.
            await stream_queue.put(
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": "accept",
                    "sequence_number": 4,
                }
            )
            await stream_queue.put(
                {
                    "type": "response.output_text.delta",
                    "delta": "after-stale-resolved",
                    "sequence_number": 5,
                }
            )
            await poll_until_async(
                lambda: any(ev.get("delta") == "after-stale-resolved" for ev in events),
                timeout_s=5.0,
                interval_s=0.005,
            )

            assert not any(
                ev.get("type") == "response.elicitation_resolved"
                and ev.get("elicitation_id") == eid
                for ev in events
            )
            snap_pending = await client.get(f"/v1/sessions/{session_id}")
            assert snap_pending.status_code == 200
            pending_cards = snap_pending.json()["pending_elicitations"]
            assert len(pending_cards) == 1, pending_cards
            assert pending_cards[0]["elicitation_id"] == eid
            assert pending_cards[0]["params"]["message"] == "Newer prompt"

            # Answering the newer prompt still resolves cleanly with a single sequenced event.
            resp_2 = await client.post(
                f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                json={"action": "decline"},
            )
            assert resp_2.status_code == 202, resp_2.text
            await stream_queue.put(
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": "decline",
                    "sequence_number": 6,
                }
            )
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_resolved"
                    and ev.get("elicitation_id") == eid
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )
        finally:
            await stream_queue.put(None)
            if relay_handle is not None and not relay_handle.task.done():
                relay_handle.task.cancel()
                await asyncio.gather(relay_handle.task, return_exceptions=True)
            if sub_task is not None and not sub_task.done():
                sub_task.cancel()
                await asyncio.gather(sub_task, return_exceptions=True)
            await runner_client.aclose()

    live_resolved = [
        ev
        for ev in events
        if ev.get("type") == "response.elicitation_resolved" and ev.get("elicitation_id") == eid
    ]
    assert len(live_resolved) == 1, live_resolved
    assert live_resolved[0].get("action") == "decline"
    assert live_resolved[0].get("sequence_number") == 6
    snap_done = await client.get(f"/v1/sessions/{session_id}")
    assert snap_done.status_code == 200
    assert snap_done.json()["pending_elicitations"] == []


@pytest.mark.parametrize("failure_mode", ["read_timeout", "http_502"])
@pytest.mark.parametrize("with_unrelated_churn", [False, True], ids=["direct", "after_churn"])
async def test_acp_resolve_timeout_or_502_then_verbatim_replay_delivers_authoritative_resolution(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
    with_unrelated_churn: bool,
) -> None:
    """Verbatim reconnect replay keeps an authoritative late resolution deliverable."""
    suffix = "churn" if with_unrelated_churn else "direct"
    agent = await create_test_agent(client, f"test-acp-verbatim-replay-{failure_mode}-{suffix}")
    session_id = await _create_session(client, agent["id"])
    conv_store = SqlAlchemyConversationStore(db_uri)
    eid = f"elicit_acp_verbatim_replay_{failure_mode}_{suffix}"

    stream_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    fake_runner = FastAPI()

    @fake_runner.get("/v1/sessions/{sid}/stream")
    async def _runner_stream(sid: str) -> StreamingResponse:
        assert sid == session_id

        async def _gen() -> AsyncIterator[str]:
            hb = json.dumps({"type": "session.heartbeat"})
            yield f"data: {hb}\n\n"
            while True:
                item = await stream_queue.get()
                if item is None:
                    return
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @fake_runner.post("/v1/sessions/{sid}/events")
    async def _runner_events(sid: str) -> Response:
        assert sid == session_id
        return Response(
            status_code=502,
            content=json.dumps({"error": {"code": "harness_forward_failed"}}),
            media_type="application/json",
        )

    class _TimeoutPostClient:
        def __init__(self, inner: httpx.AsyncClient) -> None:
            self._inner = inner

        def stream(self, *args: Any, **kwargs: Any) -> Any:
            return self._inner.stream(*args, **kwargs)

        async def post(self, url: str, *args: Any, **kwargs: Any) -> httpx.Response:
            if failure_mode == "read_timeout" and url.endswith("/events"):
                raise httpx.ReadTimeout("simulated approval ack timeout")
            return await self._inner.post(url, *args, **kwargs)

        async def aclose(self) -> None:
            await self._inner.aclose()

    original_request = {
        "type": "response.elicitation_request",
        "elicitation_id": eid,
        "params": {"mode": "form", "message": "Original prompt"},
        "sequence_number": 2,
    }
    stream_timeout = httpx.Timeout(30.0, read=None)
    relay_handle = None
    sub_task: asyncio.Task[None] | None = None
    async with _serve_asgi_loopback(fake_runner) as runner_url:
        raw_runner = httpx.AsyncClient(base_url=runner_url, timeout=stream_timeout)
        runner_client = _TimeoutPostClient(raw_runner)

        async def _fake_get_runner_client(*_a: Any, **_k: Any) -> Any:
            return runner_client

        monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)
        try:
            events, sub_task, subscribed = _start_stream_collector(session_id)
            await asyncio.wait_for(subscribed.wait(), timeout=2.0)
            relay_handle = sessions_routes._ensure_runner_relay(
                session_id, f"runner_replay_{failure_mode}", cast(Any, runner_client), conv_store
            )
            assert relay_handle is not None
            await asyncio.wait_for(relay_handle.ready.wait(), timeout=5.0)

            # Original request seq 2.
            await stream_queue.put(dict(original_request))
            await poll_until_async(
                lambda: (
                    sum(
                        1
                        for ev in events
                        if ev.get("type") == "response.elicitation_request"
                        and ev.get("elicitation_id") == eid
                    )
                    == 1
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            # Resolve fails ambiguously with 503 runner_unavailable.
            resp = await client.post(
                f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
                json={"action": "accept"},
            )
            assert resp.status_code == 503, resp.text
            assert resp.json()["error"]["code"] == "runner_unavailable"

            if with_unrelated_churn:
                # Register 2,500 unrelated requests in the same workspace before replay;
                # unrelated traffic must never evict or desync this prompt's replay identity.
                for idx in range(2500):
                    other_eid = f"elicit_acp_churn_{suffix}_{idx}"
                    _acp_set.on_acp_elicitation_request(
                        session_id,
                        other_eid,
                        {
                            "type": "response.elicitation_request",
                            "elicitation_id": other_eid,
                            "params": {"mode": "form", "message": f"Churn {idx}"},
                            "sequence_number": idx + 100,
                        },
                    )

            # Verbatim reconnect replay of seq 2 (same ID, params, and sequence_number).
            await stream_queue.put(dict(original_request))
            await poll_until_async(
                lambda: (
                    sum(
                        1
                        for ev in events
                        if ev.get("type") == "response.elicitation_request"
                        and ev.get("elicitation_id") == eid
                    )
                    == 2
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            # Authoritative resolution seq 4 arrives -> must be delivered once (not swallowed).
            await stream_queue.put(
                {
                    "type": "response.elicitation_resolved",
                    "elicitation_id": eid,
                    "action": "accept",
                    "sequence_number": 4,
                }
            )
            await stream_queue.put(
                {
                    "type": "response.output_text.delta",
                    "delta": "after-verbatim-replay-resolved",
                    "sequence_number": 5,
                }
            )
            await poll_until_async(
                lambda: any(ev.get("delta") == "after-verbatim-replay-resolved" for ev in events),
                timeout_s=5.0,
                interval_s=0.005,
            )
        finally:
            await stream_queue.put(None)
            if relay_handle is not None and not relay_handle.task.done():
                relay_handle.task.cancel()
                await asyncio.gather(relay_handle.task, return_exceptions=True)
            if sub_task is not None and not sub_task.done():
                sub_task.cancel()
                await asyncio.gather(sub_task, return_exceptions=True)
            await runner_client.aclose()

    live_resolved = [
        ev
        for ev in events
        if ev.get("type") == "response.elicitation_resolved" and ev.get("elicitation_id") == eid
    ]
    assert len(live_resolved) == 1, live_resolved
    assert live_resolved[0].get("action") == "accept"
    assert live_resolved[0].get("sequence_number") == 4
    snap = await client.get(f"/v1/sessions/{session_id}")
    assert snap.status_code == 200
    assert snap.json()["pending_elicitations"] == []


async def test_acp_deferred_resolve_cleared_by_newer_same_id_repark_before_disconnect(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A newer same-ID prompt after a deferred resolve clears the stale deferral on disconnect."""
    agent = await create_test_agent(client, "test-acp-deferred-repark-disconnect")
    session_id = await _create_session(client, agent["id"])
    conv_store = SqlAlchemyConversationStore(db_uri)
    eid = "elicit_acp_deferred_repark_disconnect"

    stream_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    fake_runner = FastAPI()

    @fake_runner.get("/v1/sessions/{sid}/stream")
    async def _runner_stream(sid: str) -> StreamingResponse:
        assert sid == session_id

        async def _gen() -> AsyncIterator[str]:
            hb = json.dumps({"type": "session.heartbeat"})
            yield f"data: {hb}\n\n"
            while True:
                item = await stream_queue.get()
                if item is None:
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

    disconnect_flushed = asyncio.Event()
    orig_disconnected = _acp_set.on_relay_stream_disconnected

    async def _observe_disconnected(*args: Any, **kwargs: Any) -> None:
        try:
            await orig_disconnected(*args, **kwargs)
        finally:
            disconnect_flushed.set()

    monkeypatch.setattr(_acp_set, "on_relay_stream_disconnected", _observe_disconnected)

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
                session_id, "runner_deferred_repark", runner_client, conv_store
            )
            assert relay_handle is not None
            await asyncio.wait_for(relay_handle.ready.wait(), timeout=5.0)

            # Publish seq 2 "Original" and confirm accept as relayed (deferred; pending cleared).
            await stream_queue.put(
                {
                    "type": "response.elicitation_request",
                    "elicitation_id": eid,
                    "params": {"mode": "form", "message": "Original"},
                    "sequence_number": 2,
                }
            )
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_request"
                    and ev.get("params", {}).get("message") == "Original"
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
            assert pending_elicitations.lookup(eid, conversation_id=session_id) is None

            # Publish seq 3 "Replacement" with the same ID (previous_event is absent).
            await stream_queue.put(
                {
                    "type": "response.elicitation_request",
                    "elicitation_id": eid,
                    "params": {"mode": "form", "message": "Replacement"},
                    "sequence_number": 3,
                }
            )
            await poll_until_async(
                lambda: any(
                    ev.get("type") == "response.elicitation_request"
                    and ev.get("params", {}).get("message") == "Replacement"
                    for ev in events
                ),
                timeout_s=5.0,
                interval_s=0.005,
            )

            # Drop the relay stream -> stale deferral from seq 2 must NOT flush onto seq 3.
            await stream_queue.put(None)
            await asyncio.wait_for(disconnect_flushed.wait(), timeout=5.0)
            session_stream.publish(session_id, {"type": "test.after_disconnect_flush"})
            await poll_until_async(
                lambda: any(ev.get("type") == "test.after_disconnect_flush" for ev in events),
                timeout_s=5.0,
                interval_s=0.005,
            )
        finally:
            await stream_queue.put(None)
            if relay_handle is not None and not relay_handle.task.done():
                relay_handle.task.cancel()
                await asyncio.gather(relay_handle.task, return_exceptions=True)
            if sub_task is not None and not sub_task.done():
                sub_task.cancel()
                await asyncio.gather(sub_task, return_exceptions=True)
            await runner_client.aclose()

    assert not any(
        ev.get("type") == "response.elicitation_resolved" and ev.get("elicitation_id") == eid
        for ev in events
    )
    pending_entry = pending_elicitations.lookup(eid, conversation_id=session_id)
    assert pending_entry is not None
    assert pending_entry[1]["params"]["message"] == "Replacement"
    snap = await client.get(f"/v1/sessions/{session_id}")
    assert snap.status_code == 200
    pending_cards = snap.json()["pending_elicitations"]
    assert len(pending_cards) == 1, pending_cards
    assert pending_cards[0]["elicitation_id"] == eid
    assert pending_cards[0]["params"]["message"] == "Replacement"


async def test_acp_concurrent_winner_settled_skips_loser_bare_204_and_502_fallback() -> None:
    """Settled prompt marks all concurrent attempts so bare-204/502 losers skip fallback."""
    session_id = "sess_settled_loser"
    stream_token = _acp_set.next_relay_stream_token()
    ready_ev = asyncio.Event()
    ready_ev.set()
    hold = asyncio.Event()
    relay_task = asyncio.create_task(hold.wait())

    class _FakeRelay:
        task = relay_task
        ready = ready_ev

    try:
        _acp_set.mark_relay_stream_connected(session_id, stream_token)
        for loser_outcome in ("not_relayed", "unknown"):
            eid = f"elicit_acp_settled_{loser_outcome}"
            _acp_set.on_acp_elicitation_request(session_id, eid)
            winner_entered = asyncio.Event()
            winner_release = asyncio.Event()
            loser_entered = asyncio.Event()
            loser_release = asyncio.Event()

            async def _winner_fwd(
                ev_in: asyncio.Event = winner_entered,
                ev_out: asyncio.Event = winner_release,
            ) -> _acp_set.AcpForwardOutcome:
                ev_in.set()
                await ev_out.wait()
                return "relayed"

            async def _loser_fwd(
                ev_in: asyncio.Event = loser_entered,
                ev_out: asyncio.Event = loser_release,
                out: _acp_set.AcpForwardOutcome = loser_outcome,
            ) -> _acp_set.AcpForwardOutcome:
                ev_in.set()
                await ev_out.wait()
                return out

            winner_task = asyncio.create_task(
                _acp_set.forward_acp_elicitation_resolve(
                    session_id,
                    eid,
                    action="accept",
                    forward=_winner_fwd,
                    get_relay_handle=lambda: _FakeRelay(),
                )
            )
            loser_task = asyncio.create_task(
                _acp_set.forward_acp_elicitation_resolve(
                    session_id,
                    eid,
                    action="decline",
                    forward=_loser_fwd,
                    get_relay_handle=lambda: _FakeRelay(),
                )
            )
            await asyncio.wait_for(winner_entered.wait(), timeout=5.0)
            await asyncio.wait_for(loser_entered.wait(), timeout=5.0)

            # Winning 'accept' frame arrives on relay before either HTTP ack completes.
            assert (
                _acp_set.should_suppress_relayed_acp_elicitation_resolved(
                    session_id,
                    {
                        "type": "response.elicitation_resolved",
                        "elicitation_id": eid,
                        "action": "accept",
                    },
                )
                is False
            )
            winner_release.set()
            assert await asyncio.wait_for(winner_task, timeout=5.0) is True

            # Winner is already gone; loser returns bare-204 or 502 and must skip fallback.
            loser_release.set()
            assert await asyncio.wait_for(loser_task, timeout=5.0) is True

            # Disconnect-fallback winner ordering: winner defers, relay disconnects and
            # publishes fallback, then concurrent loser returns bare-204 or 502 -> skip.
            token_dc = _acp_set.next_relay_stream_token()
            _acp_set.mark_relay_stream_connected(session_id, token_dc)
            dc_eid = f"elicit_acp_dc_settled_{loser_outcome}"
            _acp_set.on_acp_elicitation_request(session_id, dc_eid)
            dc_loser_entered = asyncio.Event()
            dc_loser_release = asyncio.Event()

            async def _dc_loser_fwd(
                ev_in: asyncio.Event = dc_loser_entered,
                ev_out: asyncio.Event = dc_loser_release,
                out: _acp_set.AcpForwardOutcome = loser_outcome,
            ) -> _acp_set.AcpForwardOutcome:
                ev_in.set()
                await ev_out.wait()
                return out

            dc_loser_task = asyncio.create_task(
                _acp_set.forward_acp_elicitation_resolve(
                    session_id,
                    dc_eid,
                    action="decline",
                    forward=_dc_loser_fwd,
                    get_relay_handle=lambda: _FakeRelay(),
                )
            )
            await asyncio.wait_for(dc_loser_entered.wait(), timeout=5.0)
            assert (
                await _acp_set.forward_acp_elicitation_resolve(
                    session_id,
                    dc_eid,
                    action="accept",
                    forward=lambda: asyncio.sleep(0, result="relayed"),
                    get_relay_handle=lambda: _FakeRelay(),
                )
                is True
            )
            dc_published: list[tuple[str, str | None]] = []
            await _acp_set.on_relay_stream_disconnected(
                session_id,
                token_dc,
                lambda _sid, eid_out, action=None, out=dc_published: out.append((eid_out, action)),
                lambda *_a: None,
                None,
            )
            assert dc_published == [(dc_eid, "accept")]
            dc_loser_release.set()
            assert await asyncio.wait_for(dc_loser_task, timeout=5.0) is True
    finally:
        hold.set()
        await asyncio.gather(relay_task, return_exceptions=True)


async def test_acp_disconnect_cancel_mid_mirror_completes_all_ancestor_mirrors() -> None:
    """Canceling disconnect flush mid-mirror still finishes mirroring every published item."""
    session_id = "sess_cancel_mirror_complete"
    eid_1 = "elicit_acp_mirror_1"
    eid_2 = "elicit_acp_mirror_2"
    stream_token = _acp_set.next_relay_stream_token()
    ready_ev = asyncio.Event()
    ready_ev.set()
    hold = asyncio.Event()
    relay_task = asyncio.create_task(hold.wait())

    class _FakeRelay:
        task = relay_task
        ready = ready_ev

    try:
        _acp_set.mark_relay_stream_connected(session_id, stream_token)
        for eid in (eid_1, eid_2):
            _acp_set.on_acp_elicitation_request(session_id, eid)
            assert (
                await _acp_set.forward_acp_elicitation_resolve(
                    session_id,
                    eid,
                    action="accept",
                    forward=lambda: asyncio.sleep(0, result="relayed"),
                    get_relay_handle=lambda: _FakeRelay(),
                )
                is True
            )

        published: list[str] = []
        mirrored: list[tuple[str, Any]] = []
        in_first_mirror = asyncio.Event()
        release_first_mirror = asyncio.Event()
        both_mirrored = asyncio.Event()
        loop = asyncio.get_running_loop()

        def _ancestor_mirror(_store: Any, _sid: str, eid: str, act: Any) -> None:
            if eid == eid_1:
                loop.call_soon_threadsafe(in_first_mirror.set)
                fut = asyncio.run_coroutine_threadsafe(release_first_mirror.wait(), loop)
                fut.result(timeout=5.0)
            mirrored.append((eid, act))
            if len(mirrored) == 2:
                loop.call_soon_threadsafe(both_mirrored.set)

        flush_task = asyncio.create_task(
            _acp_set.on_relay_stream_disconnected(
                session_id,
                stream_token,
                lambda _sid, eid, action=None: published.append(eid),
                _ancestor_mirror,
                object(),
            )
        )
        await asyncio.wait_for(in_first_mirror.wait(), timeout=5.0)
        flush_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await flush_task

        release_first_mirror.set()
        await asyncio.wait_for(both_mirrored.wait(), timeout=5.0)
        assert published == [eid_1, eid_2]
        assert mirrored == [(eid_1, "accept"), (eid_2, "accept")]
    finally:
        hold.set()
        await asyncio.gather(relay_task, return_exceptions=True)


def _publish_acp_request(session_id: str, eid: str) -> None:
    session_stream.publish(
        session_id,
        {
            "type": "response.elicitation_request",
            "elicitation_id": eid,
            "params": {"mode": "form", "message": "Confirm"},
        },
    )


async def _post_answer(
    client: httpx.AsyncClient,
    session_id: str,
    eid: str,
    endpoint: str,
    *,
    action: str = "accept",
    content: dict[str, Any] | None = None,
) -> httpx.Response:
    verdict: dict[str, Any] = {"action": action}
    if content is not None:
        verdict["content"] = content
    if endpoint == "resolve_url":
        return await client.post(
            f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
            json=verdict,
        )
    return await client.post(
        f"/v1/sessions/{session_id}/events",
        json={"type": "approval", "data": {"elicitation_id": eid, **verdict}},
    )


class _SessionEventCollector:
    """Live session_stream subscriber with a deterministic FIFO drain fence."""

    def __init__(self, session_id: str) -> None:
        self._session_id = session_id
        self.events: list[dict[str, Any]] = []
        self._drain_seq = 0
        self._drain_waiters: dict[int, asyncio.Event] = {}

    def handle(self, ev: dict[str, Any]) -> None:
        if ev.get("type") == "_test_drain":
            token = ev.get("token")
            if isinstance(token, int) and token in self._drain_waiters:
                self._drain_waiters.pop(token).set()
            return
        self.events.append(ev)

    async def drain(self) -> None:
        self._drain_seq += 1
        token = self._drain_seq
        seen = asyncio.Event()
        self._drain_waiters[token] = seen
        session_stream.publish(self._session_id, {"type": "_test_drain", "token": token})
        await asyncio.wait_for(seen.wait(), timeout=2.0)


@contextlib.asynccontextmanager
async def _collect_session_events(session_id: str) -> AsyncIterator[_SessionEventCollector]:
    collector = _SessionEventCollector(session_id)
    ready = asyncio.Event()

    async def _reader() -> None:
        async for ev in session_stream.subscribe(session_id, ready_event={"type": "_test_ready"}):
            if ev.get("type") == "_test_ready":
                ready.set()
                continue
            collector.handle(ev)

    task = asyncio.create_task(_reader())
    await asyncio.wait_for(ready.wait(), timeout=2.0)
    try:
        yield collector
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


class _FailingRunnerClient:
    """Stub runner client that raises a transport exception on POST."""

    def __init__(self, exc_factory: Callable[[], Exception]) -> None:
        self._exc_factory = exc_factory

    async def post(self, _url: str, **_kwargs: Any) -> httpx.Response:
        raise self._exc_factory()


class _StaticResponseRunnerClient:
    """Stub runner client returning a fixed HTTP response on POST."""

    def __init__(self, status_code: int, body: dict[str, Any]) -> None:
        self._status_code = status_code
        self._body = body

    async def post(self, _url: str, **_kwargs: Any) -> httpx.Response:
        return httpx.Response(self._status_code, json=self._body)


@pytest.mark.parametrize("endpoint", ["resolve_url", "events"])
@pytest.mark.parametrize(
    ("outage", "had_pending_in_memory", "expected_log_detail"),
    [
        pytest.param(
            lambda: _FailingRunnerClient(lambda: ConnectionError("tunnel closed")),
            True,
            None,
            id="disconnect_connection_error",
        ),
        pytest.param(
            lambda: _FailingRunnerClient(lambda: httpx.ConnectError("connect failed")),
            True,
            None,
            id="disconnect_httpx_connect_error",
        ),
        pytest.param(lambda: None, True, "no runner", id="no_runner_pending_in_memory"),
        pytest.param(lambda: None, False, "no runner", id="no_runner_empty_pending"),
    ],
)
async def test_runner_outage_keeps_acp_elicitation_pending_and_recovers(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    endpoint: str,
    outage: Callable[[], Any],
    had_pending_in_memory: bool,
    expected_log_detail: str | None,
) -> None:
    """Runner disconnect or absence returns 503, keeps prompt pending, and recovers."""
    agent = await create_test_agent(
        client, f"test-acp-outage-{endpoint}-{int(had_pending_in_memory)}"
    )
    session_id = await _create_session(client, agent["id"])

    scaffold = _StubScaffold()
    ctx = TurnContext(
        "resp_acp_outage",
        asyncio.Queue(),
        asyncio.Event(),
        session_id=session_id,
        on_acp_elicitation_settled=scaffold._record_settled_acp_elicitation,
    )
    scaffold._in_flight["resp_acp_outage"] = ctx
    runner_client, harness_client, _recording = _build_runner_bridge(scaffold, session_id)

    outage_client = outage()

    async def _outage_get_runner_client(*_args: Any, **_kwargs: Any) -> Any:
        return outage_client

    monkeypatch.setattr(sessions_routes, "_get_runner_client", _outage_get_runner_client)

    eid = f"elicit_acp_outage_{endpoint}_{int(had_pending_in_memory)}"
    elicit_task: asyncio.Task[ElicitationResult] | None = None
    try:
        elicit_task = asyncio.create_task(
            ctx.elicit(
                eid,
                ElicitationRequestParams(mode="form", message="Confirm"),
                hold_absolute=True,
            )
        )
        await poll_until_async(
            lambda: eid in ctx._pending_elicitations,
            timeout_s=2.0,
            interval_s=0.005,
        )
        if had_pending_in_memory:
            _publish_acp_request(session_id, eid)

        async with _collect_session_events(session_id) as collector:
            with caplog.at_level(logging.WARNING):
                resp = await _post_answer(
                    client,
                    session_id,
                    eid,
                    endpoint,
                    action="accept",
                    content={"answer": "yes"},
                )
            await collector.drain()

            assert resp.status_code == 503, resp.text
            assert resp.json()["error"]["code"] == "runner_unavailable"
            assert any(
                "Approval forward failed" in rec.getMessage()
                and (
                    expected_log_detail is None or expected_log_detail in rec.getMessage().lower()
                )
                for rec in caplog.records
            )
            assert not any(
                ev.get("type") == "response.elicitation_resolved" for ev in collector.events
            )
            if had_pending_in_memory:
                assert pending_elicitations.lookup(eid, conversation_id=session_id) is not None
            assert eid not in _harness_pre_resolved_elicitations
            assert not elicit_task.done()

            # Runner reconnects and replays the same elicit_acp_* request; answering now succeeds.
            async def _live_get_runner_client(*_args: Any, **_kwargs: Any) -> httpx.AsyncClient:
                return runner_client

            monkeypatch.setattr(sessions_routes, "_get_runner_client", _live_get_runner_client)
            _publish_acp_request(session_id, eid)

            retry = await _post_answer(
                client,
                session_id,
                eid,
                endpoint,
                action="accept",
                content={"answer": "yes"},
            )
            assert retry.status_code == 202, retry.text
            result = await asyncio.wait_for(elicit_task, timeout=2.0)
            assert result == ElicitationResult(action="accept", content={"answer": "yes"})
            await collector.drain()
            resolved_events = [
                ev
                for ev in collector.events
                if ev.get("type") == "response.elicitation_resolved"
                and ev.get("elicitation_id") == eid
            ]
            assert len(resolved_events) == 1
            assert resolved_events[0].get("action") == "accept"
            assert pending_elicitations.lookup(eid, conversation_id=session_id) is None
    finally:
        pending_elicitations.resolve(session_id, eid)
        _harness_pre_resolved_elicitations.pop(eid, None)
        if elicit_task is not None and not elicit_task.done():
            elicit_task.cancel()
            await asyncio.gather(elicit_task, return_exceptions=True)
        await runner_client.aclose()
        await harness_client.aclose()


@pytest.mark.parametrize(
    ("runner_status", "runner_body", "expected_status", "expected_code"),
    [
        pytest.param(
            307,
            {"detail": "temporary redirect"},
            503,
            "runner_unavailable",
            id="307_redirect",
        ),
        pytest.param(503, {"error": "no_harness"}, 503, "runner_unavailable", id="503_no_harness"),
        pytest.param(
            502,
            {"error": "harness_forward_failed"},
            503,
            "runner_unavailable",
            id="502_forward_failed",
        ),
        pytest.param(
            409,
            {"error": "no_live_harness"},
            503,
            "runner_unavailable",
            id="409_no_live_harness",
        ),
        pytest.param(
            404,
            {"error": {"code": "not_found", "message": "not found"}},
            404,
            "not_found",
            id="404_not_found",
        ),
    ],
)
async def test_runner_non_2xx_keeps_acp_elicitation_pending(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    runner_status: int,
    runner_body: dict[str, Any],
    expected_status: int,
    expected_code: str,
) -> None:
    """Non-2xx runner responses abort without emitting response.elicitation_resolved."""
    agent = await create_test_agent(client, f"test-acp-non2xx-{runner_status}")
    session_id = await _create_session(client, agent["id"])
    eid = f"elicit_acp_non2xx_{runner_status}"
    stub_client = _StaticResponseRunnerClient(runner_status, runner_body)

    async def _stub_get_runner_client(*_args: Any, **_kwargs: Any) -> Any:
        return stub_client

    monkeypatch.setattr(sessions_routes, "_get_runner_client", _stub_get_runner_client)
    _publish_acp_request(session_id, eid)

    try:
        async with _collect_session_events(session_id) as collector:
            with caplog.at_level(logging.WARNING):
                resp = await _post_answer(client, session_id, eid, "resolve_url", action="accept")
            await collector.drain()

            assert resp.status_code == expected_status, resp.text
            assert resp.json()["error"]["code"] == expected_code
            assert any("Approval forward failed" in rec.getMessage() for rec in caplog.records)
            assert not any(
                ev.get("type") == "response.elicitation_resolved" for ev in collector.events
            )
            assert pending_elicitations.lookup(eid, conversation_id=session_id) is not None
            assert eid not in _harness_pre_resolved_elicitations
    finally:
        pending_elicitations.resolve(session_id, eid)
        _harness_pre_resolved_elicitations.pop(eid, None)


async def test_no_runner_on_wrong_replica_returns_wrong_replica(
    app: FastAPI,
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Missing runner whose host lives on another replica returns 503 wrong_replica."""
    agent = await create_test_agent(client, "test-acp-wrong-replica")
    session_id = await _create_session(client, agent["id"])
    remote_host_id = "a" * 32
    SqlAlchemyConversationStore(db_uri).set_host_id(
        session_id,
        remote_host_id,
        workspace="/tmp/other-replica-ws",
    )
    monkeypatch.setattr(
        app.state.runner_router,
        "host_is_on_another_replica",
        lambda host_id: host_id == remote_host_id,
    )

    async def _missing_get_runner_client(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(sessions_routes, "_get_runner_client", _missing_get_runner_client)

    eid = "elicit_acp_wrong_replica_01"
    _publish_acp_request(session_id, eid)
    try:
        async with _collect_session_events(session_id) as collector:
            with caplog.at_level(logging.WARNING):
                resp = await _post_answer(client, session_id, eid, "resolve_url", action="accept")
            await collector.drain()

            assert resp.status_code == 503, resp.text
            assert resp.json()["error"]["code"] == "wrong_replica"
            assert any("Approval forward failed" in rec.getMessage() for rec in caplog.records)
            assert not any(
                ev.get("type") == "response.elicitation_resolved" for ev in collector.events
            )
            assert pending_elicitations.lookup(eid, conversation_id=session_id) is not None
            assert eid not in _harness_pre_resolved_elicitations
    finally:
        pending_elicitations.resolve(session_id, eid)
        _harness_pre_resolved_elicitations.pop(eid, None)


async def test_acp_stop_at_turn_start_emits_single_numbered_resolved_and_cancelled(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop racing turn-start elicitation emits numbered resolved(cancel), cancelled, and idle."""
    agent = await create_test_agent(client, "test-acp-stop-turn-start-race")
    session_id = await _create_session(client, agent["id"])
    conv_store = SqlAlchemyConversationStore(db_uri)
    eid = "elicit_acp_turn_start_srv_1"

    class _CancelAwareElicitingScaffold(_ElicitingStubScaffold):
        async def _handle_interrupt_event(self) -> Response:
            for ctx in list(self._in_flight.values()):
                for pending_id in list(ctx._pending_elicitations):
                    ctx.set_elicitation_settle_reason(pending_id, None)
                    ctx._complete_elicitation(pending_id, ElicitationResult(action="cancel"))
            return await super()._handle_interrupt_event()

    scaffold = _CancelAwareElicitingScaffold([eid])
    harness_app = scaffold.build()
    harness_app.state.conversation_id = session_id

    stream_started = asyncio.Event()
    release_stream = asyncio.Event()
    card_observed_by_runner = asyncio.Event()

    class _TurnStartRaceProxy(_RecordingHarnessClient):
        def __init__(self, inner: httpx.AsyncClient) -> None:
            super().__init__(inner)
            self._interrupt_calls = 0

        def stream(self, method: str, url: str, **kwargs: Any) -> Any:
            outer = self

            @contextlib.asynccontextmanager
            async def _delayed_stream() -> AsyncIterator[httpx.Response]:
                stream_started.set()
                await release_stream.wait()
                async with outer._inner.stream(method, url, **kwargs) as resp:
                    yield resp

            return _delayed_stream()

        async def post(self, url: str, **kwargs: Any) -> httpx.Response:
            payload = kwargs.get("json")
            if isinstance(payload, dict) and payload.get("type") == "interrupt":
                self._interrupt_calls += 1
                if self._interrupt_calls == 1:
                    # Simulate Stop hitting the harness before _in_flight registration (404),
                    # while the in-flight message POST arrives and parks the elicitation.
                    release_stream.set()
                    await asyncio.wait_for(card_observed_by_runner.wait(), timeout=5.0)
                    return httpx.Response(404)
            return await super().post(url, **kwargs)

    stream_timeout = httpx.Timeout(30.0, read=None)
    relay_handle = None
    sub_task: asyncio.Task[None] | None = None
    async with _serve_asgi_loopback(harness_app) as harness_url:
        harness_client = httpx.AsyncClient(base_url=harness_url, timeout=stream_timeout)
        from omnigent.spec.types import AgentSpec, ExecutorSpec

        acp_spec = AgentSpec(spec_version=1, name="opted-acp", executor=ExecutorSpec(type="acp"))

        async def _acp_spec_resolver(_aid: str, _sid: str | None = None) -> AgentSpec:
            return acp_spec

        proxy_harness = _TurnStartRaceProxy(harness_client)
        runner_app = create_runner_app(
            process_manager=cast(Any, _FakeProcessManager(cast(Any, proxy_harness))),
            spec_resolver=_acp_spec_resolver,
            server_client=cast(Any, NullServerClient()),
        )
        async with _serve_asgi_loopback(runner_app) as runner_url:
            runner_client = httpx.AsyncClient(base_url=runner_url, timeout=stream_timeout)

            async def _fake_get_runner_client(*_args: Any, **_kwargs: Any) -> httpx.AsyncClient:
                return runner_client

            monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)
            try:
                init_resp = await runner_client.post(
                    "/v1/sessions",
                    json={
                        "session_id": session_id,
                        "agent_id": agent["id"],
                        "harness_override": "acp",
                        "_omnigent_acp_extensions": ["com.example/demo@1"],
                    },
                )
                assert init_resp.status_code in (200, 201), init_resp.text

                relay_handle = sessions_routes._ensure_runner_relay(
                    session_id,
                    "runner_test_stop_turn_start",
                    runner_client,
                    conv_store,
                )
                assert relay_handle is not None
                await asyncio.wait_for(relay_handle.ready.wait(), timeout=5.0)

                live_events, sub_task, subscribed = _start_stream_collector(session_id)
                await asyncio.wait_for(subscribed.wait(), timeout=2.0)

                saw_server_pending = False

                async def _watch_pending_registration() -> None:
                    nonlocal saw_server_pending
                    await poll_until_async(
                        lambda: (
                            bool(runner_app.state.acp_elicitation_ledger.pending(session_id))
                            and pending_elicitations.lookup(eid, conversation_id=session_id)
                            is not None
                        ),
                        timeout_s=5.0,
                        interval_s=0.005,
                    )
                    saw_server_pending = True
                    card_observed_by_runner.set()

                watcher = asyncio.create_task(_watch_pending_registration())
                try:
                    start_resp = await runner_client.post(
                        f"/v1/sessions/{session_id}/events",
                        json={
                            "type": "message",
                            "role": "user",
                            "model": "test-agent",
                            "content": [{"type": "input_text", "text": "reissue"}],
                            "harness": "acp",
                        },
                    )
                    assert start_resp.status_code == 202, start_resp.text
                    await asyncio.wait_for(stream_started.wait(), timeout=5.0)

                    # Send plain Stop through the real server interrupt route.
                    stop_resp = await client.post(
                        f"/v1/sessions/{session_id}/events",
                        json={"type": "interrupt"},
                    )
                    assert stop_resp.status_code == 202, stop_resp.text
                    await asyncio.wait_for(watcher, timeout=5.0)
                finally:
                    if not watcher.done():
                        watcher.cancel()
                        await asyncio.gather(watcher, return_exceptions=True)

                await poll_until_async(
                    lambda: any(
                        ev.get("type") == "session.status" and ev.get("status") == "idle"
                        for ev in live_events
                    ),
                    timeout_s=5.0,
                    interval_s=0.01,
                )

                resolved = [
                    ev
                    for ev in live_events
                    if ev.get("type") == "response.elicitation_resolved"
                    and ev.get("elicitation_id") == eid
                ]
                cancelled = [ev for ev in live_events if ev.get("type") == "response.cancelled"]
                assert len(resolved) == 1, f"Expected 1 resolved event, got {live_events}"
                assert isinstance(resolved[0].get("sequence_number"), int)
                assert resolved[0].get("action") == "cancel"
                assert resolved[0].get("reason") is None
                assert len(cancelled) == 1, f"Expected 1 response.cancelled, got {live_events}"
                assert isinstance(cancelled[0].get("sequence_number"), int)
                assert resolved[0]["sequence_number"] < cancelled[0]["sequence_number"]
                assert saw_server_pending, "Card never reached server pending_elicitations index"
                assert pending_elicitations.snapshot_for(session_id) == []

                snap = await client.get(f"/v1/sessions/{session_id}")
                assert snap.status_code == 200
                assert snap.json()["pending_elicitations"] == []
            finally:
                if relay_handle is not None and not relay_handle.task.done():
                    relay_handle.task.cancel()
                    await asyncio.gather(relay_handle.task, return_exceptions=True)
                if sub_task is not None and not sub_task.done():
                    sub_task.cancel()
                    await asyncio.gather(sub_task, return_exceptions=True)
                release_stream.set()
                for ctx in list(scaffold._in_flight.values()):
                    ctx.cancelled.set()
                    ctx._cancel_pending()
                await runner_client.aclose()
                await harness_client.aclose()
