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

from omnigent.runner import create_runner_app
from omnigent.runtime import pending_elicitations, session_stream
from omnigent.runtime.harnesses._scaffold import HarnessApp, TurnContext
from omnigent.server.routes import sessions as sessions_routes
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
        await asyncio.sleep(0.05)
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
            await asyncio.sleep(0.02)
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


async def test_late_resolved_does_not_swallow_reparked_elicitation_resolution(
    client: httpx.AsyncClient,
) -> None:
    """A late resolved copy from answer #1 must never swallow answer #2 after re-park."""
    agent = await create_test_agent(client, "test-repark-same-id")
    session_id = await _create_session(client, agent["id"])
    eid = "elicit_repark_same_id"

    events, sub_task, subscribed = _start_stream_collector(session_id)
    await asyncio.wait_for(subscribed.wait(), timeout=2.0)
    try:
        # 1. Open question #1.
        session_stream.publish(
            session_id,
            {
                "type": "response.elicitation_request",
                "elicitation_id": eid,
                "params": {"mode": "form", "message": "First prompt"},
            },
        )
        # 2. Answer #1.
        r1 = await client.post(
            f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
            json={"action": "accept"},
        )
        assert r1.status_code == 202, r1.text
        # 3. Re-park with the same elicitation_id before a late copy from answer #1 arrives.
        session_stream.publish(
            session_id,
            {
                "type": "response.elicitation_request",
                "elicitation_id": eid,
                "params": {"mode": "form", "message": "Re-parked prompt"},
            },
        )
        # 4. Late resolved copy from answer #1 arrives.
        session_stream.publish(
            session_id,
            {
                "type": "response.elicitation_resolved",
                "elicitation_id": eid,
                "action": "accept",
            },
        )
        # 5. User answers the re-parked question #2 with a distinct verdict.
        r2 = await client.post(
            f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
            json={"action": "decline"},
        )
        assert r2.status_code == 202, r2.text
        await asyncio.sleep(0.02)
    finally:
        sub_task.cancel()
        await asyncio.gather(sub_task, return_exceptions=True)

    resolved_actions = [
        ev.get("action")
        for ev in events
        if ev.get("type") == "response.elicitation_resolved" and ev.get("elicitation_id") == eid
    ]
    assert resolved_actions[-1] == "decline", resolved_actions
