"""Integration tests for ACP elicitation 409 tombstones vs non-ACP 404 preservation."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from typing import Any, cast

import httpx
import pytest

from omnigent.runner import create_runner_app
from omnigent.runtime import session_stream
from omnigent.runtime.harnesses._scaffold import HarnessApp, TurnContext
from omnigent.server.routes import sessions as sessions_routes
from omnigent.server.schemas import (
    CreateResponseRequest,
    ElicitationRequestParams,
    ElicitationResult,
)
from omnigent.stores.conversation_store.sqlalchemy_store import (
    SqlAlchemyConversationStore,
)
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


class _RecordingHarnessClient:
    """Proxy over the real HarnessApp AsyncClient recording forwarded events and statuses."""

    def __init__(self, inner: httpx.AsyncClient) -> None:
        self._inner = inner
        self.sent_events: list[dict[str, Any]] = []
        self.statuses: list[tuple[int, dict[str, Any] | None]] = []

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


class _QueueRelayClient:
    """Streaming runner client feeding real HarnessApp queue events into _relay_runner_stream."""

    def __init__(self, event_queue: asyncio.Queue[Any]) -> None:
        self._queue = event_queue
        self._seq = 30

    @contextlib.asynccontextmanager
    async def stream(self, _method: str, _url: str, **_kwargs: Any) -> AsyncIterator[Any]:
        queue = self._queue
        client = self

        class _Resp:
            status_code = 200

            def raise_for_status(self) -> None:
                return None

            async def aiter_text(self) -> AsyncIterator[str]:
                yield 'event: session.heartbeat\ndata: {"type": "session.heartbeat"}\n\n'
                while True:
                    item = await queue.get()
                    if item is None:
                        yield "data: [DONE]\n\n"
                        return
                    payload = (
                        item.model_dump(mode="json") if hasattr(item, "model_dump") else dict(item)
                    )
                    if payload.get("sequence_number") is None:
                        client._seq += 1
                        payload["sequence_number"] = client._seq
                    yield f"event: {payload['type']}\ndata: {json.dumps(payload)}\n\n"

        yield _Resp()


async def test_acp_elicitation_resolve_emits_single_resolved_event_live_and_on_replay(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Answering an ACP elicitation emits one resolved event live and on replay."""
    agent = await create_test_agent(client, "test-acp-elicit-dedupe")
    session_id = await _create_session(client, agent["id"])
    conv_store = SqlAlchemyConversationStore(db_uri)

    event_queue: asyncio.Queue[Any] = asyncio.Queue()
    scaffold = _StubScaffold()
    ctx = TurnContext(
        "resp_acp_dedupe",
        event_queue,
        asyncio.Event(),
        session_id=session_id,
        on_acp_elicitation_settled=scaffold._record_settled_acp_elicitation,
    )
    scaffold._in_flight["resp_acp_dedupe"] = ctx

    runner_client, harness_client, _recording = _build_runner_bridge(scaffold, session_id)

    async def _fake_get_runner_client(*_args: Any, **_kwargs: Any) -> httpx.AsyncClient:
        return runner_client

    monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)

    live_events: list[dict[str, Any]] = []
    subscribed = asyncio.Event()

    async def _collect_live() -> None:
        async with contextlib.aclosing(session_stream.subscribe(session_id)) as gen:
            subscribed.set()
            async for ev in gen:
                live_events.append(ev)

    relay_client = _QueueRelayClient(event_queue)
    collector_task = asyncio.create_task(_collect_live())
    relay_task = asyncio.create_task(
        sessions_routes._relay_runner_stream(session_id, cast(Any, relay_client), conv_store)
    )
    elicit_task_1: asyncio.Task[ElicitationResult] | None = None
    elicit_task_2: asyncio.Task[ElicitationResult] | None = None
    reconnect_task: asyncio.Task[None] | None = None

    try:
        await subscribed.wait()
        await asyncio.sleep(0)

        eid_1 = "elicit_acp_dedupe0001"
        elicit_task_1 = asyncio.create_task(
            ctx.elicit(
                eid_1,
                ElicitationRequestParams(mode="form", message="Approve intent?"),
                hold_absolute=True,
            )
        )
        await poll_until_async(
            lambda: any(
                ev.get("type") == "response.elicitation_request"
                and ev.get("elicitation_id") == eid_1
                for ev in live_events
            ),
            timeout_s=2.0,
            interval_s=0.005,
        )

        resp_1 = await client.post(
            f"/v1/sessions/{session_id}/elicitations/{eid_1}/resolve",
            json={"action": "accept", "content": {"decision": "approve"}},
        )
        assert resp_1.status_code == 202, resp_1.text
        result_1 = await asyncio.wait_for(elicit_task_1, timeout=2.0)
        assert result_1 == ElicitationResult(action="accept", content={"decision": "approve"})

        # Push a sentinel event through the same relay stream and wait until
        # it arrives, proving the harness's sequenced response.elicitation_resolved
        # has already been processed by _relay_runner_stream.
        await event_queue.put(
            {"type": "response.output_text.delta", "delta": "after-first", "sequence_number": 99}
        )
        await poll_until_async(
            lambda: any(ev.get("delta") == "after-first" for ev in live_events),
            timeout_s=2.0,
            interval_s=0.005,
        )

        resolved_1 = [
            ev
            for ev in live_events
            if ev.get("type") == "response.elicitation_resolved"
            and ev.get("elicitation_id") == eid_1
        ]
        assert len(resolved_1) == 1, f"expected 1 resolved event, got {resolved_1!r}"
        assert resolved_1[0].get("action") == "accept"
        assert resolved_1[0].get("reason") is None

        # Snapshot replay shows the card cleared and status resolved.
        snap = await client.get(f"/v1/sessions/{session_id}")
        assert snap.status_code == 200, snap.text
        assert snap.json()["pending_elicitations"] == []
        elicit_state = await client.get(f"/v1/sessions/{session_id}/elicitations/{eid_1}")
        assert elicit_state.status_code == 200, elicit_state.text
        assert elicit_state.json()["status"] == "resolved"

        # Reconnecting a fresh subscriber does not receive a duplicate resolved
        # event even if a late/replayed copy arrives on the stream.
        reconnected_events: list[dict[str, Any]] = []
        reconnected_ready = asyncio.Event()

        async def _collect_reconnected() -> None:
            async with contextlib.aclosing(session_stream.subscribe(session_id)) as gen:
                reconnected_ready.set()
                async for ev in gen:
                    reconnected_events.append(ev)

        reconnect_task = asyncio.create_task(_collect_reconnected())
        await reconnected_ready.wait()
        await asyncio.sleep(0)
        await event_queue.put(
            {
                "type": "response.elicitation_resolved",
                "elicitation_id": eid_1,
                "action": "accept",
                "sequence_number": 100,
            }
        )
        await event_queue.put(
            {"type": "response.output_text.delta", "delta": "after-replay", "sequence_number": 101}
        )
        await poll_until_async(
            lambda: any(ev.get("delta") == "after-replay" for ev in reconnected_events),
            timeout_s=2.0,
            interval_s=0.005,
        )
        assert [
            ev
            for ev in reconnected_events
            if ev.get("type") == "response.elicitation_resolved"
            and ev.get("elicitation_id") == eid_1
        ] == []

        # A distinct second card in the same session still delivers its own single resolved event.
        eid_2 = "elicit_acp_dedupe0002"
        elicit_task_2 = asyncio.create_task(
            ctx.elicit(
                eid_2,
                ElicitationRequestParams(mode="form", message="Approve validation?"),
                hold_absolute=True,
            )
        )
        await poll_until_async(
            lambda: any(
                ev.get("type") == "response.elicitation_request"
                and ev.get("elicitation_id") == eid_2
                for ev in live_events
            ),
            timeout_s=2.0,
            interval_s=0.005,
        )
        resp_2 = await client.post(
            f"/v1/sessions/{session_id}/elicitations/{eid_2}/resolve",
            json={"action": "decline"},
        )
        assert resp_2.status_code == 202, resp_2.text
        assert await asyncio.wait_for(elicit_task_2, timeout=2.0) == ElicitationResult(
            action="decline"
        )
        await event_queue.put(
            {"type": "response.output_text.delta", "delta": "after-second", "sequence_number": 102}
        )
        await poll_until_async(
            lambda: any(ev.get("delta") == "after-second" for ev in live_events),
            timeout_s=2.0,
            interval_s=0.005,
        )
        resolved_2 = [
            ev
            for ev in live_events
            if ev.get("type") == "response.elicitation_resolved"
            and ev.get("elicitation_id") == eid_2
        ]
        assert len(resolved_2) == 1, f"expected 1 resolved event for card 2, got {resolved_2!r}"
        assert resolved_2[0].get("action") == "decline"
    finally:
        await event_queue.put(None)
        for task in (elicit_task_1, elicit_task_2, collector_task, reconnect_task, relay_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        await runner_client.aclose()
        await harness_client.aclose()
