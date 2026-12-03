"""Integration tests for ACP elicitation 409 tombstones vs non-ACP 404 preservation."""

from __future__ import annotations

import asyncio
from typing import Any, cast

import httpx
import pytest

from omnigent.runner import create_runner_app
from omnigent.runtime.harnesses._scaffold import HarnessApp, TurnContext
from omnigent.server.routes import sessions as sessions_routes
from omnigent.server.schemas import (
    CreateResponseRequest,
    ElicitationRequestParams,
    ElicitationResult,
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
