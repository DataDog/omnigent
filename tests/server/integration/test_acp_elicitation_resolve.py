"""Integration tests for ACP elicitation 409 tombstones vs non-ACP 404 preservation."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from omnigent.runtime.harnesses._scaffold import HarnessApp, TurnContext
from omnigent.server.routes import sessions as sessions_routes
from omnigent.server.schemas import (
    CreateResponseRequest,
    ElicitationRequestParams,
    ElicitationResult,
)
from tests.server.helpers import create_test_agent
from tests.server.integration.test_sessions_elicitation_resolve_url import _create_session

pytestmark = pytest.mark.asyncio


class _StubScaffold(HarnessApp):
    """Minimal HarnessApp exposing the real /events approval endpoint."""

    async def run_turn(self, request: CreateResponseRequest, ctx: TurnContext) -> None:
        return None


def _build_runner_bridge(
    scaffold: HarnessApp,
    session_id: str,
    harness_statuses: list[tuple[int, dict[str, Any] | None]],
) -> tuple[httpx.AsyncClient, httpx.AsyncClient]:
    """Build an in-process runner client that forwards approval events to scaffold."""
    harness_app = scaffold.build()
    harness_app.state.conversation_id = session_id
    harness_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=harness_app),
        base_url="http://harness.test",
    )

    runner_app = FastAPI()

    @runner_app.post("/v1/sessions/{conversation_id}/events")
    async def forward_event(conversation_id: str, request: Request) -> Response:
        body = await request.json()
        data = body.get("data") or body
        payload = {**data, "type": "approval"}
        resp = await harness_client.post(
            f"/v1/sessions/{conversation_id}/events",
            json=payload,
            timeout=10.0,
        )
        parsed = resp.json() if resp.content else None
        harness_statuses.append((resp.status_code, parsed))
        if resp.status_code == 204:
            return Response(status_code=204)
        return JSONResponse(status_code=resp.status_code, content=parsed)

    runner_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=runner_app),
        base_url="http://runner.test",
    )
    return runner_client, harness_client


async def test_second_resolve_409(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second resolve for a settled elicit_acp_ elicitation returns 409."""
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

    harness_statuses: list[tuple[int, dict[str, Any] | None]] = []
    runner_client, harness_client = _build_runner_bridge(scaffold, session_id, harness_statuses)

    async def _fake_get_runner_client(*_args: Any, **_kwargs: Any) -> httpx.AsyncClient:
        return runner_client

    monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)

    eid = "elicit_acp_deadbeef01"
    elicit_task = asyncio.create_task(
        ctx.elicit(
            eid,
            ElicitationRequestParams(mode="form", message="Confirm"),
            hold_absolute=True,
        )
    )
    while eid not in ctx._pending_elicitations:
        await asyncio.sleep(0)

    try:
        first = await client.post(
            f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
            json={"action": "accept", "content": {"answer": "yes"}},
        )
        assert first.status_code == 202, first.text
        result = await asyncio.wait_for(elicit_task, timeout=2.0)
        assert result == ElicitationResult(action="accept", content={"answer": "yes"})
        assert harness_statuses[-1] == (204, None)

        second = await client.post(
            f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
            json={"action": "decline"},
        )
        assert second.status_code == 409, second.text
        body = second.json()
        assert body["error"]["code"] == "elicitation_already_resolved"
        assert harness_statuses[-1][0] == 409
        assert harness_statuses[-1][1] is not None
        assert harness_statuses[-1][1]["error"]["code"] == "elicitation_already_resolved"
    finally:
        if not elicit_task.done():
            elicit_task.cancel()
            await asyncio.gather(elicit_task, return_exceptions=True)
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

    harness_statuses: list[tuple[int, dict[str, Any] | None]] = []
    runner_client, harness_client = _build_runner_bridge(scaffold, session_id, harness_statuses)

    async def _fake_get_runner_client(*_args: Any, **_kwargs: Any) -> httpx.AsyncClient:
        return runner_client

    monkeypatch.setattr(sessions_routes, "_get_runner_client", _fake_get_runner_client)

    eid = "elicit_regular_01"
    elicit_task = asyncio.create_task(
        ctx.elicit(eid, ElicitationRequestParams(mode="form", message="Approve?"))
    )
    while eid not in ctx._pending_elicitations:
        await asyncio.sleep(0)

    try:
        first = await client.post(
            f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
            json={"action": "accept"},
        )
        assert first.status_code == 202, first.text
        result = await asyncio.wait_for(elicit_task, timeout=2.0)
        assert result == ElicitationResult(action="accept")
        assert harness_statuses[-1] == (204, None)
        assert eid not in scaffold._settled_acp_elicitations

        second = await client.post(
            f"/v1/sessions/{session_id}/elicitations/{eid}/resolve",
            json={"action": "decline"},
        )
        # Server keeps existing non-ACP idempotent 202 while scaffold returns 404 (never 409).
        assert second.status_code == 202, second.text
        assert harness_statuses[-1][0] == 404
        assert harness_statuses[-1][1] is not None
        assert harness_statuses[-1][1]["error"]["code"] == "not_found"
    finally:
        if not elicit_task.done():
            elicit_task.cancel()
            await asyncio.gather(elicit_task, return_exceptions=True)
        await runner_client.aclose()
        await harness_client.aclose()
