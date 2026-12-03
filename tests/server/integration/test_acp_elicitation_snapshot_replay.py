"""Integration tests verifying ACP elicitation params.acp survives cold-attach snapshots."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from omnigent.inner.acp_elicitation_bridge import AcpElicitationBridge
from omnigent.runtime import pending_elicitations, session_stream
from omnigent.runtime.harnesses._scaffold import TurnContext
from omnigent.server.schemas import (
    ElicitationRequestEvent,
    ElicitationRequestParams,
    ElicitationResolvedEvent,
    ElicitationResult,
)
from tests.server.helpers import create_test_agent

pytestmark = pytest.mark.asyncio

_NS = "com.example/demo"


class _BridgePort:
    def __init__(self, handler: Any, *, known_tool_calls: set[str] | None = None) -> None:
        self._handler = handler
        self._known_tool_calls = set(known_tool_calls or ())
        self.sent: list[dict[str, Any]] = []
        self.errors: list[tuple[Any, int, str, dict[str, Any] | None]] = []

    @property
    def root_session_id(self) -> str | None:
        return "acp-root-1"

    @property
    def native_epoch(self) -> str | None:
        return "ep-1"

    def report_identity_ready(self) -> bool:
        return True

    async def send_raw(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)

    async def reply_error(
        self, req_id: Any, code: int, message: str, data: dict[str, Any] | None = None
    ) -> None:
        self.errors.append((req_id, code, message, data))

    async def append_root_observation(
        self, observation: dict[str, Any], *, latch_on_failure: bool = True
    ) -> None:
        return None

    def note_agent_activity(self) -> None:
        return None

    def fail_report_delivery(self, exc: BaseException) -> None:
        raise AssertionError(f"unexpected fatal error: {exc}")

    def form_elicitation_handler(self) -> Any:
        return self._handler

    def is_known_root_tool_call(self, tool_call_id: str) -> bool:
        return tool_call_id in self._known_tool_calls


async def _create_session(client: httpx.AsyncClient, agent_id: str) -> str:
    resp = await client.post("/v1/sessions", json={"agent_id": agent_id})
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


async def test_cold_attach_pending_elicitation_has_params_acp(client: httpx.AsyncClient) -> None:
    """A non-durable ctx.elicit card from the bridge replays params.acp on cold GET."""
    agent = await create_test_agent(client, "acp-elicit-cold-attach")
    session_id = await _create_session(client, agent["id"])
    event_queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx = TurnContext("resp_cold_1", event_queue, asyncio.Event(), session_id=session_id)

    async def _handler(eid: str, params: ElicitationRequestParams) -> ElicitationResult:
        return await ctx.elicit(eid, params)

    port = _BridgePort(_handler, known_tool_calls={"tc_ask_1"})
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)

    try:
        await bridge.handle(
            {
                "jsonrpc": "2.0",
                "id": 42,
                "method": "elicitation/create",
                "params": {
                    "sessionId": "acp-root-1",
                    "toolCallId": "tc_ask_1",
                    "mode": "form",
                    "message": "Approve the proposed change?",
                    "requestedSchema": {
                        "type": "object",
                        "properties": {
                            "decision": {
                                "type": "string",
                                "oneOf": [
                                    {"const": "approve", "title": "Approve"},
                                    {"const": "revise", "title": "Revise"},
                                ],
                            }
                        },
                        "required": ["decision"],
                    },
                    "_meta": {
                        f"{_NS}/prompt": {
                            "v": 1,
                            "promptId": "p_123",
                            "gate": None,
                            "actor": {"role": "lead", "agentId": "ch_1"},
                        },
                        "com.other/foreign/key": {"drop": True},
                    },
                },
            }
        )
        live_event = await asyncio.wait_for(event_queue.get(), timeout=5)
        assert isinstance(live_event, ElicitationRequestEvent)
        live_payload = live_event.model_dump(mode="json", exclude_none=True)

        # Publish onto the session stream with no SSE subscriber attached.
        session_stream.publish(session_id, live_payload)

        snap_resp = await client.get(f"/v1/sessions/{session_id}")
        assert snap_resp.status_code == 200, snap_resp.text
        pending = snap_resp.json()["pending_elicitations"]
        assert len(pending) == 1
        assert pending[0]["elicitation_id"] == live_event.elicitation_id
        assert pending[0]["params"] == live_payload["params"]
        assert pending[0]["params"]["acp"] == {
            "_meta": {
                f"{_NS}/prompt": {
                    "v": 1,
                    "promptId": "p_123",
                    "gate": None,
                    "actor": {"role": "lead", "agentId": "ch_1"},
                }
            },
            "diag": {
                "requestId": 42,
                "sessionId": "acp-root-1",
                "toolCallId": "tc_ask_1",
            },
        }
    finally:
        bridge.abandon_all()
        await asyncio.sleep(0)
        pending_elicitations.reset_for_tests()


async def test_resolved_card_absent_from_snapshot(client: httpx.AsyncClient) -> None:
    """Once resolved, an ACP elicitation card is removed from GET /v1/sessions/{id}."""
    agent = await create_test_agent(client, "acp-elicit-resolved-absent")
    session_id = await _create_session(client, agent["id"])
    event_queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx = TurnContext("resp_cold_2", event_queue, asyncio.Event(), session_id=session_id)

    async def _handler(eid: str, params: ElicitationRequestParams) -> ElicitationResult:
        return await ctx.elicit(eid, params)

    port = _BridgePort(_handler)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)

    try:
        await bridge.handle(
            {
                "jsonrpc": "2.0",
                "id": 43,
                "method": "elicitation/create",
                "params": {
                    "sessionId": "acp-root-1",
                    "mode": "form",
                    "message": "Continue?",
                    "requestedSchema": {
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                    },
                },
            }
        )
        req_event = await asyncio.wait_for(event_queue.get(), timeout=5)
        assert isinstance(req_event, ElicitationRequestEvent)
        session_stream.publish(session_id, req_event.model_dump(mode="json", exclude_none=True))

        # Confirm it is present before resolution.
        before = await client.get(f"/v1/sessions/{session_id}")
        assert before.status_code == 200
        assert len(before.json()["pending_elicitations"]) == 1

        # Resolve the parked elicitation.
        assert ctx._complete_elicitation(
            req_event.elicitation_id,
            ElicitationResult(action="accept", content={"ok": True}),
        )
        resolved_event = await asyncio.wait_for(event_queue.get(), timeout=5)
        assert isinstance(resolved_event, ElicitationResolvedEvent)
        session_stream.publish(
            session_id, resolved_event.model_dump(mode="json", exclude_none=True)
        )

        for _ in range(50):
            if not bridge.pending:
                break
            await asyncio.sleep(0)
        assert port.sent == [
            {"jsonrpc": "2.0", "id": 43, "result": {"action": "accept", "content": {"ok": True}}}
        ]

        after = await client.get(f"/v1/sessions/{session_id}")
        assert after.status_code == 200
        assert after.json()["pending_elicitations"] == []
    finally:
        bridge.abandon_all()
        await asyncio.sleep(0)
        pending_elicitations.reset_for_tests()
