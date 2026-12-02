"""Fork-only golden test for the Vitrine ACP extension namespace contract."""

from __future__ import annotations

import asyncio
import json
import shlex
import sys
from pathlib import Path
from typing import Any

import pytest

from omnigent.acp_extensions import (
    EXTENSION_RELAY_FEATURE,
    RELAY_META_KEY,
    NamespaceGrant,
    filter_meta,
    parse_acp_extensions,
)
from omnigent.inner.acp_elicitation_bridge import AcpElicitationBridge, to_elicitation_params
from omnigent.inner.acp_extension_relay import ExtensionRelay, merge_extension_observation
from omnigent.inner.acp_negotiation import (
    build_session_extension_policy,
    check_ack,
    initialize_capability_additions,
)
from omnigent.server.acp_session_settings import AcpSessionSettings, filter_observation_extensions

_VITRINE_ENTRY = "com.datadog.vitrine/session@1"
_VITRINE_NS = "com.datadog.vitrine/session"


def test_vitrine_namespace_golden_offer_ack_and_boundary_filter() -> None:
    assert parse_acp_extensions([_VITRINE_ENTRY]) == (_VITRINE_ENTRY,)
    policy = build_session_extension_policy(
        requested=[_VITRINE_ENTRY],
        allowed=[_VITRINE_ENTRY],
        observed=True,
        report_features=[EXTENSION_RELAY_FEATURE],
    )
    assert initialize_capability_additions(policy) == {
        "elicitation": {"form": {}},
        "_meta": {
            RELAY_META_KEY: {
                "v": 1,
                "namespaces": {_VITRINE_NS: [1]},
            }
        },
    }
    neg = check_ack(
        {"agentCapabilities": {"_meta": {_VITRINE_NS: {"version": 1, "features": ["plan"]}}}},
        policy,
    )
    assert neg == {_VITRINE_NS: {"offered": [1], "acked": 1, "features": ["plan"]}}

    # CCR-1 boundary: sibling prefix must not leak.
    filtered = filter_meta(
        {
            f"{_VITRINE_NS}/state": {"k": 1},
            f"{_VITRINE_NS}2/spoof": {"k": 2},
        },
        [_VITRINE_NS],
    )
    assert filtered == {f"{_VITRINE_NS}/state": {"k": 1}}


_VITRINE_ROOT_ENTRY = "com.datadog.vitrine/root@1"
_VITRINE_ROOT_NS = "com.datadog.vitrine/root"


class _GoldenPort:
    def __init__(self) -> None:
        self.appends: list[dict[str, Any]] = []
        self.sent: list[dict[str, Any]] = []
        self.errors: list[tuple[Any, int, str, dict[str, Any] | None]] = []

    @property
    def root_session_id(self) -> str | None:
        return "vitrine-root-s1"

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
        assert latch_on_failure is False
        self.appends.append(observation)

    def note_agent_activity(self) -> None:
        return None

    def fail_report_delivery(self, exc: BaseException) -> None:
        raise AssertionError(f"unexpected fatal error: {exc}")

    @property
    def native_epoch(self) -> str | None:
        return "vitrine-ep-1"

    def form_elicitation_handler(self) -> Any:
        return getattr(self, "_handler", None)

    def is_known_root_tool_call(self, tool_call_id: str) -> bool:
        return tool_call_id in getattr(self, "known_tool_calls", set())


@pytest.mark.asyncio
async def test_vitrine_root_namespace_golden_relay_cas_and_lookalike_rejection() -> None:
    """Round-trip com.datadog.vitrine/root@1 state/artifact and reject lookalike keys."""
    assert parse_acp_extensions([_VITRINE_ROOT_ENTRY]) == (_VITRINE_ROOT_ENTRY,)
    port = _GoldenPort()
    relay = ExtensionRelay(port, (NamespaceGrant(namespace=_VITRINE_ROOT_NS, majors=(1,)),))

    # Lookalike namespaces MUST NOT be claimed.
    for bad_method in (
        "_com.datadog.vitrine/rootkit/run_state",
        "_com.datadog.vitrine/prompt/run_state",
        "_com.datadog.other/x/run_state",
    ):
        assert not relay.claims({"jsonrpc": "2.0", "id": 99, "method": bad_method, "params": {}})

    run_state_req = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": f"_{_VITRINE_ROOT_NS}/run_state",
        "params": {
            "sessionId": "vitrine-root-s1",
            "seq": 10,
            "state": {"phase": "plan", "blockedReason": None},
        },
    }
    artifact_req = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": f"_{_VITRINE_ROOT_NS}/artifact",
        "params": {
            "sessionId": "vitrine-root-s1",
            "seq": 1,
            "slot": "plan",
            "state": {"markdown": "# Plan", "error": None},
        },
    }
    assert relay.claims(run_state_req)
    assert relay.claims(artifact_req)
    await relay.handle(run_state_req)
    await relay.handle(artifact_req)
    assert port.sent == [
        {"jsonrpc": "2.0", "id": 1, "result": {"persistedSeq": 10}},
        {"jsonrpc": "2.0", "id": 2, "result": {"persistedSeq": 1}},
    ]

    # Merge through store CAS, add lookalike keys, then filter for snapshot.
    obs: dict[str, Any] = {}
    for appended in port.appends:
        merge_extension_observation(obs, appended["extensions"])
    merge_extension_observation(
        obs,
        {
            "com.datadog.vitrine/rootkit/run_state": {"seq": 1, "value": {"spoof": True}},
            "com.datadog.vitrine/prompt/run_state": {"seq": 1, "value": {"spoof": True}},
            "com.datadog.other/x/run_state": {"seq": 1, "value": {"spoof": True}},
        },
    )
    projected = filter_observation_extensions(
        obs, AcpSessionSettings(extensions=(_VITRINE_ROOT_ENTRY,))
    )
    assert projected is not None
    assert projected["extensions"] == {
        f"{_VITRINE_ROOT_NS}/run_state": {
            "seq": 10,
            "value": {"phase": "plan", "blockedReason": None},
        },
        f"{_VITRINE_ROOT_NS}/artifact#plan": {
            "seq": 1,
            "value": {"markdown": "# Plan", "error": None},
        },
    }


@pytest.mark.asyncio
async def test_prompt_meta_survives_elicitation_bridge() -> None:
    """com.datadog.vitrine/root/prompt reaches the card byte-for-byte including null fields."""
    prompt_meta = {
        "v": 1,
        "promptId": "p_7a21",
        "gate": "intent-review",
        "intentRevision": 1,
        "humanOnly": None,
        "actor": {"role": "lead", "agentId": "ch_lead_01"},
    }
    captured: list[tuple[str, Any]] = []

    async def _handler(eid: str, params: Any) -> dict[str, Any]:
        captured.append((eid, params))
        return {"action": "accept", "content": {"decision": "approve"}}

    port = _GoldenPort()
    port._handler = _handler  # type: ignore[attr-defined]
    port.known_tool_calls = {"tc_present_intent_1"}  # type: ignore[attr-defined]
    bridge = AcpElicitationBridge(port, meta_namespaces=(_VITRINE_ROOT_NS,), hold_absolute=True)

    await bridge.handle(
        {
            "jsonrpc": "2.0",
            "id": 42,
            "method": "elicitation/create",
            "params": {
                "sessionId": "vitrine-root-s1",
                "toolCallId": "tc_present_intent_1",
                "mode": "form",
                "message": "Review the Intent",
                "requestedSchema": {
                    "type": "object",
                    "properties": {"decision": {"type": "string"}},
                    "required": ["decision"],
                },
                "_meta": {f"{_VITRINE_ROOT_NS}/prompt": prompt_meta},
            },
        }
    )
    # Drain the spawned elicitation task.
    import asyncio

    while bridge.pending:
        await asyncio.sleep(0)

    assert len(captured) == 1
    eid, params = captured[0]
    assert eid.startswith("elicit_acp_")
    dumped = params.model_dump(mode="json", exclude_none=True)
    assert dumped["acp"]["_meta"] == {f"{_VITRINE_ROOT_NS}/prompt": prompt_meta}
    assert dumped["acp"]["diag"] == {
        "requestId": 42,
        "sessionId": "vitrine-root-s1",
        "toolCallId": "tc_present_intent_1",
    }
    assert port.sent == [
        {
            "jsonrpc": "2.0",
            "id": 42,
            "result": {"action": "accept", "content": {"decision": "approve"}},
        }
    ]


def test_lookalike_keys_dropped() -> None:
    """Lookalike _meta keys outside the exact opted namespace boundary are dropped."""
    params = to_elicitation_params(
        {
            "sessionId": "vitrine-root-s1",
            "mode": "form",
            "message": "Choose",
            "requestedSchema": {"type": "object", "properties": {}},
            "_meta": {
                f"{_VITRINE_ROOT_NS}/prompt": {"v": 1, "gate": None},
                "com.datadog.vitrine/rootkit": {"spoof": True},
                "com.datadog.vitrine/rootkit/prompt": {"spoof": True},
                "com.datadog.vitrine/prompt": {"spoof": True},
                "com.datadog.other/root/prompt": {"spoof": True},
            },
        },
        request_id=7,
        tool_call_known=False,
        meta_namespaces=(_VITRINE_ROOT_NS,),
    )
    dumped = params.model_dump(mode="json", exclude_none=True)
    assert dumped["acp"] == {
        "_meta": {f"{_VITRINE_ROOT_NS}/prompt": {"v": 1, "gate": None}},
        "diag": {"requestId": 7, "sessionId": "vitrine-root-s1"},
    }


_ACTOR_META_KEY = f"{_VITRINE_ROOT_NS}/actor"

_ACTOR_ACP_AGENT = r"""
import json, sys

def send(payload):
    print(json.dumps(payload), flush=True)

for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {
                    "_meta": {"com.datadog.vitrine/root": {"version": 1, "features": []}}
                },
            },
        })
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"sessionId": "s-actor"}})
    elif method == "session/prompt":
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "s-actor",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "messageId": "m-lead-1",
                    "content": {"type": "text", "text": "Starting task."},
                    "_meta": {
                        "com.datadog.vitrine/root/actor": {
                            "v": 1,
                            "role": "lead",
                            "agentId": "ch_lead_01",
                        },
                        "com.datadog.vitrine/root2/spoof": {"role": "evil"},
                    },
                },
            },
        })
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"stopReason": "end_turn"}})
"""


@pytest.mark.asyncio
async def test_actor_meta_survives_text_path(tmp_path: Path) -> None:
    """X-B1: com.datadog.vitrine/root/actor survives ACP -> adapter -> SSE -> schema."""
    from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
    from omnigent.inner.acp_negotiation import configure_adapter_acp_extensions
    from omnigent.inner.executor import TextChunk
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
    from omnigent.runtime.harnesses._scaffold import TurnContext, _format_sse_event
    from omnigent.runtime.harnesses.session_reports import SessionReportJournal
    from omnigent.server.routes._sessions.common import _SERVER_STREAM_EVENT_ADAPTER
    from omnigent.server.schemas import OutputTextDeltaEvent

    agent_script = tmp_path / "actor_agent.py"
    agent_script.write_text(_ACTOR_ACP_AGENT, encoding="utf-8")
    cmd = shlex.join([sys.executable, str(agent_script)])
    executor = AcpExecutor(
        AcpAgentConfig(
            command=cmd,
            acp_extensions=(_VITRINE_ROOT_ENTRY,),
            standard_subagents=False,
        ),
        cwd=str(tmp_path),
    )
    journal = SessionReportJournal(
        "conv_actor",
        server_identity="srv-actor",
        subscriber_generation="sub-actor",
        root=tmp_path / "journal",
    )
    journal.acquire_owner()
    configure_adapter_acp_extensions(
        executor,
        requested=[_VITRINE_ROOT_ENTRY],
        observed=True,
        report_features=[EXTENSION_RELAY_FEATURE],
        journal=journal,
    )
    executor.bind_session_action_origin("tok-actor", None, "gen-actor", "ctx-actor")
    adapter = ExecutorAdapter(lambda: executor, harness_label="ACP")
    queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx = TurnContext(response_id="resp_actor", event_queue=queue, cancelled=asyncio.Event())
    try:
        async for ev in executor.run_turn([{"role": "user", "content": "go"}], [], ""):
            if isinstance(ev, TextChunk):
                adapter._translate_event(ev, ctx)
    finally:
        await executor.close()

    emitted = queue.get_nowait()
    assert isinstance(emitted, OutputTextDeltaEvent)
    wire_json = json.loads(_format_sse_event(emitted).decode().split("data: ", 1)[1])
    validated = _SERVER_STREAM_EVENT_ADAPTER.validate_python(wire_json)
    assert isinstance(validated, OutputTextDeltaEvent)
    assert validated.message_id == "m-lead-1"
    expected_actor = {"v": 1, "role": "lead", "agentId": "ch_lead_01"}
    assert validated.acp_meta == {_ACTOR_META_KEY: expected_actor}
    assert validated.model_dump()["acp_meta"] == {_ACTOR_META_KEY: expected_actor}
