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
    filter_meta,
    parse_acp_extensions,
)
from omnigent.inner.acp_negotiation import (
    build_session_extension_policy,
    check_ack,
    initialize_capability_additions,
)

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
