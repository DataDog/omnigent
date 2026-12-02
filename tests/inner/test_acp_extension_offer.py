"""Scripted fake-agent tests for ACP extension offer, ack, journaling, and decoupling."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

import pytest

from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE, RELAY_META_KEY
from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
from omnigent.inner.acp_standard_subagents import (
    ACP_TOOL_CALL_SCOPE_METADATA_KEY,
    ACP_TOOL_OUTPUT_METADATA_KEY,
    REPORT_FEATURES,
)
from omnigent.inner.executor import (
    ExecutorError,
    ToolCallComplete,
    ToolCallRequest,
    ToolCallStatus,
    TurnComplete,
)
from omnigent.runtime.harnesses.session_reports import SessionReportJournal

_SCRIPTED_AGENT = r"""
import json, sys
record_path, mode = sys.argv[1], sys.argv[2]
for line in sys.stdin:
    with open(record_path, "a", encoding="utf-8") as f:
        f.write(line)
    msg = json.loads(line)
    method = msg.get("method")
    def send(payload):
        print(json.dumps(payload), flush=True)
    if method == "initialize":
        if mode in ("ack", "prompt-error", "tool-call"):
            caps = {"_meta": {"com.example/demo": {"version": 1, "features": ["f1"]}}}
        elif mode == "bad-version":
            caps = {"_meta": {"com.example/demo": {"version": 2, "features": []}}}
        else:
            caps = {}
        res = {"protocolVersion": 1, "agentCapabilities": caps}
        send({"jsonrpc": "2.0", "id": msg["id"], "result": res})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"sessionId": "ext-s1"}})
    elif method == "session/prompt":
        if mode == "prompt-error":
            err = {"code": -32000, "message": "temporary refusal"}
            send({"jsonrpc": "2.0", "id": msg["id"], "error": err})
        elif mode == "tool-call":
            sid = msg["params"]["sessionId"]
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": "root-tc-1",
                        "title": "codemode",
                        "status": "in_progress",
                        "rawInput": {"script": "1 + 1"},
                    },
                },
            })
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": "root-tc-1",
                        "status": "completed",
                        "content": [{"type": "text", "text": "2"}],
                    },
                },
            })
            send({"jsonrpc": "2.0", "id": msg["id"], "result": {"stopReason": "end_turn"}})
        else:
            send({"jsonrpc": "2.0", "id": msg["id"], "result": {"stopReason": "end_turn"}})
"""


def _agent_cmd(tmp_path: Path, mode: str) -> tuple[str, Path]:
    script = tmp_path / f"agent_{mode}.py"
    script.write_text(_SCRIPTED_AGENT, encoding="utf-8")
    record = tmp_path / f"wire_{mode}.ndjson"
    cmd = shlex.join([sys.executable, str(script), str(record), mode])
    return cmd, record


@pytest.mark.asyncio
async def test_opted_session_offers_extension_acks_and_journals_negotiation(
    tmp_path: Path,
) -> None:
    cmd, record = _agent_cmd(tmp_path, "ack")
    journal = SessionReportJournal(
        "conv_ext_1",
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / "journal",
    )
    journal.acquire_owner()
    ex = AcpExecutor(
        AcpAgentConfig(
            command=cmd,
            acp_extensions=("com.example/demo@1",),
            standard_subagents=False,
        ),
        cwd=str(tmp_path),
    )
    ex.enable_session_extensions(
        requested=("com.example/demo@1",),
        observed=True,
        report_features=(*REPORT_FEATURES, EXTENSION_RELAY_FEATURE),
    )
    ex.set_session_report_sink(journal)
    ex.bind_session_action_origin("tok-1", None, "gen-1", "ctx-1")

    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "hello"}], [], "")]
    finally:
        await ex.close()

    assert any(isinstance(ev, TurnComplete) for ev in events)
    messages = [json.loads(line) for line in record.read_text().splitlines()]
    init_caps = messages[0]["params"]["clientCapabilities"]
    assert init_caps["elicitation"] == {"form": {}}
    assert init_caps["_meta"][RELAY_META_KEY] == {
        "v": 1,
        "namespaces": {"com.example/demo": [1]},
    }
    # standard_subagents=False must NOT advertise subagents.
    assert "subagents" not in init_caps
    assert "subagents" not in init_caps.get("_meta", {})

    # extension_negotiation was journaled as the first root observation.patch after bind.
    page = journal.get_after(0, subscriber_generation="sub-1")
    obs_reports = [r for r in page.records if r.kind == "observation.patch"]
    assert obs_reports
    assert obs_reports[0].data["operation"]["observation"]["extension_negotiation"] == {
        "com.example/demo": {"offered": [1], "acked": 1, "features": ["f1"]}
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["no-ack", "bad-version"])
async def test_missing_or_bad_ack_fails_before_session_new(
    tmp_path: Path,
    mode: str,
) -> None:
    cmd, record = _agent_cmd(tmp_path, mode)
    journal = SessionReportJournal(
        f"conv_{mode}",
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / f"journal_{mode}",
    )
    journal.acquire_owner()
    ex = AcpExecutor(
        AcpAgentConfig(command=cmd, acp_extensions=("com.example/demo@1",)),
        cwd=str(tmp_path),
    )
    ex.enable_session_extensions(
        requested=("com.example/demo@1",),
        observed=True,
        report_features=(*REPORT_FEATURES, EXTENSION_RELAY_FEATURE),
    )
    ex.set_session_report_sink(journal)

    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "hello"}], [], "")]
    finally:
        await ex.close()

    errors = [ev for ev in events if isinstance(ev, ExecutorError)]
    assert len(errors) == 1
    assert errors[0].code == "acp_extension_not_acknowledged"
    assert errors[0].retryable is False
    messages = [json.loads(line) for line in record.read_text().splitlines()]
    assert [m["method"] for m in messages] == ["initialize"]


@pytest.mark.asyncio
async def test_opted_session_preserves_session_on_prompt_rpc_error(tmp_path: Path) -> None:
    cmd, _record = _agent_cmd(tmp_path, "prompt-error")
    journal = SessionReportJournal(
        "conv_prompt_err",
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / "journal_pe",
    )
    journal.acquire_owner()
    ex = AcpExecutor(
        AcpAgentConfig(command=cmd, acp_extensions=("com.example/demo@1",)),
        cwd=str(tmp_path),
    )
    ex.enable_session_extensions(
        requested=("com.example/demo@1",),
        observed=True,
        report_features=(*REPORT_FEATURES, EXTENSION_RELAY_FEATURE),
    )
    ex.set_session_report_sink(journal)
    ex.bind_session_action_origin("tok-pe", None, "gen-pe", "ctx-pe")

    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "hello"}], [], "")]
        # Session id stays bound instead of being cleared for silent recreation (CI-7).
        assert ex._session_id == "ext-s1"
    finally:
        await ex.close()

    errors = [ev for ev in events if isinstance(ev, ExecutorError)]
    assert len(errors) == 1
    assert "temporary refusal" in errors[0].message
    page = journal.get_after(0, subscriber_generation="sub-1")
    obs_reports = [r for r in page.records if r.kind == "observation.patch"]
    assert obs_reports
    assert "extension_negotiation" in obs_reports[0].data["operation"]["observation"]


@pytest.mark.asyncio
async def test_opted_turn_fails_closed_without_report_identity_and_never_prompts(
    tmp_path: Path,
) -> None:
    cmd, record = _agent_cmd(tmp_path, "ack")
    journal = SessionReportJournal(
        "conv_no_identity",
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / "journal_no_id",
    )
    journal.acquire_owner()
    ex = AcpExecutor(
        AcpAgentConfig(command=cmd, acp_extensions=("com.example/demo@1",)),
        cwd=str(tmp_path),
    )
    ex.enable_session_extensions(
        requested=("com.example/demo@1",),
        observed=True,
        report_features=(*REPORT_FEATURES, EXTENSION_RELAY_FEATURE),
    )
    # Deliberately omit set_session_report_context so report_identity_ready() is False.
    ex.set_session_report_sink(journal)
    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "hello"}], [], "")]
    finally:
        await ex.close()

    errors = [ev for ev in events if isinstance(ev, ExecutorError)]
    assert len(errors) == 1
    assert errors[0].code == "acp_extension_delivery_failed"
    methods = [
        json.loads(line)["method"] for line in record.read_text("utf-8").splitlines() if line
    ]
    assert "session/prompt" not in methods


@pytest.mark.asyncio
async def test_fatal_negotiation_journal_failure_yields_delivery_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cmd, _record = _agent_cmd(tmp_path, "ack")
    journal = SessionReportJournal(
        "conv_delivery_fail",
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / "journal_df",
    )
    journal.acquire_owner()

    def _boom(_report: dict[str, object]) -> object:
        raise OSError("disk full")

    monkeypatch.setattr(journal, "append", _boom)
    ex = AcpExecutor(
        AcpAgentConfig(command=cmd, acp_extensions=("com.example/demo@1",)),
        cwd=str(tmp_path),
    )
    ex.enable_session_extensions(
        requested=("com.example/demo@1",),
        observed=True,
        report_features=(*REPORT_FEATURES, EXTENSION_RELAY_FEATURE),
    )
    ex.set_session_report_sink(journal)
    ex.bind_session_action_origin("tok-1", None, "gen-1", "ctx-1")

    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "hello"}], [], "")]
    finally:
        await ex.close()

    errors = [ev for ev in events if isinstance(ev, ExecutorError)]
    assert len(errors) == 1
    assert errors[0].code == "acp_extension_delivery_failed"
    assert errors[0].retryable is False


@pytest.mark.asyncio
async def test_opted_root_tool_call_without_standard_subagents_completes_cleanly(
    tmp_path: Path,
) -> None:
    cmd, _record = _agent_cmd(tmp_path, "tool-call")
    journal = SessionReportJournal(
        "conv_ext_tool_call",
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / "journal_tc",
    )
    journal.acquire_owner()
    ex = AcpExecutor(
        AcpAgentConfig(
            command=cmd,
            acp_extensions=("com.example/demo@1",),
            standard_subagents=False,
        ),
        cwd=str(tmp_path),
    )
    ex.enable_session_extensions(
        requested=("com.example/demo@1",),
        observed=True,
        report_features=(*REPORT_FEATURES, EXTENSION_RELAY_FEATURE),
    )
    ex.set_session_report_sink(journal)
    ex.bind_session_action_origin("tok-tc", None, "gen-tc", "ctx-tc")

    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "hello"}], [], "")]
    finally:
        await ex.close()

    assert not any(isinstance(ev, ExecutorError) for ev in events)
    assert any(isinstance(ev, TurnComplete) for ev in events)

    requests = [ev for ev in events if isinstance(ev, ToolCallRequest)]
    completions = [ev for ev in events if isinstance(ev, ToolCallComplete)]
    assert len(requests) == 1
    assert requests[0].name == "codemode"
    assert requests[0].metadata["call_id"] == "root-tc-1"
    assert ACP_TOOL_CALL_SCOPE_METADATA_KEY not in requests[0].metadata

    assert len(completions) == 1
    assert completions[0].status == ToolCallStatus.SUCCESS
    assert completions[0].metadata["call_id"] == "root-tc-1"
    assert ACP_TOOL_CALL_SCOPE_METADATA_KEY not in completions[0].metadata
    assert ACP_TOOL_OUTPUT_METADATA_KEY not in completions[0].metadata

    page = journal.get_after(0, subscriber_generation="sub-1")
    obs_reports = [r for r in page.records if r.kind == "observation.patch"]
    assert obs_reports
    assert obs_reports[0].data["operation"]["observation"]["extension_negotiation"] == {
        "com.example/demo": {"offered": [1], "acked": 1, "features": ["f1"]}
    }
    assert not any(r.kind == "tool.references" for r in page.records)
