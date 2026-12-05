"""Scripted fake-agent executor tests for opted ACP prompt block passthrough."""

from __future__ import annotations

import base64
import hashlib
import json
import shlex
import sys
from pathlib import Path
from typing import Any

import pytest

from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE
from omnigent.errors import ErrorCode
from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
from omnigent.inner.acp_prompt_blocks import ACP_SOURCE_FILE_ID_KEY
from omnigent.inner.acp_standard_subagents import REPORT_FEATURES
from omnigent.inner.executor import ExecutorError, TurnComplete
from omnigent.runtime.harnesses.session_reports import SessionReportJournal

_SCRIPTED_AGENT = r"""
import json, sys

record_path, caps_json = sys.argv[1], sys.argv[2]
prompt_caps = json.loads(caps_json)

for line in sys.stdin:
    with open(record_path, "a", encoding="utf-8") as handle:
        handle.write(line)
    msg = json.loads(line)
    method = msg.get("method")

    def send(payload):
        print(json.dumps(payload), flush=True)

    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {
                    "promptCapabilities": prompt_caps,
                    "_meta": {"com.example/attach": {"version": 1, "features": ["v1"]}},
                },
            },
        })
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"sessionId": "attach-s1"}})
    elif method == "session/prompt":
        sid = msg["params"]["sessionId"]
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "ok"},
                },
            },
        })
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"stopReason": "end_turn"}})
"""


def _agent_cmd(tmp_path: Path, name: str, prompt_caps: dict[str, bool]) -> tuple[str, Path]:
    script = tmp_path / f"agent_{name}.py"
    script.write_text(_SCRIPTED_AGENT, encoding="utf-8")
    record = tmp_path / f"wire_{name}.ndjson"
    cmd = shlex.join([sys.executable, str(script), str(record), json.dumps(prompt_caps)])
    return cmd, record


def _read_wire(record: Path) -> list[dict[str, Any]]:
    if not record.exists():
        return []
    return [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines() if line]


@pytest.mark.asyncio
async def test_opted_executor_journals_prompt_capabilities_and_passes_native_blocks(
    tmp_path: Path,
) -> None:
    cmd, record = _agent_cmd(
        tmp_path, "full", {"image": True, "embeddedContext": True, "audio": False}
    )
    journal = SessionReportJournal(
        "conv_attach_1",
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / "journal",
    )
    journal.acquire_owner()
    ex = AcpExecutor(
        AcpAgentConfig(
            command=cmd,
            acp_extensions=("com.example/attach@1",),
            standard_subagents=False,
        ),
        cwd=str(tmp_path),
    )
    assert ex.preserves_message_content_blocks() is False
    ex.enable_session_extensions(
        requested=("com.example/attach@1",),
        observed=True,
        report_features=(*REPORT_FEATURES, EXTENSION_RELAY_FEATURE),
    )
    ex.set_session_report_sink(journal)
    ex.bind_session_action_origin("tok-1", None, "gen-1", "ctx-1")
    assert ex.preserves_message_content_blocks() is True

    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x01\x02\x03\x04" * 32
    json_bytes = b'{"env": "test", "count": 3}'
    bin_bytes = bytes(range(128))
    messages: list[Any] = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "analyze"},
                {
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{base64.b64encode(png_bytes).decode()}",
                },
                {
                    "type": "input_file",
                    "filename": "config.json",
                    ACP_SOURCE_FILE_ID_KEY: "file_json",
                    "file_data": (
                        f"data:application/json;base64,{base64.b64encode(json_bytes).decode()}"
                    ),
                },
                {
                    "type": "input_file",
                    "filename": "blob.bin",
                    ACP_SOURCE_FILE_ID_KEY: "file_bin",
                    "file_data": (
                        f"data:application/octet-stream;base64,{base64.b64encode(bin_bytes).decode()}"
                    ),
                },
                {
                    "type": "resource_link",
                    "uri": "file:///repo/spec.json",
                    "name": "spec.json",
                    "mimeType": "application/json",
                },
            ],
        }
    ]
    try:
        events = [ev async for ev in ex.run_turn(messages, [], "")]
        assert any(isinstance(ev, TurnComplete) for ev in events)
    finally:
        await ex.close()

    prompts = [m for m in _read_wire(record) if m.get("method") == "session/prompt"]
    assert len(prompts) == 1
    sent_blocks = prompts[0]["params"]["prompt"]
    assert [b["type"] for b in sent_blocks] == [
        "text",
        "image",
        "resource",
        "resource",
        "resource_link",
    ]
    assert sent_blocks[0] == {"type": "text", "text": "analyze"}
    assert (
        hashlib.sha256(base64.b64decode(sent_blocks[1]["data"])).hexdigest()
        == hashlib.sha256(png_bytes).hexdigest()
    )
    assert sent_blocks[2]["resource"] == {
        "uri": "omnigent://files/file_json/config.json",
        "mimeType": "application/json",
        "text": json_bytes.decode("utf-8"),
    }
    assert sent_blocks[3]["resource"]["uri"] == "omnigent://files/file_bin/blob.bin"
    assert (
        hashlib.sha256(base64.b64decode(sent_blocks[3]["resource"]["blob"])).hexdigest()
        == hashlib.sha256(bin_bytes).hexdigest()
    )
    assert sent_blocks[4] == {
        "type": "resource_link",
        "uri": "file:///repo/spec.json",
        "name": "spec.json",
        "mimeType": "application/json",
    }

    page = journal.get_after(0, subscriber_generation="sub-1")
    obs_patches = [
        record.data["operation"]["observation"]
        for record in page.records
        if record.kind == "observation.patch"
    ]
    assert any(
        patch.get("prompt_capabilities")
        == {"image": True, "embeddedContext": True, "audio": False}
        for patch in obs_patches
    )


@pytest.mark.asyncio
async def test_opted_executor_refuses_unadvertised_block_without_sending_prompt(
    tmp_path: Path,
) -> None:
    cmd, record = _agent_cmd(
        tmp_path, "text_only", {"image": False, "embeddedContext": False, "audio": False}
    )
    journal = SessionReportJournal(
        "conv_attach_2",
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / "journal",
    )
    journal.acquire_owner()
    ex = AcpExecutor(
        AcpAgentConfig(
            command=cmd,
            acp_extensions=("com.example/attach@1",),
            standard_subagents=False,
        ),
        cwd=str(tmp_path),
    )
    ex.enable_session_extensions(
        requested=("com.example/attach@1",),
        observed=True,
        report_features=(*REPORT_FEATURES, EXTENSION_RELAY_FEATURE),
    )
    ex.set_session_report_sink(journal)
    ex.bind_session_action_origin("tok-2", None, "gen-1", "ctx-1")

    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()
    try:
        err_events = [
            ev
            async for ev in ex.run_turn(
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_image",
                                "image_url": f"data:image/png;base64,{png_b64}",
                            }
                        ],
                    }
                ],
                [],
                "SYS_PROMPT",
            )
        ]
        errors = [ev for ev in err_events if isinstance(ev, ExecutorError)]
        assert len(errors) == 1
        assert errors[0].code == ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED
        assert errors[0].retryable is False
        assert errors[0].preserve_session is True
        assert errors[0].undelivered is True
        # No session/prompt was sent for the refused turn.
        assert [m for m in _read_wire(record) if m.get("method") == "session/prompt"] == []

        # Live session is preserved and a subsequent text turn receives the system prompt.
        ok_events = [
            ev
            async for ev in ex.run_turn(
                [{"role": "user", "content": [{"type": "input_text", "text": "hello"}]}],
                [],
                "SYS_PROMPT",
            )
        ]
        assert any(isinstance(ev, TurnComplete) for ev in ok_events)
    finally:
        await ex.close()

    prompts = [m for m in _read_wire(record) if m.get("method") == "session/prompt"]
    assert len(prompts) == 1
    assert prompts[0]["params"]["prompt"] == [{"type": "text", "text": "SYS_PROMPT\n\nhello"}]


@pytest.mark.asyncio
async def test_non_opted_executor_preserves_legacy_behavior(tmp_path: Path) -> None:
    cmd, record = _agent_cmd(
        tmp_path, "legacy", {"image": True, "embeddedContext": True, "audio": True}
    )
    ex = AcpExecutor(
        AcpAgentConfig(command=cmd, standard_subagents=False),
        cwd=str(tmp_path),
    )
    assert ex.preserves_message_content_blocks() is False

    json_b64 = base64.b64encode(b'{"a": 1}').decode()
    try:
        events = [
            ev
            async for ev in ex.run_turn(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "legacy turn"},
                            {
                                "type": "input_file",
                                "filename": "data.json",
                                "file_data": f"data:application/json;base64,{json_b64}",
                            },
                        ],
                    }
                ],
                [],
                "",
            )
        ]
        assert any(isinstance(ev, TurnComplete) for ev in events)
    finally:
        await ex.close()

    prompts = [m for m in _read_wire(record) if m.get("method") == "session/prompt"]
    assert len(prompts) == 1
    assert prompts[0]["params"]["prompt"] == [
        {"type": "text", "text": "legacy turn\n[attached file: data.json]"}
    ]
