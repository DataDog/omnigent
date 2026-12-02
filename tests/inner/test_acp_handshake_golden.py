"""Byte-identity golden test for the default (non-opted) ACP handshake."""

from __future__ import annotations

import shlex
import sys
from pathlib import Path

import pytest

from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
from omnigent.inner.executor import TurnComplete

_FIXTURE = Path(__file__).parent / "fixtures" / "acp_handshake_default.ndjson"

_RECORDER_AGENT = r"""
import json, sys
record_path = sys.argv[1]
for line in sys.stdin:
    with open(record_path, "a", encoding="utf-8") as f:
        f.write(line)
    msg = json.loads(line)
    method = msg.get("method")
    def send(payload):
        print(json.dumps(payload), flush=True)
    if method == "initialize":
        res = {"protocolVersion": 1, "agentCapabilities": {}}
        send({"jsonrpc": "2.0", "id": msg["id"], "result": res})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"sessionId": "spike-s1"}})
    elif method == "session/prompt":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"stopReason": "end_turn"}})
"""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "acp_extensions",
    [
        (),
        ("com.example/demo@1",),  # granted in config, but session is NOT opted
    ],
)
async def test_default_acp_handshake_is_byte_identical(
    tmp_path: Path,
    acp_extensions: tuple[str, ...],
) -> None:
    agent_script = tmp_path / "fake_agent.py"
    agent_script.write_text(_RECORDER_AGENT, encoding="utf-8")
    record_path = tmp_path / "wire.ndjson"
    cmd = shlex.join([sys.executable, str(agent_script), str(record_path)])

    ex = AcpExecutor(
        AcpAgentConfig(command=cmd, acp_extensions=acp_extensions),
        cwd=str(tmp_path),
    )
    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], "")]
    finally:
        await ex.close()

    assert any(isinstance(ev, TurnComplete) for ev in events)
    actual = record_path.read_text(encoding="utf-8").replace(str(tmp_path), "<TMP>")
    expected = _FIXTURE.read_text(encoding="utf-8")
    assert actual == expected
