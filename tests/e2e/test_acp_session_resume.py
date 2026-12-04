"""End-to-end test: opted ACP session resumes with original sessionId after agent process kill."""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from omnigent.runner.identity import token_bound_runner_id
from tests.e2e.conftest import find_free_port

_REPO = Path(__file__).resolve().parents[2]
_SESSION_ID = "e2e-opted-sid-1"
_EXT_NS = "com.example/demo"
_EXT_GRANT = f"{_EXT_NS}@1"

_FAKE_RESUMABLE_AGENT = r"""#!/usr/bin/env python3
import json, os, sys, time

WIRE_LOG = sys.argv[1]
PID_FILE = sys.argv[2]
SESSION = "e2e-opted-sid-1"
EXT_NS = "com.example/demo"

with open(PID_FILE, "w", encoding="utf-8") as fh:
    fh.write(str(os.getpid()))
    fh.flush()

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

def record(msg):
    with open(WIRE_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"pid": os.getpid(), "msg": msg}) + "\n")
        fh.flush()

active_sid = SESSION
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    record(msg)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {
                    "promptCapabilities": {"image": False},
                    "sessionCapabilities": {"resume": {}},
                    "_meta": {EXT_NS: {"version": 1, "features": ["sync"]}},
                },
            },
        })
    elif method == "session/new":
        active_sid = SESSION
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": SESSION}})
    elif method == "session/resume":
        active_sid = msg["params"]["sessionId"]
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": active_sid}})
    elif method == "session/prompt":
        sid = msg["params"]["sessionId"]
        blocks = msg["params"].get("prompt") or []
        text = blocks[0].get("text", "") if blocks else ""
        if "HANG_THEN_KILL" in text:
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "in-flight-partial"},
                    },
                },
            })
            time.sleep(30.0)
        elif "WAIT_FOR_CANCEL" in text:
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "started-turn-1"},
                    },
                },
            })
            for next_raw in sys.stdin:
                next_line = next_raw.strip()
                if not next_line:
                    continue
                next_msg = json.loads(next_line)
                record(next_msg)
                if next_msg.get("method") == "session/cancel":
                    send({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "cancelled"}})
                    break
            continue
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "echo:" + text},
                },
            },
        })
        send({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}})
    elif mid is not None:
        send({"jsonrpc": "2.0", "id": mid, "result": {}})
"""


def _read_wire(wire_log: Path) -> list[dict[str, Any]]:
    if not wire_log.exists():
        return []
    return [
        json.loads(line)
        for line in wire_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _wait_for_turn_settled(
    client: httpx.Client,
    session_id: str,
    *,
    min_assistant_messages: int = 0,
    expect_failed: bool = False,
    timeout: float = 45.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    snapshot: dict[str, Any] = {}
    while time.monotonic() < deadline:
        response = client.get(f"/v1/sessions/{session_id}")
        response.raise_for_status()
        snapshot = response.json()
        status = snapshot.get("status")
        replies = [
            item
            for item in snapshot.get("items", [])
            if item["type"] == "message" and item["data"].get("role") == "assistant"
        ]
        if expect_failed:
            if status in ("failed", "cancelled", "idle") and snapshot.get("last_task_error"):
                return snapshot
        else:
            if status == "failed" and snapshot.get("last_task_error"):
                return snapshot
            if status == "idle" and len(replies) >= min_assistant_messages:
                return snapshot
        time.sleep(0.1)
    pytest.fail(f"Turn did not settle within {timeout}s: {snapshot}")


def _wait_for_pid_exit(pid: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)


@pytest.fixture(scope="module")
def acp_resume_stack(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[httpx.Client, str, Path, Path, Path]]:
    """Boot a real server + runner configured with the resumable fake ACP agent."""
    root = tmp_path_factory.mktemp("acp-session-resume")
    server_config = root / "server-config"
    runner_config = root / "runner-config"
    runner_data = root / "runner-data"
    for directory in (server_config, runner_config, runner_data):
        directory.mkdir()

    fake_agent = root / "fake_resumable_agent.py"
    fake_agent.write_text(_FAKE_RESUMABLE_AGENT, encoding="utf-8")
    fake_agent.chmod(0o755)
    wire_log = root / "wire.jsonl"
    pid_file = root / "agent.pid"
    agent_cmd = shlex.join([sys.executable, str(fake_agent), str(wire_log), str(pid_file)])
    non_resumable_agent = root / "fake_non_resumable_agent.py"
    non_resumable_agent.write_text(
        _FAKE_RESUMABLE_AGENT.replace('"sessionCapabilities": {"resume": {}},', ""),
        encoding="utf-8",
    )
    non_resumable_agent.chmod(0o755)
    non_resumable_wire_log = root / "non_resumable_wire.jsonl"
    non_resumable_pid_file = root / "non_resumable_agent.pid"
    non_resumable_cmd = shlex.join(
        [
            sys.executable,
            str(non_resumable_agent),
            str(non_resumable_wire_log),
            str(non_resumable_pid_file),
        ]
    )
    acp_yaml = yaml.safe_dump(
        {
            "acp": {
                "agents": [
                    {
                        "name": "ResumableDemo",
                        "command": agent_cmd,
                        "acp_extensions": [_EXT_GRANT],
                        "standard_subagents": False,
                        "omnigent_mcp": False,
                    },
                    {
                        "name": "InterruptibleDemo",
                        "command": non_resumable_cmd,
                        "acp_extensions": [_EXT_GRANT],
                        "standard_subagents": False,
                        "omnigent_mcp": False,
                    },
                ]
            }
        }
    )
    (server_config / "config.yaml").write_text(acp_yaml, encoding="utf-8")
    (runner_config / "config.yaml").write_text(acp_yaml, encoding="utf-8")

    spec = root / "resumable.yaml"
    spec.write_text(
        yaml.safe_dump(
            {
                "name": "resumable-agent",
                "prompt": "SYSTEM PROMPT DO NOT REPLAY",
                "executor": {"harness": "acp:resumabledemo"},
            }
        ),
        encoding="utf-8",
    )
    token = secrets.token_urlsafe(32)
    runner_id = token_bound_runner_id(token)
    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(_REPO), str(_REPO / "sdks/python-client"), str(_REPO / "sdks/ui")]
        ),
        "OMNIGENT_AUTH_PROVIDER": "header",
        "OMNIGENT_AUTH_ENABLED": "0",
        "OMNIGENT_DISABLE_KEYRING": "1",
        "OMNIGENT_ACP_EXTENSION_RELAY": "1",
        "OPENAI_API_KEY": "unused-test-key",
        "NO_PROXY": "127.0.0.1,localhost",
        "no_proxy": "127.0.0.1,localhost",
    }
    processes: list[subprocess.Popen[bytes]] = []
    with contextlib.ExitStack() as stack:
        server_log = stack.enter_context((root / "server.log").open("wb"))
        runner_log = stack.enter_context((root / "runner.log").open("wb"))
        try:
            processes.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "omnigent.cli",
                        "server",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                        "--database-uri",
                        f"sqlite:///{root / 'server.db'}",
                        "--artifact-location",
                        str(root / "artifacts"),
                        "--agent",
                        str(spec),
                    ],
                    env={
                        **env,
                        "OMNIGENT_CONFIG_HOME": str(server_config),
                        "OMNIGENT_RUNNER_TUNNEL_TOKEN": token,
                    },
                    cwd=_REPO,
                    stdout=server_log,
                    stderr=subprocess.STDOUT,
                )
            )
            processes.append(
                subprocess.Popen(
                    [sys.executable, "-m", "omnigent.runner._entry"],
                    env={
                        **env,
                        "OMNIGENT_CONFIG_HOME": str(runner_config),
                        "OMNIGENT_DATA_DIR": str(runner_data),
                        "OMNIGENT_RUNNER_ID": runner_id,
                        "OMNIGENT_RUNNER_TUNNEL_BINDING_TOKEN": token,
                        "OMNIGENT_RUNNER_PARENT_PID": str(os.getpid()),
                        "RUNNER_SERVER_URL": base_url,
                        "OMNIGENT_RUNNER_WORKSPACE": str(root),
                    },
                    cwd=_REPO,
                    stdout=runner_log,
                    stderr=subprocess.STDOUT,
                )
            )
            with httpx.Client(base_url=base_url, timeout=15, trust_env=False) as client:
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline:
                    try:
                        response = client.get(f"/v1/runners/{runner_id}/status")
                        if response.status_code == 200 and response.json().get("online"):
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.1)
                else:
                    pytest.fail(
                        (root / "server.log").read_text() + (root / "runner.log").read_text()
                    )
                yield client, runner_id, wire_log, pid_file, root
        finally:
            for process in reversed(processes):
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def test_opted_acp_session_resumes_after_mid_session_and_inflight_kills(
    acp_resume_stack: tuple[httpx.Client, str, Path, Path, Path],
) -> None:
    """Killing the fake ACP agent mid-session resumes via session/resume with no text replay."""
    client, runner_id, wire_log, pid_file, root = acp_resume_stack
    agent = next(
        a for a in client.get("/v1/agents").json()["data"] if a["name"] == "resumable-agent"
    )
    created = client.post(
        "/v1/sessions",
        json={
            "agent_id": agent["id"],
            "harness_override": "acp:resumabledemo",
            "acp_extensions": [_EXT_GRANT],
        },
    )
    assert created.status_code == 201, created.text
    session_id = created.json()["id"]
    attached = client.patch(f"/v1/sessions/{session_id}", json={"runner_id": runner_id})
    assert attached.status_code == 200, attached.text

    # Turn 1: establishes the opted session via session/new.
    sent1 = client.post(
        f"/v1/sessions/{session_id}/events",
        json={
            "type": "message",
            "data": {
                "role": "user",
                "content": [{"type": "input_text", "text": "turn one alpha"}],
            },
        },
    )
    assert sent1.status_code == 202, sent1.text
    snap1 = _wait_for_turn_settled(client, session_id, min_assistant_messages=1)
    assert snap1["status"] == "idle", snap1.get("last_task_error")
    pid1 = int(pid_file.read_text(encoding="utf-8").strip())

    # Kill the agent subprocess mid-session while idle.
    os.kill(pid1, signal.SIGKILL)
    _wait_for_pid_exit(pid1)

    # Turn 2: replacement process must resume the original sessionId with NO text replay.
    sent2 = client.post(
        f"/v1/sessions/{session_id}/events",
        json={
            "type": "message",
            "data": {"role": "user", "content": [{"type": "input_text", "text": "turn two beta"}]},
        },
    )
    assert sent2.status_code == 202, sent2.text
    snap2 = _wait_for_turn_settled(client, session_id, min_assistant_messages=2)
    assert snap2["status"] == "idle", (
        f"{snap2.get('last_task_error')}\nRUNNER LOG:\n{(root / 'runner.log').read_text()[-2000:]}"
    )
    replies2 = [
        item["data"]["content"][0]["text"]
        for item in snap2["items"]
        if item["type"] == "message" and item["data"].get("role") == "assistant"
    ]
    assert replies2[-1] == "echo:turn two beta"
    pid2 = int(pid_file.read_text(encoding="utf-8").strip())
    assert pid2 != pid1

    wire_after_t2 = _read_wire(wire_log)
    new_calls = [e for e in wire_after_t2 if e["msg"].get("method") == "session/new"]
    resume_calls = [e for e in wire_after_t2 if e["msg"].get("method") == "session/resume"]
    prompt_calls = [e for e in wire_after_t2 if e["msg"].get("method") == "session/prompt"]
    assert len(new_calls) == 1
    assert len(resume_calls) == 1
    assert resume_calls[0]["pid"] == pid2
    assert resume_calls[0]["msg"]["params"]["sessionId"] == _SESSION_ID
    assert resume_calls[0]["msg"]["params"]["mcpServers"] == []
    assert len(prompt_calls) == 2
    assert prompt_calls[1]["msg"]["params"]["sessionId"] == _SESSION_ID
    turn2_prompt_text = prompt_calls[1]["msg"]["params"]["prompt"][0]["text"]
    assert turn2_prompt_text == "turn two beta"
    assert "turn one alpha" not in turn2_prompt_text
    assert "SYSTEM PROMPT" not in turn2_prompt_text

    # Turn 3: kill the agent MID-TURN while a prompt is in flight.
    sent3 = client.post(
        f"/v1/sessions/{session_id}/events",
        json={
            "type": "message",
            "data": {
                "role": "user",
                "content": [{"type": "input_text", "text": "HANG_THEN_KILL"}],
            },
        },
    )
    assert sent3.status_code == 202, sent3.text
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        prompts_now = [
            e for e in _read_wire(wire_log) if e["msg"].get("method") == "session/prompt"
        ]
        if len(prompts_now) >= 3:
            break
        time.sleep(0.05)
    else:
        pytest.fail("Turn 3 prompt did not reach the agent before timeout")
    os.kill(pid2, signal.SIGKILL)
    _wait_for_pid_exit(pid2)
    snap3 = _wait_for_turn_settled(client, session_id, expect_failed=True)
    assert snap3.get("last_task_error") is not None
    # In-flight turn ends cleanly BEFORE any session/resume is attempted.
    resumes_after_t3 = [
        e for e in _read_wire(wire_log) if e["msg"].get("method") == "session/resume"
    ]
    assert len(resumes_after_t3) == 1

    # Turn 4: runs on a resumed session with the exact same original sessionId.
    sent4 = client.post(
        f"/v1/sessions/{session_id}/events",
        json={
            "type": "message",
            "data": {
                "role": "user",
                "content": [{"type": "input_text", "text": "turn four gamma"}],
            },
        },
    )
    assert sent4.status_code == 202, sent4.text
    snap4 = _wait_for_turn_settled(client, session_id, min_assistant_messages=3)
    assert snap4["status"] == "idle", snap4.get("last_task_error")
    replies4 = [
        item["data"]["content"][0]["text"]
        for item in snap4["items"]
        if item["type"] == "message" and item["data"].get("role") == "assistant"
    ]
    assert replies4[-1] == "echo:turn four gamma"
    pid3 = int(pid_file.read_text(encoding="utf-8").strip())
    assert pid3 != pid2

    wire_final = _read_wire(wire_log)
    final_new = [e for e in wire_final if e["msg"].get("method") == "session/new"]
    final_resume = [e for e in wire_final if e["msg"].get("method") == "session/resume"]
    final_prompts = [e for e in wire_final if e["msg"].get("method") == "session/prompt"]
    assert len(final_new) == 1
    assert len(final_resume) == 2
    assert final_resume[1]["pid"] == pid3
    assert final_resume[1]["msg"]["params"]["sessionId"] == _SESSION_ID
    assert final_prompts[-1]["msg"]["params"]["sessionId"] == _SESSION_ID
    assert final_prompts[-1]["msg"]["params"]["prompt"][0]["text"] == "turn four gamma"


def test_opted_acp_turn_interrupt_sends_session_cancel_and_recovers(
    acp_resume_stack: tuple[httpx.Client, str, Path, Path, Path],
) -> None:
    """Interrupting an opted ACP turn delivers session/cancel and Turn 2 recovers with no 404."""
    client, runner_id, _wire_log, _pid_file, root = acp_resume_stack
    wire_log = root / "non_resumable_wire.jsonl"
    wire_before = len(_read_wire(wire_log))
    agent = next(
        a for a in client.get("/v1/agents").json()["data"] if a["name"] == "resumable-agent"
    )
    created = client.post(
        "/v1/sessions",
        json={
            "agent_id": agent["id"],
            "harness_override": "acp:interruptibledemo",
            "acp_extensions": [_EXT_GRANT],
        },
    )
    assert created.status_code == 201, created.text
    session_id = created.json()["id"]
    attached = client.patch(f"/v1/sessions/{session_id}", json={"runner_id": runner_id})
    assert attached.status_code == 200, attached.text

    # Turn 1 blocks waiting for session/cancel after streaming an initial chunk.
    sent1 = client.post(
        f"/v1/sessions/{session_id}/events",
        json={
            "type": "message",
            "data": {
                "role": "user",
                "content": [{"type": "input_text", "text": "WAIT_FOR_CANCEL"}],
            },
        },
    )
    assert sent1.status_code == 202, sent1.text
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        recent = _read_wire(wire_log)[wire_before:]
        if any(e["msg"].get("method") == "session/prompt" for e in recent):
            break
        time.sleep(0.05)
    else:
        pytest.fail("Turn 1 prompt did not reach interruptible agent")

    interrupt_resp = client.post(
        f"/v1/sessions/{session_id}/events",
        json={"type": "interrupt"},
    )
    assert interrupt_resp.status_code == 202, interrupt_resp.text

    # Wait until session returns to idle after cancellation.
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        snap = client.get(f"/v1/sessions/{session_id}").json()
        if snap.get("status") == "idle":
            break
        time.sleep(0.05)
    else:
        pytest.fail(f"Session did not settle idle after interrupt: {snap}")

    # Turn 2 must succeed on the same session without 404 / acp_session_reports_unavailable.
    sent2 = client.post(
        f"/v1/sessions/{session_id}/events",
        json={
            "type": "message",
            "data": {
                "role": "user",
                "content": [{"type": "input_text", "text": "turn 2 after cancel"}],
            },
        },
    )
    assert sent2.status_code == 202, sent2.text
    snap2 = _wait_for_turn_settled(client, session_id, min_assistant_messages=1)
    assert snap2["status"] == "idle", (
        f"{snap2.get('last_task_error')}\nRUNNER LOG:\n{(root / 'runner.log').read_text()[-2000:]}"
    )
    replies = [
        item["data"]["content"][0]["text"]
        for item in snap2["items"]
        if item["type"] == "message" and item["data"].get("role") == "assistant"
    ]
    assert any("echo:turn 2 after cancel" in r for r in replies), replies
    recent = _read_wire(wire_log)[wire_before:]
    methods = [e["msg"].get("method") for e in recent]
    assert methods.count("session/new") == 1
    assert methods.count("session/cancel") >= 1
    assert methods.count("session/prompt") == 2
