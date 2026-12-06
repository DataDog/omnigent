"""Scripted stdio ACP fake agent that logs every client message to JSONL.

Tests pass a JSON-serializable turn script; the subprocess executes each step on
``session/prompt`` and appends every line it reads from stdin to a JSONL file so
tests can assert exact wire responses and ordering without mocking transport I/O.

Supported step dicts inside ``prompt_steps`` (or per-turn list in ``turns``):
- ``{"op": "chunk", "text": "..."}`` — send ``agent_message_chunk``
- ``{"op": "config_option_update", "config_options": [...]}`` — send ``config_option_update``
- ``{"op": "request", "id": 101, "method": "...", "params": {...}}`` — send agent request
- ``{"op": "permission", "id": 601, "title": "shell", "options": [...]}`` — send permission ask
- ``{"op": "wait_replies", "ids": [601]}`` — wait until client replies arrive for those ids
- ``{"op": "wait_notification", "method": "..."}`` — wait for a client notification
- ``{"op": "done", "stop_reason": "end_turn"}`` — answer ``session/prompt`` with a result
- ``{"op": "prompt_error", "code": -32000, "message": "..."}`` — answer prompt with an error
- ``{"op": "sleep", "seconds": 0.1}`` — pause before the next step
- ``{"op": "exit", "code": 0}`` — exit immediately (triggers stdout EOF)
"""

from __future__ import annotations

import asyncio
import json
import shlex
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor

_SCRIPTED_AGENT_PROGRAM = r"""
import json
import os
import signal
import sys
import time

SCRIPT_PATH = sys.argv[1]
LOG_PATH = sys.argv[2]
START = time.monotonic()

with open(SCRIPT_PATH, encoding="utf-8") as fh:
    SPEC = json.load(fh)

PID_PATH = SPEC.get("pid_path")
if PID_PATH:
    with open(PID_PATH, "w", encoding="utf-8") as pid_fh:
        pid_fh.write(str(os.getpid()))
        pid_fh.flush()

FAIL_STATE_PATH = SPEC.get("fail_state_path")
FAIL_START_COUNT = int(SPEC.get("fail_start_count", 0))
if FAIL_STATE_PATH and FAIL_START_COUNT > 0:
    try:
        with open(FAIL_STATE_PATH, encoding="utf-8") as sfh:
            seen_starts = int(sfh.read().strip() or 0)
    except FileNotFoundError:
        seen_starts = 0
    with open(FAIL_STATE_PATH, "w", encoding="utf-8") as sfh:
        sfh.write(str(seen_starts + 1))
        sfh.flush()
    if seen_starts < FAIL_START_COUNT:
        sys.exit(1)

SESSION_ID = SPEC.get("session_id", "scripted-session-1")
TURNS = SPEC.get("turns") or [SPEC.get("prompt_steps", [])]
RESUME_TURNS = SPEC.get("resume_turns")
SIGTERM_CANCEL_EXIT_DELAY = SPEC.get("sigterm_cancel_exit_delay")
EXTENSION_ACK = SPEC.get("extension_ack")
HAS_RESUME_CAP = "resume_capability" in SPEC
RESUME_CAP = SPEC.get("resume_capability")
RESUME_ERROR = SPEC.get("resume_error")
RESUME_SESSION_ID = SPEC.get("resume_session_id")
RESUME_RESULT = SPEC.get("resume_result")
FAIL_BEFORE_RESUME_COUNT = int(SPEC.get("fail_before_resume_count", 0))
ACTIVE_CONFIG_OPTIONS = (
    list(RESUME_RESULT.get("configOptions", []))
    if isinstance(RESUME_RESULT, dict) and isinstance(RESUME_RESULT.get("configOptions"), list)
    else []
)


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def log_raw(raw):
    with open(LOG_PATH, "a", encoding="utf-8") as log_fh:
        log_fh.write(json.dumps({"t": round(time.monotonic() - START, 4), "raw": raw}) + "\n")
        log_fh.flush()


def run_step(step, prompt_id, sid):
    op = step["op"]
    if op == "chunk":
        send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": step["text"]},
                    },
                },
            }
        )
    elif op == "config_option_update":
        send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "config_option_update",
                        "configOptions": step["config_options"],
                    },
                },
            }
        )
    elif op == "request":
        params = dict(step.get("params") or {})
        params.setdefault("sessionId", sid)
        send(
            {
                "jsonrpc": "2.0",
                "id": step["id"],
                "method": step["method"],
                "params": params,
            }
        )
    elif op == "permission":
        options = step.get("options") or [
            {"optionId": "ok", "kind": "allow_once"},
            {"optionId": "no", "kind": "reject_once"},
        ]
        send(
            {
                "jsonrpc": "2.0",
                "id": step["id"],
                "method": "session/request_permission",
                "params": {
                    "sessionId": sid,
                    "toolCall": {
                        "title": step.get("title", "shell"),
                        "kind": step.get("kind", "execute"),
                        "rawInput": step.get("raw_input", {"command": "echo ok"}),
                    },
                    "options": options,
                },
            }
        )
    elif op == "done":
        send(
            {
                "jsonrpc": "2.0",
                "id": prompt_id,
                "result": {"stopReason": step.get("stop_reason", "end_turn")},
            }
        )
    elif op == "prompt_error":
        send(
            {
                "jsonrpc": "2.0",
                "id": prompt_id,
                "error": {
                    "code": step.get("code", -32000),
                    "message": step.get("message", "prompt failed"),
                },
            }
        )
    elif op == "sleep":
        time.sleep(float(step["seconds"]))
    elif op == "exit":
        sys.exit(int(step.get("code", 0)))


turn_index = 0
resumed_session = False
active_prompt_id = None


def _on_sigterm(_signum, _frame):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if active_prompt_id is not None:
        send({"jsonrpc": "2.0", "id": active_prompt_id, "result": {"stopReason": "cancelled"}})
    delay = float(SIGTERM_CANCEL_EXIT_DELAY or 0.0)
    if delay > 0:
        time.sleep(delay)
    os._exit(0)


if SIGTERM_CANCEL_EXIT_DELAY is not None:
    signal.signal(signal.SIGTERM, _on_sigterm)
active_sid = SESSION_ID
remaining_steps = []
waiting_reply_ids = set()
received_reply_ids = set()
waiting_notification = None
received_notifications = set()


def drain_steps():
    global remaining_steps, waiting_reply_ids, waiting_notification
    while remaining_steps:
        step = remaining_steps[0]
        if step["op"] == "wait_replies":
            needed = set(step["ids"]) - received_reply_ids
            if needed:
                waiting_reply_ids = needed
                return
            remaining_steps.pop(0)
            continue
        if step["op"] == "wait_notification":
            target = step["method"]
            if target not in received_notifications:
                waiting_notification = target
                return
            remaining_steps.pop(0)
            continue
        remaining_steps.pop(0)
        run_step(step, active_prompt_id, active_sid)


for raw_line in sys.stdin:
    raw = raw_line.rstrip("\n")
    if not raw.strip():
        continue
    log_raw(raw)
    msg = json.loads(raw)
    mid = msg.get("id")
    method = msg.get("method")

    if method == "initialize":
        agent_caps = {"promptCapabilities": {"image": False}}
        if EXTENSION_ACK is not None:
            agent_caps["_meta"] = EXTENSION_ACK
        if HAS_RESUME_CAP:
            agent_caps["sessionCapabilities"] = {"resume": RESUME_CAP}
        send(
            {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "protocolVersion": 1,
                    "agentCapabilities": agent_caps,
                },
            }
        )
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": SESSION_ID}})
    elif method == "session/resume":
        if FAIL_STATE_PATH and FAIL_BEFORE_RESUME_COUNT > 0:
            try:
                with open(FAIL_STATE_PATH, encoding="utf-8") as sfh:
                    seen = int(sfh.read().strip() or 0)
            except FileNotFoundError:
                seen = 0
            with open(FAIL_STATE_PATH, "w", encoding="utf-8") as sfh:
                sfh.write(str(seen + 1))
                sfh.flush()
            if seen < FAIL_BEFORE_RESUME_COUNT:
                sys.exit(1)
        resumed_session = True
        if RESUME_ERROR is not None:
            send({"jsonrpc": "2.0", "id": mid, "error": RESUME_ERROR})
        elif isinstance(RESUME_RESULT, dict):
            active_sid = (
                RESUME_RESULT.get("sessionId")
                if isinstance(RESUME_RESULT.get("sessionId"), str)
                else msg["params"]["sessionId"]
            )
            send({"jsonrpc": "2.0", "id": mid, "result": RESUME_RESULT})
        else:
            resumed_sid = (
                RESUME_SESSION_ID
                if RESUME_SESSION_ID is not None
                else msg["params"]["sessionId"]
            )
            active_sid = resumed_sid
            send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": resumed_sid}})
    elif method == "session/set_config_option":
        config_id = msg.get("params", {}).get("configId")
        value = msg.get("params", {}).get("value")
        updated = []
        for opt in ACTIVE_CONFIG_OPTIONS:
            entry = dict(opt)
            if entry.get("id") == config_id:
                entry["currentValue"] = value
            updated.append(entry)
        ACTIVE_CONFIG_OPTIONS[:] = updated
        send({"jsonrpc": "2.0", "id": mid, "result": {"configOptions": updated}})
    elif method == "session/prompt":
        active_prompt_id = mid
        active_sid = msg["params"]["sessionId"]
        active_turns = RESUME_TURNS if (resumed_session and RESUME_TURNS) else TURNS
        idx = min(turn_index, len(active_turns) - 1)
        turn_index += 1
        remaining_steps = list(active_turns[idx])
        waiting_reply_ids = set()
        waiting_notification = None
        drain_steps()
    elif mid is not None and method is None:
        received_reply_ids.add(mid)
        waiting_reply_ids.discard(mid)
        if not waiting_reply_ids and waiting_notification is None:
            drain_steps()
    elif mid is None and method is not None:
        received_notifications.add(method)
        if waiting_notification == method:
            waiting_notification = None
            drain_steps()
"""


@dataclass(frozen=True)
class ScriptedAcpAgent:
    """Handle to a scripted fake ACP agent and its wire-capture log."""

    executor: AcpExecutor
    log_path: Path

    def received(self) -> list[dict[str, Any]]:
        """Return every JSON-RPC frame the agent received from the client, in order."""
        if not self.log_path.exists():
            return []
        messages: list[dict[str, Any]] = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            frame = json.loads(record["raw"])
            frame["_t"] = record["t"]
            messages.append(frame)
        return messages

    def responses_by_id(self) -> dict[Any, list[dict[str, Any]]]:
        """Group client->agent JSON-RPC responses by request id (preserves duplicates)."""
        grouped: dict[Any, list[dict[str, Any]]] = {}
        for msg in self.received():
            if "method" not in msg and msg.get("id") is not None:
                grouped.setdefault(msg["id"], []).append(msg)
        return grouped

    async def wait_for_response_ids(
        self, expected_ids: set[Any], *, timeout: float = 2.0
    ) -> dict[Any, list[dict[str, Any]]]:
        """Poll the agent's log until every id in *expected_ids* has been received."""
        deadline = time.monotonic() + timeout
        while True:
            by_id = self.responses_by_id()
            if expected_ids.issubset(by_id):
                return by_id
            if time.monotonic() >= deadline:
                raise AssertionError(
                    f"Timed out waiting for replies to {sorted(expected_ids)}; "
                    f"received {sorted(by_id)}"
                )
            await asyncio.sleep(0.01)

    async def wait_for_barrier(
        self, tag: str = "barrier", *, timeout: float = 2.0
    ) -> dict[Any, list[dict[str, Any]]]:
        """Send a FIFO sentinel notification and wait until the agent logs it."""
        await self.executor._send(
            {"jsonrpc": "2.0", "method": "test/barrier", "params": {"tag": tag}}
        )
        deadline = time.monotonic() + timeout
        while True:
            received = self.received()
            if any(
                msg.get("method") == "test/barrier"
                and isinstance(msg.get("params"), dict)
                and msg["params"].get("tag") == tag
                for msg in received
            ):
                return self.responses_by_id()
            if time.monotonic() >= deadline:
                raise AssertionError(f"Timed out waiting for barrier {tag!r}")
            await asyncio.sleep(0.01)


def build_scripted_acp_command(
    tmp_path: Path,
    *,
    name: str = "ScriptedTest",
    prompt_steps: list[dict[str, Any]] | None = None,
    turns: list[list[dict[str, Any]]] | None = None,
    session_id: str = "scripted-session-1",
    extension_ack: dict[str, dict[str, Any]] | None = None,
    resume_capability: Any = ...,
    resume_error: dict[str, Any] | None = None,
    resume_session_id: str | None = None,
    resume_result: dict[str, Any] | None = None,
    fail_start_count: int = 0,
    fail_before_resume_count: int = 0,
    pid_path: Path | None = None,
    resume_turns: list[list[dict[str, Any]]] | None = None,
    sigterm_cancel_exit_delay: float | None = None,
) -> tuple[str, Path]:
    """Write a scripted fake ACP agent to *tmp_path* and return ``(cmd, log_path)``."""
    agent_path = tmp_path / f"scripted_agent_{name}.py"
    script_path = tmp_path / f"scripted_spec_{name}.json"
    log_path = tmp_path / f"scripted_recv_{name}.jsonl"

    agent_path.write_text(_SCRIPTED_AGENT_PROGRAM, encoding="utf-8")
    spec: dict[str, Any] = {"session_id": session_id}
    if turns is not None:
        spec["turns"] = turns
    else:
        spec["prompt_steps"] = prompt_steps or []
    if extension_ack is not None:
        spec["extension_ack"] = extension_ack
    if resume_capability is not ...:
        spec["resume_capability"] = resume_capability
    if resume_error is not None:
        spec["resume_error"] = resume_error
    if resume_session_id is not None:
        spec["resume_session_id"] = resume_session_id
    if resume_result is not None:
        spec["resume_result"] = resume_result
    if fail_start_count > 0 or fail_before_resume_count > 0:
        spec["fail_state_path"] = str(tmp_path / f"scripted_fail_{name}.txt")
        spec["fail_start_count"] = fail_start_count
        spec["fail_before_resume_count"] = fail_before_resume_count
    if pid_path is not None:
        spec["pid_path"] = str(pid_path)
    if resume_turns is not None:
        spec["resume_turns"] = resume_turns
    if sigterm_cancel_exit_delay is not None:
        spec["sigterm_cancel_exit_delay"] = sigterm_cancel_exit_delay
    script_path.write_text(json.dumps(spec), encoding="utf-8")
    cmd = shlex.join([sys.executable, str(agent_path), str(script_path), str(log_path)])
    return cmd, log_path


def make_scripted_acp_agent(
    tmp_path: Path,
    *,
    name: str = "ScriptedTest",
    prompt_steps: list[dict[str, Any]] | None = None,
    turns: list[list[dict[str, Any]]] | None = None,
    session_id: str = "scripted-session-1",
    fs_delegation: bool = False,
    extension_ack: dict[str, dict[str, Any]] | None = None,
    resume_capability: Any = ...,
    resume_error: dict[str, Any] | None = None,
    resume_session_id: str | None = None,
    fail_start_count: int = 0,
    fail_before_resume_count: int = 0,
    pid_path: Path | None = None,
    acp_extensions: tuple[str, ...] = (),
    standard_subagents: bool = True,
) -> ScriptedAcpAgent:
    """Create an :class:`AcpExecutor` backed by a hermetic scripted fake agent."""
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name=name,
        prompt_steps=prompt_steps,
        turns=turns,
        session_id=session_id,
        extension_ack=extension_ack,
        resume_capability=resume_capability,
        resume_error=resume_error,
        resume_session_id=resume_session_id,
        fail_start_count=fail_start_count,
        fail_before_resume_count=fail_before_resume_count,
        pid_path=pid_path,
    )
    executor = AcpExecutor(
        AcpAgentConfig(
            command=cmd,
            name=name,
            omnigent_mcp=False,
            acp_extensions=acp_extensions,
            standard_subagents=standard_subagents,
        ),
        cwd=str(tmp_path),
    )
    if fs_delegation:
        executor._fs_delegation = True
    return ScriptedAcpAgent(executor=executor, log_path=log_path)
