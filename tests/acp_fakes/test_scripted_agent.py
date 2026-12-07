"""Direct stdio tests for the scripted fake ACP agent and its wire-log helpers."""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TextIO, cast

import pytest

from tests._helpers.live_server import terminate_process
from tests._helpers.polling import poll_until
from tests._helpers.stdio_jsonrpc import read_json_line, write_json_line
from tests.acp_fakes.scripted_agent import (
    ScriptedAgentSpecFiles,
    WireLog,
    build_scripted_acp_command,
    run_scripted_agent_cli,
    write_scripted_agent_spec,
)

_NEUTRAL_NS = "com.example/demo"
_RELAY_META_KEY = "ai.omnigent/extensionRelay"


@contextmanager
def _spawn_scripted(
    tmp_path: Path, name: str, spec: dict[str, Any]
) -> Iterator[tuple[subprocess.Popen[str], ScriptedAgentSpecFiles]]:
    files = write_scripted_agent_spec(tmp_path, name=name, spec=spec)
    proc = subprocess.Popen(
        shlex.split(files.command),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        yield proc, files
    finally:
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
        terminate_process(proc)


def _write(proc: subprocess.Popen[str], payload: dict[str, Any]) -> None:
    assert proc.stdin is not None
    write_json_line(cast(TextIO, proc.stdin), payload)


def _read(proc: subprocess.Popen[str], *, timeout_s: float = 5.0) -> dict[str, Any]:
    assert proc.stdout is not None
    return cast(dict[str, Any], read_json_line(cast(TextIO, proc.stdout), timeout_s=timeout_s))


def _init_and_new(
    proc: subprocess.Popen[str],
    *,
    client_capabilities: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    assert proc.stdin is not None and proc.stdout is not None
    _write(
        proc,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientCapabilities": client_capabilities or {},
            },
        },
    )
    init_resp = _read(proc)
    _write(
        proc,
        {"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": "/tmp"}},
    )
    new_resp = _read(proc)
    return init_resp, new_resp


def test_initialize_explicit_auto_and_omitted_extension_ack(tmp_path: Path) -> None:
    """Initialize supports explicit ack, auto-ack from offer, and omit_ack."""
    offer_caps = {
        "_meta": {
            _RELAY_META_KEY: {
                "v": 1,
                "namespaces": {_NEUTRAL_NS: [1, 2]},
            }
        }
    }

    with _spawn_scripted(
        tmp_path,
        "explicit",
        {
            "initialize": {
                "ack_extensions": {_NEUTRAL_NS: {"version": 1, "features": ["state"]}},
            }
        },
    ) as (proc, _files):
        init_resp, _ = _init_and_new(proc, client_capabilities=offer_caps)
        assert init_resp["result"]["agentCapabilities"]["_meta"] == {
            _NEUTRAL_NS: {"version": 1, "features": ["state"]}
        }

    with _spawn_scripted(
        tmp_path,
        "auto",
        {"initialize": {"auto_ack_extensions": True}},
    ) as (proc, _files):
        init_resp, _ = _init_and_new(proc, client_capabilities=offer_caps)
        assert init_resp["result"]["agentCapabilities"]["_meta"] == {
            _NEUTRAL_NS: {"version": 2, "features": []}
        }

    with _spawn_scripted(
        tmp_path,
        "omit",
        {
            "initialize": {
                "ack_extensions": {_NEUTRAL_NS: {"version": 1, "features": []}},
                "omit_ack": True,
            }
        },
    ) as (proc, _files):
        init_resp, _ = _init_and_new(proc, client_capabilities=offer_caps)
        assert "_meta" not in init_resp["result"]["agentCapabilities"]


def test_config_options_session_new_set_update_and_reject(tmp_path: Path) -> None:
    """session/new, session/set_config_option, and rejections maintain option state."""
    initial_options = [
        {
            "id": "interaction_mode",
            "name": "Interaction mode",
            "category": "mode",
            "currentValue": "supervised",
            "options": [
                {"value": "supervised", "name": "Supervised"},
                {"value": "autonomous", "name": "Autonomous"},
                {"value": "locked", "name": "Locked"},
            ],
        }
    ]
    spec = {
        "session_id": "cfg-session-1",
        "session_new": {"config_options": initial_options},
        "config_options": {
            "reject_values": {"interaction_mode": ["locked"]},
            "error_code": -32602,
            "error_message": "mode locked",
        },
        "prompt_steps": [
            {
                "op": "config_option_update",
                "config_options": [
                    {**initial_options[0], "currentValue": "supervised"},
                ],
            },
            {"op": "done"},
        ],
    }

    with _spawn_scripted(tmp_path, "cfg", spec) as (proc, _files):
        assert proc.stdin is not None and proc.stdout is not None
        _, new_resp = _init_and_new(proc)
        assert new_resp["result"]["sessionId"] == "cfg-session-1"
        assert new_resp["result"]["configOptions"][0]["currentValue"] == "supervised"

        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/set_config_option",
                "params": {
                    "sessionId": "cfg-session-1",
                    "configId": "interaction_mode",
                    "value": "autonomous",
                },
            },
        )
        set_ok = _read(proc)
        assert set_ok["id"] == 3
        assert set_ok["result"]["configOptions"][0]["currentValue"] == "autonomous"

        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "session/set_config_option",
                "params": {
                    "sessionId": "cfg-session-1",
                    "configId": "interaction_mode",
                    "value": "locked",
                },
            },
        )
        set_err = _read(proc)
        assert set_err["id"] == 4
        assert set_err["error"] == {"code": -32602, "message": "mode locked"}

        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "session/prompt",
                "params": {
                    "sessionId": "cfg-session-1",
                    "prompt": [{"type": "text", "text": "go"}],
                },
            },
        )
        upd = _read(proc)
        assert upd["method"] == "session/update"
        assert upd["params"]["update"]["sessionUpdate"] == "config_option_update"
        assert upd["params"]["update"]["configOptions"][0]["currentValue"] == "supervised"
        done = _read(proc)
        assert done == {"jsonrpc": "2.0", "id": 5, "result": {"stopReason": "end_turn"}}


def test_prompt_chunks_extension_request_and_bidirectional_wire_log(tmp_path: Path) -> None:
    """Chunks with messageId/_meta, extension_request, wait_replies, echo_reply, and WireLog."""
    spec = {
        "session_id": "wire-session-1",
        "initialize": {"ack_extensions": {_NEUTRAL_NS: {"version": 1, "features": []}}},
        "prompt_steps": [
            {
                "op": "chunk",
                "text": "hello ",
                "message_id": "msg-1",
                "meta": {f"{_NEUTRAL_NS}/actor": "lead"},
            },
            {
                "op": "extension_request",
                "id": 101,
                "method": f"_{_NEUTRAL_NS}/run_state",
                "seq": 1,
                "slot": "main",
                "state": {"phase": "working"},
            },
            {"op": "wait_replies", "ids": [101]},
            {"op": "echo_reply", "id": 101, "prefix": "ack="},
            {"op": "done", "stop_reason": "end_turn"},
        ],
    }

    with _spawn_scripted(tmp_path, "wire", spec) as (proc, files):
        assert proc.stdin is not None and proc.stdout is not None
        _init_and_new(proc)
        assert files.read_pid() == proc.pid

        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": "wire-session-1",
                    "prompt": [{"type": "text", "text": "hi"}],
                },
            },
        )
        chunk = _read(proc)
        assert chunk["params"]["update"] == {
            "sessionUpdate": "agent_message_chunk",
            "messageId": "msg-1",
            "content": {"type": "text", "text": "hello "},
            "_meta": {f"{_NEUTRAL_NS}/actor": "lead"},
        }

        ext_req = _read(proc)
        assert ext_req == {
            "jsonrpc": "2.0",
            "id": 101,
            "method": f"_{_NEUTRAL_NS}/run_state",
            "params": {
                "sessionId": "wire-session-1",
                "seq": 1,
                "slot": "main",
                "state": {"phase": "working"},
            },
        }

        _write(proc, {"jsonrpc": "2.0", "id": 101, "result": {"persistedSeq": 1}})
        echo = _read(proc)
        assert echo["params"]["update"]["content"]["text"] == 'ack={"persistedSeq": 1}'
        done = _read(proc)
        assert done == {"jsonrpc": "2.0", "id": 3, "result": {"stopReason": "end_turn"}}

        by_id = files.wire_log.wait_for_response_ids_sync({101}, timeout=2.0)
        assert by_id[101][0]["result"] == {"persistedSeq": 1}
        assert [m["method"] for m in files.wire_log.requests_by_method("session/prompt")] == [
            "session/prompt"
        ]
        dirs = {frame["_dir"] for frame in files.wire_log.transcript()}
        assert dirs == {"in", "out"}
        assert any(
            frame.get("method") == f"_{_NEUTRAL_NS}/run_state" for frame in files.wire_log.sent()
        )


def test_between_turns_extension_request_triggered_by_file(tmp_path: Path) -> None:
    """between_turns waits for trigger_file after turn 1 done, then sends request and waits."""
    trigger_file = tmp_path / "fire_between.flag"
    done_file = tmp_path / "between_done.flag"
    spec = {
        "session_id": "between-session-1",
        "turns": [
            [{"op": "chunk", "text": "turn 1"}, {"op": "done"}],
            [{"op": "chunk", "text": "turn 2"}, {"op": "done"}],
        ],
        "between_turns": [
            {
                "after_turn": 1,
                "trigger_file": str(trigger_file),
                "steps": [
                    {
                        "op": "extension_request",
                        "id": 501,
                        "method": f"_{_NEUTRAL_NS}/run_state",
                        "seq": 2,
                        "state": {"phase": "idle_update"},
                    },
                    {"op": "wait_replies", "ids": [501]},
                    {"op": "touch_file", "path": str(done_file), "content": {"acked": True}},
                ],
            }
        ],
    }

    with _spawn_scripted(tmp_path, "between", spec) as (proc, files):
        assert proc.stdin is not None and proc.stdout is not None
        _init_and_new(proc)

        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": "between-session-1",
                    "prompt": [{"type": "text", "text": "1"}],
                },
            },
        )
        _ = _read(proc)
        done = _read(proc)
        assert done["id"] == 3
        assert not done_file.exists()

        trigger_file.write_text("go", encoding="utf-8")
        between_req = _read(proc)
        assert between_req == {
            "jsonrpc": "2.0",
            "id": 501,
            "method": f"_{_NEUTRAL_NS}/run_state",
            "params": {
                "sessionId": "between-session-1",
                "seq": 2,
                "state": {"phase": "idle_update"},
            },
        }
        _write(proc, {"jsonrpc": "2.0", "id": 501, "result": {"persistedSeq": 2}})
        poll_until(done_file.exists, timeout_s=5.0)
        assert files.wire_log.responses_by_id()[501][0]["result"] == {"persistedSeq": 2}


def test_elicitation_cancel_request_and_session_cancel(tmp_path: Path) -> None:
    """Supports elicitation/create, $/cancel_request, and session/cancel via on_cancel."""
    spec = {
        "session_id": "elicit-session-1",
        "on_cancel": [{"op": "done", "stop_reason": "cancelled"}],
        "turns": [
            [
                {
                    "op": "elicitation",
                    "id": 201,
                    "message": "Pick a color",
                    "requested_schema": {
                        "type": "object",
                        "properties": {"color": {"type": "string"}},
                    },
                    "meta": {f"{_NEUTRAL_NS}/prompt": "p-1"},
                },
                {"op": "cancel_request", "request_id": 201},
                {"op": "wait_notification", "method": "session/cancel"},
            ]
        ],
    }

    with _spawn_scripted(tmp_path, "elicit", spec) as (proc, files):
        assert proc.stdin is not None and proc.stdout is not None
        _init_and_new(proc)

        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": "elicit-session-1",
                    "prompt": [{"type": "text", "text": "ask"}],
                },
            },
        )
        elicit_req = _read(proc)
        assert elicit_req == {
            "jsonrpc": "2.0",
            "id": 201,
            "method": "elicitation/create",
            "params": {
                "sessionId": "elicit-session-1",
                "mode": "form",
                "message": "Pick a color",
                "requestedSchema": {
                    "type": "object",
                    "properties": {"color": {"type": "string"}},
                },
                "_meta": {f"{_NEUTRAL_NS}/prompt": "p-1"},
            },
        }
        cancel_notif = _read(proc)
        assert cancel_notif == {
            "jsonrpc": "2.0",
            "method": "$/cancel_request",
            "params": {"requestId": 201},
        }

        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "method": "session/cancel",
                "params": {"sessionId": "elicit-session-1"},
            },
        )
        cancelled = _read(proc)
        assert cancelled == {"jsonrpc": "2.0", "id": 3, "result": {"stopReason": "cancelled"}}
        assert len(files.wire_log.requests_by_method("session/cancel")) == 1


def test_on_cancel_request_and_wait_replies_does_not_deadlock(tmp_path: Path) -> None:
    """on_cancel runs off the stdin reader so emitting a request + wait_replies succeeds."""
    spec = {
        "initialize": {"auto_ack_extensions": True},
        "prompt_steps": [
            {"op": "chunk", "text": "working"},
            {"op": "wait_notification", "method": "session/cancel"},
        ],
        "on_cancel": [
            {
                "op": "elicitation",
                "id": 801,
                "message": "Confirm cancel cleanup?",
                "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
            },
            {"op": "wait_replies", "ids": [801]},
            {"op": "echo_reply", "id": 801, "prefix": "cancel-reply="},
            {"op": "done", "stop_reason": "cancelled"},
        ],
    }
    with _spawn_scripted(tmp_path, "cancel-wait-reply", spec) as (proc, _files):
        _init_and_new(proc)
        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": "fake-session-1",
                    "prompt": [{"type": "text", "text": "x"}],
                },
            },
        )
        chunk = _read(proc)
        assert chunk["params"]["update"]["content"]["text"] == "working"

        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "method": "session/cancel",
                "params": {"sessionId": "fake-session-1"},
            },
        )
        elicit_req = _read(proc)
        assert elicit_req["id"] == 801
        assert elicit_req["method"] == "elicitation/create"

        # Client replies to the cancel-hook request while stdin stays actively drained.
        _write(
            proc,
            {"jsonrpc": "2.0", "id": 801, "result": {"action": "accept", "content": {"ok": True}}},
        )
        echo = _read(proc)
        assert (
            echo["params"]["update"]["content"]["text"]
            == 'cancel-reply={"action": "accept", "content": {"ok": true}}'
        )
        cancelled = _read(proc)
        assert cancelled["id"] == 3
        assert cancelled["result"] == {"stopReason": "cancelled"}


def test_deliberate_exit_flushes_and_exits_with_code(tmp_path: Path) -> None:
    """The exit step flushes prior output and terminates with the configured exit code."""
    spec = {
        "prompt_steps": [
            {"op": "chunk", "text": "dying"},
            {"op": "exit", "code": 42},
        ]
    }
    with _spawn_scripted(tmp_path, "exit", spec) as (proc, _files):
        assert proc.stdin is not None and proc.stdout is not None
        _init_and_new(proc)
        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": "scripted-session-1",
                    "prompt": [{"type": "text", "text": "x"}],
                },
            },
        )
        chunk = _read(proc)
        assert chunk["params"]["update"]["content"]["text"] == "dying"
        exit_code = proc.wait(timeout=5.0)
        assert exit_code == 42


def test_stdin_eof_exits_boundedly_when_stdout_pipe_is_full(tmp_path: Path) -> None:
    """Closing stdin exits boundedly even if the worker is blocked on a full stdout pipe."""
    # Emit >1 MiB across consecutive chunks so the OS stdout pipe buffer fills and
    # blocks the worker thread while it holds _io_lock.
    payload = "x" * 16_384
    spec = {
        "prompt_steps": [
            *[{"op": "chunk", "text": payload} for _ in range(80)],
            {"op": "done", "stop_reason": "end_turn"},
        ]
    }
    with _spawn_scripted(tmp_path, "full-pipe-eof", spec) as (proc, files):
        assert proc.stdin is not None and proc.stdout is not None
        _init_and_new(proc)
        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": "scripted-session-1",
                    "prompt": [{"type": "text", "text": "flood"}],
                },
            },
        )
        # Wait until the agent has logged the outbound batch and entered stdout.write().
        poll_until(
            lambda: any(m.get("method") == "session/update" for m in files.wire_log.sent()),
            timeout_s=5.0,
            interval_s=0.02,
        )

        # Leave stdout completely unread and close stdin; process must exit boundedly.
        proc.stdin.close()
        exit_code = proc.wait(timeout=4.0)
        assert exit_code == 0


def test_stdin_eof_exits_boundedly_with_multiple_blocked_between_turn_writers(
    tmp_path: Path,
) -> None:
    """Multiple blocked between-turn writers share one bounded shutdown deadline on stdin EOF."""
    payload = "x" * 16_384
    trigger_file = tmp_path / "trigger_multi_flood"
    started_files = [tmp_path / f"writer_started_{i}" for i in range(5)]
    spec = {
        "session_id": "multi-flood-session-1",
        "turns": [[{"op": "done"}]],
        "between_turns": [
            {
                "after_turn": 1,
                "trigger_file": str(trigger_file),
                "steps": [
                    {"op": "touch_file", "path": str(started_file)},
                    *[{"op": "chunk", "text": payload} for _ in range(80)],
                ],
            }
            for started_file in started_files
        ],
    }
    with _spawn_scripted(tmp_path, "multi-writer-full-pipe-eof", spec) as (proc, files):
        assert proc.stdin is not None and proc.stdout is not None
        _init_and_new(proc)
        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": "multi-flood-session-1",
                    "prompt": [{"type": "text", "text": "done-only"}],
                },
            },
        )
        done = _read(proc)
        assert done["id"] == 3

        # Trigger all 5 between-turn writers concurrently and leave stdout unread.
        trigger_file.write_text("go", encoding="utf-8")
        poll_until(
            lambda: (
                all(path.exists() for path in started_files)
                and any(m.get("method") == "session/update" for m in files.wire_log.sent())
            ),
            timeout_s=5.0,
            interval_s=0.02,
        )

        # With 5 blocked writers, per-thread 1.0s joins would exceed 4.0s; a shared
        # 1.0s deadline must exit cleanly well within timeout=4.0.
        proc.stdin.close()
        exit_code = proc.wait(timeout=4.0)
        assert exit_code == 0


def test_build_scripted_acp_command_compat_extension_ack_and_config_options(
    tmp_path: Path,
) -> None:
    """build_scripted_acp_command preserves empty extension_ack={} and legacy configOptions."""
    seeded_options = [
        {
            "id": "model",
            "name": "Model",
            "currentValue": "alpha",
            "options": [
                {"value": "alpha", "name": "Alpha"},
                {"value": "beta", "name": "Beta"},
            ],
        }
    ]
    gamma_options = [
        {
            "id": "model",
            "name": "Model",
            "currentValue": "gamma",
            "options": [
                {"value": "alpha", "name": "Alpha"},
                {"value": "beta", "name": "Beta"},
                {"value": "gamma", "name": "Gamma"},
            ],
        }
    ]
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="compat-resume",
        session_id="compat-sid-1",
        extension_ack={},
        resume_capability={},
        resume_result={"configOptions": seeded_options},
        prompt_steps=[
            {"op": "config_option_update", "config_options": gamma_options},
            {"op": "done"},
        ],
    )
    proc = subprocess.Popen(
        shlex.split(cmd),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        init_reply, new_reply = _init_and_new(proc)
        agent_caps = init_reply["result"]["agentCapabilities"]
        assert agent_caps["_meta"] == {}
        assert agent_caps["sessionCapabilities"] == {"resume": {}}
        assert new_reply["result"] == {"sessionId": "compat-sid-1"}

        # Before session/resume, set_config_option mutates the seeded resume_result table.
        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/set_config_option",
                "params": {"sessionId": "compat-sid-1", "configId": "model", "value": "beta"},
            },
        )
        set_reply = _read(proc)
        assert "error" not in set_reply
        assert set_reply["result"]["configOptions"][0]["currentValue"] == "beta"

        # Emitting config_option_update in compat mode must not mutate stored options.
        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "session/prompt",
                "params": {
                    "sessionId": "compat-sid-1",
                    "prompt": [{"type": "text", "text": "emit update"}],
                },
            },
        )
        update_notif = _read(proc)
        assert update_notif["method"] == "session/update"
        assert update_notif["params"]["update"]["configOptions"][0]["currentValue"] == "gamma"
        prompt_done = _read(proc)
        assert prompt_done["id"] == 4

        # Unknown config ID returns the unchanged stored table (still beta, not gamma)
        # without -32602.
        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "session/set_config_option",
                "params": {"sessionId": "compat-sid-1", "configId": "unknown", "value": "x"},
            },
        )
        unknown_reply = _read(proc)
        assert "error" not in unknown_reply
        assert unknown_reply["result"]["configOptions"][0]["currentValue"] == "beta"
    finally:
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
        terminate_process(proc)

    # Compat command logs incoming frames only, preserving raw JSONL consumers.
    wire = WireLog(log_path)
    assert [e["dir"] for e in wire.entries()] == ["in", "in", "in", "in", "in"]

    # Contrast: extension_ack=None omits agentCapabilities._meta completely.
    cmd_none, _ = build_scripted_acp_command(
        tmp_path,
        name="compat-no-ack",
        session_id="compat-sid-2",
        extension_ack=None,
        prompt_steps=[{"op": "done"}],
    )
    proc_none = subprocess.Popen(
        shlex.split(cmd_none),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        init_none, _ = _init_and_new(proc_none)
        assert "_meta" not in init_none["result"]["agentCapabilities"]
    finally:
        if proc_none.stdin is not None and not proc_none.stdin.closed:
            proc_none.stdin.close()
        terminate_process(proc_none)


def test_dsl_config_option_update_populates_subsequent_session_new(tmp_path: Path) -> None:
    """In I12 DSL mode without initial options, config_option_update seeds later session/new."""
    learned_options = [
        {
            "id": "model",
            "name": "Model",
            "currentValue": "gamma",
            "options": [
                {"value": "alpha", "name": "Alpha"},
                {"value": "gamma", "name": "Gamma"},
            ],
        }
    ]
    spec = {
        "session_id": "dsl-cfg-learn-1",
        "turns": [
            [
                {"op": "config_option_update", "config_options": learned_options},
                {"op": "done"},
            ]
        ],
    }
    with _spawn_scripted(tmp_path, "dsl-cfg-learn", spec) as (proc, _files):
        _, first_new = _init_and_new(proc)
        assert "configOptions" not in first_new["result"]

        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": "dsl-cfg-learn-1",
                    "prompt": [{"type": "text", "text": "learn options"}],
                },
            },
        )
        update_notif = _read(proc)
        assert update_notif["method"] == "session/update"
        prompt_done = _read(proc)
        assert prompt_done["id"] == 3

        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "session/new",
                "params": {"cwd": str(tmp_path), "mcpServers": []},
            },
        )
        second_new = _read(proc)
        assert second_new["id"] == 4
        assert second_new["result"]["configOptions"] == learned_options


def test_sigterm_during_active_prompt_emits_only_cancelled(tmp_path: Path) -> None:
    """SIGTERM during a prompt emits cancelled once without a duplicate end_turn."""
    ready_file = tmp_path / "sigterm_ready.txt"
    release_file = tmp_path / "sigterm_release.txt"
    spec = {
        "session_id": "sigterm-single-reply-1",
        "sigterm_cancel_exit_delay": 0.25,
        "turns": [
            [
                {"op": "chunk", "text": "started"},
                {"op": "touch_file", "path": str(ready_file), "content": "ready"},
                {"op": "wait_file", "path": str(release_file)},
                {"op": "done", "stop_reason": "end_turn"},
            ]
        ],
    }
    with _spawn_scripted(tmp_path, "sigterm-single-reply", spec) as (proc, files):
        assert proc.stdout is not None
        _init_and_new(proc)
        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": "sigterm-single-reply-1",
                    "prompt": [{"type": "text", "text": "slow turn"}],
                },
            },
        )
        chunk_notif = _read(proc)
        assert chunk_notif["method"] == "session/update"
        poll_until(ready_file.exists, timeout_s=5.0, interval_s=0.01)

        proc.send_signal(signal.SIGTERM)
        cancelled_reply = _read(proc)
        assert cancelled_reply == {
            "jsonrpc": "2.0",
            "id": 3,
            "result": {"stopReason": "cancelled"},
        }
        # Unblock the worker while the agent is still in sigterm_cancel_exit_delay;
        # the worker must not emit a duplicate end_turn reply for id 3.
        release_file.write_text("go", encoding="utf-8")

        exit_code = proc.wait(timeout=3.0)
        assert exit_code == 0

        remaining = [json.loads(line) for line in proc.stdout.read().splitlines() if line.strip()]
        assert [msg for msg in remaining if msg.get("id") == 3] == []

        logged_replies = [msg for msg in files.wire_log.sent() if msg.get("id") == 3]
        assert len(logged_replies) == 1
        assert logged_replies[0]["result"] == {"stopReason": "cancelled"}


def test_sigterm_with_full_unread_stdout_pipe_exits_boundedly(tmp_path: Path) -> None:
    """SIGTERM exits boundedly when the worker holds _io_lock on a full stdout pipe."""
    payload = "x" * 16_384
    spec = {
        "session_id": "sigterm-full-pipe-1",
        "sigterm_cancel_exit_delay": 0.05,
        "prompt_steps": [
            *[{"op": "chunk", "text": payload} for _ in range(80)],
            {"op": "wait_notification", "method": "never/sent"},
        ],
    }
    with _spawn_scripted(tmp_path, "sigterm-full-pipe", spec) as (proc, files):
        assert proc.stdout is not None
        _init_and_new(proc)
        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": "sigterm-full-pipe-1",
                    "prompt": [{"type": "text", "text": "flood"}],
                },
            },
        )
        poll_until(
            lambda: any(m.get("method") == "session/update" for m in files.wire_log.sent()),
            timeout_s=5.0,
            interval_s=0.02,
        )

        started = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        exit_code = proc.wait(timeout=2.0)
        elapsed = time.monotonic() - started
        assert exit_code == 0
        assert elapsed < 2.0


def test_sigterm_with_full_unread_stdout_pipe_and_free_lock_exits_boundedly(
    tmp_path: Path,
) -> None:
    """SIGTERM exits boundedly when _io_lock is free but the stdout pipe is already full."""
    ready_file = tmp_path / "sigterm_free_lock_ready.txt"
    spec = {
        "session_id": "sigterm-free-lock-full-pipe-1",
        "sigterm_cancel_exit_delay": 0.05,
        "prompt_steps": [
            {"op": "touch_file", "path": str(ready_file), "content": "ready"},
            {"op": "wait_notification", "method": "never/sent"},
        ],
    }
    files = write_scripted_agent_spec(tmp_path, name="sigterm-free-lock-full-pipe", spec=spec)
    read_fd, write_fd = os.pipe()
    stdout_reader = os.fdopen(read_fd, "r", encoding="utf-8")
    proc = subprocess.Popen(
        shlex.split(files.command),
        stdin=subprocess.PIPE,
        stdout=write_fd,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdin is not None
        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": 1, "clientCapabilities": {}},
            },
        )
        assert read_json_line(stdout_reader, timeout_s=5.0)["id"] == 1
        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/new",
                "params": {"cwd": str(tmp_path), "mcpServers": []},
            },
        )
        assert read_json_line(stdout_reader, timeout_s=5.0)["id"] == 2

        _write(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": "sigterm-free-lock-full-pipe-1",
                    "prompt": [{"type": "text", "text": "parked"}],
                },
            },
        )
        poll_until(ready_file.exists, timeout_s=5.0, interval_s=0.01)

        # Fill the shared stdout pipe while the worker is parked and _io_lock is free,
        # then restore blocking mode so _on_sigterm itself must avoid blocking writes.
        os.set_blocking(write_fd, False)
        try:
            while True:
                os.write(write_fd, b" " * 4096)
        except BlockingIOError:
            pass
        os.set_blocking(write_fd, True)

        started = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        exit_code = proc.wait(timeout=2.0)
        elapsed = time.monotonic() - started
        assert exit_code == 0
        assert elapsed < 2.0
    finally:
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
        terminate_process(proc)
        os.close(write_fd)
        stdout_reader.close()


def test_run_scripted_agent_cli_restores_sigterm_on_fail_start_count(tmp_path: Path) -> None:
    """In-process run_scripted_agent_cli restores SIGTERM even on fail_start_count exit."""
    spec = {
        "session_id": "sigterm-restore-1",
        "sigterm_cancel_exit_delay": 0.0,
        "fail_start_count": 1,
        "fail_state_path": str(tmp_path / "fail_count.txt"),
    }
    spec_path = tmp_path / "spec.json"
    log_path = tmp_path / "wire.jsonl"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    def _sentinel_handler(_signum: int, _frame: Any) -> None:
        return None

    original = signal.signal(signal.SIGTERM, _sentinel_handler)
    try:
        with pytest.raises(SystemExit) as exc_info:
            run_scripted_agent_cli([str(spec_path), str(log_path)])
        assert exc_info.value.code == 1
        assert signal.getsignal(signal.SIGTERM) is _sentinel_handler
    finally:
        signal.signal(signal.SIGTERM, original)
