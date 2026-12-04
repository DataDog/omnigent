"""End-to-end test: mid-session model switch on an opted, advertising ACP agent stays live.

Exercises the full server -> runner -> HarnessProcessManager -> harness subprocess
-> AcpExecutor -> ACP agent subprocess stack with an uncurated ACP agent that
opts into ACP extensions (arming the VIT-2220 continuity guard) and advertises a
``model`` config option. Verifies that:

1. Switching ``model_override`` via ``PATCH /v1/sessions/{id}`` applies live via
   ``session/set_config_option`` on the SAME ACP agent PID and SAME ACP session ID
   with zero ``harness_respawn_model_switch`` log lines.
2. The next turn runs on the new model.
3. Selecting an unadvertised model is rejected cleanly without killing or respawning
   the session, and a follow-up turn on a valid model still succeeds on the same
   process and session.

Run::

    uv run --no-sync pytest tests/e2e/test_acp_live_model_switch_e2e.py -v
"""

from __future__ import annotations

import json
import re
import shlex
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from tests._helpers.server_runner import server_runner
from tests._helpers.session import (
    bind_session_runner,
    bundle_files,
    post_session_bundle,
    send_user_text,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXT_NAMESPACE = "com.example/demo"
_EXT_GRANT = f"{_EXT_NAMESPACE}@1"
_RESPAWN_LOG_RE = re.compile(r"model changed .*; respawning|harness_respawn_model_switch")

_FAKE_OPTED_ACP_AGENT = r"""
import json, os, sys
record_path = sys.argv[1]
current_model = "model-alpha"
new_count = 0
session_id = ""

def record(entry):
    with open(record_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"pid": os.getpid(), **entry}) + "\n")

def send(payload):
    print(json.dumps(payload), flush=True)

def config_options():
    return [
        {
            "id": "model",
            "name": "Model",
            "category": "model",
            "type": "select",
            "currentValue": current_model,
            "options": [
                {"value": "model-alpha", "name": "Model Alpha"},
                {"value": "model-beta", "name": "Model Beta"},
            ],
        }
    ]

for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        record({"method": "initialize", "params": msg.get("params")})
        send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": 1,
                    "agentCapabilities": {
                        "_meta": {
                            "com.example/demo": {"version": 1, "features": ["f1"]}
                        }
                    },
                },
            }
        )
    elif method == "session/new":
        new_count += 1
        session_id = f"acp-live-{os.getpid()}-{new_count}"
        record({"method": "session/new", "sessionId": session_id})
        send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "sessionId": session_id,
                    "configOptions": config_options(),
                },
            }
        )
    elif method == "session/set_config_option":
        params = msg.get("params") or {}
        if params.get("configId") == "model":
            current_model = params.get("value")
        record(
            {
                "method": "session/set_config_option",
                "sessionId": params.get("sessionId"),
                "configId": params.get("configId"),
                "value": params.get("value"),
            }
        )
        send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"configOptions": config_options()},
            }
        )
    elif method == "session/prompt":
        params = msg.get("params") or {}
        sid = params.get("sessionId")
        record(
            {
                "method": "session/prompt",
                "sessionId": sid,
                "model": current_model,
            }
        )
        send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {
                            "type": "text",
                            "text": f"ok pid={os.getpid()} session={sid} model={current_model}",
                        },
                    },
                },
            }
        )
        send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"stopReason": "end_turn"},
            }
        )
    elif req_id is not None:
        send({"jsonrpc": "2.0", "id": req_id, "result": {}})
"""


def _read_records(record_path: Path) -> list[dict[str, Any]]:
    if not record_path.exists():
        return []
    return [
        json.loads(line)
        for line in record_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _assistant_texts(items: list[dict[str, Any]]) -> list[str]:
    texts: list[str] = []
    for item in items:
        if item.get("type") != "message" or item.get("role") != "assistant":
            continue
        parts = [p.get("text", "") for p in item.get("content", []) if isinstance(p, dict)]
        texts.append("".join(parts))
    return texts


def _error_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in items if item.get("type") == "error"]


def _wait_for_items(
    client: httpx.Client,
    session_id: str,
    *,
    min_assistant: int = 0,
    min_errors: int = 0,
    timeout_s: float = 60.0,
) -> list[dict[str, Any]]:
    deadline = time.monotonic() + timeout_s
    items: list[dict[str, Any]] = []
    while time.monotonic() < deadline:
        resp = client.get(f"/v1/sessions/{session_id}/items", timeout=15.0)
        resp.raise_for_status()
        items = resp.json().get("data", [])
        if (
            len(_assistant_texts(items)) >= min_assistant
            and len(_error_items(items)) >= min_errors
        ):
            return items
        time.sleep(0.25)
    raise TimeoutError(
        f"Timed out waiting for items (assistant>={min_assistant}, errors>={min_errors}); "
        f"got assistant={_assistant_texts(items)!r}, errors={_error_items(items)!r}"
    )


def _wait_session_idle(client: httpx.Client, session_id: str, *, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/v1/sessions/{session_id}", timeout=15.0)
        resp.raise_for_status()
        if resp.json().get("status") in {"idle", "failed"}:
            return
        time.sleep(0.2)


def _collect_respawn_log_hits(paths: list[Path]) -> list[str]:
    hits: list[str] = []
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text(errors="replace").splitlines():
            if _RESPAWN_LOG_RE.search(line):
                hits.append(line)
    return hits


@pytest.mark.timeout(240)
def test_opted_advertising_acp_session_switches_model_live_without_respawn(
    tmp_path: Path,
) -> None:
    """Mid-session model switch keeps the ACP process/session alive and rejects invalid picks."""
    config_home = tmp_path / "config-home"
    config_home.mkdir(parents=True, exist_ok=True)
    agent_script = tmp_path / "fake_opted_acp.py"
    record_path = tmp_path / "acp_records.jsonl"
    agent_script.write_text(_FAKE_OPTED_ACP_AGENT, encoding="utf-8")

    config_yaml = {
        "acp": {
            "agents": [
                {
                    "name": "demo-acp",
                    "command": shlex.join([sys.executable, str(agent_script), str(record_path)]),
                    "send_model": True,
                    "omnigent_mcp": False,
                    "acp_extensions": [_EXT_GRANT],
                }
            ]
        }
    }
    (config_home / "config.yaml").write_text(yaml.safe_dump(config_yaml), encoding="utf-8")

    shared_env = {
        "OMNIGENT_CONFIG_HOME": str(config_home),
        "OMNIGENT_ACP_EXTENSION_RELAY": "1",
    }
    with server_runner(
        tmp_path,
        server_cwd=_REPO_ROOT,
        server_env=shared_env,
        health_timeout=60.0,
        poll_interval=0.25,
        wait_ready=False,
    ) as stack:
        stack.start_runner(cwd=_REPO_ROOT, env=shared_env)
        with httpx.Client(base_url=stack.base_url, timeout=30.0) as client:
            agent_yaml = (
                "name: acp_live_switch_demo\n"
                "prompt: Test agent for live ACP model switching.\n"
                "executor:\n"
                "  harness: acp:demo-acp\n"
            )
            bundle = bundle_files({"acp_live_switch_demo.yaml": agent_yaml.encode()})
            seed = post_session_bundle(
                client.post, f"{stack.base_url}/v1/sessions", bundle, timeout=30.0
            )
            seed.raise_for_status()
            seed_id = seed.json()["session_id"]
            agent_resp = client.get(f"/v1/sessions/{seed_id}/agent")
            agent_resp.raise_for_status()
            agent_id = agent_resp.json()["id"]

            created = client.post(
                "/v1/sessions",
                json={
                    "agent_id": agent_id,
                    "acp_extensions": [_EXT_GRANT],
                    "model_override": "model-alpha",
                },
            )
            assert created.status_code == 201, created.text
            session_id = created.json()["id"]
            bind_session_runner(
                client.patch, stack.base_url, session_id, stack.runner_id, timeout=15.0
            )

            # Turn 1: initial model (model-alpha) establishes the opted ACP session.
            send_user_text(client, session_id=session_id, text="turn 1")
            items_1 = _wait_for_items(client, session_id, min_assistant=1)
            _wait_session_idle(client, session_id)
            texts_1 = _assistant_texts(items_1)
            assert "model=model-alpha" in texts_1[-1], texts_1

            records_1 = _read_records(record_path)
            new_records_1 = [r for r in records_1 if r["method"] == "session/new"]
            assert len(new_records_1) == 1, records_1
            acp_pid = new_records_1[0]["pid"]
            acp_session_id = new_records_1[0]["sessionId"]
            assert f"pid={acp_pid}" in texts_1[-1]
            assert f"session={acp_session_id}" in texts_1[-1]

            # Turn 2: PATCH model_override -> model-beta and verify live switch.
            patch_beta = client.patch(
                f"/v1/sessions/{session_id}",
                json={"model_override": "model-beta", "silent": True},
            )
            assert patch_beta.status_code == 200, patch_beta.text
            send_user_text(client, session_id=session_id, text="turn 2")
            items_2 = _wait_for_items(client, session_id, min_assistant=2)
            _wait_session_idle(client, session_id)
            texts_2 = _assistant_texts(items_2)
            assert "model=model-beta" in texts_2[-1], texts_2
            assert f"pid={acp_pid}" in texts_2[-1]
            assert f"session={acp_session_id}" in texts_2[-1]

            records_2 = _read_records(record_path)
            new_records_2 = [r for r in records_2 if r["method"] == "session/new"]
            set_opts_2 = [r for r in records_2 if r["method"] == "session/set_config_option"]
            prompts_2 = [r for r in records_2 if r["method"] == "session/prompt"]
            assert len(new_records_2) == 1, records_2
            assert [p["pid"] for p in prompts_2] == [acp_pid, acp_pid]
            assert [p["sessionId"] for p in prompts_2] == [acp_session_id, acp_session_id]
            assert [p["model"] for p in prompts_2] == ["model-alpha", "model-beta"]
            assert any(
                s["configId"] == "model" and s["value"] == "model-beta" for s in set_opts_2
            ), set_opts_2

            # Invalid model: rejected cleanly without killing or respawning the session.
            patch_invalid = client.patch(
                f"/v1/sessions/{session_id}",
                json={"model_override": "model-nonexistent", "silent": True},
            )
            if patch_invalid.status_code == 400:
                assert "model-nonexistent" in patch_invalid.text
            else:
                assert patch_invalid.status_code == 200, patch_invalid.text
                send_user_text(client, session_id=session_id, text="turn 3 invalid")
                items_3 = _wait_for_items(client, session_id, min_assistant=2, min_errors=1)
                _wait_session_idle(client, session_id)
                errors_3 = _error_items(items_3)
                assert errors_3, items_3
                assert "model-nonexistent" in json.dumps(errors_3[-1])
                records_3 = _read_records(record_path)
                assert len([r for r in records_3 if r["method"] == "session/prompt"]) == 2
                assert len([r for r in records_3 if r["method"] == "session/new"]) == 1

            # Follow-up turn on a valid model succeeds on the SAME process and session.
            patch_alpha = client.patch(
                f"/v1/sessions/{session_id}",
                json={"model_override": "model-alpha", "silent": True},
            )
            assert patch_alpha.status_code == 200, patch_alpha.text
            send_user_text(client, session_id=session_id, text="turn 4 recovery")
            items_4 = _wait_for_items(client, session_id, min_assistant=3)
            _wait_session_idle(client, session_id)
            texts_4 = _assistant_texts(items_4)
            assert "model=model-alpha" in texts_4[-1], texts_4
            assert f"pid={acp_pid}" in texts_4[-1]
            assert f"session={acp_session_id}" in texts_4[-1]

            records_4 = _read_records(record_path)
            assert len([r for r in records_4 if r["method"] == "session/new"]) == 1, records_4
            prompts_4 = [r for r in records_4 if r["method"] == "session/prompt"]
            assert [p["pid"] for p in prompts_4] == [acp_pid, acp_pid, acp_pid]
            assert [p["sessionId"] for p in prompts_4] == [
                acp_session_id,
                acp_session_id,
                acp_session_id,
            ]
            assert [p["model"] for p in prompts_4] == [
                "model-alpha",
                "model-beta",
                "model-alpha",
            ]

        # Zero model-switch respawn log lines across runner & harness logs.
        runner_logs = sorted(stack.runner_home.rglob("*.log"))
        assert runner_logs, f"Expected runner logs under {stack.runner_home}"
        log_paths = [*runner_logs, stack.log_path("runner"), stack.log_path("server")]
        respawn_hits = _collect_respawn_log_hits(log_paths)
        assert respawn_hits == [], f"Unexpected model-switch respawn: {respawn_hits}"
        all_runner_text = "\n".join(p.read_text(errors="replace") for p in runner_logs)
        assert "applying in-session" in all_runner_text
        assert "model set to model-beta (transcript kept)" in all_runner_text
        assert "model set to model-alpha (transcript kept)" in all_runner_text
