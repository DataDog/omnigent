"""E2E: opted ACP sessions stay alive past runner idle timeout until the extension cap expires."""

from __future__ import annotations

import shlex
import sys
import time
from pathlib import Path

import httpx
import yaml

from tests._helpers.polling import poll_until
from tests._helpers.server_runner import server_runner
from tests._helpers.session import bind_session_runner, bundle_files, send_user_text

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXTENSION_NS = "com.example/demo"
_EXTENSION_ENTRY = f"{_EXTENSION_NS}@1"

_FAKE_EXT_ACP_AGENT = """\
import json
import sys

SESSION_ID = "acp-ext-idle-e2e-session"

def send(payload):
    sys.stdout.write(json.dumps(payload) + "\\n")
    sys.stdout.flush()

turn_num = 0
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}
    if method == "initialize":
        caps = params.get("clientCapabilities") or {}
        meta = caps.get("_meta") or {}
        relay = meta.get("ai.omnigent/extensionRelay") or {}
        namespaces = relay.get("namespaces") or {}
        agent_caps = {"promptCapabilities": {"embeddedContext": True}}
        if namespaces:
            agent_caps["_meta"] = {
                ns: {"version": majors[0], "features": []}
                for ns, majors in namespaces.items()
                if isinstance(majors, list) and majors
            }
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"protocolVersion": 1, "agentCapabilities": agent_caps},
        })
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": SESSION_ID}})
    elif method == "session/prompt":
        turn_num += 1
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": SESSION_ID,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": f"TURN_OK_{turn_num}"},
                },
            },
        })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
"""


def _write_config(config_home: Path, probe: Path, *, runner_idle_timeout_s: float) -> str:
    config_home.mkdir(parents=True, exist_ok=True)
    (config_home / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "acp": {
                    "agents": [
                        {
                            "name": "Ext Idle Agent",
                            "command": shlex.join([sys.executable, str(probe / "agent.py")]),
                            "acp_extensions": [_EXTENSION_ENTRY],
                            "omnigent_mcp": False,
                            "inject_system_prompt": False,
                        }
                    ]
                },
                "runner": {"idle_timeout_s": runner_idle_timeout_s},
            }
        )
    )
    return "ext-idle-agent"


def _agent_bundle(acp_slug: str) -> bytes:
    spec = {
        "spec_version": 1,
        "name": "acp-ext-idle-e2e",
        "executor": {
            "type": "omnigent",
            "config": {"harness": f"acp:{acp_slug}", "permission_mode": "bypassPermissions"},
        },
        "os_env": {
            "type": "caller_process",
            "cwd": ".",
            "sandbox": {"type": "none", "read_paths": ["."], "write_paths": ["."]},
        },
        "prompt": "Reply briefly.",
    }
    return bundle_files({"config.yaml": yaml.safe_dump(spec).encode()})


def _wait_assistant_marker(client: httpx.Client, session_id: str, marker: str) -> None:
    def _ready() -> bool:
        resp = client.get(f"/v1/sessions/{session_id}", timeout=10.0)
        resp.raise_for_status()
        snap = resp.json()
        if snap.get("status") != "idle":
            return False
        for item in snap.get("items", []):
            if item.get("type") != "message":
                continue
            data = item.get("data") or {}
            if data.get("role") != "assistant":
                continue
            text = " ".join(
                block.get("text", "")
                for block in data.get("content", [])
                if isinstance(block, dict) and isinstance(block.get("text"), str)
            )
            if marker in text:
                return True
        return False

    poll_until(_ready, timeout_s=30.0)


def test_opted_acp_session_survives_runner_idle_and_exits_after_cap(tmp_path: Path) -> None:
    """An opted ACP session holds the runner past idle_timeout_s, then exits after the cap."""
    probe = tmp_path / "ext-acp"
    probe.mkdir()
    (probe / "agent.py").write_text(_FAKE_EXT_ACP_AGENT)
    config_home = tmp_path / "config-home"
    acp_slug = _write_config(config_home, probe, runner_idle_timeout_s=2.0)
    base_env = {
        "OMNIGENT_AUTH_PROVIDER": "header",
        "OMNIGENT_AUTH_ENABLED": "0",
        "OMNIGENT_CONFIG_HOME": str(config_home),
    }

    with server_runner(
        tmp_path / "stack",
        server_cwd=_REPO_ROOT,
        workspace=probe,
        server_env=base_env,
        health_timeout=45.0,
        poll_interval=0.2,
    ) as stack:
        stack.start_runner(
            cwd=probe,
            env={
                **base_env,
                "OMNIGENT_HARNESS_IDLE_TIMEOUT_S": "2.0",
                "OMNIGENT_ACP_EXTENSION_IDLE_TIMEOUT_S": "6.0",
            },
        )
        assert stack.runner is not None
        with httpx.Client(base_url=stack.base_url, timeout=20.0, trust_env=False) as client:
            upload = client.post(
                "/v1/agents",
                files={"bundle": ("agent.tar.gz", _agent_bundle(acp_slug), "application/gzip")},
            )
            upload.raise_for_status()
            agent_id = str(upload.json()["id"])

            created = client.post(
                "/v1/sessions",
                json={
                    "agent_id": agent_id,
                    "acp_extensions": [_EXTENSION_ENTRY],
                    "metadata": {"workspace": str(probe)},
                },
            )
            created.raise_for_status()
            session_id = str(created.json()["id"])
            bind_session_runner(client.patch, stack.base_url, session_id, stack.runner_id)

            # Turn 1 negotiates the root extension and arms the acp-extension-relay lease.
            send_user_text(client, session_id=session_id, text="hello")
            _wait_assistant_marker(client, session_id, "TURN_OK_1")

            # Wait past both runner.idle_timeout_s (2s) and OMNIGENT_HARNESS_IDLE_TIMEOUT_S (2s)
            # without touching the runner.
            # custom-lint: disable-next=sleep-then-assert -- verify runner stays alive past 2s idle
            time.sleep(3.2)
            assert stack.runner.poll() is None, (
                "runner shut down before OMNIGENT_ACP_EXTENSION_IDLE_TIMEOUT_S elapsed\n"
                + stack.log_tail()
            )

            # Turn 2 must succeed on the SAME live opted session (no acp_extension_session_lost).
            send_user_text(client, session_id=session_id, text="still here")
            _wait_assistant_marker(client, session_id, "TURN_OK_2")

            # Stay idle past the 6s cap without touching the runner; it must exit cleanly.
            poll_until(
                lambda: stack.runner is not None and stack.runner.poll() is not None,
                timeout_s=15.0,
            )
            assert stack.runner.returncode == 0, stack.log_tail()
