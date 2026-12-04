"""Real harness and ACP subprocesses preserve a session across model switches."""

from __future__ import annotations

import json
import shlex
import sys
import tempfile
from pathlib import Path

import pytest
import yaml

from omnigent.runner.app import _build_spawn_env_from_spec
from omnigent.runtime.harnesses.process_manager import HarnessProcessManager
from omnigent.spec.types import AgentSpec, ExecutorSpec, ProviderAuth

_FAKE_ACP_AGENT = r"""
import json
import os
import sys

record_path, protocol, *options = sys.argv[1:]
failure = options[0] if options else ""
failed_once = False
model = "model-a"
session_id = "fake-" + str(os.getpid())
turn = 0

def send(value):
    print(json.dumps(value), flush=True)

def model_options():
    return [{"id": "model", "currentValue": model,
             "options": [{"value": value} for value in ("model-a", "model-b", "model-c")]}]

for line in sys.stdin:
    request = json.loads(line)
    with open(record_path, "a") as record:
        record.write(json.dumps({"pid": os.getpid(), **request}) + "\n")
    method, params = request.get("method"), request.get("params", {})
    if method in ("session/set_model", "session/set_config_option") and not failed_once:
        if failure == "reject-once":
            failed_once = True
            send({"jsonrpc": "2.0", "id": request["id"],
                  "error": {"code": -32000, "message": "model temporarily unavailable"}})
            continue
        if failure == "different-echo-once":
            failed_once = True
            send({"jsonrpc": "2.0", "id": request["id"],
                  "result": {"configOptions": model_options()}})
            continue
    if method == "initialize":
        result = {"protocolVersion": 1, "agentCapabilities": {}}
    elif method == "session/new":
        model = params.get("model", model)
        result = {"sessionId": session_id}
        if protocol == "catalog":
            result["models"] = {
                "currentModelId": model,
                "availableModels": [
                    {"modelId": value} for value in ("model-a", "model-b", "model-c")
                ],
            }
        elif protocol == "config":
            result["configOptions"] = model_options()
    elif method == "session/set_model" and protocol == "catalog":
        assert params["sessionId"] == session_id
        model = params["modelId"]
        result = {}
    elif method == "session/set_config_option" and protocol == "config":
        assert params["sessionId"] == session_id
        model = params["value"]
        result = {"configOptions": model_options()}
    elif method == "session/prompt":
        assert params["sessionId"] == session_id
        turn += 1
        send({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": session_id, "update": {"sessionUpdate": "agent_message_chunk",
            "content": {"type": "text", "text": f"turn={turn};model={model}"}}}})
        result = {"stopReason": "end_turn"}
    else:
        send({"jsonrpc": "2.0", "id": request["id"],
              "error": {"code": -32601, "message": "unsupported method"}})
        continue
    send({"jsonrpc": "2.0", "id": request["id"], "result": result})
"""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("protocol", "failure"),
    [
        ("config", ""),
        ("catalog", ""),
        ("config", "reject-once"),
        ("catalog", "reject-once"),
        ("config", "different-echo-once"),
    ],
)
async def test_acp_picker_switch_and_reset_preserve_process_and_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, failure: str
) -> None:
    """Picks, retries, and reset preserve the session without wrong-model turns."""
    monkeypatch.setenv("OMNIGENT_CONFIG_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "providers": {
                    "test-gateway": {
                        "kind": "gateway",
                        "openai": {
                            "base_url": "https://gateway.invalid/v1",
                            "api_key_ref": "env:UNSET_FAKE_GATEWAY_KEY",
                            "models": {
                                "default": "model-a",
                                "fast": "model-b",
                                "large": "model-c",
                            },
                        },
                    }
                }
            }
        )
    )
    script = tmp_path / "fake_acp.py"
    script.write_text(_FAKE_ACP_AGENT)
    record_path = tmp_path / "requests.jsonl"
    spec = AgentSpec(
        spec_version=1,
        name="test-acp",
        instructions="Test agent",
        executor=ExecutorSpec(
            type="omnigent",
            auth=ProviderAuth(name="test-gateway"),
            config={
                "harness": "acp:fake",
                "acp_agent": {
                    "name": "Fake ACP",
                    "command": shlex.join(
                        [sys.executable, str(script), str(record_path), protocol, failure]
                    ),
                    "send_model": True,
                    "omnigent_mcp": False,
                },
            },
        ),
    )
    # macOS Unix sockets need a shorter path than pytest's default temp root.
    with tempfile.TemporaryDirectory(
        prefix="acp-pm-", dir="/tmp" if sys.platform != "win32" else None
    ) as socket_root:
        manager = HarnessProcessManager(tmp_parent=Path(socket_root))
        await manager.start(sweep_orphans=False)
        first_client = None
        first_pid = None
        try:
            turn = 0
            picks = (
                ("model-b", "model-c", "model-c", None)
                if failure
                else ("model-b", "model-c", None)
            )
            for attempt, override in enumerate(picks, start=1):
                env = _build_spawn_env_from_spec(spec, "acp", model_override=override)
                client = await manager.get_client("conv_acp_switch", "acp", env=env)
                pid = manager._entries["conv_acp_switch"].process.pid
                if first_client is None:
                    first_client, first_pid = client, pid
                assert client is first_client
                assert pid == first_pid
                response = await client.post(
                    "/v1/sessions/conv_acp_switch/events",
                    json={
                        "type": "message",
                        "role": "user",
                        "model": "test-acp",
                        "content": f"Attempt {attempt}",
                        "model_override": override,
                    },
                )
                response.raise_for_status()
                if failure and attempt == 2:
                    assert "event: response.failed" in response.text
                    assert "ACP model selection failed" in response.text
                    assert "No prompt was sent" in response.text
                    requests = [json.loads(line) for line in record_path.read_text().splitlines()]
                    assert sum(r.get("method") == "session/prompt" for r in requests) == 1
                    continue
                turn += 1
                assert "event: response.completed" in response.text
                assert f"turn={turn};model={override or 'model-a'}" in response.text
        finally:
            await manager.shutdown()

    requests = [json.loads(line) for line in record_path.read_text().splitlines()]
    assert len({request["pid"] for request in requests}) == 1
    new_sessions = [request for request in requests if request.get("method") == "session/new"]
    assert len(new_sessions) == 1
    assert new_sessions[0]["params"]["model"] == "model-b"
    switch_method = "session/set_model" if protocol == "catalog" else "session/set_config_option"
    switches = [
        request["params"] for request in requests if request.get("method") == switch_method
    ]
    model_field = "modelId" if protocol == "catalog" else "value"
    expected_switches = ["model-c", "model-c", "model-a"] if failure else ["model-c", "model-a"]
    assert [switch[model_field] for switch in switches] == expected_switches
    assert len({switch["sessionId"] for switch in switches}) == 1
    assert sum(r.get("method") == "session/prompt" for r in requests) == 3


@pytest.mark.asyncio
async def test_uncurated_acp_advertising_model_option_switches_live_and_rejects_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Uncurated ACP agents advertising a model option switch live and reject invalid picks."""
    monkeypatch.setenv("OMNIGENT_CONFIG_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({}))
    script = tmp_path / "fake_acp.py"
    script.write_text(_FAKE_ACP_AGENT)
    record_path = tmp_path / "requests.jsonl"
    spec = AgentSpec(
        spec_version=1,
        name="test-acp-uncurated",
        instructions="Test agent",
        executor=ExecutorSpec(
            type="omnigent",
            config={
                "harness": "acp:fake",
                "acp_agent": {
                    "name": "Fake ACP",
                    "command": shlex.join(
                        [sys.executable, str(script), str(record_path), "config"]
                    ),
                    "send_model": True,
                    "omnigent_mcp": False,
                },
            },
        ),
    )
    with tempfile.TemporaryDirectory(
        prefix="acp-pm-", dir="/tmp" if sys.platform != "win32" else None
    ) as socket_root:
        manager = HarnessProcessManager(tmp_parent=Path(socket_root))
        await manager.start(sweep_orphans=False)
        try:
            env1 = _build_spawn_env_from_spec(spec, "acp", model_override="model-a")
            assert "HARNESS_ACP_MODEL_LIST" not in env1
            client1 = await manager.get_client("conv_uncurated", "acp", env=env1)
            pid1 = manager._entries["conv_uncurated"].process.pid
            r1 = await client1.post(
                "/v1/sessions/conv_uncurated/events",
                json={
                    "type": "message",
                    "role": "user",
                    "model": "test-acp-uncurated",
                    "content": "Turn 1",
                    "model_override": "model-a",
                },
            )
            r1.raise_for_status()
            assert "event: response.completed" in r1.text
            assert "turn=1;model=model-a" in r1.text

            # Valid mid-session switch: same harness PID and same ACP process/session.
            env2 = _build_spawn_env_from_spec(spec, "acp", model_override="model-b")
            client2 = await manager.get_client("conv_uncurated", "acp", env=env2)
            assert client2 is client1
            assert manager._entries["conv_uncurated"].process.pid == pid1
            r2 = await client2.post(
                "/v1/sessions/conv_uncurated/events",
                json={
                    "type": "message",
                    "role": "user",
                    "model": "test-acp-uncurated",
                    "content": "Turn 2",
                    "model_override": "model-b",
                },
            )
            r2.raise_for_status()
            assert "event: response.completed" in r2.text
            assert "turn=2;model=model-b" in r2.text

            # Invalid model rejected cleanly without killing the session or sending prompt.
            env_bad = _build_spawn_env_from_spec(spec, "acp", model_override="model-invalid")
            client_bad = await manager.get_client("conv_uncurated", "acp", env=env_bad)
            assert client_bad is client1
            assert manager._entries["conv_uncurated"].process.pid == pid1
            r_bad = await client_bad.post(
                "/v1/sessions/conv_uncurated/events",
                json={
                    "type": "message",
                    "role": "user",
                    "model": "test-acp-uncurated",
                    "content": "Bad turn",
                    "model_override": "model-invalid",
                },
            )
            r_bad.raise_for_status()
            assert "event: response.failed" in r_bad.text
            assert "ACP model selection failed" in r_bad.text
            assert "No prompt was sent" in r_bad.text

            # Follow-up valid switch still succeeds on the exact same process and session.
            env3 = _build_spawn_env_from_spec(spec, "acp", model_override="model-c")
            client3 = await manager.get_client("conv_uncurated", "acp", env=env3)
            assert client3 is client1
            assert manager._entries["conv_uncurated"].process.pid == pid1
            r3 = await client3.post(
                "/v1/sessions/conv_uncurated/events",
                json={
                    "type": "message",
                    "role": "user",
                    "model": "test-acp-uncurated",
                    "content": "Turn 3",
                    "model_override": "model-c",
                },
            )
            r3.raise_for_status()
            assert "event: response.completed" in r3.text
            assert "turn=3;model=model-c" in r3.text
        finally:
            await manager.shutdown()

    requests = [json.loads(line) for line in record_path.read_text().splitlines()]
    assert len({request["pid"] for request in requests}) == 1
    assert sum(r.get("method") == "session/new" for r in requests) == 1
    assert sum(r.get("method") == "session/prompt" for r in requests) == 3
    switches = [r["params"] for r in requests if r.get("method") == "session/set_config_option"]
    assert [s["value"] for s in switches] == ["model-b", "model-c"]
    assert len({s["sessionId"] for s in switches}) == 1


@pytest.mark.asyncio
async def test_uncurated_acp_without_model_option_keeps_respawn_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An uncurated ACP agent that does not advertise a model option still respawns."""
    monkeypatch.setenv("OMNIGENT_CONFIG_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({}))
    script = tmp_path / "fake_acp.py"
    script.write_text(_FAKE_ACP_AGENT)
    record_path = tmp_path / "requests.jsonl"
    spec = AgentSpec(
        spec_version=1,
        name="test-acp-no-model-opt",
        instructions="Test agent",
        executor=ExecutorSpec(
            type="omnigent",
            config={
                "harness": "acp:fake",
                "acp_agent": {
                    "name": "Fake ACP",
                    "command": shlex.join([sys.executable, str(script), str(record_path), "none"]),
                    "send_model": True,
                    "omnigent_mcp": False,
                },
            },
        ),
    )
    with tempfile.TemporaryDirectory(
        prefix="acp-pm-", dir="/tmp" if sys.platform != "win32" else None
    ) as socket_root:
        manager = HarnessProcessManager(tmp_parent=Path(socket_root))
        await manager.start(sweep_orphans=False)
        try:
            env1 = _build_spawn_env_from_spec(spec, "acp", model_override="model-a")
            client1 = await manager.get_client("conv_respawn", "acp", env=env1)
            pid1 = manager._entries["conv_respawn"].process.pid
            r1 = await client1.post(
                "/v1/sessions/conv_respawn/events",
                json={
                    "type": "message",
                    "role": "user",
                    "model": "test-acp-no-model-opt",
                    "content": "Turn 1",
                    "model_override": "model-a",
                },
            )
            r1.raise_for_status()
            assert "turn=1;model=model-a" in r1.text

            env2 = _build_spawn_env_from_spec(spec, "acp", model_override="model-b")
            client2 = await manager.get_client("conv_respawn", "acp", env=env2)
            assert client2 is not client1
            assert manager._entries["conv_respawn"].process.pid != pid1
        finally:
            await manager.shutdown()
