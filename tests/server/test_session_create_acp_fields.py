"""Tests for /v1/info relay version, session create ACP validation matrix, and private settings."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml

from omnigent.db.utils import generate_agent_id
from omnigent.errors import ErrorCode, OmnigentError
from omnigent.server.acp_session_settings import (
    AcpSessionSettings,
    filter_observation_extensions,
    runner_body_private_keys,
    strip_private_acp_keys,
    validate_create,
)
from omnigent.stores.agent_store.sqlalchemy_store import SqlAlchemyAgentStore
from omnigent.stores.artifact_store.local import LocalArtifactStore
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore


def _make_acp_bundle(name: str, harness: str) -> bytes:
    buf = io.BytesIO()
    raw = yaml.safe_dump(
        {
            "spec_version": 1,
            "name": name,
            "instructions": "test",
            "llm": {"model": "placeholder"},
            "executor": {"type": "omnigent", "config": {"harness": harness}},
        }
    ).encode("utf-8")
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo(name="config.yaml")
        info.size = len(raw)
        tf.addfile(info, io.BytesIO(raw))
    return buf.getvalue()


@pytest.mark.asyncio
async def test_info_acp_extension_relay_version_and_kill_switch(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OMNIGENT_ACP_EXTENSION_RELAY", raising=False)
    resp = await client.get("/v1/info")
    assert resp.status_code == 200
    assert resp.json()["acp_extension_relay_version"] == 1

    monkeypatch.setenv("OMNIGENT_ACP_EXTENSION_RELAY", "0")
    resp_off = await client.get("/v1/info")
    assert resp_off.status_code == 200
    assert resp_off.json()["acp_extension_relay_version"] == 0


def test_validate_create_matrix(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OMNIGENT_CONFIG_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "acp": {
                    "agents": [
                        {
                            "name": "Demo",
                            "command": "demo acp",
                            "acp_extensions": ["com.example/demo@1"],
                        }
                    ]
                }
            }
        )
    )
    host_with_grant = SimpleNamespace(acp_extensions={"acp:demo": ["com.example/demo@1"]})
    host_without_grant = SimpleNamespace(acp_extensions=None)

    # Accepted against launch host report.
    settings = validate_create(
        acp_extensions=["com.example/demo@1"],
        acp_config_options={"interaction_mode": "supervised"},
        agent_harness="acp:demo",
        launch_host=host_with_grant,
    )
    assert settings == AcpSessionSettings(
        extensions=("com.example/demo@1",),
        config_desired={"interaction_mode": "supervised"},
    )

    # Local-dev fallback (no launch_host, no host_id) authorizes via local config.
    local_settings = validate_create(
        acp_extensions=["com.example/demo@1"],
        acp_config_options=None,
        agent_harness="acp:demo",
        launch_host=None,
    )
    assert local_settings is not None and local_settings.extensions == ("com.example/demo@1",)

    # Refused when launch host lacks grant, with remediation hint.
    with pytest.raises(OmnigentError) as missing_grant:
        validate_create(
            acp_extensions=["com.example/demo@1"],
            acp_config_options=None,
            agent_harness="acp:demo",
            launch_host=host_without_grant,
        )
    assert missing_grant.value.code == ErrorCode.ACP_EXTENSION_NOT_ALLOWED
    assert "restart" in str(missing_grant.value).lower()

    # Refused on child, multipart, managed sandbox, malformed, and kill switch.
    for kwargs in (
        {"parent_session_id": "conv_parent"},
        {"is_multipart": True},
        {"host_type": "managed"},
    ):
        with pytest.raises(OmnigentError) as exc_info:
            validate_create(
                acp_extensions=["com.example/demo@1"],
                acp_config_options=None,
                agent_harness="acp:demo",
                launch_host=host_with_grant,
                **kwargs,
            )
        assert exc_info.value.code == ErrorCode.ACP_EXTENSION_NOT_ALLOWED

    with pytest.raises(OmnigentError) as bad_fmt:
        validate_create(
            acp_extensions=["not-a-namespace"],
            acp_config_options=None,
            agent_harness="acp:demo",
            launch_host=host_with_grant,
        )
    assert bad_fmt.value.code == ErrorCode.ACP_EXTENSION_NOT_ALLOWED

    monkeypatch.setenv("OMNIGENT_ACP_EXTENSION_RELAY", "0")
    with pytest.raises(OmnigentError) as killed:
        validate_create(
            acp_extensions=["com.example/demo@1"],
            acp_config_options=None,
            agent_harness="acp:demo",
            launch_host=host_with_grant,
        )
    assert killed.value.code == ErrorCode.ACP_EXTENSION_NOT_ALLOWED
    monkeypatch.delenv("OMNIGENT_ACP_EXTENSION_RELAY", raising=False)

    # acp_config_options validation: reserved "model", >16 keys, invalid key/value.
    for bad_opts in (
        {"model": "gpt-5"},
        {f"k{i}": "v" for i in range(17)},
        {"bad key!": "v"},
        {"valid": ""},
        {"valid": "x" * 257},
    ):
        with pytest.raises(OmnigentError) as bad_cfg:
            validate_create(
                acp_extensions=None,
                acp_config_options=bad_opts,
                agent_harness="acp:demo",
                launch_host=host_with_grant,
            )
        assert bad_cfg.value.code == ErrorCode.ACP_CONFIG_OPTIONS_INVALID


@pytest.mark.asyncio
async def test_refusal_body_shape(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OMNIGENT_CONFIG_HOME", str(tmp_path))
    agent_id = generate_agent_id()
    artifact_store = LocalArtifactStore(str(tmp_path / "artifacts"))
    agent_store = SqlAlchemyAgentStore(db_uri)
    artifact_store.put(f"{agent_id}/bundle.zip", _make_acp_bundle("plain-acp", "acp:plain"))
    agent_store.create(agent_id, name="plain-acp", bundle_location=f"{agent_id}/bundle.zip")

    resp = await client.post(
        "/v1/sessions",
        json={"agent_id": agent_id, "acp_extensions": ["com.example/demo@1"]},
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["error"]["code"] == "acp_extension_not_allowed"

    resp_cfg = await client.post(
        "/v1/sessions",
        json={"agent_id": agent_id, "acp_config_options": {"model": "override"}},
    )
    assert resp_cfg.status_code == 400
    assert resp_cfg.json()["error"]["code"] == "acp_config_options_invalid"


def test_private_session_state_exclusion_and_observation_filter(db_uri: str) -> None:
    store = SqlAlchemyConversationStore(db_uri)
    conv = store.create_conversation()
    raw_settings = {"extensions": ["com.example/demo@1"], "config_desired": {"mode": "auto"}}
    store.set_acp_session_settings(conv.id, raw_settings)

    # Public conversation read strips private settings key.
    loaded = store.get_conversation(conv.id)
    assert loaded is not None
    assert "_omnigent_acp_session_settings_v1" not in (loaded.session_state or {})

    # Public session_state update preserves private settings.
    store.set_session_state(conv.id, {"policy_flag": True})
    assert store.get_acp_session_settings(conv.id) == raw_settings
    reloaded = store.get_conversation(conv.id)
    assert reloaded is not None and reloaded.session_state == {"policy_flag": True}

    # Observation filter enforces CCR-1 namespace boundary and attaches config_option_desired.
    settings = AcpSessionSettings.from_dict(raw_settings)
    assert settings is not None
    obs = filter_observation_extensions(
        {
            "extensions": {
                "com.example/demo/state": {"seq": 1, "value": {"ok": True}},
                "com.example/demo2/state": {"seq": 1, "value": {"spoof": True}},
            }
        },
        settings,
    )
    assert obs == {
        "extensions": {"com.example/demo/state": {"seq": 1, "value": {"ok": True}}},
        "config_option_desired": {"mode": "auto"},
    }

    # Private runner key helpers strip spoofed keys and attach validated ones.
    body = {"_omnigent_acp_extensions": ["evil"], "input": []}
    strip_private_acp_keys(body)
    assert "_omnigent_acp_extensions" not in body
    assert runner_body_private_keys(settings) == {
        "_omnigent_acp_extensions": ["com.example/demo@1"],
        "_omnigent_acp_initial_config_options": {"mode": "auto"},
    }
