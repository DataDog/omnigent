"""Tests for /v1/info relay version, session create ACP validation matrix, and private settings."""

from __future__ import annotations

import io
import json
import tarfile
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import yaml
from fastapi import FastAPI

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
from omnigent.stores.host_store import HostStore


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
    raw_settings = {"extensions": ["com.example/demo@1"], "config_desired": {"mode": "auto"}}
    conv = store.create_conversation(acp_session_settings=raw_settings)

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


@pytest.mark.asyncio
async def test_wrong_shaped_acp_create_fields_return_400_and_unrelated_422(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OMNIGENT_CONFIG_HOME", str(tmp_path))
    agent_id = generate_agent_id()
    artifact_store = LocalArtifactStore(str(tmp_path / "artifacts"))
    agent_store = SqlAlchemyAgentStore(db_uri)
    artifact_store.put(f"{agent_id}/bundle.zip", _make_acp_bundle("demo", "acp:demo"))
    agent_store.create(agent_id, name="demo", bundle_location=f"{agent_id}/bundle.zip")

    # Scalar acp_extensions -> 400 acp_extension_not_allowed (not 422).
    r_ext = await client.post(
        "/v1/sessions",
        json={"agent_id": agent_id, "acp_extensions": "com.example/demo@1"},
    )
    assert r_ext.status_code == 400, r_ext.text
    assert r_ext.json()["error"]["code"] == "acp_extension_not_allowed"

    # Numeric acp_config_options value -> 400 acp_config_options_invalid (not 422).
    r_cfg = await client.post(
        "/v1/sessions",
        json={"agent_id": agent_id, "acp_config_options": {"mode": 123}},
    )
    assert r_cfg.status_code == 400, r_cfg.text
    assert r_cfg.json()["error"]["code"] == "acp_config_options_invalid"

    # Multipart metadata with wrong-shaped ACP fields also returns contracted 400 codes.
    bundle = _make_acp_bundle("demo", "acp:demo")
    r_mp_ext = await client.post(
        "/v1/sessions",
        data={"metadata": json.dumps({"acp_extensions": "com.example/demo@1"})},
        files={"bundle": ("agent.tar.gz", bundle, "application/gzip")},
    )
    assert r_mp_ext.status_code == 400, r_mp_ext.text
    assert r_mp_ext.json()["error"]["code"] == "acp_extension_not_allowed"

    r_mp_cfg = await client.post(
        "/v1/sessions",
        data={"metadata": json.dumps({"acp_config_options": {"mode": 123}})},
        files={"bundle": ("agent.tar.gz", bundle, "application/gzip")},
    )
    assert r_mp_cfg.status_code == 400, r_mp_cfg.text
    assert r_mp_cfg.json()["error"]["code"] == "acp_config_options_invalid"

    # Unrelated malformed field keeps standard 422 validation shape.
    r_422 = await client.post(
        "/v1/sessions",
        json={"agent_id": agent_id, "title": 123},
    )
    assert r_422.status_code == 422, r_422.text
    assert "detail" in r_422.json()


@pytest.mark.asyncio
async def test_selected_launch_host_http_accept_refuse_matrix(
    client: httpx.AsyncClient,
    app: FastAPI,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OMNIGENT_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("OMNIGENT_HOST_LAUNCH_TIMEOUT_S", "1")
    agent_id = generate_agent_id()
    artifact_store = LocalArtifactStore(str(tmp_path / "artifacts"))
    agent_store = SqlAlchemyAgentStore(db_uri)
    artifact_store.put(f"{agent_id}/bundle.tar.gz", _make_acp_bundle("demo", "acp:demo"))
    agent_store.create(agent_id, name="demo", bundle_location=f"{agent_id}/bundle.tar.gz")

    from omnigent.host.frames import HostHelloFrame
    from omnigent.server.routes._sessions import orchestration

    class _StubHostWS:
        async def send_text(self, _text: str) -> None:
            pass

        async def close(self, code: int = 1000, reason: str = "") -> None:
            del code, reason

    def _register_online_host(
        host_id: str, name: str, acp_ext: dict[str, list[str]] | None
    ) -> None:
        host_store.upsert_on_connect(
            host_id=host_id,
            name=name,
            user_id="local",
            acp_extensions=acp_ext,
        )
        app.state.host_registry.register(
            host_id,
            _StubHostWS(),
            HostHelloFrame(
                version="9.9.9-test",
                frame_protocol_version=1,
                name=name,
                acp_extensions=acp_ext,
            ),
            "local",
        )

    host_store = HostStore(db_uri)
    app.state.host_store = host_store
    conv_store = SqlAlchemyConversationStore(db_uri)
    ws = str(tmp_path / "workspace")
    monkeypatch.setattr(orchestration, "_validate_session_workspace", AsyncMock(return_value=ws))

    # 1. Host allows the requested grant -> 201 and settings persisted atomically.
    h_allow = uuid.uuid4().hex
    _register_online_host(h_allow, "allow-host", {"acp:demo": ["com.example/demo@1"]})
    r_ok = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent_id,
            "host_id": h_allow,
            "workspace": ws,
            "acp_extensions": ["com.example/demo@1"],
            "acp_config_options": {"mode": "supervised"},
        },
    )
    assert r_ok.status_code == 201, r_ok.text
    created_id = r_ok.json()["id"]
    assert conv_store.get_acp_session_settings(created_id) == {
        "extensions": ["com.example/demo@1"],
        "config_desired": {"mode": "supervised"},
    }

    # 2. Host reports nothing (None) -> 400 acp_extension_not_allowed with restart hint.
    h_none = uuid.uuid4().hex
    _register_online_host(h_none, "no-grants", None)
    r_none = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent_id,
            "host_id": h_none,
            "workspace": ws,
            "acp_extensions": ["com.example/demo@1"],
        },
    )
    assert r_none.status_code == 400, r_none.text
    assert r_none.json()["error"]["code"] == "acp_extension_not_allowed"
    assert "restart" in r_none.json()["error"]["message"].lower()

    # 3. Host reports wrong major version -> 400 acp_extension_not_allowed.
    h_major = uuid.uuid4().hex
    _register_online_host(h_major, "wrong-major", {"acp:demo": ["com.example/demo@2"]})
    r_major = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent_id,
            "host_id": h_major,
            "workspace": ws,
            "acp_extensions": ["com.example/demo@1"],
        },
    )
    assert r_major.status_code == 400, r_major.text
    assert r_major.json()["error"]["code"] == "acp_extension_not_allowed"

    # 4. Host reports wrong harness slug -> 400 acp_extension_not_allowed.
    h_harness = uuid.uuid4().hex
    _register_online_host(h_harness, "wrong-harness", {"acp:other": ["com.example/demo@1"]})
    r_harness = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent_id,
            "host_id": h_harness,
            "workspace": ws,
            "acp_extensions": ["com.example/demo@1"],
        },
    )
    assert r_harness.status_code == 400, r_harness.text
    assert r_harness.json()["error"]["code"] == "acp_extension_not_allowed"

    # 5. Managed sandbox session -> 400 acp_extension_not_allowed even when host grants it.
    r_managed = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent_id,
            "host_type": "managed",
            "workspace": "https://example.com/org/repo",
            "acp_extensions": ["com.example/demo@1"],
        },
    )
    assert r_managed.status_code == 400, r_managed.text
    assert r_managed.json()["error"]["code"] == "acp_extension_not_allowed"


@pytest.mark.asyncio
async def test_atomic_acp_settings_persistence_json_and_multipart(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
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
        ),
        encoding="utf-8",
    )
    conv_store = SqlAlchemyConversationStore(db_uri)

    # Multipart session create with acp_config_options persists settings in the same transaction.
    bundle = _make_acp_bundle("demo-mp", "acp:demo")
    r_mp = await client.post(
        "/v1/sessions",
        data={"metadata": json.dumps({"acp_config_options": {"mode": "auto"}})},
        files={"bundle": ("agent.tar.gz", bundle, "application/gzip")},
    )
    assert r_mp.status_code == 201, r_mp.text
    mp_id = r_mp.json()["session_id"]
    assert conv_store.get_acp_session_settings(mp_id) == {
        "extensions": [],
        "config_desired": {"mode": "auto"},
    }

    # Store-level atomicity: if the metadata transaction fails during create_conversation,
    # no conversation row is left committed without its ACP settings.
    import omnigent.stores.conversation_store.sqlalchemy_store as sqla_mod

    def _fail_host_lock(*_args: object, **_kwargs: object) -> None:
        raise OmnigentError("simulated metadata failure", code=ErrorCode.INTERNAL_ERROR)

    monkeypatch.setattr(sqla_mod, "lock_host_for_binding", _fail_host_lock)
    before_ids = {c.id for c in conv_store.list_conversations(limit=100).data}
    with pytest.raises(OmnigentError, match="simulated metadata failure"):
        conv_store.create_conversation(
            host_id="0" * 32,
            workspace=str(tmp_path / "ws"),
            acp_session_settings={"extensions": ["com.example/demo@1"], "config_desired": {}},
        )
    after_ids = {c.id for c in conv_store.list_conversations(limit=100).data}
    assert after_ids == before_ids


@pytest.mark.asyncio
async def test_json_create_commits_conversation_and_acp_settings_atomically(
    db_uri: str,
) -> None:
    """Concurrent readers never observe a conversation row before its ACP settings commit."""
    from contextlib import contextmanager

    store = SqlAlchemyConversationStore(db_uri)
    reader = SqlAlchemyConversationStore(db_uri)
    target_id = f"conv_{uuid.uuid4().hex}"
    tx_observations: list[tuple[str, bool, dict[str, object] | None]] = []

    class _WrappedMaker:
        def __init__(self, orig: Any, label: str) -> None:
            self._orig = orig
            self._label = label

        def __getattr__(self, name: str) -> Any:
            return getattr(self._orig, name)

        @contextmanager
        def __call__(self, op: str) -> Any:
            with self._orig(op) as sess:
                yield sess
            tx_observations.append(
                (
                    f"{self._label}:{op}",
                    reader.get_conversation(target_id) is not None,
                    reader.get_acp_session_settings(target_id),
                )
            )

    def _wrap(orig: Any, label: str) -> Any:
        return _WrappedMaker(orig, label)

    store._conv_session_immediate = _wrap(store._conv_session_immediate, "conv")  # type: ignore[assignment]
    store._session_immediate = _wrap(store._session_immediate, "meta")  # type: ignore[assignment]

    store.create_conversation(
        conversation_id=target_id,
        acp_session_settings={
            "extensions": ["com.example/demo@1"],
            "config_desired": {"mode": "supervised"},
        },
    )

    # Single atomic write transaction commits both the conversation row and ACP settings together.
    assert tx_observations == [
        (
            "meta:insert_conversation_metadata_atomic",
            True,
            {"extensions": ["com.example/demo@1"], "config_desired": {"mode": "supervised"}},
        )
    ]


@pytest.mark.asyncio
async def test_invalid_harness_override_and_newline_config_key_return_400(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Finding 4: non-ACP harness_override and trailing-newline config keys/entries return 400."""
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
        ),
        encoding="utf-8",
    )
    agent_id = generate_agent_id()
    artifact_store = LocalArtifactStore(str(tmp_path / "artifacts"))
    agent_store = SqlAlchemyAgentStore(db_uri)
    artifact_store.put(f"{agent_id}/bundle.tar.gz", _make_acp_bundle("demo-override", "acp:demo"))
    agent_store.create(agent_id, name="demo-override", bundle_location=f"{agent_id}/bundle.tar.gz")

    # 1. Explicit non-ACP harness_override ("pi") must NOT inherit agent's acp:demo grant.
    r_override = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent_id,
            "harness_override": "pi",
            "acp_extensions": ["com.example/demo@1"],
        },
    )
    assert r_override.status_code == 400, r_override.text
    assert r_override.json()["error"]["code"] == "acp_extension_not_allowed"

    # 2. Trailing newline in acp_config_options key must be rejected with 400.
    r_nl_key = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent_id,
            "acp_config_options": {"mode\n": "fast"},
        },
    )
    assert r_nl_key.status_code == 400, r_nl_key.text
    assert r_nl_key.json()["error"]["code"] == "acp_config_options_invalid"

    # 3. Trailing newline in acp_extensions entry must be rejected with 400.
    r_nl_ext = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent_id,
            "acp_extensions": ["com.example/demo@1\n"],
        },
    )
    assert r_nl_ext.status_code == 400, r_nl_ext.text
    assert r_nl_ext.json()["error"]["code"] == "acp_extension_not_allowed"


def test_split_db_duplicate_create_preserves_existing_acp_settings(tmp_path: Path) -> None:
    """Split-DB duplicate create raises ConversationAlreadyExistsError and keeps settings."""
    from omnigent.stores.conversation_store import ConversationAlreadyExistsError

    meta_uri = f"sqlite:///{tmp_path / 'omnigent_meta.db'}"
    conv_uri = f"sqlite:///{tmp_path / 'conversations.db'}"
    store = SqlAlchemyConversationStore(meta_uri, conv_uri)
    assert store._conv_engine is not store._engine

    target_id = uuid.uuid4().hex
    original_settings = {
        "extensions": ["com.example/demo@1"],
        "config_desired": {"mode": "supervised"},
    }
    created = store.create_conversation(
        conversation_id=target_id,
        acp_session_settings=original_settings,
    )
    assert created.id == target_id
    assert store.get_acp_session_settings(target_id) == original_settings

    with pytest.raises(ConversationAlreadyExistsError):
        store.create_conversation(
            conversation_id=target_id,
            acp_session_settings={"extensions": ["com.example/demo@2"]},
        )

    # Original conversation and @1 ACP settings remain intact.
    existing = store.get_conversation(target_id)
    assert existing is not None
    assert existing.id == target_id
    assert store.get_acp_session_settings(target_id) == original_settings


def test_split_db_concurrent_duplicate_create_preserves_winner_acp_settings(
    tmp_path: Path,
) -> None:
    """Concurrent split-DB same-ID create: loser fails without deleting winner settings."""
    import threading
    from contextlib import contextmanager

    from omnigent.stores.conversation_store import ConversationAlreadyExistsError

    meta_uri = f"sqlite:///{tmp_path / 'concurrent_meta.db'}"
    conv_uri = f"sqlite:///{tmp_path / 'concurrent_conv.db'}"
    winner_store = SqlAlchemyConversationStore(meta_uri, conv_uri)
    loser_store = SqlAlchemyConversationStore(meta_uri, conv_uri)
    assert winner_store._conv_engine is not winner_store._engine

    target_id = uuid.uuid4().hex
    winner_conv_committed = threading.Event()
    loser_finished = threading.Event()
    orig_meta_maker = winner_store._session_immediate

    class _PausedMetaMaker:
        def __getattr__(self, name: str) -> Any:
            return getattr(orig_meta_maker, name)

        @contextmanager
        def __call__(self, op: str) -> Any:
            winner_conv_committed.set()
            assert loser_finished.wait(timeout=5.0)
            with orig_meta_maker(op) as sess:
                yield sess

    winner_store._session_immediate = _PausedMetaMaker()  # type: ignore[assignment]
    winner_settings = {"extensions": ["com.example/demo@2"]}
    winner_error: list[BaseException] = []

    def _run_winner() -> None:
        try:
            winner_store.create_conversation(
                conversation_id=target_id,
                acp_session_settings=winner_settings,
            )
        except BaseException as exc:
            winner_error.append(exc)

    t = threading.Thread(target=_run_winner)
    t.start()
    try:
        assert winner_conv_committed.wait(timeout=5.0)
        with pytest.raises(ConversationAlreadyExistsError):
            loser_store.create_conversation(
                conversation_id=target_id,
                acp_session_settings={"extensions": ["com.example/demo@1"]},
            )
    finally:
        loser_finished.set()
        t.join(timeout=5.0)

    assert not winner_error
    existing = loser_store.get_conversation(target_id)
    assert existing is not None
    assert existing.id == target_id
    assert loser_store.get_acp_session_settings(target_id) == winner_settings


def test_split_db_different_host_duplicate_create_preserves_original_session(
    tmp_path: Path,
) -> None:
    """Sequential split-DB retry on a different host must keep original row and settings."""
    from omnigent.stores.conversation_store import ConversationAlreadyExistsError

    meta_uri = f"sqlite:///{tmp_path / 'diff_host_meta.db'}"
    conv_uri = f"sqlite:///{tmp_path / 'diff_host_conv.db'}"
    store = SqlAlchemyConversationStore(meta_uri, conv_uri)
    assert store._conv_engine is not store._engine

    host_store = HostStore(meta_uri)
    host_a = uuid.uuid4().hex
    host_b = uuid.uuid4().hex
    for hid, name in ((host_a, "host-a"), (host_b, "host-b")):
        host_store.upsert_on_connect(
            host_id=hid,
            name=name,
            user_id="local",
            acp_extensions={"acp:demo": ["com.example/demo@1", "com.example/demo@2"]},
        )

    target_id = uuid.uuid4().hex
    original_settings = {
        "extensions": ["com.example/demo@1"],
        "config_desired": {"mode": "supervised"},
    }
    created = store.create_conversation(
        conversation_id=target_id,
        host_id=host_a,
        workspace=str(tmp_path),
        acp_session_settings=original_settings,
    )
    assert created.host_id == host_a

    with pytest.raises(ConversationAlreadyExistsError):
        store.create_conversation(
            conversation_id=target_id,
            host_id=host_b,
            workspace=str(tmp_path),
            acp_session_settings={"extensions": ["com.example/demo@2"]},
        )

    # Original conversation row, host binding, and @1 ACP settings are untouched.
    existing = store.get_conversation(target_id)
    assert existing is not None
    assert existing.id == target_id
    assert existing.host_id == host_a
    assert store.get_acp_session_settings(target_id) == original_settings
