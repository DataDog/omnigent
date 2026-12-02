"""Tests for live session.acp_config_options SSE events, snapshots, and stream union."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from pydantic import TypeAdapter

from omnigent.inner.acp_standard_subagents import acp_standard_report_source_id
from omnigent.runner.identity import RUNNER_TUNNEL_TOKEN_HEADER, token_bound_runner_id
from omnigent.runtime import session_stream
from omnigent.runtime.agent_cache import AgentCache
from omnigent.server.app import create_app
from omnigent.server.routes._sessions.common import CLIENT_SESSION_EVENT_TYPES
from omnigent.server.schemas import ServerStreamEvent, SessionAcpConfigOptionsEvent, is_known_event
from omnigent.stores.agent_store.sqlalchemy_store import SqlAlchemyAgentStore
from omnigent.stores.artifact_store.local import LocalArtifactStore
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore
from omnigent.stores.file_store.sqlalchemy_store import SqlAlchemyFileStore

_RUNNER_TOKEN = "acp-cfg-sse-runner-token"
_RUNNER_ID = token_bound_runner_id(_RUNNER_TOKEN)
_SERVER_IDENTITY = "server-cfg-sse-test"
_NATIVE_EPOCH = "epoch-cfg-sse-1"
_ROOT_NATIVE = "native-root-sse-1"
_AGENT_ID = "ag_0123456789abcdef0123456789abcdef"


def _admit_root(conv_store: SqlAlchemyConversationStore, root_id: str) -> dict[str, Any]:
    conn_id = hashlib.sha256(f"conn:{root_id}".encode()).hexdigest()[:32]
    attempt_id = conv_store.prepare_acp_report_connection_attempt(
        root_id, _RUNNER_ID, "local", conn_id
    )
    conv_store.admit_acp_report_connection(
        attempt_id,
        SimpleNamespace(
            runner_id=_RUNNER_ID, owner="local", server_connection_id=conn_id, superseded=False
        ),
    )
    journal_id = hashlib.sha256(root_id.encode()).hexdigest()[:32]
    conv_store.admit_acp_report_owner(root_id, attempt_id, 1, journal_id)
    conv_store.activate_acp_report_epoch(root_id, attempt_id, 1, journal_id, _NATIVE_EPOCH, 1)
    return {
        "connection_admission_id": attempt_id,
        "runtime_incarnation": 1,
        "journal_id": journal_id,
        "epoch_ordinal": 1,
    }


def _root_obs_event(
    root_id: str, delivery: dict[str, Any], sequence: int, observation: dict[str, Any]
) -> dict[str, Any]:
    return {
        "type": "external_acp_session_report",
        "data": {
            "sequence": sequence,
            **delivery,
            "native_epoch": _NATIVE_EPOCH,
            "ingress_sequence": sequence,
            "source_id": acp_standard_report_source_id(
                _SERVER_IDENTITY, root_id, _NATIVE_EPOCH, sequence
            ),
            "kind": "observation.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": "ctx-1",
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": _ROOT_NATIVE,
            "parent_session_id": None,
            "operation": {"observation": observation},
        },
    }


def test_session_acp_config_options_in_server_stream_not_client_postable() -> None:
    assert is_known_event("session.acp_config_options")
    assert "session.acp_config_options" not in CLIENT_SESSION_EVENT_TYPES
    adapter: TypeAdapter[ServerStreamEvent] = TypeAdapter(ServerStreamEvent)
    parsed = adapter.validate_python(
        {
            "type": "session.acp_config_options",
            "conversation_id": "conv_1",
            "source": "set_config_option",
            "config_options": [{"id": "interaction_mode", "currentValue": "supervised"}],
            "results": {"interaction_mode": "applied"},
        }
    )
    assert isinstance(parsed, SessionAcpConfigOptionsEvent)


@pytest.mark.asyncio
async def test_root_observation_patch_emits_sse_and_populates_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_uri = f"sqlite:///{tmp_path / 'acp_cfg_sse.db'}"
    artifacts = LocalArtifactStore(str(tmp_path / "artifacts"))
    conv_store = SqlAlchemyConversationStore(db_uri, artifact_store=artifacts)
    agent_store = SqlAlchemyAgentStore(db_uri)
    file_store = SqlAlchemyFileStore(db_uri)
    agent_cache = AgentCache(artifact_store=artifacts, cache_dir=tmp_path / "cache")
    agent_id = _AGENT_ID
    app = create_app(
        conversation_store=conv_store,
        agent_store=agent_store,
        file_store=file_store,
        artifact_store=artifacts,
        agent_cache=agent_cache,
        runner_tunnel_tokens=frozenset({_RUNNER_TOKEN}),
    )

    published: list[tuple[str, dict[str, Any]]] = []
    orig_publish = session_stream.publish

    def _capture_publish(session_id: str, payload: dict[str, Any]) -> Any:
        published.append((session_id, payload))
        return orig_publish(session_id, payload)

    monkeypatch.setattr(session_stream, "publish", _capture_publish)

    observed = conv_store.create_conversation(
        agent_id=agent_id,
        runner_id=_RUNNER_ID,
        acp_session_settings={
            "extensions": [],
            "config_desired": {"interaction_mode": "supervised"},
        },
    )
    plain = conv_store.create_conversation(agent_id=agent_id, runner_id=_RUNNER_ID)
    delivery_obs = _admit_root(conv_store, observed.id)
    delivery_plain = _admit_root(conv_store, plain.id)

    opts_v1 = [
        {
            "id": "interaction_mode",
            "name": "Interaction mode",
            "type": "select",
            "currentValue": "autonomous",
            "options": [{"value": "supervised"}, {"value": "autonomous"}],
        }
    ]
    opts_v2 = [{**opts_v1[0], "currentValue": "supervised"}]
    headers = {RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. session_new -> SSE emitted WITHOUT results.
        ev1 = _root_obs_event(
            observed.id,
            delivery_obs,
            1,
            {"config_options": opts_v1, "config_options_source": "session_new"},
        )
        r1 = await client.post(f"/v1/sessions/{observed.id}/events", json=ev1, headers=headers)
        assert r1.status_code == 202

        # Duplicate replay of seq 1 must NOT double-emit SSE.
        r1_dup = await client.post(f"/v1/sessions/{observed.id}/events", json=ev1, headers=headers)
        assert r1_dup.status_code == 202
        assert r1_dup.json()["duplicate"] is True

        # 2. set_config_option -> SSE emitted WITH results.
        ev2 = _root_obs_event(
            observed.id,
            delivery_obs,
            2,
            {
                "config_options": opts_v2,
                "config_options_source": "set_config_option",
                "config_option_results": {"interaction_mode": "applied"},
            },
        )
        r2 = await client.post(f"/v1/sessions/{observed.id}/events", json=ev2, headers=headers)
        assert r2.status_code == 202

        # 3. agent_update -> SSE emitted WITHOUT results.
        ev3 = _root_obs_event(
            observed.id,
            delivery_obs,
            3,
            {"config_options": opts_v2, "config_options_source": "agent_update"},
        )
        r3 = await client.post(f"/v1/sessions/{observed.id}/events", json=ev3, headers=headers)
        assert r3.status_code == 202

        # 4. Non-observed session -> NO session.acp_config_options SSE emitted.
        ev_plain = _root_obs_event(
            plain.id,
            delivery_plain,
            1,
            {"config_options": opts_v1, "config_options_source": "session_new"},
        )
        r_plain = await client.post(
            f"/v1/sessions/{plain.id}/events", json=ev_plain, headers=headers
        )
        assert r_plain.status_code == 202

        # 5. Snapshot exposes options, desired, and results, and never config_options_source.
        snap = await client.get(f"/v1/sessions/{observed.id}")
        assert snap.status_code == 200
        obs = snap.json()["acp_session_observation"]
        assert obs["config_options"] == opts_v2
        assert obs["config_option_desired"] == {"interaction_mode": "supervised"}
        assert obs["config_option_results"] == {"interaction_mode": "applied"}
        assert "config_options_source" not in obs

    cfg_events = [p for sid, p in published if p.get("type") == "session.acp_config_options"]
    assert len(cfg_events) == 3
    assert cfg_events[0]["source"] == "session_new"
    assert "results" not in cfg_events[0]
    assert cfg_events[1]["source"] == "set_config_option"
    assert cfg_events[1]["results"] == {"interaction_mode": "applied"}
    assert cfg_events[2]["source"] == "agent_update"
    assert "results" not in cfg_events[2]
    assert all(ev["conversation_id"] == observed.id for ev in cfg_events)


@pytest.mark.asyncio
async def test_stream_live_events_omits_results_on_session_new_and_agent_update(
    tmp_path: Path,
) -> None:
    """Assert against actual serialized SSE frames produced by _stream_live_events."""
    from omnigent.server.routes.sessions import _stream_live_events

    db_uri = f"sqlite:///{tmp_path / 'acp_cfg_sse_wire.db'}"
    artifacts = LocalArtifactStore(str(tmp_path / "artifacts"))
    conv_store = SqlAlchemyConversationStore(db_uri, artifact_store=artifacts)
    agent_store = SqlAlchemyAgentStore(db_uri)
    file_store = SqlAlchemyFileStore(db_uri)
    agent_cache = AgentCache(artifact_store=artifacts, cache_dir=tmp_path / "cache")
    app = create_app(
        conversation_store=conv_store,
        agent_store=agent_store,
        file_store=file_store,
        artifact_store=artifacts,
        agent_cache=agent_cache,
        runner_tunnel_tokens=frozenset({_RUNNER_TOKEN}),
    )
    observed = conv_store.create_conversation(
        agent_id=_AGENT_ID,
        runner_id=_RUNNER_ID,
        acp_session_settings={"extensions": [], "config_desired": {}},
    )
    delivery = _admit_root(conv_store, observed.id)
    opts_v1 = [{"id": "interaction_mode", "currentValue": "autonomous"}]
    opts_v2 = [{"id": "interaction_mode", "currentValue": "supervised"}]
    headers = {RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN}

    class _FakeRequest:
        async def is_disconnected(self) -> bool:
            return False

    frames: list[dict[str, Any]] = []
    subscribed = asyncio.Event()

    async def _consume() -> None:
        gen = _stream_live_events(_FakeRequest(), observed.id)  # type: ignore[arg-type]
        try:
            async for chunk in gen:
                for line in chunk.splitlines():
                    if not line.startswith("data: "):
                        continue
                    raw = line[len("data: ") :]
                    if raw == "[DONE]":
                        return
                    payload = json.loads(raw)
                    if payload.get("type") == "session.heartbeat":
                        subscribed.set()
                    elif payload.get("type") == "session.acp_config_options":
                        frames.append(payload)
                        if len(frames) == 3:
                            return
        finally:
            await cast(Any, gen).aclose()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        reader = asyncio.create_task(_consume())
        await asyncio.wait_for(subscribed.wait(), timeout=3.0)
        try:
            for seq, obs_body in [
                (1, {"config_options": opts_v1, "config_options_source": "session_new"}),
                (
                    2,
                    {
                        "config_options": opts_v2,
                        "config_options_source": "set_config_option",
                        "config_option_results": {"interaction_mode": "applied"},
                    },
                ),
                (3, {"config_options": opts_v2, "config_options_source": "agent_update"}),
            ]:
                r = await client.post(
                    f"/v1/sessions/{observed.id}/events",
                    json=_root_obs_event(observed.id, delivery, seq, obs_body),
                    headers=headers,
                )
                assert r.status_code == 202
            await asyncio.wait_for(reader, timeout=5.0)
        finally:
            if not reader.done():
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)

    assert [f["source"] for f in frames] == ["session_new", "set_config_option", "agent_update"]
    assert "results" not in frames[0]
    assert frames[1]["results"] == {"interaction_mode": "applied"}
    assert "results" not in frames[2]
