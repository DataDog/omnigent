"""Tests for POST /v1/sessions/{id}/acp/config_options and runner forwarding."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import httpx
import pytest

from omnigent.inner.acp_standard_subagents import acp_standard_report_source_id
from omnigent.runner import create_runner_app
from omnigent.runner.identity import token_bound_runner_id
from omnigent.runtime.agent_cache import AgentCache
from omnigent.runtime.harnesses.process_manager import NoLiveHarnessError
from omnigent.server.app import create_app
from omnigent.server.routes import sessions as sessions_facade
from omnigent.stores.agent_store.sqlalchemy_store import SqlAlchemyAgentStore
from omnigent.stores.artifact_store.local import LocalArtifactStore
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore
from omnigent.stores.file_store.sqlalchemy_store import SqlAlchemyFileStore
from tests.runner.conftest import _FakeProcessManager, _runner_client, _ScriptedHarnessClient
from tests.runner.helpers import NullServerClient

_RUNNER_TOKEN = "acp-cfg-route-runner-token"
_RUNNER_ID = token_bound_runner_id(_RUNNER_TOKEN)
_SERVER_IDENTITY = "server-cfg-route-test"
_NATIVE_EPOCH = "epoch-cfg-route-1"
_ROOT_NATIVE = "native-root-cfg-1"
_AGENT_ID = "ag_0123456789abcdef0123456789abcdef"


def _build_stores_and_app(tmp_path: Path) -> tuple[Any, SqlAlchemyConversationStore, str]:
    db_uri = f"sqlite:///{tmp_path / 'acp_cfg_route.db'}"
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
    )
    return app, conv_store, _AGENT_ID


def _seed_observed_config_options(
    conv_store: SqlAlchemyConversationStore, root_id: str, options: list[dict[str, Any]]
) -> None:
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
    conv_store.apply_acp_session_report(
        root_conversation_id=root_id,
        connection_admission_id=attempt_id,
        runtime_incarnation=1,
        journal_id=journal_id,
        journal_sequence=1,
        epoch_ordinal=1,
        native_epoch=_NATIVE_EPOCH,
        ingress_sequence=1,
        source_id=acp_standard_report_source_id(_SERVER_IDENTITY, root_id, _NATIVE_EPOCH, 1),
        payload_hash=hashlib.sha256(b"cfg").hexdigest(),
        context_generation="ctx-1",
        root_native_session_id=_ROOT_NATIVE,
        target_session_id=_ROOT_NATIVE,
        parent_session_id=None,
        conversation_id=root_id,
        kind="observation.patch",
        operation={
            "observation": {
                "config_options": options,
                "config_options_source": "session_new",
            }
        },
        action_origin=None,
    )


@pytest.mark.asyncio
async def test_config_options_route_error_order_persistence_and_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, conv_store, agent_id = _build_stores_and_app(tmp_path)
    forwarded: list[tuple[str, dict[str, Any]]] = []

    async def _fake_forward(
        session_id: str, _router: Any, event: dict[str, Any], **_kw: Any
    ) -> None:
        forwarded.append((session_id, event))
        return

    monkeypatch.setattr(sessions_facade, "_forward_session_change_to_runner", _fake_forward)

    plain = conv_store.create_conversation(agent_id=agent_id)
    observed = conv_store.create_conversation(
        agent_id=agent_id,
        runner_id=_RUNNER_ID,
        acp_session_settings={
            "extensions": [],
            "config_desired": {"interaction_mode": "supervised"},
        },
    )
    conv_store.set_session_state(observed.id, {"user_key": "keep_me"})

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Missing session -> 404 (even with invalid body).
        r404 = await client.post(
            "/v1/sessions/00000000000000000000000000000001/acp/config_options",
            content=b"not-json",
            headers={"content-type": "application/json"},
        )
        assert r404.status_code == 404

        # 2. Non-observed session -> 400 acp_session_not_observed (even on reserved model).
        r_not_obs = await client.post(
            f"/v1/sessions/{plain.id}/acp/config_options",
            json={"config_id": "model", "value": "gpt-x"},
        )
        assert r_not_obs.status_code == 400
        assert r_not_obs.json()["error"]["code"] == "acp_session_not_observed"

        # 3. Reserved model / invalid key / bad value -> 400 acp_config_options_invalid.
        for bad_body in [
            {"config_id": "model", "value": "m1"},
            {"config_id": "bad key!", "value": "v1"},
            {"config_id": "interaction_mode", "value": ""},
            {"config_id": "interaction_mode", "value": "x" * 257},
        ]:
            r_bad = await client.post(
                f"/v1/sessions/{observed.id}/acp/config_options", json=bad_body
            )
            assert r_bad.status_code == 400
            assert r_bad.json()["error"]["code"] == "acp_config_options_invalid"

        # 4. Pre-observation acceptance: config_options not yet observed skips 422 and queues.
        r_pre = await client.post(
            f"/v1/sessions/{observed.id}/acp/config_options",
            json={"config_id": "thought_level", "value": "high"},
        )
        assert r_pre.status_code == 202
        assert r_pre.json() == {"queued": True}
        assert forwarded[-1] == (
            observed.id,
            {"type": "acp_config_option", "config_id": "thought_level", "value": "high"},
        )

        # Persistence survives reload and keeps public session_state free of private keys.
        reloaded_settings = conv_store.get_acp_session_settings(observed.id)
        assert reloaded_settings is not None
        assert reloaded_settings["config_desired"] == {
            "interaction_mode": "supervised",
            "thought_level": "high",
        }
        reloaded_conv = conv_store.get_conversation(observed.id)
        assert reloaded_conv is not None
        assert reloaded_conv.session_state == {"user_key": "keep_me"}

        # 5. Once config_options are observed, unknown id/value -> 422 acp_config_option_unknown.
        _seed_observed_config_options(
            conv_store,
            observed.id,
            [
                {
                    "id": "interaction_mode",
                    "type": "select",
                    "currentValue": "supervised",
                    "options": [{"value": "supervised"}, {"value": "autonomous"}],
                },
                {
                    "id": "thought_level",
                    "type": "select",
                    "currentValue": "high",
                    "options": [{"group": "g", "options": [{"value": "low"}, {"value": "high"}]}],
                },
            ],
        )
        r_unk_id = await client.post(
            f"/v1/sessions/{observed.id}/acp/config_options",
            json={"config_id": "does_not_exist", "value": "x"},
        )
        assert r_unk_id.status_code == 422
        assert r_unk_id.json()["error"]["code"] == "acp_config_option_unknown"

        r_unk_val = await client.post(
            f"/v1/sessions/{observed.id}/acp/config_options",
            json={"config_id": "thought_level", "value": "extreme"},
        )
        assert r_unk_val.status_code == 422
        assert r_unk_val.json()["error"]["code"] == "acp_config_option_unknown"

        # Valid change against observed options -> 202 and reflected on snapshot.
        r_ok = await client.post(
            f"/v1/sessions/{observed.id}/acp/config_options",
            json={"config_id": "interaction_mode", "value": "autonomous"},
        )
        assert r_ok.status_code == 202
        assert r_ok.json() == {"queued": True}

        snap = await client.get(f"/v1/sessions/{observed.id}")
        assert snap.status_code == 200
        obs = snap.json()["acp_session_observation"]
        assert obs["config_option_desired"] == {
            "interaction_mode": "autonomous",
            "thought_level": "high",
        }


@pytest.mark.asyncio
async def test_config_options_route_enforces_16_entry_limit_before_422(tmp_path: Path) -> None:
    app, conv_store, agent_id = _build_stores_and_app(tmp_path)
    full_desired = {f"opt_{i}": f"v{i}" for i in range(16)}
    observed = conv_store.create_conversation(
        agent_id=agent_id,
        runner_id=_RUNNER_ID,
        acp_session_settings={"extensions": [], "config_desired": full_desired},
    )
    _seed_observed_config_options(
        conv_store,
        observed.id,
        [
            {
                "id": "opt_0",
                "type": "select",
                "currentValue": "v0",
                "options": [{"value": "v0"}, {"value": "v_new"}],
            }
        ],
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 17th key -> 400 acp_config_options_invalid (beats 422 even though opt_16 is unknown).
        r_limit = await client.post(
            f"/v1/sessions/{observed.id}/acp/config_options",
            json={"config_id": "opt_16", "value": "v16"},
        )
        assert r_limit.status_code == 400
        assert r_limit.json()["error"]["code"] == "acp_config_options_invalid"

        # Updating an existing key at capacity still succeeds (202).
        r_upd = await client.post(
            f"/v1/sessions/{observed.id}/acp/config_options",
            json={"config_id": "opt_0", "value": "v_new"},
        )
        assert r_upd.status_code == 202


@pytest.mark.asyncio
async def test_runner_forwards_acp_config_option_or_returns_204_when_no_harness() -> None:
    harness_posts: list[tuple[str, dict[str, Any]]] = []
    harness = _ScriptedHarnessClient([])

    async def _post(url: str, *, json: dict[str, Any], **_kw: Any) -> httpx.Response:
        harness_posts.append((url, json))
        return httpx.Response(204, request=httpx.Request("POST", f"http://harness{url}"))

    harness.post = AsyncMock(side_effect=_post)  # type: ignore[method-assign]
    pm = _FakeProcessManager(harness)
    runner_app = create_runner_app(
        process_manager=cast(Any, pm), server_client=cast(Any, NullServerClient())
    )
    async with _runner_client(runner_app) as client:
        resp = await client.post(
            "/v1/sessions/conv_live/events",
            json={
                "type": "acp_config_option",
                "config_id": "interaction_mode",
                "value": "supervised",
            },
        )
        assert resp.status_code == 204
        assert harness_posts == [
            (
                "/v1/sessions/conv_live/events",
                {
                    "type": "acp_config_option",
                    "config_id": "interaction_mode",
                    "value": "supervised",
                },
            )
        ]

        # When no harness is live, runner returns 204 (never 409/500).
        async def _no_live(*_args: Any, **_kwargs: Any) -> Any:
            raise NoLiveHarnessError("none")

        pm.get_client = _no_live  # type: ignore[method-assign]
        resp_idle = await client.post(
            "/v1/sessions/conv_live/events",
            json={
                "type": "acp_config_option",
                "config_id": "interaction_mode",
                "value": "autonomous",
            },
        )
        assert resp_idle.status_code == 204
