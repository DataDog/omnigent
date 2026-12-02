"""Integration tests for root-only opted-namespace extension SSE and snapshot projection."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from omnigent.inner.acp_standard_subagents import acp_standard_report_source_id
from omnigent.runner.identity import RUNNER_TUNNEL_TOKEN_HEADER, token_bound_runner_id
from omnigent.runtime import session_stream
from omnigent.server.acp_session_settings import AcpSessionSettings
from omnigent.stores.artifact_store.local import LocalArtifactStore
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore

_RUNNER_TOKEN = "acp-ext-relay-route-token"
_RUNNER_ID = token_bound_runner_id(_RUNNER_TOKEN)
_OWNER = "relay-owner@example.test"
_ROOT_NATIVE = "native-root-ext-route"
_CHILD_NATIVE = "native-child-ext-route"
_NATIVE_EPOCH = "native-epoch-ext-route"
_SERVER_IDENTITY = "server-ext-route"
_AGENT_ID = "ag_0123456789abcdef0123456789abcdef"


def _store(db_uri: str, tmp_path: Path) -> SqlAlchemyConversationStore:
    return SqlAlchemyConversationStore(
        db_uri,
        artifact_store=LocalArtifactStore(str(tmp_path / "artifacts")),
    )


def _admit(
    store: SqlAlchemyConversationStore,
    root_id: str,
) -> dict[str, Any]:
    conn_id = hashlib.sha256(f"conn:{root_id}".encode()).hexdigest()[:32]
    attempt_id = store.prepare_acp_report_connection_attempt(root_id, _RUNNER_ID, _OWNER, conn_id)
    store.admit_acp_report_connection(
        attempt_id,
        SimpleNamespace(
            runner_id=_RUNNER_ID,
            owner=_OWNER,
            server_connection_id=conn_id,
            superseded=False,
        ),
    )
    journal_id = hashlib.sha256(f"j:{root_id}".encode()).hexdigest()[:32]
    store.admit_acp_report_owner(root_id, attempt_id, 1, journal_id)
    store.activate_acp_report_epoch(root_id, attempt_id, 1, journal_id, _NATIVE_EPOCH, 1)
    return {
        "connection_admission_id": attempt_id,
        "runtime_incarnation": 1,
        "journal_id": journal_id,
        "epoch_ordinal": 1,
    }


def _obs_report(
    root_id: str,
    delivery: dict[str, Any],
    *,
    seq: int,
    observation: dict[str, Any],
    target: str = _ROOT_NATIVE,
    parent: str | None = None,
) -> dict[str, Any]:
    return {
        "type": "external_acp_session_report",
        "data": {
            "sequence": seq,
            **delivery,
            "native_epoch": _NATIVE_EPOCH,
            "ingress_sequence": seq,
            "source_id": acp_standard_report_source_id(
                _SERVER_IDENTITY, root_id, _NATIVE_EPOCH, seq
            ),
            "kind": "observation.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": "ctx-route-1",
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": target,
            "parent_session_id": parent,
            "operation": {"observation": observation},
        },
    }


def _assoc_report(
    root_id: str,
    delivery: dict[str, Any],
    *,
    seq: int,
    target: str = _CHILD_NATIVE,
) -> dict[str, Any]:
    return {
        "type": "external_acp_session_report",
        "data": {
            "sequence": seq,
            **delivery,
            "native_epoch": _NATIVE_EPOCH,
            "ingress_sequence": seq,
            "source_id": acp_standard_report_source_id(
                _SERVER_IDENTITY, root_id, _NATIVE_EPOCH, seq
            ),
            "kind": "association.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": "ctx-route-1",
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": target,
            "parent_session_id": _ROOT_NATIVE,
            "operation": {
                "session_id": target,
                "parent_session_id": _ROOT_NATIVE,
                "patch": {"title": "worker"},
            },
        },
    }


@pytest.mark.asyncio
async def test_extension_sse_root_only_opted_only_and_snapshot_filtering(
    app: Any, db_uri: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(db_uri, tmp_path)
    opted_root = store.create_conversation(
        agent_id=_AGENT_ID,
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/demo@1",)).to_dict(),
    )
    delivery = _admit(store, opted_root.id)

    published: list[tuple[str, dict[str, Any]]] = []
    orig_publish = session_stream.publish

    def _capture(conv_id: str, event: dict[str, Any]) -> None:
        published.append((conv_id, event))
        orig_publish(conv_id, event)

    monkeypatch.setattr(session_stream, "publish", _capture)
    runner_headers = {
        "X-Forwarded-Email": _OWNER,
        RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN,
    }
    user_headers = {"X-Forwarded-Email": _OWNER}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # 1. Non-opted namespace key is stored, publishes NOTHING, and GET omits empty extensions.
        r_unopted = await client.post(
            f"/v1/sessions/{opted_root.id}/events",
            headers=runner_headers,
            json=_obs_report(
                opted_root.id,
                delivery,
                seq=1,
                observation={
                    "extensions": {
                        "com.example/other/run_state": {"seq": 1, "value": {"secret": True}}
                    }
                },
            ),
        )
        assert r_unopted.status_code == 202, r_unopted.text
        ext_events = [ev for _, ev in published if ev.get("type") == "session.acp_extension"]
        assert ext_events == []
        snap0 = await client.get(f"/v1/sessions/{opted_root.id}", headers=user_headers)
        assert snap0.status_code == 200, snap0.text
        acp0 = snap0.json().get("acp_session_observation") or {}
        assert "extensions" not in acp0

        # 2. Winning opted key with explicit None publishes exactly one SSE (no epoch).
        r_win = await client.post(
            f"/v1/sessions/{opted_root.id}/events",
            headers=runner_headers,
            json=_obs_report(
                opted_root.id,
                delivery,
                seq=2,
                observation={
                    "extensions": {
                        "com.example/demo/run_state": {
                            "seq": 3,
                            "value": {"phase": "plan", "note": None},
                        }
                    }
                },
            ),
        )
        assert r_win.status_code == 202, r_win.text
        ext_events = [
            (cid, ev) for cid, ev in published if ev.get("type") == "session.acp_extension"
        ]
        assert ext_events == [
            (
                opted_root.id,
                {
                    "type": "session.acp_extension",
                    "sequence_number": None,
                    "conversation_id": opted_root.id,
                    "key": "com.example/demo/run_state",
                    "seq": 3,
                    "value": {"phase": "plan", "note": None},
                },
            )
        ]
        assert "epoch" not in ext_events[0][1]

        # Snapshot projects ONLY the opted namespace key and preserves explicit None.
        snap1 = await client.get(f"/v1/sessions/{opted_root.id}", headers=user_headers)
        assert snap1.status_code == 200
        assert snap1.json()["acp_session_observation"]["extensions"] == {
            "com.example/demo/run_state": {"seq": 3, "value": {"phase": "plan", "note": None}}
        }

        # 3. Stale seq publishes nothing.
        published.clear()
        r_stale = await client.post(
            f"/v1/sessions/{opted_root.id}/events",
            headers=runner_headers,
            json=_obs_report(
                opted_root.id,
                delivery,
                seq=3,
                observation={
                    "extensions": {
                        "com.example/demo/run_state": {"seq": 2, "value": {"phase": "old"}}
                    }
                },
            ),
        )
        assert r_stale.status_code == 202
        assert [ev for _, ev in published if ev.get("type") == "session.acp_extension"] == []

        # 4. Child observation.patch publishes NOTHING (root-only).
        r_assoc = await client.post(
            f"/v1/sessions/{opted_root.id}/events",
            headers=runner_headers,
            json=_assoc_report(opted_root.id, delivery, seq=4),
        )
        assert r_assoc.status_code == 202
        published.clear()
        r_child = await client.post(
            f"/v1/sessions/{opted_root.id}/events",
            headers=runner_headers,
            json=_obs_report(
                opted_root.id,
                delivery,
                seq=5,
                target=_CHILD_NATIVE,
                parent=_ROOT_NATIVE,
                observation={
                    "extensions": {
                        "com.example/demo/run_state": {"seq": 99, "value": {"phase": "child"}}
                    }
                },
            ),
        )
        assert r_child.status_code == 202
        assert [ev for _, ev in published if ev.get("type") == "session.acp_extension"] == []

        # 5. Non-opted session publishes NOTHING and omits extensions.
        plain_root = store.create_conversation(agent_id=_AGENT_ID, runner_id=_RUNNER_ID)
        plain_delivery = _admit(store, plain_root.id)
        published.clear()
        r_plain = await client.post(
            f"/v1/sessions/{plain_root.id}/events",
            headers=runner_headers,
            json=_obs_report(
                plain_root.id,
                plain_delivery,
                seq=1,
                observation={
                    "extensions": {
                        "com.example/demo/run_state": {"seq": 1, "value": {"phase": "plain"}}
                    }
                },
            ),
        )
        assert r_plain.status_code == 202
        assert [ev for _, ev in published if ev.get("type") == "session.acp_extension"] == []
        snap_plain = await client.get(f"/v1/sessions/{plain_root.id}", headers=user_headers)
        assert "extensions" not in (snap_plain.json().get("acp_session_observation") or {})

        # 6. Client POST of session.acp_extension is rejected (CI-1).
        r_client = await client.post(
            f"/v1/sessions/{opted_root.id}/events",
            headers=user_headers,
            json={
                "type": "session.acp_extension",
                "conversation_id": opted_root.id,
                "key": "com.example/demo/run_state",
                "seq": 100,
                "value": {"forged": True},
            },
        )
        assert r_client.status_code in (400, 422), r_client.text
