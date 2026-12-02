"""Snapshot size test with two ~470 KiB adversarial artifacts + run_state (30-m2)."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from omnigent.inner.acp_extension_relay import MAX_PARAMS_BYTES
from omnigent.inner.acp_standard_subagents import acp_standard_report_source_id
from omnigent.runner.identity import RUNNER_TUNNEL_TOKEN_HEADER, token_bound_runner_id
from omnigent.server.acp_session_settings import AcpSessionSettings
from omnigent.stores.artifact_store.local import LocalArtifactStore
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore

_logger = logging.getLogger(__name__)
_RUNNER_TOKEN = "acp-ext-snap-size-token"
_RUNNER_ID = token_bound_runner_id(_RUNNER_TOKEN)
_OWNER = "snap-owner@example.test"
_ROOT_NATIVE = "native-root-snap-size"
_NATIVE_EPOCH = "native-epoch-snap-size"
_SERVER_IDENTITY = "server-snap-size"
_AGENT_ID = "ag_0123456789abcdef0123456789abcdef"


def _adversarial_artifact_value(target_canonical_bytes: int) -> dict[str, Any]:
    """Build a JSON-valid dict near ~470 KiB canonical with quotes/backslashes/newlines."""
    # Each 4-char unit expands under JSON escaping so canonical bytes match the wire bound.
    unit = 'a"\\\n'
    escaped_unit_bytes = len(json.dumps(unit).encode("utf-8")) - 2
    count = (target_canonical_bytes - 64) // escaped_unit_bytes
    return {"content": unit * count, "summary": None}


@pytest.mark.asyncio
async def test_snapshot_size_two_adversarial_artifacts(
    app: Any, db_uri: str, tmp_path: Path
) -> None:
    store = SqlAlchemyConversationStore(
        db_uri,
        artifact_store=LocalArtifactStore(str(tmp_path / "artifacts")),
    )
    root = store.create_conversation(
        agent_id=_AGENT_ID,
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/demo@1",)).to_dict(),
    )
    conn_id = hashlib.sha256(f"conn:{root.id}".encode()).hexdigest()[:32]
    attempt_id = store.prepare_acp_report_connection_attempt(root.id, _RUNNER_ID, _OWNER, conn_id)
    store.admit_acp_report_connection(
        attempt_id,
        SimpleNamespace(
            runner_id=_RUNNER_ID,
            owner=_OWNER,
            server_connection_id=conn_id,
            superseded=False,
        ),
    )
    journal_id = hashlib.sha256(f"j:{root.id}".encode()).hexdigest()[:32]
    store.admit_acp_report_owner(root.id, attempt_id, 1, journal_id)
    store.activate_acp_report_epoch(root.id, attempt_id, 1, journal_id, _NATIVE_EPOCH, 1)
    delivery = {
        "connection_admission_id": attempt_id,
        "runtime_incarnation": 1,
        "journal_id": journal_id,
        "epoch_ordinal": 1,
    }

    target_bytes = 470 * 1024
    art1 = _adversarial_artifact_value(target_bytes)
    art2 = _adversarial_artifact_value(target_bytes)
    for art in (art1, art2):
        canonical_len = len(json.dumps(art, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        assert target_bytes - 1024 <= canonical_len <= MAX_PARAMS_BYTES

    runner_headers = {
        "X-Forwarded-Email": _OWNER,
        RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN,
    }
    user_headers = {"X-Forwarded-Email": _OWNER}

    def _report(seq: int, key: str, value: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "external_acp_session_report",
            "data": {
                "sequence": seq,
                **delivery,
                "native_epoch": _NATIVE_EPOCH,
                "ingress_sequence": seq,
                "source_id": acp_standard_report_source_id(
                    _SERVER_IDENTITY, root.id, _NATIVE_EPOCH, seq
                ),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root.id,
                "context_generation": "ctx-snap-1",
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {"observation": {"extensions": {key: {"seq": seq, "value": value}}}},
            },
        }

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        for seq, key, val in [
            (1, "com.example/demo/artifact#a", art1),
            (2, "com.example/demo/artifact#b", art2),
            (3, "com.example/demo/run_state", {"phase": "done", "blocked": None}),
        ]:
            resp = await client.post(
                f"/v1/sessions/{root.id}/events",
                headers=runner_headers,
                json=_report(seq, key, val),
            )
            assert resp.status_code == 202, resp.text

        snap = await client.get(f"/v1/sessions/{root.id}", headers=user_headers)
        assert snap.status_code == 200, snap.text
        body_bytes = len(snap.content)
        _logger.info("measured GET /v1/sessions/{id} snapshot size: %d bytes", body_bytes)
        print(
            f"measured GET /v1/sessions/{{id}} snapshot size: "
            f"{body_bytes} bytes ({body_bytes / 1024:.1f} KiB)"
        )
        data = snap.json()
        exts = data["acp_session_observation"]["extensions"]
        assert set(exts.keys()) == {
            "com.example/demo/artifact#a",
            "com.example/demo/artifact#b",
            "com.example/demo/run_state",
        }
        assert exts["com.example/demo/artifact#a"]["value"] == art1
        assert exts["com.example/demo/artifact#b"]["value"] == art2
        assert exts["com.example/demo/run_state"]["value"] == {"phase": "done", "blocked": None}
        assert body_bytes > 2 * target_bytes
