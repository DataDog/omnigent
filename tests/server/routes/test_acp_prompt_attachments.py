"""Server upload, event-validation, and content-resolution tests for opted ACP attachments."""

from __future__ import annotations

import base64
import hashlib
import io
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from PIL import Image

from omnigent.errors import ErrorCode, OmnigentError
from omnigent.inner.acp_prompt_blocks import ACP_ATTACHMENT_MAX_BYTES, ACP_SOURCE_FILE_ID_KEY
from omnigent.inner.acp_standard_subagents import acp_standard_report_source_id
from omnigent.runtime import session_stream
from omnigent.runtime.content_resolver import _resolve_message_content
from omnigent.server.acp_session_settings import AcpSessionSettings
from omnigent.server.routes.sessions import create_sessions_router
from omnigent.stores.agent_store.sqlalchemy_store import SqlAlchemyAgentStore
from omnigent.stores.artifact_store.local import LocalArtifactStore
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore
from omnigent.stores.file_store.sqlalchemy_store import SqlAlchemyFileStore

_AGENT_ID = "087b7cb7ac30abf4debfaa578d052ec6"


def _make_large_compressible_png(width: int = 2400, height: int = 2400) -> bytes:
    """Create a real high-res PNG that exceeds the legacy image compression threshold."""
    img = Image.new("RGB", (width, height))
    # Deterministic noisy pixels so PNG compression stays well above the legacy 5 MiB resize cap.
    raw = bytes(((i * 37 + (i >> 8) * 17) & 0xFF) for i in range(width * height * 3))
    img.frombytes(raw)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _seed_observed_prompt_capabilities(
    store: SqlAlchemyConversationStore,
    session_id: str,
    prompt_capabilities: dict[str, bool],
) -> None:
    runner_id = "runner_acp_caps_test"
    owner = "owner@example.test"
    store.set_runner_id(session_id, runner_id)
    conn_id = hashlib.sha256(f"conn:{session_id}".encode()).hexdigest()[:32]
    attempt_id = store.prepare_acp_report_connection_attempt(session_id, runner_id, owner, conn_id)
    store.admit_acp_report_connection(
        attempt_id,
        SimpleNamespace(
            runner_id=runner_id,
            owner=owner,
            server_connection_id=conn_id,
            superseded=False,
        ),
    )
    journal_id = hashlib.sha256(f"j:{session_id}".encode()).hexdigest()[:32]
    store.admit_acp_report_owner(session_id, attempt_id, 1, journal_id)
    store.activate_acp_report_epoch(session_id, attempt_id, 1, journal_id, "epoch-1", 1)
    import json

    operation = {"observation": {"prompt_capabilities": prompt_capabilities}}
    payload_hash = hashlib.sha256(
        json.dumps({"sequence": 1, "operation": operation}, sort_keys=True).encode()
    ).hexdigest()
    store.apply_acp_session_report(
        root_conversation_id=session_id,
        connection_admission_id=attempt_id,
        runtime_incarnation=1,
        journal_id=journal_id,
        journal_sequence=1,
        epoch_ordinal=1,
        native_epoch="epoch-1",
        ingress_sequence=1,
        source_id=acp_standard_report_source_id("srv-1", session_id, "epoch-1", 1),
        payload_hash=payload_hash,
        context_generation="ctx-1",
        root_native_session_id="native-root-1",
        target_session_id="native-root-1",
        parent_session_id=None,
        conversation_id=session_id,
        kind="observation.patch",
        operation=operation,
    )


@pytest.fixture
def acp_upload_env(
    db_uri: str, tmp_path: Path
) -> Iterator[
    tuple[
        TestClient,
        SqlAlchemyConversationStore,
        SqlAlchemyFileStore,
        LocalArtifactStore,
        str,
        str,
    ]
]:
    artifact_store = LocalArtifactStore(str(tmp_path / "artifacts"))
    conversation_store = SqlAlchemyConversationStore(db_uri, artifact_store=artifact_store)
    agent_store = SqlAlchemyAgentStore(db_uri)
    file_store = SqlAlchemyFileStore(db_uri)
    agent_store.create(
        agent_id=_AGENT_ID,
        name="acp-test-agent",
        bundle_location=f"{_AGENT_ID}/bundle",
    )

    opted_conv = conversation_store.create_conversation(
        title="opted acp session",
        agent_id=_AGENT_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/attach@1",)).to_dict(),
    )
    plain_conv = conversation_store.create_conversation(
        title="non-opted acp session",
        agent_id=_AGENT_ID,
    )

    app = FastAPI()

    @app.exception_handler(OmnigentError)
    async def _handle_omnigent_error(request: Request, exc: OmnigentError) -> JSONResponse:
        del request
        return JSONResponse(
            status_code=exc.http_status,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    app.include_router(
        create_sessions_router(
            conversation_store=conversation_store,
            agent_store=agent_store,
            file_store=file_store,
            artifact_store=artifact_store,
        ),
        prefix="/v1",
    )

    with TestClient(app) as client:
        yield (
            client,
            conversation_store,
            file_store,
            artifact_store,
            opted_conv.id,
            plain_conv.id,
        )


def test_opted_acp_upload_exact_25_mib_boundary_and_413_error_code(
    acp_upload_env: tuple[Any, ...],
) -> None:
    client, _conv_store, file_store, artifact_store, opted_id, _plain_id = acp_upload_env

    # Exact 25 MiB (26,214,400 bytes) is accepted with byte-for-byte SHA-256 preservation.
    exact_payload = b"A" * ACP_ATTACHMENT_MAX_BYTES
    resp_ok = client.post(
        f"/v1/sessions/{opted_id}/resources/files",
        files={"file": ("exact.bin", exact_payload, "application/octet-stream")},
    )
    assert resp_ok.status_code == 201, resp_ok.text
    file_id = resp_ok.json()["id"]
    stored = file_store.get(file_id)
    assert stored is not None
    assert stored.bytes == ACP_ATTACHMENT_MAX_BYTES
    assert stored.source_metadata is None
    assert (
        hashlib.sha256(artifact_store.get(file_id)).hexdigest()
        == hashlib.sha256(exact_payload).hexdigest()
    )

    # 25 MiB + 1 byte (26,214,401 bytes) returns HTTP 413 attachment_too_large.
    over_payload = b"A" * (ACP_ATTACHMENT_MAX_BYTES + 1)
    resp_over = client.post(
        f"/v1/sessions/{opted_id}/resources/files",
        files={"file": ("over.bin", over_payload, "application/octet-stream")},
    )
    assert resp_over.status_code == 413
    assert resp_over.json()["error"]["code"] == ErrorCode.ATTACHMENT_TOO_LARGE


def test_opted_acp_upload_preserves_png_and_json_bytes_while_non_opted_unchanged(
    acp_upload_env: tuple[Any, ...],
) -> None:
    client, _conv_store, file_store, artifact_store, opted_id, plain_id = acp_upload_env

    # Large high-res PNG bypasses lossy compression on opted ACP sessions (byte-for-byte SHA-256).
    png_bytes = _make_large_compressible_png(1600, 1600)
    png_resp = client.post(
        f"/v1/sessions/{opted_id}/resources/files",
        files={"file": ("diagram.png", png_bytes, "image/png")},
    )
    assert png_resp.status_code == 201, png_resp.text
    png_id = png_resp.json()["id"]
    png_stored = file_store.get(png_id)
    assert png_stored is not None
    assert png_stored.content_type == "image/png"
    assert png_stored.source_metadata is None
    assert (
        hashlib.sha256(artifact_store.get(png_id)).hexdigest()
        == hashlib.sha256(png_bytes).hexdigest()
    )

    # JSON uploaded as generic octet-stream resolves to application/json and preserves bytes.
    json_bytes = b'{"service": "payments", "thresholds": [1, 2, 3]}\n'
    json_resp = client.post(
        f"/v1/sessions/{opted_id}/resources/files",
        files={"file": ("config.json", json_bytes, "application/octet-stream")},
    )
    assert json_resp.status_code == 201, json_resp.text
    json_id = json_resp.json()["id"]
    json_stored = file_store.get(json_id)
    assert json_stored is not None
    assert json_stored.content_type == "application/json"
    assert (
        hashlib.sha256(artifact_store.get(json_id)).hexdigest()
        == hashlib.sha256(json_bytes).hexdigest()
    )

    # Content resolution with preserve_acp_metadata=True attaches _acp_file_id and exact MIME,
    # whereas default resolution (non-opted) leaves _acp_file_id absent.
    yaml_bytes = b"key: value\n"
    yaml_resp = client.post(
        f"/v1/sessions/{opted_id}/resources/files",
        files={"file": ("settings.yaml", yaml_bytes, "text/yaml")},
    )
    assert yaml_resp.status_code == 201
    yaml_id = yaml_resp.json()["id"]
    opted_resolved = _resolve_message_content(
        [{"type": "input_file", "file_id": yaml_id}],
        file_store,
        artifact_store,
        session_id=opted_id,
        preserve_acp_metadata=True,
    )
    assert opted_resolved[0][ACP_SOURCE_FILE_ID_KEY] == yaml_id
    assert opted_resolved[0]["file_data"].startswith("data:text/yaml;base64,")

    legacy_resolved = _resolve_message_content(
        [{"type": "input_file", "file_id": yaml_id}],
        file_store,
        artifact_store,
        session_id=opted_id,
        preserve_acp_metadata=False,
    )
    assert ACP_SOURCE_FILE_ID_KEY not in legacy_resolved[0]
    assert legacy_resolved[0]["file_data"].startswith("data:text/plain;base64,")

    # Non-opted ACP session retains existing 415 gating for unknown binary files.
    plain_bin = client.post(
        f"/v1/sessions/{plain_id}/resources/files",
        files={"file": ("archive.bin", b"\x00\x01\x02", "application/octet-stream")},
    )
    assert plain_bin.status_code == 415


def test_opted_acp_events_422_leaves_no_persisted_item_and_no_input_consumed(
    acp_upload_env: tuple[Any, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, conv_store, _file_store, _artifact_store, opted_id, _plain_id = acp_upload_env
    _seed_observed_prompt_capabilities(
        conv_store,
        opted_id,
        {"image": True, "embeddedContext": False, "audio": False},
    )

    published: list[dict[str, Any]] = []
    real_publish = session_stream.publish

    def _capture_publish(session_id: str, event: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        if session_id == opted_id:
            published.append(event)
        return real_publish(session_id, event, *args, **kwargs)

    monkeypatch.setattr(session_stream, "publish", _capture_publish)

    # Unadvertised input_file -> HTTP 422 acp_prompt_capability_unsupported.
    file_resp = client.post(
        f"/v1/sessions/{opted_id}/events",
        json={
            "type": "message",
            "data": {
                "role": "user",
                "content": [
                    {
                        "type": "input_file",
                        "filename": "data.json",
                        "file_data": (
                            f"data:application/json;base64,{base64.b64encode(b'{}').decode()}"
                        ),
                    }
                ],
            },
        },
    )
    assert file_resp.status_code == 422
    assert file_resp.json()["error"]["code"] == ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED

    # Unadvertised input_audio -> HTTP 422 acp_prompt_capability_unsupported.
    audio_resp = client.post(
        f"/v1/sessions/{opted_id}/events",
        json={
            "type": "message",
            "data": {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "mimeType": "audio/wav",
                        "data": base64.b64encode(b"RIFF....WAVE").decode(),
                    }
                ],
            },
        },
    )
    assert audio_resp.status_code == 422
    assert audio_resp.json()["error"]["code"] == ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED

    # Zero partial user items persisted in snapshot and zero session.input.consumed events.
    snapshot = client.get(f"/v1/sessions/{opted_id}")
    assert snapshot.status_code == 200
    body = snapshot.json()
    assert body["acp_session_observation"]["prompt_capabilities"] == {
        "image": True,
        "embeddedContext": False,
        "audio": False,
    }
    assert body["items"] == []
    assert not any(ev.get("type") == "session.input.consumed" for ev in published)
