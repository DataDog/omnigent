"""Server upload, event-validation, and content-resolution tests for opted ACP attachments."""

from __future__ import annotations

import base64
import hashlib
import io
import os
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from PIL import Image

from omnigent.errors import ErrorCode, OmnigentError
from omnigent.inner.acp_prompt_blocks import (
    ACP_ATTACHMENT_MAX_BYTES,
    ACP_SOURCE_FILE_ID_KEY,
    AcpPromptCapabilities,
    build_acp_prompt_blocks,
)
from omnigent.inner.acp_standard_subagents import acp_standard_report_source_id
from omnigent.inner.native_attachments import (
    DELIVERY_KEY,
    INLINE_DELIVERY,
    resolve_file_id_block,
)
from omnigent.runtime import session_stream
from omnigent.runtime.content_resolver import (
    _resolve_message_content,
    image_needs_compression,
)
from omnigent.server.acp_session_settings import AcpSessionSettings
from omnigent.server.routes.sessions import create_sessions_router
from omnigent.stores.agent_store.sqlalchemy_store import SqlAlchemyAgentStore
from omnigent.stores.artifact_store.local import LocalArtifactStore
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore
from omnigent.stores.file_store.sqlalchemy_store import SqlAlchemyFileStore

_AGENT_ID = "087b7cb7ac30abf4debfaa578d052ec6"


def _make_large_compressible_png(width: int = 1150, height: int = 1150) -> bytes:
    """Create a valid PNG that genuinely crosses image_needs_compression."""
    raw = os.urandom(width * height * 3)
    img = Image.frombytes("RGB", (width, height), raw)
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=0)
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
    assert stored.source_metadata == {
        DELIVERY_KEY: INLINE_DELIVERY,
        "content_type": "application/octet-stream",
    }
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

    # Inline data URIs on POST /events remain bounded by the 10 MiB HTTP request body limit,
    # whereas referencing the uploaded 25 MiB file_id passes event validation.
    inline_over_10mib = base64.b64encode(b"B" * (8 * 1024 * 1024)).decode()
    resp_inline_body = client.post(
        f"/v1/sessions/{opted_id}/events",
        json={
            "type": "message",
            "data": {
                "role": "user",
                "content": [
                    {
                        "type": "input_file",
                        "filename": "large-inline.bin",
                        "file_data": f"data:application/octet-stream;base64,{inline_over_10mib}",
                    }
                ],
            },
        },
    )
    assert resp_inline_body.status_code == 400
    assert "10 MiB" in resp_inline_body.text

    resp_by_ref = client.post(
        f"/v1/sessions/{opted_id}/events",
        json={
            "type": "message",
            "data": {
                "role": "user",
                "content": [{"type": "input_file", "file_id": file_id}],
            },
        },
    )
    assert resp_by_ref.status_code == 202, resp_by_ref.text


def test_opted_acp_upload_preserves_png_and_json_bytes_while_non_opted_unchanged(
    acp_upload_env: tuple[Any, ...],
) -> None:
    client, _conv_store, file_store, artifact_store, opted_id, plain_id = acp_upload_env

    # Large PNG crosses image_needs_compression yet bypasses compression on opted ACP.
    png_bytes = _make_large_compressible_png()
    assert image_needs_compression(len(png_bytes), "image/png")
    png_resp = client.post(
        f"/v1/sessions/{opted_id}/resources/files",
        files={"file": ("diagram.png", png_bytes, "image/png")},
    )
    assert png_resp.status_code == 201, png_resp.text
    png_id = png_resp.json()["id"]
    png_stored = file_store.get(png_id)
    assert png_stored is not None
    assert png_stored.content_type == "image/png"
    assert png_stored.source_metadata == {
        DELIVERY_KEY: INLINE_DELIVERY,
        "content_type": "image/png",
    }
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


def test_opted_acp_structured_slash_command_without_content_succeeds(
    acp_upload_env: tuple[Any, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from omnigent.server.routes import sessions as sessions_facade

    monkeypatch.setattr(sessions_facade, "_load_agent_spec_for_session", lambda *a, **k: None)
    client, conv_store, _file_store, _artifact_store, opted_id, _plain_id = acp_upload_env
    _seed_observed_prompt_capabilities(
        conv_store,
        opted_id,
        {"image": False, "embeddedContext": False, "audio": False},
    )

    # Structured slash_command has no content field: passes opted ACP validation
    # (never rejected with 400 invalid_input) and reaches runner dispatch.
    resp = client.post(
        f"/v1/sessions/{opted_id}/events",
        json={
            "type": "slash_command",
            "data": {"kind": "skill", "name": "review", "arguments": "HEAD~1"},
        },
    )
    assert resp.status_code == 503, resp.text
    assert resp.json()["error"]["code"] == ErrorCode.RUNNER_UNAVAILABLE

    # A slash_command that DOES include content with an unadvertised attachment still gets 422.
    bad_resp = client.post(
        f"/v1/sessions/{opted_id}/events",
        json={
            "type": "slash_command",
            "data": {
                "kind": "skill",
                "name": "review",
                "arguments": "",
                "content": [{"type": "input_image", "image_url": "data:image/png;base64,AA=="}],
            },
        },
    )
    assert bad_resp.status_code == 422
    assert bad_resp.json()["error"]["code"] == ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED


@pytest.mark.asyncio
async def test_opted_acp_zip_resolution_and_runner_fallback_mime_preservation(
    acp_upload_env: tuple[Any, ...],
) -> None:
    client, _conv_store, file_store, artifact_store, opted_id, _plain_id = acp_upload_env

    # Default-filesystem extension (.zip) uploads as inline ACP and resolves cleanly on server.
    zip_bytes = b"PK\x03\x04fake-zip-bytes"
    zip_resp = client.post(
        f"/v1/sessions/{opted_id}/resources/files",
        files={"file": ("bundle.zip", zip_bytes, "application/zip")},
    )
    assert zip_resp.status_code == 201, zip_resp.text
    zip_id = zip_resp.json()["id"]
    zip_stored = file_store.get(zip_id)
    assert zip_stored is not None
    assert zip_stored.source_metadata == {
        DELIVERY_KEY: INLINE_DELIVERY,
        "content_type": "application/zip",
    }
    zip_resolved = _resolve_message_content(
        [{"type": "input_file", "file_id": zip_id}],
        file_store,
        artifact_store,
        session_id=opted_id,
        preserve_acp_metadata=True,
    )
    assert zip_resolved[0][ACP_SOURCE_FILE_ID_KEY] == zip_id
    assert zip_resolved[0]["file_data"].startswith("data:application/zip;base64,")

    # Runner fallback resolution preserves stored application/json MIME even for .bin filename.
    json_bytes = b'{"fixture": true}\n'
    bin_resp = client.post(
        f"/v1/sessions/{opted_id}/resources/files",
        files={"file": ("fixture.bin", json_bytes, "application/json")},
    )
    assert bin_resp.status_code == 201, bin_resp.text
    bin_id = bin_resp.json()["id"]

    transport = httpx.ASGITransport(app=client.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as async_http:
        fallback_result = await resolve_file_id_block(
            {"type": "input_file", "file_id": bin_id},
            session_id=opted_id,
            client=async_http,
            preserve_acp_metadata=True,
        )
    assert fallback_result is not None
    resolved_block, _notice = fallback_result
    assert resolved_block[ACP_SOURCE_FILE_ID_KEY] == bin_id
    file_data = resolved_block["file_data"]
    assert isinstance(file_data, str)
    assert file_data.startswith("data:application/json;base64,")

    acp_blocks = build_acp_prompt_blocks(
        [resolved_block],
        AcpPromptCapabilities(embedded_context=True),
    )
    assert acp_blocks == [
        {
            "type": "resource",
            "resource": {
                "uri": f"omnigent://files/{bin_id}/fixture.bin",
                "mimeType": "application/json",
                "text": json_bytes.decode("utf-8"),
            },
        }
    ]


def test_copy_from_opted_acp_parent_enforces_non_opted_child_policy(
    acp_upload_env: tuple[Any, ...],
) -> None:
    client, conv_store, file_store, _artifact_store, opted_parent_id, _plain_id = acp_upload_env

    # Create a non-opted child and an opted ACP child under the opted parent.
    non_opted_child = conv_store.create_conversation(
        title="non-opted acp child",
        agent_id=_AGENT_ID,
        parent_conversation_id=opted_parent_id,
    )
    opted_child = conv_store.create_conversation(
        title="opted acp child",
        agent_id=_AGENT_ID,
        parent_conversation_id=opted_parent_id,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/attach@1",)).to_dict(),
    )

    zip_resp = client.post(
        f"/v1/sessions/{opted_parent_id}/resources/files",
        files={"file": ("fixture.zip", b"PK\x03\x04zip-bytes", "application/zip")},
    )
    assert zip_resp.status_code == 201, zip_resp.text
    zip_id = zip_resp.json()["id"]

    bin_resp = client.post(
        f"/v1/sessions/{opted_parent_id}/resources/files",
        files={"file": ("raw.bin", b"\x00\x01\x02", "application/octet-stream")},
    )
    assert bin_resp.status_code == 201, bin_resp.text
    bin_id = bin_resp.json()["id"]

    # Non-opted child must reject copying opted parent's fixture.zip (415) and raw.bin (415).
    copy_zip_non_opted = client.post(
        f"/v1/sessions/{non_opted_child.id}/resources/files:copy",
        json={"source_session_id": opted_parent_id, "file_ids": [zip_id]},
    )
    assert copy_zip_non_opted.status_code == 415, copy_zip_non_opted.text
    assert file_store.list(session_id=non_opted_child.id, limit=10).data == []

    copy_bin_non_opted = client.post(
        f"/v1/sessions/{non_opted_child.id}/resources/files:copy",
        json={"source_session_id": opted_parent_id, "file_ids": [bin_id]},
    )
    assert copy_bin_non_opted.status_code == 415, copy_bin_non_opted.text
    assert file_store.list(session_id=non_opted_child.id, limit=10).data == []

    # Opted ACP child preserves inline delivery when copying fixture.zip from its opted parent.
    copy_zip_opted = client.post(
        f"/v1/sessions/{opted_child.id}/resources/files:copy",
        json={"source_session_id": opted_parent_id, "file_ids": [zip_id]},
    )
    assert copy_zip_opted.status_code == 200, copy_zip_opted.text
    copied_zip_id = copy_zip_opted.json()["mapping"][zip_id]["new_id"]
    copied_stored = file_store.get(copied_zip_id, session_id=opted_child.id)
    assert copied_stored is not None
    assert copied_stored.source_metadata == {
        DELIVERY_KEY: INLINE_DELIVERY,
        "content_type": "application/zip",
    }


def test_copy_from_opted_acp_parent_honors_empty_filesystem_policy_on_file_capable_host(
    db_uri: str, tmp_path: Path
) -> None:
    """Empty FilesystemAttachmentPolicy.extensions rejects opted-parent .zip on Claude Code."""
    from omnigent.harness_plugins import CLAUDE_NATIVE_CODING_AGENT
    from omnigent.inner.native_attachments import (
        CAP_FILESYSTEM_ATTACHMENT_DELIVERY,
        CAP_FILESYSTEM_ATTACHMENTS,
        FILESYSTEM_DELIVERY,
        FilesystemAttachmentPolicy,
    )

    artifact_store = LocalArtifactStore(str(tmp_path / "artifacts"))
    conv_store = SqlAlchemyConversationStore(db_uri, artifact_store=artifact_store)
    agent_store = SqlAlchemyAgentStore(db_uri)
    file_store = SqlAlchemyFileStore(db_uri)
    agent_store.create(
        agent_id=_AGENT_ID,
        name="acp-copy-policy-agent",
        bundle_location=f"{_AGENT_ID}/bundle",
    )

    opted_parent = conv_store.create_conversation(
        title="opted acp parent",
        agent_id=_AGENT_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/attach@1",)).to_dict(),
    )
    file_host_id = "11" * 16
    claude_child = conv_store.create_conversation(
        title="claude code child",
        agent_id=_AGENT_ID,
        parent_conversation_id=opted_parent.id,
        host_id=file_host_id,
        workspace=str(tmp_path),
        labels=dict(CLAUDE_NATIVE_CODING_AGENT.presentation_labels),
    )

    host_entry = SimpleNamespace(
        hello=SimpleNamespace(
            capabilities=[CAP_FILESYSTEM_ATTACHMENTS, CAP_FILESYSTEM_ATTACHMENT_DELIVERY]
        )
    )

    class _HostRegistry:
        def get(self, host_id: str) -> Any:
            return host_entry if host_id == file_host_id else None

    app = FastAPI()
    policy = FilesystemAttachmentPolicy(extensions=frozenset())
    app.state.filesystem_attachment_policy = lambda: policy
    app.include_router(
        create_sessions_router(
            conversation_store=conv_store,
            agent_store=agent_store,
            file_store=file_store,
            artifact_store=artifact_store,
            host_registry=_HostRegistry(),  # type: ignore[arg-type]
        ),
        prefix="/v1",
    )

    with TestClient(app) as client:
        zip_up = client.post(
            f"/v1/sessions/{opted_parent.id}/resources/files",
            files={"file": ("fixture.zip", b"PK\x03\x04zip-bytes", "application/zip")},
        )
        assert zip_up.status_code == 201, zip_up.text
        zip_id = zip_up.json()["id"]

        # Empty extensions: destination policy refuses .zip even on a file-capable Claude host.
        rejected = client.post(
            f"/v1/sessions/{claude_child.id}/resources/files:copy",
            json={"source_session_id": opted_parent.id, "file_ids": [zip_id]},
        )
        assert rejected.status_code == 415, rejected.text
        assert file_store.list(session_id=claude_child.id, limit=10).data == []

        # Sanity check: allowing .zip accepts the same host/child copy via filesystem delivery.
        policy = FilesystemAttachmentPolicy(extensions=frozenset({".zip"}))
        allowed = client.post(
            f"/v1/sessions/{claude_child.id}/resources/files:copy",
            json={"source_session_id": opted_parent.id, "file_ids": [zip_id]},
        )
        assert allowed.status_code == 200, allowed.text
        copied_id = allowed.json()["mapping"][zip_id]["new_id"]
        copied = file_store.get(copied_id, session_id=claude_child.id)
        assert copied is not None
        assert copied.source_metadata == {DELIVERY_KEY: FILESYSTEM_DELIVERY}


def test_copy_from_opted_acp_parent_normalizes_large_image_for_non_opted_child(
    acp_upload_env: tuple[Any, ...],
) -> None:
    """Copying an uncompressed opted-ACP PNG to a non-opted child runs image compression."""
    client, conv_store, file_store, artifact_store, opted_parent_id, plain_id = acp_upload_env

    non_opted_child = conv_store.create_conversation(
        title="non-opted image child",
        agent_id=_AGENT_ID,
        parent_conversation_id=opted_parent_id,
    )
    opted_child = conv_store.create_conversation(
        title="opted image child",
        agent_id=_AGENT_ID,
        parent_conversation_id=opted_parent_id,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/attach@1",)).to_dict(),
    )

    large_png = _make_large_compressible_png()
    assert image_needs_compression(len(large_png), "image/png")

    parent_up = client.post(
        f"/v1/sessions/{opted_parent_id}/resources/files",
        files={"file": ("large.png", large_png, "image/png")},
    )
    assert parent_up.status_code == 201, parent_up.text
    parent_id = parent_up.json()["id"]
    parent_stored = file_store.get(parent_id, session_id=opted_parent_id)
    assert parent_stored is not None
    assert parent_stored.bytes == len(large_png)
    assert parent_stored.content_type == "image/png"

    # Reference: direct upload to a non-opted session compresses to budget-compliant output.
    direct_up = client.post(
        f"/v1/sessions/{plain_id}/resources/files",
        files={"file": ("large.png", large_png, "image/png")},
    )
    assert direct_up.status_code == 201, direct_up.text
    direct_stored = file_store.get(direct_up.json()["id"], session_id=plain_id)
    assert direct_stored is not None
    assert direct_stored.content_type is not None
    assert not image_needs_compression(direct_stored.bytes, direct_stored.content_type)

    # Copy to non-opted child must normalize identically to direct upload.
    copy_non_opted = client.post(
        f"/v1/sessions/{non_opted_child.id}/resources/files:copy",
        json={"source_session_id": opted_parent_id, "file_ids": [parent_id]},
    )
    assert copy_non_opted.status_code == 200, copy_non_opted.text
    mapped = copy_non_opted.json()["mapping"][parent_id]
    copied = file_store.get(mapped["new_id"], session_id=non_opted_child.id)
    assert copied is not None
    assert copied.content_type == direct_stored.content_type
    assert copied.filename == direct_stored.filename
    assert copied.bytes == direct_stored.bytes
    assert copied.bytes < len(large_png)
    assert copied.content_type is not None
    assert not image_needs_compression(copied.bytes, copied.content_type)
    assert copied.source_metadata == direct_stored.source_metadata
    assert mapped["content_type"] == direct_stored.content_type
    assert mapped["filename"] == direct_stored.filename
    assert len(artifact_store.get(copied.id)) == copied.bytes

    # Copy to opted ACP child preserves original raw PNG bytes untouched.
    copy_opted = client.post(
        f"/v1/sessions/{opted_child.id}/resources/files:copy",
        json={"source_session_id": opted_parent_id, "file_ids": [parent_id]},
    )
    assert copy_opted.status_code == 200, copy_opted.text
    opted_copied = file_store.get(
        copy_opted.json()["mapping"][parent_id]["new_id"], session_id=opted_child.id
    )
    assert opted_copied is not None
    assert opted_copied.bytes == len(large_png)
    assert opted_copied.content_type == "image/png"
    assert artifact_store.get(opted_copied.id) == large_png


@pytest.mark.asyncio
async def test_copy_from_opted_acp_parent_rolls_back_on_cancel_before_reading_gated_png(
    db_uri: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Canceling on the compression gate rolls back prior copies and never reads the PNG."""
    import asyncio

    from omnigent.server.routes.sessions import routes_resources

    class _SpyArtifactStore(LocalArtifactStore):
        def __init__(self, root: str) -> None:
            super().__init__(root)
            self.get_keys: list[str] = []
            self.put_keys: list[str] = []

        def get(self, key: str) -> bytes:
            self.get_keys.append(key)
            return super().get(key)

        def put(self, key: str, data: bytes) -> None:
            self.put_keys.append(key)
            super().put(key, data)

    class _HeldGate:
        def __init__(self) -> None:
            self.waiting = asyncio.Event()
            self.release = asyncio.Event()

        async def __aenter__(self) -> None:
            self.waiting.set()
            await self.release.wait()

        async def __aexit__(self, *args: object) -> None:
            return None

    artifact_store = _SpyArtifactStore(str(tmp_path / "artifacts"))
    conv_store = SqlAlchemyConversationStore(db_uri, artifact_store=artifact_store)
    agent_store = SqlAlchemyAgentStore(db_uri)
    file_store = SqlAlchemyFileStore(db_uri)
    agent_store.create(
        agent_id=_AGENT_ID,
        name="acp-copy-cancel-agent",
        bundle_location=f"{_AGENT_ID}/bundle",
    )

    opted_parent = conv_store.create_conversation(
        title="opted acp parent",
        agent_id=_AGENT_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/attach@1",)).to_dict(),
    )
    non_opted_child = conv_store.create_conversation(
        title="non-opted child",
        agent_id=_AGENT_ID,
        parent_conversation_id=opted_parent.id,
    )

    app = FastAPI()
    app.include_router(
        create_sessions_router(
            conversation_store=conv_store,
            agent_store=agent_store,
            file_store=file_store,
            artifact_store=artifact_store,
        ),
        prefix="/v1",
    )

    large_png = _make_large_compressible_png()
    assert image_needs_compression(len(large_png), "image/png")

    held_gate = _HeldGate()
    monkeypatch.setattr(routes_resources, "_get_image_compression_gate", lambda: held_gate)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        notes_up = await client.post(
            f"/v1/sessions/{opted_parent.id}/resources/files",
            files={"file": ("notes.txt", b"hello notes", "text/plain")},
        )
        assert notes_up.status_code == 201, notes_up.text
        notes_id = notes_up.json()["id"]

        png_up = await client.post(
            f"/v1/sessions/{opted_parent.id}/resources/files",
            files={"file": ("large.png", large_png, "image/png")},
        )
        assert png_up.status_code == 201, png_up.text
        png_id = png_up.json()["id"]

        artifact_store.get_keys.clear()
        artifact_store.put_keys.clear()

        copy_task = asyncio.create_task(
            client.post(
                f"/v1/sessions/{non_opted_child.id}/resources/files:copy",
                json={"source_session_id": opted_parent.id, "file_ids": [notes_id, png_id]},
            )
        )
        await asyncio.wait_for(held_gate.waiting.wait(), timeout=5.0)

        # notes.txt has been copied already, while large.png has NOT been read before the gate.
        assert notes_id in artifact_store.get_keys
        assert png_id not in artifact_store.get_keys
        mid_rows = file_store.list(session_id=non_opted_child.id, limit=10).data
        assert len(mid_rows) == 1
        copied_notes_id = mid_rows[0].id
        assert artifact_store.exists(copied_notes_id)

        copy_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await copy_task

    # Cancellation rolled back the earlier notes.txt row and blob, and never read large.png.
    assert file_store.list(session_id=non_opted_child.id, limit=10).data == []
    assert not artifact_store.exists(copied_notes_id)
    assert png_id not in artifact_store.get_keys
    assert file_store.get(notes_id, session_id=opted_parent.id) is not None
    assert file_store.get(png_id, session_id=opted_parent.id) is not None


def test_undelivered_failure_history_cleanup_and_store_mark_failed(
    acp_upload_env: tuple[Any, ...],
) -> None:
    from omnigent.entities import ErrorData, MessageData, NewConversationItem
    from omnigent.runner.app_support import (
        drop_undelivered_history_message,
        stamp_failed_persisted_item_id,
    )
    from omnigent.runner.session_history import build_session_history

    _client, conv_store, _file_store, _artifact_store, opted_id, _plain_id = acp_upload_env

    history: list[dict[str, Any]] = [
        {
            "type": "message",
            "role": "user",
            "id": "item_ok",
            "content": [{"type": "input_text", "text": "ok"}],
        },
        {
            "type": "message",
            "role": "user",
            "id": "item_bad",
            "content": [{"type": "input_text", "text": "bad"}],
        },
    ]
    # Delivered failures leave history intact; undelivered failures pop the matching user item.
    assert not drop_undelivered_history_message(
        {"code": "other"}, history, {"persisted_item_id": "item_bad"}
    )
    assert len(history) == 2
    assert drop_undelivered_history_message(
        {"code": ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED, "undelivered": True},
        history,
        {"persisted_item_id": "item_bad"},
    )
    assert [item["id"] for item in history] == ["item_ok"]

    # A supplied persisted_item_id that is missing MUST NOT fall back to content matching
    # and drop an earlier delivered user message that happens to share identical text.
    assert not drop_undelivered_history_message(
        {"code": ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED, "undelivered": True},
        history,
        {
            "persisted_item_id": "item_missing",
            "content": [{"type": "input_text", "text": "ok"}],
        },
    )
    assert [item["id"] for item in history] == ["item_ok"]

    # When no persisted_item_id is supplied, trailing content match still drops the item.
    history_no_id: list[dict[str, Any]] = [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "retry me"}],
        }
    ]
    assert drop_undelivered_history_message(
        {"code": ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED, "undelivered": True},
        history_no_id,
        {"content": [{"type": "input_text", "text": "retry me"}]},
    )
    assert history_no_id == []

    # Ordinary failed responses (undelivered absent or False) are returned byte-for-byte untouched.
    raw_ordinary = (
        b'event: response.failed\ndata: {"type":"response.failed","error":{"code":"boom"}}\n\n'
    )
    ordinary_absent: dict[str, Any] = {"type": "response.failed", "error": {"code": "boom"}}
    assert (
        stamp_failed_persisted_item_id(
            ordinary_absent, {"persisted_item_id": "item_bad"}, raw_ordinary
        )
        == raw_ordinary
    )
    assert "persisted_item_id" not in ordinary_absent

    raw_false = b"raw-false-frame"
    ordinary_false: dict[str, Any] = {
        "type": "response.failed",
        "response": {"error": {"code": "boom", "undelivered": False}},
    }
    assert (
        stamp_failed_persisted_item_id(
            ordinary_false, {"persisted_item_id": "item_bad"}, raw_false
        )
        == raw_false
    )
    assert "persisted_item_id" not in ordinary_false

    # Undelivered failures (top-level or nested under response.error) stamp persisted_item_id.
    failed_ev: dict[str, Any] = {"type": "response.failed", "error": {"undelivered": True}}
    encoded = stamp_failed_persisted_item_id(failed_ev, {"persisted_item_id": "item_bad"}, b"raw")
    assert failed_ev["persisted_item_id"] == "item_bad"
    assert b"item_bad" in encoded

    nested_failed_ev: dict[str, Any] = {
        "type": "response.failed",
        "response": {"error": {"code": "err", "undelivered": True}},
    }
    nested_encoded = stamp_failed_persisted_item_id(
        nested_failed_ev, {"persisted_item_id": "item_nested"}, b"raw"
    )
    assert nested_failed_ev["persisted_item_id"] == "item_nested"
    assert b"item_nested" in nested_encoded

    # Session history rebuild skips user messages marked status="failed".
    async def _noop_persist(_cid: str, _items: list[dict[str, Any]]) -> None:
        return None

    sh = build_session_history(
        _background_tasks=set(),
        _last_server_item_id={},
        _persist_cancellation_items=_noop_persist,
        _session_histories={},
        _session_spec_cache={},
        server_client=httpx.AsyncClient(),
    )
    rebuilt = sh.convert_raw_items_to_input(
        [
            {
                "type": "message",
                "role": "user",
                "id": "u1",
                "status": "failed",
                "content": [{"type": "input_text", "text": "skip"}],
            },
            {
                "type": "message",
                "role": "user",
                "id": "u2",
                "status": "completed",
                "content": [{"type": "input_text", "text": "keep"}],
            },
        ]
    )
    assert [item["id"] for item in rebuilt] == ["u2"]

    # Store mark_item_failed marks user messages failed and refuses assistant/error items.
    persisted = conv_store.append(
        opted_id,
        [
            NewConversationItem(
                type="message",
                response_id="resp_test",
                data=MessageData(role="user", content=[{"type": "input_text", "text": "u"}]),
            ),
            NewConversationItem(
                type="message",
                response_id="resp_test",
                data=MessageData(
                    role="assistant",
                    agent="assistant",
                    content=[{"type": "output_text", "text": "a"}],
                ),
            ),
            NewConversationItem(
                type="error",
                response_id="resp_test",
                data=ErrorData(source="execution", code="err", message="boom"),
            ),
        ],
    )
    user_item, assistant_item, error_item = persisted
    assert conv_store.mark_item_failed(opted_id, user_item.id) is True
    assert conv_store.get_item(opted_id, user_item.id).status == "failed"
    assert conv_store.mark_item_failed(opted_id, assistant_item.id) is False
    assert conv_store.mark_item_failed(opted_id, error_item.id) is False


@pytest.mark.asyncio
async def test_undelivered_flag_persisted_in_last_task_error_and_error_item(
    acp_upload_env: tuple[Any, ...],
) -> None:
    from omnigent.entities import ErrorData
    from omnigent.server.routes._sessions.helpers import (
        _error_item_from_sse,
        _last_task_error_from_labels,
        _persist_session_status_error_labels,
    )
    from omnigent.server.schemas import ErrorDetail

    _client, conv_store, _file_store, _artifact_store, opted_id, _plain_id = acp_upload_env

    await _persist_session_status_error_labels(
        opted_id,
        ErrorDetail(
            code=ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED,
            message="not supported",
            undelivered=True,
        ),
        conv_store,
    )
    conv = conv_store.get_conversation(opted_id)
    assert conv is not None
    projected = _last_task_error_from_labels(conv.labels)
    assert projected is not None
    assert projected["code"] == ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED
    assert projected["undelivered"] is True

    # Clearing error labels clears undelivered as well.
    await _persist_session_status_error_labels(opted_id, None, conv_store)
    conv_cleared = conv_store.get_conversation(opted_id)
    assert conv_cleared is not None
    assert _last_task_error_from_labels(conv_cleared.labels) is None

    # Error item built from response.failed preserves undelivered=True.
    err_item = _error_item_from_sse(
        {
            "type": "response.failed",
            "response": {
                "id": "resp_1",
                "error": {
                    "code": ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED,
                    "message": "not supported",
                    "undelivered": True,
                },
            },
        },
    )
    assert err_item is not None
    assert isinstance(err_item.data, ErrorData)
    assert err_item.data.undelivered is True


@pytest.mark.asyncio
async def test_config_only_acp_session_retains_legacy_content_resolution(
    db_uri: str,
    tmp_path: Path,
) -> None:
    """Config-only ACP sessions (no extensions) must not take the opted attachment path."""
    import json as _json

    from omnigent.server.acp_session_settings import is_opted_acp_session
    from omnigent.server.routes._sessions.orchestration import _forward_event_to_runner
    from omnigent.server.schemas import SessionEventInput

    artifact_store = LocalArtifactStore(str(tmp_path / "artifacts"))
    conv_store = SqlAlchemyConversationStore(db_uri, artifact_store=artifact_store)
    file_store = SqlAlchemyFileStore(db_uri)
    agent_store = SqlAlchemyAgentStore(db_uri)
    agent_store.create(
        agent_id=_AGENT_ID,
        name="acp-test-agent",
        bundle_location=f"{_AGENT_ID}/bundle",
    )

    config_only_conv = conv_store.create_conversation(
        title="config-only acp session",
        agent_id=_AGENT_ID,
        acp_session_settings=AcpSessionSettings(config_desired={"mode": "safe"}).to_dict(),
    )
    opted_conv = conv_store.create_conversation(
        title="opted acp session",
        agent_id=_AGENT_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/attach@1",)).to_dict(),
    )

    assert await is_opted_acp_session(conv_store, config_only_conv.id) is False
    assert await is_opted_acp_session(conv_store, opted_conv.id) is True

    app = FastAPI()
    app.include_router(
        create_sessions_router(
            conversation_store=conv_store,
            agent_store=agent_store,
            file_store=file_store,
            artifact_store=artifact_store,
        ),
        prefix="/v1",
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        cfg_up = await client.post(
            f"/v1/sessions/{config_only_conv.id}/resources/files",
            files={"file": ("settings.yaml", b"mode: safe\n", "text/yaml")},
        )
        assert cfg_up.status_code == 201, cfg_up.text
        cfg_file_id = cfg_up.json()["id"]

        opt_up = await client.post(
            f"/v1/sessions/{opted_conv.id}/resources/files",
            files={"file": ("settings.yaml", b"mode: safe\n", "text/yaml")},
        )
        assert opt_up.status_code == 201, opt_up.text
        opt_file_id = opt_up.json()["id"]

    forwarded_payloads: dict[str, dict[str, Any]] = {}

    def _runner_handler(request: httpx.Request) -> httpx.Response:
        forwarded_payloads[request.url.path] = _json.loads(request.content.decode())
        return httpx.Response(202, json={"status": "accepted"})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_runner_handler),
        base_url="http://runner",
    ) as runner_client:
        await _forward_event_to_runner(
            config_only_conv.id,
            config_only_conv,
            SessionEventInput(
                type="message",
                data={
                    "role": "user",
                    "content": [{"type": "input_file", "file_id": cfg_file_id}],
                },
            ),
            conv_store,
            runner_client,
            file_store=file_store,
            artifact_store=artifact_store,
        )
        await _forward_event_to_runner(
            opted_conv.id,
            opted_conv,
            SessionEventInput(
                type="message",
                data={
                    "role": "user",
                    "content": [{"type": "input_file", "file_id": opt_file_id}],
                },
            ),
            conv_store,
            runner_client,
            file_store=file_store,
            artifact_store=artifact_store,
        )

    cfg_forwarded = forwarded_payloads[f"/v1/sessions/{config_only_conv.id}/events"]["content"][0]
    assert ACP_SOURCE_FILE_ID_KEY not in cfg_forwarded
    assert cfg_forwarded["file_data"].startswith("data:text/plain;base64,")

    opt_forwarded = forwarded_payloads[f"/v1/sessions/{opted_conv.id}/events"]["content"][0]
    assert opt_forwarded[ACP_SOURCE_FILE_ID_KEY] == opt_file_id
    assert opt_forwarded["file_data"].startswith("data:text/yaml;base64,")
