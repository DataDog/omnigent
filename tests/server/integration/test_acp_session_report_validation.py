"""Authenticated server-boundary checks for standard ACP report writes."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from omnigent.db.db_models import current_workspace_id
from omnigent.inner.acp_standard_subagents import (
    acp_standard_child_key,
    acp_standard_report_source_id,
    acp_standard_tool_entity_id,
)
from omnigent.runner.identity import RUNNER_TUNNEL_TOKEN_HEADER, token_bound_runner_id
from omnigent.stores.artifact_store.local import LocalArtifactStore
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore
from tests.server.helpers import create_test_agent

_RUNNER_TOKEN = "standard-acp-report-runner-token"
_RUNNER_ID = token_bound_runner_id(_RUNNER_TOKEN)
_OWNER = "report-owner@example.test"
_ROOT_NATIVE = "native-root-route-test"
_NATIVE_EPOCH = "native-epoch-route-test"
_SERVER_IDENTITY = "server-route-test"
_AGENT_ID = "ag_0123456789abcdef0123456789abcdef"


def _report_event(root_id: str, *, cwd: str) -> dict[str, Any]:
    source_id = acp_standard_report_source_id(_SERVER_IDENTITY, root_id, _NATIVE_EPOCH, 1)
    return {
        "type": "external_acp_session_report",
        "data": {
            "sequence": 1,
            **_admitted_delivery(root_id),
            "native_epoch": _NATIVE_EPOCH,
            "ingress_sequence": 1,
            "source_id": source_id,
            "kind": "association.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": "stable-context-fingerprint",
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": "native-child-route-test",
            "parent_session_id": _ROOT_NATIVE,
            "operation": {
                "session_id": "native-child-route-test",
                "parent_session_id": _ROOT_NATIVE,
                "patch": {"title": "worker", "cwd": cwd},
            },
        },
    }


def _association_report_event(
    root_id: str,
    *,
    sequence: int,
    patch: dict[str, Any],
    target: str = "native-child-route-test",
    context_generation: str = "stable-context-fingerprint",
    delivery: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source_id = acp_standard_report_source_id(_SERVER_IDENTITY, root_id, _NATIVE_EPOCH, sequence)
    return {
        "type": "external_acp_session_report",
        "data": {
            "sequence": sequence,
            **(delivery if delivery is not None else _admitted_delivery(root_id)),
            "native_epoch": _NATIVE_EPOCH,
            "ingress_sequence": sequence,
            "source_id": source_id,
            "kind": "association.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": context_generation,
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": target,
            "parent_session_id": _ROOT_NATIVE,
            "operation": {
                "session_id": target,
                "parent_session_id": _ROOT_NATIVE,
                "patch": patch,
            },
        },
    }


def _observation_report_event(
    root_id: str,
    *,
    sequence: int,
    observation: dict[str, Any],
    target: str = "native-child-route-test",
    context_generation: str = "stable-context-fingerprint",
) -> dict[str, Any]:
    return {
        "type": "external_acp_session_report",
        "data": {
            "sequence": sequence,
            **_admitted_delivery(root_id),
            "native_epoch": _NATIVE_EPOCH,
            "ingress_sequence": sequence,
            "source_id": acp_standard_report_source_id(
                _SERVER_IDENTITY, root_id, _NATIVE_EPOCH, sequence
            ),
            "kind": "observation.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": context_generation,
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": target,
            "parent_session_id": _ROOT_NATIVE,
            "operation": {"observation": observation},
        },
    }


def _tool_report_event(
    root_id: str,
    *,
    sequence: int,
    operation: dict[str, Any],
    action_origin: dict[str, Any] | None = None,
    context_generation: str = "stable-context-fingerprint",
    native_epoch: str = _NATIVE_EPOCH,
    epoch_ordinal: int = 1,
    delivery: dict[str, Any] | None = None,
    kind: str = "tool.references",
) -> dict[str, Any]:
    """Build a root tool report using one journal position as its ingress position."""
    report_data: dict[str, Any] = {
        "sequence": sequence,
        **(delivery if delivery is not None else _admitted_delivery(root_id)),
        "epoch_ordinal": epoch_ordinal,
        "native_epoch": native_epoch,
        "ingress_sequence": sequence,
        "source_id": acp_standard_report_source_id(
            _SERVER_IDENTITY, root_id, native_epoch, sequence
        ),
        "kind": kind,
        "server_identity": _SERVER_IDENTITY,
        "root_conversation_id": root_id,
        "context_generation": context_generation,
        "root_native_session_id": _ROOT_NATIVE,
        "target_session_id": _ROOT_NATIVE,
        "parent_session_id": None,
        "operation": operation,
    }
    if action_origin is not None:
        report_data["_omnigent_action_origin"] = action_origin
    return {"type": "external_acp_session_report", "data": report_data}


_DELIVERY_BY_ROOT: dict[str, dict[str, Any]] = {}


def _configured_conversation_store(db_uri: str, tmp_path: Path) -> SqlAlchemyConversationStore:
    """Use the same isolated artifact namespace as the app fixture."""
    return SqlAlchemyConversationStore(
        db_uri,
        artifact_store=LocalArtifactStore(str(tmp_path / "artifacts")),
    )


def _server_connection_id(label: str) -> str:
    """Return a stable UUID16 value for generated server connection identity."""
    return hashlib.sha256(label.encode()).hexdigest()[:32]


def _admit_report_source(
    conversation_store: SqlAlchemyConversationStore,
    root_id: str,
    *,
    runner_id: str = _RUNNER_ID,
    principal: str = _OWNER,
    native_epoch: str = _NATIVE_EPOCH,
    server_connection_id: str | None = None,
) -> dict[str, Any]:
    connection_id = server_connection_id or _server_connection_id(
        f"route-test-connection:{root_id}"
    )
    attempt_id = conversation_store.prepare_acp_report_connection_attempt(
        root_id, runner_id, principal, connection_id
    )
    context = SimpleNamespace(
        runner_id=runner_id,
        owner=principal,
        server_connection_id=connection_id,
        superseded=False,
    )
    conversation_store.admit_acp_report_connection(attempt_id, context)
    journal_id = hashlib.sha256(root_id.encode()).hexdigest()[:32]
    conversation_store.admit_acp_report_owner(root_id, attempt_id, 1, journal_id)
    conversation_store.activate_acp_report_epoch(
        root_id, attempt_id, 1, journal_id, native_epoch, 1
    )
    delivery = {
        "connection_admission_id": attempt_id,
        "runtime_incarnation": 1,
        "journal_id": journal_id,
        "epoch_ordinal": 1,
    }
    _DELIVERY_BY_ROOT[root_id] = delivery
    return delivery


def _admitted_delivery(root_id: str) -> dict[str, Any]:
    return _DELIVERY_BY_ROOT[root_id]


def _persist_private_association(
    conversation_store: SqlAlchemyConversationStore,
    *,
    runner_id: str = _RUNNER_ID,
    action_origin_token: str = "private-origin-token-for-test",
) -> tuple[str, str, str]:
    """Create a durable child association carrying a private origin token."""
    root = conversation_store.create_conversation(agent_id=_AGENT_ID, runner_id=runner_id)
    child = conversation_store.create_conversation(
        kind="sub_agent",
        parent_conversation_id=root.id,
        agent_id=_AGENT_ID,
        runner_id=runner_id,
        title="worker:private-inventory-test",
    )
    native_epoch = "native-epoch-private-inventory"
    root_native_session_id = "native-root-private-inventory"
    target_session_id = "native-child-private-inventory"
    context_generation = "private-inventory-context"
    source_id = acp_standard_report_source_id("private-inventory-server", root.id, native_epoch, 1)
    child_key = acp_standard_child_key(root.id, native_epoch, target_session_id)
    conversation_store.set_labels(child.id, {"omnigent.acp.subagent_id": child_key})
    operation = {
        "session_id": target_session_id,
        "parent_session_id": root_native_session_id,
        "patch": {"title": "worker"},
    }
    payload_hash = hashlib.sha256(
        json.dumps(operation, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    delivery = _admit_report_source(
        conversation_store,
        root.id,
        runner_id=runner_id,
        principal=_OWNER,
        native_epoch=native_epoch,
    )
    conversation_store.apply_acp_session_report(
        root_conversation_id=root.id,
        **delivery,
        journal_sequence=1,
        native_epoch=native_epoch,
        ingress_sequence=1,
        source_id=source_id,
        payload_hash=payload_hash,
        context_generation=context_generation,
        root_native_session_id=root_native_session_id,
        target_session_id=target_session_id,
        parent_session_id=root_native_session_id,
        conversation_id=child.id,
        kind="association.patch",
        operation=operation,
        action_origin={
            "token": action_origin_token,
            "agent": "test-agent",
            "generation": "private-inventory-generation",
        },
    )
    return root.id, child.id, action_origin_token


async def test_invalid_first_association_does_not_mint_child_or_metadata(
    app, db_uri: str, tmp_path: Path
) -> None:
    """Rejected association content must fail before publishing a child row."""
    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    headers = {
        "X-Forwarded-Email": _OWNER,
        RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN,
    }

    valid_root = conversation_store.create_conversation(agent_id=_AGENT_ID, runner_id=_RUNNER_ID)
    _admit_report_source(conversation_store, valid_root.id)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        valid_response = await client.post(
            f"/v1/sessions/{valid_root.id}/events",
            headers=headers,
            json=_report_event(valid_root.id, cwd="/workspace/child"),
        )
    assert valid_response.status_code == 202, valid_response.text
    assert conversation_store.list_child_conversation_ids_page(valid_root.id)
    assert (
        conversation_store.get_acp_session_association(
            valid_root.id, _NATIVE_EPOCH, "native-child-route-test"
        )
        is not None
    )

    invalid_root = conversation_store.create_conversation(agent_id=_AGENT_ID, runner_id=_RUNNER_ID)
    _admit_report_source(conversation_store, invalid_root.id)
    children_before = conversation_store.list_child_conversation_ids_page(invalid_root.id)
    root_items_before = conversation_store.list_items(invalid_root.id).data

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        invalid_response = await client.post(
            f"/v1/sessions/{invalid_root.id}/events",
            headers=headers,
            json=_report_event(invalid_root.id, cwd="relative/path"),
        )

    assert invalid_response.status_code == 400, invalid_response.text
    assert "standard ACP association cwd" in invalid_response.json()["error"]["message"]
    assert conversation_store.list_child_conversation_ids_page(invalid_root.id) == children_before
    assert conversation_store.list_items(invalid_root.id).data == root_items_before
    assert (
        conversation_store.get_acp_session_association(
            invalid_root.id, _NATIVE_EPOCH, "native-child-route-test"
        )
        is None
    )


async def test_ordinary_http_cannot_admit_a_prepared_report_connection(
    app, db_uri: str, tmp_path: Path
) -> None:
    """Only the captured runner tunnel may consume a source-admission ticket."""
    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    root = conversation_store.create_conversation(agent_id=_AGENT_ID, runner_id=_RUNNER_ID)
    attempt_a = conversation_store.prepare_acp_report_connection_attempt(
        root.id, _RUNNER_ID, _OWNER, _server_connection_id("http-attempt-a")
    )
    attempt_b = conversation_store.prepare_acp_report_connection_attempt(
        root.id, _RUNNER_ID, _OWNER, _server_connection_id("http-attempt-b")
    )
    headers = {
        "X-Forwarded-Email": _OWNER,
        RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN,
    }

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            f"/v1/sessions/{root.id}/events",
            headers=headers,
            json={
                "type": "external_acp_report_connection_admit",
                "data": {"attempt_id": attempt_a},
            },
        )

    assert response.status_code != 202, response.text
    winner = conversation_store.admit_acp_report_connection(
        attempt_b,
        SimpleNamespace(
            runner_id=_RUNNER_ID,
            owner=_OWNER,
            server_connection_id=_server_connection_id("http-attempt-b"),
            superseded=False,
        ),
    )
    assert winner["current"] is True
    with pytest.raises(ValueError, match="predecessor revision changed"):
        conversation_store.admit_acp_report_connection(
            attempt_a,
            SimpleNamespace(
                runner_id=_RUNNER_ID,
                owner=_OWNER,
                server_connection_id=_server_connection_id("http-attempt-a"),
                superseded=False,
            ),
        )


async def test_report_body_cannot_introduce_an_unadmitted_journal(
    app, db_uri: str, tmp_path: Path
) -> None:
    """Caller-supplied delivery metadata cannot establish report-source authority."""
    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    root = conversation_store.create_conversation(agent_id=_AGENT_ID, runner_id=_RUNNER_ID)
    _DELIVERY_BY_ROOT[root.id] = {
        "connection_admission_id": "f" * 32,
        "runtime_incarnation": 1,
        "journal_id": "e" * 32,
        "epoch_ordinal": 1,
    }
    headers = {
        "X-Forwarded-Email": _OWNER,
        RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN,
    }

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            f"/v1/sessions/{root.id}/events",
            headers=headers,
            json=_association_report_event(root.id, sequence=1, patch={"title": "unadmitted"}),
        )

    assert response.status_code == 409, response.text
    assert conversation_store.list_child_conversation_ids_page(root.id) == []
    assert (
        conversation_store.get_acp_session_association(
            root.id, _NATIVE_EPOCH, "native-child-route-test"
        )
        is None
    )


async def test_root_tool_references_replay_after_origin_release_only_with_exact_anchor(
    auth_app, auth_client: httpx.AsyncClient, db_uri: str, tmp_path: Path
) -> None:
    """An accepted root call anchor authorizes later explicit reference updates."""
    from omnigent.runtime.agent_cache import AgentCache
    from omnigent.session_action_origin import (
        effective_policy_scope_digest,
        effective_spec_digest,
        operator_environment_digest,
    )

    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    agent_data = await create_test_agent(
        auth_client,
        executor={"type": "omnigent", "config": {"harness": "acp:gemini"}},
        user=_OWNER,
    )
    root = conversation_store.get_conversation(agent_data["_session_id"])
    assert root is not None
    agent_id = agent_data["id"]
    assert conversation_store.set_runner_id(root.id, _RUNNER_ID)
    _admit_report_source(conversation_store, root.id)
    action_token = "a" * 32
    action_generation = "root-tool-origin-generation"
    call_id = "root-call-after-origin-release"
    original_response_id = "original-root-response"
    stored_agent = auth_app.state.agent_store.get(agent_id)
    assert stored_agent is not None
    origin_spec = (
        AgentCache(
            LocalArtifactStore(str(tmp_path / "artifacts")),
            tmp_path / "action-origin-cache",
        )
        .load(agent_id, stored_agent.bundle_location)
        .spec
    )
    action_origin = {
        "token": action_token,
        "agent": "test-agent",
        "generation": action_generation,
    }
    conversation_store.register_session_action_origin(
        root.id,
        action_token,
        {
            "session_id": root.id,
            "workspace_id": current_workspace_id(),
            "runner_id": _RUNNER_ID,
            "turn_id": "root-tool-reference-turn",
            "agent_id": agent_id,
            "bundle_location": stored_agent.bundle_location,
            "agent_provenance": "tenant",
            "operator_authored": False,
            "operator_environment_digest": operator_environment_digest(
                origin_spec, operator_authored=False
            ),
            "policy_scope_digest": effective_policy_scope_digest(origin_spec),
            "mcp_selection_snapshot": {},
            "effective_spec_digest": effective_spec_digest(origin_spec),
            "actor": _OWNER,
        },
    )
    headers = {
        "X-Forwarded-Email": _OWNER,
        RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN,
    }
    bind_response = await auth_client.post(
        f"/v1/sessions/{root.id}/action-origins/{action_token}/bind",
        headers=headers,
        json={"generation": action_generation},
    )
    assert bind_response.status_code == 200, bind_response.text
    context_generation = bind_response.json()["context_generation"]
    assert isinstance(context_generation, str) and context_generation
    call_entity_id = acp_standard_tool_entity_id(call_id)
    anchor = _tool_report_event(
        root.id,
        sequence=1,
        context_generation=context_generation,
        operation={
            "entity_id": call_entity_id,
            "call_id": call_id,
            "response_id": original_response_id,
        },
        action_origin=action_origin,
    )
    entity_upsert = _tool_report_event(
        root.id,
        sequence=2,
        context_generation=context_generation,
        kind="entity.upsert",
        operation={
            "entity_type": "item",
            "entity_id": call_entity_id,
            "call_id": call_id,
            "value": {
                "item_type": "function_call",
                "response_id": original_response_id,
                "item_data": {
                    "agent": "test-agent",
                    "call_id": call_id,
                    "name": "worker",
                    "arguments": "{}",
                },
            },
        },
    )
    references_update = _tool_report_event(
        root.id,
        sequence=3,
        context_generation=context_generation,
        operation={
            "entity_id": call_entity_id,
            "call_id": call_id,
            "references": ["native-child-reference"],
        },
    )
    matching_provenance_update = _tool_report_event(
        root.id,
        sequence=4,
        context_generation=context_generation,
        operation={
            "entity_id": call_entity_id,
            "call_id": call_id,
            "references": ["native-child-reference"],
        },
        action_origin=action_origin,
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=auth_app), base_url="http://test"
    ) as client:
        anchored = await client.post(
            f"/v1/sessions/{root.id}/events", headers=headers, json=anchor
        )
        assert anchored.status_code == 202, anchored.text
        settled = await auth_client.post(
            f"/v1/sessions/{root.id}/action-origins/{action_token}/settle",
            headers=headers,
            json={"generation": action_generation},
        )
        assert settled.status_code == 200, settled.text

        upserted = await client.post(
            f"/v1/sessions/{root.id}/events", headers=headers, json=entity_upsert
        )
        assert upserted.status_code == 202, upserted.text
        updated = await client.post(
            f"/v1/sessions/{root.id}/events", headers=headers, json=references_update
        )
        assert updated.status_code == 202, updated.text

        matching_provenance = await client.post(
            f"/v1/sessions/{root.id}/events",
            headers=headers,
            json=matching_provenance_update,
        )
        assert matching_provenance.status_code == 202, matching_provenance.text

        wrong_provenance = _tool_report_event(
            root.id,
            sequence=5,
            context_generation=context_generation,
            operation={
                "entity_id": call_entity_id,
                "call_id": call_id,
                "references": [],
            },
            action_origin={**action_origin, "token": "b" * 32},
        )
        rejected = await client.post(
            f"/v1/sessions/{root.id}/events",
            headers=headers,
            json=wrong_provenance,
        )
        assert rejected.status_code == 409, rejected.text

        after_rejection = conversation_store.list_items(root.id).data
        persisted_call = next(
            item for item in after_rejection if getattr(item.data, "call_id", None) == call_id
        )
        assert persisted_call.response_id == original_response_id
        assert [
            reference.native_session_id
            for reference in persisted_call.data.acp_session_references or []
        ] == ["native-child-reference"]

        wrong_context = _tool_report_event(
            root.id,
            sequence=5,
            context_generation=f"different-{context_generation}",
            operation={
                "entity_id": call_entity_id,
                "call_id": call_id,
                "references": ["native-child-reference"],
            },
        )
        context_rejected = await client.post(
            f"/v1/sessions/{root.id}/events", headers=headers, json=wrong_context
        )
        assert context_rejected.status_code == 409, context_rejected.text

        cleared = _tool_report_event(
            root.id,
            sequence=5,
            context_generation=context_generation,
            operation={
                "entity_id": call_entity_id,
                "call_id": call_id,
                "references": [],
            },
        )
        cleared_response = await client.post(
            f"/v1/sessions/{root.id}/events", headers=headers, json=cleared
        )
        assert cleared_response.status_code == 202, cleared_response.text
        after_clear = conversation_store.list_items(root.id).data
        cleared_call = next(
            item for item in after_clear if getattr(item.data, "call_id", None) == call_id
        )
        assert cleared_call.data.acp_session_references == []

        missing_live_anchor = _tool_report_event(
            root.id,
            sequence=6,
            context_generation=context_generation,
            action_origin=action_origin,
            operation={
                "entity_id": acp_standard_tool_entity_id("unanchored-call"),
                "call_id": "unanchored-call",
                "response_id": "unanchored-response",
            },
        )
        anchor_rejected = await client.post(
            f"/v1/sessions/{root.id}/events",
            headers=headers,
            json=missing_live_anchor,
        )
        assert anchor_rejected.status_code == 403, anchor_rejected.text

        # Unknown/forged origin token on association.patch still fails closed (403).
        forged_association = await client.post(
            f"/v1/sessions/{root.id}/events",
            headers=headers,
            json={
                **_association_report_event(
                    root.id,
                    sequence=6,
                    patch={"title": "worker"},
                    context_generation=context_generation,
                ),
                "data": {
                    **_association_report_event(
                        root.id,
                        sequence=6,
                        patch={"title": "worker"},
                        context_generation=context_generation,
                    )["data"],
                    "_omnigent_action_origin": {**action_origin, "token": "f" * 32},
                },
            },
        )
        assert forged_association.status_code == 403, forged_association.text

        # Settled bound origin replays association.patch with origin_bound=False (no privileges).
        association_replayed = await client.post(
            f"/v1/sessions/{root.id}/events",
            headers=headers,
            json={
                **_association_report_event(
                    root.id,
                    sequence=6,
                    patch={"title": "worker"},
                    context_generation=context_generation,
                ),
                "data": {
                    **_association_report_event(
                        root.id,
                        sequence=6,
                        patch={"title": "worker"},
                        context_generation=context_generation,
                    )["data"],
                    "_omnigent_action_origin": action_origin,
                },
            },
        )
        assert association_replayed.status_code == 202, association_replayed.text
        assert association_replayed.json().get("origin_bound") is False


@pytest.mark.parametrize(
    ("second_title", "expected_statuses"),
    [
        ("worker", (202, 202)),
        ("competing worker", (202, 409)),
    ],
)
async def test_concurrent_association_ingress_has_one_child_and_activity(
    app,
    db_uri: str,
    tmp_path: Path,
    monkeypatch,
    second_title: str,
    expected_statuses: tuple[int, ...],
) -> None:
    """Same-content retries or conflicting ingress cannot duplicate child side effects."""
    from omnigent.server.routes._sessions import helpers
    from omnigent.server.routes.sessions import routes_events

    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    headers = {
        "X-Forwarded-Email": _OWNER,
        RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN,
    }
    root = conversation_store.create_conversation(agent_id=_AGENT_ID, runner_id=_RUNNER_ID)
    _admit_report_source(conversation_store, root.id)
    first_report = _association_report_event(
        root.id,
        sequence=1,
        patch={"title": "worker", "state": {"state": "running"}},
    )
    second_target = (
        "native-child-route-test"
        if second_title == "worker"
        else "native-competing-child-route-test"
    )
    second_report = _association_report_event(
        root.id,
        sequence=1,
        patch={"title": second_title, "state": {"state": "running"}},
        target=second_target,
    )

    original_reserve = SqlAlchemyConversationStore.reserve_acp_session_report
    reservation_lock = threading.Lock()
    reservation_count = 0
    first_at_reservation = threading.Event()
    second_at_reservation = threading.Event()
    release_first_reservation = threading.Event()

    def synchronized_reserve(store, *args, **kwargs):
        nonlocal reservation_count
        if kwargs.get("root_conversation_id") == root.id:
            with reservation_lock:
                reservation_count += 1
                current_reservation = reservation_count
            if current_reservation == 1:
                first_at_reservation.set()
                if not release_first_reservation.wait(timeout=5):
                    raise TimeoutError("concurrent reservation was not released")
            elif current_reservation == 2:
                second_at_reservation.set()
        return original_reserve(store, *args, **kwargs)

    monkeypatch.setattr(
        SqlAlchemyConversationStore,
        "reserve_acp_session_report",
        synchronized_reserve,
    )

    created_children: list[str] = []
    original_publish_created = helpers._publish_session_created

    async def record_session_created(parent_id, child_id, agent_id, store, **kwargs):
        created_children.append(child_id)
        await original_publish_created(parent_id, child_id, agent_id, store, **kwargs)

    monkeypatch.setattr(helpers, "_publish_session_created", record_session_created)

    published_statuses: list[tuple[str, str]] = []
    original_publish_status = routes_events._publish_status

    def record_status(session_id: str, status: str, *args, **kwargs):
        published_statuses.append((session_id, status))
        return original_publish_status(session_id, status, *args, **kwargs)

    monkeypatch.setattr(routes_events, "_publish_status", record_status)

    transport = httpx.ASGITransport(app=app)
    async with (
        httpx.AsyncClient(transport=transport, base_url="http://test") as first_client,
        httpx.AsyncClient(transport=transport, base_url="http://test") as second_client,
    ):
        first_request = asyncio.create_task(
            first_client.post(f"/v1/sessions/{root.id}/events", headers=headers, json=first_report)
        )
        assert await asyncio.to_thread(first_at_reservation.wait, 5)

        second_request = asyncio.create_task(
            second_client.post(
                f"/v1/sessions/{root.id}/events", headers=headers, json=second_report
            )
        )
        second_reservation_wait = asyncio.create_task(
            asyncio.to_thread(second_at_reservation.wait, 5)
        )
        done, _pending = await asyncio.wait(
            {second_request, second_reservation_wait},
            timeout=5,
            return_when=asyncio.FIRST_COMPLETED,
        )
        assert done, "second request neither reserved nor returned a pre-mint conflict"
        second_reached_reservation = second_at_reservation.is_set()
        release_first_reservation.set()
        second_at_reservation.set()
        first_response, second_response = await asyncio.gather(first_request, second_request)

    responses = [
        (first_report, first_response),
        (second_report, second_response),
    ]
    assert sorted(response.status_code for _report, response in responses) == sorted(
        expected_statuses
    )
    if second_title == "worker":
        assert second_reached_reservation
        assert all(response.status_code == 202 for _report, response in responses)
    accepted = [
        (accepted_report, response)
        for accepted_report, response in responses
        if response.status_code == 202
    ]
    child_ids = {response.json()["child_session_id"] for _report, response in accepted}
    assert len(child_ids) == 1
    child_id = next(iter(child_ids))
    accepted_titles = {
        report_data["data"]["operation"]["patch"]["title"] for report_data, _response in accepted
    }
    accepted_targets = {
        report_data["data"]["target_session_id"] for report_data, _response in accepted
    }
    assert len(accepted_titles) == 1
    assert len(accepted_targets) == 1
    children = conversation_store.list_child_conversation_ids_page(root.id)
    assert [item[0] for item in children] == [child_id]
    assert created_children == [child_id]
    assert published_statuses == [(child_id, "running")]
    persisted_child = conversation_store.get_conversation(child_id)
    assert persisted_child is not None
    assert any(persisted_child.title.startswith(f"{title}:") for title in accepted_titles)
    accepted_target = next(iter(accepted_targets))
    association = conversation_store.get_acp_session_association(
        root.id, _NATIVE_EPOCH, accepted_target
    )
    assert association is not None
    assert association["conversation_id"] == child_id
    rejected_targets = {
        report_data["data"]["target_session_id"]
        for report_data, response in responses
        if response.status_code == 409
    }
    for rejected_target in rejected_targets:
        assert (
            conversation_store.get_acp_session_association(root.id, _NATIVE_EPOCH, rejected_target)
            is None
        )
        rejected_child_key = acp_standard_child_key(root.id, _NATIVE_EPOCH, rejected_target)
        assert (
            helpers._find_acp_subagent_child(conversation_store, root.id, rejected_child_key)
            is None
        )
    delegated_activity_child_ids = {
        item.data.resource_id
        for item in conversation_store.list_items(root.id).data
        if getattr(item.data, "event_type", None) == "session.subagent.delegated"
    }
    assert delegated_activity_child_ids == {child_id}


async def test_cancel_capability_is_observed_without_enabling_child_controls(
    app, db_uri: str, tmp_path: Path, monkeypatch
) -> None:
    """Capability snapshots survive association patches while mirrors stay read-only."""
    from omnigent.server.routes.sessions import routes_events

    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    headers = {
        "X-Forwarded-Email": _OWNER,
        RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN,
    }
    root = conversation_store.create_conversation(agent_id=_AGENT_ID, runner_id=_RUNNER_ID)
    _admit_report_source(conversation_store, root.id)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        first = await client.post(
            f"/v1/sessions/{root.id}/events",
            headers=headers,
            json=_association_report_event(
                root.id,
                sequence=1,
                patch={
                    "title": "worker",
                    "capabilities": {"cancel": {}},
                    "state": {"state": "running"},
                },
            ),
        )
        assert first.status_code == 202, first.text
        association = conversation_store.get_acp_session_association(
            root.id, _NATIVE_EPOCH, "native-child-route-test"
        )
        assert association is not None
        child_id = association["conversation_id"]
        assert association["association"]["capabilities"] == {"cancel": {}}

        async def unexpected_effect(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("a read-only ACP mirror action reached runner work")

        with monkeypatch.context() as effects:
            for function_name in (
                "_get_runner_client",
                "_dispatch_session_event_to_runner",
                "_launch_runner_on_host",
                "ensure_runner_connected",
                "_retry_session_single_flight",
                "_stop_session_via_runner",
            ):
                effects.setattr(routes_events, function_name, unexpected_effect)

            before_session = await client.get(
                f"/v1/sessions/{child_id}", headers={"X-Forwarded-Email": _OWNER}
            )
            before_items = await client.get(
                f"/v1/sessions/{child_id}/items", headers={"X-Forwarded-Email": _OWNER}
            )
            assert before_session.status_code == 200, before_session.text
            assert before_items.status_code == 200, before_items.text
            for payload in ({"type": "interrupt"}, {"type": "stop_session"}):
                refused = await client.post(
                    f"/v1/sessions/{child_id}/events",
                    headers={"X-Forwarded-Email": _OWNER},
                    json=payload,
                )
                assert refused.status_code == 409, refused.text
                assert "ACP sub-agent sessions mirror work" in refused.text

            stale = await client.post(
                f"/v1/sessions/{root.id}/events",
                headers=headers,
                json=_association_report_event(
                    root.id,
                    sequence=2,
                    context_generation="stale-context-fingerprint",
                    patch={"capabilities": None},
                ),
            )
            assert stale.status_code == 409, stale.text
            association = conversation_store.get_acp_session_association(
                root.id, _NATIVE_EPOCH, "native-child-route-test"
            )
            assert association is not None
            assert association["association"]["capabilities"] == {"cancel": {}}

        sparse = await client.post(
            f"/v1/sessions/{root.id}/events",
            headers=headers,
            json=_association_report_event(
                root.id, sequence=2, patch={"description": "still observed"}
            ),
        )
        assert sparse.status_code == 202, sparse.text
        association = conversation_store.get_acp_session_association(
            root.id, _NATIVE_EPOCH, "native-child-route-test"
        )
        assert association is not None
        assert association["association"]["capabilities"] == {"cancel": {}}

        cleared = await client.post(
            f"/v1/sessions/{root.id}/events",
            headers=headers,
            json=_association_report_event(root.id, sequence=3, patch={"capabilities": None}),
        )
        assert cleared.status_code == 202, cleared.text
        association = conversation_store.get_acp_session_association(
            root.id, _NATIVE_EPOCH, "native-child-route-test"
        )
        assert association is not None
        assert association["association"]["capabilities"] is None

        removed = await client.post(
            f"/v1/sessions/{root.id}/events",
            headers=headers,
            json=_association_report_event(root.id, sequence=4, patch={"capabilities": {}}),
        )
        assert removed.status_code == 202, removed.text
        association = conversation_store.get_acp_session_association(
            root.id, _NATIVE_EPOCH, "native-child-route-test"
        )
        assert association is not None
        assert association["association"]["capabilities"] == {}

        after_session = await client.get(
            f"/v1/sessions/{child_id}", headers={"X-Forwarded-Email": _OWNER}
        )
        after_items = await client.get(
            f"/v1/sessions/{child_id}/items", headers={"X-Forwarded-Email": _OWNER}
        )
        assert after_session.status_code == 200, after_session.text
        assert after_items.status_code == 200, after_items.text
        assert after_session.json()["status"] == before_session.json()["status"]
        assert after_items.json()["data"] == before_items.json()["data"]


async def test_child_session_route_recovers_historical_acp_state_after_epoch_reconnect(
    auth_client: httpx.AsyncClient,
    db_uri: str,
    tmp_path: Path,
) -> None:
    """Current idle observations stay raw and nonbusy; old sources lose eligibility."""
    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    agent = await create_test_agent(auth_client, user=_OWNER)
    root_id = agent["_session_id"]
    assert conversation_store.set_runner_id(root_id, _RUNNER_ID)
    delivery = _admit_report_source(
        conversation_store,
        root_id,
        native_epoch=_NATIVE_EPOCH,
    )
    headers = {
        "X-Forwarded-Email": _OWNER,
        RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN,
    }

    first = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json=_association_report_event(
            root_id,
            sequence=1,
            patch={"title": "worker", "state": {"state": "running"}},
        ),
    )
    assert first.status_code == 202, first.text
    child_id = first.json()["child_session_id"]

    current_roster = await auth_client.get(
        f"/v1/sessions/{root_id}/child_sessions",
        headers={"X-Forwarded-Email": _OWNER},
    )
    assert current_roster.status_code == 200, current_roster.text
    current_row = next(row for row in current_roster.json()["data"] if row["id"] == child_id)
    assert current_row["busy"] is True
    assert current_row["current_task_status"] == "in_progress"
    assert current_row["acp_session_observation"]["source_current"] is True
    assert current_row["acp_session_observation"]["state"] == {
        "present": True,
        "value": {"state": "running"},
    }

    from omnigent.server.routes.sessions import routes_events
    from tests.server.helpers import start_session_stream_collector

    child_updates = await start_session_stream_collector(root_id)
    try:
        idle_event = _observation_report_event(
            root_id,
            sequence=2,
            observation={
                "state": {
                    "present": True,
                    "value": {"state": "idle", "stopReason": "unknown native reason"},
                },
                "transport": {"state": "connected"},
            },
        )
        idle_response = await auth_client.post(
            f"/v1/sessions/{root_id}/events",
            headers=headers,
            json=idle_event,
        )
        assert idle_response.status_code == 202, idle_response.text

        live_idle_update = None
        while live_idle_update is None:
            event = await asyncio.wait_for(child_updates.queue.get(), timeout=5.0)
            child = event.get("child")
            observation = child.get("acp_session_observation") if isinstance(child, dict) else None
            if (
                event.get("type") == "session.child_session.updated"
                and event.get("child_session_id") == child_id
                and isinstance(observation, dict)
                and observation.get("state_ingress_sequence") == 2
            ):
                live_idle_update = child
        assert live_idle_update["busy"] is False
        assert live_idle_update["current_task_status"] is None
        assert live_idle_update["acp_session_observation"]["state"] == {
            "present": True,
            "value": {"state": "idle", "stopReason": "unknown native reason"},
        }
        assert live_idle_update["acp_session_observation"]["state_ingress_sequence"] == 2
        assert live_idle_update["acp_session_observation"]["transport"] == {"state": "connected"}

        idle_roster = await auth_client.get(
            f"/v1/sessions/{root_id}/child_sessions",
            headers={"X-Forwarded-Email": _OWNER},
        )
        idle_row = next(row for row in idle_roster.json()["data"] if row["id"] == child_id)
        assert idle_row["busy"] is False
        assert idle_row["current_task_status"] is None
        assert idle_row["acp_session_observation"]["source_current"] is True
        assert idle_row["acp_session_observation"] == live_idle_update["acp_session_observation"]

        # Unrecognized and null states and a disconnected idle report keep
        # the last relay cache value from becoming an observed lifecycle edge.
        routes_events._session_status_cache[child_id] = "waiting"
        for sequence, observation in (
            (3, {"state": {"present": True, "value": {"state": "unknown"}}}),
            (4, {"state": None}),
            (
                5,
                {
                    "state": {
                        "present": True,
                        "value": {"state": "idle", "stopReason": "unknown native reason"},
                    },
                    "transport": {"state": "disconnected"},
                },
            ),
        ):
            guarded = await auth_client.post(
                f"/v1/sessions/{root_id}/events",
                headers=headers,
                json=_observation_report_event(
                    root_id,
                    sequence=sequence,
                    observation=observation,
                ),
            )
            assert guarded.status_code == 202, guarded.text
            assert routes_events._session_status_cache[child_id] == "waiting"
            guarded_roster = await auth_client.get(
                f"/v1/sessions/{root_id}/child_sessions",
                headers={"X-Forwarded-Email": _OWNER},
            )
            guarded_row = next(
                row for row in guarded_roster.json()["data"] if row["id"] == child_id
            )
            assert guarded_row["busy"] is False
            assert guarded_row["current_task_status"] is None
            assert guarded_row["acp_session_observation"]["source_current"] is True
    finally:
        await child_updates.stop()
        routes_events._session_status_cache.pop(child_id, None)

    server_connection_id = _server_connection_id(f"reconnected:{root_id}")
    attempt_id = conversation_store.prepare_acp_report_connection_attempt(
        root_id,
        _RUNNER_ID,
        _OWNER,
        server_connection_id,
    )
    conversation_store.admit_acp_report_connection(
        attempt_id,
        SimpleNamespace(
            runner_id=_RUNNER_ID,
            owner=_OWNER,
            server_connection_id=server_connection_id,
            superseded=False,
        ),
    )
    conversation_store.admit_acp_report_owner(
        root_id,
        attempt_id,
        delivery["runtime_incarnation"],
        delivery["journal_id"],
    )
    conversation_store.activate_acp_report_epoch(
        root_id,
        attempt_id,
        delivery["runtime_incarnation"],
        delivery["journal_id"],
        "native-epoch-after-reconnect",
        2,
    )

    recovered_roster = await auth_client.get(
        f"/v1/sessions/{root_id}/child_sessions",
        headers={"X-Forwarded-Email": _OWNER},
    )
    assert recovered_roster.status_code == 200, recovered_roster.text
    recovered_row = next(row for row in recovered_roster.json()["data"] if row["id"] == child_id)
    assert recovered_row["busy"] is False
    assert recovered_row["current_task_status"] is None
    assert recovered_row["acp_session_observation"]["source_current"] is False
    assert recovered_row["acp_session_observation"]["state"] == {
        "present": True,
        "value": {"state": "idle", "stopReason": "unknown native reason"},
    }
    assert recovered_row["acp_session_observation"]["transport"] == {"state": "disconnected"}

    from omnigent.runtime import session_stream

    stream_task = asyncio.create_task(
        auth_client.get(
            f"/v1/sessions/{root_id}/stream",
            headers={"X-Forwarded-Email": _OWNER},
        )
    )
    try:
        for _ in range(200):
            session_stream.close(root_id)
            if stream_task.done():
                break
            await asyncio.sleep(0.01)
        stream_response = await asyncio.wait_for(stream_task, timeout=2.0)
        assert stream_response.status_code == 200, stream_response.text
    finally:
        if not stream_task.done():
            stream_task.cancel()
            await asyncio.gather(stream_task, return_exceptions=True)
        session_stream.close(root_id)

    snapshot_events = [
        json.loads(line[len("data: ") :])
        for line in stream_response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert any(
        event.get("type") == "session.child_sessions.invalidated" for event in snapshot_events
    )
    recovered_snapshot = next(
        event
        for event in snapshot_events
        if event.get("type") == "session.child_session.updated"
        and event.get("child_session_id") == child_id
    )
    assert recovered_snapshot["child"]["acp_session_observation"]["source_current"] is False
    assert recovered_snapshot["child"]["acp_session_observation"]["state"] == {
        "present": True,
        "value": {"state": "idle", "stopReason": "unknown native reason"},
    }
    assert recovered_snapshot["child"]["acp_session_observation"]["transport"] == {
        "state": "disconnected"
    }


@pytest.mark.asyncio
async def test_relaunched_runner_accepts_new_epoch_and_historical_tail_and_logs_403_context(
    auth_client: httpx.AsyncClient,
    db_uri: str,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Relaunched runner accepts E2 reports and E1 tail, and logs 403 mismatch context."""
    from omnigent.acp_extensions import encode_acp_state
    from omnigent.db.db_models import SqlConversationMetadata, current_workspace_id

    def _mark_opted(session_id: str, extensions: list[str]) -> None:
        with conversation_store._conv_session("test_mark_opted") as db_sess:
            row = db_sess.get(SqlConversationMetadata, (current_workspace_id(), session_id))
            assert row is not None
            row.session_state = encode_acp_state({"extensions": extensions})
            db_sess.commit()

    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    agent = await create_test_agent(auth_client, user=_OWNER)
    root_id = agent["_session_id"]
    _mark_opted(root_id, ["com.example/demo@1"])
    runner1_token = _RUNNER_TOKEN
    runner1_id = _RUNNER_ID
    runner2_token = "standard-acp-report-runner-token-relaunched"
    runner2_id = token_bound_runner_id(runner2_token)
    secret_token = "0123456789abcdef0123456789abcdef"

    # Runner 1 binds origin O1 via /action-origins/.../bind (cg1) and delivers E1 report.
    assert conversation_store.set_runner_id(root_id, runner1_id)
    delivery_r1 = _admit_report_source(
        conversation_store, root_id, runner_id=runner1_id, native_epoch="epoch-r1"
    )
    base_origin = {
        "session_id": root_id,
        "workspace_id": current_workspace_id(),
        "agent_id": agent["id"],
        "bundle_location": "/tmp/relaunch-bundle",
        "agent_provenance": "tenant",
        "operator_authored": False,
        "operator_environment_digest": "env-digest",
        "policy_scope_digest": "policy-digest",
        "mcp_selection_snapshot": {},
        "effective_spec_digest": "spec-digest",
        "actor": _OWNER,
    }
    conversation_store.register_session_action_origin(
        root_id, secret_token, {**base_origin, "runner_id": runner1_id, "turn_id": "turn-r1"}
    )
    bind1 = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{secret_token}/bind",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner1_token},
        json={"generation": "gen-r1"},
    )
    assert bind1.status_code == 200, bind1.text
    cg1 = bind1.json()["context_generation"]
    r1_obs = {
        "type": "external_acp_session_report",
        "data": {
            "sequence": 1,
            **delivery_r1,
            "native_epoch": "epoch-r1",
            "ingress_sequence": 1,
            "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, "epoch-r1", 1),
            "kind": "observation.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": cg1,
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": _ROOT_NATIVE,
            "parent_session_id": None,
            "operation": {
                "observation": {"state": {"present": True, "value": {"state": "running"}}}
            },
        },
    }
    res1 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner1_token},
        json=r1_obs,
    )
    assert res1.status_code == 202, res1.text

    # Runner 2 relaunches with new runner_id, same journal_id, and new bound origin O2 (cg2).
    conversation_store.replace_runner_id(root_id, runner2_id, expected_runner_id=runner1_id)
    conn_id_r2 = _server_connection_id(f"relaunch:{root_id}")
    attempt_r2 = conversation_store.prepare_acp_report_connection_attempt(
        root_id, runner2_id, _OWNER, conn_id_r2
    )
    conversation_store.admit_acp_report_connection(
        attempt_r2,
        SimpleNamespace(
            runner_id=runner2_id,
            owner=_OWNER,
            server_connection_id=conn_id_r2,
            superseded=False,
        ),
    )
    journal_id = delivery_r1["journal_id"]
    conversation_store.admit_acp_report_owner(root_id, attempt_r2, 2, journal_id)
    conversation_store.activate_acp_report_epoch(
        root_id, attempt_r2, 2, journal_id, "epoch-r1", 1, historical_only=True
    )
    conversation_store.activate_acp_report_epoch(root_id, attempt_r2, 2, journal_id, "epoch-r2", 2)
    token_r2 = "fedcba9876543210fedcba9876543210"
    conversation_store.register_session_action_origin(
        root_id, token_r2, {**base_origin, "runner_id": runner2_id, "turn_id": "turn-r2"}
    )
    bind2 = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{token_r2}/bind",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner2_token},
        json={"generation": "gen-r2"},
    )
    assert bind2.status_code == 200, bind2.text
    cg2 = bind2.json()["context_generation"]
    assert cg2 != cg1, "Runner relaunch must produce a distinct context_generation"

    # 1. Unacknowledged non-action-origin tail from established prior epoch E1 (cg1) succeeds.
    r1_tail = {
        "type": "external_acp_session_report",
        "data": {
            "sequence": 2,
            "connection_admission_id": attempt_r2,
            "runtime_incarnation": 2,
            "journal_id": journal_id,
            "epoch_ordinal": 1,
            "native_epoch": "epoch-r1",
            "ingress_sequence": 2,
            "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, "epoch-r1", 2),
            "kind": "observation.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": cg1,
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": _ROOT_NATIVE,
            "parent_session_id": None,
            "operation": {"observation": {"state": {"present": True, "value": {"state": "idle"}}}},
        },
    }
    res_tail = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner2_token},
        json=r1_tail,
    )
    assert res_tail.status_code == 202, res_tail.text

    # 2. New report on resumed session under E2 (ordinal=2, cg2) succeeds and advances observation.
    r2_obs = {
        "type": "external_acp_session_report",
        "data": {
            "sequence": 3,
            "connection_admission_id": attempt_r2,
            "runtime_incarnation": 2,
            "journal_id": journal_id,
            "epoch_ordinal": 2,
            "native_epoch": "epoch-r2",
            "ingress_sequence": 1,
            "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, "epoch-r2", 1),
            "kind": "observation.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": cg2,
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": _ROOT_NATIVE,
            "parent_session_id": None,
            "operation": {
                "observation": {"state": {"present": True, "value": {"state": "running"}}}
            },
        },
    }
    res2 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner2_token},
        json=r2_obs,
    )
    assert res2.status_code == 202, res2.text
    obs_after = conversation_store.get_acp_session_observation(root_id)
    assert obs_after is not None
    assert obs_after["state"] == {"present": True, "value": {"state": "running"}}

    # 3. Mismatched context_generation on E2 returns 403 and logs reason without secrets.
    bad_obs = {
        "type": "external_acp_session_report",
        "data": {
            "sequence": 4,
            "connection_admission_id": attempt_r2,
            "runtime_incarnation": 2,
            "journal_id": journal_id,
            "epoch_ordinal": 2,
            "native_epoch": "epoch-r2",
            "ingress_sequence": 2,
            "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, "epoch-r2", 2),
            "kind": "observation.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": "c" * 64,
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": _ROOT_NATIVE,
            "parent_session_id": None,
            "operation": {"observation": {"state": {"present": True, "value": {"state": "idle"}}}},
        },
    }
    origin_list_calls = 0
    original_list_origins = SqlAlchemyConversationStore.list_session_action_origins

    def _counting_list_origins(
        self: SqlAlchemyConversationStore, *args: Any, **kwargs: Any
    ) -> Any:
        nonlocal origin_list_calls
        origin_list_calls += 1
        return original_list_origins(self, *args, **kwargs)

    with (
        monkeypatch.context() as spy,
        caplog.at_level("WARNING", logger="omnigent.acp_extensions"),
    ):
        spy.setattr(
            SqlAlchemyConversationStore,
            "list_session_action_origins",
            _counting_list_origins,
        )
        res_bad = await auth_client.post(
            f"/v1/sessions/{root_id}/events",
            headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner2_token},
            json=bad_obs,
        )
    assert res_bad.status_code == 403, res_bad.text
    assert origin_list_calls == 1
    warn_msgs = [rec.getMessage() for rec in caplog.records if rec.levelname == "WARNING"]
    assert any(
        "unbound_context_generation" in m
        and root_id in m
        and "epoch-r2" in m
        and ("c" * 12) in m
        and cg2[:12] in m
        for m in warn_msgs
    ), warn_msgs
    assert all(
        secret_token not in m and token_r2 not in m and runner2_token not in m for m in warn_msgs
    )

    # 4. Action-origin mismatch branch returns 403 and logs action_origin reason without secrets.
    caplog.clear()
    bad_origin_report = {
        "type": "external_acp_session_report",
        "data": {
            "sequence": 4,
            "connection_admission_id": attempt_r2,
            "runtime_incarnation": 2,
            "journal_id": journal_id,
            "epoch_ordinal": 2,
            "native_epoch": "epoch-r2",
            "ingress_sequence": 2,
            "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, "epoch-r2", 2),
            "kind": "association.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": "d" * 64,
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": "child-bad-origin",
            "parent_session_id": _ROOT_NATIVE,
            "_omnigent_action_origin": {
                "token": token_r2,
                "agent": "worker",
                "generation": "gen-r2",
            },
            "operation": {
                "session_id": "child-bad-origin",
                "parent_session_id": _ROOT_NATIVE,
                "patch": {"title": "bad"},
            },
        },
    }
    with caplog.at_level("WARNING", logger="omnigent.acp_extensions"):
        res_bad_origin = await auth_client.post(
            f"/v1/sessions/{root_id}/events",
            headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner2_token},
            json=bad_origin_report,
        )
    assert res_bad_origin.status_code == 403, res_bad_origin.text
    origin_warns = [rec.getMessage() for rec in caplog.records if rec.levelname == "WARNING"]
    assert any(
        "403 action_origin" in m
        and root_id in m
        and ("d" * 12) in m
        and cg2[:12] in m
        and "action_origin_present=True" in m
        for m in origin_warns
    ), origin_warns
    assert all(
        secret_token not in m and token_r2 not in m and runner2_token not in m
        for m in origin_warns
    )

    # 5. Stale cg1 targeting current active epoch E2 (NOT superseded) returns 403,
    #    and a non-opted session never receives the historical-tail exemption.
    caplog.clear()
    stale_on_active_e2 = {
        "type": "external_acp_session_report",
        "data": {
            "sequence": 4,
            "connection_admission_id": attempt_r2,
            "runtime_incarnation": 2,
            "journal_id": journal_id,
            "epoch_ordinal": 2,
            "native_epoch": "epoch-r2",
            "ingress_sequence": 2,
            "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, "epoch-r2", 2),
            "kind": "observation.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": cg1,
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": _ROOT_NATIVE,
            "parent_session_id": None,
            "operation": {"observation": {"state": {"present": True, "value": {"state": "idle"}}}},
        },
    }
    res_stale_active = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner2_token},
        json=stale_on_active_e2,
    )
    assert res_stale_active.status_code == 403, res_stale_active.text

    non_opted = await create_test_agent(auth_client, user=_OWNER)
    non_opted_id = non_opted["_session_id"]
    assert conversation_store.set_runner_id(non_opted_id, runner1_id)
    non_opted_journal = "b" * 32
    conn_no_1 = _server_connection_id(f"non-opted-r1:{non_opted_id}")
    attempt_no_r1 = conversation_store.prepare_acp_report_connection_attempt(
        non_opted_id, runner1_id, _OWNER, conn_no_1
    )
    conversation_store.admit_acp_report_connection(
        attempt_no_r1,
        SimpleNamespace(
            runner_id=runner1_id,
            owner=_OWNER,
            server_connection_id=conn_no_1,
            superseded=False,
        ),
    )
    conversation_store.admit_acp_report_owner(non_opted_id, attempt_no_r1, 1, non_opted_journal)
    conversation_store.activate_acp_report_epoch(
        non_opted_id, attempt_no_r1, 1, non_opted_journal, "epoch-no-1", 1
    )
    no_origin = {
        **base_origin,
        "session_id": non_opted_id,
        "agent_id": non_opted["id"],
    }
    tok_no_1 = "e" * 32
    conversation_store.register_session_action_origin(
        non_opted_id, tok_no_1, {**no_origin, "runner_id": runner1_id, "turn_id": "turn-no-1"}
    )
    bind_no_1 = await auth_client.post(
        f"/v1/sessions/{non_opted_id}/action-origins/{tok_no_1}/bind",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner1_token},
        json={"generation": "gen-no-1"},
    )
    assert bind_no_1.status_code == 200, bind_no_1.text
    cg_no_1 = bind_no_1.json()["context_generation"]
    res_no_1 = await auth_client.post(
        f"/v1/sessions/{non_opted_id}/events",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner1_token},
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 1,
                "connection_admission_id": attempt_no_r1,
                "runtime_incarnation": 1,
                "journal_id": non_opted_journal,
                "epoch_ordinal": 1,
                "native_epoch": "epoch-no-1",
                "ingress_sequence": 1,
                "source_id": acp_standard_report_source_id(
                    _SERVER_IDENTITY, non_opted_id, "epoch-no-1", 1
                ),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": non_opted_id,
                "context_generation": cg_no_1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "running"}}}
                },
            },
        },
    )
    assert res_no_1.status_code == 202, res_no_1.text
    assert conversation_store.replace_runner_id(
        non_opted_id, runner2_id, expected_runner_id=runner1_id
    )
    conn_no_2 = _server_connection_id(f"non-opted-r2:{non_opted_id}")
    attempt_no_r2 = conversation_store.prepare_acp_report_connection_attempt(
        non_opted_id, runner2_id, _OWNER, conn_no_2
    )
    conversation_store.admit_acp_report_connection(
        attempt_no_r2,
        SimpleNamespace(
            runner_id=runner2_id,
            owner=_OWNER,
            server_connection_id=conn_no_2,
            superseded=False,
        ),
    )
    conversation_store.admit_acp_report_owner(non_opted_id, attempt_no_r2, 2, non_opted_journal)
    conversation_store.activate_acp_report_epoch(
        non_opted_id, attempt_no_r2, 2, non_opted_journal, "epoch-no-1", 1, historical_only=True
    )
    conversation_store.activate_acp_report_epoch(
        non_opted_id, attempt_no_r2, 2, non_opted_journal, "epoch-no-2", 2
    )
    tok_no_2 = "f" * 32
    conversation_store.register_session_action_origin(
        non_opted_id, tok_no_2, {**no_origin, "runner_id": runner2_id, "turn_id": "turn-no-2"}
    )
    bind_no_2 = await auth_client.post(
        f"/v1/sessions/{non_opted_id}/action-origins/{tok_no_2}/bind",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner2_token},
        json={"generation": "gen-no-2"},
    )
    assert bind_no_2.status_code == 200, bind_no_2.text
    res_no_tail = await auth_client.post(
        f"/v1/sessions/{non_opted_id}/events",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner2_token},
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 2,
                "connection_admission_id": attempt_no_r2,
                "runtime_incarnation": 2,
                "journal_id": non_opted_journal,
                "epoch_ordinal": 1,
                "native_epoch": "epoch-no-1",
                "ingress_sequence": 2,
                "source_id": acp_standard_report_source_id(
                    _SERVER_IDENTITY, non_opted_id, "epoch-no-1", 2
                ),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": non_opted_id,
                "context_generation": cg_no_1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "idle"}}}
                },
            },
        },
    )
    assert res_no_tail.status_code == 403, res_no_tail.text


@pytest.mark.asyncio
async def test_relaunched_runner_real_subscriber_drains_pending_tail_and_advances_opted_run_state(
    auth_client: httpx.AsyncClient,
    db_uri: str,
    tmp_path: Path,
) -> None:
    """Real AcpSessionReportSubscriber -> HTTP /events drains E1 pending tail and advances E2."""
    import asyncio
    import json

    from omnigent.acp_extensions import encode_acp_state
    from omnigent.db.db_models import SqlConversationMetadata, current_workspace_id
    from omnigent.inner.executor import SESSION_REPORT_FEATURES, SESSION_REPORT_PROTOCOL_VERSION
    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber
    from omnigent.runtime.harnesses.session_reports import SessionReport, SessionReportJournal

    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    agent = await create_test_agent(auth_client, user=_OWNER)
    root_id = agent["_session_id"]
    with conversation_store._conv_session("test_opt_in_e2e_sub") as db_sess:
        row = db_sess.get(SqlConversationMetadata, (current_workspace_id(), root_id))
        assert row is not None
        row.session_state = encode_acp_state({"extensions": ["com.example/demo@1"]})
        db_sess.commit()

    runner1_token = _RUNNER_TOKEN
    runner1_id = _RUNNER_ID
    runner2_token = "runner-token-relaunch-sub-2"
    runner2_id = token_bound_runner_id(runner2_token)

    journal_root = tmp_path / "relaunch-journal"
    journal = SessionReportJournal(
        root_id,
        server_identity=_SERVER_IDENTITY,
        subscriber_generation="sub-gen-1",
        root=journal_root,
    )
    journal.acquire_owner()
    features = list(SESSION_REPORT_FEATURES)

    def _make_harness_client(
        active_epoch: str | None,
        generation: str,
    ) -> httpx.AsyncClient:
        def _handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path.endswith("/reports/capabilities"):
                jid, ordinal = journal.identity_for_epoch(active_epoch)
                highest_seq, acked_seq = journal.snapshot(subscriber_generation=generation)
                return httpx.Response(
                    200,
                    json={
                        "protocol": "acp-session-reports",
                        "version": SESSION_REPORT_PROTOCOL_VERSION,
                        "subscriber_generation": generation,
                        "journal_id": jid,
                        "native_epoch": active_epoch,
                        "epoch_ordinal": ordinal,
                        "highest_sequence": highest_seq,
                        "acknowledged_sequence": acked_seq,
                        "source_status": {"state": "healthy"},
                        "features": features,
                    },
                )
            if path.endswith("/reports"):
                after = int(request.url.params.get("after", "0"))
                limit = int(request.url.params.get("limit", "100"))
                gen = request.url.params["subscriber_generation"]
                page = journal.get_after(after, subscriber_generation=gen, limit=limit)
                return httpx.Response(
                    200,
                    json={
                        "protocol": "acp-session-reports",
                        "version": SESSION_REPORT_PROTOCOL_VERSION,
                        "subscriber_generation": gen,
                        "features": features,
                        "records": [
                            {
                                "sequence": rec.sequence,
                                "journal_id": rec.journal_id,
                                "epoch_ordinal": rec.epoch_ordinal,
                                "native_epoch": rec.native_epoch,
                                "ingress_sequence": rec.ingress_sequence,
                                "source_id": rec.source_id,
                                "kind": rec.kind,
                                "data": dict(rec.data),
                            }
                            for rec in page.records
                        ],
                        "highest_sequence": page.highest_sequence,
                        "exposed_through": page.exposed_through,
                        "more": page.more,
                    },
                )
            if path.endswith("/reports/ack"):
                body = json.loads(request.content.decode("utf-8"))
                acked = journal.ack(
                    int(body["through_sequence"]),
                    subscriber_generation=str(body["subscriber_generation"]),
                )
                return httpx.Response(200, json={"acknowledged_sequence": acked})
            return httpx.Response(404)

        return httpx.AsyncClient(
            transport=httpx.MockTransport(_handler),
            base_url="http://harness.local",
        )

    def _make_server_client(token: str) -> httpx.AsyncClient:
        async def _dispatch(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path.endswith("/events"):
                payload = json.loads(request.content.decode("utf-8"))
                etype = payload.get("type")
                data = payload.get("data") or {}
                if etype == "external_acp_report_owner_admit":
                    conversation_store.admit_acp_report_owner(
                        root_id,
                        data["connection_admission_id"],
                        data["runtime_incarnation"],
                        data["journal_id"],
                    )
                    return httpx.Response(202, json={"accepted": True})
                if etype == "external_acp_report_epoch_activate":
                    conversation_store.activate_acp_report_epoch(
                        root_id,
                        data["connection_admission_id"],
                        data["runtime_incarnation"],
                        data["journal_id"],
                        data["native_epoch"],
                        data["epoch_ordinal"],
                        historical_only=(data.get("mode") == "historical"),
                    )
                    return httpx.Response(202, json={"accepted": True})
                return await auth_client.post(
                    request.url.path,
                    headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: token},
                    json=payload,
                )
            return await auth_client.request(
                request.method,
                str(request.url.raw_path, "ascii"),
                headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: token},
                content=request.content,
            )

        return httpx.AsyncClient(
            transport=httpx.MockTransport(_dispatch),
            base_url=str(auth_client.base_url),
        )

    async def _noop_activity(_sid: str, _busy: bool) -> None:
        return None

    async def _noop_lease(_sid: str, _ck: str, _active: bool) -> None:
        return None

    async def _noop_children(_sid: str) -> dict[str, dict[str, Any]]:
        return {}

    async def _lookup_associations(sid: str) -> list[dict[str, Any]]:
        return list(conversation_store.list_acp_session_associations(sid).data)

    async def _noop_recover(_sid: str, _ck: str, _child: str, _gen: str) -> None:
        return None

    async def _wait_acked(target_seq: int, generation: str) -> int:
        for _ in range(100):
            acked = journal.ack(0, subscriber_generation=generation)
            if acked >= target_seq:
                return acked
            await asyncio.sleep(0.02)
        return journal.ack(0, subscriber_generation=generation)

    base_origin = {
        "session_id": root_id,
        "workspace_id": current_workspace_id(),
        "agent_id": agent["id"],
        "bundle_location": "/tmp/relaunch-sub-bundle",
        "agent_provenance": "tenant",
        "operator_authored": False,
        "operator_environment_digest": "env-digest",
        "policy_scope_digest": "policy-digest",
        "mcp_selection_snapshot": {},
        "effective_spec_digest": "spec-digest",
        "actor": _OWNER,
    }

    # --- Runner 1: bind O1 (cg1), emit E1 observation, drain through real subscriber.
    assert conversation_store.set_runner_id(root_id, runner1_id)
    conn_id_r1 = _server_connection_id(f"relaunch-sub-r1:{root_id}")
    attempt_r1 = conversation_store.prepare_acp_report_connection_attempt(
        root_id, runner1_id, _OWNER, conn_id_r1
    )
    conversation_store.admit_acp_report_connection(
        attempt_r1,
        SimpleNamespace(
            runner_id=runner1_id,
            owner=_OWNER,
            server_connection_id=conn_id_r1,
            superseded=False,
        ),
    )
    tok_r1 = "1" * 32
    conversation_store.register_session_action_origin(
        root_id, tok_r1, {**base_origin, "runner_id": runner1_id, "turn_id": "turn-r1"}
    )
    bind_r1 = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{tok_r1}/bind",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner1_token},
        json={"generation": "gen-r1"},
    )
    assert bind_r1.status_code == 200, bind_r1.text
    cg1 = bind_r1.json()["context_generation"]

    epoch1 = "epoch-sub-r1"
    journal.begin_native_epoch(epoch1)
    journal.bind_native_session(epoch1, _ROOT_NATIVE)
    journal.append(
        SessionReport(
            native_epoch=epoch1,
            ingress_sequence=1,
            source_id=acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch1, 1),
            kind="observation.patch",
            data={
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {
                        "state": {"present": True, "value": {"state": "idle"}},
                        "extensions": {
                            "com.example/demo@1": {"seq": 1, "value": {"run_state": "phase_1"}}
                        },
                    }
                },
            },
        )
    )

    async with (
        _make_harness_client(epoch1, "sub-gen-1") as h_client_1,
        _make_server_client(runner1_token) as s_client_1,
    ):
        sub1 = AcpSessionReportSubscriber(
            parent_id=root_id,
            harness_client=h_client_1,
            server_client=s_client_1,
            generation="sub-gen-1",
            connection_admission_id=attempt_r1,
            runtime_incarnation=1,
            activity_callback=_noop_activity,
            lease_callback=_noop_lease,
            note_activity=lambda _sid: None,
            lookup_children=_noop_children,
            lookup_associations=_lookup_associations,
            recover_open_child=_noop_recover,
        )
        await sub1.start()
        assert await _wait_acked(1, "sub-gen-1") == 1
        await sub1.stop()

    obs_before = conversation_store.get_acp_session_observation(root_id)
    assert obs_before is not None
    assert obs_before["state"] == {"present": True, "value": {"state": "idle"}}
    assert obs_before.get("extensions", {}).get("com.example/demo@1") == {
        "seq": 1,
        "value": {"run_state": "phase_1"},
    }

    # Leave an unacknowledged E1 tail record pending in the surviving journal before R1 dies.
    journal.append(
        SessionReport(
            native_epoch=epoch1,
            ingress_sequence=2,
            source_id=acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch1, 2),
            kind="observation.patch",
            data={
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {
                        "state": {"present": True, "value": {"state": "idle", "stopReason": "end"}}
                    }
                },
            },
        )
    )

    # --- Runner 2 relaunch: new runner_id + new O2 (cg2 != cg1), roll to E2 on same journal.
    conversation_store.replace_runner_id(root_id, runner2_id, expected_runner_id=runner1_id)
    conn_id_r2 = _server_connection_id(f"relaunch-sub-r2:{root_id}")
    attempt_r2 = conversation_store.prepare_acp_report_connection_attempt(
        root_id, runner2_id, _OWNER, conn_id_r2
    )
    conversation_store.admit_acp_report_connection(
        attempt_r2,
        SimpleNamespace(
            runner_id=runner2_id,
            owner=_OWNER,
            server_connection_id=conn_id_r2,
            superseded=False,
        ),
    )
    tok_r2 = "2" * 32
    conversation_store.register_session_action_origin(
        root_id, tok_r2, {**base_origin, "runner_id": runner2_id, "turn_id": "turn-r2"}
    )
    bind_r2 = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{tok_r2}/bind",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner2_token},
        json={"generation": "gen-r2"},
    )
    assert bind_r2.status_code == 200, bind_r2.text
    cg2 = bind_r2.json()["context_generation"]
    assert cg2 != cg1

    journal = SessionReportJournal(
        root_id,
        server_identity=_SERVER_IDENTITY,
        subscriber_generation="sub-gen-2",
        root=journal_root,
    )
    journal.acquire_owner()
    epoch2 = "epoch-sub-r2"
    journal.begin_native_epoch(epoch2)
    journal.bind_native_session(epoch2, _ROOT_NATIVE)
    journal.append(
        SessionReport(
            native_epoch=epoch2,
            ingress_sequence=1,
            source_id=acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch2, 1),
            kind="observation.patch",
            data={
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg2,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {
                        "state": {"present": True, "value": {"state": "running"}},
                        "extensions": {
                            "com.example/demo@1": {
                                "seq": 2,
                                "value": {"run_state": "phase_2_resumed"},
                            }
                        },
                    }
                },
            },
        )
    )

    # Real Runner 2 subscriber drains unacknowledged E1 tail (seq=2) and E2 record (seq=3).
    async with (
        _make_harness_client(epoch2, "sub-gen-2") as h_client_2,
        _make_server_client(runner2_token) as s_client_2,
    ):
        sub2 = AcpSessionReportSubscriber(
            parent_id=root_id,
            harness_client=h_client_2,
            server_client=s_client_2,
            generation="sub-gen-2",
            connection_admission_id=attempt_r2,
            runtime_incarnation=2,
            activity_callback=_noop_activity,
            lease_callback=_noop_lease,
            note_activity=lambda _sid: None,
            lookup_children=_noop_children,
            lookup_associations=_lookup_associations,
            recover_open_child=_noop_recover,
        )
        await sub2.start()
        assert await _wait_acked(3, "sub-gen-2") == 3
        await sub2.stop()

    obs_after = conversation_store.get_acp_session_observation(root_id)
    assert obs_after is not None
    assert obs_after["source_current"] is True
    assert obs_after["state"] == {"present": True, "value": {"state": "running"}}
    assert obs_after.get("extensions", {}).get("com.example/demo@1") == {
        "seq": 2,
        "value": {"run_state": "phase_2_resumed"},
    }


@pytest.mark.asyncio
async def test_relaunched_runner_pre_e2_startup_replay_accepts_same_session_prior_cg(
    auth_client: httpx.AsyncClient,
    db_uri: str,
    tmp_path: Path,
) -> None:
    """Runner 2 startup replays unacked E1 (cg1) tail before E2 begins without 403 deadlock."""
    import asyncio
    import json

    from omnigent.acp_extensions import encode_acp_state
    from omnigent.db.db_models import SqlConversationMetadata, current_workspace_id
    from omnigent.inner.executor import SESSION_REPORT_FEATURES, SESSION_REPORT_PROTOCOL_VERSION
    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber
    from omnigent.runtime.harnesses.session_reports import SessionReport, SessionReportJournal

    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    agent = await create_test_agent(auth_client, user=_OWNER)
    root_id = agent["_session_id"]
    with conversation_store._conv_session("test_opt_in_pre_e2") as db_sess:
        row = db_sess.get(SqlConversationMetadata, (current_workspace_id(), root_id))
        assert row is not None
        row.session_state = encode_acp_state({"extensions": ["com.example/demo@1"]})
        db_sess.commit()

    runner1_token = _RUNNER_TOKEN
    runner1_id = _RUNNER_ID
    runner2_token = "runner-token-relaunch-pre-e2-2"
    runner2_id = token_bound_runner_id(runner2_token)

    journal_root = tmp_path / "pre-e2-journal"
    journal = SessionReportJournal(
        root_id,
        server_identity=_SERVER_IDENTITY,
        subscriber_generation="sub-gen-1",
        root=journal_root,
    )
    journal.acquire_owner()
    features = list(SESSION_REPORT_FEATURES)

    def _make_harness_client(
        active_epoch: str | None,
        generation: str,
    ) -> httpx.AsyncClient:
        def _handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path.endswith("/reports/capabilities"):
                jid, ordinal = journal.identity_for_epoch(active_epoch)
                highest_seq, acked_seq = journal.snapshot(subscriber_generation=generation)
                return httpx.Response(
                    200,
                    json={
                        "protocol": "acp-session-reports",
                        "version": SESSION_REPORT_PROTOCOL_VERSION,
                        "subscriber_generation": generation,
                        "journal_id": jid,
                        "native_epoch": active_epoch,
                        "epoch_ordinal": ordinal,
                        "highest_sequence": highest_seq,
                        "acknowledged_sequence": acked_seq,
                        "source_status": {"state": "healthy"},
                        "features": features,
                    },
                )
            if path.endswith("/reports"):
                after = int(request.url.params.get("after", "0"))
                limit = int(request.url.params.get("limit", "100"))
                gen = request.url.params["subscriber_generation"]
                page = journal.get_after(after, subscriber_generation=gen, limit=limit)
                return httpx.Response(
                    200,
                    json={
                        "protocol": "acp-session-reports",
                        "version": SESSION_REPORT_PROTOCOL_VERSION,
                        "subscriber_generation": gen,
                        "features": features,
                        "records": [
                            {
                                "sequence": rec.sequence,
                                "journal_id": rec.journal_id,
                                "epoch_ordinal": rec.epoch_ordinal,
                                "native_epoch": rec.native_epoch,
                                "ingress_sequence": rec.ingress_sequence,
                                "source_id": rec.source_id,
                                "kind": rec.kind,
                                "data": dict(rec.data),
                            }
                            for rec in page.records
                        ],
                        "highest_sequence": page.highest_sequence,
                        "exposed_through": page.exposed_through,
                        "more": page.more,
                    },
                )
            if path.endswith("/reports/ack"):
                body = json.loads(request.content.decode("utf-8"))
                acked = journal.ack(
                    int(body["through_sequence"]),
                    subscriber_generation=str(body["subscriber_generation"]),
                )
                return httpx.Response(200, json={"acknowledged_sequence": acked})
            return httpx.Response(404)

        return httpx.AsyncClient(
            transport=httpx.MockTransport(_handler),
            base_url="http://harness.local",
        )

    def _make_server_client(token: str) -> httpx.AsyncClient:
        async def _dispatch(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path.endswith("/events"):
                payload = json.loads(request.content.decode("utf-8"))
                etype = payload.get("type")
                data = payload.get("data") or {}
                if etype == "external_acp_report_owner_admit":
                    conversation_store.admit_acp_report_owner(
                        root_id,
                        data["connection_admission_id"],
                        data["runtime_incarnation"],
                        data["journal_id"],
                    )
                    return httpx.Response(202, json={"accepted": True})
                if etype == "external_acp_report_epoch_activate":
                    conversation_store.activate_acp_report_epoch(
                        root_id,
                        data["connection_admission_id"],
                        data["runtime_incarnation"],
                        data["journal_id"],
                        data["native_epoch"],
                        data["epoch_ordinal"],
                        historical_only=(data.get("mode") == "historical"),
                    )
                    return httpx.Response(202, json={"accepted": True})
                return await auth_client.post(
                    request.url.path,
                    headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: token},
                    json=payload,
                )
            return await auth_client.request(
                request.method,
                str(request.url.raw_path, "ascii"),
                headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: token},
                content=request.content,
            )

        return httpx.AsyncClient(
            transport=httpx.MockTransport(_dispatch),
            base_url=str(auth_client.base_url),
        )

    async def _noop_activity(_sid: str, _busy: bool) -> None:
        return None

    async def _noop_lease(_sid: str, _ck: str, _active: bool) -> None:
        return None

    async def _noop_children(_sid: str) -> dict[str, dict[str, Any]]:
        return {}

    async def _lookup_associations(sid: str) -> list[dict[str, Any]]:
        return list(conversation_store.list_acp_session_associations(sid).data)

    async def _noop_recover(_sid: str, _ck: str, _child: str, _gen: str) -> None:
        return None

    async def _wait_acked(target_seq: int, generation: str) -> int:
        for _ in range(100):
            acked = journal.ack(0, subscriber_generation=generation)
            if acked >= target_seq:
                return acked
            await asyncio.sleep(0.02)
        return journal.ack(0, subscriber_generation=generation)

    base_origin = {
        "session_id": root_id,
        "workspace_id": current_workspace_id(),
        "agent_id": agent["id"],
        "bundle_location": "/tmp/relaunch-pre-e2-bundle",
        "agent_provenance": "tenant",
        "operator_authored": False,
        "operator_environment_digest": "env-digest",
        "policy_scope_digest": "policy-digest",
        "mcp_selection_snapshot": {},
        "effective_spec_digest": "spec-digest",
        "actor": _OWNER,
    }

    # Runner 1 binds O1 (cg1) and delivers E1 seq=1 through the real subscriber.
    assert conversation_store.set_runner_id(root_id, runner1_id)
    conn_id_r1 = _server_connection_id(f"pre-e2-r1:{root_id}")
    attempt_r1 = conversation_store.prepare_acp_report_connection_attempt(
        root_id, runner1_id, _OWNER, conn_id_r1
    )
    conversation_store.admit_acp_report_connection(
        attempt_r1,
        SimpleNamespace(
            runner_id=runner1_id,
            owner=_OWNER,
            server_connection_id=conn_id_r1,
            superseded=False,
        ),
    )
    tok_r1 = "a" * 32
    conversation_store.register_session_action_origin(
        root_id, tok_r1, {**base_origin, "runner_id": runner1_id, "turn_id": "turn-r1"}
    )
    bind_r1 = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{tok_r1}/bind",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner1_token},
        json={"generation": "gen-r1"},
    )
    assert bind_r1.status_code == 200, bind_r1.text
    cg1 = bind_r1.json()["context_generation"]

    epoch1 = "epoch-pre-e2-r1"
    journal.begin_native_epoch(epoch1)
    journal.bind_native_session(epoch1, _ROOT_NATIVE)
    journal.append(
        SessionReport(
            native_epoch=epoch1,
            ingress_sequence=1,
            source_id=acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch1, 1),
            kind="observation.patch",
            data={
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {
                        "state": {"present": True, "value": {"state": "running"}},
                    }
                },
            },
        )
    )

    async with (
        _make_harness_client(epoch1, "sub-gen-1") as h_client_1,
        _make_server_client(runner1_token) as s_client_1,
    ):
        sub1 = AcpSessionReportSubscriber(
            parent_id=root_id,
            harness_client=h_client_1,
            server_client=s_client_1,
            generation="sub-gen-1",
            connection_admission_id=attempt_r1,
            runtime_incarnation=1,
            activity_callback=_noop_activity,
            lease_callback=_noop_lease,
            note_activity=lambda _sid: None,
            lookup_children=_noop_children,
            lookup_associations=_lookup_associations,
            recover_open_child=_noop_recover,
        )
        await sub1.start()
        assert await _wait_acked(1, "sub-gen-1") == 1
        await sub1.stop()

    # Leave unacked E1 (cg1) tail record seq=2 in the journal before Runner 1 dies.
    journal.append(
        SessionReport(
            native_epoch=epoch1,
            ingress_sequence=2,
            source_id=acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch1, 2),
            kind="observation.patch",
            data={
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {
                        "state": {"present": True, "value": {"state": "idle"}},
                    }
                },
            },
        )
    )

    # Runner 2 replaces Runner 1 and binds O2 (cg2) BEFORE epoch-r2 has started.
    conversation_store.replace_runner_id(root_id, runner2_id, expected_runner_id=runner1_id)
    conn_id_r2 = _server_connection_id(f"pre-e2-r2:{root_id}")
    attempt_r2 = conversation_store.prepare_acp_report_connection_attempt(
        root_id, runner2_id, _OWNER, conn_id_r2
    )
    conversation_store.admit_acp_report_connection(
        attempt_r2,
        SimpleNamespace(
            runner_id=runner2_id,
            owner=_OWNER,
            server_connection_id=conn_id_r2,
            superseded=False,
        ),
    )
    tok_r2 = "b" * 32
    conversation_store.register_session_action_origin(
        root_id, tok_r2, {**base_origin, "runner_id": runner2_id, "turn_id": "turn-r2"}
    )
    bind_r2 = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{tok_r2}/bind",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner2_token},
        json={"generation": "gen-r2"},
    )
    assert bind_r2.status_code == 200, bind_r2.text
    cg2 = bind_r2.json()["context_generation"]
    assert cg2 != cg1

    journal = SessionReportJournal(
        root_id,
        server_identity=_SERVER_IDENTITY,
        subscriber_generation="sub-gen-2",
        root=journal_root,
    )
    journal.acquire_owner()

    # No epoch-r2 yet: capabilities still advertise epoch1 (ordinal 1) on startup replay.
    async with (
        _make_harness_client(epoch1, "sub-gen-2") as h_client_2,
        _make_server_client(runner2_token) as s_client_2,
    ):
        sub2 = AcpSessionReportSubscriber(
            parent_id=root_id,
            harness_client=h_client_2,
            server_client=s_client_2,
            generation="sub-gen-2",
            connection_admission_id=attempt_r2,
            runtime_incarnation=2,
            activity_callback=_noop_activity,
            lease_callback=_noop_lease,
            note_activity=lambda _sid: None,
            lookup_children=_noop_children,
            lookup_associations=_lookup_associations,
            recover_open_child=_noop_recover,
        )
        await sub2.start()
        assert await _wait_acked(2, "sub-gen-2") == 2
        assert sub2.dead_lettered_count == 0
        await sub2.stop()

    obs_after = conversation_store.get_acp_session_observation(root_id)
    assert obs_after is not None
    assert obs_after["state"] == {"present": True, "value": {"state": "idle"}}

    # Subsequent E2 turn on Runner 2 (cg2) advances normally after pre-E2 replay succeeded.
    epoch2 = "epoch-pre-e2-r2"
    journal.begin_native_epoch(epoch2)
    journal.bind_native_session(epoch2, _ROOT_NATIVE)
    journal.append(
        SessionReport(
            native_epoch=epoch2,
            ingress_sequence=1,
            source_id=acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch2, 1),
            kind="observation.patch",
            data={
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg2,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {
                        "state": {"present": True, "value": {"state": "running"}},
                    }
                },
            },
        )
    )
    async with (
        _make_harness_client(epoch2, "sub-gen-2") as h_client_2b,
        _make_server_client(runner2_token) as s_client_2b,
    ):
        sub2b = AcpSessionReportSubscriber(
            parent_id=root_id,
            harness_client=h_client_2b,
            server_client=s_client_2b,
            generation="sub-gen-2",
            connection_admission_id=attempt_r2,
            runtime_incarnation=2,
            activity_callback=_noop_activity,
            lease_callback=_noop_lease,
            note_activity=lambda _sid: None,
            lookup_children=_noop_children,
            lookup_associations=_lookup_associations,
            recover_open_child=_noop_recover,
        )
        await sub2b.start()
        assert await _wait_acked(3, "sub-gen-2") == 3
        assert sub2b.dead_lettered_count == 0
        await sub2b.stop()

    obs_e2 = conversation_store.get_acp_session_observation(root_id)
    assert obs_e2 is not None
    assert obs_e2["state"] == {"present": True, "value": {"state": "running"}}


@pytest.mark.asyncio
async def test_historical_report_ctx_isolation_and_forbidden_branch_logging(
    auth_client: httpx.AsyncClient,
    db_uri: str,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Historical ctx allow stays strictly same-session/principal and logs 403 branches safely."""
    from omnigent.acp_extensions import allow_report_ctx, encode_acp_state
    from omnigent.db.db_models import SqlConversationMetadata, current_workspace_id
    from omnigent.errors import OmnigentError
    from omnigent.server.session_action_origins import validate_action_origin_request

    conversation_store = _configured_conversation_store(db_uri, tmp_path)

    def _mark_opted(session_id: str) -> None:
        with conversation_store._conv_session("test_mark_opted_iso") as db_sess:
            row = db_sess.get(SqlConversationMetadata, (current_workspace_id(), session_id))
            assert row is not None
            row.session_state = encode_acp_state({"extensions": ["com.example/demo@1"]})
            db_sess.commit()

    agent_a = await create_test_agent(auth_client, user=_OWNER)
    root_a = agent_a["_session_id"]
    _mark_opted(root_a)

    agent_b = await create_test_agent(auth_client, user=_OWNER)
    root_b = agent_b["_session_id"]
    _mark_opted(root_b)

    runner1_token = _RUNNER_TOKEN
    runner1_id = _RUNNER_ID
    runner2_token = "runner-token-isolation-r2"
    runner2_id = token_bound_runner_id(runner2_token)

    def _base_origin(
        session_id: str, agent_id: str, runner_id: str, turn_id: str
    ) -> dict[str, Any]:
        return {
            "session_id": session_id,
            "workspace_id": current_workspace_id(),
            "agent_id": agent_id,
            "bundle_location": "/tmp/iso-bundle",
            "agent_provenance": "tenant",
            "operator_authored": False,
            "operator_environment_digest": "env-digest",
            "policy_scope_digest": "policy-digest",
            "mcp_selection_snapshot": {},
            "effective_spec_digest": "spec-digest",
            "actor": _OWNER,
            "runner_id": runner_id,
            "turn_id": turn_id,
        }

    # Session B gets its own bound context_generation cg_b.
    assert conversation_store.set_runner_id(root_b, runner1_id)
    tok_b = "3" * 32
    conversation_store.register_session_action_origin(
        root_b, tok_b, _base_origin(root_b, agent_b["id"], runner1_id, "turn-b1")
    )
    bind_b = await auth_client.post(
        f"/v1/sessions/{root_b}/action-origins/{tok_b}/bind",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner1_token},
        json={"generation": "gen-b1"},
    )
    assert bind_b.status_code == 200, bind_b.text
    cg_b = bind_b.json()["context_generation"]

    # Session A: Runner 1 binds cg1 and persists E1, then Runner 2 binds cg2 and activates E2
    # WITHOUT persisting any E2 root association yet.
    assert conversation_store.set_runner_id(root_a, runner1_id)
    delivery_a1 = _admit_report_source(
        conversation_store, root_a, runner_id=runner1_id, native_epoch="epoch-a1"
    )
    tok_a1 = "4" * 32
    conversation_store.register_session_action_origin(
        root_a, tok_a1, _base_origin(root_a, agent_a["id"], runner1_id, "turn-a1")
    )
    bind_a1 = await auth_client.post(
        f"/v1/sessions/{root_a}/action-origins/{tok_a1}/bind",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner1_token},
        json={"generation": "gen-a1"},
    )
    assert bind_a1.status_code == 200, bind_a1.text
    cg_a1 = bind_a1.json()["context_generation"]
    res_a1 = await auth_client.post(
        f"/v1/sessions/{root_a}/events",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner1_token},
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 1,
                **delivery_a1,
                "native_epoch": "epoch-a1",
                "ingress_sequence": 1,
                "source_id": acp_standard_report_source_id(
                    _SERVER_IDENTITY, root_a, "epoch-a1", 1
                ),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_a,
                "context_generation": cg_a1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "running"}}}
                },
            },
        },
    )
    assert res_a1.status_code == 202, res_a1.text

    conversation_store.replace_runner_id(root_a, runner2_id, expected_runner_id=runner1_id)
    conn_a2 = _server_connection_id(f"iso-a2:{root_a}")
    attempt_a2 = conversation_store.prepare_acp_report_connection_attempt(
        root_a, runner2_id, _OWNER, conn_a2
    )
    conversation_store.admit_acp_report_connection(
        attempt_a2,
        SimpleNamespace(
            runner_id=runner2_id,
            owner=_OWNER,
            server_connection_id=conn_a2,
            superseded=False,
        ),
    )
    journal_a = delivery_a1["journal_id"]
    conversation_store.admit_acp_report_owner(root_a, attempt_a2, 2, journal_a)
    conversation_store.activate_acp_report_epoch(
        root_a, attempt_a2, 2, journal_a, "epoch-a1", 1, historical_only=True
    )
    conversation_store.activate_acp_report_epoch(root_a, attempt_a2, 2, journal_a, "epoch-a2", 2)
    tok_a2 = "5" * 32
    conversation_store.register_session_action_origin(
        root_a, tok_a2, _base_origin(root_a, agent_a["id"], runner2_id, "turn-a2")
    )
    bind_a2 = await auth_client.post(
        f"/v1/sessions/{root_a}/action-origins/{tok_a2}/bind",
        headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner2_token},
        json={"generation": "gen-a2"},
    )
    assert bind_a2.status_code == 200, bind_a2.text
    cg_a2 = bind_a2.json()["context_generation"]

    # 1. Stale cg_a1 targeting newly activated epoch-a2 (no root association yet) -> 403.
    caplog.clear()
    with caplog.at_level("WARNING", logger="omnigent.acp_extensions"):
        res_stale_e2 = await auth_client.post(
            f"/v1/sessions/{root_a}/events",
            headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner2_token},
            json={
                "type": "external_acp_session_report",
                "data": {
                    "sequence": 2,
                    "connection_admission_id": attempt_a2,
                    "runtime_incarnation": 2,
                    "journal_id": journal_a,
                    "epoch_ordinal": 2,
                    "native_epoch": "epoch-a2",
                    "ingress_sequence": 1,
                    "source_id": acp_standard_report_source_id(
                        _SERVER_IDENTITY, root_a, "epoch-a2", 1
                    ),
                    "kind": "observation.patch",
                    "server_identity": _SERVER_IDENTITY,
                    "root_conversation_id": root_a,
                    "context_generation": cg_a1,
                    "root_native_session_id": _ROOT_NATIVE,
                    "target_session_id": _ROOT_NATIVE,
                    "parent_session_id": None,
                    "operation": {
                        "observation": {"state": {"present": True, "value": {"state": "idle"}}}
                    },
                },
            },
        )
    assert res_stale_e2.status_code == 403, res_stale_e2.text
    assert any(
        "detail=epoch_not_prior_or_pre_rollover" in rec.getMessage()
        for rec in caplog.records
        if rec.levelname == "WARNING"
    )

    # 2. Cross-session cg_b targeting Session A's prior epoch-a1 -> 403 (never cross-session).
    caplog.clear()
    with caplog.at_level("WARNING", logger="omnigent.acp_extensions"):
        res_cross = await auth_client.post(
            f"/v1/sessions/{root_a}/events",
            headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner2_token},
            json={
                "type": "external_acp_session_report",
                "data": {
                    "sequence": 2,
                    "connection_admission_id": attempt_a2,
                    "runtime_incarnation": 2,
                    "journal_id": journal_a,
                    "epoch_ordinal": 1,
                    "native_epoch": "epoch-a1",
                    "ingress_sequence": 2,
                    "source_id": acp_standard_report_source_id(
                        _SERVER_IDENTITY, root_a, "epoch-a1", 2
                    ),
                    "kind": "observation.patch",
                    "server_identity": _SERVER_IDENTITY,
                    "root_conversation_id": root_a,
                    "context_generation": cg_b,
                    "root_native_session_id": _ROOT_NATIVE,
                    "target_session_id": _ROOT_NATIVE,
                    "parent_session_id": None,
                    "operation": {
                        "observation": {"state": {"present": True, "value": {"state": "idle"}}}
                    },
                },
            },
        )
    assert res_cross.status_code == 403, res_cross.text
    assert any(
        "detail=root_association_cg_mismatch" in rec.getMessage()
        for rec in caplog.records
        if rec.levelname == "WARNING"
    )

    # 3. Cross-principal call directly to allow_report_ctx -> False with detail=principal_mismatch.
    conv_a = conversation_store.get_conversation(root_a)
    assert conv_a is not None
    caplog.clear()
    with caplog.at_level("WARNING", logger="omnigent.acp_extensions"):
        allowed_wrong_principal = await allow_report_ctx(
            conversation_store,
            conv_a,
            {
                "kind": "observation.patch",
                "native_epoch": "epoch-a1",
                "root_native_session_id": _ROOT_NATIVE,
                "context_generation": cg_a1,
                "journal_id": journal_a,
                "epoch_ordinal": 1,
            },
            {cg_a2},
            credential_principal="other-user@example.com",
        )
    assert allowed_wrong_principal is False
    assert any(
        "detail=principal_mismatch" in rec.getMessage()
        for rec in caplog.records
        if rec.levelname == "WARNING"
    )

    # 4. Wrong runner token hits bound_runner_authority 403 and logs branch without secret leakage.
    caplog.clear()
    with caplog.at_level("WARNING", logger="omnigent.acp_extensions"):
        res_wrong_runner = await auth_client.post(
            f"/v1/sessions/{root_a}/events",
            headers={"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner1_token},
            json={
                "type": "external_acp_session_report",
                "data": {
                    "sequence": 2,
                    "connection_admission_id": attempt_a2,
                    "runtime_incarnation": 2,
                    "journal_id": journal_a,
                    "epoch_ordinal": 2,
                    "native_epoch": "epoch-a2",
                    "ingress_sequence": 1,
                    "source_id": acp_standard_report_source_id(
                        _SERVER_IDENTITY, root_a, "epoch-a2", 1
                    ),
                    "kind": "observation.patch",
                    "server_identity": _SERVER_IDENTITY,
                    "root_conversation_id": root_a,
                    "context_generation": cg_a2,
                    "root_native_session_id": _ROOT_NATIVE,
                    "target_session_id": _ROOT_NATIVE,
                    "parent_session_id": None,
                    "operation": {
                        "observation": {"state": {"present": True, "value": {"state": "idle"}}}
                    },
                },
            },
        )
    assert res_wrong_runner.status_code == 403, res_wrong_runner.text
    bound_warns = [rec.getMessage() for rec in caplog.records if rec.levelname == "WARNING"]
    assert any("403 bound_runner_authority" in m and root_a in m for m in bound_warns), bound_warns
    assert all(runner1_token not in m and runner2_token not in m for m in bound_warns)

    # 5. session_action_origins._forbidden logs exact branch names without leaking tokens.
    caplog.clear()
    secret_action_tok = "9" * 32
    fake_req = SimpleNamespace(
        headers={RUNNER_TUNNEL_TOKEN_HEADER: runner2_token},
        runner_id=runner2_id,
        app=None,
        client=None,
    )
    with caplog.at_level("WARNING", logger="omnigent.server.session_action_origins"):
        with pytest.raises(OmnigentError):
            validate_action_origin_request(
                fake_req,
                conversation=conv_a,
                origin=None,
                token=secret_action_tok,
                generation="gen-a2",
                credential_principal=_OWNER,
            )
        with pytest.raises(OmnigentError):
            validate_action_origin_request(
                fake_req,
                conversation=conv_a,
                origin={
                    "session_id": root_a,
                    "workspace_id": current_workspace_id(),
                    "runner_id": runner2_id,
                    "bound_runner_id": runner2_id,
                    "bound_harness_generation": "gen-other",
                    "bound_credential_principal": _OWNER,
                    "agent_id": agent_a["id"],
                },
                token=secret_action_tok,
                generation="gen-a2",
                credential_principal=_OWNER,
            )
    sao_warns = [rec.getMessage() for rec in caplog.records if rec.levelname == "WARNING"]
    assert any("403 missing_origin" in m and root_a in m for m in sao_warns), sao_warns
    assert any("403 origin_harness_generation_mismatch" in m and root_a in m for m in sao_warns), (
        sao_warns
    )
    assert all(secret_action_tok not in m and runner2_token not in m for m in sao_warns)


@pytest.mark.asyncio
@pytest.mark.parametrize("inference_snapshot", [None, {"harness": "acp", "runtime_config": {}}])
async def test_post_session_event_surfaces_503_session_lost_without_forwarding(
    app: Any,
    db_uri: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inference_snapshot: dict[str, Any] | None,
) -> None:
    """Public first-send POST /v1/sessions/{id}/events preserves runner 503 session_lost."""
    from omnigent.errors import ErrorCode
    from omnigent.server.acp_session_settings import AcpSessionSettings

    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as setup_client:
        agent = await create_test_agent(setup_client, user=_OWNER)
    conv = conversation_store.create_conversation(
        agent_id=agent["id"],
        runner_id=_RUNNER_ID,
        inference_snapshot=inference_snapshot,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/demo@1",)).to_dict(),
    )
    recorded_paths: list[str] = []

    def _runner_handler(request: httpx.Request) -> httpx.Response:
        recorded_paths.append(request.url.path)
        if request.url.path == "/v1/sessions":
            return httpx.Response(
                503,
                json={
                    "error": "acp_extension_session_lost",
                    "detail": "session/resume exhausted retries",
                },
                request=request,
            )
        raise AssertionError(f"Unexpected forwarded runner request: {request.url.path}")

    fake_runner = httpx.AsyncClient(
        transport=httpx.MockTransport(_runner_handler),
        base_url="http://runner.test",
    )
    conn = SimpleNamespace(
        generation=1,
        runner_id=_RUNNER_ID,
        owner=_OWNER,
        server_connection_id="0" * 32,
        superseded=False,
        hello=SimpleNamespace(capabilities=[]),
    )
    monkeypatch.setattr(
        app.state.tunnel_registry,
        "get",
        lambda rid: conn if rid == _RUNNER_ID else None,
    )
    monkeypatch.setattr(
        app.state.runner_router,
        "_client_for_runner",
        lambda _rid: fake_runner,
    )
    monkeypatch.setattr(
        app.state.runner_session_initializer,
        "require_generation",
        lambda *_a, **_k: None,
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post(
                f"/v1/sessions/{conv.id}/events",
                headers={"X-Forwarded-Email": _OWNER},
                json={
                    "type": "message",
                    "data": {
                        "role": "user",
                        "content": [{"type": "input_text", "text": "hello"}],
                    },
                },
            )
    finally:
        await fake_runner.aclose()

    assert resp.status_code == 503, resp.text
    body = resp.json()
    assert body["error"]["code"] == ErrorCode.ACP_EXTENSION_SESSION_LOST
    assert "session/resume exhausted retries" in body["error"]["message"]
    assert recorded_paths == ["/v1/sessions"]


@pytest.mark.asyncio
async def test_report_skip_tombstone_advances_contiguity_and_vit_association_accepted(
    auth_client: httpx.AsyncClient,
    db_uri: str,
    tmp_path: Path,
) -> None:
    """Tombstoning a permanently 403-rejected seq advances contiguity for later reports."""
    from omnigent.db.db_models import current_workspace_id

    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    agent = await create_test_agent(auth_client, user=_OWNER)
    root_id = agent["_session_id"]
    assert conversation_store.set_runner_id(root_id, _RUNNER_ID)

    epoch = "epoch-skip-tombstone"
    delivery = _admit_report_source(
        conversation_store, root_id, runner_id=_RUNNER_ID, native_epoch=epoch
    )
    tok1 = "a" * 32
    conversation_store.register_session_action_origin(
        root_id,
        tok1,
        {
            "session_id": root_id,
            "workspace_id": current_workspace_id(),
            "agent_id": agent["id"],
            "bundle_location": "/tmp/skip-bundle",
            "agent_provenance": "tenant",
            "operator_authored": False,
            "operator_environment_digest": "env-digest",
            "policy_scope_digest": "policy-digest",
            "mcp_selection_snapshot": {},
            "effective_spec_digest": "spec-digest",
            "actor": _OWNER,
            "runner_id": _RUNNER_ID,
            "turn_id": "turn-1",
        },
    )
    headers = {"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN}
    bind_res = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{tok1}/bind",
        headers=headers,
        json={"generation": "gen-1"},
    )
    assert bind_res.status_code == 200, bind_res.text
    cg1 = bind_res.json()["context_generation"]

    # Seq 1: normal root observation establishes root association.
    seq1 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 1,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 1,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 1),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "running"}}}
                },
            },
        },
    )
    assert seq1.status_code == 202, seq1.text

    # Turn 1 finishes and releases tok1 on the server.
    conversation_store.release_session_action_origin(root_id, tok1, _RUNNER_ID, "gen-1", _OWNER)

    # Seq 2: association.patch carrying an unknown origin token fails 403 with diagnostics.reason.
    unknown_token = "f" * 32
    seq2_source = acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 2)
    seq2_payload = {
        "type": "external_acp_session_report",
        "data": {
            "sequence": 2,
            **delivery,
            "native_epoch": epoch,
            "ingress_sequence": 2,
            "source_id": seq2_source,
            "kind": "association.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": cg1,
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": "child-stale",
            "parent_session_id": _ROOT_NATIVE,
            "operation": {
                "session_id": "child-stale",
                "parent_session_id": _ROOT_NATIVE,
                "patch": {"title": "stale-worker"},
            },
            "_omnigent_action_origin": {
                "token": unknown_token,
                "agent": None,
                "generation": "gen-1",
            },
        },
    }
    seq2_res = await auth_client.post(
        f"/v1/sessions/{root_id}/events", headers=headers, json=seq2_payload
    )
    assert seq2_res.status_code == 403, seq2_res.text
    seq2_err = seq2_res.json()["error"]
    assert seq2_err["message"] == "Detached child origin context is unavailable."
    assert seq2_err["diagnostics"] == {"reason": "missing_origin"}

    # Without tombstoning seq 2, seq 3 fails 409 as non-contiguous.
    seq3_payload = {
        "type": "external_acp_session_report",
        "data": {
            "sequence": 3,
            **delivery,
            "native_epoch": epoch,
            "ingress_sequence": 3,
            "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 3),
            "kind": "association.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": cg1,
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": "child-vit-started",
            "parent_session_id": _ROOT_NATIVE,
            "operation": {
                "session_id": "child-vit-started",
                "parent_session_id": _ROOT_NATIVE,
                "patch": {"title": "vit-worker"},
            },
        },
    }
    seq3_before_skip = await auth_client.post(
        f"/v1/sessions/{root_id}/events", headers=headers, json=seq3_payload
    )
    assert seq3_before_skip.status_code == 409, seq3_before_skip.text
    assert "sequence is not contiguous" in seq3_before_skip.text

    # Unbound runner cannot record a tombstone (403).
    skip2_payload = {
        "type": "external_acp_report_skip",
        "data": {
            "sequence": 2,
            **delivery,
            "native_epoch": epoch,
            "ingress_sequence": 2,
            "source_id": seq2_source,
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "kind": "association.patch",
            "target_session_id": "child-stale",
            "status_code": 403,
            "reason": "reason=missing_origin",
        },
    }
    unauth_skip = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers={"X-Forwarded-Email": _OWNER},
        json=skip2_payload,
    )
    assert unauth_skip.status_code == 403, unauth_skip.text

    # Non-contiguous skip (seq 3 before seq 2) is rejected 409.
    non_contig_skip = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_report_skip",
            "data": {
                **skip2_payload["data"],
                "sequence": 3,
                "ingress_sequence": 3,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 3),
            },
        },
    )
    assert non_contig_skip.status_code == 409, non_contig_skip.text
    assert "sequence is not contiguous" in non_contig_skip.text

    # Bound runner records tombstone for seq 2, and idempotent replay returns duplicate=True.
    skip2 = await auth_client.post(
        f"/v1/sessions/{root_id}/events", headers=headers, json=skip2_payload
    )
    assert skip2.status_code == 202, skip2.text
    assert skip2.json() == {"queued": False, "durable": True, "skipped": True, "duplicate": False}

    skip2_dup = await auth_client.post(
        f"/v1/sessions/{root_id}/events", headers=headers, json=skip2_payload
    )
    assert skip2_dup.status_code == 202, skip2_dup.text
    assert skip2_dup.json() == {
        "queued": False,
        "durable": True,
        "skipped": True,
        "duplicate": True,
    }

    # Replaying seq 2's report after tombstoning never mints an orphan child.
    seq2_replay = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                key: value
                for key, value in seq2_payload["data"].items()
                if key != "_omnigent_action_origin"
            },
        },
    )
    assert seq2_replay.status_code == 409, seq2_replay.text
    assert "source, position, or origin was reused" in seq2_replay.text
    assert conversation_store.get_acp_session_association(root_id, epoch, "child-stale") is None

    # Seq 3: vit-started turn's association.patch (no _omnigent_action_origin) applies cleanly!
    seq3_after_skip = await auth_client.post(
        f"/v1/sessions/{root_id}/events", headers=headers, json=seq3_payload
    )
    assert seq3_after_skip.status_code == 202, seq3_after_skip.text
    vit_assoc = conversation_store.get_acp_session_association(root_id, epoch, "child-vit-started")
    assert vit_assoc is not None
    assert vit_assoc["action_origin"] is None

    # Pending applied=False reservation at seq 4 can be promoted to a tombstone so seq 5 applies.
    seq4_source = acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 4)
    conversation_store.reserve_acp_session_report(
        root_conversation_id=root_id,
        connection_admission_id=delivery["connection_admission_id"],
        runtime_incarnation=delivery["runtime_incarnation"],
        journal_id=delivery["journal_id"],
        journal_sequence=4,
        epoch_ordinal=delivery["epoch_ordinal"],
        native_epoch=epoch,
        ingress_sequence=4,
        source_id=seq4_source,
        payload_hash="f" * 64,
        context_generation=cg1,
        root_native_session_id=_ROOT_NATIVE,
        target_session_id="child-pending",
        parent_session_id=_ROOT_NATIVE,
    )
    skip4 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_report_skip",
            "data": {
                "sequence": 4,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 4,
                "source_id": seq4_source,
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "kind": "association.patch",
                "target_session_id": "child-pending",
                "status_code": 409,
                "reason": "pending promotion test",
            },
        },
    )
    assert skip4.status_code == 202, skip4.text
    assert skip4.json() == {"queued": False, "durable": True, "skipped": True, "duplicate": False}

    seq5 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 5,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 5,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 5),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "idle"}}}
                },
            },
        },
    )
    assert seq5.status_code == 202, seq5.text
    obs = conversation_store.get_acp_session_observation(root_id)
    assert obs is not None
    assert obs["state"] == {"present": True, "value": {"state": "idle"}}

    # Skipped association target is durably recorded (without leaking in public session_state)
    # so a dependent record after subscriber restart gets reason=dead_lettered_target.
    assert conversation_store.is_skipped_acp_association_target(root_id, epoch, "child-stale")
    root_conv = conversation_store.get_conversation(root_id)
    assert root_conv is not None
    assert "_omnigent_private_acp_skipped_targets_v1" not in (root_conv.session_state or {})
    dep_after_skip = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 6,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 6,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 6),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": "child-stale",
                "parent_session_id": _ROOT_NATIVE,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "running"}}}
                },
            },
        },
    )
    assert dep_after_skip.status_code == 409, dep_after_skip.text
    assert dep_after_skip.json()["error"]["diagnostics"] == {"reason": "dead_lettered_target"}

    # An unrelated unknown target that was never skipped does NOT get dead_lettered_target.
    unknown_dep = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 6,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 6,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 6),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": "never-skipped-child",
                "parent_session_id": _ROOT_NATIVE,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "running"}}}
                },
            },
        },
    )
    assert unknown_dep.status_code == 409, unknown_dep.text
    assert unknown_dep.json()["error"].get("diagnostics") is None


@pytest.mark.asyncio
async def test_child_origin_bind_failure_after_commit_withholds_permissions_without_wedging(
    auth_client: httpx.AsyncClient,
    db_uri: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When child-origin bind fails after commit, return 202 with detached rights withheld."""
    from omnigent.db.db_models import current_workspace_id

    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    agent = await create_test_agent(auth_client, user=_OWNER)
    root_id = agent["_session_id"]
    assert conversation_store.set_runner_id(root_id, _RUNNER_ID)

    epoch = "epoch-bind-fail-1"
    delivery = _admit_report_source(
        conversation_store, root_id, runner_id=_RUNNER_ID, native_epoch=epoch
    )
    headers = {"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN}

    tok = "b" * 32
    conversation_store.register_session_action_origin(
        root_id,
        tok,
        {
            "session_id": root_id,
            "workspace_id": current_workspace_id(),
            "agent_id": agent["id"],
            "bundle_location": "/tmp/bind-fail-bundle",
            "agent_provenance": "tenant",
            "operator_authored": False,
            "operator_environment_digest": "env-digest",
            "policy_scope_digest": "policy-digest",
            "mcp_selection_snapshot": {},
            "effective_spec_digest": "spec-digest",
            "actor": _OWNER,
            "runner_id": _RUNNER_ID,
            "turn_id": "turn-bind-fail",
            "permission_mode": "acceptEdits",
            "created_at": 1,
        },
    )
    bind_res = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{tok}/bind",
        headers=headers,
        json={"generation": "gen-1"},
    )
    assert bind_res.status_code == 200, bind_res.text
    cg = bind_res.json()["context_generation"]

    # Seq 1: root observation establishes root association.
    seq1 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 1,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 1,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 1),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "running"}}}
                },
            },
        },
    )
    assert seq1.status_code == 202, seq1.text

    # Inject a bind failure after apply_acp_session_report commits seq 2.
    monkeypatch.setattr(
        SqlAlchemyConversationStore,
        "bind_session_action_origin_child",
        lambda *_args, **_kwargs: False,
    )
    seq2 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 2,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 2,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 2),
                "kind": "association.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": "child-bind-fail",
                "parent_session_id": _ROOT_NATIVE,
                "operation": {
                    "session_id": "child-bind-fail",
                    "parent_session_id": _ROOT_NATIVE,
                    "patch": {"title": "bind-fail-worker"},
                },
                "_omnigent_action_origin": {"token": tok, "agent": None, "generation": "gen-1"},
            },
        },
    )
    assert seq2.status_code == 202, seq2.text
    seq2_body = seq2.json()
    assert seq2_body["durable"] is True
    assert seq2_body["origin_bound"] is False

    # Association exists, but stored action_origin is cleared and detached rights are withheld.
    assoc = conversation_store.get_acp_session_association(root_id, epoch, "child-bind-fail")
    assert assoc is not None
    assert assoc["action_origin"] is None
    origins = conversation_store.list_session_action_origins(root_id)
    assert not origins[tok].get("children")

    # Simulate the runner losing the 202 and replaying seq 2 after the origin was released.
    assert conversation_store.release_session_action_origin(
        root_id, tok, _RUNNER_ID, "gen-1", _OWNER
    )
    seq2_replay = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 2,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 2,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 2),
                "kind": "association.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": "child-bind-fail",
                "parent_session_id": _ROOT_NATIVE,
                "operation": {
                    "session_id": "child-bind-fail",
                    "parent_session_id": _ROOT_NATIVE,
                    "patch": {"title": "bind-fail-worker"},
                },
                "_omnigent_action_origin": {"token": tok, "agent": None, "generation": "gen-1"},
            },
        },
    )
    assert seq2_replay.status_code == 202, seq2_replay.text
    seq2_replay_body = seq2_replay.json()
    assert seq2_replay_body["durable"] is True
    assert seq2_replay_body["duplicate"] is True
    assert seq2_replay_body["origin_bound"] is False
    assert seq2_replay_body["child_session_id"] == seq2_body["child_session_id"]
    assert conversation_store.list_session_action_origins(root_id) == {}

    # Seq 3 applies contiguously without any 409 wedge.
    seq3 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 3,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 3,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 3),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "idle"}}}
                },
            },
        },
    )
    assert seq3.status_code == 202, seq3.text


@pytest.mark.asyncio
async def test_tombstone_racing_pending_association_reservation_leaves_no_orphan_child(
    auth_client: httpx.AsyncClient,
    db_uri: str,
    tmp_path: Path,
) -> None:
    """Tombstoning a pending reservation never leaves an orphan child conversation row."""
    from omnigent.db.db_models import current_workspace_id

    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    agent = await create_test_agent(auth_client, user=_OWNER)
    root_id = agent["_session_id"]
    assert conversation_store.set_runner_id(root_id, _RUNNER_ID)

    epoch = "epoch-race-orphan-1"
    delivery = _admit_report_source(
        conversation_store, root_id, runner_id=_RUNNER_ID, native_epoch=epoch
    )
    headers = {"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN}
    tok = "c" * 32
    conversation_store.register_session_action_origin(
        root_id,
        tok,
        {
            "session_id": root_id,
            "workspace_id": current_workspace_id(),
            "agent_id": agent["id"],
            "bundle_location": "/tmp/race-orphan-bundle",
            "agent_provenance": "tenant",
            "operator_authored": False,
            "operator_environment_digest": "env-digest",
            "policy_scope_digest": "policy-digest",
            "mcp_selection_snapshot": {},
            "effective_spec_digest": "spec-digest",
            "actor": _OWNER,
            "runner_id": _RUNNER_ID,
            "turn_id": "turn-race",
            "permission_mode": "acceptEdits",
            "created_at": 1,
        },
    )
    bind_res = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{tok}/bind",
        headers=headers,
        json={"generation": "gen-1"},
    )
    assert bind_res.status_code == 200, bind_res.text
    cg = bind_res.json()["context_generation"]
    root_conv = conversation_store.get_conversation(root_id)
    assert root_conv is not None and root_conv.agent_id is not None

    # Seq 1: root observation establishes root association.
    seq1 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 1,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 1,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 1),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "running"}}}
                },
            },
        },
    )
    assert seq1.status_code == 202, seq1.text

    # Case A: Skip wins between reserve_acp_session_report and child creation -> creation refused.
    seq2_source = acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 2)
    seq2_hash = "a" * 64
    conversation_store.reserve_acp_session_report(
        root_conversation_id=root_id,
        connection_admission_id=delivery["connection_admission_id"],
        runtime_incarnation=delivery["runtime_incarnation"],
        journal_id=delivery["journal_id"],
        journal_sequence=2,
        epoch_ordinal=delivery["epoch_ordinal"],
        native_epoch=epoch,
        ingress_sequence=2,
        source_id=seq2_source,
        payload_hash=seq2_hash,
        context_generation=cg,
        root_native_session_id=_ROOT_NATIVE,
        target_session_id="child-race-a",
        parent_session_id=_ROOT_NATIVE,
    )
    skip2 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_report_skip",
            "data": {
                "sequence": 2,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 2,
                "source_id": seq2_source,
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "kind": "association.patch",
                "target_session_id": "child-race-a",
                "status_code": 409,
                "reason": "race test case A",
            },
        },
    )
    assert skip2.status_code == 202, skip2.text
    with pytest.raises(ValueError, match="reservation is no longer pending"):
        conversation_store.create_acp_subagent_conversation_if_reserved(
            root_conversation_id=root_id,
            parent_conversation_id=root_id,
            journal_id=delivery["journal_id"],
            journal_sequence=2,
            source_id=seq2_source,
            payload_hash=seq2_hash,
            subagent_id=acp_standard_child_key(root_id, epoch, "child-race-a"),
            title_raw="race-a",
            description="",
            agent_id=root_conv.agent_id,
            runner_id=root_conv.runner_id,
        )
    assert (
        conversation_store.list_conversations(parent_conversation_id=root_id, kind=None).data == []
    )
    assert conversation_store.get_acp_session_association(root_id, epoch, "child-race-a") is None

    # Case B: Child row created while pending, then skip promotes reservation -> orphan deleted.
    seq3_source = acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 3)
    seq3_hash = "b" * 64
    conversation_store.reserve_acp_session_report(
        root_conversation_id=root_id,
        connection_admission_id=delivery["connection_admission_id"],
        runtime_incarnation=delivery["runtime_incarnation"],
        journal_id=delivery["journal_id"],
        journal_sequence=3,
        epoch_ordinal=delivery["epoch_ordinal"],
        native_epoch=epoch,
        ingress_sequence=3,
        source_id=seq3_source,
        payload_hash=seq3_hash,
        context_generation=cg,
        root_native_session_id=_ROOT_NATIVE,
        target_session_id="child-race-b",
        parent_session_id=_ROOT_NATIVE,
    )
    orphan_child_id, created_new = conversation_store.create_acp_subagent_conversation_if_reserved(
        root_conversation_id=root_id,
        parent_conversation_id=root_id,
        journal_id=delivery["journal_id"],
        journal_sequence=3,
        source_id=seq3_source,
        payload_hash=seq3_hash,
        subagent_id=acp_standard_child_key(root_id, epoch, "child-race-b"),
        title_raw="race-b",
        description="",
        agent_id=root_conv.agent_id,
        runner_id=root_conv.runner_id,
    )
    assert created_new is True
    assert conversation_store.get_conversation(orphan_child_id) is not None

    skip3 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_report_skip",
            "data": {
                "sequence": 3,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 3,
                "source_id": seq3_source,
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "kind": "association.patch",
                "target_session_id": "child-race-b",
                "status_code": 409,
                "reason": "race test case B",
            },
        },
    )
    assert skip3.status_code == 202, skip3.text
    assert conversation_store.get_conversation(orphan_child_id) is None
    assert (
        conversation_store.list_conversations(parent_conversation_id=root_id, kind=None).data == []
    )
    assert conversation_store.get_acp_session_association(root_id, epoch, "child-race-b") is None

    # Case C: Pre-existing child adopted during pending reservation survives when skipped.
    preexisting_key = acp_standard_child_key(root_id, epoch, "child-preexisting")
    preexisting_conv = conversation_store.create_conversation(
        title=f"preexisting:{preexisting_key}",
        kind="sub_agent",
        parent_conversation_id=root_id,
        agent_id=root_conv.agent_id,
        runner_id=root_conv.runner_id,
        labels={"omnigent.acp.subagent_id": preexisting_key},
    )
    seq4_source = acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 4)
    seq4_hash = "c" * 64
    conversation_store.reserve_acp_session_report(
        root_conversation_id=root_id,
        connection_admission_id=delivery["connection_admission_id"],
        runtime_incarnation=delivery["runtime_incarnation"],
        journal_id=delivery["journal_id"],
        journal_sequence=4,
        epoch_ordinal=delivery["epoch_ordinal"],
        native_epoch=epoch,
        ingress_sequence=4,
        source_id=seq4_source,
        payload_hash=seq4_hash,
        context_generation=cg,
        root_native_session_id=_ROOT_NATIVE,
        target_session_id="child-preexisting",
        parent_session_id=_ROOT_NATIVE,
    )
    adopted_child_id, created_new_c = (
        conversation_store.create_acp_subagent_conversation_if_reserved(
            root_conversation_id=root_id,
            parent_conversation_id=root_id,
            journal_id=delivery["journal_id"],
            journal_sequence=4,
            source_id=seq4_source,
            payload_hash=seq4_hash,
            subagent_id=preexisting_key,
            title_raw="preexisting",
            description="",
            agent_id=root_conv.agent_id,
            runner_id=root_conv.runner_id,
        )
    )
    assert adopted_child_id == preexisting_conv.id
    assert created_new_c is False

    # Client PATCH cannot spoof a cleanup marker via public labels or session_state.
    spoof_label_res = await auth_client.patch(
        f"/v1/sessions/{preexisting_conv.id}",
        headers={"X-Forwarded-Email": _OWNER},
        json={"labels": {"omnigent.acp.pending_receipt": seq4_source}},
    )
    assert spoof_label_res.status_code in {200, 400, 403}, spoof_label_res.text
    conversation_store.set_session_state(
        root_id,
        {"_omnigent_private_acp_pending_children_v1": {seq4_source: preexisting_conv.id}},
    )

    skip4 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_report_skip",
            "data": {
                "sequence": 4,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 4,
                "source_id": seq4_source,
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "kind": "association.patch",
                "target_session_id": "child-preexisting",
                "status_code": 409,
                "reason": "race test case C",
            },
        },
    )
    assert skip4.status_code == 202, skip4.text
    assert conversation_store.get_conversation(preexisting_conv.id) is not None


@pytest.mark.asyncio
async def test_active_epoch_skipped_targets_not_evicted_beyond_512(
    auth_client: httpx.AsyncClient,
    db_uri: str,
    tmp_path: Path,
) -> None:
    """Over 512 skips in one active epoch keep the oldest target recoverable across restart."""
    from omnigent.db.db_models import current_workspace_id
    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber

    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    agent = await create_test_agent(auth_client, user=_OWNER)
    root_id = agent["_session_id"]
    assert conversation_store.set_runner_id(root_id, _RUNNER_ID)

    epoch = "epoch-many-skips-1"
    delivery = _admit_report_source(
        conversation_store, root_id, runner_id=_RUNNER_ID, native_epoch=epoch
    )
    headers = {"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN}

    tok = "d" * 32
    conversation_store.register_session_action_origin(
        root_id,
        tok,
        {
            "session_id": root_id,
            "workspace_id": current_workspace_id(),
            "agent_id": agent["id"],
            "bundle_location": "/tmp/many-skips-bundle",
            "agent_provenance": "tenant",
            "operator_authored": False,
            "operator_environment_digest": "env-digest",
            "policy_scope_digest": "policy-digest",
            "mcp_selection_snapshot": {},
            "effective_spec_digest": "spec-digest",
            "actor": _OWNER,
            "runner_id": _RUNNER_ID,
            "turn_id": "turn-many-skips",
            "permission_mode": "acceptEdits",
            "created_at": 1,
        },
    )
    bind_res = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{tok}/bind",
        headers=headers,
        json={"generation": "gen-1"},
    )
    assert bind_res.status_code == 200, bind_res.text
    cg = bind_res.json()["context_generation"]

    # Record 515 skipped association targets in one active epoch (exceeds old 512 cap).
    skip_count = 515
    for seq in range(1, skip_count + 1):
        conversation_store.skip_acp_session_report(
            root_conversation_id=root_id,
            connection_admission_id=delivery["connection_admission_id"],
            runtime_incarnation=delivery["runtime_incarnation"],
            journal_id=delivery["journal_id"],
            journal_sequence=seq,
            epoch_ordinal=delivery["epoch_ordinal"],
            native_epoch=epoch,
            ingress_sequence=seq,
            source_id=acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, seq),
            kind="association.patch",
            target_session_id=f"skipped-child-{seq}",
        )

    assert conversation_store.is_skipped_acp_association_target(root_id, epoch, "skipped-child-1")

    # Recreated subscriber starts at acknowledged=515 with empty in-memory dead-letter set
    # and drains seq 516 (dependent on oldest skipped-child-1) and seq 517 (root observation).
    acknowledged = skip_count
    dependent_seq = skip_count + 1
    root_seq = skip_count + 2
    harness_reports = [
        {
            "sequence": dependent_seq,
            "journal_id": delivery["journal_id"],
            "epoch_ordinal": delivery["epoch_ordinal"],
            "native_epoch": epoch,
            "ingress_sequence": dependent_seq,
            "source_id": acp_standard_report_source_id(
                _SERVER_IDENTITY, root_id, epoch, dependent_seq
            ),
            "kind": "observation.patch",
            "data": {
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": "skipped-child-1",
                "parent_session_id": _ROOT_NATIVE,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "running"}}}
                },
            },
        },
        {
            "sequence": root_seq,
            "journal_id": delivery["journal_id"],
            "epoch_ordinal": delivery["epoch_ordinal"],
            "native_epoch": epoch,
            "ingress_sequence": root_seq,
            "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, root_seq),
            "kind": "observation.patch",
            "data": {
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "idle"}}}
                },
            },
        },
    ]

    from omnigent.inner.acp_standard_subagents import ACTION_FEATURES, REPORT_FEATURES

    def _caps() -> dict[str, Any]:
        return {
            "protocol": "acp-session-reports",
            "version": 3,
            "features": sorted(REPORT_FEATURES | ACTION_FEATURES),
            "subscriber_generation": "gen-1",
            "journal_id": delivery["journal_id"],
            "acknowledged_sequence": acknowledged,
            "highest_sequence": root_seq,
            "native_epoch": epoch,
            "epoch_ordinal": delivery["epoch_ordinal"],
            "source_status": {"state": "initialized", "prompt_started": False},
        }

    async def harness_handler(request: httpx.Request) -> httpx.Response:
        nonlocal acknowledged
        if request.method == "GET" and request.url.path.endswith("/reports/capabilities"):
            return httpx.Response(200, json=_caps(), request=request)
        if request.method == "GET" and request.url.path.endswith("/reports"):
            after = int(request.url.params.get("after", "0"))
            records = [r for r in harness_reports if r["sequence"] > after]
            return httpx.Response(
                200,
                json={**_caps(), "records": records, "more": False},
                request=request,
            )
        if request.method == "POST" and request.url.path.endswith("/reports/ack"):
            body = json.loads(request.content)
            acknowledged = max(acknowledged, int(body["through_sequence"]))
            return httpx.Response(
                200, json={"acknowledged_sequence": acknowledged}, request=request
            )
        return httpx.Response(404, request=request)

    async def server_proxy(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("type") in {
            "external_acp_report_owner_admit",
            "external_acp_report_epoch_activate",
        }:
            return httpx.Response(200, json={"accepted": True}, request=request)
        proxied_headers = dict(headers)
        if "content-type" in request.headers:
            proxied_headers["content-type"] = request.headers["content-type"]
        return await auth_client.request(
            request.method,
            request.url.path,
            params=request.url.params,
            content=request.content,
            headers=proxied_headers,
        )

    async with (
        httpx.AsyncClient(
            transport=httpx.MockTransport(harness_handler), base_url="http://harness"
        ) as harness_client,
        httpx.AsyncClient(
            transport=httpx.MockTransport(server_proxy), base_url="http://server"
        ) as server_client,
    ):
        subscriber = AcpSessionReportSubscriber(
            parent_id=root_id,
            harness_client=harness_client,
            server_client=server_client,
            generation="gen-1",
            connection_admission_id=delivery["connection_admission_id"],
            runtime_incarnation=delivery["runtime_incarnation"],
            activity_callback=lambda _parent_id, _running: asyncio.sleep(0),
            lease_callback=lambda _parent_id, _child_key, _running: asyncio.sleep(0),
            note_activity=lambda _parent_id: None,
            lookup_children=lambda _parent_id: asyncio.sleep(0, result={}),
            lookup_associations=lambda _parent_id: asyncio.sleep(0, result=[]),
            recover_open_child=lambda _key, _child_id, _reason: asyncio.sleep(0),
        )
        try:
            await subscriber.start()
            assert acknowledged == root_seq
            assert subscriber.dead_lettered_count == 1
            assert subscriber.report_channel_broken is True
        finally:
            await subscriber.stop(settle=False)


@pytest.mark.asyncio
async def test_exact_replay_after_interrupted_child_bind_reconciles_private_binding(
    auth_client: httpx.AsyncClient,
    db_uri: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay after interruption between receipt commit and child bind matches private state."""
    from omnigent.db.db_models import current_workspace_id

    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    agent = await create_test_agent(auth_client, user=_OWNER)
    root_id = agent["_session_id"]
    assert conversation_store.set_runner_id(root_id, _RUNNER_ID)

    epoch = "epoch-replay-bind-reconcile-1"
    delivery = _admit_report_source(
        conversation_store, root_id, runner_id=_RUNNER_ID, native_epoch=epoch
    )
    headers = {"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN}

    tok = "e" * 32
    conversation_store.register_session_action_origin(
        root_id,
        tok,
        {
            "session_id": root_id,
            "workspace_id": current_workspace_id(),
            "agent_id": agent["id"],
            "bundle_location": "/tmp/replay-bind-reconcile-bundle",
            "agent_provenance": "tenant",
            "operator_authored": False,
            "operator_environment_digest": "env-digest",
            "policy_scope_digest": "policy-digest",
            "mcp_selection_snapshot": {},
            "effective_spec_digest": "spec-digest",
            "actor": _OWNER,
            "runner_id": _RUNNER_ID,
            "turn_id": "turn-replay-bind",
            "permission_mode": "acceptEdits",
            "created_at": 1,
        },
    )
    bind_res = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{tok}/bind",
        headers=headers,
        json={"generation": "gen-1"},
    )
    assert bind_res.status_code == 200, bind_res.text
    cg = bind_res.json()["context_generation"]

    # Seq 1: root observation establishes root association.
    seq1 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 1,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 1,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 1),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "running"}}}
                },
            },
        },
    )
    assert seq1.status_code == 202, seq1.text

    # Subcase A: Interruption after receipt commit before child bind, then retry while origin live.
    orig_bind = SqlAlchemyConversationStore.bind_session_action_origin_child

    def fail_bind_with_crash(*_args: Any, **_kwargs: Any) -> bool:
        raise RuntimeError("simulated crash before child bind")

    monkeypatch.setattr(
        SqlAlchemyConversationStore, "bind_session_action_origin_child", fail_bind_with_crash
    )
    seq2_payload = {
        "type": "external_acp_session_report",
        "data": {
            "sequence": 2,
            **delivery,
            "native_epoch": epoch,
            "ingress_sequence": 2,
            "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 2),
            "kind": "association.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": cg,
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": "child-live-recover",
            "parent_session_id": _ROOT_NATIVE,
            "operation": {
                "session_id": "child-live-recover",
                "parent_session_id": _ROOT_NATIVE,
                "patch": {"title": "live-recover"},
            },
            "_omnigent_action_origin": {"token": tok, "agent": None, "generation": "gen-1"},
        },
    }
    with pytest.raises(RuntimeError, match="simulated crash before child bind"):
        await auth_client.post(
            f"/v1/sessions/{root_id}/events", headers=headers, json=seq2_payload
        )

    # Receipt and association are committed, but private child binding is missing.
    live_assoc = conversation_store.get_acp_session_association(
        root_id, epoch, "child-live-recover"
    )
    assert live_assoc is not None
    assert live_assoc["action_origin"] is not None
    assert not conversation_store.list_session_action_origins(root_id)[tok].get("children")

    # Restore bind and retry seq 2 while origin is still live -> completes private child bind.
    monkeypatch.setattr(SqlAlchemyConversationStore, "bind_session_action_origin_child", orig_bind)
    seq2_retry = await auth_client.post(
        f"/v1/sessions/{root_id}/events", headers=headers, json=seq2_payload
    )
    assert seq2_retry.status_code == 202, seq2_retry.text
    seq2_retry_body = seq2_retry.json()
    assert seq2_retry_body["durable"] is True
    assert seq2_retry_body["duplicate"] is True
    assert "origin_bound" not in seq2_retry_body
    live_child_key = acp_standard_child_key(root_id, epoch, "child-live-recover")
    origins_after_live = conversation_store.list_session_action_origins(root_id)
    assert origins_after_live[tok]["children"][live_child_key] == live_assoc["conversation_id"]

    # Subcase B: Crash before child bind, then release origin before retry.
    monkeypatch.setattr(
        SqlAlchemyConversationStore, "bind_session_action_origin_child", fail_bind_with_crash
    )
    seq3_payload = {
        "type": "external_acp_session_report",
        "data": {
            "sequence": 3,
            **delivery,
            "native_epoch": epoch,
            "ingress_sequence": 3,
            "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 3),
            "kind": "association.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": cg,
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": "child-released-recover",
            "parent_session_id": _ROOT_NATIVE,
            "operation": {
                "session_id": "child-released-recover",
                "parent_session_id": _ROOT_NATIVE,
                "patch": {"title": "released-recover"},
            },
            "_omnigent_action_origin": {"token": tok, "agent": None, "generation": "gen-1"},
        },
    }
    with pytest.raises(RuntimeError, match="simulated crash before child bind"):
        await auth_client.post(
            f"/v1/sessions/{root_id}/events", headers=headers, json=seq3_payload
        )

    released_assoc_before = conversation_store.get_acp_session_association(
        root_id, epoch, "child-released-recover"
    )
    assert released_assoc_before is not None
    assert released_assoc_before["action_origin"] is not None

    monkeypatch.setattr(SqlAlchemyConversationStore, "bind_session_action_origin_child", orig_bind)
    assert conversation_store.release_session_action_origin(
        root_id, tok, _RUNNER_ID, "gen-1", _OWNER
    )

    seq3_retry = await auth_client.post(
        f"/v1/sessions/{root_id}/events", headers=headers, json=seq3_payload
    )
    assert seq3_retry.status_code == 202, seq3_retry.text
    seq3_retry_body = seq3_retry.json()
    assert seq3_retry_body["durable"] is True
    assert seq3_retry_body["duplicate"] is True
    assert seq3_retry_body["origin_bound"] is False
    assert seq3_retry_body["child_session_id"] == released_assoc_before["conversation_id"]
    released_assoc_after = conversation_store.get_acp_session_association(
        root_id, epoch, "child-released-recover"
    )
    assert released_assoc_after is not None
    assert released_assoc_after["action_origin"] is None
    assert conversation_store.list_session_action_origins(root_id) == {}

    # Seq 4 still applies contiguously without wedging.
    seq4 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 4,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 4,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 4),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "idle"}}}
                },
            },
        },
    )
    assert seq4.status_code == 202, seq4.text


@pytest.mark.asyncio
async def test_concurrent_exact_replay_preserves_child_when_creator_resumes(
    auth_client: httpx.AsyncClient,
    db_uri: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pausing req 1 after child creation while exact replay commits must not delete the child."""
    import threading

    import omnigent.stores.conversation_store.sqlalchemy_store as sa_store_mod

    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    agent = await create_test_agent(auth_client, user=_OWNER)
    root_id = agent["_session_id"]
    assert conversation_store.set_runner_id(root_id, _RUNNER_ID)

    epoch = "epoch-concurrent-adopt-1"
    delivery = _admit_report_source(
        conversation_store, root_id, runner_id=_RUNNER_ID, native_epoch=epoch
    )
    from omnigent.db.db_models import current_workspace_id

    headers = {"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN}
    tok = "f" * 32
    conversation_store.register_session_action_origin(
        root_id,
        tok,
        {
            "session_id": root_id,
            "workspace_id": current_workspace_id(),
            "agent_id": agent["id"],
            "bundle_location": "/tmp/concurrent-adopt-bundle",
            "agent_provenance": "tenant",
            "operator_authored": False,
            "operator_environment_digest": "env-digest",
            "policy_scope_digest": "policy-digest",
            "mcp_selection_snapshot": {},
            "effective_spec_digest": "spec-digest",
            "actor": _OWNER,
            "runner_id": _RUNNER_ID,
            "turn_id": "turn-concurrent-adopt",
            "permission_mode": "acceptEdits",
            "created_at": 1,
        },
    )
    bind_res = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{tok}/bind",
        headers=headers,
        json={"generation": "gen-1"},
    )
    assert bind_res.status_code == 200, bind_res.text
    cg = bind_res.json()["context_generation"]

    seq1 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 1,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 1,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 1),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "running"}}}
                },
            },
        },
    )
    assert seq1.status_code == 202, seq1.text

    seq2_source = acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 2)
    seq2_payload = {
        "type": "external_acp_session_report",
        "data": {
            "sequence": 2,
            **delivery,
            "native_epoch": epoch,
            "ingress_sequence": 2,
            "source_id": seq2_source,
            "kind": "association.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": cg,
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": "child-concurrent-adopt",
            "parent_session_id": _ROOT_NATIVE,
            "operation": {
                "session_id": "child-concurrent-adopt",
                "parent_session_id": _ROOT_NATIVE,
                "patch": {"title": "concurrent-adopt"},
            },
        },
    }

    reached_verify = threading.Event()
    allow_resume = threading.Event()
    paused_once = {"done": False}
    orig_run_write = sa_store_mod.run_write_transaction

    def intercept_run_write(
        session_maker: Any, name: str, fn: Any, *args: Any, **kwargs: Any
    ) -> Any:
        if name == "verify_or_cleanup_reserved_acp_subagent" and not paused_once["done"]:
            paused_once["done"] = True
            reached_verify.set()
            assert allow_resume.wait(timeout=15.0)
        return orig_run_write(session_maker, name, fn, *args, **kwargs)

    monkeypatch.setattr(sa_store_mod, "run_write_transaction", intercept_run_write)

    req1_task = asyncio.create_task(
        auth_client.post(f"/v1/sessions/{root_id}/events", headers=headers, json=seq2_payload)
    )
    await asyncio.to_thread(reached_verify.wait, 15.0)
    assert reached_verify.is_set()

    # Exact replay adopts the child row created by req 1 and commits apply_acp_session_report.
    req2_res = await auth_client.post(
        f"/v1/sessions/{root_id}/events", headers=headers, json=seq2_payload
    )
    assert req2_res.status_code == 202, req2_res.text
    committed_child_id = req2_res.json()["child_session_id"]
    assert isinstance(committed_child_id, str) and committed_child_id

    # Resume req 1; it must preserve the committed child instead of deleting it.
    allow_resume.set()
    req1_res = await req1_task
    assert req1_res.status_code == 202, req1_res.text
    assert req1_res.json()["child_session_id"] == committed_child_id

    # Committed child and association survive intact, and the pending marker is cleared.
    surviving_conv = conversation_store.get_conversation(committed_child_id)
    assert surviving_conv is not None
    assoc = conversation_store.get_acp_session_association(
        root_id, epoch, "child-concurrent-adopt"
    )
    assert assoc is not None
    assert assoc["conversation_id"] == committed_child_id
    assert conversation_store._get_pending_acp_children(root_id, seq2_source) == []

    # Seq 3 applies contiguously.
    seq3 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 3,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 3,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 3),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "idle"}}}
                },
            },
        },
    )
    assert seq3.status_code == 202, seq3.text


@pytest.mark.asyncio
async def test_skip_retry_completes_orphan_cleanup_after_interruption_post_promotion(
    auth_client: httpx.AsyncClient,
    db_uri: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retrying an idempotent skip after a crash post-promotion still removes the orphan child."""
    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    agent = await create_test_agent(auth_client, user=_OWNER)
    root_id = agent["_session_id"]
    assert conversation_store.set_runner_id(root_id, _RUNNER_ID)

    epoch = "epoch-skip-crash-retry-1"
    delivery = _admit_report_source(
        conversation_store, root_id, runner_id=_RUNNER_ID, native_epoch=epoch
    )
    from omnigent.db.db_models import current_workspace_id

    headers = {"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN}
    tok = "1" * 32
    conversation_store.register_session_action_origin(
        root_id,
        tok,
        {
            "session_id": root_id,
            "workspace_id": current_workspace_id(),
            "agent_id": agent["id"],
            "bundle_location": "/tmp/skip-crash-retry-bundle",
            "agent_provenance": "tenant",
            "operator_authored": False,
            "operator_environment_digest": "env-digest",
            "policy_scope_digest": "policy-digest",
            "mcp_selection_snapshot": {},
            "effective_spec_digest": "spec-digest",
            "actor": _OWNER,
            "runner_id": _RUNNER_ID,
            "turn_id": "turn-skip-crash-retry",
            "permission_mode": "acceptEdits",
            "created_at": 1,
        },
    )
    bind_res = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{tok}/bind",
        headers=headers,
        json={"generation": "gen-1"},
    )
    assert bind_res.status_code == 200, bind_res.text
    cg = bind_res.json()["context_generation"]
    root_conv = conversation_store.get_conversation(root_id)
    assert root_conv is not None and root_conv.agent_id is not None

    seq1 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 1,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 1,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 1),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "running"}}}
                },
            },
        },
    )
    assert seq1.status_code == 202, seq1.text

    seq2_source = acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 2)
    seq2_hash = "b" * 64
    conversation_store.reserve_acp_session_report(
        root_conversation_id=root_id,
        connection_admission_id=delivery["connection_admission_id"],
        runtime_incarnation=delivery["runtime_incarnation"],
        journal_id=delivery["journal_id"],
        journal_sequence=2,
        epoch_ordinal=delivery["epoch_ordinal"],
        native_epoch=epoch,
        ingress_sequence=2,
        source_id=seq2_source,
        payload_hash=seq2_hash,
        context_generation=cg,
        root_native_session_id=_ROOT_NATIVE,
        target_session_id="child-skip-crash",
        parent_session_id=_ROOT_NATIVE,
    )
    orphan_child_id, created_new = conversation_store.create_acp_subagent_conversation_if_reserved(
        root_conversation_id=root_id,
        parent_conversation_id=root_id,
        journal_id=delivery["journal_id"],
        journal_sequence=2,
        source_id=seq2_source,
        payload_hash=seq2_hash,
        subagent_id=acp_standard_child_key(root_id, epoch, "child-skip-crash"),
        title_raw="child-skip-crash",
        description="",
        agent_id=root_conv.agent_id,
        runner_id=root_conv.runner_id,
    )
    assert created_new is True
    assert conversation_store.get_conversation(orphan_child_id) is not None
    assert conversation_store._get_pending_acp_children(root_id, seq2_source) == [orphan_child_id]

    skip_payload = {
        "type": "external_acp_report_skip",
        "data": {
            "sequence": 2,
            **delivery,
            "native_epoch": epoch,
            "ingress_sequence": 2,
            "source_id": seq2_source,
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "kind": "association.patch",
            "target_session_id": "child-skip-crash",
            "status_code": 409,
            "reason": "crash_after_promotion",
        },
    }

    # Interrupt right after tombstone promotion commits, before orphan cleanup runs.
    orig_delete_orphan = SqlAlchemyConversationStore._delete_unreferenced_acp_child_under_lock

    def crash_during_cleanup(*_args: Any, **_kwargs: Any) -> bool:
        raise RuntimeError("simulated crash before orphan child cleanup")

    monkeypatch.setattr(
        SqlAlchemyConversationStore,
        "_delete_unreferenced_acp_child_under_lock",
        staticmethod(crash_during_cleanup),
    )
    with pytest.raises(RuntimeError, match="simulated crash before orphan child cleanup"):
        await auth_client.post(
            f"/v1/sessions/{root_id}/events", headers=headers, json=skip_payload
        )

    # Receipt is tombstoned, while the orphan child and private marker remain for retry.
    assert conversation_store.get_conversation(orphan_child_id) is not None
    assert conversation_store._get_pending_acp_children(root_id, seq2_source) == [orphan_child_id]

    # Restore cleanup and retry the exact same skip -> duplicate 202 finishes orphan removal.
    monkeypatch.setattr(
        SqlAlchemyConversationStore,
        "_delete_unreferenced_acp_child_under_lock",
        staticmethod(orig_delete_orphan),
    )
    retry_res = await auth_client.post(
        f"/v1/sessions/{root_id}/events", headers=headers, json=skip_payload
    )
    assert retry_res.status_code == 202, retry_res.text
    retry_body = retry_res.json()
    assert retry_body["durable"] is True
    assert retry_body["skipped"] is True
    assert retry_body["duplicate"] is True
    assert conversation_store.get_conversation(orphan_child_id) is None
    assert conversation_store._get_pending_acp_children(root_id, seq2_source) == []

    # Interrupt immediately after child row commits (before metadata insertion):
    # the pre-recorded private marker lets the next skip remove the unassociated child.
    import omnigent.stores.conversation_store.sqlalchemy_store as sa_store_mod

    seq3_source = acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 3)
    seq3_hash = "c" * 64
    conversation_store.reserve_acp_session_report(
        root_conversation_id=root_id,
        connection_admission_id=delivery["connection_admission_id"],
        runtime_incarnation=delivery["runtime_incarnation"],
        journal_id=delivery["journal_id"],
        journal_sequence=3,
        epoch_ordinal=delivery["epoch_ordinal"],
        native_epoch=epoch,
        ingress_sequence=3,
        source_id=seq3_source,
        payload_hash=seq3_hash,
        context_generation=cg,
        root_native_session_id=_ROOT_NATIVE,
        target_session_id="child-crash-pre-meta",
        parent_session_id=_ROOT_NATIVE,
    )
    orig_run_write = sa_store_mod.run_write_transaction

    def crash_before_metadata(
        session_maker: Any, name: str, fn: Any, *args: Any, **kwargs: Any
    ) -> Any:
        if name == "insert_acp_subagent_metadata":
            raise RuntimeError("simulated crash immediately after child row commit")
        return orig_run_write(session_maker, name, fn, *args, **kwargs)

    monkeypatch.setattr(sa_store_mod, "run_write_transaction", crash_before_metadata)
    with pytest.raises(RuntimeError, match="simulated crash immediately after child row commit"):
        conversation_store.create_acp_subagent_conversation_if_reserved(
            root_conversation_id=root_id,
            parent_conversation_id=root_id,
            journal_id=delivery["journal_id"],
            journal_sequence=3,
            source_id=seq3_source,
            payload_hash=seq3_hash,
            subagent_id=acp_standard_child_key(root_id, epoch, "child-crash-pre-meta"),
            title_raw="child-crash-pre-meta",
            description="",
            agent_id=root_conv.agent_id,
            runner_id=root_conv.runner_id,
        )
    monkeypatch.setattr(sa_store_mod, "run_write_transaction", orig_run_write)

    pre_meta_children = conversation_store._get_pending_acp_children(root_id, seq3_source)
    assert len(pre_meta_children) == 1
    pre_meta_child_id = pre_meta_children[0]
    assert conversation_store.get_conversation(pre_meta_child_id) is not None

    skip3_res = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_report_skip",
            "data": {
                "sequence": 3,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 3,
                "source_id": seq3_source,
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "kind": "association.patch",
                "target_session_id": "child-crash-pre-meta",
                "status_code": 409,
                "reason": "crash_before_metadata",
            },
        },
    )
    assert skip3_res.status_code == 202, skip3_res.text
    assert conversation_store.get_conversation(pre_meta_child_id) is None
    assert conversation_store._get_pending_acp_children(root_id, seq3_source) == []

    # Lost commit response: child row commits, then ConnectionError raises
    # before run_write_transaction returns; marker stays intact so skip removes it.
    seq4_source = acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 4)
    seq4_hash = "d" * 64
    conversation_store.reserve_acp_session_report(
        root_conversation_id=root_id,
        connection_admission_id=delivery["connection_admission_id"],
        runtime_incarnation=delivery["runtime_incarnation"],
        journal_id=delivery["journal_id"],
        journal_sequence=4,
        epoch_ordinal=delivery["epoch_ordinal"],
        native_epoch=epoch,
        ingress_sequence=4,
        source_id=seq4_source,
        payload_hash=seq4_hash,
        context_generation=cg,
        root_native_session_id=_ROOT_NATIVE,
        target_session_id="child-lost-commit-response",
        parent_session_id=_ROOT_NATIVE,
    )

    def lose_commit_response(
        session_maker: Any, name: str, fn: Any, *args: Any, **kwargs: Any
    ) -> Any:
        result = orig_run_write(session_maker, name, fn, *args, **kwargs)
        if name == "create_acp_subagent_conversation_if_reserved":
            raise ConnectionError("simulated lost commit response after child commit")
        return result

    monkeypatch.setattr(sa_store_mod, "run_write_transaction", lose_commit_response)
    with pytest.raises(ConnectionError, match="simulated lost commit response after child commit"):
        conversation_store.create_acp_subagent_conversation_if_reserved(
            root_conversation_id=root_id,
            parent_conversation_id=root_id,
            journal_id=delivery["journal_id"],
            journal_sequence=4,
            source_id=seq4_source,
            payload_hash=seq4_hash,
            subagent_id=acp_standard_child_key(root_id, epoch, "child-lost-commit-response"),
            title_raw="child-lost-commit-response",
            description="",
            agent_id=root_conv.agent_id,
            runner_id=root_conv.runner_id,
        )
    monkeypatch.setattr(sa_store_mod, "run_write_transaction", orig_run_write)

    lost_commit_children = conversation_store._get_pending_acp_children(root_id, seq4_source)
    assert len(lost_commit_children) == 1
    lost_commit_child_id = lost_commit_children[0]
    assert conversation_store.get_conversation(lost_commit_child_id) is not None

    skip4_res = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_report_skip",
            "data": {
                "sequence": 4,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 4,
                "source_id": seq4_source,
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "kind": "association.patch",
                "target_session_id": "child-lost-commit-response",
                "status_code": 409,
                "reason": "lost_commit_response",
            },
        },
    )
    assert skip4_res.status_code == 202, skip4_res.text
    assert conversation_store.get_conversation(lost_commit_child_id) is None
    assert conversation_store._get_pending_acp_children(root_id, seq4_source) == []

    # Pre-existing adopted child still survives when its reservation is skipped.
    adopted_key = acp_standard_child_key(root_id, epoch, "child-adopted-survives")
    preexisting_conv = conversation_store.create_conversation(
        title=f"child-adopted-survives:{adopted_key}",
        agent_id=root_conv.agent_id,
        parent_conversation_id=root_id,
        runner_id=root_conv.runner_id,
        kind="sub_agent",
        labels={sa_store_mod.ACP_SUBAGENT_ID_LABEL_KEY: adopted_key},
    )
    seq5_source = acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 5)
    seq5_hash = "e" * 64
    conversation_store.reserve_acp_session_report(
        root_conversation_id=root_id,
        connection_admission_id=delivery["connection_admission_id"],
        runtime_incarnation=delivery["runtime_incarnation"],
        journal_id=delivery["journal_id"],
        journal_sequence=5,
        epoch_ordinal=delivery["epoch_ordinal"],
        native_epoch=epoch,
        ingress_sequence=5,
        source_id=seq5_source,
        payload_hash=seq5_hash,
        context_generation=cg,
        root_native_session_id=_ROOT_NATIVE,
        target_session_id="child-adopted-survives",
        parent_session_id=_ROOT_NATIVE,
    )
    adopted_id, adopted_created_new = (
        conversation_store.create_acp_subagent_conversation_if_reserved(
            root_conversation_id=root_id,
            parent_conversation_id=root_id,
            journal_id=delivery["journal_id"],
            journal_sequence=5,
            source_id=seq5_source,
            payload_hash=seq5_hash,
            subagent_id=adopted_key,
            title_raw="child-adopted-survives",
            description="",
            agent_id=root_conv.agent_id,
            runner_id=root_conv.runner_id,
        )
    )
    assert adopted_id == preexisting_conv.id
    assert adopted_created_new is False
    assert conversation_store._get_pending_acp_children(root_id, seq5_source) == []

    skip5_res = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_report_skip",
            "data": {
                "sequence": 5,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 5,
                "source_id": seq5_source,
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "kind": "association.patch",
                "target_session_id": "child-adopted-survives",
                "status_code": 409,
                "reason": "adopted_child_survives",
            },
        },
    )
    assert skip5_res.status_code == 202, skip5_res.text
    assert conversation_store.get_conversation(preexisting_conv.id) is not None

    from omnigent.server.routes._sessions import helpers as session_helpers

    session_created_events: list[str] = []
    orig_publish_created = session_helpers._publish_session_created

    async def capture_session_created(parent_id, child_id, agent_id, store, **kwargs):
        session_created_events.append(child_id)
        await orig_publish_created(parent_id, child_id, agent_id, store, **kwargs)

    monkeypatch.setattr(session_helpers, "_publish_session_created", capture_session_created)

    # Case A: lost response right after conversation-row commit -> retry + exact duplicate.
    seq6_source = acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 6)
    seq6_payload = {
        "type": "external_acp_session_report",
        "data": {
            "sequence": 6,
            **delivery,
            "native_epoch": epoch,
            "ingress_sequence": 6,
            "source_id": seq6_source,
            "kind": "association.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": cg,
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": "child-lost-commit-retry",
            "parent_session_id": _ROOT_NATIVE,
            "operation": {
                "session_id": "child-lost-commit-retry",
                "parent_session_id": _ROOT_NATIVE,
                "patch": {"title": "child-lost-commit-retry", "state": {"state": "running"}},
            },
        },
    }

    monkeypatch.setattr(sa_store_mod, "run_write_transaction", lose_commit_response)
    with pytest.raises(ConnectionError, match="simulated lost commit response after child commit"):
        await auth_client.post(
            f"/v1/sessions/{root_id}/events", headers=headers, json=seq6_payload
        )
    monkeypatch.setattr(sa_store_mod, "run_write_transaction", orig_run_write)

    retry_pending_children = conversation_store._get_pending_acp_children(root_id, seq6_source)
    assert len(retry_pending_children) == 1
    retry_child_id = retry_pending_children[0]
    assert conversation_store.get_conversation(retry_child_id) is not None
    assert conversation_store._get_meta(retry_child_id) is None

    retry_assoc_res = await auth_client.post(
        f"/v1/sessions/{root_id}/events", headers=headers, json=seq6_payload
    )
    assert retry_assoc_res.status_code == 202, retry_assoc_res.text
    retry_assoc_body = retry_assoc_res.json()
    assert retry_assoc_body["durable"] is True
    assert retry_assoc_body["child_session_id"] == retry_child_id

    dup6_res = await auth_client.post(
        f"/v1/sessions/{root_id}/events", headers=headers, json=seq6_payload
    )
    assert dup6_res.status_code == 202, dup6_res.text
    assert dup6_res.json()["duplicate"] is True
    assert dup6_res.json()["child_session_id"] == retry_child_id

    initialized_meta = conversation_store._get_meta(retry_child_id)
    assert initialized_meta is not None
    assert initialized_meta.runner_id == _RUNNER_ID
    assert initialized_meta.sub_agent_name == "child-lost-commit-retry"
    initialized_child = conversation_store.get_conversation(retry_child_id)
    assert initialized_child is not None
    assert initialized_child.kind == "sub_agent"
    assert initialized_child.runner_id == _RUNNER_ID
    assert conversation_store._get_pending_acp_children(root_id, seq6_source) == []
    assert session_created_events == [retry_child_id]
    delegated_after_seq6 = [
        item.data.resource_id
        for item in conversation_store.list_items(root_id).data
        if getattr(item.data, "event_type", None) == "session.subagent.delegated"
    ]
    assert delegated_after_seq6 == [retry_child_id]

    # Case B: lost response right after metadata commit (before apply_acp_session_report)
    # -> retry + exact duplicate still publishes exactly one session.created and activity link.
    seq7_source = acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 7)
    seq7_payload = {
        "type": "external_acp_session_report",
        "data": {
            "sequence": 7,
            **delivery,
            "native_epoch": epoch,
            "ingress_sequence": 7,
            "source_id": seq7_source,
            "kind": "association.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": cg,
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": "child-lost-meta-commit-retry",
            "parent_session_id": _ROOT_NATIVE,
            "operation": {
                "session_id": "child-lost-meta-commit-retry",
                "parent_session_id": _ROOT_NATIVE,
                "patch": {"title": "child-lost-meta-commit-retry", "state": {"state": "running"}},
            },
        },
    }

    def lose_meta_commit_response(
        session_maker: Any, name: str, fn: Any, *args: Any, **kwargs: Any
    ) -> Any:
        result = orig_run_write(session_maker, name, fn, *args, **kwargs)
        if name == "insert_acp_subagent_metadata":
            raise ConnectionError("simulated lost response after metadata commit")
        return result

    monkeypatch.setattr(sa_store_mod, "run_write_transaction", lose_meta_commit_response)
    with pytest.raises(ConnectionError, match="simulated lost response after metadata commit"):
        await auth_client.post(
            f"/v1/sessions/{root_id}/events", headers=headers, json=seq7_payload
        )
    monkeypatch.setattr(sa_store_mod, "run_write_transaction", orig_run_write)

    meta_pending_children = conversation_store._get_pending_acp_children(root_id, seq7_source)
    assert len(meta_pending_children) == 1
    meta_child_id = meta_pending_children[0]
    assert conversation_store.get_conversation(meta_child_id) is not None
    assert conversation_store._get_meta(meta_child_id) is not None
    assert session_created_events == [retry_child_id]

    retry_meta_res = await auth_client.post(
        f"/v1/sessions/{root_id}/events", headers=headers, json=seq7_payload
    )
    assert retry_meta_res.status_code == 202, retry_meta_res.text
    assert retry_meta_res.json()["durable"] is True
    assert retry_meta_res.json()["child_session_id"] == meta_child_id

    dup7_res = await auth_client.post(
        f"/v1/sessions/{root_id}/events", headers=headers, json=seq7_payload
    )
    assert dup7_res.status_code == 202, dup7_res.text
    assert dup7_res.json()["duplicate"] is True
    assert dup7_res.json()["child_session_id"] == meta_child_id

    meta_child_meta = conversation_store._get_meta(meta_child_id)
    assert meta_child_meta is not None
    assert meta_child_meta.runner_id == _RUNNER_ID
    assert meta_child_meta.sub_agent_name == "child-lost-meta-commit-retry"
    assert conversation_store._get_pending_acp_children(root_id, seq7_source) == []
    assert session_created_events == [retry_child_id, meta_child_id]
    delegated_after_seq7 = [
        item.data.resource_id
        for item in conversation_store.list_items(root_id).data
        if getattr(item.data, "event_type", None) == "session.subagent.delegated"
    ]
    assert delegated_after_seq7 == [retry_child_id, meta_child_id]

    # Case C: two identical reports start before either applies; pause the first
    # after apply commits but before marker cleanup, let the duplicate finish,
    # then resume the first -> both return 202 and publish once.
    seq8_source = acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 8)
    seq8_payload = {
        "type": "external_acp_session_report",
        "data": {
            "sequence": 8,
            **delivery,
            "native_epoch": epoch,
            "ingress_sequence": 8,
            "source_id": seq8_source,
            "kind": "association.patch",
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": root_id,
            "context_generation": cg,
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": "child-concurrent-dup-claim",
            "parent_session_id": _ROOT_NATIVE,
            "operation": {
                "session_id": "child-concurrent-dup-claim",
                "parent_session_id": _ROOT_NATIVE,
                "patch": {"title": "child-concurrent-dup-claim", "state": {"state": "running"}},
            },
        },
    }

    both_reserved = threading.Barrier(2, timeout=5)
    first_paused_before_clear = threading.Event()
    resume_first_clear = threading.Event()
    orig_reserve = SqlAlchemyConversationStore.reserve_acp_session_report
    orig_clear_pending = SqlAlchemyConversationStore._clear_pending_acp_child

    def sync_reserve(self_store, *args: Any, **kwargs: Any) -> Any:
        result = orig_reserve(self_store, *args, **kwargs)
        if kwargs.get("source_id") == seq8_source:
            both_reserved.wait()
        return result

    def pause_before_clear(
        self_store,
        root_conv_id: str,
        src_id: str,
        *,
        expected_child_id: str | None = None,
    ) -> list[str]:
        if src_id == seq8_source and expected_child_id is None:
            first_paused_before_clear.set()
            assert resume_first_clear.wait(timeout=5)
        return orig_clear_pending(
            self_store, root_conv_id, src_id, expected_child_id=expected_child_id
        )

    monkeypatch.setattr(SqlAlchemyConversationStore, "reserve_acp_session_report", sync_reserve)
    monkeypatch.setattr(
        SqlAlchemyConversationStore, "_clear_pending_acp_child", pause_before_clear
    )
    req1_task = asyncio.create_task(
        auth_client.post(f"/v1/sessions/{root_id}/events", headers=headers, json=seq8_payload)
    )
    req2_task = asyncio.create_task(
        auth_client.post(f"/v1/sessions/{root_id}/events", headers=headers, json=seq8_payload)
    )
    assert await asyncio.to_thread(first_paused_before_clear.wait, 5)
    # Wait for the duplicate request to finish while the winning apply is paused before clear.
    done, pending = await asyncio.wait(
        {req1_task, req2_task}, timeout=5, return_when=asyncio.FIRST_COMPLETED
    )
    assert len(done) == 1 and len(pending) == 1
    dup_task = next(iter(done))
    winner_task = next(iter(pending))
    dup_res = await dup_task
    assert dup_res.status_code == 202, dup_res.text
    assert dup_res.json()["duplicate"] is True
    dup_child_id = dup_res.json()["child_session_id"]

    # Duplicate did not steal the pending marker.
    assert conversation_store._get_pending_acp_children(root_id, seq8_source) == [dup_child_id]

    resume_first_clear.set()
    winner_res = await winner_task
    monkeypatch.setattr(SqlAlchemyConversationStore, "reserve_acp_session_report", orig_reserve)
    monkeypatch.setattr(
        SqlAlchemyConversationStore, "_clear_pending_acp_child", orig_clear_pending
    )
    assert winner_res.status_code == 202, winner_res.text
    assert winner_res.json()["child_session_id"] == dup_child_id
    assert conversation_store._get_pending_acp_children(root_id, seq8_source) == []
    assert session_created_events == [retry_child_id, meta_child_id, dup_child_id]
    delegated_after_seq8 = [
        item.data.resource_id
        for item in conversation_store.list_items(root_id).data
        if getattr(item.data, "event_type", None) == "session.subagent.delegated"
    ]
    assert delegated_after_seq8 == [retry_child_id, meta_child_id, dup_child_id]

    # Seq 9 applies contiguously.
    seq9 = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 9,
                **delivery,
                "native_epoch": epoch,
                "ingress_sequence": 9,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch, 9),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "idle"}}}
                },
            },
        },
    )
    assert seq9.status_code == 202, seq9.text


@pytest.mark.asyncio
async def test_released_origin_accepts_vit_background_and_backlog_associations_without_privileges(
    auth_client: httpx.AsyncClient,
    db_uri: str,
    tmp_path: Path,
) -> None:
    """After origin release, vit/background/backlog associations apply with origin_bound=False."""
    from omnigent.db.db_models import current_workspace_id
    from omnigent.server.session_action_origins import (
        ACTION_ORIGIN_GENERATION_FIELD,
        ACTION_ORIGIN_TOKEN_FIELD,
    )

    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    agent = await create_test_agent(auth_client, user=_OWNER)
    root_id = agent["_session_id"]
    assert conversation_store.set_runner_id(root_id, _RUNNER_ID)
    epoch = "epoch-released-associations"
    delivery = _admit_report_source(conversation_store, root_id, native_epoch=epoch)
    tok1 = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
    conversation_store.register_session_action_origin(
        root_id,
        tok1,
        {
            "session_id": root_id,
            "workspace_id": current_workspace_id(),
            "agent_id": agent["id"],
            "bundle_location": "/tmp/released-assoc-bundle",
            "agent_provenance": "tenant",
            "operator_authored": False,
            "operator_environment_digest": "env-digest",
            "policy_scope_digest": "policy-digest",
            "mcp_selection_snapshot": {},
            "effective_spec_digest": "spec-digest",
            "actor": _OWNER,
            "runner_id": _RUNNER_ID,
            "turn_id": "turn-1",
        },
    )
    headers = {"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN}
    bind_res = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{tok1}/bind",
        headers=headers,
        json={"generation": "gen-1"},
    )
    assert bind_res.status_code == 200, bind_res.text
    cg1 = bind_res.json()["context_generation"]

    def _post_report(
        seq: int, kind: str, target: str, parent: str | None, op: dict[str, Any], **extra: Any
    ):
        return auth_client.post(
            f"/v1/sessions/{root_id}/events",
            headers=headers,
            json={
                "type": "external_acp_session_report",
                "data": {
                    "sequence": seq,
                    **delivery,
                    "native_epoch": epoch,
                    "ingress_sequence": seq,
                    "source_id": acp_standard_report_source_id(
                        _SERVER_IDENTITY, root_id, epoch, seq
                    ),
                    "kind": kind,
                    "server_identity": _SERVER_IDENTITY,
                    "root_conversation_id": root_id,
                    "context_generation": extra.pop("context_generation", cg1),
                    "root_native_session_id": _ROOT_NATIVE,
                    "target_session_id": target,
                    "parent_session_id": parent,
                    "operation": op,
                    **extra,
                },
            },
        )

    seq1 = await _post_report(
        1,
        "observation.patch",
        _ROOT_NATIVE,
        None,
        {"observation": {"state": {"present": True, "value": {"state": "running"}}}},
    )
    assert seq1.status_code == 202, seq1.text

    # Bind one child to live tok1 and a second child to live tok2 (same context generation)
    # so we can verify degraded post-release updates clear only the matching stale token.
    live_origin = {"token": tok1, "agent": None, "generation": "gen-1"}
    seq2_live = await _post_report(
        2,
        "association.patch",
        "child-bound-before-release",
        _ROOT_NATIVE,
        {
            "session_id": "child-bound-before-release",
            "parent_session_id": _ROOT_NATIVE,
            "patch": {"title": "initially-live"},
        },
        _omnigent_action_origin=live_origin,
    )
    assert seq2_live.status_code == 202, seq2_live.text
    assert seq2_live.json().get("origin_bound", True) is True
    live_assoc = conversation_store.get_acp_session_association(
        root_id, epoch, "child-bound-before-release"
    )
    assert live_assoc is not None and live_assoc["action_origin"]["token"] == tok1

    tok2 = "b" * 32
    conversation_store.register_session_action_origin(
        root_id,
        tok2,
        {
            "session_id": root_id,
            "workspace_id": current_workspace_id(),
            "agent_id": agent["id"],
            "bundle_location": "/tmp/released-assoc-bundle",
            "agent_provenance": "tenant",
            "operator_authored": False,
            "operator_environment_digest": "env-digest",
            "policy_scope_digest": "policy-digest",
            "mcp_selection_snapshot": {},
            "effective_spec_digest": "spec-digest",
            "actor": _OWNER,
            "runner_id": _RUNNER_ID,
            "turn_id": "turn-2",
        },
    )
    bind2_res = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{tok2}/bind",
        headers=headers,
        json={"generation": "gen-1"},
    )
    assert bind2_res.status_code == 200, bind2_res.text
    assert bind2_res.json()["context_generation"] == cg1
    live_origin_2 = {"token": tok2, "agent": None, "generation": "gen-1"}
    seq3_live = await _post_report(
        3,
        "association.patch",
        "child-unrelated-live",
        _ROOT_NATIVE,
        {
            "session_id": "child-unrelated-live",
            "parent_session_id": _ROOT_NATIVE,
            "patch": {"title": "live-tok2"},
        },
        _omnigent_action_origin=live_origin_2,
    )
    assert seq3_live.status_code == 202, seq3_live.text
    assert seq3_live.json().get("origin_bound", True) is True

    # Settle Turn 1 and release tok1 (tok2 remains live).
    assert conversation_store.release_session_action_origin(
        root_id, tok1, _RUNNER_ID, "gen-1", _OWNER
    )
    released_origin = {"token": tok1, "agent": None, "generation": "gen-1"}

    # Degraded post-settlement update to child-bound-before-release clears matching tok1.
    seq4_degraded = await _post_report(
        4,
        "association.patch",
        "child-bound-before-release",
        _ROOT_NATIVE,
        {
            "session_id": "child-bound-before-release",
            "parent_session_id": _ROOT_NATIVE,
            "patch": {"title": "updated-after-release"},
        },
        _omnigent_action_origin=released_origin,
    )
    assert seq4_degraded.status_code == 202, seq4_degraded.text
    assert seq4_degraded.json()["origin_bound"] is False
    cleared_assoc = conversation_store.get_acp_session_association(
        root_id, epoch, "child-bound-before-release"
    )
    assert cleared_assoc is not None and cleared_assoc["action_origin"] is None

    # Degraded update carrying tok1 targeting child-unrelated-live must NOT clear live tok2.
    seq5_unrelated = await _post_report(
        5,
        "association.patch",
        "child-unrelated-live",
        _ROOT_NATIVE,
        {
            "session_id": "child-unrelated-live",
            "parent_session_id": _ROOT_NATIVE,
            "patch": {"title": "updated-with-tok1"},
        },
        _omnigent_action_origin=released_origin,
    )
    assert seq5_unrelated.status_code == 202, seq5_unrelated.text
    unrelated_assoc = conversation_store.get_acp_session_association(
        root_id, epoch, "child-unrelated-live"
    )
    assert unrelated_assoc is not None and unrelated_assoc["action_origin"]["token"] == tok2

    # Replaying that already-applied update (lost response) must still preserve live tok2.
    seq5_unrelated_dup = await _post_report(
        5,
        "association.patch",
        "child-unrelated-live",
        _ROOT_NATIVE,
        {
            "session_id": "child-unrelated-live",
            "parent_session_id": _ROOT_NATIVE,
            "patch": {"title": "updated-with-tok1"},
        },
        _omnigent_action_origin=released_origin,
    )
    assert seq5_unrelated_dup.status_code == 202, seq5_unrelated_dup.text
    assert seq5_unrelated_dup.json()["duplicate"] is True
    unrelated_assoc_after_dup = conversation_store.get_acp_session_association(
        root_id, epoch, "child-unrelated-live"
    )
    assert (
        unrelated_assoc_after_dup is not None
        and unrelated_assoc_after_dup["action_origin"]["token"] == tok2
    )

    # (a) Vit-started originless association.patch succeeds.
    seq2 = await _post_report(
        6,
        "association.patch",
        "child-vit",
        _ROOT_NATIVE,
        {"session_id": "child-vit", "parent_session_id": _ROOT_NATIVE, "patch": {"title": "vit"}},
    )
    assert seq2.status_code == 202, seq2.text

    # (b) Background and nested subagents carrying released tok1 get origin_bound=False.
    seq3 = await _post_report(
        7,
        "association.patch",
        "child-bg",
        _ROOT_NATIVE,
        {"session_id": "child-bg", "parent_session_id": _ROOT_NATIVE, "patch": {"title": "bg"}},
        _omnigent_action_origin=released_origin,
    )
    assert seq3.status_code == 202, seq3.text
    assert seq3.json()["origin_bound"] is False
    bg_assoc = conversation_store.get_acp_session_association(root_id, epoch, "child-bg")
    assert bg_assoc is not None and bg_assoc["action_origin"] is None

    seq4 = await _post_report(
        8,
        "association.patch",
        "grandchild-bg",
        "child-bg",
        {
            "session_id": "grandchild-bg",
            "parent_session_id": "child-bg",
            "patch": {"title": "nested"},
        },
        _omnigent_action_origin=released_origin,
    )
    assert seq4.status_code == 202, seq4.text
    assert seq4.json()["origin_bound"] is False
    gc_assoc = conversation_store.get_acp_session_association(root_id, epoch, "grandchild-bg")
    assert gc_assoc is not None and gc_assoc["action_origin"] is None

    # (c) Replayed-backlog association.patch succeeds and duplicate replay stays idempotent.
    seq5 = await _post_report(
        9,
        "association.patch",
        "child-backlog",
        _ROOT_NATIVE,
        {
            "session_id": "child-backlog",
            "parent_session_id": _ROOT_NATIVE,
            "patch": {"title": "backlog"},
        },
        _omnigent_action_origin=released_origin,
    )
    assert seq5.status_code == 202, seq5.text
    assert seq5.json()["origin_bound"] is False
    seq5_dup = await _post_report(
        9,
        "association.patch",
        "child-backlog",
        _ROOT_NATIVE,
        {
            "session_id": "child-backlog",
            "parent_session_id": _ROOT_NATIVE,
            "patch": {"title": "backlog"},
        },
        _omnigent_action_origin=released_origin,
    )
    assert seq5_dup.status_code == 202, seq5_dup.text
    assert seq5_dup.json()["duplicate"] is True
    assert seq5_dup.json()["origin_bound"] is False

    # Detached privileged action calls with released tok1 still fail closed (403).
    detached_eval = await auth_client.post(
        f"/v1/sessions/{root_id}/policies/evaluate",
        headers=headers,
        json={
            "event": {"type": "tool_call", "data": {"name": "read_file", "arguments": {}}},
            ACTION_ORIGIN_TOKEN_FIELD: tok1,
            ACTION_ORIGIN_GENERATION_FIELD: "gen-1",
        },
    )
    assert detached_eval.status_code == 403, detached_eval.text

    # Unknown token, wrong generation, wrong context_generation, and wrong principal fail 403.
    for bad_origin, bad_cg, bad_user in (
        ({"token": "e" * 32, "agent": None, "generation": "gen-1"}, cg1, _OWNER),
        ({"token": tok1, "agent": None, "generation": "wrong-gen"}, cg1, _OWNER),
        (released_origin, "wrong-cg", _OWNER),
        (released_origin, cg1, "other@example.com"),
    ):
        rejected = await auth_client.post(
            f"/v1/sessions/{root_id}/events",
            headers={"X-Forwarded-Email": bad_user, RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN},
            json={
                "type": "external_acp_session_report",
                "data": {
                    "sequence": 10,
                    **delivery,
                    "native_epoch": epoch,
                    "ingress_sequence": 10,
                    "source_id": acp_standard_report_source_id(
                        _SERVER_IDENTITY, root_id, epoch, 10
                    ),
                    "kind": "association.patch",
                    "server_identity": _SERVER_IDENTITY,
                    "root_conversation_id": root_id,
                    "context_generation": bad_cg,
                    "root_native_session_id": _ROOT_NATIVE,
                    "target_session_id": "child-bad",
                    "parent_session_id": _ROOT_NATIVE,
                    "operation": {
                        "session_id": "child-bad",
                        "parent_session_id": _ROOT_NATIVE,
                        "patch": {"title": "bad"},
                    },
                    "_omnigent_action_origin": bad_origin,
                },
            },
        )
        assert rejected.status_code == 403, (bad_origin, bad_cg, bad_user, rejected.text)

    # Contiguity remains intact: seq 10 root idle applies cleanly.
    seq6 = await _post_report(
        10,
        "observation.patch",
        _ROOT_NATIVE,
        None,
        {"observation": {"state": {"present": True, "value": {"state": "idle"}}}},
    )
    assert seq6.status_code == 202, seq6.text


@pytest.mark.asyncio
async def test_runner_rebind_accepts_historical_and_prerollover_association_rejects_new_epoch(
    auth_client: httpx.AsyncClient,
    db_uri: str,
    tmp_path: Path,
) -> None:
    """Rebind replays prior-runner associations on historical/pre-rollover epochs only."""
    from types import SimpleNamespace

    from omnigent.db.db_models import current_workspace_id
    from omnigent.server.runner_tunnel_auth import token_bound_runner_id

    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    agent = await create_test_agent(auth_client, user=_OWNER)
    root_id = agent["_session_id"]
    runner1_token = _RUNNER_TOKEN
    runner1_id = _RUNNER_ID
    runner2_token = "rebind-runner-2-tunnel-token"
    runner2_id = token_bound_runner_id(runner2_token)
    assert conversation_store.set_runner_id(root_id, runner1_id)

    delivery_r1 = _admit_report_source(
        conversation_store, root_id, runner_id=runner1_id, native_epoch="epoch-rebind-1"
    )
    tok1 = "11223344556677889900aabbccddeeff"
    conversation_store.register_session_action_origin(
        root_id,
        tok1,
        {
            "session_id": root_id,
            "workspace_id": current_workspace_id(),
            "agent_id": agent["id"],
            "bundle_location": "/tmp/rebind-bundle",
            "agent_provenance": "tenant",
            "operator_authored": False,
            "operator_environment_digest": "env-digest",
            "policy_scope_digest": "policy-digest",
            "mcp_selection_snapshot": {},
            "effective_spec_digest": "spec-digest",
            "actor": _OWNER,
            "runner_id": runner1_id,
            "turn_id": "turn-r1",
        },
    )
    r1_headers = {"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner1_token}
    bind1 = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{tok1}/bind",
        headers=r1_headers,
        json={"generation": "gen-r1"},
    )
    assert bind1.status_code == 200, bind1.text
    cg1 = bind1.json()["context_generation"]

    # Rebind root session to runner 2 before epoch rollover (epoch-rebind-1, ordinal 1).
    conversation_store.replace_runner_id(root_id, runner2_id, expected_runner_id=runner1_id)
    conn_id_r2 = _server_connection_id(f"rebind:{root_id}")
    attempt_r2 = conversation_store.prepare_acp_report_connection_attempt(
        root_id, runner2_id, _OWNER, conn_id_r2
    )
    conversation_store.admit_acp_report_connection(
        attempt_r2,
        SimpleNamespace(
            runner_id=runner2_id,
            owner=_OWNER,
            server_connection_id=conn_id_r2,
            superseded=False,
        ),
    )
    journal_id = delivery_r1["journal_id"]
    conversation_store.admit_acp_report_owner(root_id, attempt_r2, 2, journal_id)
    conversation_store.activate_acp_report_epoch(
        root_id, attempt_r2, 2, journal_id, "epoch-rebind-1", 1
    )
    r2_headers = {"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner2_token}
    r1_origin = {"token": tok1, "agent": None, "generation": "gen-r1"}

    # 1. Pre-rollover first epoch accepts R1 association replay with origin_bound=False.
    pre_rollover = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=r2_headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 1,
                "connection_admission_id": attempt_r2,
                "runtime_incarnation": 2,
                "journal_id": journal_id,
                "epoch_ordinal": 1,
                "native_epoch": "epoch-rebind-1",
                "ingress_sequence": 1,
                "source_id": acp_standard_report_source_id(
                    _SERVER_IDENTITY, root_id, "epoch-rebind-1", 1
                ),
                "kind": "association.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": "child-prerollover",
                "parent_session_id": _ROOT_NATIVE,
                "operation": {
                    "session_id": "child-prerollover",
                    "parent_session_id": _ROOT_NATIVE,
                    "patch": {"title": "prerollover"},
                },
                "_omnigent_action_origin": r1_origin,
            },
        },
    )
    assert pre_rollover.status_code == 202, pre_rollover.text
    assert pre_rollover.json()["origin_bound"] is False
    pre_assoc = conversation_store.get_acp_session_association(
        root_id, "epoch-rebind-1", "child-prerollover"
    )
    assert pre_assoc is not None and pre_assoc["action_origin"] is None

    # Roll over to epoch-rebind-2 (ordinal 2) under runner 2.
    conversation_store.activate_acp_report_epoch(
        root_id, attempt_r2, 2, journal_id, "epoch-rebind-2", 2
    )

    # 2. Historical epoch-rebind-1 backlog replay still succeeds with origin_bound=False.
    historical_replay = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=r2_headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 2,
                "connection_admission_id": attempt_r2,
                "runtime_incarnation": 2,
                "journal_id": journal_id,
                "epoch_ordinal": 1,
                "native_epoch": "epoch-rebind-1",
                "ingress_sequence": 2,
                "source_id": acp_standard_report_source_id(
                    _SERVER_IDENTITY, root_id, "epoch-rebind-1", 2
                ),
                "kind": "association.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": "child-historical",
                "parent_session_id": _ROOT_NATIVE,
                "operation": {
                    "session_id": "child-historical",
                    "parent_session_id": _ROOT_NATIVE,
                    "patch": {"title": "historical"},
                },
                "_omnigent_action_origin": r1_origin,
            },
        },
    )
    assert historical_replay.status_code == 202, historical_replay.text
    assert historical_replay.json()["origin_bound"] is False

    # Persisted epoch admission lineage records R1 on epoch-rebind-1 and R2 on epoch-rebind-2
    # and stays private (stripped from public Conversation.session_state).
    from omnigent.acp_extensions import ACP_EPOCH_ADMISSIONS_STATE_KEY

    adm1 = conversation_store.get_acp_report_epoch_admission(root_id, "epoch-rebind-1")
    adm2 = conversation_store.get_acp_report_epoch_admission(root_id, "epoch-rebind-2")
    assert adm1 is not None and adm1["runner_id"] == runner1_id
    assert adm2 is not None and adm2["runner_id"] == runner2_id
    public_conv = conversation_store.get_conversation(root_id)
    assert public_conv is not None
    assert ACP_EPOCH_ADMISSIONS_STATE_KEY not in (public_conv.session_state or {})

    # 3. Initialize newly rolled-over active epoch-rebind-2 with a root association carrying
    # matching context_generation (cg1); targeting it with R1's origin must STILL fail 403
    # because persisted admission lineage proves epoch-rebind-2 was activated by R2.
    init_new_epoch = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=r2_headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 3,
                "connection_admission_id": attempt_r2,
                "runtime_incarnation": 2,
                "journal_id": journal_id,
                "epoch_ordinal": 2,
                "native_epoch": "epoch-rebind-2",
                "ingress_sequence": 1,
                "source_id": acp_standard_report_source_id(
                    _SERVER_IDENTITY, root_id, "epoch-rebind-2", 1
                ),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "idle"}}}
                },
            },
        },
    )
    assert init_new_epoch.status_code == 202, init_new_epoch.text
    root_epoch2 = conversation_store.get_acp_session_association(
        root_id, "epoch-rebind-2", _ROOT_NATIVE
    )
    assert root_epoch2 is not None and root_epoch2["context_generation"] == cg1

    new_epoch_rejected = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=r2_headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 4,
                "connection_admission_id": attempt_r2,
                "runtime_incarnation": 2,
                "journal_id": journal_id,
                "epoch_ordinal": 2,
                "native_epoch": "epoch-rebind-2",
                "ingress_sequence": 2,
                "source_id": acp_standard_report_source_id(
                    _SERVER_IDENTITY, root_id, "epoch-rebind-2", 2
                ),
                "kind": "association.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": "child-new-epoch",
                "parent_session_id": _ROOT_NATIVE,
                "operation": {
                    "session_id": "child-new-epoch",
                    "parent_session_id": _ROOT_NATIVE,
                    "patch": {"title": "disallowed"},
                },
                "_omnigent_action_origin": r1_origin,
            },
        },
    )
    assert new_epoch_rejected.status_code == 403, new_epoch_rejected.text

    # 4. Atomic lineage write: if lineage persistence fails mid-activation, the epoch row
    # itself rolls back rather than committing an epoch without runner lineage.
    orig_write_lineage = conversation_store._write_acp_report_epoch_admission_in_session

    def _fail_lineage(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("simulated lineage write crash")

    conversation_store._write_acp_report_epoch_admission_in_session = (  # type: ignore[method-assign]
        _fail_lineage
    )
    try:
        with pytest.raises(RuntimeError, match="simulated lineage write crash"):
            conversation_store.activate_acp_report_epoch(
                root_id,
                connection_admission_id=attempt_r2,
                runtime_incarnation=2,
                journal_id=journal_id,
                epoch_ordinal=3,
                native_epoch="epoch-rebind-3",
            )
    finally:
        conversation_store._write_acp_report_epoch_admission_in_session = (  # type: ignore[method-assign]
            orig_write_lineage
        )
    assert conversation_store.get_acp_report_epoch_admission(root_id, "epoch-rebind-3") is None
    from sqlalchemy import select

    from omnigent.db.db_models import SqlAcpReportEpoch, SqlConversationMetadata
    from omnigent.stores.conversation_store.sqlalchemy_store import (
        _decode_session_state_private,
        _encode_session_state,
    )

    with conversation_store._conv_session("verify_epoch_rollback") as sess:
        assert (
            sess.scalar(
                select(SqlAcpReportEpoch).where(
                    SqlAcpReportEpoch.workspace_id == current_workspace_id(),
                    SqlAcpReportEpoch.root_conversation_id == root_id,
                    SqlAcpReportEpoch.native_epoch == "epoch-rebind-3",
                )
            )
            is None
        )

    # 5. If an epoch row exists without lineage, cross-runner replay on the current epoch
    # fails closed (403) and retrying activation from a different runner NEVER backfills
    # or mislabels the already-created epoch's activating runner.
    with conversation_store._session_immediate("drop_epoch2_lineage") as meta_sess:
        meta = meta_sess.get(SqlConversationMetadata, (current_workspace_id(), root_id))
        assert meta is not None
        st, todos, origins = _decode_session_state_private(meta.session_state)
        admissions = dict(st.get(ACP_EPOCH_ADMISSIONS_STATE_KEY) or {})
        admissions.pop("epoch-rebind-2", None)
        st[ACP_EPOCH_ADMISSIONS_STATE_KEY] = admissions
        meta.session_state = _encode_session_state(st, todos, origins)
    assert conversation_store.get_acp_report_epoch_admission(root_id, "epoch-rebind-2") is None
    missing_lineage_rejected = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=r2_headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 4,
                "connection_admission_id": attempt_r2,
                "runtime_incarnation": 2,
                "journal_id": journal_id,
                "epoch_ordinal": 2,
                "native_epoch": "epoch-rebind-2",
                "ingress_sequence": 2,
                "source_id": acp_standard_report_source_id(
                    _SERVER_IDENTITY, root_id, "epoch-rebind-2", 2
                ),
                "kind": "association.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": "child-missing-lineage",
                "parent_session_id": _ROOT_NATIVE,
                "operation": {
                    "session_id": "child-missing-lineage",
                    "parent_session_id": _ROOT_NATIVE,
                    "patch": {"title": "disallowed"},
                },
                "_omnigent_action_origin": r1_origin,
            },
        },
    )
    assert missing_lineage_rejected.status_code == 403, missing_lineage_rejected.text

    # Re-admit R1 on the journal and retry activation on already-created epoch-rebind-2:
    # lineage must NOT be mislabeled as R1.
    assert conversation_store.replace_runner_id(root_id, runner1_id, expected_runner_id=runner2_id)
    conn_id_r1_retry = _server_connection_id(f"rebind-r1-retry:{root_id}")
    attempt_r1_retry = conversation_store.prepare_acp_report_connection_attempt(
        root_id, runner1_id, _OWNER, conn_id_r1_retry
    )
    conversation_store.admit_acp_report_connection(
        attempt_r1_retry,
        SimpleNamespace(
            runner_id=runner1_id,
            owner=_OWNER,
            server_connection_id=conn_id_r1_retry,
            superseded=False,
        ),
    )
    conversation_store.admit_acp_report_owner(root_id, attempt_r1_retry, 3, journal_id)
    conversation_store.activate_acp_report_epoch(
        root_id, attempt_r1_retry, 3, journal_id, "epoch-rebind-2", 2
    )
    assert conversation_store.get_acp_report_epoch_admission(root_id, "epoch-rebind-2") is None

    # 6. Real two-SQLite-database split-DB verification: lineage is written ONLY
    # post-commit by the unique SqlAcpReportEpoch insert winner. A stale runner A
    # pausing before commit and resuming AFTER winner B commits and writes lineage
    # cannot overwrite B's lineage, an interrupted post-commit lineage write fails
    # closed on current-epoch cross-runner replays without backfill on retry, and
    # authenticated replay requests pass a positive control on R1's own epoch.
    import threading
    import uuid

    from fastapi import FastAPI

    from omnigent.server.session_action_origins import (
        verify_journal_bound_association_origin,
    )

    split_meta_uri = f"sqlite:///{tmp_path / 'split_meta.db'}"
    split_conv_uri = f"sqlite:///{tmp_path / 'split_conv.db'}"
    split_store = SqlAlchemyConversationStore(
        split_meta_uri,
        split_conv_uri,
        artifact_store=LocalArtifactStore(str(tmp_path / "split_artifacts")),
    )
    assert split_store._conv_engine is not split_store._engine
    try:
        split_root_id = split_store.create_conversation(
            kind="default",
            title="split-db rebind race",
            runner_id=runner1_id,
        ).id
        split_journal_id = uuid.uuid4().hex
        split_conn_r1 = _server_connection_id(f"split-r1:{split_root_id}")
        split_attempt_r1 = split_store.prepare_acp_report_connection_attempt(
            split_root_id, runner1_id, _OWNER, split_conn_r1
        )
        split_store.admit_acp_report_connection(
            split_attempt_r1,
            SimpleNamespace(
                runner_id=runner1_id,
                owner=_OWNER,
                server_connection_id=split_conn_r1,
                superseded=False,
            ),
        )
        split_store.admit_acp_report_owner(split_root_id, split_attempt_r1, 1, split_journal_id)
        split_store.activate_acp_report_epoch(
            split_root_id, split_attempt_r1, 1, split_journal_id, "epoch-split-1", 1
        )
        split_tok_r1 = uuid.uuid4().hex
        split_store.register_session_action_origin(
            split_root_id,
            split_tok_r1,
            {
                "session_id": split_root_id,
                "workspace_id": current_workspace_id(),
                "agent_id": agent["id"],
                "bundle_location": "/tmp/split-rebind-bundle",
                "agent_provenance": "tenant",
                "operator_authored": False,
                "operator_environment_digest": "env-digest",
                "policy_scope_digest": "policy-digest",
                "mcp_selection_snapshot": {},
                "effective_spec_digest": "spec-digest",
                "actor": _OWNER,
                "runner_id": runner1_id,
                "turn_id": "turn-split-r1",
            },
        )
        assert (
            split_store.bind_session_action_origin(
                split_root_id,
                split_tok_r1,
                runner1_id,
                "gen-split-1",
                _OWNER,
                context_generation="cg-split-1",
            )
            is not None
        )

        # Concurrent split-DB race: stale runner A enters activate_acp_report_epoch,
        # pauses right before the epoch DB transaction, winner B takes ownership,
        # commits epoch-split-race and its lineage, then stale A resumes. A must be
        # rejected and B's lineage must remain untouched.
        a_paused = threading.Event()
        release_a = threading.Event()
        a_error: list[BaseException] = []
        orig_conv_immediate = split_store._conv_session_immediate
        pause_once = [True]

        class _PausingOnceSessionMaker:
            engine = orig_conv_immediate.engine
            query_name_prefix = orig_conv_immediate.query_name_prefix

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                if pause_once[0]:
                    pause_once[0] = False
                    a_paused.set()
                    assert release_a.wait(timeout=5.0)
                return orig_conv_immediate(*args, **kwargs)

        def _run_stale_a() -> None:
            try:
                split_store.activate_acp_report_epoch(
                    split_root_id, split_attempt_r1, 1, split_journal_id, "epoch-split-race", 2
                )
            except BaseException as exc:
                a_error.append(exc)

        split_store._conv_session_immediate = (  # type: ignore[assignment]
            _PausingOnceSessionMaker()
        )
        thread_a = threading.Thread(target=_run_stale_a, daemon=True)
        try:
            thread_a.start()
            assert a_paused.wait(timeout=5.0)
            # While A is paused, no orphaned lineage exists in meta DB.
            assert (
                split_store.get_acp_report_epoch_admission(split_root_id, "epoch-split-race")
                is None
            )
            # Winner B takes ownership, commits epoch-split-race, and persists B's lineage.
            assert split_store.replace_runner_id(
                split_root_id, runner2_id, expected_runner_id=runner1_id
            )
            split_conn_r2 = _server_connection_id(f"split-r2:{split_root_id}")
            split_attempt_r2 = split_store.prepare_acp_report_connection_attempt(
                split_root_id, runner2_id, _OWNER, split_conn_r2
            )
            split_store.admit_acp_report_connection(
                split_attempt_r2,
                SimpleNamespace(
                    runner_id=runner2_id,
                    owner=_OWNER,
                    server_connection_id=split_conn_r2,
                    superseded=False,
                ),
            )
            split_store.admit_acp_report_owner(
                split_root_id, split_attempt_r2, 2, split_journal_id
            )
            split_store.activate_acp_report_epoch(
                split_root_id, split_attempt_r2, 2, split_journal_id, "epoch-split-race", 2
            )
            # Resume stale A after B has committed and recorded lineage.
            release_a.set()
            thread_a.join(timeout=5.0)
            assert not thread_a.is_alive()
            assert len(a_error) == 1
        finally:
            release_a.set()
            thread_a.join(timeout=2.0)
            split_store._conv_session_immediate = (  # type: ignore[method-assign]
                orig_conv_immediate
            )

        r2_adm = split_store.get_acp_report_epoch_admission(split_root_id, "epoch-split-race")
        assert r2_adm is not None and r2_adm["runner_id"] == runner2_id
        split_conv = split_store.get_conversation(split_root_id)
        assert split_conv is not None
        split_r1_origin = split_store.get_session_action_origin(split_root_id, split_tok_r1)
        assert split_r1_origin is not None
        # Authenticated runner-2 request (passes bound_runner_for_request auth).
        split_app = FastAPI()
        split_app.state.runner_tunnel_tokens = {runner2_token}
        auth_req_r2 = SimpleNamespace(
            app=split_app,
            headers={RUNNER_TUNNEL_TOKEN_HEADER: runner2_token},
            client=SimpleNamespace(host="127.0.0.1"),
        )
        # Positive control: R1's origin targeting R1's own epoch-split-1 reaches the
        # lineage check and is accepted.
        assert (
            verify_journal_bound_association_origin(
                auth_req_r2,
                conversation=split_conv,
                conversation_store=split_store,
                origin=split_r1_origin,
                token=split_tok_r1,
                generation="gen-split-1",
                context_generation="cg-split-1",
                credential_principal=_OWNER,
                journal_id=split_journal_id,
                epoch_ordinal=1,
                native_epoch="epoch-split-1",
                root_native_session_id="root-native-split",
                failure_reason="origin_bound_runner_mismatch",
            )
            is True
        )
        # Negative assertion: the same authenticated request targeting R2's epoch-split-race
        # is rejected because B's lineage stayed intact after stale A resumed.
        assert (
            verify_journal_bound_association_origin(
                auth_req_r2,
                conversation=split_conv,
                conversation_store=split_store,
                origin=split_r1_origin,
                token=split_tok_r1,
                generation="gen-split-1",
                context_generation="cg-split-1",
                credential_principal=_OWNER,
                journal_id=split_journal_id,
                epoch_ordinal=2,
                native_epoch="epoch-split-race",
                root_native_session_id="root-native-split",
                failure_reason="origin_bound_runner_mismatch",
            )
            is False
        )

        # Interrupted post-commit lineage write in split-DB mode leaves lineage empty,
        # fails closed on current-epoch cross-runner replays, and retries never backfill.
        orig_split_record = split_store._record_acp_report_epoch_admission

        def _fail_split_lineage(*_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("simulated split-db lineage outage")

        split_store._record_acp_report_epoch_admission = (  # type: ignore[method-assign]
            _fail_split_lineage
        )
        try:
            with pytest.raises(RuntimeError, match="simulated split-db lineage outage"):
                split_store.activate_acp_report_epoch(
                    split_root_id,
                    split_attempt_r2,
                    2,
                    split_journal_id,
                    "epoch-split-unattributed",
                    3,
                )
        finally:
            split_store._record_acp_report_epoch_admission = (  # type: ignore[method-assign]
                orig_split_record
            )
        assert (
            split_store.get_acp_report_epoch_admission(split_root_id, "epoch-split-unattributed")
            is None
        )
        assert (
            verify_journal_bound_association_origin(
                auth_req_r2,
                conversation=split_conv,
                conversation_store=split_store,
                origin=split_r1_origin,
                token=split_tok_r1,
                generation="gen-split-1",
                context_generation="cg-split-1",
                credential_principal=_OWNER,
                journal_id=split_journal_id,
                epoch_ordinal=3,
                native_epoch="epoch-split-unattributed",
                root_native_session_id="root-native-split",
                failure_reason="origin_bound_runner_mismatch",
            )
            is False
        )

        # Re-admit R1 and retry activation on both committed epochs: R2's lineage stays
        # R2 on epoch-split-race and missing lineage on epoch-split-unattributed is never
        # backfilled as R1.
        assert split_store.replace_runner_id(
            split_root_id, runner1_id, expected_runner_id=runner2_id
        )
        split_conn_r1_retry = _server_connection_id(f"split-r1-retry:{split_root_id}")
        split_attempt_r1_retry = split_store.prepare_acp_report_connection_attempt(
            split_root_id, runner1_id, _OWNER, split_conn_r1_retry
        )
        split_store.admit_acp_report_connection(
            split_attempt_r1_retry,
            SimpleNamespace(
                runner_id=runner1_id,
                owner=_OWNER,
                server_connection_id=split_conn_r1_retry,
                superseded=False,
            ),
        )
        split_store.admit_acp_report_owner(
            split_root_id, split_attempt_r1_retry, 3, split_journal_id
        )
        split_store.activate_acp_report_epoch(
            split_root_id, split_attempt_r1_retry, 3, split_journal_id, "epoch-split-race", 2
        )
        split_store.activate_acp_report_epoch(
            split_root_id,
            split_attempt_r1_retry,
            3,
            split_journal_id,
            "epoch-split-unattributed",
            3,
        )
        r2_adm_after_retry = split_store.get_acp_report_epoch_admission(
            split_root_id, "epoch-split-race"
        )
        assert r2_adm_after_retry is not None and r2_adm_after_retry["runner_id"] == runner2_id
        assert (
            split_store.get_acp_report_epoch_admission(split_root_id, "epoch-split-unattributed")
            is None
        )
    finally:
        split_store._engine.dispose()
        split_store._conv_engine.dispose()


@pytest.mark.asyncio
async def test_originless_reports_accept_released_context_generation_alongside_newer_active_origin(
    auth_client: httpx.AsyncClient,
    db_uri: str,
    tmp_path: Path,
) -> None:
    """Originless reports with released CG1 succeed alongside a newer active CG2 origin."""
    from omnigent.db.db_models import current_workspace_id

    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    agent = await create_test_agent(auth_client, user=_OWNER)
    root_id = agent["_session_id"]
    assert conversation_store.set_runner_id(root_id, _RUNNER_ID)
    epoch1 = "epoch-originless-cg1"
    delivery = _admit_report_source(conversation_store, root_id, native_epoch=epoch1)
    base_origin = {
        "session_id": root_id,
        "workspace_id": current_workspace_id(),
        "agent_id": agent["id"],
        "bundle_location": "/tmp/originless-bundle",
        "agent_provenance": "tenant",
        "operator_authored": False,
        "operator_environment_digest": "env-digest",
        "policy_scope_digest": "policy-digest",
        "mcp_selection_snapshot": {},
        "effective_spec_digest": "spec-digest",
        "actor": _OWNER,
        "runner_id": _RUNNER_ID,
    }
    headers = {"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: _RUNNER_TOKEN}

    # Bind and release Turn 1 (cg1), then bind active Turn 2 (cg2) with distinct spec digest.
    tok1 = "aa11bb22cc33dd44ee55ff6600112233"
    conversation_store.register_session_action_origin(
        root_id, tok1, {**base_origin, "turn_id": "t1"}
    )
    bind1 = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{tok1}/bind",
        headers=headers,
        json={"generation": "gen-1"},
    )
    assert bind1.status_code == 200, bind1.text
    cg1 = bind1.json()["context_generation"]
    assert conversation_store.release_session_action_origin(
        root_id, tok1, _RUNNER_ID, "gen-1", _OWNER
    )

    tok2 = "3322110066ff55ee44dd33cc22bb11aa"
    conversation_store.register_session_action_origin(
        root_id,
        tok2,
        {**base_origin, "effective_spec_digest": "spec-digest-v2", "turn_id": "t2"},
    )
    bind2 = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{tok2}/bind",
        headers=headers,
        json={"generation": "gen-2"},
    )
    assert bind2.status_code == 200, bind2.text
    cg2 = bind2.json()["context_generation"]
    assert cg2 != cg1

    # Originless observation.patch and association.patch carrying released cg1 both succeed.
    obs_res = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 1,
                **delivery,
                "native_epoch": epoch1,
                "ingress_sequence": 1,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch1, 1),
                "kind": "observation.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {"state": {"present": True, "value": {"state": "running"}}}
                },
            },
        },
    )
    assert obs_res.status_code == 202, obs_res.text

    assoc_res = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 2,
                **delivery,
                "native_epoch": epoch1,
                "ingress_sequence": 2,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch1, 2),
                "kind": "association.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": "child-originless-cg1",
                "parent_session_id": _ROOT_NATIVE,
                "operation": {
                    "session_id": "child-originless-cg1",
                    "parent_session_id": _ROOT_NATIVE,
                    "patch": {"title": "originless-worker"},
                },
            },
        },
    )
    assert assoc_res.status_code == 202, assoc_res.text

    # Forged/untrusted context generation still fails 403.
    forged_cg_res = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 3,
                **delivery,
                "native_epoch": epoch1,
                "ingress_sequence": 3,
                "source_id": acp_standard_report_source_id(_SERVER_IDENTITY, root_id, epoch1, 3),
                "kind": "association.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": "forged-cg-never-bound",
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": "child-forged-cg",
                "parent_session_id": _ROOT_NATIVE,
                "operation": {
                    "session_id": "child-forged-cg",
                    "parent_session_id": _ROOT_NATIVE,
                    "patch": {"title": "forged"},
                },
            },
        },
    )
    assert forged_cg_res.status_code == 403, forged_cg_res.text

    # Opted session allow_report_ctx also allows originless association.patch backed by a
    # released prior origin on a superseded epoch after runner relaunch, while still
    # rejecting tool.references.
    from types import SimpleNamespace

    from omnigent.acp_extensions import ACP_SESSION_SETTINGS_STATE_KEY, allow_report_ctx
    from omnigent.db.db_models import SqlConversationMetadata
    from omnigent.server.runner_tunnel_auth import token_bound_runner_id

    with conversation_store._session("test_opt_in_originless_assoc") as meta_sess:
        meta_row = meta_sess.get(SqlConversationMetadata, (current_workspace_id(), root_id))
        assert meta_row is not None
        raw_state = json.loads(meta_row.session_state or "{}")
        raw_state[ACP_SESSION_SETTINGS_STATE_KEY] = {"extensions": ["com.example/demo@1"]}
        meta_row.session_state = json.dumps(raw_state, separators=(",", ":"))

    runner2_id = token_bound_runner_id("originless-relaunch-runner-2")
    conversation_store.replace_runner_id(root_id, runner2_id, expected_runner_id=_RUNNER_ID)
    conn_id_r2 = _server_connection_id(f"originless-relaunch:{root_id}")
    attempt_r2 = conversation_store.prepare_acp_report_connection_attempt(
        root_id, runner2_id, _OWNER, conn_id_r2
    )
    conversation_store.admit_acp_report_connection(
        attempt_r2,
        SimpleNamespace(
            runner_id=runner2_id,
            owner=_OWNER,
            server_connection_id=conn_id_r2,
            superseded=False,
        ),
    )
    conversation_store.admit_acp_report_owner(root_id, attempt_r2, 2, delivery["journal_id"])
    conversation_store.activate_acp_report_epoch(
        root_id, attempt_r2, 2, delivery["journal_id"], "epoch-originless-cg2", 2
    )
    conv_r2 = conversation_store.get_conversation(root_id)
    assert conv_r2 is not None
    assert await allow_report_ctx(
        conversation_store,
        conv_r2,
        {
            "kind": "association.patch",
            "native_epoch": epoch1,
            "root_native_session_id": _ROOT_NATIVE,
            "context_generation": cg1,
            "journal_id": delivery["journal_id"],
            "epoch_ordinal": 1,
        },
        {cg2},
        credential_principal=_OWNER,
        active_origins={},
    )
    assert not await allow_report_ctx(
        conversation_store,
        conv_r2,
        {
            "kind": "tool.references",
            "native_epoch": epoch1,
            "root_native_session_id": _ROOT_NATIVE,
            "context_generation": cg1,
            "journal_id": delivery["journal_id"],
            "epoch_ordinal": 1,
        },
        {cg2},
        credential_principal=_OWNER,
        active_origins={},
    )


@pytest.mark.asyncio
async def test_prior_runner_pruning_preserves_rebind_replay_and_fails_closed_for_live_actions(
    auth_client: httpx.AsyncClient,
    db_uri: str,
    tmp_path: Path,
) -> None:
    """Pruning runner 1's origin on runner 2's next event keeps PR #90 replay fail-closed."""
    import time
    from types import SimpleNamespace

    from omnigent.db.db_models import current_workspace_id
    from omnigent.server.runner_tunnel_auth import token_bound_runner_id

    conversation_store = _configured_conversation_store(db_uri, tmp_path)
    agent = await create_test_agent(auth_client, user=_OWNER)
    root_id = agent["_session_id"]
    runner1_token = _RUNNER_TOKEN
    runner1_id = _RUNNER_ID
    runner2_token = "rebind-pruned-runner-2-tunnel-token"
    runner2_id = token_bound_runner_id(runner2_token)
    assert conversation_store.set_runner_id(root_id, runner1_id)

    delivery_r1 = _admit_report_source(
        conversation_store, root_id, runner_id=runner1_id, native_epoch="epoch-pruned-1"
    )
    tok1 = "11223344556677889900aabbccddeeff"
    now = int(time.time())
    conversation_store.register_session_action_origin(
        root_id,
        tok1,
        {
            "session_id": root_id,
            "workspace_id": current_workspace_id(),
            "agent_id": agent["id"],
            "bundle_location": "/tmp/rebind-pruned-bundle",
            "agent_provenance": "tenant",
            "operator_authored": False,
            "operator_environment_digest": "env-digest",
            "policy_scope_digest": "policy-digest",
            "mcp_selection_snapshot": {},
            "effective_spec_digest": "spec-digest",
            "actor": _OWNER,
            "runner_id": runner1_id,
            "turn_id": "turn-r1",
            "registered_at": now,
        },
    )
    r1_headers = {"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner1_token}
    bind1 = await auth_client.post(
        f"/v1/sessions/{root_id}/action-origins/{tok1}/bind",
        headers=r1_headers,
        json={"generation": "gen-r1"},
    )
    assert bind1.status_code == 200, bind1.text
    cg1 = bind1.json()["context_generation"]

    # Rebind to runner 2 and simulate runner 2's next event registering tok2,
    # which prunes runner 1's active origin while archiving its released receipt.
    conversation_store.replace_runner_id(root_id, runner2_id, expected_runner_id=runner1_id)
    tok2 = "ffeeddccbbaa00998877665544332211"
    conversation_store.register_session_action_origin(
        root_id,
        tok2,
        {
            "session_id": root_id,
            "workspace_id": current_workspace_id(),
            "agent_id": agent["id"],
            "bundle_location": "/tmp/rebind-pruned-bundle",
            "agent_provenance": "tenant",
            "operator_authored": False,
            "operator_environment_digest": "env-digest",
            "policy_scope_digest": "policy-digest",
            "mcp_selection_snapshot": {},
            "effective_spec_digest": "spec-digest",
            "actor": _OWNER,
            "runner_id": runner2_id,
            "turn_id": "turn-r2",
            "registered_at": now,
        },
    )
    assert conversation_store.get_session_action_origin(root_id, tok1) is None
    assert conversation_store.get_released_session_action_origin(root_id, tok1) is not None

    conn_id_r2 = _server_connection_id(f"rebind-pruned:{root_id}")
    attempt_r2 = conversation_store.prepare_acp_report_connection_attempt(
        root_id, runner2_id, _OWNER, conn_id_r2
    )
    conversation_store.admit_acp_report_connection(
        attempt_r2,
        SimpleNamespace(
            runner_id=runner2_id,
            owner=_OWNER,
            server_connection_id=conn_id_r2,
            superseded=False,
        ),
    )
    journal_id = delivery_r1["journal_id"]
    conversation_store.admit_acp_report_owner(root_id, attempt_r2, 2, journal_id)
    conversation_store.activate_acp_report_epoch(
        root_id, attempt_r2, 2, journal_id, "epoch-pruned-1", 1
    )
    r2_headers = {"X-Forwarded-Email": _OWNER, RUNNER_TUNNEL_TOKEN_HEADER: runner2_token}

    # Degraded association.patch replay succeeds via the archived released receipt.
    replayed = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=r2_headers,
        json={
            "type": "external_acp_session_report",
            "data": {
                "sequence": 1,
                "connection_admission_id": attempt_r2,
                "runtime_incarnation": 2,
                "journal_id": journal_id,
                "epoch_ordinal": 1,
                "native_epoch": "epoch-pruned-1",
                "ingress_sequence": 1,
                "source_id": acp_standard_report_source_id(
                    _SERVER_IDENTITY, root_id, "epoch-pruned-1", 1
                ),
                "kind": "association.patch",
                "server_identity": _SERVER_IDENTITY,
                "root_conversation_id": root_id,
                "context_generation": cg1,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": "child-after-prune",
                "parent_session_id": _ROOT_NATIVE,
                "operation": {
                    "session_id": "child-after-prune",
                    "parent_session_id": _ROOT_NATIVE,
                    "patch": {"title": "replayed-after-prune"},
                },
                "_omnigent_action_origin": {"token": tok1, "agent": None, "generation": "gen-r1"},
            },
        },
    )
    assert replayed.status_code == 202, replayed.text
    assert replayed.json()["origin_bound"] is False

    # Live detached action with the pruned origin fails closed.
    detached_action = await auth_client.post(
        f"/v1/sessions/{root_id}/events",
        headers=r2_headers,
        json={
            "type": "external_acp_subagent_start",
            "data": {
                "subagent_id": "child-detached-pruned",
                "title": "should fail closed",
                "description": "pruned origin cannot authorize live detached actions",
                "require_durable": True,
                "_omnigent_action_context_token": tok1,
                "_omnigent_action_context_generation": "gen-r1",
            },
        },
    )
    assert detached_action.status_code in {403, 409}, detached_action.text
