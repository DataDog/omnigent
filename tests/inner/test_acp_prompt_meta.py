"""Tests for ACP session/prompt _meta passthrough (I6b)."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import omnigent.server.routes.sessions.routes_events as routes_events_mod
from omnigent.acp_extensions import (
    EXTENSION_RELAY_FEATURE,
    MAX_PROMPT_ACP_META_BYTES,
    MAX_PROMPT_ACP_META_DEPTH,
)
from omnigent.entities import NewConversationItem
from omnigent.entities.conversation import MessageData
from omnigent.errors import ErrorCode, OmnigentError
from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
from omnigent.inner.acp_standard_subagents import REPORT_FEATURES
from omnigent.inner.executor import TurnComplete
from omnigent.runner.app import _history_message_from_body
from omnigent.runner.session_history import build_session_history
from omnigent.runtime.harnesses._executor_adapter import _extract_role_keyed_messages
from omnigent.runtime.harnesses.session_reports import SessionReportJournal
from omnigent.server.routes.sessions import create_sessions_router
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore
from tests.inner.test_acp_extension_offer import _SCRIPTED_AGENT

_EXPECTED_NON_OPTED_I6_PROMPT_LINE = (
    '{"jsonrpc": "2.0", "id": 3, "method": "session/prompt", "params": '
    '{"sessionId": "ext-s1", "prompt": [{"type": "text", "text": "hello"}], '
    '"_meta": {"ai.omnigent/inputItemId": "item_plain"}}}'
)


def _agent_cmd(tmp_path: Path, tag: str, *, mode: str = "ack") -> tuple[str, Path]:
    script = tmp_path / f"agent_{tag}.py"
    script.write_text(_SCRIPTED_AGENT, encoding="utf-8")
    record = tmp_path / f"wire_{tag}.ndjson"
    return shlex.join([sys.executable, str(script), str(record), mode]), record


def _prompt_wire_lines(record: Path) -> list[str]:
    return [
        line
        for line in record.read_text(encoding="utf-8").splitlines()
        if json.loads(line).get("method") == "session/prompt"
    ]


async def _run_single_prompt(
    tmp_path: Path,
    tag: str,
    messages: list[dict[str, Any]],
    *,
    allowed: tuple[str, ...] = (),
    opted: tuple[str, ...] = (),
) -> tuple[str, dict[str, Any]]:
    cmd, record = _agent_cmd(tmp_path, tag)
    executor = AcpExecutor(
        AcpAgentConfig(
            command=cmd,
            acp_extensions=allowed,
            standard_subagents=False,
        ),
        cwd=str(tmp_path),
    )
    if opted:
        journal = SessionReportJournal(
            f"conv_{tag}",
            server_identity="srv-1",
            subscriber_generation="sub-1",
            root=tmp_path / f"journal_{tag}",
        )
        journal.acquire_owner()
        executor.enable_session_extensions(
            requested=opted,
            observed=True,
            report_features=(*REPORT_FEATURES, EXTENSION_RELAY_FEATURE),
        )
        executor.set_session_report_sink(journal)
        executor.bind_session_action_origin("tok-1", None, "gen-1", "ctx-1")
    try:
        events = [event async for event in executor.run_turn(messages, [], "")]
        assert any(isinstance(event, TurnComplete) for event in events)
    finally:
        await executor.close()

    prompt_lines = _prompt_wire_lines(record)
    assert len(prompt_lines) == 1
    return prompt_lines[0], json.loads(prompt_lines[0])


@pytest.mark.asyncio
async def test_opted_session_forwards_allowed_acp_meta_verbatim_and_strips_disallowed(
    tmp_path: Path,
) -> None:
    """Opted sessions merge allowed acp_meta keys verbatim and drop reserved/foreign keys."""
    control_payload = {"v": 1, "action": "reissue", "nested": [True, 42, "ok"]}
    actor_payload = {"role": "lead", "id": "actor-7"}
    raw_input: list[dict[str, Any]] = [
        {
            "type": "message",
            "id": "item_earlier",
            "role": "user",
            "content": [{"type": "input_text", "text": "first"}],
            "acp_meta": {"com.example/demo/stale": {"should": "not-carry"}},
        },
        {
            "type": "message",
            "id": "item_current",
            "role": "user",
            "content": [],
            "acp_meta": {
                "com.example/demo/control": control_payload,
                "com.example/demo/actor": actor_payload,
                "ai.omnigent/inputItemId": "spoofed-id",
                "ai.omnigent/other": "spoofed",
                "com.other/ns/key": {"drop": True},
                "com.example/demo2/sibling": {"drop": True},
            },
        },
    ]
    messages = _extract_role_keyed_messages(
        raw_input,
        include_tool_history=False,
        preserve_content_blocks=False,
        preserve_empty_initiating_message=True,
    )
    assert "acp_meta" not in messages[0]
    assert messages[-1]["input_item_id"] == "item_current"
    assert messages[-1]["acp_meta"] == raw_input[-1]["acp_meta"]

    _, frame = await _run_single_prompt(
        tmp_path,
        "opted",
        messages,
        allowed=("com.example/demo@1",),
        opted=("com.example/demo@1",),
    )
    assert frame["params"]["_meta"] == {
        "ai.omnigent/inputItemId": "item_current",
        "com.example/demo/control": control_payload,
        "com.example/demo/actor": actor_payload,
    }


@pytest.mark.asyncio
async def test_non_opted_session_prompt_frame_is_byte_identical(tmp_path: Path) -> None:
    """Non-opted sessions ignore acp_meta and emit byte-identical session/prompt frames."""
    base_messages: list[dict[str, Any]] = [
        {"role": "user", "content": "hello", "input_item_id": "item_plain"},
    ]
    with_meta_messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": "hello",
            "input_item_id": "item_plain",
            "acp_meta": {
                "com.example/demo/control": {"v": 1, "action": "reissue"},
                "ai.omnigent/inputItemId": "spoofed",
            },
        },
    ]

    baseline_line, baseline_frame = await _run_single_prompt(
        tmp_path, "plain_baseline", base_messages
    )
    ignored_line, _ = await _run_single_prompt(tmp_path, "plain_with_meta", with_meta_messages)
    host_allowed_unopted_line, _ = await _run_single_prompt(
        tmp_path,
        "host_allowed_unopted",
        with_meta_messages,
        allowed=("com.example/demo@1",),
        opted=(),
    )

    assert baseline_line == _EXPECTED_NON_OPTED_I6_PROMPT_LINE
    assert baseline_frame["params"]["_meta"] == {"ai.omnigent/inputItemId": "item_plain"}
    assert ignored_line == _EXPECTED_NON_OPTED_I6_PROMPT_LINE
    assert host_allowed_unopted_line == _EXPECTED_NON_OPTED_I6_PROMPT_LINE


def test_adapter_attaches_acp_meta_only_to_initiating_user_message() -> None:
    """Only the final user message carries acp_meta onto the executor message dict."""
    items: list[dict[str, Any]] = [
        {
            "type": "message",
            "id": "m1",
            "role": "user",
            "content": [{"type": "input_text", "text": "one"}],
            "acp_meta": {"com.example/demo/k": 1},
        },
        {
            "type": "message",
            "id": "m2",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "two"}],
            "acp_meta": {"com.example/demo/k": 2},
        },
    ]
    messages = _extract_role_keyed_messages(
        items,
        include_tool_history=False,
        preserve_content_blocks=False,
        preserve_empty_initiating_message=True,
    )
    assert all("acp_meta" not in message for message in messages)

    items_with_final_user = [
        *items,
        {
            "type": "message",
            "id": "m3",
            "role": "user",
            "content": [{"type": "input_text", "text": "three"}],
            "acp_meta": {"com.example/demo/k": 3},
        },
    ]
    messages_final = _extract_role_keyed_messages(
        items_with_final_user,
        include_tool_history=False,
        preserve_content_blocks=False,
        preserve_empty_initiating_message=True,
    )
    assert "acp_meta" not in messages_final[0]
    assert "acp_meta" not in messages_final[1]
    assert messages_final[2]["acp_meta"] == {"com.example/demo/k": 3}


def test_runner_history_and_persistence_preserve_acp_meta_for_retries(tmp_path: Path) -> None:
    """Persisting and reloading a message item keeps acp_meta so retries re-send it."""
    store = SqlAlchemyConversationStore(f"sqlite:///{tmp_path / 'prompt_meta.db'}")
    conv = store.create_conversation(title="retry test")
    meta = {"com.example/demo/control": {"v": 1, "action": "reissue"}}

    persisted_with_meta = store.append(
        conv.id,
        [
            NewConversationItem(
                type="message",
                response_id="resp_1",
                data=MessageData(role="user", content=[], acp_meta=meta),
            ),
            NewConversationItem(
                type="message",
                response_id="resp_2",
                data=MessageData(
                    role="user",
                    content=[{"type": "input_text", "text": "plain"}],
                ),
            ),
        ],
    )

    api_items = [item.to_api_dict() for item in store.list_items(conv.id).data]
    assert api_items[0]["acp_meta"] == meta
    assert "acp_meta" not in api_items[1]

    async def _noop_persist(_sid: str, _items: list[dict[str, Any]]) -> None:
        return None

    history = build_session_history(
        _background_tasks=set(),
        _last_server_item_id={},
        _persist_cancellation_items=_noop_persist,
        _session_histories={},
        _session_spec_cache={},
        server_client=MagicMock(),
    )
    reloaded = history.convert_raw_items_to_input(api_items)
    assert reloaded[0]["id"] == persisted_with_meta[0].id
    assert reloaded[0]["acp_meta"] == meta
    assert "acp_meta" not in reloaded[1]

    live_with_meta = _history_message_from_body(
        {
            "role": "user",
            "content": [],
            "persisted_item_id": "item_live",
            "acp_meta": meta,
        }
    )
    assert live_with_meta["acp_meta"] == meta

    live_plain = _history_message_from_body(
        {"role": "user", "content": [], "persisted_item_id": "item_live_plain"}
    )
    assert "acp_meta" not in live_plain


def _make_events_client(store: SqlAlchemyConversationStore) -> TestClient:
    router = create_sessions_router(
        conversation_store=store,
        agent_store=MagicMock(),
        runner_router=None,
        auth_provider=None,
        permission_store=None,
    )
    app = FastAPI()

    @app.exception_handler(OmnigentError)
    async def _handle_error(_req: Request, exc: OmnigentError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.http_status,
            content={"error": {"code": str(exc.code), "message": str(exc)}},
        )

    app.include_router(router)
    return TestClient(app, raise_server_exceptions=True)


def test_events_route_persists_valid_acp_meta_and_rejects_oversized_with_400(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /sessions/{id}/events stores valid acp_meta and returns 400 over 8 KiB."""
    store = SqlAlchemyConversationStore(f"sqlite:///{tmp_path / 'events_route.db'}")
    conv = store.create_conversation(title="events route test")
    forwarded_bodies: list[dict[str, Any]] = []

    def _capture_runner(request: httpx.Request) -> httpx.Response:
        forwarded_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"queued": True})

    runner_client = httpx.AsyncClient(
        base_url="http://runner",
        transport=httpx.MockTransport(_capture_runner),
    )
    monkeypatch.setattr(
        routes_events_mod, "_get_runner_client", AsyncMock(return_value=runner_client)
    )
    monkeypatch.setattr(
        routes_events_mod, "_ensure_runner_relay_ready", AsyncMock(return_value=None)
    )
    client = _make_events_client(store)

    # Oversized payload (> 8 KiB canonical JSON) fails with 400 INVALID_INPUT.
    oversized = {"com.example/demo/blob": "x" * MAX_PROMPT_ACP_META_BYTES}
    bad_resp = client.post(
        f"/sessions/{conv.id}/events",
        json={
            "type": "message",
            "data": {"role": "user", "content": [], "acp_meta": oversized},
        },
    )
    assert bad_resp.status_code == 400
    assert bad_resp.json()["error"]["code"] == ErrorCode.INVALID_INPUT
    assert store.list_items(conv.id).data == []

    # Non-dict acp_meta also fails with 400 INVALID_INPUT.
    bad_type_resp = client.post(
        f"/sessions/{conv.id}/events",
        json={
            "type": "message",
            "data": {"role": "user", "content": [], "acp_meta": "not-an-object"},
        },
    )
    assert bad_type_resp.status_code == 400
    assert bad_type_resp.json()["error"]["code"] == ErrorCode.INVALID_INPUT
    assert store.list_items(conv.id).data == []

    # Valid payload on a non-opted session is accepted and persisted without error.
    valid_meta = {"com.example/demo/control": {"v": 1, "action": "reissue"}}
    ok_resp = client.post(
        f"/sessions/{conv.id}/events",
        json={
            "type": "message",
            "data": {"role": "user", "content": [], "acp_meta": valid_meta},
        },
    )
    assert ok_resp.status_code == 202
    stored_items = store.list_items(conv.id).data
    assert len(stored_items) == 1
    assert isinstance(stored_items[0].data, MessageData)
    assert stored_items[0].data.acp_meta == valid_meta
    assert len(forwarded_bodies) == 1
    assert forwarded_bodies[0]["acp_meta"] == valid_meta


def _nested_lists(levels: int) -> Any:
    value: Any = 1
    for _ in range(levels):
        value = [value]
    return value


def test_events_route_enforces_depth_limit_and_preserves_history_and_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Over-deep acp_meta returns 400; at-limit acp_meta survives POST, GET items, and retry."""
    store = SqlAlchemyConversationStore(f"sqlite:///{tmp_path / 'depth_route.db'}")
    conv = store.create_conversation(title="depth route test")
    forwarded_bodies: list[dict[str, Any]] = []

    def _capture_runner(request: httpx.Request) -> httpx.Response:
        forwarded_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"queued": True})

    runner_client = httpx.AsyncClient(
        base_url="http://runner",
        transport=httpx.MockTransport(_capture_runner),
    )
    monkeypatch.setattr(
        routes_events_mod, "_get_runner_client", AsyncMock(return_value=runner_client)
    )
    monkeypatch.setattr(
        routes_events_mod, "_ensure_runner_relay_ready", AsyncMock(return_value=None)
    )
    client = _make_events_client(store)

    # Over-depth payloads (both 260 levels and limit + 1) fail with 400 INVALID_INPUT.
    for bad_levels in (MAX_PROMPT_ACP_META_DEPTH, 260):
        bad_resp = client.post(
            f"/sessions/{conv.id}/events",
            json={
                "type": "message",
                "data": {
                    "role": "user",
                    "content": [],
                    "acp_meta": {"com.example/demo/deep": _nested_lists(bad_levels)},
                },
            },
        )
        assert bad_resp.status_code == 400
        assert bad_resp.json()["error"]["code"] == ErrorCode.INVALID_INPUT
    assert store.list_items(conv.id).data == []

    # Payload at exact MAX_PROMPT_ACP_META_DEPTH succeeds on POST, GET items, and retry.
    at_limit_meta = {"com.example/demo/deep": _nested_lists(MAX_PROMPT_ACP_META_DEPTH - 1)}
    payload = {
        "type": "message",
        "data": {
            "role": "user",
            "content": [],
            "stable_id": "a" * 32,
            "acp_meta": at_limit_meta,
        },
    }
    post_resp = client.post(f"/sessions/{conv.id}/events", json=payload)
    assert post_resp.status_code == 202
    assert post_resp.json()["item_id"] == "a" * 32

    items_resp = client.get(f"/sessions/{conv.id}/items")
    assert items_resp.status_code == 200
    items_data = items_resp.json()["data"]
    assert len(items_data) == 1
    assert items_data[0]["id"] == "a" * 32
    assert items_data[0]["acp_meta"] == at_limit_meta

    retry_resp = client.post(f"/sessions/{conv.id}/events", json=payload)
    assert retry_resp.status_code == 202
    assert retry_resp.json()["item_id"] == "a" * 32
    assert len(store.list_items(conv.id).data) == 1
    assert len(forwarded_bodies) == 2


def test_events_route_allows_opaque_framework_notice_shape_in_acp_meta_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opaque acp_meta may contain _omnigent_framework_notice; message content still rejects it."""
    store = SqlAlchemyConversationStore(f"sqlite:///{tmp_path / 'notice_route.db'}")
    conv = store.create_conversation(title="notice route test")
    runner_client = httpx.AsyncClient(
        base_url="http://runner",
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={"queued": True})),
    )
    monkeypatch.setattr(
        routes_events_mod, "_get_runner_client", AsyncMock(return_value=runner_client)
    )
    monkeypatch.setattr(
        routes_events_mod, "_ensure_runner_relay_ready", AsyncMock(return_value=None)
    )
    client = _make_events_client(store)

    # Opaque value inside user acp_meta is accepted (202) and persisted verbatim.
    opaque_meta = {"com.example/demo/key": {"type": "_omnigent_framework_notice"}}
    ok_resp = client.post(
        f"/sessions/{conv.id}/events",
        json={
            "type": "message",
            "data": {"role": "user", "content": [], "acp_meta": opaque_meta},
        },
    )
    assert ok_resp.status_code == 202
    stored = store.list_items(conv.id).data
    assert len(stored) == 1
    assert isinstance(stored[0].data, MessageData)
    assert stored[0].data.acp_meta == opaque_meta

    # The same block inside message content is still rejected (422).
    bad_content_resp = client.post(
        f"/sessions/{conv.id}/events",
        json={
            "type": "message",
            "data": {
                "role": "user",
                "content": [{"type": "_omnigent_framework_notice"}],
            },
        },
    )
    assert bad_content_resp.status_code == 422
