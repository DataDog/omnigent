"""Unit and real-subprocess adapter tests for ACP mid-turn queued user messages."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pytest

from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE, NamespaceGrant
from omnigent.inner._acp_metadata import _META_INPUT_ITEM_ID
from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
from omnigent.inner.acp_extension_relay import (
    AgentRequestRouter,
    ExtensionRelay,
    build_agent_request_router,
)
from omnigent.inner.acp_midturn_queue import (
    MAX_MESSAGE_ID_CHARS,
    USER_MESSAGE_QUEUED_FEATURE,
    EnqueueClassification,
    EnqueueOutcome,
    MidTurnMessageQueue,
    classify_enqueue_result,
    is_deferred_ack,
    midturn_delivery_scope,
    outcome_label,
)
from omnigent.inner.acp_negotiation import SessionExtensionPolicy
from omnigent.inner.executor import TurnComplete
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
from omnigent.runtime.harnesses._scaffold import MessageEvent, TurnContext
from omnigent.runtime.harnesses.session_reports import SessionReportJournal
from omnigent.server.schemas import CreateResponseRequest, InjectionConsumedEvent

_NS = "com.example/demo"
_OTHER_NS = "com.example/other"


class _FakePort:
    def __init__(self, session_id: str | None = "sess-1") -> None:
        self.root_session_id = session_id
        self.sent: list[dict[str, Any]] = []
        self.activity_notes: int = 0
        self.send_error: Exception | None = None
        self.on_send: Any = None

    async def send_raw(self, payload: dict[str, Any]) -> None:
        if self.on_send is not None:
            self.on_send(payload)
        if self.send_error is not None:
            raise self.send_error
        self.sent.append(payload)

    def note_agent_activity(self) -> None:
        self.activity_notes += 1

    def report_identity_ready(self) -> bool:
        return True

    async def append_root_observation(
        self, patch: dict[str, Any], *, latch_on_failure: bool = False
    ) -> None:
        _ = (patch, latch_on_failure)

    def has_bound_epoch(self) -> bool:
        return True

    async def await_pending_reports(self, *, timeout: float | None = None) -> None:
        _ = timeout


class _FakeProc:
    def __init__(self, *, returncode: int | None = None, stdin_closing: bool = False) -> None:
        self.returncode = returncode
        self.stdin = self
        self._stdin_closing = stdin_closing

    def is_closing(self) -> bool:
        return self._stdin_closing


class _FakeExecutor:
    def __init__(
        self,
        *,
        proc: _FakeProc | None = None,
        prompt_id: int | None = 7,
        response_received: bool = False,
    ) -> None:
        self._proc = proc if proc is not None else _FakeProc()
        self._active_prompt_request_id = prompt_id
        self._active_prompt_response_received = response_received


class _FakeCtx:
    def __init__(self) -> None:
        self.emitted: list[Any] = []

    def emit(self, event: Any) -> None:
        self.emitted.append(event)


def _make_injection(
    *,
    persisted_item_id: str | None = "item_1",
    injection_id: str | None = "inj_1",
    input_stable_id: str | None = None,
    pending_id: str | None = None,
    text: str = "mid-turn follow-up",
) -> CreateResponseRequest:
    req = CreateResponseRequest(
        model="demo-agent",
        input=text,
        injection_id=injection_id,
        input_stable_id=input_stable_id,
        pending_id=pending_id,
    )
    req._persisted_item_id = persisted_item_id
    return req


def test_enqueue_outcome_truthiness_and_classification() -> None:
    assert bool(EnqueueOutcome.QUEUED) is True
    assert bool(EnqueueOutcome.DELIVERED) is True
    assert bool(EnqueueOutcome.REFUSED) is False

    assert classify_enqueue_result(EnqueueOutcome.QUEUED) == EnqueueClassification(
        outcome="executor_queued", warn_fallback=False, emit_consumed_now=False
    )
    assert classify_enqueue_result(EnqueueOutcome.DELIVERED) == EnqueueClassification(
        outcome="executor_accepted", warn_fallback=False, emit_consumed_now=True
    )
    assert classify_enqueue_result(True) == EnqueueClassification(
        outcome="executor_accepted", warn_fallback=False, emit_consumed_now=True
    )
    assert classify_enqueue_result(False) == EnqueueClassification(
        outcome="executor_refused", warn_fallback=True, emit_consumed_now=False
    )
    assert classify_enqueue_result(EnqueueOutcome.REFUSED) == EnqueueClassification(
        outcome="executor_refused", warn_fallback=True, emit_consumed_now=False
    )

    assert outcome_label(EnqueueOutcome.QUEUED) == "executor_queued"
    assert is_deferred_ack(EnqueueOutcome.QUEUED) is True
    assert is_deferred_ack(EnqueueOutcome.DELIVERED) is False
    assert is_deferred_ack(True) is False
    assert is_deferred_ack(False) is False


def test_negotiation_capability_discovery_and_version_guards() -> None:
    port = _FakePort()
    grants = (NamespaceGrant(_OTHER_NS, (1,)), NamespaceGrant(_NS, (1,)))
    queue = MidTurnMessageQueue(port, grants)  # type: ignore[arg-type]

    assert queue.supported is False
    assert queue.namespace is None

    # First namespace lacks the feature; second advertises it at v1.
    queue.set_negotiation(
        {
            _OTHER_NS: {"offered": [1], "acked": 1, "features": ["other"]},
            _NS: {"offered": [1], "acked": 1, "features": [USER_MESSAGE_QUEUED_FEATURE]},
        }
    )
    assert queue.supported is True
    assert queue.namespace == _NS

    # Unknown version v=2 must NOT enable v1 mid-turn delivery.
    queue.set_negotiation(
        {
            _NS: {"offered": [2], "acked": 2, "features": [USER_MESSAGE_QUEUED_FEATURE]},
        }
    )
    assert queue.supported is False
    assert queue.namespace is None

    # Boolean acked=True is rejected.
    queue.set_negotiation(
        {
            _NS: {"offered": [1], "acked": True, "features": [USER_MESSAGE_QUEUED_FEATURE]},
        }
    )
    assert queue.supported is False

    # Missing feature keeps queue disabled.
    queue.set_negotiation({_NS: {"offered": [1], "acked": 1, "features": []}})
    assert queue.supported is False


def test_non_opted_router_is_none() -> None:
    port = _FakePort()
    assert build_agent_request_router(port, None) is None  # type: ignore[arg-type]
    assert (
        build_agent_request_router(port, SessionExtensionPolicy(grants=()))  # type: ignore[arg-type]
        is None
    )


async def test_enqueue_wire_shape_content_blocks_and_guards() -> None:
    port = _FakePort(session_id="sess-42")
    queue = MidTurnMessageQueue(port, (NamespaceGrant(_NS, (1,)),))  # type: ignore[arg-type]
    queue.set_negotiation(
        {_NS: {"offered": [1], "acked": 1, "features": [USER_MESSAGE_QUEUED_FEATURE]}}
    )
    executor = _FakeExecutor()
    ctx = _FakeCtx()

    # Plain string content.
    with midturn_delivery_scope(_make_injection(persisted_item_id="item_str"), ctx):
        outcome = await queue.enqueue(executor, "please also check tests")
    assert outcome is EnqueueOutcome.QUEUED
    assert len(port.sent) == 1
    msg = port.sent[0]
    assert "id" not in msg
    assert msg["jsonrpc"] == "2.0"
    assert msg["method"] == f"_{_NS}/user_message_queued"
    params = msg["params"]
    assert params["v"] == 1
    assert params["sessionId"] == "sess-42"
    assert params["messageId"] == "item_str"
    assert params["content"] == [{"type": "text", "text": "please also check tests"}]
    assert isinstance(params["timestamp"], str) and params["timestamp"].endswith("Z")

    # Content-block list (as produced when preserves_message_content_blocks() is True).
    with midturn_delivery_scope(_make_injection(persisted_item_id="item_blocks"), ctx):
        outcome = await queue.enqueue(
            executor,
            [
                {"type": "input_text", "text": "part one"},
                {"type": "text", "text": "part two"},
            ],
        )
    assert outcome is EnqueueOutcome.QUEUED
    assert port.sent[1]["params"]["content"] == [
        {"type": "text", "text": "part one"},
        {"type": "text", "text": "part two"},
    ]

    # Empty / whitespace / non-text attachment blocks cleanly refuse (fall back to next turn).
    assert await queue.enqueue(executor, "") is EnqueueOutcome.REFUSED
    assert await queue.enqueue(executor, "   ") is EnqueueOutcome.REFUSED
    assert (
        await queue.enqueue(executor, [{"type": "input_text", "text": ""}])
        is EnqueueOutcome.REFUSED
    )
    mixed_refusal = await queue.enqueue(
        executor,
        [
            {"type": "input_text", "text": "see image"},
            {"type": "input_image", "image_url": "data:image/png;base64,AA=="},
        ],
    )
    assert mixed_refusal is EnqueueOutcome.REFUSED
    assert not mixed_refusal
    assert (
        await queue.enqueue(executor, [{"type": "input_file", "filename": "a.txt"}])
        is EnqueueOutcome.REFUSED
    )

    # Inactive prompt or dead subprocess refuses.
    assert await queue.enqueue(_FakeExecutor(prompt_id=None), "hi") is False
    assert await queue.enqueue(_FakeExecutor(response_received=True), "hi") is False
    assert await queue.enqueue(_FakeExecutor(proc=_FakeProc(returncode=0)), "hi") is False
    assert await queue.enqueue(_FakeExecutor(proc=_FakeProc(stdin_closing=True)), "hi") is False
    assert len(port.sent) == 2


async def test_two_messages_consumed_in_order_and_dedupe_same_message_id() -> None:
    port = _FakePort(session_id="sess-order")
    queue = MidTurnMessageQueue(port, (NamespaceGrant(_NS, (1,)),))  # type: ignore[arg-type]
    queue.set_negotiation(
        {_NS: {"offered": [1], "acked": 1, "features": [USER_MESSAGE_QUEUED_FEATURE]}}
    )
    executor = _FakeExecutor()
    ctx = _FakeCtx()

    with midturn_delivery_scope(
        _make_injection(persisted_item_id="item_a", injection_id="inj_a"), ctx
    ):
        assert await queue.enqueue(executor, "first mid-turn") is EnqueueOutcome.QUEUED
    with midturn_delivery_scope(
        _make_injection(persisted_item_id="item_b", injection_id="inj_b"), ctx
    ):
        assert await queue.enqueue(executor, "second mid-turn") is EnqueueOutcome.QUEUED

    # Two distinct notifications sent in order (never merged).
    assert [m["params"]["messageId"] for m in port.sent] == ["item_a", "item_b"]
    assert [m["params"]["content"][0]["text"] for m in port.sent] == [
        "first mid-turn",
        "second mid-turn",
    ]
    assert ctx.emitted == []

    # Agent consumes item_a then item_b.
    ack_a = {
        "jsonrpc": "2.0",
        "method": f"_{_NS}/user_message_consumed",
        "params": {
            "v": 1,
            "sessionId": "sess-order",
            "messageId": "item_a",
            "consumedAt": "2026-12-04T18:57:01Z",
        },
    }
    ack_b = {
        "jsonrpc": "2.0",
        "method": f"_{_NS}/user_message_consumed",
        "params": {
            "v": 1,
            "sessionId": "sess-order",
            "messageId": "item_b",
            "consumedAt": "2026-12-04T18:57:02Z",
        },
    }
    assert queue.claims(ack_a) is True
    queue.handle(ack_a)
    queue.handle(ack_b)
    # Duplicate ack for item_a must be idempotent (consumed once).
    queue.handle(ack_a)

    assert [e.injection_id for e in ctx.emitted] == ["inj_a", "inj_b"]
    assert all(isinstance(e, InjectionConsumedEvent) for e in ctx.emitted)
    assert port.activity_notes == 3

    # Re-enqueuing an already-consumed messageId does NOT resend on wire and returns DELIVERED.
    with midturn_delivery_scope(
        _make_injection(persisted_item_id="item_a", injection_id="inj_a"), ctx
    ):
        result = await queue.enqueue(executor, "first mid-turn")
    assert result is EnqueueOutcome.DELIVERED
    assert len(port.sent) == 2


async def test_ack_validation_unknown_id_and_router_isolation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    port = _FakePort(session_id="sess-val")
    grants = (NamespaceGrant(_NS, (1,)),)
    queue = MidTurnMessageQueue(port, grants)  # type: ignore[arg-type]
    queue.set_negotiation(
        {_NS: {"offered": [1], "acked": 1, "features": [USER_MESSAGE_QUEUED_FEATURE]}}
    )
    router = AgentRequestRouter(
        relay=ExtensionRelay(port, grants),  # type: ignore[arg-type]
        midturn_queue=queue,
    )
    executor = _FakeExecutor()
    ctx = _FakeCtx()

    with midturn_delivery_scope(
        _make_injection(persisted_item_id="item_ok", injection_id="inj_ok"), ctx
    ):
        assert await queue.enqueue(executor, "hello") is EnqueueOutcome.QUEUED

    # Requests with an "id" are NOT claimed by midturn_queue.
    req_with_id = {
        "jsonrpc": "2.0",
        "id": 99,
        "method": f"_{_NS}/user_message_consumed",
        "params": {"v": 1, "sessionId": "sess-val", "messageId": "item_ok"},
    }
    assert queue.claims(req_with_id) is False

    # Malformed notifications (including missing/blank consumedAt) are dropped cleanly.
    malformed_cases = [
        {"jsonrpc": "2.0", "method": f"_{_NS}/user_message_consumed", "params": "bad"},
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {
                "v": 2,
                "sessionId": "sess-val",
                "messageId": "item_ok",
                "consumedAt": "2026-12-04T19:00:00Z",
            },
        },
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {
                "v": True,
                "sessionId": "sess-val",
                "messageId": "item_ok",
                "consumedAt": "2026-12-04T19:00:00Z",
            },
        },
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {
                "v": 1,
                "sessionId": "wrong-sess",
                "messageId": "item_ok",
                "consumedAt": "2026-12-04T19:00:00Z",
            },
        },
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {
                "v": 1,
                "sessionId": "sess-val",
                "messageId": "",
                "consumedAt": "2026-12-04T19:00:00Z",
            },
        },
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {
                "v": 1,
                "sessionId": "sess-val",
                "messageId": "x" * (MAX_MESSAGE_ID_CHARS + 1),
                "consumedAt": "2026-12-04T19:00:00Z",
            },
        },
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {"v": 1, "sessionId": "sess-val", "messageId": "item_ok"},
        },
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {
                "v": 1,
                "sessionId": "sess-val",
                "messageId": "item_ok",
                "consumedAt": "   ",
            },
        },
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {
                "v": 1,
                "sessionId": "sess-val",
                "messageId": "item_ok",
                "consumedAt": "not-a-timestamp",
            },
        },
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {
                "v": 1,
                "sessionId": "sess-val",
                "messageId": "item_ok",
                "consumedAt": "2026-12-04T19:00:00",
            },
        },
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {
                "v": 1,
                "sessionId": "sess-val",
                "messageId": "item_ok",
                "consumedAt": "2026-12-04T19:00Z",
            },
        },
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {
                "v": 1,
                "sessionId": "sess-val",
                "messageId": "item_ok",
                "consumedAt": "20261204T190000Z",
            },
        },
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {
                "v": 1,
                "sessionId": "sess-val",
                "messageId": "item_ok",
                "consumedAt": "2026-12-04T19:00:00+0000",
            },
        },
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {
                "v": 1,
                "sessionId": "sess-val",
                "messageId": "item_ok",
                "consumedAt": "2026-12-04T19:00:00+00:60",
            },
        },
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {
                "v": 1,
                "sessionId": "sess-val",
                "messageId": "item_ok",
                "consumedAt": "2026-12-04T19:00:00-01:99",
            },
        },
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {
                "v": 1,
                "sessionId": "sess-val",
                "messageId": "item_ok",
                "consumedAt": "2026-12-04t19:00:00Z",
            },
        },
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {
                "v": 1,
                "sessionId": "sess-val",
                "messageId": "item_ok",
                "consumedAt": "2026-12-04T19:00:00.123456\u0661Z",
            },
        },
    ]
    with caplog.at_level(logging.DEBUG, logger="omnigent.inner.acp_midturn_queue"):
        for bad in malformed_cases:
            assert await router.dispatch(bad) is True
    assert ctx.emitted == []
    assert port.activity_notes == 0

    # Pending entry for item_ok must still be intact after malformed acks.
    valid_ack = {
        "jsonrpc": "2.0",
        "method": f"_{_NS}/user_message_consumed",
        "params": {
            "v": 1,
            "sessionId": "sess-val",
            "messageId": "item_ok",
            "consumedAt": "2026-12-04T19:00:00Z",
        },
    }
    assert await router.dispatch(valid_ack) is True
    assert [e.injection_id for e in ctx.emitted] == ["inj_ok"]
    assert port.activity_notes == 1
    ctx.emitted.clear()

    # Unsolicited consumed ack for an unknown messageId is ignored AND NOT recorded in
    # _consumed_ids, so a later enqueue for that same ID still sends on the wire as QUEUED.
    unknown_ack = {
        "jsonrpc": "2.0",
        "method": f"_{_NS}/user_message_consumed",
        "params": {
            "v": 1,
            "sessionId": "sess-val",
            "messageId": "item_unknown",
            "consumedAt": "2026-12-04T19:00:01Z",
        },
    }
    assert await router.dispatch(unknown_ack) is True
    assert ctx.emitted == []
    assert port.activity_notes == 1

    sent_before = len(port.sent)
    with midturn_delivery_scope(
        _make_injection(persisted_item_id="item_unknown", injection_id="inj_later"), ctx
    ):
        outcome = await queue.enqueue(executor, "arrived after unsolicited ack")
    assert outcome is EnqueueOutcome.QUEUED
    assert len(port.sent) == sent_before + 1
    assert port.sent[-1]["params"]["messageId"] == "item_unknown"

    # A valid non-UTC RFC 3339 offset is accepted and emits consumption.
    non_utc_ack = {
        "jsonrpc": "2.0",
        "method": f"_{_NS}/user_message_consumed",
        "params": {
            "v": 1,
            "sessionId": "sess-val",
            "messageId": "item_unknown",
            "consumedAt": "2026-12-04T19:00:00-07:00",
        },
    }
    assert await router.dispatch(non_utc_ack) is True
    assert [e.injection_id for e in ctx.emitted] == ["inj_later"]
    ctx.emitted.clear()

    # Sub-microsecond ASCII fractional seconds are accepted.
    with midturn_delivery_scope(
        _make_injection(persisted_item_id="item_frac", injection_id="inj_frac"), ctx
    ):
        assert await queue.enqueue(executor, "fractional ts") is EnqueueOutcome.QUEUED
    frac_ack = {
        "jsonrpc": "2.0",
        "method": f"_{_NS}/user_message_consumed",
        "params": {
            "v": 1,
            "sessionId": "sess-val",
            "messageId": "item_frac",
            "consumedAt": "2026-12-04T19:00:00.1234561Z",
        },
    }
    assert await router.dispatch(frac_ack) is True
    assert [e.injection_id for e in ctx.emitted] == ["inj_frac"]


async def test_pending_duplicate_message_id_does_not_resend_and_emits_all_callbacks() -> None:
    port = _FakePort(session_id="sess-dup")
    queue = MidTurnMessageQueue(port, (NamespaceGrant(_NS, (1,)),))  # type: ignore[arg-type]
    queue.set_negotiation(
        {_NS: {"offered": [1], "acked": 1, "features": [USER_MESSAGE_QUEUED_FEATURE]}}
    )
    executor = _FakeExecutor()
    ctx = _FakeCtx()

    with midturn_delivery_scope(
        _make_injection(persisted_item_id="item_dup", injection_id="inj_1"), ctx
    ):
        assert await queue.enqueue(executor, "same message") is EnqueueOutcome.QUEUED
    with midturn_delivery_scope(
        _make_injection(persisted_item_id="item_dup", injection_id="inj_2"), ctx
    ):
        assert await queue.enqueue(executor, "same message") is EnqueueOutcome.QUEUED
    # Identical injection_id repeated before ack is deduped.
    with midturn_delivery_scope(
        _make_injection(persisted_item_id="item_dup", injection_id="inj_2"), ctx
    ):
        assert await queue.enqueue(executor, "same message") is EnqueueOutcome.QUEUED

    assert len(port.sent) == 1
    assert ctx.emitted == []

    queue.handle(
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {
                "v": 1,
                "sessionId": "sess-dup",
                "messageId": "item_dup",
                "consumedAt": "2026-12-04T19:00:05Z",
            },
        }
    )
    assert [e.injection_id for e in ctx.emitted] == ["inj_1", "inj_2"]


async def test_send_failure_rollback_and_fast_ack_during_send(
    caplog: pytest.LogCaptureFixture,
) -> None:
    port = _FakePort(session_id="sess-race")
    queue = MidTurnMessageQueue(port, (NamespaceGrant(_NS, (1,)),))  # type: ignore[arg-type]
    queue.set_negotiation(
        {_NS: {"offered": [1], "acked": 1, "features": [USER_MESSAGE_QUEUED_FEATURE]}}
    )
    executor = _FakeExecutor()
    ctx = _FakeCtx()

    # Failure during send_raw rolls back pending entry and returns False.
    port.send_error = BrokenPipeError("pipe closed")
    with (
        caplog.at_level(logging.WARNING, logger="omnigent.inner.acp_midturn_queue"),
        midturn_delivery_scope(
            _make_injection(persisted_item_id="item_fail", injection_id="inj_fail"), ctx
        ),
    ):
        assert await queue.enqueue(executor, "hello") is False
    assert "falling back to next turn" in caplog.text
    assert ctx.emitted == []

    # Fast ack arriving DURING send_raw invokes callback once and returns QUEUED (no double emit).
    port.send_error = None

    def _ack_mid_send(payload: dict[str, Any]) -> None:
        queue.handle(
            {
                "jsonrpc": "2.0",
                "method": f"_{_NS}/user_message_consumed",
                "params": {
                    "v": 1,
                    "sessionId": "sess-race",
                    "messageId": payload["params"]["messageId"],
                    "consumedAt": "2026-12-04T19:00:00Z",
                },
            }
        )

    port.on_send = _ack_mid_send
    with midturn_delivery_scope(
        _make_injection(persisted_item_id="item_fast", injection_id="inj_fast"), ctx
    ):
        result = await queue.enqueue(executor, "fast ack")
    assert result is EnqueueOutcome.QUEUED
    assert [e.injection_id for e in ctx.emitted] == ["inj_fast"]


def test_prompt_meta_and_reset_epoch() -> None:
    port = _FakePort(session_id="sess-meta")
    queue = MidTurnMessageQueue(port, (NamespaceGrant(_NS, (1,)),))  # type: ignore[arg-type]

    # Before negotiation, only ai.omnigent/inputItemId is emitted.
    assert queue.prompt_meta("item_1") == {_META_INPUT_ITEM_ID: "item_1"}

    queue.set_negotiation(
        {_NS: {"offered": [1], "acked": 1, "features": [USER_MESSAGE_QUEUED_FEATURE]}}
    )
    assert queue.prompt_meta("item_2") == {
        _META_INPUT_ITEM_ID: "item_2",
        f"{_NS}/user_message": {"v": 1, "messageId": "item_2"},
    }
    # Invalid / None input_item_id omits <ns>/user_message.
    assert queue.prompt_meta(None) == {_META_INPUT_ITEM_ID: None}

    # Record a consumed id and verify reset_epoch clears it while preserving namespace.
    queue.handle(
        {
            "jsonrpc": "2.0",
            "method": f"_{_NS}/user_message_consumed",
            "params": {"v": 1, "sessionId": "sess-meta", "messageId": "item_consumed"},
        }
    )
    queue.reset_epoch()
    assert queue.supported is True
    assert queue.namespace == _NS


def test_message_event_captures_persisted_item_id_privately() -> None:
    event = MessageEvent(
        type="message",
        role="user",
        content="hello",
        model="demo",
        injection_id="inj_42",
        persisted_item_id="item_persisted_42",
    )
    req = event.to_create_request()
    assert req._persisted_item_id == "item_persisted_42"
    assert req.injection_id == "inj_42"
    assert "persisted_item_id" not in req.model_dump()


_FAKE_SUBPROCESS_AGENT = r"""
import json
import sys
import threading
import time
from pathlib import Path

mode = sys.argv[1]
probe = Path(sys.argv[2])
ns = "com.example/demo"
write_lock = threading.Lock()
queued_msgs = []
queued_cond = threading.Condition()

def send(obj):
    with write_lock:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def record(name, obj):
    with (probe / name).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj) + "\n")

def handle_prompt(mid, params):
    sid = params["sessionId"]
    record("prompts.jsonl", params)
    (probe / "turn_started").write_text("1", encoding="utf-8")
    if mode == "live_two":
        with queued_cond:
            deadline = time.monotonic() + 10.0
            while len(queued_msgs) < 2 and time.monotonic() < deadline:
                queued_cond.wait(timeout=0.05)
            batch = list(queued_msgs)
        for item in batch:
            send({
                "jsonrpc": "2.0",
                "method": f"_{ns}/user_message_consumed",
                "params": {
                    "v": 1,
                    "sessionId": sid,
                    "messageId": item["messageId"],
                    "consumedAt": "2026-12-04T19:00:00Z",
                },
            })
        text = "picked-up:" + ",".join(item["content"][0]["text"] for item in batch)
    else:
        deadline = time.monotonic() + 10.0
        while not (probe / "release").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        text = "plain-reply"
    send({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": sid,
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": text},
            },
        },
    })
    send({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}})

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        caps = {}
        if mode in ("live_two", "live_release", "unadvertised", "unknown_v"):
            if mode in ("live_two", "live_release"):
                caps = {"_meta": {ns: {"version": 1, "features": ["user_message_queued"]}}}
            elif mode == "unadvertised":
                caps = {"_meta": {ns: {"version": 1, "features": []}}}
            elif mode == "unknown_v":
                caps = {"_meta": {ns: {"version": 2, "features": ["user_message_queued"]}}}
        send(
            {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {"protocolVersion": 1, "agentCapabilities": caps},
            }
        )
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "acp-sess-1"}})
    elif method == f"_{ns}/user_message_queued":
        record("queued.jsonl", msg["params"])
        with queued_cond:
            queued_msgs.append(msg["params"])
            queued_cond.notify_all()
    elif method == "session/prompt":
        threading.Thread(target=handle_prompt, args=(mid, msg["params"]), daemon=True).start()
"""


def _write_fake_agent(tmp_path: Path) -> Path:
    script = tmp_path / "fake_acp_agent.py"
    script.write_text(_FAKE_SUBPROCESS_AGENT, encoding="utf-8")
    return script


async def _run_adapter_turn_with_injections(
    *,
    tmp_path: Path,
    mode: str,
    opted: bool,
    injections: list[CreateResponseRequest],
    caplog: pytest.LogCaptureFixture,
    fail_send: bool = False,
) -> tuple[list[Any], Path, AcpExecutor]:
    probe = tmp_path / f"probe_{mode}_{opted}_{fail_send}"
    probe.mkdir(parents=True, exist_ok=True)
    script = _write_fake_agent(tmp_path)
    executor = AcpExecutor(
        AcpAgentConfig(
            name=f"demo-{mode}",
            command=f"{sys.executable} {script} {mode} {probe}",
            acp_extensions=(f"{_NS}@1",) if opted else (),
            standard_subagents=not opted,
        ),
        cwd=str(tmp_path),
    )
    if opted:
        journal = SessionReportJournal(
            f"conv_midturn_{mode}",
            server_identity="srv-1",
            subscriber_generation="sub-1",
            root=tmp_path / f"journal_{mode}_{fail_send}",
        )
        journal.acquire_owner()
        executor.enable_session_extensions(
            requested=(f"{_NS}@1",),
            observed=True,
            report_features=(EXTENSION_RELAY_FEATURE,),
        )
        executor.set_session_report_sink(journal)
        executor.bind_session_action_origin("tok-1", None, "gen-1", "ctx-1", response_id="resp-1")
    adapter = ExecutorAdapter(executor_factory=lambda: executor)
    ctx = TurnContext("resp_1", asyncio.Queue(), asyncio.Event(), session_id="sess_1")
    timeline: list[Any] = []
    orig_emit = ctx.emit
    ctx.emit = lambda ev: (timeline.append(ev), orig_emit(ev))  # type: ignore[assignment]

    watcher = asyncio.create_task(adapter._watch_injections(ctx, executor))
    try:
        with caplog.at_level(
            logging.WARNING, logger="omnigent.runtime.harnesses._executor_adapter"
        ):

            async def _drive_turn() -> None:
                async for ev in executor.run_turn(
                    [{"role": "user", "content": "start work", "input_item_id": "item_turn1"}],
                    [],
                    "",
                ):
                    timeline.append(ev)

            turn_task = asyncio.create_task(_drive_turn())
            deadline = asyncio.get_running_loop().time() + 10.0
            while not (probe / "turn_started").exists():
                if turn_task.done():
                    turn_task.result()
                assert asyncio.get_running_loop().time() < deadline
                await asyncio.sleep(0.02)

            if fail_send:

                async def _boom(_payload: dict[str, Any]) -> None:
                    raise BrokenPipeError("simulated send failure")

                executor.send_raw = _boom  # type: ignore[method-assign]

            for inj in injections:
                ctx._injection_queue.put_nowait(inj)

            if mode != "live_two":
                # Give _watch_injections a moment to process the injections, then release Turn 1.
                await asyncio.sleep(0.2)
                (probe / "release").write_text("1", encoding="utf-8")

            await asyncio.wait_for(turn_task, timeout=15.0)
    finally:
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher
        await executor.close()

    return timeline, probe, executor


async def test_adapter_live_delivery_suppresses_warning_and_orders_ack_before_turn_complete(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    events, probe, executor = await _run_adapter_turn_with_injections(
        tmp_path=tmp_path,
        mode="live_two",
        opted=True,
        injections=[
            _make_injection(persisted_item_id="item_m1", injection_id="inj_m1", text="steer one"),
            _make_injection(persisted_item_id="item_m2", injection_id="inj_m2", text="steer two"),
        ],
        caplog=caplog,
    )
    assert executor.supports_live_message_queue() is True
    assert "LLM will not see the steered message until the next turn" not in caplog.text

    consumed = [e for e in events if isinstance(e, InjectionConsumedEvent)]
    assert [e.injection_id for e in consumed] == ["inj_m1", "inj_m2"]
    turn_complete_idx = next(i for i, e in enumerate(events) if isinstance(e, TurnComplete))
    for i, e in enumerate(events):
        if isinstance(e, InjectionConsumedEvent):
            assert i < turn_complete_idx

    queued_rows = [json.loads(line) for line in (probe / "queued.jsonl").read_text().splitlines()]
    assert [r["messageId"] for r in queued_rows] == ["item_m1", "item_m2"]
    assert [r["content"][0]["text"] for r in queued_rows] == ["steer one", "steer two"]

    prompt_rows = [json.loads(line) for line in (probe / "prompts.jsonl").read_text().splitlines()]
    assert prompt_rows[0]["_meta"][f"{_NS}/user_message"] == {
        "v": 1,
        "messageId": "item_turn1",
    }


async def test_adapter_unadvertised_and_non_opted_fallback_keep_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # 1. Opted session whose agent omits "user_message_queued" feature.
    caplog.clear()
    events, probe, executor = await _run_adapter_turn_with_injections(
        tmp_path=tmp_path,
        mode="unadvertised",
        opted=True,
        injections=[_make_injection(persisted_item_id="item_u1", injection_id="inj_u1")],
        caplog=caplog,
    )
    assert executor.supports_live_message_queue() is False
    assert "LLM will not see the steered message until the next turn" in caplog.text
    assert not any(isinstance(e, InjectionConsumedEvent) for e in events)
    assert not (probe / "queued.jsonl").exists()
    prompt_rows = [json.loads(line) for line in (probe / "prompts.jsonl").read_text().splitlines()]
    assert f"{_NS}/user_message" not in prompt_rows[0]["_meta"]

    # 2. Non-opted ACP session stays completely unchanged.
    caplog.clear()
    events_plain, probe_plain, executor_plain = await _run_adapter_turn_with_injections(
        tmp_path=tmp_path,
        mode="plain",
        opted=False,
        injections=[_make_injection(persisted_item_id="item_p1", injection_id="inj_p1")],
        caplog=caplog,
    )
    assert executor_plain.supports_live_message_queue() is False
    assert "LLM will not see the steered message until the next turn" in caplog.text
    assert not any(isinstance(e, InjectionConsumedEvent) for e in events_plain)
    assert not (probe_plain / "queued.jsonl").exists()
    prompt_plain = [
        json.loads(line) for line in (probe_plain / "prompts.jsonl").read_text().splitlines()
    ]
    assert prompt_plain[0]["_meta"] == {_META_INPUT_ITEM_ID: "item_turn1"}


async def test_adapter_send_failure_falls_back_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    events, _probe, _executor = await _run_adapter_turn_with_injections(
        tmp_path=tmp_path,
        mode="live_release",
        opted=True,
        injections=[_make_injection(persisted_item_id="item_err", injection_id="inj_err")],
        caplog=caplog,
        fail_send=True,
    )
    assert "LLM will not see the steered message until the next turn" in caplog.text
    assert not any(isinstance(e, InjectionConsumedEvent) for e in events)


async def test_adapter_mixed_text_and_image_declined_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    mixed_injection = CreateResponseRequest(
        model="test-model",
        input=[
            {"type": "input_text", "text": "see attached screenshot"},
            {"type": "input_image", "image_url": "data:image/png;base64,AA=="},
        ],
        injection_id="inj_mixed",
    )
    mixed_injection._persisted_item_id = "item_mixed"

    events, probe, executor = await _run_adapter_turn_with_injections(
        tmp_path=tmp_path,
        mode="live_release",
        opted=True,
        injections=[mixed_injection],
        caplog=caplog,
    )
    assert executor.supports_live_message_queue() is True
    assert not (probe / "queued.jsonl").exists()
    assert not any(isinstance(e, InjectionConsumedEvent) for e in events)
    assert "LLM will not see the steered message until the next turn" in caplog.text


async def test_non_acp_executor_receives_unhashable_block_type_without_type_error() -> None:
    received: list[Any] = []

    class _NonAcpExecutor:
        def preserves_message_content_blocks(self) -> bool:
            return False

        async def enqueue_session_message(self, _session_key: str, content: Any) -> bool:
            received.append(content)
            return True

    msg = MessageEvent(
        type="message",
        role="user",
        model="test-model",
        content=[{"type": [], "text": "old text path"}],
        injection_id="inj_non_acp",
    )
    req = msg.to_create_request()
    executor = _NonAcpExecutor()
    adapter = ExecutorAdapter(executor_factory=lambda: executor)  # type: ignore[arg-type,return-value]
    ctx = TurnContext("resp_non_acp", asyncio.Queue(), asyncio.Event(), session_id="sess_non_acp")
    emitted: list[Any] = []
    orig_emit = ctx.emit
    ctx.emit = lambda ev: (emitted.append(ev), orig_emit(ev))  # type: ignore[assignment]

    watcher = asyncio.create_task(adapter._watch_injections(ctx, executor))  # type: ignore[arg-type]
    try:
        ctx._injection_queue.put_nowait(req)
        ctx._injection_queue.put_nowait(None)
        await asyncio.wait_for(watcher, timeout=5.0)
    finally:
        if not watcher.done():
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher

    assert received == ["old text path"]
    assert [e.injection_id for e in emitted if isinstance(e, InjectionConsumedEvent)] == [
        "inj_non_acp"
    ]

    # Negotiated ACP midturn queue also safely declines unhashable block types without TypeError.
    port = _FakePort(session_id="sess-unhashable")
    queue = MidTurnMessageQueue(port, (NamespaceGrant(_NS, (1,)),))  # type: ignore[arg-type]
    queue.set_negotiation(
        {_NS: {"offered": [1], "acked": 1, "features": [USER_MESSAGE_QUEUED_FEATURE]}}
    )
    fake_exec = _FakeExecutor()
    with midturn_delivery_scope(req, _FakeCtx()):
        assert await queue.enqueue(fake_exec, "old text path") is EnqueueOutcome.REFUSED
    assert (
        await queue.enqueue(fake_exec, [{"type": [], "text": "old text path"}])
        is EnqueueOutcome.REFUSED
    )
    assert port.sent == []


async def test_prompt_meta_reserves_user_message_against_client_acp_meta(tmp_path: Path) -> None:
    # 1. Unit check on MidTurnMessageQueue.prompt_meta with client-supplied acp_meta in base.
    port = _FakePort(session_id="sess-reserve")
    queue = MidTurnMessageQueue(port, (NamespaceGrant(_NS, (1,)),))  # type: ignore[arg-type]
    queue.set_negotiation(
        {_NS: {"offered": [1], "acked": 1, "features": [USER_MESSAGE_QUEUED_FEATURE]}}
    )
    base_with_spoof = {
        _META_INPUT_ITEM_ID: None,
        f"{_NS}/user_message": {"v": 1, "messageId": "spoofed"},
        f"{_NS}/custom": "keep-me",
    }
    assert queue.prompt_meta(None, base=base_with_spoof) == {
        _META_INPUT_ITEM_ID: None,
        f"{_NS}/custom": "keep-me",
    }
    assert queue.prompt_meta("   ", base=base_with_spoof) == {
        _META_INPUT_ITEM_ID: None,
        f"{_NS}/custom": "keep-me",
    }
    assert queue.prompt_meta("item_server", base=base_with_spoof) == {
        _META_INPUT_ITEM_ID: None,
        f"{_NS}/custom": "keep-me",
        f"{_NS}/user_message": {"v": 1, "messageId": "item_server"},
    }

    # 2. Real AcpExecutor.run_turn check combining build_prompt_meta and _acp_mtq.meta.
    probe = tmp_path / "probe_reserve"
    probe.mkdir(parents=True, exist_ok=True)
    (probe / "release").write_text("1", encoding="utf-8")
    script = _write_fake_agent(tmp_path)
    executor = AcpExecutor(
        AcpAgentConfig(
            name="demo-reserve",
            command=f"{sys.executable} {script} live_release {probe}",
            acp_extensions=(f"{_NS}@1",),
            standard_subagents=False,
        ),
        cwd=str(tmp_path),
    )
    journal = SessionReportJournal(
        "conv_reserve",
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / "journal_reserve",
    )
    journal.acquire_owner()
    executor.enable_session_extensions(
        requested=(f"{_NS}@1",),
        observed=True,
        report_features=(EXTENSION_RELAY_FEATURE,),
    )
    executor.set_session_report_sink(journal)
    executor.bind_session_action_origin("tok-1", None, "gen-1", "ctx-1", response_id="resp-1")

    client_acp_meta = {
        f"{_NS}/user_message": {"v": 1, "messageId": "spoofed-by-client"},
        f"{_NS}/custom": "preserved",
    }
    try:
        # Turn 1: missing input_item_id -> strips client <ns>/user_message, keeps <ns>/custom.
        async for _ in executor.run_turn(
            [{"role": "user", "content": "turn without id", "acp_meta": client_acp_meta}],
            [],
            "",
        ):
            pass

        # Turn 2: valid input_item_id -> overrides client <ns>/user_message with server value.
        async for _ in executor.run_turn(
            [
                {
                    "role": "user",
                    "content": "turn with id",
                    "input_item_id": "item_server_2",
                    "acp_meta": client_acp_meta,
                }
            ],
            [],
            "",
        ):
            pass
    finally:
        await executor.close()

    prompt_rows = [json.loads(line) for line in (probe / "prompts.jsonl").read_text().splitlines()]
    assert len(prompt_rows) == 2

    turn1_meta = prompt_rows[0]["_meta"]
    assert f"{_NS}/user_message" not in turn1_meta
    assert turn1_meta[f"{_NS}/custom"] == "preserved"

    turn2_meta = prompt_rows[1]["_meta"]
    assert turn2_meta[f"{_NS}/user_message"] == {"v": 1, "messageId": "item_server_2"}
    assert turn2_meta[f"{_NS}/custom"] == "preserved"
