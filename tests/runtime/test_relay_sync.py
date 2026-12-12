"""Unit tests for omnigent.runtime.relay_sync."""

from __future__ import annotations

import asyncio
from typing import Any

from omnigent.runner.acp_elicitation_ledger import AcpElicitationLedger
from omnigent.runtime import inflight_text
from omnigent.runtime.relay_sync import (
    RELAY_SYNC_EVENT_TYPE,
    RelaySyncTracker,
    RelayTurnState,
    is_relay_flush_boundary,
    is_relay_text_delta,
    is_relay_turn_terminal,
    requeue_event_front,
    seed_inflight_from_sync,
)


def test_shared_predicates_match_relay_boundaries() -> None:
    """Shared predicates classify text deltas, flush boundaries, and terminal events."""
    assert is_relay_text_delta({"type": "response.output_text.delta", "delta": "hi"})
    assert is_relay_text_delta(
        {"type": "response.output_text.delta", "delta": "hi", "message_id": "msg_1"}
    )
    assert not is_relay_text_delta(
        {"type": "response.output_text.delta", "delta": "hi", "message_id": "msg_1", "index": 0}
    )

    assert is_relay_flush_boundary(
        {
            "type": "response.output_item.done",
            "item": {"type": "function_call", "status": "completed"},
        }
    )
    assert not is_relay_flush_boundary(
        {
            "type": "response.output_item.done",
            "item": {"type": "function_call", "status": "in_progress"},
        }
    )
    assert is_relay_flush_boundary(
        {
            "type": "response.output_item.done",
            "item": {"type": "message", "role": "assistant"},
        }
    )
    assert not is_relay_flush_boundary(
        {
            "type": "response.output_item.done",
            "item": {"type": "message", "role": "user"},
        }
    )
    assert is_relay_flush_boundary({"type": "session.created", "child_session_id": "conv_child"})
    assert not is_relay_flush_boundary({"type": "session.created", "child_session_id": ""})

    for evt_type in (
        "response.completed",
        "response.failed",
        "response.cancelled",
        "response.incomplete",
    ):
        assert is_relay_turn_terminal({"type": evt_type})
    for status in ("idle", "error", "failed"):
        assert is_relay_turn_terminal({"type": "session.status", "status": status})
    assert not is_relay_turn_terminal({"type": "session.status", "status": "running"})
    assert not is_relay_turn_terminal({"type": "session.status", "status": "waiting"})


def test_relay_turn_state_coalesces_deltas_and_idempotent_sync() -> None:
    """Deltas without a flush boundary coalesce keeping first identity; sync is idempotent."""
    state = RelayTurnState()
    state.observe_in_progress({"id": "resp_1", "model": "agent-1", "status": "in_progress"})
    state.append_delta("A1-", message_id="msg_a", acp_meta={"ns": {"k": 1}})
    state.append_delta("A2", message_id="msg_a")

    sync = state.to_sync_event()
    assert sync is not None
    assert sync["type"] == RELAY_SYNC_EVENT_TYPE
    assert sync["response_id"] == "resp_1"
    assert sync["model"] == "agent-1"
    assert sync["segment"] == {
        "message_id": "msg_a",
        "text": "A1-A2",
        "acp_meta": {"ns": {"k": 1}},
    }

    # Applying the same sync frame twice never duplicates text.
    restored = RelayTurnState()
    restored.apply_sync_event(sync)
    restored.apply_sync_event(sync)
    assert restored.chunks == ["A1-A2"]
    assert restored.active_message_id == "msg_a"

    # Interleaved message_id without a flush boundary coalesces into the same segment,
    # keeping the first non-empty message_id and acp_meta.
    restored.append_delta("-B1", message_id="msg_b", acp_meta={"ns": {"k": 2}})
    assert "".join(restored.chunks) == "A1-A2-B1"
    assert restored.active_message_id == "msg_a"
    assert restored.active_acp_meta == {"ns": {"k": 1}}

    # If the opening delta had no message_id/meta, the first subsequent non-empty value fills it.
    late_id = RelayTurnState()
    late_id.append_delta("x")
    late_id.append_delta("y", message_id="msg_late", acp_meta={"ns": {"k": 3}})
    assert "".join(late_id.chunks) == "xy"
    assert late_id.active_message_id == "msg_late"
    assert late_id.active_acp_meta == {"ns": {"k": 3}}


def test_tracker_keeps_header_across_flush_and_clears_on_terminal() -> None:
    """Flush clears only the open segment; terminal clears turn; running does not clear."""
    tracker = RelaySyncTracker()
    assert tracker.snapshot_event("s1") is None

    tracker.observe_delivered(
        "s1", {"type": "response.in_progress", "response": {"id": "resp_9", "model": "m9"}}
    )
    tracker.observe_delivered(
        "s1", {"type": "response.output_text.delta", "delta": "alpha", "message_id": "msg_1"}
    )
    tracker.observe_delivered("s1", {"type": "session.status", "status": "running"})
    snap = tracker.snapshot_event("s1")
    assert snap is not None and snap["segment"]["text"] == "alpha"

    # Additional deltas before a flush boundary coalesce under the first message_id.
    tracker.observe_delivered(
        "s1", {"type": "response.output_text.delta", "delta": "beta", "message_id": "msg_2"}
    )
    snap2 = tracker.snapshot_event("s1")
    assert snap2 is not None and snap2["segment"] == {
        "message_id": "msg_1",
        "text": "alphabeta",
        "acp_meta": None,
    }

    # Flush boundary clears segment but preserves response_id/model for tool outputs & next msg.
    tracker.observe_delivered(
        "s1",
        {
            "type": "response.output_item.done",
            "item": {"type": "function_call", "status": "completed"},
        },
    )
    snap3 = tracker.snapshot_event("s1")
    assert snap3 is not None
    assert snap3["response_id"] == "resp_9"
    assert snap3["model"] == "m9"
    assert snap3["segment"] is None

    # A new delta after the flush boundary starts a clean segment with its own message_id.
    tracker.observe_delivered(
        "s1", {"type": "response.output_text.delta", "delta": "gamma", "message_id": "msg_3"}
    )
    snap4 = tracker.snapshot_event("s1")
    assert snap4 is not None and snap4["segment"] == {
        "message_id": "msg_3",
        "text": "gamma",
        "acp_meta": None,
    }

    # Terminal clears everything.
    tracker.observe_delivered("s1", {"type": "response.completed", "response": {"id": "resp_9"}})
    assert tracker.snapshot_event("s1") is None


def test_requeue_event_front_preserves_order_and_honors_ledger_filter() -> None:
    """requeue_event_front inserts at front on plain and ledger-guarded queues."""
    plain: asyncio.Queue[dict[str, str]] = asyncio.Queue()
    plain.put_nowait({"id": "2"})
    plain.put_nowait({"id": "3"})
    requeue_event_front(plain, {"id": "1"})
    assert [plain.get_nowait()["id"] for _ in range(3)] == ["1", "2", "3"]

    # Ledger-guarded queue drops stale elicit_acp_* card without rotating live items.
    queues: dict[str, asyncio.Queue[dict[str, Any]]] = {}
    ledger = AcpElicitationLedger(queues)
    stale_card = {
        "type": "response.elicitation_request",
        "elicitation_id": "elicit_acp_settled",
    }
    ledger.observe("s1", stale_card)
    ledger.observe(
        "s1", {"type": "response.elicitation_resolved", "elicitation_id": "elicit_acp_settled"}
    )
    guarded = queues["s1"]
    guarded.put_nowait({"id": "first"})
    guarded.put_nowait({"id": "second"})
    requeue_event_front(guarded, stale_card)
    assert guarded.qsize() == 2
    assert [guarded.get_nowait()["id"] for _ in range(2)] == ["first", "second"]

    # Non-stale item still rotates cleanly to the front of a guarded queue.
    guarded.put_nowait({"id": "b"})
    requeue_event_front(guarded, {"id": "a"})
    assert [guarded.get_nowait()["id"] for _ in range(2)] == ["a", "b"]


def test_seed_inflight_from_sync_keeps_post_restart_acp_deltas_response_scoped() -> None:
    """Seeding inflight_text restores active response + ACP identity so next deltas stay merged."""
    inflight_text.reset_for_tests()
    try:
        state = RelayTurnState()
        state.observe_in_progress({"id": "resp_seed", "model": "agent-s", "status": "in_progress"})
        state.append_delta("pre-", message_id="msg_seed", acp_meta={"com.example/ns": {"v": 1}})

        seed_inflight_from_sync(inflight_text, "conv_seed", state)
        # Post-restart delta omits acp_meta; it must append to response-scoped buffer, not native.
        inflight_text.record_publish(
            "conv_seed",
            {"type": "response.output_text.delta", "delta": "post", "message_id": "msg_seed"},
        )
        snap = inflight_text.snapshot_for("conv_seed")
        assert [ev["type"] for ev in snap] == ["response.created", "response.output_text.delta"]
        assert snap[0]["response"]["id"] == "resp_seed"
        assert snap[1]["delta"] == "pre-post"
        assert snap[1]["message_id"] == "msg_seed"
        assert snap[1]["acp_meta"] == {"com.example/ns": {"v": 1}}
    finally:
        inflight_text.reset_for_tests()
