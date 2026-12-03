"""Tests for the runner-side ACP elicitation reconnect ledger."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from typing import Any

import httpx
import pytest

from omnigent.runner.acp_elicitation_ledger import AcpElicitationLedger
from omnigent.runner.app import create_runner_app
from omnigent.runtime import pending_elicitations


def _acp_card(elicitation_id: str = "elicit_acp_abc123", req_id: int = 10) -> dict[str, Any]:
    return {
        "type": "response.elicitation_request",
        "elicitation_id": elicitation_id,
        "params": {
            "mode": "form",
            "message": "Confirm deployment?",
            "requestedSchema": {
                "type": "object",
                "properties": {"choice": {"type": "string"}},
                "required": ["choice"],
            },
            "acp": {
                "_meta": {"com.example/demo/prompt": {"v": 1, "promptId": "p_1"}},
                "diag": {"requestId": req_id, "sessionId": "acp-root-1"},
            },
        },
    }


def test_ledger_tracks_only_acp_ids() -> None:
    """Only elicit_acp_* requests are tracked; policy/MCP/Pi cards are ignored."""
    ledger = AcpElicitationLedger()
    ledger.observe("s1", _acp_card("elicit_acp_1", req_id=1))
    ledger.observe("s1", _acp_card("elicit_policy_1", req_id=2))
    ledger.observe("s1", _acp_card("elicit_mcp_1", req_id=3))
    ledger.observe("s1", _acp_card("elicit_pi_1", req_id=4))
    ledger.observe("s1", {"type": "response.output_text.delta", "delta": "hi"})

    pending = ledger.pending()
    assert len(pending) == 1
    assert pending[0][0] == "s1"
    assert pending[0][1]["elicitation_id"] == "elicit_acp_1"


@pytest.mark.parametrize(
    "terminal_type",
    [
        "response.completed",
        "response.failed",
        "response.incomplete",
        "response.cancelled",
    ],
)
def test_ledger_drops_on_resolved_and_turn_end(terminal_type: str) -> None:
    """Resolved events drop one id; turn-terminal events drop all cards for that session."""
    ledger = AcpElicitationLedger()
    card1 = _acp_card("elicit_acp_one", req_id=1)
    card2 = _acp_card("elicit_acp_two", req_id=2)
    other = _acp_card("elicit_acp_other", req_id=3)

    ledger.observe("s1", card1)
    ledger.observe("s1", card1)  # idempotent re-observe
    ledger.observe("s1", card2)
    ledger.observe("s2", other)
    assert [ev["elicitation_id"] for _, ev in ledger.pending("s1")] == [
        "elicit_acp_one",
        "elicit_acp_two",
    ]

    ledger.observe(
        "s1", {"type": "response.elicitation_resolved", "elicitation_id": "elicit_acp_one"}
    )
    assert [ev["elicitation_id"] for _, ev in ledger.pending("s1")] == ["elicit_acp_two"]

    ledger.observe("s1", {"type": terminal_type})
    assert ledger.pending("s1") == []
    assert [ev["elicitation_id"] for _, ev in ledger.pending("s2")] == ["elicit_acp_other"]


def test_republish_is_verbatim() -> None:
    """republish emits deep copies with identical elicitation_id and params.acp."""
    ledger = AcpElicitationLedger()
    original = _acp_card("elicit_acp_verbatim", req_id=77)
    ledger.observe("s1", original)
    # Mutating the source event after observe must not affect stored state.
    original["params"]["acp"]["diag"]["requestId"] = 999

    published: list[tuple[str, dict[str, Any]]] = []
    count = ledger.republish(lambda sid, ev: published.append((sid, dict(ev))))
    assert count == 1
    assert published == [("s1", _acp_card("elicit_acp_verbatim", req_id=77))]

    # Mutating a pending() copy must not corrupt subsequent republishes.
    snap = ledger.pending("s1")
    snap[0][1]["params"]["acp"]["_meta"]["injected"] = True
    assert ledger.pending("s1")[0][1] == _acp_card("elicit_acp_verbatim", req_id=77)


def _extract_publish_event(app: Any) -> Callable[[str, Mapping[str, object]], None]:
    catch_up = app.state.catch_up_scan
    freevars = catch_up.__code__.co_freevars
    closure = catch_up.__closure__ or ()
    for name, cell in zip(freevars, closure, strict=True):
        if name == "_publish_event":
            return cell.cell_contents
    raise AssertionError("_publish_event closure not found on catch_up_scan")


class _MinimalServerClient:
    """Minimal stub answering runner catch-up HTTP calls without network."""

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        del kwargs
        return httpx.Response(200, json={"data": []}, request=httpx.Request("GET", url))

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        del kwargs
        return httpx.Response(202, request=httpx.Request("POST", url))


@pytest.mark.asyncio
async def test_server_restart_republishes_pending_acp_elicitation() -> None:
    """Reconnect catch-up republishes open elicit_acp_* cards and restores server snapshot."""
    pending_elicitations.reset_for_tests()
    session_id = "conv_restart_acp_1"
    card = _acp_card("elicit_acp_restart_001", req_id=88)
    app = create_runner_app(
        process_manager=None,  # type: ignore[arg-type]
        server_client=_MinimalServerClient(),  # type: ignore[arg-type]
    )
    publish_event = _extract_publish_event(app)

    try:
        # 1. Runner publishes an open ACP elicitation card; server records it.
        publish_event(session_id, card)
        queue = app.state.session_event_queues[session_id]
        first_event = queue.get_nowait()
        pending_elicitations.record_publish(session_id, first_event)
        assert len(pending_elicitations.snapshot_for(session_id)) == 1

        # 2. Simulate server restart clearing in-memory pending_elicitations.
        pending_elicitations.reset_for_tests()
        assert pending_elicitations.snapshot_for(session_id) == []

        # 3. Runner reconnects and runs _catch_up_scan; card is republished verbatim.
        await app.state.catch_up_scan()
        republished = queue.get_nowait()
        assert republished == card
        pending_elicitations.record_publish(session_id, republished)

        restored = pending_elicitations.snapshot_for(session_id)
        assert len(restored) == 1
        assert restored[0]["elicitation_id"] == "elicit_acp_restart_001"
        assert restored[0]["params"]["acp"] == card["params"]["acp"]

        # 4. Once resolved, subsequent reconnect does not republish the card.
        publish_event(
            session_id,
            {"type": "response.elicitation_resolved", "elicitation_id": "elicit_acp_restart_001"},
        )
        _ = queue.get_nowait()
        assert app.state.acp_elicitation_ledger.pending(session_id) == []
        await app.state.catch_up_scan()
        assert queue.empty()
    finally:
        pending_elicitations.reset_for_tests()


def _find_stream_endpoint(app: Any) -> Any:
    for route in app.routes:
        if getattr(route, "path", None) == "/v1/sessions/{session_id}/stream":
            return route.endpoint
    raise AssertionError("stream_session route not found")


def _parse_sse_data(chunk: bytes) -> dict[str, Any] | None:
    text = chunk.decode("utf-8").strip()
    if not text.startswith("data: "):
        return None
    payload = text[len("data: ") :]
    if payload == "[DONE]":
        return None
    return json.loads(payload)


@pytest.mark.asyncio
async def test_stream_disconnect_mid_replay_does_not_restore_resolved_acp_card() -> None:
    """Closing stream_session at a replayed ACP card after settlement does not restore it."""
    pending_elicitations.reset_for_tests()
    session_id = "conv_stream_disconnect_acp_1"
    card = _acp_card("elicit_acp_disconnect_001", req_id=99)
    app = create_runner_app(
        process_manager=None,  # type: ignore[arg-type]
        server_client=_MinimalServerClient(),  # type: ignore[arg-type]
    )
    publish_event = _extract_publish_event(app)
    stream_session = _find_stream_endpoint(app)

    try:
        # Open stream_session BEFORE publish to also verify pre-existing queue wrapping.
        resp1 = await stream_session(session_id, accepts_inferred_status=True)
        it1 = resp1.body_iterator
        hb1 = _parse_sse_data(await anext(it1))
        assert hb1 == {"type": "session.heartbeat"}

        # 1. Publish original card and drain it through the stream.
        publish_event(session_id, card)
        ev1 = _parse_sse_data(await anext(it1))
        assert ev1 == card
        await it1.aclose()

        # 2. Server restart + reconnect catch-up replays the still-open card.
        pending_elicitations.reset_for_tests()
        await app.state.catch_up_scan()

        # 3. Drive a new stream_session iterator up to the replayed card yield.
        resp2 = await stream_session(session_id, accepts_inferred_status=True)
        it2 = resp2.body_iterator
        assert _parse_sse_data(await anext(it2)) == {"type": "session.heartbeat"}
        replayed = _parse_sse_data(await anext(it2))
        assert replayed == card

        # 4. Card settles while stream_session is paused at that yield, then stream closes.
        resolved_event = {
            "type": "response.elicitation_resolved",
            "elicitation_id": "elicit_acp_disconnect_001",
        }
        publish_event(session_id, resolved_event)
        await it2.aclose()

        # 5. Reconnect stream and feed every delivered frame to pending_elicitations.
        resp3 = await stream_session(session_id, accepts_inferred_status=True)
        it3 = resp3.body_iterator
        assert _parse_sse_data(await anext(it3)) == {"type": "session.heartbeat"}
        delivered: list[dict[str, Any]] = []
        # Put a sentinel marker after the queue tail so we read everything queued.
        publish_event(session_id, {"type": "response.output_text.delta", "delta": "done"})
        while True:
            frame = _parse_sse_data(await anext(it3))
            assert frame is not None
            delivered.append(frame)
            pending_elicitations.record_publish(session_id, frame)
            if frame.get("type") == "response.output_text.delta":
                break
        await it3.aclose()

        assert [ev["type"] for ev in delivered] == [
            "response.elicitation_resolved",
            "response.output_text.delta",
        ]
        assert pending_elicitations.snapshot_for(session_id) == []
    finally:
        pending_elicitations.reset_for_tests()


@pytest.mark.asyncio
async def test_reused_session_queue_across_runner_apps_delivers_fresh_acp_card() -> None:
    """Reusing a session queue in a second runner app rebinds filtering to the active ledger."""
    pending_elicitations.reset_for_tests()
    session_id = "conv_reused_queue_acp_1"
    card_a = _acp_card("elicit_acp_a", req_id=101)
    card_b = _acp_card("elicit_acp_b", req_id=102)
    control_card = _acp_card("elicit_policy_ctrl", req_id=103)

    app_a = create_runner_app(
        process_manager=None,  # type: ignore[arg-type]
        server_client=_MinimalServerClient(),  # type: ignore[arg-type]
    )
    publish_a = _extract_publish_event(app_a)

    try:
        # 1. Runner app A publishes elicit_acp_a and leaves it undelivered in the shared queue.
        publish_a(session_id, card_a)
        shared_queue = app_a.state.session_event_queues[session_id]
        assert shared_queue.qsize() == 1

        # 2. Runner app B starts in the same process reusing the same non-empty session queue.
        app_b = create_runner_app(
            process_manager=None,  # type: ignore[arg-type]
            server_client=_MinimalServerClient(),  # type: ignore[arg-type]
        )
        assert app_b.state.session_event_queues[session_id] is shared_queue
        publish_b = _extract_publish_event(app_b)
        stream_b = _find_stream_endpoint(app_b)

        # 3. Start stream B BEFORE publishing elicit_acp_b: stream must drop the stale app-A
        # card without raising QueueEmpty, wait cleanly, then deliver card_b and control_card.
        resp1 = await stream_b(session_id, accepts_inferred_status=True)
        it1 = resp1.body_iterator
        assert _parse_sse_data(await anext(it1)) == {"type": "session.heartbeat"}
        next_event_task = asyncio.create_task(anext(it1))
        await asyncio.sleep(0)
        assert not next_event_task.done()
        publish_b(session_id, card_b)
        publish_b(session_id, control_card)
        assert _parse_sse_data(await asyncio.wait_for(next_event_task, timeout=5)) == card_b
        assert _parse_sse_data(await anext(it1)) == control_card
        await it1.aclose()
        # Closing at the non-ACP control card preserves it on the queue unchanged.
        assert shared_queue.get_nowait() == control_card
        assert shared_queue.empty()

        # 4. Run app B catch-up replay and verify elicit_acp_b is re-delivered via stream B.
        await app_b.state.catch_up_scan()
        publish_b(session_id, control_card)
        resp2 = await stream_b(session_id, accepts_inferred_status=True)
        it2 = resp2.body_iterator
        assert _parse_sse_data(await anext(it2)) == {"type": "session.heartbeat"}
        assert _parse_sse_data(await anext(it2)) == card_b
        assert _parse_sse_data(await anext(it2)) == control_card
        await it2.aclose()
    finally:
        app_a.state.session_event_queues.pop(session_id, None)
        pending_elicitations.reset_for_tests()
