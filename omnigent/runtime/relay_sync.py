"""Runtime-neutral runner-to-server relay synchronization for mid-message restarts.

Maintains the exact delivered turn and open assistant text segment state on the
runner so a restarted or reconnected server can restore active response identity,
message identity, and pre-restart text before consuming post-restart deltas.
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

RELAY_SYNC_EVENT_TYPE = "session.relay_sync"

_TERMINAL_RESPONSE_EVENT_TYPES = frozenset(
    {
        "response.completed",
        "response.failed",
        "response.cancelled",
        "response.incomplete",
    }
)
_TERMINAL_STATUS_VALUES = frozenset({"idle", "error", "failed"})


def is_relay_text_delta(event: Mapping[str, Any]) -> bool:
    """Return True for index-less assistant text deltas accumulated by the relay."""
    return event.get("type") == "response.output_text.delta" and event.get("index") is None


def is_relay_flush_boundary(event: Mapping[str, Any]) -> bool:
    """Return True for in-turn boundaries that flush buffered text without ending the turn."""
    evt_type = event.get("type")
    if evt_type == "session.created":
        child_id = event.get("child_session_id")
        return isinstance(child_id, str) and bool(child_id)
    if evt_type == "response.output_item.done":
        item = event.get("item")
        if not isinstance(item, Mapping):
            return False
        item_type = item.get("type")
        if item_type == "function_call":
            return item.get("status") == "completed"
        if item_type == "message":
            return item.get("role") == "assistant"
    return False


def is_relay_turn_terminal(event: Mapping[str, Any]) -> bool:
    """Return True for events that end the active relayed turn."""
    evt_type = event.get("type")
    if evt_type in _TERMINAL_RESPONSE_EVENT_TYPES:
        return True
    if evt_type == "session.status":
        status = event.get("status")
        return isinstance(status, str) and status in _TERMINAL_STATUS_VALUES
    return False


@dataclass
class RelayTextSegment:
    """Buffered assistant text segment with optional stream message identity."""

    message_id: str | None = None
    chunks: list[str] = field(default_factory=list)
    acp_meta: dict[str, Any] | None = None


@dataclass
class RelayTurnState:
    """Active turn header and currently open assistant text segment across relay reconnects."""

    response_id: str | None = None
    model: str | None = None
    response: dict[str, Any] | None = None
    chunks: list[str] = field(default_factory=list)
    _message_id: str | None = None
    _acp_meta: dict[str, Any] | None = None

    @property
    def active_message_id(self) -> str | None:
        """Return the open segment message id when buffered chunks are present."""
        return self._message_id if self.chunks else None

    @property
    def active_acp_meta(self) -> dict[str, Any] | None:
        """Return a deep copy of the open segment metadata when buffered chunks are present."""
        if not self.chunks or self._acp_meta is None:
            return None
        return copy.deepcopy(self._acp_meta)

    @property
    def segment(self) -> RelayTextSegment | None:
        """Return a copy of the active text segment, or None when empty."""
        if not self.chunks:
            return None
        return RelayTextSegment(
            message_id=self._message_id,
            chunks=list(self.chunks),
            acp_meta=copy.deepcopy(self._acp_meta),
        )

    def observe_in_progress(self, response_obj: Any) -> None:
        """Record response header fields from a response.in_progress payload."""
        if not isinstance(response_obj, Mapping):
            return
        raw_rid = response_obj.get("id")
        if isinstance(raw_rid, str) and raw_rid:
            if self.response_id is not None and self.response_id != raw_rid:
                self.clear_segment()
            self.response_id = raw_rid
        raw_model = response_obj.get("model")
        if isinstance(raw_model, str) and raw_model:
            self.model = raw_model
        self.response = copy.deepcopy(dict(response_obj))

    def append_delta(
        self,
        delta: str,
        *,
        message_id: str | None = None,
        acp_meta: Mapping[str, Any] | None = None,
    ) -> RelayTextSegment | None:
        """Append delta to the open segment, returning a completed prior segment on id switch."""
        if not isinstance(delta, str) or not delta:
            return None
        mid = message_id if isinstance(message_id, str) and message_id else None
        meta = copy.deepcopy(dict(acp_meta)) if isinstance(acp_meta, Mapping) else None
        if not self.chunks:
            self._message_id = mid
            self._acp_meta = meta
            self.chunks.append(delta)
            return None
        if mid != self._message_id:
            prior = RelayTextSegment(
                message_id=self._message_id,
                chunks=list(self.chunks),
                acp_meta=copy.deepcopy(self._acp_meta),
            )
            self.chunks[:] = [delta]
            self._message_id = mid
            self._acp_meta = meta
            return prior
        self.chunks.append(delta)
        if self._acp_meta is None and meta is not None:
            self._acp_meta = meta
        return None

    def observe_text_delta(self, event: Mapping[str, Any]) -> RelayTextSegment | None:
        """Extract delta/identity fields from an SSE text delta event and append them."""
        delta = event.get("delta")
        if not isinstance(delta, str) or not delta:
            return None
        raw_mid = event.get("message_id")
        raw_meta = event.get("acp_meta")
        return self.append_delta(
            delta,
            message_id=raw_mid if isinstance(raw_mid, str) and raw_mid else None,
            acp_meta=raw_meta if isinstance(raw_meta, Mapping) else None,
        )

    def clear_segment(self) -> None:
        """Clear only the currently open text segment, preserving turn header fields."""
        self.chunks.clear()
        self._message_id = None
        self._acp_meta = None

    def clear_turn(self, *, preserve_unflushed: bool = False) -> None:
        """Reset active turn header and (unless preserved for retry) the open text segment."""
        self.response_id = None
        self.model = None
        self.response = None
        if not preserve_unflushed or not self.chunks:
            self.clear_segment()

    def on_session_running(self) -> None:
        """Drop unattached text when a new turn starts without wiping synced active-turn text."""
        if self.response_id is None:
            self.clear_segment()

    def on_session_status(self, status: str, current_response_id: str | None) -> str | None:
        """Update turn/segment state for a session.status edge and return updated response_id."""
        if status == "running":
            self.on_session_running()
            return current_response_id
        if status in _TERMINAL_STATUS_VALUES:
            self.clear_turn()
            return None
        return current_response_id

    def to_sync_event(self) -> dict[str, Any] | None:
        """Build a session.relay_sync snapshot frame, or None when idle."""
        if self.response_id is None and not self.chunks:
            return None
        segment_payload = (
            {
                "message_id": self._message_id,
                "text": "".join(self.chunks),
                "acp_meta": copy.deepcopy(self._acp_meta),
            }
            if self.chunks
            else None
        )
        return {
            "type": RELAY_SYNC_EVENT_TYPE,
            "response_id": self.response_id,
            "model": self.model,
            "response": copy.deepcopy(self.response),
            "segment": segment_payload,
        }

    def apply_sync_event(self, event: Mapping[str, Any]) -> None:
        """Replace turn and segment state idempotently from a session.relay_sync frame."""
        raw_rid = event.get("response_id")
        self.response_id = raw_rid if isinstance(raw_rid, str) and raw_rid else None
        raw_model = event.get("model")
        self.model = raw_model if isinstance(raw_model, str) and raw_model else None
        raw_resp = event.get("response")
        self.response = copy.deepcopy(dict(raw_resp)) if isinstance(raw_resp, Mapping) else None
        raw_seg = event.get("segment")
        if isinstance(raw_seg, Mapping):
            text = raw_seg.get("text")
            if isinstance(text, str) and text:
                raw_mid = raw_seg.get("message_id")
                raw_meta = raw_seg.get("acp_meta")
                self.chunks[:] = [text]
                self._message_id = raw_mid if isinstance(raw_mid, str) and raw_mid else None
                self._acp_meta = (
                    copy.deepcopy(dict(raw_meta)) if isinstance(raw_meta, Mapping) else None
                )
                return
        self.clear_segment()


class RelaySyncTracker:
    """Runner-side per-session checkpoint of delivered turn and open text segment state."""

    def __init__(self) -> None:
        self._states: dict[str, RelayTurnState] = {}

    def observe_delivered(self, session_id: str, event: Mapping[str, Any]) -> None:
        """Advance checkpoint state after an SSE event has been delivered to the server."""
        if is_relay_turn_terminal(event):
            self._states.pop(session_id, None)
            return
        evt_type = event.get("type")
        if evt_type == "response.in_progress":
            resp_obj = event.get("response")
            if isinstance(resp_obj, Mapping):
                state = self._states.setdefault(session_id, RelayTurnState())
                state.observe_in_progress(resp_obj)
                if state.response_id is None and not state.chunks:
                    self._states.pop(session_id, None)
            return
        if is_relay_text_delta(event):
            delta = event.get("delta")
            if isinstance(delta, str) and delta:
                state = self._states.setdefault(session_id, RelayTurnState())
                state.observe_text_delta(event)
            return
        if is_relay_flush_boundary(event):
            state = self._states.get(session_id)
            if state is not None:
                state.clear_segment()
                if state.response_id is None:
                    self._states.pop(session_id, None)

    def snapshot_event(self, session_id: str) -> dict[str, Any] | None:
        """Return a session.relay_sync snapshot frame for session_id, or None when idle."""
        state = self._states.get(session_id)
        return state.to_sync_event() if state is not None else None

    def discard(self, session_id: str) -> None:
        """Drop tracked state for a deleted session."""
        self._states.pop(session_id, None)


def requeue_event_front(queue: asyncio.Queue[Any], event: Any) -> None:
    """Re-insert an undelivered event at the front of queue while honoring put filters."""
    before = queue.qsize()
    queue.put_nowait(event)
    if queue.qsize() > before:
        backing = getattr(queue, "_queue", None)
        if backing is not None and hasattr(backing, "rotate"):
            backing.rotate(1)


def seed_inflight_from_sync(
    inflight_text_mod: Any, session_id: str, state: RelayTurnState
) -> None:
    """Populate server inflight_text from synced relay state without broadcasting live deltas."""
    inflight_text_mod.discard(session_id)
    if state.response_id is not None:
        resp_obj = copy.deepcopy(state.response) if isinstance(state.response, dict) else {}
        resp_obj.setdefault("id", state.response_id)
        if state.model is not None:
            resp_obj.setdefault("model", state.model)
        inflight_text_mod.record_publish(
            session_id,
            {"type": "response.in_progress", "response": resp_obj},
        )
    if state.chunks:
        text = "".join(state.chunks)
        if text:
            delta_event: dict[str, Any] = {
                "type": "response.output_text.delta",
                "delta": text,
            }
            if state.active_message_id is not None:
                delta_event["message_id"] = state.active_message_id
            meta = state.active_acp_meta
            if meta is not None:
                delta_event["acp_meta"] = meta
            inflight_text_mod.record_publish(session_id, delta_event)


def apply_relay_sync(
    state: RelayTurnState,
    event: Mapping[str, Any],
    session_id: str,
    active_response_cache: Any,
    inflight_text_mod: Any,
) -> tuple[str | None, str | None]:
    """Apply a session.relay_sync frame to relay state, active cache, and inflight_text."""
    state.apply_sync_event(event)
    if state.response_id is not None:
        active_response_cache[session_id] = state.response_id
    seed_inflight_from_sync(inflight_text_mod, session_id, state)
    return state.response_id, state.model


async def flush_switched_segment(
    state: RelayTurnState,
    event: Mapping[str, Any],
    flush_fn: Callable[..., Awaitable[None]],
    conversation_store: Any,
    session_id: str,
) -> None:
    """Append a relayed text delta and flush the completed prior segment on message_id switch."""
    if (prior := state.observe_text_delta(event)) is not None:
        await flush_fn(
            conversation_store,
            session_id,
            prior.chunks,
            state.response_id,
            state.model,
            evaluate_response_phase=True,
            turn_final=False,
            message_id=prior.message_id,
        )


__all__ = [
    "RELAY_SYNC_EVENT_TYPE",
    "RelaySyncTracker",
    "RelayTextSegment",
    "RelayTurnState",
    "apply_relay_sync",
    "flush_switched_segment",
    "is_relay_flush_boundary",
    "is_relay_text_delta",
    "is_relay_turn_terminal",
    "requeue_event_front",
    "seed_inflight_from_sync",
]
