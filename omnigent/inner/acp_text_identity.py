"""ACP root text delta identity and filtered ``_meta`` passthrough.

Validates ACP ``messageId`` on root ``agent_message_chunk`` updates and
attaches namespace-filtered ``_meta`` whenever ``messageId`` switches
within an extension-opted session.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from omnigent.acp_extensions import filter_meta
from omnigent.inner.acp_negotiation import SessionExtensionPolicy
from omnigent.inner.executor import TextChunk

MAX_ACP_MESSAGE_ID_LEN = 512


def parse_acp_message_id(raw: object) -> str | None:
    """Return a valid ACP ``messageId`` (1..512-char str), or ``None``."""
    if not isinstance(raw, str):
        return None
    if not (1 <= len(raw) <= MAX_ACP_MESSAGE_ID_LEN):
        return None
    return raw


class TextIdentityTracker:
    """One-slot per-turn tracker for ACP root text ``messageId`` switches."""

    def __init__(self) -> None:
        self._last_meta_message_id: str | None = None

    @property
    def last_message_id(self) -> str | None:
        """Return the last valid ``messageId`` emitted in the current turn."""
        return self._last_meta_message_id

    def reset(self) -> None:
        """Reset turn state so the first delta of the next turn carries meta."""
        self._last_meta_message_id = None

    def build(
        self,
        text: str,
        update: Mapping[str, Any],
        policy: SessionExtensionPolicy | None,
    ) -> TextChunk:
        """Build a :class:`TextChunk` for one root ``agent_message_chunk``."""
        if policy is None or not policy.grants:
            return TextChunk(text=text)
        message_id = parse_acp_message_id(update.get("messageId"))
        if message_id is None:
            return TextChunk(text=text)
        meta: dict[str, Any] | None = None
        if message_id != self._last_meta_message_id:
            self._last_meta_message_id = message_id
            namespaces = tuple(grant.namespace for grant in policy.grants)
            meta = filter_meta(update.get("_meta"), namespaces)
        return TextChunk(text=text, message_id=message_id, meta=meta)


@dataclass
class InFlightTextSegment:
    """Ordered response-scoped text segment preserving ACP identity and switch meta."""

    message_id: str | None = None
    acp_meta: dict[str, Any] | None = None
    parts: list[str] = field(default_factory=list)


@dataclass
class InFlightTextBuffer:
    """Ordered response-scoped text segments plus retained active attribution."""

    segments: list[InFlightTextSegment] = field(default_factory=list)
    last_message_id: str | None = None
    last_acp_meta: dict[str, Any] | None = None
    has_acp_identity: bool = False

    def append(self, event: Mapping[str, Any], delta: str) -> None:
        """Append *delta*, coalescing same-``message_id`` chunks and retaining attribution."""
        raw_mid = event.get("message_id")
        mid = raw_mid if isinstance(raw_mid, str) and raw_mid else None
        raw_meta = event.get("acp_meta")
        meta = copy.deepcopy(raw_meta) if mid is not None and isinstance(raw_meta, dict) else None
        if mid is not None:
            if mid == self.last_message_id:
                if meta is not None:
                    self.last_acp_meta = copy.deepcopy(meta)
                elif self.last_acp_meta is not None and not any(
                    seg.message_id == mid for seg in self.segments
                ):
                    meta = copy.deepcopy(self.last_acp_meta)
            else:
                self.last_message_id = mid
                self.last_acp_meta = copy.deepcopy(meta) if meta is not None else None
            if meta is not None:
                self.has_acp_identity = True
        if self.segments and self.segments[-1].message_id == mid:
            self.segments[-1].parts.append(delta)
            if self.segments[-1].acp_meta is None and meta is not None:
                self.segments[-1].acp_meta = meta
            return
        self.segments.append(InFlightTextSegment(message_id=mid, acp_meta=meta, parts=[delta]))

    def clear(self) -> None:
        """Clear uncommitted text segments while retaining active attribution."""
        self.segments.clear()

    def clear_if_matches(self, committed_text: str) -> None:
        """Clear uncommitted segments when their joined text matches *committed_text*."""
        if (
            self.segments
            and "".join("".join(seg.parts) for seg in self.segments) == committed_text
        ):
            self.segments.clear()

    def replay_events(self) -> list[dict[str, Any]]:
        """Build replay ``response.output_text.delta`` events for non-empty segments."""
        events: list[dict[str, Any]] = []
        for seg in self.segments:
            text = "".join(seg.parts)
            if not text:
                continue
            ev: dict[str, Any] = {"type": "response.output_text.delta", "delta": text}
            if seg.message_id is not None:
                ev["message_id"] = seg.message_id
            if seg.acp_meta is not None:
                ev["acp_meta"] = copy.deepcopy(seg.acp_meta)
            events.append(ev)
        return events


def is_native_message_delta(
    event: Mapping[str, Any],
    *,
    has_active_response: bool,
    has_acp_identity: bool = False,
) -> bool:
    """Return whether a text delta belongs to the native message-scoped buffer.

    Indexed native deltas (integer ``index``) always use the native buffer.
    Index-less deltas with ``message_id`` stay on the response-scoped buffer
    when an active response lifecycle is in flight or ACP identity metadata is
    present; legacy external previews outside an active response keep native
    idle-surviving behavior even after an earlier ID-less external delta.
    """
    message_id = event.get("message_id")
    if not isinstance(message_id, str) or not message_id:
        return False
    index = event.get("index")
    if isinstance(index, int) and not isinstance(index, bool):
        return True
    if has_active_response or has_acp_identity:
        return False
    return not isinstance(event.get("acp_meta"), dict)
