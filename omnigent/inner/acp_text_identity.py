"""ACP root text delta identity and filtered ``_meta`` passthrough.

Validates ACP ``messageId`` on root ``agent_message_chunk`` updates and
attaches namespace-filtered ``_meta`` whenever ``messageId`` switches
within an extension-opted session.
"""

from __future__ import annotations

from collections.abc import Mapping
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
