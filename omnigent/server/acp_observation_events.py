"""SSE publication helpers for ACP observation updates (extensions and future options)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

from omnigent.acp_extensions import namespace_of_key, to_grants
from omnigent.server.acp_session_settings import (
    AcpSessionSettings,
    _load_acp_session_settings,
)
from omnigent.server.schemas import SessionAcpExtensionEvent

if TYPE_CHECKING:
    from omnigent.stores.conversation_store import ConversationStore


async def publish_extension_events(
    conversation_store: ConversationStore,
    session_stream: Any,
    *,
    root_id: str,
    child_id: str | None,
    operation_observation: object,
    applied_keys: Iterable[str] | None,
) -> int:
    """Publish ``session.acp_extension`` SSE for winning root keys in opted namespaces.

    Returns the number of events published. Non-root targets, un-opted sessions,
    and keys outside the session's opted namespaces publish nothing.
    """
    if child_id is None or child_id != root_id:
        return 0
    if not applied_keys or not isinstance(operation_observation, Mapping):
        return 0
    raw_ext = operation_observation.get("extensions")
    if not isinstance(raw_ext, Mapping):
        return 0

    raw_settings = await _load_acp_session_settings(conversation_store, root_id)
    settings = AcpSessionSettings.from_dict(raw_settings)
    if settings is None or not settings.extensions:
        return 0

    opted_namespaces = tuple(grant.namespace for grant in to_grants(settings.extensions))
    published = 0
    for key in applied_keys:
        if not isinstance(key, str) or namespace_of_key(key, opted_namespaces) is None:
            continue
        entry = raw_ext.get(key)
        if not isinstance(entry, Mapping):
            continue
        seq = entry.get("seq")
        value = entry.get("value")
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 1:
            continue
        if not isinstance(value, dict):
            continue
        event = SessionAcpExtensionEvent(
            conversation_id=root_id,
            key=key,
            seq=seq,
            value=value,
        )
        session_stream.publish(root_id, event.model_dump())
        published += 1
    return published


__all__ = ["publish_extension_events"]
