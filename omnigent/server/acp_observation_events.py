"""SSE publication and counter ingest helpers for ACP observation updates."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

from omnigent.acp_extensions import MAX_EXTENSION_SEQ, namespace_of_key, to_grants
from omnigent.server.acp_extension_metrics import (
    record_negotiation_outcome,
    record_relay_writes,
)
from omnigent.server.acp_session_settings import (
    AcpSessionSettings,
    _load_acp_session_settings,
)
from omnigent.server.schemas import SessionAcpExtensionEvent

if TYPE_CHECKING:
    from omnigent.stores.conversation_store import ConversationStore

_logger = logging.getLogger(__name__)
_OBSERVED_ROOT_PATCH_KEYS = ("extensions", "extension_negotiation", "extension_relay_stats")


def _is_valid_extension_entry(entry: object) -> bool:
    if not isinstance(entry, Mapping):
        return False
    seq = entry.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or not (1 <= seq <= MAX_EXTENSION_SEQ):
        return False
    return isinstance(entry.get("value"), dict)


def _publish_opted_extension_events(
    session_stream: Any,
    *,
    root_id: str,
    raw_ext: Mapping[str, Any],
    opted_namespaces: tuple[str, ...],
    applied_keys: Iterable[str] | None,
) -> int:
    if not applied_keys:
        return 0
    published = 0
    for key in applied_keys:
        if not isinstance(key, str) or namespace_of_key(key, opted_namespaces) is None:
            continue
        entry = raw_ext.get(key)
        if not _is_valid_extension_entry(entry):
            continue
        assert isinstance(entry, Mapping)
        event = SessionAcpExtensionEvent(
            conversation_id=root_id,
            key=key,
            seq=entry["seq"],
            value=entry["value"],
        )
        session_stream.publish(root_id, event.model_dump())
        published += 1
    return published


def _extract_relay_stats_delta(raw_delta: object) -> tuple[int, int]:
    """Extract non-negative ``(stale, invalid_params)`` deltas computed at report ingest."""
    if not isinstance(raw_delta, Mapping):
        return 0, 0
    raw_stale = raw_delta.get("stale")
    raw_invalid = raw_delta.get("invalid_params")
    stale_delta = (
        raw_stale
        if isinstance(raw_stale, int) and not isinstance(raw_stale, bool) and raw_stale > 0
        else 0
    )
    invalid_delta = (
        raw_invalid
        if isinstance(raw_invalid, int) and not isinstance(raw_invalid, bool) and raw_invalid > 0
        else 0
    )
    return stale_delta, invalid_delta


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
    return _publish_opted_extension_events(
        session_stream,
        root_id=root_id,
        raw_ext=raw_ext,
        opted_namespaces=opted_namespaces,
        applied_keys=applied_keys,
    )


async def handle_root_observation_patch(
    conversation_store: ConversationStore,
    session_stream: Any,
    *,
    root_id: str,
    native_epoch: str | None = None,
    operation_observation: object,
    applied_keys: Iterable[str] | None,
    relay_stats_delta: Mapping[str, Any] | None = None,
) -> int:
    """Handle a non-duplicate root ``observation.patch``: publish SSE and emit counters.

    Fast-paths out with zero DB reads and zero counters for non-extension patches
    and non-opted sessions. Settings lookup failures are swallowed on metrics-only
    patches so telemetry never fails an already-committed durable report.
    """
    del native_epoch
    if not isinstance(operation_observation, Mapping):
        return 0
    if not any(key in operation_observation for key in _OBSERVED_ROOT_PATCH_KEYS):
        return 0

    applied_list = [k for k in applied_keys if isinstance(k, str)] if applied_keys else []
    raw_ext = operation_observation.get("extensions")
    has_applied_extensions = bool(applied_list) and isinstance(raw_ext, Mapping)

    try:
        raw_settings = await _load_acp_session_settings(conversation_store, root_id)
    except Exception:
        if has_applied_extensions:
            raise
        _logger.debug(
            "Skipping ACP extension metrics for root %s after settings lookup error",
            root_id,
            exc_info=True,
        )
        return 0

    settings = AcpSessionSettings.from_dict(raw_settings)
    if settings is None or not settings.is_opted:
        return 0

    opted_namespaces = tuple(grant.namespace for grant in to_grants(settings.extensions))
    applied_set = set(applied_list)

    published = 0
    store_stale = 0
    store_invalid = 0
    if isinstance(raw_ext, Mapping):
        published = _publish_opted_extension_events(
            session_stream,
            root_id=root_id,
            raw_ext=raw_ext,
            opted_namespaces=opted_namespaces,
            applied_keys=applied_list,
        )
        for key, entry in raw_ext.items():
            if not isinstance(key, str) or namespace_of_key(key, opted_namespaces) is None:
                continue
            if key in applied_set:
                continue
            if _is_valid_extension_entry(entry):
                store_stale += 1
            else:
                store_invalid += 1

    runner_stale_delta, runner_invalid_delta = _extract_relay_stats_delta(relay_stats_delta)
    record_relay_writes(
        applied=published,
        stale=store_stale + runner_stale_delta,
        invalid_params=store_invalid + runner_invalid_delta,
    )

    raw_neg = operation_observation.get("extension_negotiation")
    if isinstance(raw_neg, Mapping) and raw_neg:
        record_negotiation_outcome("acked")

    return published


__all__ = [
    "handle_root_observation_patch",
    "publish_extension_events",
]
