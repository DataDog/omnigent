"""SSE publication and counter ingest helpers for ACP observation updates."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from threading import Lock
from typing import TYPE_CHECKING, Any

from cachetools import LRUCache

from omnigent.acp_extensions import MAX_EXTENSION_SEQ, namespace_of_key, to_grants
from omnigent.db.workspace_cache import WorkspaceScopedCache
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

_OBSERVED_ROOT_PATCH_KEYS = ("extensions", "extension_negotiation", "extension_relay_stats")
_relay_stats_cache: WorkspaceScopedCache[tuple[str, str], tuple[int, int]] = WorkspaceScopedCache(
    lambda: LRUCache(maxsize=4096)
)
_relay_stats_lock = Lock()


def reset_relay_stats_cache_for_tests() -> None:
    """Clear per-(root_id, native_epoch) relay stats delta cache for test isolation."""
    with _relay_stats_lock:
        _relay_stats_cache.clear()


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


def _consume_runner_relay_stats(
    root_id: str,
    native_epoch: str | None,
    raw_stats: object,
) -> tuple[int, int]:
    """Compute monotonic (stale, invalid_params) deltas from piggybacked runner stats."""
    if not isinstance(raw_stats, Mapping):
        return 0, 0
    raw_stale = raw_stats.get("stale")
    raw_invalid = raw_stats.get("invalid_params")
    stale_total = (
        raw_stale
        if isinstance(raw_stale, int) and not isinstance(raw_stale, bool) and raw_stale >= 0
        else None
    )
    invalid_total = (
        raw_invalid
        if isinstance(raw_invalid, int) and not isinstance(raw_invalid, bool) and raw_invalid >= 0
        else None
    )
    if stale_total is None and invalid_total is None:
        return 0, 0

    cache_key = (root_id, native_epoch or "")
    with _relay_stats_lock:
        prev_stale, prev_invalid = _relay_stats_cache.get(cache_key, (0, 0))
        stale_delta = 0
        invalid_delta = 0
        next_stale = prev_stale
        next_invalid = prev_invalid
        if stale_total is not None:
            stale_delta = stale_total - prev_stale if stale_total >= prev_stale else stale_total
            next_stale = stale_total
        if invalid_total is not None:
            invalid_delta = (
                invalid_total - prev_invalid if invalid_total >= prev_invalid else invalid_total
            )
            next_invalid = invalid_total
        _relay_stats_cache[cache_key] = (next_stale, next_invalid)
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
    native_epoch: str | None,
    operation_observation: object,
    applied_keys: Iterable[str] | None,
) -> int:
    """Handle a non-duplicate root ``observation.patch``: publish SSE and emit counters.

    Fast-paths out with zero DB reads and zero counters for non-extension patches
    and non-opted sessions.
    """
    if not isinstance(operation_observation, Mapping):
        return 0
    if not any(key in operation_observation for key in _OBSERVED_ROOT_PATCH_KEYS):
        return 0

    raw_settings = await _load_acp_session_settings(conversation_store, root_id)
    settings = AcpSessionSettings.from_dict(raw_settings)
    if settings is None or not settings.is_opted:
        return 0

    opted_namespaces = tuple(grant.namespace for grant in to_grants(settings.extensions))
    applied_list = [k for k in applied_keys if isinstance(k, str)] if applied_keys else []
    applied_set = set(applied_list)

    raw_ext = operation_observation.get("extensions")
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

    runner_stale_delta, runner_invalid_delta = _consume_runner_relay_stats(
        root_id,
        native_epoch,
        operation_observation.get("extension_relay_stats"),
    )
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
    "reset_relay_stats_cache_for_tests",
]
