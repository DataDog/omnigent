"""ACP elicitation resolution handoff between server resolve and runner SSE relay.

Kept separate from :mod:`omnigent.server.acp_session_settings` so importing
lightweight schema helpers on host/runner startup never imports ``omnigent.db``.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import threading
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from cachetools import LRUCache

from omnigent.db.workspace_cache import WorkspaceScopedCache
from omnigent.runtime import pending_elicitations

ACP_ELICITATION_RELAYED_HEADER = "x-omnigent-acp-elicitation-relayed"
AcpForwardOutcome = Literal["relayed", "not_relayed", "unknown"]


@dataclass(eq=False)
class _AcpForwardAttempt:
    action: str | None
    request_fingerprint: str | None = None
    relayed: bool = False
    settled: bool = False
    superseded: bool = False


@dataclass
class _AcpDeferredResolution:
    action: str | None
    stream_token: int
    request_fingerprint: str | None = None


@dataclass
class _AcpPendingFallback:
    action: str | None
    request_fingerprint: str | None = None


@dataclass
class _AcpAmbiguousFailure:
    action: str | None
    request_fingerprint: str | None = None


_WS_LRU_SLOT = 0
_FALLBACK_TWINS_LRU_MAXSIZE = 2048
_MAX_FALLBACK_TWINS_PER_KEY = 8
_relay_stream_token_counter = itertools.count(1)
_acp_handoff_lock = threading.Lock()
# custom-lint: disable-next=workspace-scoped-cache -- holds asyncio.Task objects to prevent GC
_background_mirror_tasks: set[asyncio.Task[None]] = set()
_live_relay_streams: WorkspaceScopedCache[str, set[int]] = WorkspaceScopedCache()
# Active forwarding attempts, deferred resolutions, and confirmed not_relayed
# handoff fallbacks live in plain dicts (never LRUs) so churn in any workspace
# can never evict or supersede an in-flight handoff.
_acp_forwarding_attempts: WorkspaceScopedCache[tuple[str, str], list[_AcpForwardAttempt]] = (
    WorkspaceScopedCache()
)
_acp_deferred_resolutions: WorkspaceScopedCache[tuple[str, str], _AcpDeferredResolution] = (
    WorkspaceScopedCache()
)
_acp_handoff_fallbacks: WorkspaceScopedCache[tuple[str, str], _AcpPendingFallback] = (
    WorkspaceScopedCache()
)
# Historical fallback-suppression twins and unresolved ambiguous failures get
# independent per-workspace LRUs so one workspace's churn never evicts another.
# Each ambiguous failure stores its own prompt fingerprint so unrelated traffic
# can never desync replay identity from the failure record.
_acp_fallback_twins: WorkspaceScopedCache[int, LRUCache[tuple[str, str], deque[str | None]]] = (
    WorkspaceScopedCache()
)
_acp_ambiguous_failures: WorkspaceScopedCache[
    int, LRUCache[tuple[str, str], deque[_AcpAmbiguousFailure]]
] = WorkspaceScopedCache()


def _get_ws_fallback_twins_lru() -> LRUCache[tuple[str, str], deque[str | None]]:
    lru = _acp_fallback_twins.get(_WS_LRU_SLOT)
    if lru is None:
        lru = LRUCache(maxsize=_FALLBACK_TWINS_LRU_MAXSIZE)
        _acp_fallback_twins[_WS_LRU_SLOT] = lru
    return lru


def _get_ws_ambiguous_failures_lru() -> LRUCache[tuple[str, str], deque[_AcpAmbiguousFailure]]:
    lru = _acp_ambiguous_failures.get(_WS_LRU_SLOT)
    if lru is None:
        lru = LRUCache(maxsize=_FALLBACK_TWINS_LRU_MAXSIZE)
        _acp_ambiguous_failures[_WS_LRU_SLOT] = lru
    return lru


def _record_ambiguous_failure(
    key: tuple[str, str], action: str | None, request_fingerprint: str | None
) -> None:
    lru = _get_ws_ambiguous_failures_lru()
    failed = lru.get(key)
    if failed is None:
        failed = deque(maxlen=_MAX_FALLBACK_TWINS_PER_KEY)
    failed.append(_AcpAmbiguousFailure(action=action, request_fingerprint=request_fingerprint))
    lru[key] = failed


def _pop_ambiguous_failures(key: tuple[str, str]) -> tuple[_AcpAmbiguousFailure, ...]:
    lru = _acp_ambiguous_failures.get(_WS_LRU_SLOT)
    if lru is None:
        return ()
    failed = lru.pop(key, None)
    return tuple(failed) if failed else ()


def _clear_ambiguous_failures(key: tuple[str, str]) -> None:
    lru = _acp_ambiguous_failures.get(_WS_LRU_SLOT)
    if lru is not None:
        lru.pop(key, None)


def _elicitation_request_fingerprint(event: Mapping[str, Any]) -> str:
    return json.dumps(event, sort_keys=True, separators=(",", ":"), default=str)


def _is_same_generation(
    recorded_fingerprint: str | None,
    incoming_fingerprint: str | None,
) -> bool:
    return (
        incoming_fingerprint is not None
        and recorded_fingerprint is not None
        and recorded_fingerprint == incoming_fingerprint
    )


def _is_proven_different_generation(
    recorded_fingerprint: str | None,
    incoming_fingerprint: str | None,
    previous_fingerprint: str | None,
) -> bool:
    if incoming_fingerprint is None:
        return True
    if recorded_fingerprint is not None:
        return recorded_fingerprint != incoming_fingerprint
    return previous_fingerprint is not None and previous_fingerprint != incoming_fingerprint


async def _mirror_resolved_to_ancestors(
    session_id: str,
    items: list[tuple[str, str | None]],
    publish_ancestors: Callable[..., None],
    conversation_store: Any,
) -> None:
    if conversation_store is None or not items:
        return

    async def _run_mirrors() -> None:
        for eid, action in items:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(
                    publish_ancestors, conversation_store, session_id, eid, action
                )

    mirror_task = asyncio.create_task(_run_mirrors())
    _background_mirror_tasks.add(mirror_task)
    mirror_task.add_done_callback(_background_mirror_tasks.discard)
    await asyncio.shield(mirror_task)


def _record_fallback_twin(key: tuple[str, str], action: str | None) -> None:
    lru = _get_ws_fallback_twins_lru()
    twins = lru.get(key)
    if twins is None:
        twins = deque(maxlen=_MAX_FALLBACK_TWINS_PER_KEY)
    twins.append(action)
    lru[key] = twins


def _clear_fallback_twins(key: tuple[str, str], *, action: str | None = None) -> None:
    lru = _acp_fallback_twins.get(_WS_LRU_SLOT)
    if lru is None:
        return
    if action is None:
        lru.pop(key, None)
        return
    twins = lru.get(key)
    if not twins:
        return
    kept = deque(
        (item for item in twins if item != action),
        maxlen=_MAX_FALLBACK_TWINS_PER_KEY,
    )
    if kept:
        lru[key] = kept
    else:
        lru.pop(key, None)


def _actions_match(frame_action: Any, expected_action: str | None) -> bool:
    return frame_action is None or frame_action == expected_action


def _settle_active_attempts(key: tuple[str, str]) -> None:
    attempts = _acp_forwarding_attempts.get(key)
    if not attempts:
        return
    remaining = []
    for attempt in attempts:
        if not attempt.superseded:
            attempt.settled = True
        else:
            remaining.append(attempt)
    if remaining:
        _acp_forwarding_attempts[key] = remaining
    else:
        _acp_forwarding_attempts.pop(key, None)


def _consume_matching_fallback_twin(key: tuple[str, str], action: Any, reason: Any) -> bool:
    if reason is not None:
        return False
    lru = _acp_fallback_twins.get(_WS_LRU_SLOT)
    if lru is None:
        return False
    twins = lru.get(key)
    if not twins:
        return False
    for idx, pending_action in enumerate(twins):
        if action is None or action == pending_action:
            del twins[idx]
            if not twins:
                lru.pop(key, None)
            else:
                lru[key] = twins
            return True
    return False


def _remove_forwarding_attempt(key: tuple[str, str], attempt: _AcpForwardAttempt) -> None:
    attempts = _acp_forwarding_attempts.get(key)
    if attempts is None:
        return
    remaining = [item for item in attempts if item is not attempt]
    if remaining:
        _acp_forwarding_attempts[key] = remaining
    else:
        _acp_forwarding_attempts.pop(key, None)


def next_relay_stream_token() -> int:
    """Return a unique token identifying one runner relay stream attempt."""
    return next(_relay_stream_token_counter)


def mark_relay_stream_connected(session_id: str, stream_token: int) -> None:
    """Mark a runner relay stream attempt as actively connected after its ready heartbeat."""
    with _acp_handoff_lock:
        tokens = _live_relay_streams.get(session_id)
        if tokens is None:
            tokens = set()
            _live_relay_streams[session_id] = tokens
        tokens.add(stream_token)


def _active_relay_stream_token(session_id: str, relay_handle: Any) -> int | None:
    if relay_handle is None:
        return None
    task = getattr(relay_handle, "task", None)
    ready = getattr(relay_handle, "ready", None)
    if task is None or task.done() or ready is None or not ready.is_set():
        return None
    cancelling = getattr(task, "cancelling", None)
    if callable(cancelling) and cancelling():
        return None
    with _acp_handoff_lock:
        tokens = _live_relay_streams.get(session_id)
        return max(tokens) if tokens else None


def classify_acp_approval_forward_response(resp: Any) -> AcpForwardOutcome:
    """Classify a runner approval HTTP response as relayed, not_relayed, or unknown."""
    status_code = getattr(resp, "status_code", None)
    if not isinstance(status_code, int):
        return "not_relayed"
    if status_code >= 500:
        return "unknown"
    if not (200 <= status_code < 300):
        return "not_relayed"
    headers = getattr(resp, "headers", None)
    if headers is not None and headers.get(ACP_ELICITATION_RELAYED_HEADER) == "1":
        return "relayed"
    return "not_relayed"


def on_acp_elicitation_request(
    session_id: str,
    elicitation_id: str,
    event: Mapping[str, Any] | None = None,
    previous_event: Mapping[str, Any] | None = None,
) -> None:
    """Mark active in-flight resolves superseded and clear stale deferrals on re-park.

    A verbatim reconnect replay of the already-open request (identical event payload
    and sequence number) keeps existing handoff state intact so an authoritative late
    resolution for that prompt is not falsely suppressed.
    """
    if not elicitation_id.startswith("elicit_acp_"):
        return
    key = (session_id, elicitation_id)
    incoming_fp = _elicitation_request_fingerprint(event) if event is not None else None
    previous_fp = (
        _elicitation_request_fingerprint(previous_event) if previous_event is not None else None
    )
    if incoming_fp is not None and previous_fp is not None and incoming_fp == previous_fp:
        return
    with _acp_handoff_lock:
        for attempt in _acp_forwarding_attempts.get(key, ()):
            if not _is_same_generation(attempt.request_fingerprint, incoming_fp):
                attempt.superseded = True
        deferred = _acp_deferred_resolutions.get(key)
        if deferred is not None and not _is_same_generation(
            deferred.request_fingerprint, incoming_fp
        ):
            _acp_deferred_resolutions.pop(key, None)
        fallback = _acp_handoff_fallbacks.get(key)
        if fallback is not None and not _is_same_generation(
            fallback.request_fingerprint, incoming_fp
        ):
            _acp_handoff_fallbacks.pop(key, None)
        failed_entries = _pop_ambiguous_failures(key)
        if failed_entries:
            kept_failures: list[_AcpAmbiguousFailure] = []
            for entry in failed_entries:
                if _is_proven_different_generation(
                    entry.request_fingerprint, incoming_fp, previous_fp
                ):
                    _record_fallback_twin(key, entry.action)
                else:
                    if entry.request_fingerprint is None and incoming_fp is not None:
                        entry.request_fingerprint = incoming_fp
                    kept_failures.append(entry)
            if kept_failures:
                lru = _get_ws_ambiguous_failures_lru()
                lru[key] = deque(kept_failures, maxlen=_MAX_FALLBACK_TWINS_PER_KEY)


async def forward_acp_elicitation_resolve(
    session_id: str,
    elicitation_id: str,
    *,
    action: Any,
    forward: Callable[[], Awaitable[AcpForwardOutcome]],
    get_relay_handle: Callable[[], Any],
    publish_resolved: Callable[..., None] | None = None,
    publish_ancestors: Callable[..., None] | None = None,
    conversation_store: Any = None,
) -> bool:
    """Forward an ACP approval and coordinate ephemeral vs. relayed resolution."""
    key = (session_id, elicitation_id)
    normalized_action = action if isinstance(action, str) else None
    pending_entry = pending_elicitations.lookup(elicitation_id, conversation_id=session_id)
    request_fingerprint = (
        _elicitation_request_fingerprint(pending_entry[1]) if pending_entry is not None else None
    )
    attempt = _AcpForwardAttempt(
        action=normalized_action,
        request_fingerprint=request_fingerprint,
    )
    with _acp_handoff_lock:
        attempts = _acp_forwarding_attempts.get(key)
        if attempts is None:
            attempts = []
            _acp_forwarding_attempts[key] = attempts
        attempts.append(attempt)
    try:
        outcome = await forward()
    except BaseException as exc:
        is_ambiguous = bool(getattr(exc, "ambiguous_forward", False))
        fallback_action: str | None = None
        should_publish_fallback = False
        with _acp_handoff_lock:
            _remove_forwarding_attempt(key, attempt)
            has_active_sibling = key in _acp_deferred_resolutions or any(
                not other.superseded for other in _acp_forwarding_attempts.get(key, ())
            )
            if not attempt.relayed and not attempt.settled:
                if attempt.superseded:
                    if is_ambiguous:
                        _record_fallback_twin(key, normalized_action)
                elif not has_active_sibling:
                    pending_fallback = _acp_handoff_fallbacks.pop(key, None)
                    if pending_fallback is not None and publish_resolved is not None:
                        should_publish_fallback = True
                        fallback_action = pending_fallback.action
                    elif is_ambiguous:
                        _record_ambiguous_failure(key, normalized_action, request_fingerprint)
                elif is_ambiguous:
                    _record_ambiguous_failure(key, normalized_action, request_fingerprint)
        if should_publish_fallback and publish_resolved is not None:
            publish_resolved(session_id, elicitation_id, action=fallback_action)
            with _acp_handoff_lock:
                recorded_twins: set[str | None] = {fallback_action}
                _record_fallback_twin(key, fallback_action)
                if is_ambiguous and normalized_action not in recorded_twins:
                    _record_fallback_twin(key, normalized_action)
                    recorded_twins.add(normalized_action)
                for failed_entry in _pop_ambiguous_failures(key):
                    if failed_entry.action not in recorded_twins:
                        _record_fallback_twin(key, failed_entry.action)
                        recorded_twins.add(failed_entry.action)
                _settle_active_attempts(key)
            if conversation_store is not None and publish_ancestors is not None:
                with contextlib.suppress(BaseException):
                    await _mirror_resolved_to_ancestors(
                        session_id,
                        [(elicitation_id, fallback_action)],
                        publish_ancestors,
                        conversation_store,
                    )
        raise

    stream_token = _active_relay_stream_token(session_id, get_relay_handle())
    clear_pending = False
    skip_ephemeral = False
    with _acp_handoff_lock:
        _remove_forwarding_attempt(key, attempt)
        has_deferred_sibling = key in _acp_deferred_resolutions
        has_inflight_sibling = any(
            not other.superseded for other in _acp_forwarding_attempts.get(key, ())
        )
        has_active_sibling = has_deferred_sibling or has_inflight_sibling
        if attempt.relayed:
            # The live relay already delivered the sequenced resolved event while awaiting.
            skip_ephemeral = True
        elif attempt.superseded:
            # A newer prompt with the same id parked before the HTTP ack returned.
            skip_ephemeral = True
        elif outcome == "relayed" and stream_token is not None:
            _acp_deferred_resolutions[key] = _AcpDeferredResolution(
                action=normalized_action,
                stream_token=stream_token,
                request_fingerprint=request_fingerprint,
            )
            # Drop stale same-action fallback twins from an earlier dropped relay frame
            # without erasing different-action twins that may still arrive late.
            _clear_fallback_twins(key, action=normalized_action)
            _clear_ambiguous_failures(key)
            _acp_handoff_fallbacks.pop(key, None)
            clear_pending = True
            skip_ephemeral = True
        elif attempt.settled and outcome in ("not_relayed", "unknown"):
            # A relayed resolution already settled this prompt while awaiting; do not
            # publish a false unsequenced verdict for a losing or ambiguous response.
            skip_ephemeral = True
        elif outcome == "not_relayed" and has_active_sibling:
            # A sibling resolve attempt or live deferral already owns this elicitation;
            # skip publishing ahead of the winner, but retain the confirmed verdict while
            # unconfirmed siblings remain so a failing last sibling can still publish it.
            if (
                has_inflight_sibling
                and not has_deferred_sibling
                and key not in _acp_handoff_fallbacks
            ):
                _acp_handoff_fallbacks[key] = _AcpPendingFallback(
                    action=normalized_action,
                    request_fingerprint=request_fingerprint,
                )
            skip_ephemeral = True
        else:
            # Publish fallback now; record a twin when the runner either woke a waiter
            # without a live relay or failed ambiguously (e.g. ReadTimeout/5xx) and may
            # still relay the sequenced frame.
            _clear_ambiguous_failures(key)
            _acp_handoff_fallbacks.pop(key, None)
            if outcome in ("relayed", "unknown"):
                _record_fallback_twin(key, normalized_action)
            skip_ephemeral = False
    if clear_pending:
        pending_elicitations.resolve(session_id, elicitation_id)
    return skip_ephemeral


def should_suppress_relayed_acp_elicitation_resolved(
    session_id: str, event: Mapping[str, Any]
) -> bool:
    """Coordinate a relayed ACP elicitation_resolved against server-side handoff state."""
    elicitation_id = event.get("elicitation_id")
    if not isinstance(elicitation_id, str) or not elicitation_id.startswith("elicit_acp_"):
        return False
    key = (session_id, elicitation_id)
    reason = event.get("reason")
    action = event.get("action")
    with _acp_handoff_lock:
        # Check action-matching active deferrals and non-superseded in-flight attempts
        # FIRST so a stale same-action twin never swallows a new active answer, while a
        # delayed different-action frame from answer 1 falls through to its own twin.
        deferred = _acp_deferred_resolutions.get(key)
        deferred_matches = deferred is not None and (
            reason is not None or _actions_match(action, deferred.action)
        )
        attempts = _acp_forwarding_attempts.get(key)
        matching_attempts = (
            [
                a
                for a in attempts
                if not a.superseded and (reason is not None or _actions_match(action, a.action))
            ]
            if attempts
            else []
        )
        if deferred_matches or matching_attempts:
            if deferred_matches:
                _acp_deferred_resolutions.pop(key, None)
            for attempt in matching_attempts:
                attempt.relayed = True
            _settle_active_attempts(key)
            _acp_handoff_fallbacks.pop(key, None)
            _clear_ambiguous_failures(key)
            if reason is None and isinstance(action, str):
                _clear_fallback_twins(key, action=action)
            return False
        if _consume_matching_fallback_twin(key, action, reason):
            return True
        # Relayed resolution will publish and settle the current prompt; mark every
        # overlapping non-superseded in-flight attempt settled regardless of action.
        _settle_active_attempts(key)
        _acp_handoff_fallbacks.pop(key, None)
        _clear_ambiguous_failures(key)
        return False


async def on_relay_stream_disconnected(
    session_id: str,
    stream_token: int,
    publish_resolved: Callable[..., None],
    publish_ancestors: Callable[..., None],
    conversation_store: Any,
) -> None:
    """Mark relay disconnected, finish all live publishes synchronously, then mirror."""
    with _acp_handoff_lock:
        tokens = _live_relay_streams.get(session_id)
        if tokens is not None:
            tokens.discard(stream_token)
            if not tokens:
                _live_relay_streams.pop(session_id, None)
    to_mirror: list[tuple[str, str | None]] = []
    while True:
        claimed: tuple[str, str | None] | None = None
        with _acp_handoff_lock:
            for key, entry in list(_acp_deferred_resolutions.items()):
                sid, eid = key
                if sid == session_id and entry.stream_token == stream_token:
                    _acp_deferred_resolutions.pop(key, None)
                    claimed = (eid, entry.action)
                    break
        if claimed is None:
            break
        eid, action = claimed
        publish_resolved(session_id, eid, action=action)
        # Record fallback suppression only AFTER live publish succeeded; complete all
        # synchronous live publishes before awaiting ancestor mirroring so cancellation
        # during mirror #1 cannot strand subsequent deferred items on the dead token.
        with _acp_handoff_lock:
            _record_fallback_twin((session_id, eid), action)
            _settle_active_attempts((session_id, eid))
            _acp_handoff_fallbacks.pop((session_id, eid), None)
            _clear_ambiguous_failures((session_id, eid))
        to_mirror.append((eid, action))
    await _mirror_resolved_to_ancestors(
        session_id, to_mirror, publish_ancestors, conversation_store
    )
