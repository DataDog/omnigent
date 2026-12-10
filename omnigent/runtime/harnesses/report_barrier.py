"""Forward barrier for ACP session-report journal delivery before ``TurnComplete``.

For opted ACP extension sessions, :func:`wait_turn_complete_barrier` waits up to
10 seconds for the host forwarder to acknowledge all journal entries appended
before ``TurnComplete``. On timeout it logs a warning, increments the
``acp_relay_forward_timeouts`` counter, and returns normally so the turn still
completes.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

from omnigent.runtime.harnesses.session_reports import (
    SessionReportJournal,
    SessionReportJournalBusy,
)

_logger = logging.getLogger(__name__)

DEFAULT_FORWARD_BARRIER_TIMEOUT_S = 10.0
DEFAULT_FORWARD_BARRIER_POLL_S = 0.025
_EVENT_FALLBACK_POLL_S = 0.25

_OTEL_METER_NAME = "omnigent.acp_extension_relay"
_forward_timeouts_total = 0
_otel_forward_timeouts_counter: Any = None


def _get_otel_forward_timeouts_counter() -> Any:
    """Lazily obtain the OTel counter for ``acp_relay_forward_timeouts``."""
    global _otel_forward_timeouts_counter
    if _otel_forward_timeouts_counter is not None:
        return _otel_forward_timeouts_counter
    try:
        from opentelemetry import metrics as otel_metrics

        meter = otel_metrics.get_meter(_OTEL_METER_NAME)
        _otel_forward_timeouts_counter = meter.create_counter(
            name="acp_relay_forward_timeouts",
            unit="1",
            description="Number of ACP extension forward-barrier timeouts before TurnComplete",
        )
    except Exception:
        return None
    return _otel_forward_timeouts_counter


def record_forward_timeout() -> None:
    """Increment ``acp_relay_forward_timeouts`` locally and in OTel when enabled."""
    global _forward_timeouts_total
    _forward_timeouts_total += 1
    try:
        from omnigent.runtime.telemetry import telemetry_enabled

        if not telemetry_enabled():
            return
        counter = _get_otel_forward_timeouts_counter()
        if counter is not None:
            counter.add(1)
    except Exception:
        return


def get_forward_timeouts_count() -> int:
    """Return the process-local ``acp_relay_forward_timeouts`` counter value."""
    return _forward_timeouts_total


async def _snapshot_bounded(
    journal: SessionReportJournal,
    subscriber_generation: str,
    deadline: float,
) -> tuple[int, int] | None:
    """Read ``journal.snapshot`` bounded by *deadline*; return ``None`` on timeout."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(journal.snapshot, subscriber_generation=subscriber_generation),
            timeout=remaining,
        )
    except TimeoutError:
        return None


async def _await_forwarded_until(
    journal: SessionReportJournal,
    *,
    subscriber_generation: str,
    through: int,
    deadline: float,
    poll_s: float,
    on_progress: Callable[[], None] | None,
    initial_acknowledged: int,
) -> tuple[bool, int]:
    """Wait until ``acknowledged >= through`` or *deadline* elapses, returning ``(ok, acked)``."""
    last_acknowledged = initial_acknowledged
    supports_notify = isinstance(journal, SessionReportJournal)
    while True:
        change_version = journal.change_version if supports_notify else None
        busy = False
        try:
            snap = await _snapshot_bounded(journal, subscriber_generation, deadline)
        except SessionReportJournalBusy:
            busy = True
        else:
            if snap is None:
                return False, last_acknowledged
            last_acknowledged = snap[1]
            if last_acknowledged >= through:
                return True, last_acknowledged
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False, last_acknowledged
        if on_progress is not None:
            on_progress()
        if not busy and supports_notify and change_version is not None:
            fallback_s = max(poll_s, _EVENT_FALLBACK_POLL_S)
            await journal.wait_for_change(change_version, timeout=min(fallback_s, remaining))
        else:
            await asyncio.sleep(min(poll_s, remaining))


async def await_forwarded(
    journal: SessionReportJournal,
    *,
    subscriber_generation: str,
    through: int,
    timeout_s: float = DEFAULT_FORWARD_BARRIER_TIMEOUT_S,
    poll_s: float = DEFAULT_FORWARD_BARRIER_POLL_S,
    on_progress: Callable[[], None] | None = None,
) -> bool:
    """Wait until *journal* acknowledges ``>= through`` for *subscriber_generation*.

    Uses one monotonic deadline bounding every ``journal.snapshot`` call, retries
    :class:`SessionReportJournalBusy` until *timeout_s* elapses, propagates other
    :class:`SessionReportJournalError` subclasses, and returns ``False`` on timeout.
    """
    if through <= 0:
        return True
    deadline = time.monotonic() + max(0.0, timeout_s)
    forwarded, _ = await _await_forwarded_until(
        journal,
        subscriber_generation=subscriber_generation,
        through=through,
        deadline=deadline,
        poll_s=poll_s,
        on_progress=on_progress,
        initial_acknowledged=0,
    )
    return forwarded


async def wait_turn_complete_barrier(
    journal: SessionReportJournal | None,
    *,
    subscriber_generation: str | None,
    opted: bool,
    timeout_s: float | None = None,
    poll_s: float = DEFAULT_FORWARD_BARRIER_POLL_S,
    on_progress: Callable[[], None] | None = None,
) -> bool:
    """Await journal forwarding before ``TurnComplete`` for opted ACP sessions.

    Non-opted turns short-circuit immediately with zero ``journal.snapshot`` calls.
    Uses a single monotonic deadline across the initial snapshot and every poll,
    logging the last observed watermark on timeout with no post-deadline snapshot.
    """
    if not opted or journal is None or not subscriber_generation:
        return True
    effective_timeout = DEFAULT_FORWARD_BARRIER_TIMEOUT_S if timeout_s is None else timeout_s
    deadline = time.monotonic() + max(0.0, effective_timeout)
    through = 0
    acknowledged = 0
    while True:
        try:
            snap = await _snapshot_bounded(journal, subscriber_generation, deadline)
        except SessionReportJournalBusy:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _logger.warning(
                    "ACP extension forward barrier timed out reading snapshot after %.2fs",
                    effective_timeout,
                )
                record_forward_timeout()
                return False
            if on_progress is not None:
                on_progress()
            await asyncio.sleep(min(poll_s, remaining))
            continue
        if snap is None:
            _logger.warning(
                "ACP extension forward barrier timed out reading snapshot after %.2fs",
                effective_timeout,
            )
            record_forward_timeout()
            return False
        through, acknowledged = snap
        break
    if through <= 0 or acknowledged >= through:
        return True
    forwarded, last_acked = await _await_forwarded_until(
        journal,
        subscriber_generation=subscriber_generation,
        through=through,
        deadline=deadline,
        poll_s=poll_s,
        on_progress=on_progress,
        initial_acknowledged=acknowledged,
    )
    if not forwarded:
        _logger.warning(
            "ACP extension forward barrier timed out after %.2fs (through=%d, acknowledged=%d)",
            effective_timeout,
            through,
            last_acked,
        )
        record_forward_timeout()
        return False
    return True


__all__ = [
    "DEFAULT_FORWARD_BARRIER_POLL_S",
    "DEFAULT_FORWARD_BARRIER_TIMEOUT_S",
    "await_forwarded",
    "get_forward_timeouts_count",
    "record_forward_timeout",
    "wait_turn_complete_barrier",
]
