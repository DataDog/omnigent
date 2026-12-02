"""Forward barrier for ACP session-report journal delivery before ``TurnComplete``.

For opted ACP extension sessions, :func:`wait_turn_complete_barrier` waits up to
10 seconds for the host forwarder to acknowledge all journal entries appended
before ``TurnComplete``. On timeout it logs a warning, increments the
``acp_relay_forward_timeouts`` counter, and returns normally so the turn still
completes.
"""

from __future__ import annotations

import asyncio
import contextlib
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

    Retries :class:`SessionReportJournalBusy` until *timeout_s* elapses, propagates
    other :class:`SessionReportJournalError` subclasses, and returns ``False`` on
    timeout without raising.
    """
    if through <= 0:
        return True
    deadline = time.monotonic() + max(0.0, timeout_s)
    while True:
        try:
            _, acknowledged = await asyncio.to_thread(
                journal.snapshot, subscriber_generation=subscriber_generation
            )
        except SessionReportJournalBusy:
            acknowledged = -1
        if acknowledged >= through:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        if on_progress is not None:
            on_progress()
        await asyncio.sleep(min(poll_s, remaining))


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
    On timeout, logs a warning, increments ``acp_relay_forward_timeouts``, and
    returns ``False`` without raising.
    """
    if not opted or journal is None or not subscriber_generation:
        return True
    effective_timeout = DEFAULT_FORWARD_BARRIER_TIMEOUT_S if timeout_s is None else timeout_s
    deadline = time.monotonic() + max(0.0, effective_timeout)
    through: int | None = None
    acknowledged = 0
    while True:
        try:
            through, acknowledged = await asyncio.to_thread(
                journal.snapshot, subscriber_generation=subscriber_generation
            )
            break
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
    if through <= 0 or acknowledged >= through:
        return True
    remaining = max(0.0, deadline - time.monotonic())
    forwarded = await await_forwarded(
        journal,
        subscriber_generation=subscriber_generation,
        through=through,
        timeout_s=remaining,
        poll_s=poll_s,
        on_progress=on_progress,
    )
    if not forwarded:
        last_acked: int | str = acknowledged
        with contextlib.suppress(Exception):
            _, last_acked = await asyncio.to_thread(
                journal.snapshot, subscriber_generation=subscriber_generation
            )
        _logger.warning(
            "ACP extension forward barrier timed out after %.2fs (through=%d, acknowledged=%s)",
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
