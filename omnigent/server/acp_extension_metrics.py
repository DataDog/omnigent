"""Server-side OpenTelemetry counters for the opt-in ACP extension relay.

This module records only bounded, low-cardinality protocol-health counters for
ACP extension negotiation, relay writes, B10 turn failures, and form
elicitation lifecycles. Callers must never pass session IDs, conversation IDs,
namespaces, keys, tool call IDs, native epochs, or user content as metric
attributes.
"""

from __future__ import annotations

from collections.abc import Mapping
from threading import Lock
from typing import TYPE_CHECKING, Any, Protocol

from cachetools import LRUCache
from opentelemetry import metrics as otel_metrics
from opentelemetry.util.types import Attributes

if TYPE_CHECKING:
    from omnigent.db.workspace_cache import WorkspaceScopedCache

_OTEL_METER_NAME = "omnigent.server.acp_extension"

NEGOTIATIONS_COUNTER_NAME = "omnigent.server.acp_extension.negotiations"
RELAY_WRITES_COUNTER_NAME = "omnigent.server.acp_extension.relay_writes"
TURN_FAILURES_COUNTER_NAME = "omnigent.server.acp_extension.turn_failures"
ELICITATION_OPENED_COUNTER_NAME = "omnigent.server.acp_elicitation.opened"
ELICITATION_RESOLVED_COUNTER_NAME = "omnigent.server.acp_elicitation.resolved"

ACP_ELICITATION_ID_PREFIX = "elicit_acp_"

NEGOTIATION_OUTCOMES = frozenset({"acked", "not_acked", "rejected"})

B10_TURN_FAILURE_CODES = frozenset(
    {
        "acp_extension_not_permitted",
        "acp_extension_relay_unavailable",
        "acp_extension_not_acknowledged",
        "acp_extension_session_lost",
        "acp_extension_delivery_failed",
        "acp_extension_not_acked",
        "acp_extension_relay_failed",
    }
)

_METRIC_CODE_BY_B10_CODE: dict[str, str] = {
    "acp_extension_delivery_failed": "acp_extension_relay_failed",
}

_NEGOTIATION_OUTCOME_BY_B10_CODE: dict[str, str] = {
    "acp_extension_not_acknowledged": "not_acked",
    "acp_extension_not_acked": "not_acked",
    "acp_extension_not_permitted": "rejected",
    "acp_extension_relay_unavailable": "rejected",
}

_ELICITATION_DEDUP_MAXSIZE = 4096


def _normalize_turn_failure_code(code: str) -> str:
    return _METRIC_CODE_BY_B10_CODE.get(code, code)


ELICITATION_RESOLVED_OUTCOMES = frozenset(
    {
        "accept",
        "decline",
        "cancel",
        "unanswered",
        "withdrawn",
        "agent_gone",
        "timeout",
        "other",
    }
)


class CounterInstrument(Protocol):
    """Subset of an OpenTelemetry counter used by this module."""

    def add(self, amount: int | float, attributes: Attributes = None) -> None:
        """Add a non-negative value to the counter."""
        ...


class MeterLike(Protocol):
    """Subset of an OpenTelemetry meter used by this module."""

    def create_counter(
        self,
        name: str,
        unit: str = "",
        description: str = "",
    ) -> CounterInstrument:
        """Create a monotonic counter instrument."""
        ...


class _NoopCounter:
    """Counter used when OpenTelemetry instrumentation cannot initialize."""

    def add(self, amount: int | float, attributes: Attributes = None) -> None:
        """Discard a counter measurement."""
        del amount, attributes


class AcpExtensionMetricsRecorder:
    """Lazy, fail-safe recorder for server-side ACP extension relay counters.

    Uses the process-wide OpenTelemetry meter provider by default (configured by
    :mod:`omnigent.runtime.telemetry`). Instruments are created lazily on first
    emission under a lock so non-opted sessions incur zero telemetry overhead.
    """

    def __init__(self, meter: MeterLike | None = None) -> None:
        self._meter = meter
        self._lock = Lock()
        self._initialized = False
        self._negotiations: CounterInstrument = _NoopCounter()
        self._relay_writes: CounterInstrument = _NoopCounter()
        self._turn_failures: CounterInstrument = _NoopCounter()
        self._elicitation_opened: CounterInstrument = _NoopCounter()
        self._elicitation_resolved: CounterInstrument = _NoopCounter()
        self._elicitation_seen_lock = Lock()
        self._seen_opened_elicitations: WorkspaceScopedCache[str, bool] | None = None
        self._seen_resolved_elicitations: WorkspaceScopedCache[str, bool] | None = None

    def _get_seen_elicitations(
        self,
    ) -> tuple[WorkspaceScopedCache[str, bool], WorkspaceScopedCache[str, bool]]:
        if self._seen_opened_elicitations is None or self._seen_resolved_elicitations is None:
            from omnigent.db.workspace_cache import WorkspaceScopedCache

            self._seen_opened_elicitations = WorkspaceScopedCache(
                lambda: LRUCache(maxsize=_ELICITATION_DEDUP_MAXSIZE)
            )
            self._seen_resolved_elicitations = WorkspaceScopedCache(
                lambda: LRUCache(maxsize=_ELICITATION_DEDUP_MAXSIZE)
            )
        return self._seen_opened_elicitations, self._seen_resolved_elicitations

    def clear_dedup_state(self) -> None:
        """Clear bounded seen-elicitation dedup caches (for tests)."""
        with self._elicitation_seen_lock:
            if self._seen_opened_elicitations is not None:
                self._seen_opened_elicitations.clear()
            if self._seen_resolved_elicitations is not None:
                self._seen_resolved_elicitations.clear()

    def _ensure_instruments(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            try:
                effective_meter = self._meter or otel_metrics.get_meter(_OTEL_METER_NAME)
                self._negotiations = effective_meter.create_counter(
                    NEGOTIATIONS_COUNTER_NAME,
                    unit="{negotiation}",
                    description="ACP extension negotiation outcomes observed by the server.",
                )
                self._relay_writes = effective_meter.create_counter(
                    RELAY_WRITES_COUNTER_NAME,
                    unit="{write}",
                    description="ACP extension relay write results observed by the server.",
                )
                self._turn_failures = effective_meter.create_counter(
                    TURN_FAILURES_COUNTER_NAME,
                    unit="{failure}",
                    description="ACP extension B10 turn failures observed by the server.",
                )
                self._elicitation_opened = effective_meter.create_counter(
                    ELICITATION_OPENED_COUNTER_NAME,
                    unit="{elicitation}",
                    description="ACP form elicitations opened.",
                )
                self._elicitation_resolved = effective_meter.create_counter(
                    ELICITATION_RESOLVED_COUNTER_NAME,
                    unit="{elicitation}",
                    description="ACP form elicitations settled by outcome.",
                )
            except Exception:  # noqa: BLE001
                # Telemetry failures must never impact request or stream handling.
                self._negotiations = _NoopCounter()
                self._relay_writes = _NoopCounter()
                self._turn_failures = _NoopCounter()
                self._elicitation_opened = _NoopCounter()
                self._elicitation_resolved = _NoopCounter()
            finally:
                self._initialized = True

    def _safe_add(
        self,
        counter: CounterInstrument,
        amount: int,
        attributes: dict[str, str] | None = None,
    ) -> None:
        if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
            return
        try:
            if attributes is None:
                counter.add(amount)
            else:
                counter.add(amount, attributes=attributes)
        except Exception:  # noqa: BLE001
            # Exporter or instrument failures are observational only.
            return

    def record_negotiation_outcome(self, outcome: str) -> None:
        """Record one allowlisted ACP extension negotiation outcome."""
        if not isinstance(outcome, str) or outcome not in NEGOTIATION_OUTCOMES:
            return
        self._ensure_instruments()
        self._safe_add(self._negotiations, 1, {"outcome": outcome})

    def record_relay_writes(
        self,
        *,
        applied: int = 0,
        stale: int = 0,
        invalid_params: int = 0,
    ) -> None:
        """Record ACP extension relay write counts by applied state and result."""
        has_applied = isinstance(applied, int) and not isinstance(applied, bool) and applied > 0
        has_stale = isinstance(stale, int) and not isinstance(stale, bool) and stale > 0
        has_invalid = (
            isinstance(invalid_params, int)
            and not isinstance(invalid_params, bool)
            and invalid_params > 0
        )
        if not (has_applied or has_stale or has_invalid):
            return
        self._ensure_instruments()
        if has_applied:
            self._safe_add(self._relay_writes, applied, {"applied": "true", "result": "ok"})
        if has_stale:
            self._safe_add(self._relay_writes, stale, {"applied": "false", "result": "ok"})
        if has_invalid:
            self._safe_add(
                self._relay_writes,
                invalid_params,
                {"applied": "false", "result": "invalid_params"},
            )

    def record_turn_failure(self, code: str | None) -> bool:
        """Record a B10 turn failure (and matching negotiation outcome, if any).

        Returns ``True`` iff *code* is a recognized B10 failure code. Journal
        delivery errors (``acp_extension_delivery_failed``) emit under the
        canonical ``acp_extension_relay_failed`` metric code.
        """
        if not isinstance(code, str) or code not in B10_TURN_FAILURE_CODES:
            return False
        metric_code = _normalize_turn_failure_code(code)
        self._ensure_instruments()
        self._safe_add(self._turn_failures, 1, {"code": metric_code})
        negotiation_outcome = _NEGOTIATION_OUTCOME_BY_B10_CODE.get(code)
        if negotiation_outcome is not None:
            self._safe_add(self._negotiations, 1, {"outcome": negotiation_outcome})
        return True

    def record_elicitation_opened(self, elicitation_id: str) -> None:
        """Record one opened ACP form elicitation; ignores non-ACP IDs and repeats."""
        if not isinstance(elicitation_id, str) or not elicitation_id.startswith(
            ACP_ELICITATION_ID_PREFIX
        ):
            return
        with self._elicitation_seen_lock:
            seen_opened, _ = self._get_seen_elicitations()
            if elicitation_id in seen_opened:
                return
            seen_opened[elicitation_id] = True
        self._ensure_instruments()
        self._safe_add(self._elicitation_opened, 1)

    def record_elicitation_settled(self, elicitation_id: str, event: Mapping[str, Any]) -> None:
        """Record one settled ACP form elicitation by bounded outcome; ignores repeats."""
        if not isinstance(elicitation_id, str) or not elicitation_id.startswith(
            ACP_ELICITATION_ID_PREFIX
        ):
            return
        with self._elicitation_seen_lock:
            _, seen_resolved = self._get_seen_elicitations()
            if elicitation_id in seen_resolved:
                return
            seen_resolved[elicitation_id] = True
        raw_outcome = event.get("reason") if isinstance(event, Mapping) else None
        if not isinstance(raw_outcome, str) or not raw_outcome:
            raw_outcome = event.get("action") if isinstance(event, Mapping) else None
        outcome = (
            raw_outcome
            if isinstance(raw_outcome, str) and raw_outcome in ELICITATION_RESOLVED_OUTCOMES
            else "other"
        )
        self._ensure_instruments()
        self._safe_add(self._elicitation_resolved, 1, {"outcome": outcome})


_process_recorder: AcpExtensionMetricsRecorder | None = None
_process_recorder_lock = Lock()


def get_acp_extension_metrics_recorder() -> AcpExtensionMetricsRecorder:
    """Return the lazily initialized process-wide ACP extension metrics recorder."""
    global _process_recorder

    with _process_recorder_lock:
        if _process_recorder is None:
            _process_recorder = AcpExtensionMetricsRecorder()
        return _process_recorder


def set_acp_extension_metrics_recorder_for_testing(
    recorder: AcpExtensionMetricsRecorder | None,
) -> None:
    """Replace the process-wide recorder for tests; ``None`` resets it."""
    global _process_recorder

    with _process_recorder_lock:
        _process_recorder = recorder


def reset_acp_extension_metrics_for_testing() -> None:
    """Reset the process-wide recorder to uninitialized state for test isolation."""
    set_acp_extension_metrics_recorder_for_testing(None)


def record_negotiation_outcome(outcome: str) -> None:
    """Record one allowlisted ACP extension negotiation outcome on the global recorder."""
    get_acp_extension_metrics_recorder().record_negotiation_outcome(outcome)


def record_relay_writes(
    *,
    applied: int = 0,
    stale: int = 0,
    invalid_params: int = 0,
) -> None:
    """Record ACP extension relay write counts on the global recorder."""
    get_acp_extension_metrics_recorder().record_relay_writes(
        applied=applied,
        stale=stale,
        invalid_params=invalid_params,
    )


def record_turn_failure(code: str | None) -> bool:
    """Record a B10 turn failure on the global recorder; returns True if recognized."""
    return get_acp_extension_metrics_recorder().record_turn_failure(code)


def record_elicitation_opened(elicitation_id: str) -> None:
    """Record one opened ACP form elicitation on the global recorder."""
    get_acp_extension_metrics_recorder().record_elicitation_opened(elicitation_id)


def record_elicitation_settled(elicitation_id: str, event: Mapping[str, Any]) -> None:
    """Record one settled ACP form elicitation on the global recorder."""
    get_acp_extension_metrics_recorder().record_elicitation_settled(elicitation_id, event)


def _extract_error_code(event: Mapping[str, Any], evt_type: str) -> str | None:
    """Extract an error code string from runner failure/status SSE events."""
    raw_error: Any = None
    if evt_type == "response.failed":
        raw_response = event.get("response")
        if isinstance(raw_response, Mapping):
            raw_error = raw_response.get("error")
        if raw_error is None:
            raw_error = event.get("error")
    elif evt_type == "response.error" or (
        evt_type == "session.status" and event.get("status") == "failed"
    ):
        raw_error = event.get("error")
    else:
        return None
    if not isinstance(raw_error, Mapping):
        return None
    code = raw_error.get("code")
    return code if isinstance(code, str) and code else None


class TurnFailureObserver:
    """Per-relay-stream observer that deduplicates B10 failures within a turn.

    A single failed turn may emit ``response.error`` / ``response.failed``
    followed by ``session.status(status="failed", error=...)`` carrying the same
    B10 code. This observer counts the failure once per turn while still
    counting setup-phase ``session.status(status="failed")`` failures that never
    emitted a ``response.failed`` event.
    """

    def __init__(self) -> None:
        self._recorded_turn_code: str | None = None

    def observe(self, event: Mapping[str, Any]) -> None:
        """Inspect one relayed SSE event and emit B10 failure counters once per turn."""
        if not isinstance(event, Mapping):
            return
        evt_type = event.get("type")
        if not isinstance(evt_type, str):
            return
        if evt_type in ("response.in_progress", "response.completed", "response.cancelled"):
            self._recorded_turn_code = None
            return
        if (
            evt_type == "session.status"
            and event.get("status") == "running"
            and event.get("inferred") is not True
        ):
            self._recorded_turn_code = None
            return

        code = _extract_error_code(event, evt_type)
        if code is None or code not in B10_TURN_FAILURE_CODES:
            return
        metric_code = _normalize_turn_failure_code(code)
        if evt_type == "session.status":
            if self._recorded_turn_code == metric_code:
                self._recorded_turn_code = None
                return
            self._recorded_turn_code = None
            record_turn_failure(code)
            return

        if self._recorded_turn_code == metric_code:
            return
        if record_turn_failure(code):
            self._recorded_turn_code = metric_code


__all__ = [
    "ACP_ELICITATION_ID_PREFIX",
    "B10_TURN_FAILURE_CODES",
    "ELICITATION_OPENED_COUNTER_NAME",
    "ELICITATION_RESOLVED_COUNTER_NAME",
    "ELICITATION_RESOLVED_OUTCOMES",
    "NEGOTIATIONS_COUNTER_NAME",
    "NEGOTIATION_OUTCOMES",
    "RELAY_WRITES_COUNTER_NAME",
    "TURN_FAILURES_COUNTER_NAME",
    "AcpExtensionMetricsRecorder",
    "TurnFailureObserver",
    "get_acp_extension_metrics_recorder",
    "record_elicitation_opened",
    "record_elicitation_settled",
    "record_negotiation_outcome",
    "record_relay_writes",
    "record_turn_failure",
    "reset_acp_extension_metrics_for_testing",
    "set_acp_extension_metrics_recorder_for_testing",
]
