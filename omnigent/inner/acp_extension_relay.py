"""Generic ACP extension-request relay and reader-side agent-request router.

Allowlisted ``_<ns>/*`` JSON-RPC requests from an ACP agent are validated,
checked against an in-memory per-key monotonic ``seq`` watermark, durably
appended to the session-report journal, and acknowledged inline from the
stdout reader with ``{"persistedSeq": n}``.

Pure store-side CAS helper :func:`merge_extension_observation` is re-exported
from :mod:`omnigent.acp_extensions`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

from omnigent.acp_extensions import (
    MAX_EXTENSION_SEQ,
    NamespaceGrant,
    merge_extension_observation,
    namespace_of_key,
)
from omnigent.inner.acp_port import AcpClientPort
from omnigent.inner.executor import ExecutorError, describe_exception

if TYPE_CHECKING:
    from omnigent.inner.acp_negotiation import SessionExtensionPolicy

_logger = logging.getLogger(__name__)

MAX_PARAMS_BYTES = 480 * 1024
MAX_KEYS_PER_NAMESPACE = 64
MAX_SEQ = MAX_EXTENSION_SEQ
SLOT_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}\Z")

_OTEL_METER_NAME = "omnigent.acp_extension_relay"
_relay_journal_bytes_total = 0
_otel_journal_bytes_counter: Any = None


def _get_otel_journal_bytes_counter() -> Any:
    """Lazily obtain the OTel counter for ``acp_relay_journal_bytes``."""
    global _otel_journal_bytes_counter
    if _otel_journal_bytes_counter is not None:
        return _otel_journal_bytes_counter
    try:
        from opentelemetry import metrics as otel_metrics

        meter = otel_metrics.get_meter(_OTEL_METER_NAME)
        _otel_journal_bytes_counter = meter.create_counter(
            name="acp_relay_journal_bytes",
            unit="By",
            description="Canonical JSON bytes durably appended by the ACP extension relay",
        )
    except Exception:  # noqa: BLE001
        return None
    return _otel_journal_bytes_counter


def record_relay_journal_bytes(nbytes: int, *, namespace: str = "") -> None:
    """Record canonical payload bytes durably journaled by the extension relay."""
    global _relay_journal_bytes_total
    if nbytes <= 0:
        return
    _relay_journal_bytes_total += nbytes
    try:
        from omnigent.runtime.telemetry import telemetry_enabled

        if not telemetry_enabled():
            return
        counter = _get_otel_journal_bytes_counter()
        if counter is not None:
            attrs = {"namespace": namespace} if namespace else None
            counter.add(nbytes, attrs)
    except Exception:  # noqa: BLE001
        return


def get_relay_journal_bytes_total() -> int:
    """Return process-local cumulative bytes recorded for ``acp_relay_journal_bytes``."""
    return _relay_journal_bytes_total


def store_key(method: str, slot: str | None) -> str:
    """Derive the durable observation extension key from an ACP method and optional slot."""
    base = method[1:] if method.startswith("_") else method
    return f"{base}#{slot}" if slot is not None else base


class ExtensionRelay:
    """Reader-side handler for allowlisted ``_<ns>/*`` ACP extension requests."""

    def __init__(self, port: AcpClientPort, grants: tuple[NamespaceGrant, ...]) -> None:
        self._port = port
        self._grants = grants
        self._namespaces: tuple[str, ...] = tuple(grant.namespace for grant in grants)
        self._max_seq: dict[str, int] = {}
        self._keys_by_namespace: dict[str, set[str]] = {}
        self._stale_count = 0
        self._invalid_params_count = 0
        self.activity_count: int = 0

    def _matched_namespace(self, method: object) -> str | None:
        if not isinstance(method, str) or not method.startswith("_"):
            return None
        stripped = method[1:]
        namespace = namespace_of_key(stripped, self._namespaces)
        if namespace is None:
            return None
        if not stripped.startswith(namespace + "/") or len(stripped) <= len(namespace) + 1:
            return None
        return namespace

    def claims(self, msg: Mapping[str, Any]) -> bool:
        """Return True iff *msg* is a JSON-RPC request for a granted ``_<ns>/*`` method."""
        if msg.get("id") is None:
            return False
        return self._matched_namespace(msg.get("method")) is not None

    def reset_epoch(self) -> None:
        """Clear per-epoch seq watermarks, namespace key sets, and relay stats."""
        self._max_seq.clear()
        self._keys_by_namespace.clear()
        self._stale_count = 0
        self._invalid_params_count = 0

    async def _reply_invalid_params(self, req_id: Any, message: str, reason: str) -> None:
        self._invalid_params_count += 1
        await self._port.reply_error(req_id, -32602, message, {"reason": reason})

    async def handle(self, msg: Mapping[str, Any]) -> None:
        """Validate, CAS-check, durably append, and reply inline to one extension request."""
        req_id = msg.get("id")
        method = msg.get("method")
        namespace = self._matched_namespace(method)
        if namespace is None or not isinstance(method, str):
            await self._port.reply_error(req_id, -32601, f"Method not found: {method!r}")
            return

        params = msg.get("params")
        if not isinstance(params, dict):
            await self._reply_invalid_params(
                req_id, "Extension request params must be an object", "bad_envelope"
            )
            return

        session_id = params.get("sessionId")
        if not isinstance(session_id, str) or not session_id:
            await self._reply_invalid_params(
                req_id,
                "Extension request sessionId must be a non-empty string",
                "bad_session",
            )
            return
        if self._port.root_session_id is not None and session_id != self._port.root_session_id:
            await self._reply_invalid_params(
                req_id,
                "Extension request sessionId does not match the root ACP session",
                "bad_session",
            )
            return

        seq = params.get("seq")
        if isinstance(seq, bool) or not isinstance(seq, int) or not (1 <= seq <= MAX_SEQ):
            await self._reply_invalid_params(
                req_id,
                "Extension request seq must be an integer in [1, 2^53 - 1]",
                "bad_envelope",
            )
            return

        state = params.get("state")
        if not isinstance(state, dict):
            await self._reply_invalid_params(
                req_id, "Extension request state must be an object", "bad_envelope"
            )
            return

        slot: str | None = None
        if "slot" in params:
            raw_slot = params["slot"]
            if not isinstance(raw_slot, str) or not SLOT_RE.fullmatch(raw_slot):
                await self._reply_invalid_params(
                    req_id,
                    "Extension request slot must match ^[A-Za-z0-9._-]{1,64}$",
                    "bad_envelope",
                )
                return
            slot = raw_slot

        try:
            encoded = json.dumps(
                params,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError):
            await self._reply_invalid_params(
                req_id, "Extension request params are not valid JSON", "bad_envelope"
            )
            return

        if len(encoded) > MAX_PARAMS_BYTES:
            await self._reply_invalid_params(
                req_id,
                f"Extension request params exceed {MAX_PARAMS_BYTES} bytes",
                "too_large",
            )
            return

        key = store_key(method, slot)
        ns_keys = self._keys_by_namespace.get(namespace)
        if (
            key not in self._max_seq
            and ns_keys is not None
            and len(ns_keys) >= MAX_KEYS_PER_NAMESPACE
        ):
            await self._reply_invalid_params(
                req_id,
                f"Extension namespace {namespace!r} reached max {MAX_KEYS_PER_NAMESPACE} keys",
                "too_many_keys",
            )
            return

        # Pre-bind / pre-negotiation guard: transient retryable error, never fatal.
        relay_ready = getattr(
            self._port, "extension_relay_ready", self._port.report_identity_ready
        )
        if not relay_ready():
            await self._port.reply_error(
                req_id,
                -32603,
                "ACP session report identity is not ready",
                {"reason": "journal_failed", "retryable": True},
            )
            return

        current_max = self._max_seq.get(key)
        if current_max is not None and seq <= current_max:
            self._stale_count += 1
            self.activity_count += 1
            await self._port.send_raw(
                {"jsonrpc": "2.0", "id": req_id, "result": {"persistedSeq": current_max}}
            )
            self._port.note_agent_activity()
            return

        from omnigent.runtime.harnesses.session_reports import (
            SessionReportJournalBusy,
            SessionReportJournalError,
        )

        observation: dict[str, Any] = {"extensions": {key: {"seq": seq, "value": state}}}
        if self._stale_count > 0 or self._invalid_params_count > 0:
            observation["extension_relay_stats"] = {
                "stale": self._stale_count,
                "invalid_params": self._invalid_params_count,
            }

        try:
            await self._port.append_root_observation(
                observation,
                latch_on_failure=False,
            )
        except SessionReportJournalBusy:
            await self._port.reply_error(
                req_id,
                -32603,
                "ACP session report journal is busy",
                {"reason": "journal_failed", "retryable": True},
            )
            return
        except SessionReportJournalError as exc:
            self._port.fail_report_delivery(exc)
            return
        except RuntimeError as exc:
            _logger.warning("ACP extension relay transient identity/channel error: %s", exc)
            await self._port.reply_error(
                req_id,
                -32603,
                "ACP session report channel is not ready",
                {"reason": "journal_failed", "retryable": True},
            )
            return
        except Exception as exc:  # noqa: BLE001
            self._port.fail_report_delivery(exc)
            return

        self._max_seq[key] = seq
        self._keys_by_namespace.setdefault(namespace, set()).add(key)
        self.activity_count += 1
        record_relay_journal_bytes(len(encoded), namespace=namespace)
        await self._port.send_raw(
            {"jsonrpc": "2.0", "id": req_id, "result": {"persistedSeq": seq}}
        )
        self._port.note_agent_activity()


class AgentRequestRouter:
    """Reader-side dispatcher for ExtensionRelay, MidTurnMessageQueue, and AcpElicitationBridge."""

    def __init__(
        self,
        *,
        relay: ExtensionRelay | None = None,
        elicitation_bridge: Any | None = None,
        midturn_queue: Any | None = None,
    ) -> None:
        self.relay = relay
        self.elicitation_bridge = elicitation_bridge
        self.midturn_queue = midturn_queue

    async def dispatch(self, msg: dict[str, Any]) -> bool:
        """Dispatch an inbound agent request or notification; return True if claimed."""
        if self.elicitation_bridge is not None:
            observe = getattr(self.elicitation_bridge, "observe_notification", None)
            if callable(observe):
                observe(msg)
        if self.midturn_queue is not None and self.midturn_queue.claims(msg):
            self.midturn_queue.handle(msg)
            return True
        if self.relay is not None and self.relay.claims(msg):
            await self.relay.handle(msg)
            return True
        if self.elicitation_bridge is not None and self.elicitation_bridge.claims(msg):
            await self.elicitation_bridge.handle(msg)
            return True
        return False

    def reset_epoch(self) -> None:
        """Reset per-epoch state across installed handlers."""
        if self.relay is not None:
            self.relay.reset_epoch()
        if self.elicitation_bridge is not None:
            reset_bridge = getattr(self.elicitation_bridge, "reset_epoch", None)
            if callable(reset_bridge):
                reset_bridge()
        if self.midturn_queue is not None:
            reset_midturn = getattr(self.midturn_queue, "reset_epoch", None)
            if callable(reset_midturn):
                reset_midturn()


def router_relay_activity_count(router: Any) -> int:
    """Return the monotonic count of accepted relay requests for *router*."""
    relay = getattr(router, "relay", None)
    count = getattr(relay, "activity_count", 0)
    return count if isinstance(count, int) and not isinstance(count, bool) and count > 0 else 0


def build_agent_request_router(
    port: AcpClientPort,
    policy: SessionExtensionPolicy | None,
) -> AgentRequestRouter | None:
    """Build the reader-side router for opted sessions, or ``None`` for non-opted sessions."""
    if policy is None or not policy.grants:
        return None
    bridge: Any = None
    if policy.form_elicitation:
        from omnigent.inner.acp_elicitation_bridge import AcpElicitationBridge

        bridge = AcpElicitationBridge(
            port,
            meta_namespaces=tuple(grant.namespace for grant in policy.grants),
            hold_absolute=True,
        )
    from omnigent.inner.acp_midturn_queue import MidTurnMessageQueue

    return AgentRequestRouter(
        relay=ExtensionRelay(port, policy.grants),
        elicitation_bridge=bridge,
        midturn_queue=MidTurnMessageQueue(port, policy.grants),
    )


def router_elicitation_bridge(router: AgentRequestRouter | None) -> Any:
    """Return the elicitation bridge installed on *router*, or ``None``."""
    return router.elicitation_bridge if router is not None else None


async def cancel_router_elicitations(
    router: AgentRequestRouter | None,
    *,
    reason: Literal["interrupted", "agent_gone"] = "interrupted",
) -> None:
    """Cancel all pending elicitations on *router* when a bridge is installed."""
    bridge = router_elicitation_bridge(router)
    if bridge is not None:
        await bridge.cancel_all(reason=reason)


def abandon_router_elicitations(router: AgentRequestRouter | None) -> None:
    """Abandon pending elicitations on *router* on EOF/close without wire replies."""
    bridge = router_elicitation_bridge(router)
    if bridge is not None:
        bridge.abandon_all()


class ElicitationDeadlineTracker:
    """Refreshes a turn idle deadline while elicitations are pending or newly settled."""

    def __init__(self, bridge: Any) -> None:
        self._bridge = bridge
        self._seen_epoch: int = bridge.settle_epoch if bridge is not None else 0

    def refresh(self, deadline: float, now: float, timeout_seconds: float) -> float:
        if self._bridge is not None and (
            self._bridge.pending or self._bridge.settle_epoch != self._seen_epoch
        ):
            self._seen_epoch = self._bridge.settle_epoch
            return now + timeout_seconds
        return deadline


def elicitation_deadline_tracker(
    router: AgentRequestRouter | None,
) -> ElicitationDeadlineTracker:
    """Build a deadline tracker bound to the elicitation bridge on *router*."""
    return ElicitationDeadlineTracker(router_elicitation_bridge(router))


async def drain_abnormal_exit(executor: Any, started_at: float, timeout_seconds: float) -> None:
    """Drain abnormal-exit elicitations within the remaining drain budget."""
    loop = asyncio.get_running_loop()
    drain_deadline = started_at + timeout_seconds
    router = getattr(executor, "_agent_request_router", None)
    if getattr(executor, "_proc", None) is not None and drain_deadline <= loop.time():
        abandon_router_elicitations(router)
        await executor._abort_stuck_transport()
    bridge_timeout = (
        max(0.0, drain_deadline - loop.time())
        if getattr(executor, "_proc", None) is not None
        else timeout_seconds
    )
    try:
        await asyncio.wait_for(executor._on_turn_abnormal_exit(), timeout=bridge_timeout)
    except TimeoutError:
        _logger.warning(
            "acp[%s] abnormal-exit elicitation drain timed out after %.2fs; closing transport",
            executor._config.name,
            timeout_seconds,
        )
        abandon_router_elicitations(router)
        await executor._abort_stuck_transport()


def is_opted(policy: SessionExtensionPolicy | None) -> bool:
    """Return True when *policy* grants at least one ACP extension namespace."""
    return policy is not None and bool(policy.grants)


def delivery_error_code(
    policy: SessionExtensionPolicy | None,
    report_failure: BaseException | None = None,
) -> str | None:
    """Return ``acp_extension_delivery_failed`` when an opted session latched a failure."""
    if is_opted(policy) and report_failure is not None:
        return "acp_extension_delivery_failed"
    return None


def report_failure_executor_error(
    policy: SessionExtensionPolicy | None,
    report_failure: BaseException | None,
    *,
    default_message: str,
    default_retryable: bool,
) -> ExecutorError:
    """Return ``acp_extension_delivery_failed`` for opted failures, else default error."""
    if report_failure is not None and is_opted(policy):
        return ExecutorError(
            message=f"ACP extension durable delivery failed: {describe_exception(report_failure)}",
            code="acp_extension_delivery_failed",
            retryable=False,
        )
    return ExecutorError(message=default_message, retryable=default_retryable)


def reset_router(router: AgentRequestRouter | None) -> None:
    """Reset *router* epoch state when present."""
    if router is not None:
        router.reset_epoch()


class AcpTransportEofError(EOFError):
    """Subprocess stdout EOF while session reporting was active (distinct from sink EOFError)."""


def opted_fatal_error(
    policy: SessionExtensionPolicy | None,
    report_failure: BaseException | None,
    *,
    stop_reason: object = None,
) -> ExecutorError | None:
    """Return an opted fatal :class:`ExecutorError` if *report_failure* is latched.

    When the agent ends the prompt with ``stopReason == "cancelled"`` and then
    closes stdout, let the caller surface ``TurnCancelled`` instead of racing
    into ``acp_extension_delivery_failed``. Genuine sink/journal failures
    (including a plain ``EOFError`` from the journal) still fail.
    """
    if report_failure is not None and is_opted(policy):
        if stop_reason == "cancelled" and isinstance(report_failure, AcpTransportEofError):
            return None
        return report_failure_executor_error(
            policy,
            report_failure,
            default_message="",
            default_retryable=False,
        )
    return None


def opted_cancelled_reason(
    policy: SessionExtensionPolicy | None,
    *,
    stop_reason: object,
    client_cancel_active: bool,
) -> str | None:
    """Return the TurnCancelled reason for an opted cancelled stopReason, else None.

    Non-opted sessions preserve base ACP completion behavior unchanged.
    """
    if stop_reason != "cancelled" or not is_opted(policy):
        return None
    return "user_cancelled" if client_cancel_active else "agent_cancelled"


__all__ = [
    "MAX_KEYS_PER_NAMESPACE",
    "MAX_PARAMS_BYTES",
    "MAX_SEQ",
    "SLOT_RE",
    "AcpTransportEofError",
    "AgentRequestRouter",
    "ElicitationDeadlineTracker",
    "ExtensionRelay",
    "abandon_router_elicitations",
    "build_agent_request_router",
    "cancel_router_elicitations",
    "delivery_error_code",
    "drain_abnormal_exit",
    "elicitation_deadline_tracker",
    "get_relay_journal_bytes_total",
    "is_opted",
    "merge_extension_observation",
    "opted_cancelled_reason",
    "opted_fatal_error",
    "record_relay_journal_bytes",
    "report_failure_executor_error",
    "reset_router",
    "router_elicitation_bridge",
    "router_relay_activity_count",
    "store_key",
]
