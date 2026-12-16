"""Subscribe to a harness session's durable standard ACP report stream."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Any
from urllib.parse import quote

import httpx

from omnigent.inner.acp_standard_subagents import (
    acp_standard_child_key,
    acp_standard_report_source_id,
    acp_standard_root_tool_reference_kind,
)
from omnigent.runtime.harnesses.session_reports import SESSION_REPORT_MAX_RECORDS

_logger = logging.getLogger("omnigent.runner.app")
_PROTOCOL = "acp-session-reports"
_VERSION = 3
_REQUIRED_FEATURES = frozenset(
    {
        "standard-acp-subagents-v1",
        "session-entities-v1",
        "session-owned-actions-v2",
        "root-source-epochs-v1",
    }
)
_REPORT_KINDS = frozenset(
    {
        "association.patch",
        "observation.patch",
        "entity.upsert",
        "entity.patch",
        "entity.append",
        "tool.references",
    }
)
_READ_LIMIT = 100
_WAIT_MS = 25_000
_RETRY_INITIAL_S = 0.5
_RETRY_MAX_S = 15.0
_FAST_EMPTY_POLL_THRESHOLD_S = 0.05
_FAST_EMPTY_POLL_INITIAL_S = 0.1
_FAST_EMPTY_POLL_MAX_S = 1.0
_MAX_PENDING_RECORDS = SESSION_REPORT_MAX_RECORDS
_TRANSIENT_4XX_STATUS_CODES = frozenset({401, 408, 429})
_FENCING_403_MARKERS = (
    "require the session's bound runner",
    "not bound to this runner",
)
_FENCING_409_MARKERS = (
    "exact current owner",
    "current connection admission",
    "was never admitted",
    "epoch was never activated",
    "sequence is not contiguous",
)
_SECRET_VALUE_RE = re.compile(
    r"""(?i)(\b(?:bearer|basic)\s+)[^\s,;\"']+"""
    r"""|([\"']?\b(?:proxy-authorization|authorization|cookie|set-cookie|"""
    r"""x-omnigent-runner-token|token|secret|password|api[_-]?key|access[_-]?token|"""
    r"""refresh[_-]?token)\b[\"']?\s*[:=]\s*)"""
    r"""(?:(?:bearer|basic)\s+)?("[^"]*"|'[^']*'|[^\s,;}\]]+)"""
)


def _cg_prefix(value: object) -> str | None:
    return value[:12] if isinstance(value, str) and value else None


def _sanitize_error_response_body(response: httpx.Response, *, max_len: int = 512) -> str:
    """Extract a bounded, secret-scrubbed summary of an HTTP error response body."""
    parts: list[str] = []
    try:
        payload = response.json()
    except (ValueError, TypeError):
        payload = None
    if isinstance(payload, Mapping):
        err = payload.get("error")
        if isinstance(err, Mapping):
            for key in ("code", "message", "detail"):
                val = err.get(key)
                if isinstance(val, str) and val.strip():
                    parts.append(f"{key}={val.strip()}")
            diagnostics = err.get("diagnostics")
            if isinstance(diagnostics, Mapping):
                reason = diagnostics.get("reason")
                if isinstance(reason, str) and reason.strip():
                    parts.append(f"reason={reason.strip()}")
        elif isinstance(err, str) and err.strip():
            parts.append(f"error={err.strip()}")
        for key in ("code", "message", "detail"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                entry = f"{key}={val.strip()}"
                if entry not in parts:
                    parts.append(entry)
    raw = " ".join(parts) if parts else (response.text or "")
    normalized = " ".join(raw.split())
    if not normalized:
        return "<empty>"
    scrubbed = _SECRET_VALUE_RE.sub(
        lambda match: f"{match.group(1) or match.group(2)}[REDACTED]",
        normalized,
    )
    if len(scrubbed) > max_len:
        return f"{scrubbed[: max_len - 3]}..."
    return scrubbed


def _is_permanent_report_rejection(response: httpx.Response, body_summary: str) -> bool:
    """Return True only for permanent record-level 4xx rejections safe to dead-letter."""
    status = response.status_code
    if not (400 <= status < 500) or status in _TRANSIENT_4XX_STATUS_CODES:
        return False
    lowered = body_summary.lower()
    if status == 403 and any(marker in lowered for marker in _FENCING_403_MARKERS):
        return False
    if status == 409 and any(marker in lowered for marker in _FENCING_409_MARKERS):
        return False
    return True


ActivityCallback = Callable[[str, bool], Awaitable[None]]
LeaseCallback = Callable[..., Awaitable[bool | None]]
RecoveryCallback = Callable[[str, str, str], Awaitable[None]]
ChildLookupCallback = Callable[[str], Awaitable[dict[str, dict[str, Any]]]]
AssociationLookupCallback = Callable[[str], Awaitable[list[dict[str, Any]]]]
ChildTerminalCallback = Callable[[str], Awaitable[None]]
SourceFailureCallback = Callable[[str, str, str], Awaitable[None]]
ExtensionActivityCallback = Callable[[str, str], Awaitable[None]]
ReportChannelStateCallback = Callable[[str, bool, str | None], None]


def _accepts_can_clear(func: object) -> bool:
    if not callable(func):
        return False
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    if "can_clear" in parameters:
        return True
    return any(param.kind is inspect.Parameter.VAR_KEYWORD for param in parameters.values())


def acp_session_child_key(parent_id: str, native_epoch: str, native_session_id: str) -> str:
    """Build the stable runner key for one reusable native session association."""
    return acp_standard_child_key(parent_id, native_epoch, native_session_id)


def _required_string(value: object, name: str, *, max_length: int = 512) -> str:
    if not isinstance(value, str) or not value or len(value) > max_length:
        raise ValueError(f"ACP session report {name} is invalid")
    return value


def _source_id(server_identity: str, root_id: str, epoch: str, ingress_sequence: int) -> str:
    return acp_standard_report_source_id(server_identity, root_id, epoch, ingress_sequence)


class AcpSessionReportSubscriber:
    """Consume standard ACP reports for one harness-owning Omnigent session.

    ``parent_id`` is the private report root, even when this session has an
    ordinary Omnigent parent in the larger conversation tree.
    """

    def __init__(
        self,
        *,
        parent_id: str,
        harness_client: httpx.AsyncClient,
        server_client: httpx.AsyncClient,
        generation: str,
        connection_admission_id: str | None = None,
        runtime_incarnation: int | None = None,
        activity_callback: ActivityCallback,
        lease_callback: LeaseCallback,
        note_activity: Callable[[str], None],
        lookup_children: ChildLookupCallback,
        recover_open_child: RecoveryCallback,
        lookup_associations: AssociationLookupCallback | None = None,
        child_terminal_callback: ChildTerminalCallback | None = None,
        source_failure_callback: SourceFailureCallback | None = None,
        extension_activity_callback: ExtensionActivityCallback | None = None,
        report_channel_state_callback: ReportChannelStateCallback | None = None,
    ) -> None:
        self.parent_id = parent_id
        self._harness_client = harness_client
        self._server_client = server_client
        self.generation = generation
        self._connection_admission_id = connection_admission_id
        self._runtime_incarnation = runtime_incarnation
        self._journal_id: str | None = None
        self._epoch_ordinal: int | None = None
        self._delivery_grant: tuple[str, int, str] | None = None
        self._active_epoch_grant: tuple[str, int, str, int, str] | None = None
        self._historical_epoch_bindings: set[tuple[str, int, str, int, str]] = set()
        self._delivery_grant_lock = asyncio.Lock()
        self._historical_epoch_binding_lock = asyncio.Lock()
        self._activity_callback = activity_callback
        self._lease_callback = lease_callback
        self._note_activity = note_activity
        self._lookup_children = lookup_children
        self._lookup_associations = lookup_associations
        # These callbacks remain constructor-compatible with app lifecycle code.
        # A missing report or idle state never invents a terminal outcome.
        self._recover_open_child = recover_open_child
        self._child_terminal_callback = child_terminal_callback
        self._source_failure_callback = source_failure_callback
        self._extension_activity_callback = extension_activity_callback
        self._report_channel_state_callback = report_channel_state_callback
        self._task: asyncio.Task[None] | None = None
        self._stopped = asyncio.Event()
        self._child_id_available = asyncio.Event()
        self._association_changed = asyncio.Event()
        self._active_children: set[str] = set()
        self._lease_callback_accepts_can_clear = _accepts_can_clear(lease_callback)
        self._pending: dict[int, dict[str, Any]] = {}
        self._processed: set[int] = set()
        self._dead_lettered: set[int] = set()
        self._dead_lettered_count = 0
        self._dead_lettered_targets: set[tuple[str, str]] = set()
        self._recovered_from_acknowledged = False
        self._report_channel_broken = False
        self._read_through = 0
        self._acknowledged = 0
        self._child_ids: dict[str, str] = {}
        self._native_child_keys: dict[tuple[str, str], str] = {}
        self._child_native_epochs: dict[str, str] = {}
        self._child_origin_tokens: dict[str, str] = {}
        self._associations_by_source: dict[str, dict[str, Any]] = {}
        self._restored_association_sources: dict[str, dict[str, Any]] = {}
        self._native_epoch: str | None = None
        self._reactivation_epoch: str | None = None
        self._historical_native_epochs: set[str] = set()
        self._source_failed = False
        self._source_failure_settling = False
        self._source_failure_settled = False
        self._source_failure_reason: str | None = None
        self._ready = False
        self._replaying_startup_prefix = False
        self._features: frozenset[str] = frozenset()
        self._extension_session_active = False
        self._last_relay_activity_count = 0
        self._relay_activity_epoch: str | None = None
        self._owner_transition_seq = 0

    @property
    def dead_lettered_count(self) -> int:
        """Number of permanently rejected records dead-lettered by this subscriber."""
        return self._dead_lettered_count

    @property
    def report_channel_broken(self) -> bool:
        """Whether the report channel encountered an unresolved delivery or source failure."""
        return self._report_channel_broken

    @property
    def is_busy(self) -> bool:
        return bool(
            self._active_children
            or self._pending
            or (
                not self._stopped.is_set() and (self._report_channel_broken or self._source_failed)
            )
        )

    @property
    def source_failed(self) -> bool:
        """Whether this generation's report producer failed and must be replaced."""
        return self._source_failed

    @property
    def source_failure_reason(self) -> str | None:
        return self._source_failure_reason

    @property
    def source_failure_settled(self) -> bool:
        """Whether the accepted durable prefix was applied and local leases released."""
        return self._source_failure_settled

    @property
    def is_ready(self) -> bool:
        """Whether capability negotiation and durable-prefix replay completed."""
        return self._ready and not self._source_failed and not self._stopped.is_set()

    @property
    def active_origin_tokens(self) -> set[str]:
        """Trusted origins pinned to reusable associations, including currently idle ones."""
        if self._native_epoch is None:
            return set()
        return {
            token
            for child_key, token in self._child_origin_tokens.items()
            if self._child_native_epochs.get(child_key) == self._native_epoch
        }

    @property
    def active_native_epoch(self) -> str | None:
        """Native process epoch currently authorized for live actions and activity."""
        return self._native_epoch

    @property
    def features(self) -> tuple[str, ...]:
        """Features proven by the live report-capability endpoint."""
        return tuple(sorted(self._features))

    def child_session_id_for_key(self, child_key: str) -> str | None:
        """Return the persisted Omnigent conversation for one reusable child key."""
        return self._child_ids.get(child_key)

    def child_session_id_for_native_session(
        self, native_epoch: str, native_session_id: str
    ) -> str | None:
        """Resolve an already validated epoch/session association."""
        key = self._native_child_keys.get((native_epoch, native_session_id))
        return self._child_ids.get(key) if key is not None else None

    def has_active_origin(self, child_key: str, token: str) -> bool:
        """Whether this exact child retains a trusted origin in the active epoch."""
        return (
            self._native_epoch is not None
            and self._child_native_epochs.get(child_key) == self._native_epoch
            and self._child_origin_tokens.get(child_key) == token
        )

    async def wait_for_child_session_id(self, child_key: str, *, timeout_s: float = 30.0) -> str:
        """Wait until a strict association report creates its Omnigent child."""
        deadline = asyncio.get_running_loop().time() + timeout_s
        while True:
            child_id = self._child_ids.get(child_key)
            if child_id is not None:
                return child_id
            if self._stopped.is_set():
                raise RuntimeError("ACP report subscriber stopped before association was durable")
            self._child_id_available.clear()
            child_id = self._child_ids.get(child_key)
            if child_id is not None:
                return child_id
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise TimeoutError("ACP child association did not become durable in time")
            try:
                await asyncio.wait_for(self._child_id_available.wait(), timeout=remaining)
            except TimeoutError as exc:
                raise TimeoutError("ACP child association did not become durable in time") from exc

    async def wait_for_association_source(
        self,
        source_id: str,
        *,
        native_epoch: str,
        target_session_id: str,
        context_generation: str,
        origin_token: str,
        timeout_s: float = 30.0,
    ) -> str:
        """Wait until the named association report has passed the harness ACK barrier."""
        deadline = asyncio.get_running_loop().time() + timeout_s
        while True:
            if self._native_epoch != native_epoch:
                raise RuntimeError("ACP action refers to an inactive native epoch")
            record = self._associations_by_source.get(source_id)
            if record is not None:
                data = record["data"]
                origin = data.get("_omnigent_action_origin")
                if (
                    record.get("kind") != "association.patch"
                    or record.get("source_id") != source_id
                    or record.get("native_epoch") != native_epoch
                    or data.get("target_session_id") != target_session_id
                    or data.get("context_generation") != context_generation
                    or not isinstance(origin, dict)
                    or origin.get("token") != origin_token
                ):
                    raise RuntimeError("ACP action refers to a different association report")
                child_id = self.child_session_id_for_native_session(
                    native_epoch, target_session_id
                )
                if child_id is None:
                    raise RuntimeError("acknowledged ACP association has no persisted child")
                return child_id
            if self._stopped.is_set():
                raise RuntimeError("ACP report subscriber stopped before the association ACK")
            self._association_changed.clear()
            if source_id in self._associations_by_source:
                continue
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise TimeoutError("ACP association report did not cross its ACK barrier in time")
            try:
                await asyncio.wait_for(self._association_changed.wait(), timeout=remaining)
            except TimeoutError as exc:
                raise TimeoutError(
                    "ACP association report did not cross its ACK barrier in time"
                ) from exc

    async def wait_for_live_epoch(self, native_epoch: str, *, timeout_s: float = 30.0) -> bool:
        """Wait out a reconnect's reactivation of *native_epoch* before judging an action.

        A server reconnect clears the live epoch until capabilities re-activate it,
        so a child action in that window must wait rather than read as stale.
        Returns whether *native_epoch* is live; any other mismatch returns at once.
        """
        deadline = asyncio.get_running_loop().time() + timeout_s
        while True:
            if self._native_epoch == native_epoch:
                return True
            if (
                self._stopped.is_set()
                or self._native_epoch is not None
                or self._reactivation_epoch != native_epoch
            ):
                return False
            self._association_changed.clear()
            if self._native_epoch == native_epoch:
                return True
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return False
            try:
                await asyncio.wait_for(self._association_changed.wait(), timeout=remaining)
            except TimeoutError:
                return False

    def has_child_session_id(self, child_id: str) -> bool:
        """Whether this subscriber owns the given child conversation."""
        return child_id in self._child_ids.values()

    async def refresh_source_status(self) -> bool:
        """Check whether the current producer failed since the last report page."""
        capabilities = await self._get_capabilities()
        if capabilities is None:
            return self._source_failed
        source_status = capabilities.get("source_status")
        if not isinstance(source_status, dict):
            raise RuntimeError("harness returned malformed ACP source status")
        if source_status.get("state") == "failed":
            self._mark_source_failed(source_status.get("error"))
        return self._source_failed

    async def refresh_delivery_owner(
        self, connection_admission_id: str, runtime_incarnation: int
    ) -> None:
        """Refresh the tunnel-bound report delivery grant after server reconnect."""
        if (
            not isinstance(connection_admission_id, str)
            or not connection_admission_id
            or isinstance(runtime_incarnation, bool)
            or not isinstance(runtime_incarnation, int)
            or runtime_incarnation < 1
        ):
            raise ValueError("ACP report delivery owner identity is invalid")
        owner_changed = (
            connection_admission_id != self._connection_admission_id
            or runtime_incarnation != self._runtime_incarnation
        )
        self._owner_transition_seq += 1
        my_seq = self._owner_transition_seq
        if owner_changed:
            self._connection_admission_id = connection_admission_id
            self._runtime_incarnation = runtime_incarnation
            self._delivery_grant = None
            self._active_epoch_grant = None
            if self._native_epoch is not None:
                self._reactivation_epoch = self._native_epoch
            await self._set_native_epoch(None)
            if self._owner_transition_seq != my_seq or self._stopped.is_set():
                return
        await self._get_capabilities()

    async def start(self) -> None:
        """Negotiate v3, replay the advertised prefix, and begin polling."""
        capabilities = await self._get_capabilities()
        if capabilities is None:
            raise RuntimeError("harness returned stale ACP report capabilities on startup")
        acknowledged = _nonnegative_int(
            capabilities.get("acknowledged_sequence"), "acknowledgment"
        )
        high_water = _nonnegative_int(capabilities.get("highest_sequence"), "high-water mark")
        if high_water < acknowledged:
            raise RuntimeError("harness returned an invalid ACP report high-water mark")
        source_status = capabilities.get("source_status")
        if not isinstance(source_status, dict):
            raise RuntimeError("harness returned malformed ACP source status")
        if source_status.get("state") == "failed":
            self._mark_source_failed(source_status.get("error"))
        self._acknowledged = acknowledged
        self._read_through = acknowledged
        self._recovered_from_acknowledged = bool(acknowledged)
        self._replaying_startup_prefix = True

        if acknowledged:
            if self._lookup_associations is None:
                raise RuntimeError("ACP report recovery has no durable association inventory")
            associations = await self._lookup_associations(self.parent_id)
            known_sessions: dict[str, set[str]] = {}
            root_native_sessions: dict[str, str] = {}
            child_associations: list[dict[str, Any]] = []
            for association in associations:
                association_epoch = association.get("native_epoch")
                session_id = association.get("native_session_id")
                parent_session_id = association.get("parent_native_session_id")
                if (
                    not isinstance(association_epoch, str)
                    or not association_epoch
                    or not isinstance(session_id, str)
                    or not session_id
                ):
                    raise RuntimeError("server returned an invalid ACP association identity")
                known_sessions.setdefault(association_epoch, set()).add(session_id)
                if parent_session_id is None:
                    root_native_sessions[association_epoch] = session_id
                    continue
                child_associations.append(association)
            for association in child_associations:
                association_epoch = association["native_epoch"]
                session_id = association["native_session_id"]
                parent_session_id = association.get("parent_native_session_id")
                conversation_id = association.get("conversation_id")
                context_generation = association.get("context_generation")
                source_id = association.get("association_source_id")
                if (
                    not isinstance(parent_session_id, str)
                    or not parent_session_id
                    or not isinstance(conversation_id, str)
                    or not conversation_id
                    or not isinstance(context_generation, str)
                    or not context_generation
                    or not isinstance(source_id, str)
                    or not source_id
                ):
                    raise RuntimeError("server returned an incomplete ACP association binding")
                if parent_session_id not in known_sessions.get(association_epoch, set()):
                    raise RuntimeError("server returned an ACP association with no durable parent")
                if association_epoch not in root_native_sessions:
                    raise RuntimeError("server returned an ACP association with no epoch root")
                child_key = acp_session_child_key(self.parent_id, association_epoch, session_id)
                self._child_ids[child_key] = conversation_id
                self._native_child_keys[(association_epoch, session_id)] = child_key
                self._child_native_epochs[child_key] = association_epoch
                origin = association.get("action_origin")
                barrier_data = {
                    "root_native_session_id": root_native_sessions.get(association_epoch),
                    "target_session_id": session_id,
                    "parent_session_id": parent_session_id,
                    "context_generation": context_generation,
                }
                if origin is not None:
                    barrier_data["_omnigent_action_origin"] = origin
                self._restored_association_sources[source_id] = {
                    "kind": "association.patch",
                    "native_epoch": association_epoch,
                    "source_id": source_id,
                    "data": barrier_data,
                }
                if origin is not None:
                    if (
                        not isinstance(origin, dict)
                        or not isinstance(origin.get("token"), str)
                        or not origin["token"]
                    ):
                        raise RuntimeError("server returned an invalid ACP action origin")
            self._child_id_available.set()

        while self._acknowledged < high_water:
            before = self._acknowledged
            await self._read_available_reports(wait_ms=0, notify_source_failure=False)
            if self._acknowledged == before:
                raise RuntimeError(
                    "ACP startup report prefix ended before its advertised high-water"
                )
        if self._acknowledged >= high_water:
            # The remaining inventory rows predate the harness's advertised ACK
            # cursor. Rows replayed from its unacknowledged tail were promoted by
            # _ack_ready_prefix only after the matching harness ACK succeeded.
            for source_id, record in self._restored_association_sources.items():
                self._associations_by_source.setdefault(source_id, record)
            self._restored_association_sources.clear()
            self._refresh_active_origins()
        self._replaying_startup_prefix = False
        self._ready = not self._source_failed
        if self._source_failed:
            await self._settle_source_failure(
                self._source_failure_reason or "ACP report source failed before readiness."
            )
            return
        self._task = asyncio.create_task(
            self._poll(), name=f"acp-session-reports:{self.parent_id}"
        )

    async def drain_to_high_water(self, *, timeout_s: float = 10.0) -> bool:
        """Wait for a stable advertised report prefix to be persisted and ACKed."""
        deadline = asyncio.get_running_loop().time() + timeout_s
        previous_high_water: int | None = None
        current = asyncio.current_task()
        for _ in range(16):
            capabilities = await self._get_capabilities()
            if capabilities is None:
                continue
            high_water = _nonnegative_int(capabilities.get("highest_sequence"), "high-water mark")
            source_status = capabilities.get("source_status")
            if not isinstance(source_status, dict):
                raise RuntimeError("harness returned malformed ACP source status")
            if source_status.get("state") == "failed":
                self._mark_source_failed(source_status.get("error"))
                return False
            if self._acknowledged < high_water:
                if current is self._task:
                    await self._read_available_reports(wait_ms=0)
                    if self._acknowledged < high_water:
                        return False
                else:
                    while self._acknowledged < high_water and not self._source_failed:
                        remaining = deadline - asyncio.get_running_loop().time()
                        if remaining <= 0:
                            return False
                        await asyncio.sleep(min(0.05, remaining))
                    if self._source_failed:
                        return False
                previous_high_water = high_water
                continue
            if previous_high_water == high_water:
                return True
            previous_high_water = high_water
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return False
            await asyncio.sleep(min(0.05, remaining))
        return False

    async def stop(self, *, settle: bool = False, reason: str | None = None) -> None:
        """Stop polling; release local activity leases without inventing outcomes."""
        if reason is not None:
            _logger.debug("Stopping ACP session-report subscriber: %s", reason)
        task = self._task
        self._task = None
        if settle:
            with contextlib.suppress(Exception):
                await self._read_available_reports(wait_ms=0, notify_source_failure=False)
        self._stopped.set()
        self._child_id_available.set()
        self._association_changed.set()
        if task is not None and task is not asyncio.current_task():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(task, timeout=3.0)
        for child_key in tuple(self._active_children):
            with contextlib.suppress(Exception):
                await self._clear_child_lease(child_key)
        self._active_children.clear()
        was_extension_active = self._extension_session_active
        self._extension_session_active = False
        self._last_relay_activity_count = 0
        self._relay_activity_epoch = None
        self._report_channel_broken = False
        if was_extension_active and self._extension_activity_callback is not None:
            with contextlib.suppress(Exception):
                await self._extension_activity_callback(self.parent_id, "release")
        with contextlib.suppress(Exception):
            await self._publish_activity(False)
        self._ready = False

    def _is_stale_same_journal_capabilities(
        self,
        journal_id: str,
        native_epoch: str | None,
        epoch_ordinal: int | None,
    ) -> bool:
        if self._journal_id != journal_id:
            return False
        if self._native_epoch is None or native_epoch == self._native_epoch:
            return False
        if native_epoch is not None and native_epoch == self._reactivation_epoch:
            return False
        if (
            epoch_ordinal is not None
            and self._epoch_ordinal is not None
            and epoch_ordinal < self._epoch_ordinal
        ):
            return True
        return (
            native_epoch is not None
            and native_epoch in self._historical_native_epochs
            and (
                epoch_ordinal is None
                or self._epoch_ordinal is None
                or epoch_ordinal <= self._epoch_ordinal
            )
        )

    def _is_epoch_superseded(
        self,
        journal_id: str,
        native_epoch: str | None,
        epoch_ordinal: int | None,
    ) -> bool:
        if self._is_stale_same_journal_capabilities(journal_id, native_epoch, epoch_ordinal):
            return True
        if self._journal_id != journal_id or self._native_epoch != native_epoch:
            return True
        return epoch_ordinal is not None and self._epoch_ordinal != epoch_ordinal

    async def _set_native_epoch(
        self,
        native_epoch: str | None,
        *,
        journal_id: str | None = None,
        epoch_ordinal: int | None = None,
    ) -> bool:
        if native_epoch == self._native_epoch:
            if journal_id is not None:
                self._journal_id = journal_id
            if epoch_ordinal is not None:
                self._epoch_ordinal = epoch_ordinal
            await self._release_inactive_epoch_children()
            return (
                self._native_epoch == native_epoch
                and (journal_id is None or self._journal_id == journal_id)
                and (epoch_ordinal is None or self._epoch_ordinal == epoch_ordinal)
            )
        reactivating = native_epoch is not None and native_epoch == self._reactivation_epoch
        if (
            native_epoch is not None
            and native_epoch in self._historical_native_epochs
            and not reactivating
        ):
            raise RuntimeError("harness reused a retired ACP native epoch")
        previous_epoch = self._native_epoch
        if previous_epoch is not None:
            self._historical_native_epochs.add(previous_epoch)
        if reactivating:
            self._historical_native_epochs.discard(native_epoch)
        self._native_epoch = native_epoch
        if journal_id is not None:
            self._journal_id = journal_id
        if epoch_ordinal is not None:
            self._epoch_ordinal = epoch_ordinal
        if native_epoch is not None and native_epoch != self._relay_activity_epoch:
            self._relay_activity_epoch = native_epoch
            self._last_relay_activity_count = 0
        self._refresh_active_origins()
        await self._release_inactive_epoch_children()
        if (
            self._native_epoch != native_epoch
            or (journal_id is not None and self._journal_id != journal_id)
            or (epoch_ordinal is not None and self._epoch_ordinal != epoch_ordinal)
        ):
            return False
        self._association_changed.set()
        return True

    def _refresh_active_origins(self) -> None:
        self._child_origin_tokens.clear()
        native_epoch = self._native_epoch
        if native_epoch is None:
            return
        for record in self._associations_by_source.values():
            if record.get("native_epoch") != native_epoch:
                continue
            data = record.get("data")
            origin = data.get("_omnigent_action_origin") if isinstance(data, dict) else None
            target_session_id = data.get("target_session_id") if isinstance(data, dict) else None
            if (
                not isinstance(target_session_id, str)
                or not target_session_id
                or not isinstance(origin, dict)
                or not isinstance(origin.get("token"), str)
                or not origin["token"]
            ):
                continue
            child_key = acp_session_child_key(self.parent_id, native_epoch, target_session_id)
            self._child_origin_tokens[child_key] = origin["token"]

    def _can_clear_child_lease(self, child_key: str) -> bool:
        return (
            self._stopped.is_set()
            or self._source_failure_settling
            or self._source_failure_settled
            or self._child_native_epochs.get(child_key) != self._native_epoch
        )

    async def _clear_child_lease(
        self,
        child_key: str,
        *,
        can_clear: Callable[[], bool] | None = None,
    ) -> bool:
        if self._lease_callback_accepts_can_clear:
            result = await self._lease_callback(
                self.parent_id, child_key, False, can_clear=can_clear
            )
            return result is not False
        if can_clear is not None and not can_clear():
            return False
        result = await self._lease_callback(self.parent_id, child_key, False)
        return result is not False

    async def _release_inactive_epoch_children(self) -> None:
        changed = False
        for child_key in tuple(self._active_children):

            def _can_clear(key: str = child_key) -> bool:
                return self._can_clear_child_lease(key)

            if not _can_clear():
                continue
            cleared = await self._clear_child_lease(child_key, can_clear=_can_clear)
            if not cleared:
                continue
            if _can_clear():
                self._active_children.discard(child_key)
                changed = True
        if changed:
            await self._activity_callback(self.parent_id, bool(self._active_children))

    async def _get_capabilities(self) -> dict[str, Any] | None:
        response = await self._harness_client.get(
            f"/v1/sessions/{quote(self.parent_id, safe='')}/reports/capabilities",
            timeout=10.0,
        )
        if response.status_code == 404:
            await self._maybe_release_retired_extension_session(response)
        response.raise_for_status()
        value = response.json()
        if (
            not isinstance(value, dict)
            or value.get("protocol") != _PROTOCOL
            or value.get("version") != _VERSION
            or value.get("subscriber_generation") != self.generation
        ):
            raise RuntimeError("harness returned incompatible ACP report capabilities")
        if "native_epoch" not in value:
            raise RuntimeError("harness returned ACP report capabilities without a native epoch")
        native_epoch = value.get("native_epoch")
        if native_epoch is not None and (not isinstance(native_epoch, str) or not native_epoch):
            raise RuntimeError("harness returned an invalid active native epoch")
        journal_id = _required_string(value.get("journal_id"), "journal_id", max_length=64)
        if len(journal_id) != 32 or any(
            character not in "0123456789abcdef" for character in journal_id
        ):
            raise RuntimeError("harness returned an invalid ACP report journal identity")
        epoch_ordinal_raw = value.get("epoch_ordinal")
        epoch_ordinal = (
            None
            if epoch_ordinal_raw is None
            else _positive_int(epoch_ordinal_raw, "epoch ordinal")
        )
        if (native_epoch is None) != (epoch_ordinal is None):
            raise RuntimeError("harness returned an incomplete ACP epoch identity")
        features = value.get("features")
        if not isinstance(features, list):
            raise RuntimeError("harness returned malformed ACP report features")
        proven_features = frozenset(feature for feature in features if isinstance(feature, str))
        if not _REQUIRED_FEATURES.issubset(proven_features):
            raise RuntimeError("harness lacks required standard ACP report features")

        if self._is_stale_same_journal_capabilities(journal_id, native_epoch, epoch_ordinal):
            return None
        admitted = await self._admit_delivery_owner(journal_id)
        if not admitted:
            return None
        owner_admission_id = self._connection_admission_id
        owner_incarnation = self._runtime_incarnation
        if owner_admission_id is None or owner_incarnation is None:
            return None
        if self._is_stale_same_journal_capabilities(journal_id, native_epoch, epoch_ordinal):
            return None
        if native_epoch is None and self._native_epoch is not None:
            # A transient null capability is not authority to clear the epoch
            # that this same admitted owner already activated.
            return value
        still_current = await self._set_native_epoch(
            native_epoch, journal_id=journal_id, epoch_ordinal=epoch_ordinal
        )
        if not still_current or not self._is_delivery_activation_current(
            owner_admission_id, owner_incarnation, journal_id, native_epoch, epoch_ordinal
        ):
            return None
        if native_epoch is not None and epoch_ordinal is not None:
            activated = await self._activate_delivery_epoch(
                journal_id, native_epoch, epoch_ordinal
            )
            if not activated or not self._is_delivery_activation_current(
                owner_admission_id, owner_incarnation, journal_id, native_epoch, epoch_ordinal
            ):
                return None
            if native_epoch == self._reactivation_epoch:
                self._reactivation_epoch = None
        self._features = proven_features
        await self._observe_relay_activity(value)
        if not self._is_delivery_activation_current(
            owner_admission_id, owner_incarnation, journal_id, native_epoch, epoch_ordinal
        ):
            return None
        return value

    def _is_delivery_owner_current(self, admission_id: str, incarnation: int) -> bool:
        return (
            not self._stopped.is_set()
            and self._connection_admission_id == admission_id
            and self._runtime_incarnation == incarnation
        )

    def _is_delivery_activation_current(
        self,
        admission_id: str,
        incarnation: int,
        journal_id: str,
        native_epoch: str | None,
        epoch_ordinal: int | None,
    ) -> bool:
        return self._is_delivery_owner_current(
            admission_id, incarnation
        ) and not self._is_epoch_superseded(journal_id, native_epoch, epoch_ordinal)

    async def _admit_delivery_owner(self, journal_id: str) -> bool:
        admission_id = self._connection_admission_id
        incarnation = self._runtime_incarnation
        if admission_id is None or incarnation is None:
            raise RuntimeError("ACP report delivery has no server-admitted runtime owner")
        grant = (admission_id, incarnation, journal_id)
        if grant == self._delivery_grant:
            return self._is_delivery_owner_current(admission_id, incarnation)
        async with self._delivery_grant_lock:
            if not self._is_delivery_owner_current(admission_id, incarnation):
                return False
            if grant == self._delivery_grant:
                return True
            response = await self._server_client.post(
                f"/v1/sessions/{quote(self.parent_id, safe='')}/events",
                json={
                    "type": "external_acp_report_owner_admit",
                    "data": {
                        "connection_admission_id": admission_id,
                        "runtime_incarnation": incarnation,
                        "journal_id": journal_id,
                    },
                },
                timeout=30.0,
            )
            if not self._is_delivery_owner_current(admission_id, incarnation):
                return False
            response.raise_for_status()
            self._delivery_grant = grant
            self._active_epoch_grant = None
            return True

    async def _activate_delivery_epoch(
        self, journal_id: str, native_epoch: str, epoch_ordinal: int
    ) -> bool:
        admission_id = self._connection_admission_id
        incarnation = self._runtime_incarnation
        if admission_id is None or incarnation is None:
            raise RuntimeError("ACP report epoch has no admitted runtime owner")
        if not self._is_delivery_activation_current(
            admission_id, incarnation, journal_id, native_epoch, epoch_ordinal
        ):
            return False
        grant = (admission_id, incarnation, journal_id, epoch_ordinal, native_epoch)
        if grant == self._active_epoch_grant:
            return True
        response = await self._server_client.post(
            f"/v1/sessions/{quote(self.parent_id, safe='')}/events",
            json={
                "type": "external_acp_report_epoch_activate",
                "data": {
                    "connection_admission_id": admission_id,
                    "runtime_incarnation": incarnation,
                    "journal_id": journal_id,
                    "native_epoch": native_epoch,
                    "epoch_ordinal": epoch_ordinal,
                },
            },
            timeout=30.0,
        )
        if not self._is_delivery_activation_current(
            admission_id, incarnation, journal_id, native_epoch, epoch_ordinal
        ):
            return False
        response.raise_for_status()
        self._active_epoch_grant = grant
        return True

    async def _bind_historical_delivery_epoch(
        self, journal_id: str, native_epoch: str, epoch_ordinal: int
    ) -> None:
        admission_id = self._connection_admission_id
        incarnation = self._runtime_incarnation
        if admission_id is None or incarnation is None:
            raise RuntimeError("ACP report history has no admitted runtime owner")
        grant = (admission_id, incarnation, journal_id, epoch_ordinal, native_epoch)
        if grant in self._historical_epoch_bindings:
            return
        async with self._historical_epoch_binding_lock:
            if grant in self._historical_epoch_bindings:
                return
            response = await self._server_client.post(
                f"/v1/sessions/{quote(self.parent_id, safe='')}/events",
                json={
                    "type": "external_acp_report_epoch_activate",
                    "data": {
                        "connection_admission_id": admission_id,
                        "runtime_incarnation": incarnation,
                        "journal_id": journal_id,
                        "native_epoch": native_epoch,
                        "epoch_ordinal": epoch_ordinal,
                        "mode": "historical",
                    },
                },
                timeout=30.0,
            )
            response.raise_for_status()
            self._historical_epoch_bindings.add(grant)

    async def _poll(self) -> None:
        delay = _RETRY_INITIAL_S
        consecutive_fast_empty = 0
        fast_empty_delay = 0.0
        while not self._stopped.is_set():
            try:
                started_at = asyncio.get_running_loop().time()
                had_activity = await self._read_available_reports(wait_ms=_WAIT_MS)
                elapsed = asyncio.get_running_loop().time() - started_at
                delay = _RETRY_INITIAL_S
                if self._source_failed:
                    return
                if not had_activity and elapsed < _FAST_EMPTY_POLL_THRESHOLD_S:
                    consecutive_fast_empty += 1
                    if consecutive_fast_empty >= 2:
                        fast_empty_delay = (
                            _FAST_EMPTY_POLL_INITIAL_S
                            if fast_empty_delay <= 0.0
                            else min(fast_empty_delay * 2, _FAST_EMPTY_POLL_MAX_S)
                        )
                        with contextlib.suppress(TimeoutError):
                            await asyncio.wait_for(self._stopped.wait(), timeout=fast_empty_delay)
                else:
                    consecutive_fast_empty = 0
                    fast_empty_delay = 0.0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._mark_report_channel_broken(str(exc) or type(exc).__name__)
                consecutive_fast_empty = 0
                fast_empty_delay = 0.0
                _logger.exception(
                    "ACP session-report delivery failed",
                    extra={"session_id": self.parent_id},
                )
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._stopped.wait(), timeout=delay)
                delay = min(delay * 2, _RETRY_MAX_S)

    async def _read_available_reports(
        self, *, wait_ms: int, notify_source_failure: bool = True
    ) -> bool:
        prev_relay_count = self._last_relay_activity_count
        had_activity = False
        await self._get_capabilities()
        if self._last_relay_activity_count > prev_relay_count:
            had_activity = True
        if self._acknowledged + 1 in self._processed:
            await self._ack_ready_prefix()
            had_activity = True
        while True:
            epoch_before_get = self._native_epoch
            response = await self._harness_client.get(
                f"/v1/sessions/{quote(self.parent_id, safe='')}/reports",
                params={
                    "after": self._read_through,
                    "subscriber_generation": self.generation,
                    "limit": _READ_LIMIT,
                    "wait_ms": wait_ms,
                    "after_relay_activity": self._last_relay_activity_count,
                },
                timeout=wait_ms / 1000 + 10.0,
            )
            if response.status_code == 404:
                await self._maybe_release_retired_extension_session(response)
            response.raise_for_status()
            page = response.json()
            records = self._validate_page(page)
            if records:
                had_activity = True
            for record in records:
                sequence = record["sequence"]
                if sequence != self._read_through + 1:
                    raise RuntimeError("harness returned a non-contiguous ACP report prefix")
                self._pending[sequence] = record
                if len(self._pending) > _MAX_PENDING_RECORDS:
                    raise RuntimeError("ACP report backlog exceeded its configured limit")
                await self._forward_record(record)
                self._read_through = sequence
            await self._ack_ready_prefix()
            if isinstance(page, dict) and self._native_epoch == epoch_before_get:
                await self._observe_relay_activity(page)
                if self._last_relay_activity_count > prev_relay_count:
                    had_activity = True
            source_status = page.get("source_status") if isinstance(page, dict) else None
            if isinstance(source_status, dict) and source_status.get("state") == "failed":
                self._mark_source_failed(source_status.get("error"))
            if not records or page.get("more") is not True:
                if self._source_failed and not self._source_failure_settled:
                    await self._settle_source_failure(
                        self._source_failure_reason or "ACP report source failed."
                    )
                    if notify_source_failure and self._source_failure_callback is not None:
                        await self._source_failure_callback(
                            self.parent_id,
                            self.generation,
                            self._source_failure_reason or "ACP report source failed.",
                        )
                if (
                    not self._source_failed
                    and not self._pending
                    and self._dead_lettered_count == 0
                ):
                    self._clear_report_channel_broken()
                return had_activity
            wait_ms = 0

    def _validate_page(self, page: Any) -> list[dict[str, Any]]:
        if (
            not isinstance(page, dict)
            or page.get("protocol") != _PROTOCOL
            or page.get("version") != _VERSION
            or page.get("subscriber_generation") != self.generation
        ):
            raise RuntimeError("harness returned an incompatible ACP session-report page")
        features = page.get("features")
        if not isinstance(features, list) or not _REQUIRED_FEATURES.issubset(
            {feature for feature in features if isinstance(feature, str)}
        ):
            raise RuntimeError("harness returned an incomplete ACP report feature set")
        records = page.get("records")
        if not isinstance(records, list):
            raise RuntimeError("harness returned malformed ACP report records")
        return [self._validate_record(record) for record in records]

    def _validate_record(self, record: Any) -> dict[str, Any]:
        if not isinstance(record, dict):
            raise RuntimeError("harness returned a malformed ACP session-report record")
        _positive_int(record.get("sequence"), "journal sequence")
        journal_id = _required_string(record.get("journal_id"), "journal_id", max_length=64)
        _positive_int(record.get("epoch_ordinal"), "epoch ordinal")
        ingress_sequence = _positive_int(record.get("ingress_sequence"), "ingress sequence")
        native_epoch = _required_string(record.get("native_epoch"), "native_epoch", max_length=128)
        source_id = _required_string(record.get("source_id"), "source_id", max_length=69)
        kind = record.get("kind")
        data = record.get("data")
        if not isinstance(kind, str) or kind not in _REPORT_KINDS or not isinstance(data, dict):
            raise RuntimeError("harness returned an invalid ACP report kind or data object")
        for name, limit in (
            ("server_identity", 512),
            ("root_conversation_id", 512),
            ("context_generation", 256),
            ("root_native_session_id", 512),
            ("target_session_id", 512),
        ):
            _required_string(data.get(name), name, max_length=limit)
        parent_session_id = data.get("parent_session_id")
        if parent_session_id is not None:
            _required_string(parent_session_id, "parent_session_id", max_length=512)
        if data["root_conversation_id"] != self.parent_id:
            raise RuntimeError("harness report belongs to a different root conversation")
        if journal_id != self._journal_id:
            raise RuntimeError("harness report belongs to a different journal lineage")
        if not isinstance(data.get("operation"), dict):
            raise RuntimeError("harness report has no operation object")
        if source_id != _source_id(
            data["server_identity"],
            data["root_conversation_id"],
            native_epoch,
            ingress_sequence,
        ):
            raise RuntimeError("harness report has an invalid source identity")
        origin = data.get("_omnigent_action_origin")
        root_tool_reference_kind = acp_standard_root_tool_reference_kind(kind, data)
        operation = data["operation"]
        root_tool_reference_target = (
            kind == "tool.references"
            and data.get("target_session_id") == data.get("root_native_session_id")
            and parent_session_id is None
        )
        if root_tool_reference_target and root_tool_reference_kind is None:
            raise RuntimeError("harness root tool reference operation is malformed")
        if root_tool_reference_kind == "identity_only" and origin is None:
            raise RuntimeError("harness identity-only root tool anchor has no origin")
        if origin is not None and (
            (kind != "association.patch" and root_tool_reference_kind is None)
            or not isinstance(origin, dict)
            or set(origin) != {"token", "agent", "generation"}
            or not isinstance(origin.get("token"), str)
            or not origin["token"]
            or not isinstance(origin.get("generation"), str)
            or not origin["generation"]
            or (origin.get("agent") is not None and not isinstance(origin.get("agent"), str))
        ):
            raise RuntimeError("harness report has a malformed private action origin")
        if (
            root_tool_reference_kind is not None
            and origin is not None
            and (
                len(origin["token"]) != 32
                or any(char not in "0123456789abcdef" for char in origin["token"])
            )
        ):
            raise RuntimeError("harness root tool reference has an invalid origin token")
        if kind == "association.patch" and (
            operation.get("session_id") != data["target_session_id"]
            or operation.get("parent_session_id") != parent_session_id
            or not isinstance(operation.get("patch"), dict)
        ):
            raise RuntimeError("harness association operation conflicts with its envelope")
        return record

    async def _forward_record(self, record: dict[str, Any]) -> None:
        sequence = record["sequence"]
        if sequence <= self._acknowledged or sequence in self._processed:
            return
        native_epoch = record["native_epoch"]
        if (
            native_epoch != self._native_epoch
            and native_epoch not in self._historical_native_epochs
        ):
            await self._get_capabilities()
            if native_epoch != self._native_epoch:
                self._historical_native_epochs.add(native_epoch)
        if native_epoch != self._native_epoch:
            await self._bind_historical_delivery_epoch(
                record["journal_id"], native_epoch, record["epoch_ordinal"]
            )
        data = record["data"]
        target_session_id = data["target_session_id"]
        conversation_id = self.parent_id
        owner_admission_id = self._connection_admission_id
        owner_incarnation = self._runtime_incarnation
        child_key: str | None = None
        probing_unknown_target = False
        if record["kind"] == "association.patch":
            child_key = acp_session_child_key(self.parent_id, native_epoch, target_session_id)
        elif target_session_id != data["root_native_session_id"]:
            child_key = self._native_child_keys.get((native_epoch, target_session_id))
            if child_key is None:
                if (native_epoch, target_session_id) in self._dead_lettered_targets:
                    owner_still_current = (
                        owner_admission_id is not None
                        and owner_incarnation is not None
                        and self._is_delivery_owner_current(owner_admission_id, owner_incarnation)
                    )
                    if not owner_still_current:
                        self._mark_report_channel_broken(
                            "delivery owner is no longer current for dependent skip"
                        )
                        raise RuntimeError(
                            "ACP report delivery owner is no longer current for dependent skip"
                        )
                    await self._dead_letter_record(
                        record,
                        owner_admission_id=owner_admission_id,
                        owner_incarnation=owner_incarnation,
                        status_code=None,
                        body_summary="dependent record for dead-lettered association target",
                    )
                    return
                if not self._recovered_from_acknowledged:
                    raise RuntimeError("ACP report target has no validated association")
                probing_unknown_target = True
            else:
                conversation_id = self._child_ids.get(child_key, "")
                if not conversation_id:
                    raise RuntimeError("ACP report target has no persisted child conversation")

        report_payload = {
            "sequence": sequence,
            "journal_id": record["journal_id"],
            "epoch_ordinal": record["epoch_ordinal"],
            "native_epoch": native_epoch,
            "ingress_sequence": record["ingress_sequence"],
            "source_id": record["source_id"],
            "kind": record["kind"],
            "connection_admission_id": owner_admission_id,
            "runtime_incarnation": owner_incarnation,
            **data,
        }
        response = await self._server_client.post(
            f"/v1/sessions/{quote(self.parent_id, safe='')}/events",
            json={"type": "external_acp_session_report", "data": report_payload},
            timeout=30.0,
        )
        if response.status_code >= 400:
            body_summary = _sanitize_error_response_body(response)
            if 400 <= response.status_code < 500:
                owner_still_current = (
                    owner_admission_id is not None
                    and owner_incarnation is not None
                    and self._is_delivery_owner_current(owner_admission_id, owner_incarnation)
                )
                if probing_unknown_target:
                    if (
                        response.status_code == 409
                        and "reason=dead_lettered_target" in body_summary
                    ):
                        if not owner_still_current:
                            self._mark_report_channel_broken(
                                "delivery owner is no longer current for dependent skip"
                            )
                            raise RuntimeError(
                                "ACP report delivery owner is no longer current for dependent skip"
                            )
                        self._dead_lettered_targets.add((native_epoch, target_session_id))
                        await self._dead_letter_record(
                            record,
                            owner_admission_id=owner_admission_id,
                            owner_incarnation=owner_incarnation,
                            status_code=None,
                            body_summary="dependent record for dead-lettered association target",
                        )
                        return
                    if owner_still_current and _is_permanent_report_rejection(
                        response, body_summary
                    ):
                        raise RuntimeError("ACP report target has no validated association")
                elif owner_still_current and _is_permanent_report_rejection(
                    response, body_summary
                ):
                    await self._dead_letter_record(
                        record,
                        owner_admission_id=owner_admission_id,
                        owner_incarnation=owner_incarnation,
                        status_code=response.status_code,
                        body_summary=body_summary,
                    )
                    return
                self._mark_report_channel_broken(f"HTTP {response.status_code}: {body_summary}")
                _logger.warning(
                    "ACP session-report delivery rejected (HTTP %d, not dead-lettered): "
                    "session=%s seq=%d kind=%s target_session_id=%s native_epoch=%s "
                    "epoch_ordinal=%s source_id=%s report_cg=%s owner_current=%s response=%s",
                    response.status_code,
                    self.parent_id,
                    sequence,
                    record["kind"],
                    target_session_id,
                    native_epoch,
                    record["epoch_ordinal"],
                    record["source_id"],
                    _cg_prefix(data.get("context_generation")),
                    owner_still_current,
                    body_summary,
                    extra={"session_id": self.parent_id},
                )
            response.raise_for_status()
        if probing_unknown_target:
            raise RuntimeError("ACP report target has no validated association")
        result = response.json()
        if not isinstance(result, dict) or result.get("durable") is not True:
            raise RuntimeError("server did not durably acknowledge the ACP report operation")
        persisted_child_id = result.get("child_session_id")
        if record["kind"] == "association.patch":
            if not isinstance(persisted_child_id, str) or not persisted_child_id:
                raise RuntimeError("server did not bind the ACP association to a child")
            assert child_key is not None
            existing_child_id = self._child_ids.get(child_key)
            if existing_child_id is not None and existing_child_id != persisted_child_id:
                raise RuntimeError("server changed the child conversation for an ACP association")
            if result.get("origin_bound") is False and "_omnigent_action_origin" in data:
                sanitized_data = dict(data)
                sanitized_data.pop("_omnigent_action_origin", None)
                self._pending[sequence] = {**record, "data": sanitized_data}
            self._child_ids[child_key] = persisted_child_id
            self._native_child_keys[(native_epoch, target_session_id)] = child_key
            self._child_native_epochs[child_key] = native_epoch
            self._child_id_available.set()
        elif persisted_child_id is not None and persisted_child_id != conversation_id:
            raise RuntimeError("server applied an ACP report to a different child conversation")

        await self._apply_observed_activity(record, child_key)
        await self._apply_extension_activity(record, child_key)
        self._note_activity(self.parent_id)
        self._processed.add(sequence)

    async def _apply_observed_activity(
        self, record: Mapping[str, Any], child_key: str | None
    ) -> None:
        if (
            child_key is None
            or self._replaying_startup_prefix
            or record.get("native_epoch") != self._native_epoch
        ):
            return
        data = record["data"]
        kind = record["kind"]
        operation = data["operation"]
        state_value: object = None
        if kind == "observation.patch":
            observation = operation.get("observation")
            state = observation.get("state") if isinstance(observation, dict) else None
            if isinstance(state, dict) and state.get("present") is True:
                state_value = state.get("value")
        elif kind == "association.patch":
            patch = operation.get("patch")
            state_value = patch.get("state") if isinstance(patch, dict) else None
        state_name = (
            state_value.get("state", state_value.get("kind"))
            if isinstance(state_value, dict)
            else state_value
        )
        if state_name not in {"running", "idle"}:
            return
        active = state_name == "running"
        if (
            self._stopped.is_set()
            or self._source_failure_settling
            or self._source_failure_settled
            or record.get("native_epoch") != self._native_epoch
        ):
            return
        was_active = child_key in self._active_children
        if active == was_active:
            return
        if active:
            await self._lease_callback(self.parent_id, child_key, True)
            if (
                self._stopped.is_set()
                or self._source_failure_settling
                or self._source_failure_settled
                or record.get("native_epoch") != self._native_epoch
            ):
                cleared = await self._clear_child_lease(
                    child_key,
                    can_clear=lambda: self._can_clear_child_lease(child_key),
                )
                if cleared:
                    return
            self._active_children.add(child_key)
        else:
            await self._clear_child_lease(child_key)
            self._active_children.discard(child_key)
        await self._activity_callback(self.parent_id, bool(self._active_children))

    async def _apply_extension_activity(
        self, record: Mapping[str, Any], child_key: str | None
    ) -> None:
        if (
            self._extension_activity_callback is None
            or child_key is not None
            or record.get("kind") != "observation.patch"
            or self._native_epoch is None
            or record.get("native_epoch") != self._native_epoch
        ):
            return
        operation = record["data"]["operation"]
        observation = operation.get("observation") if isinstance(operation, Mapping) else None
        if not isinstance(observation, Mapping):
            return
        negotiation = observation.get("extension_negotiation")
        if isinstance(negotiation, Mapping) and negotiation:
            self._extension_session_active = True
            await self._extension_activity_callback(self.parent_id, "negotiated")
            return
        extensions = observation.get("extensions")
        if isinstance(extensions, Mapping) and extensions:
            await self._extension_activity_callback(self.parent_id, "relay")

    async def _observe_relay_activity(self, payload: Mapping[str, Any]) -> None:
        payload_epoch = payload.get("native_epoch")
        if (
            isinstance(payload_epoch, str)
            and payload_epoch
            and self._native_epoch is not None
            and payload_epoch != self._native_epoch
        ):
            return
        raw_count = payload.get("relay_activity_count")
        if isinstance(raw_count, bool) or not isinstance(raw_count, int):
            return
        if raw_count <= self._last_relay_activity_count:
            return
        self._last_relay_activity_count = raw_count
        if not self._extension_session_active:
            return
        if self._extension_activity_callback is not None:
            await self._extension_activity_callback(self.parent_id, "relay")
        if self._note_activity is not None:
            self._note_activity(self.parent_id)

    async def _maybe_release_retired_extension_session(self, response: httpx.Response) -> None:
        """Release the extension idle lease when the harness confirms executor retirement."""
        if not self._extension_session_active:
            return
        try:
            body = response.json()
        except ValueError:
            return
        if not isinstance(body, Mapping) or body.get("error") != "unsupported":
            return
        self._extension_session_active = False
        self._last_relay_activity_count = 0
        self._relay_activity_epoch = None
        if self._extension_activity_callback is not None:
            await self._extension_activity_callback(self.parent_id, "release")

    async def _dead_letter_record(
        self,
        record: Mapping[str, Any],
        *,
        owner_admission_id: str | None,
        owner_incarnation: int | None,
        status_code: int | None,
        body_summary: str,
    ) -> None:
        sequence = int(record["sequence"])
        data = record["data"]
        native_epoch = str(record["native_epoch"])
        kind = str(record["kind"])
        target_session_id = data.get("target_session_id")
        skip_payload = {
            "sequence": sequence,
            "connection_admission_id": owner_admission_id,
            "runtime_incarnation": owner_incarnation,
            "journal_id": record["journal_id"],
            "epoch_ordinal": record["epoch_ordinal"],
            "native_epoch": native_epoch,
            "ingress_sequence": record["ingress_sequence"],
            "source_id": record["source_id"],
            "server_identity": data["server_identity"],
            "root_conversation_id": data["root_conversation_id"],
            "kind": kind,
            "target_session_id": target_session_id,
            "status_code": status_code,
            "reason": body_summary[:512] if body_summary else None,
        }
        try:
            skip_response = await self._server_client.post(
                f"/v1/sessions/{quote(self.parent_id, safe='')}/events",
                json={"type": "external_acp_report_skip", "data": skip_payload},
                timeout=30.0,
            )
            if not skip_response.is_success:
                skip_summary = _sanitize_error_response_body(skip_response)
                _logger.warning(
                    "Failed to record server tombstone for dead-lettered ACP session report "
                    "(HTTP %d): status=%s session=%s seq=%d kind=%s target_session_id=%s "
                    "native_epoch=%s epoch_ordinal=%s source_id=%s report_cg=%s "
                    "rejection=%s skip_response=%s",
                    skip_response.status_code,
                    status_code if status_code is not None else "dependent",
                    self.parent_id,
                    sequence,
                    kind,
                    target_session_id,
                    native_epoch,
                    record.get("epoch_ordinal"),
                    record.get("source_id"),
                    _cg_prefix(data.get("context_generation")),
                    body_summary,
                    skip_summary,
                    extra={"session_id": self.parent_id},
                )
                if skip_response.status_code >= 400:
                    skip_response.raise_for_status()
                raise RuntimeError(
                    f"ACP report skip returned non-2xx HTTP {skip_response.status_code}"
                )
            try:
                skip_result = skip_response.json()
            except ValueError as exc:
                raise RuntimeError("server returned invalid JSON for ACP report skip") from exc
            if (
                not isinstance(skip_result, dict)
                or skip_result.get("durable") is not True
                or skip_result.get("skipped") is not True
            ):
                raise RuntimeError("server did not durably record the ACP report tombstone")
        except Exception as exc:
            self._mark_report_channel_broken(f"tombstone submission failed: {exc}")
            raise

        _logger.warning(
            "Dead-lettering permanently rejected ACP session report: "
            "status=%s session=%s seq=%d kind=%s target_session_id=%s native_epoch=%s "
            "epoch_ordinal=%s source_id=%s report_cg=%s response=%s",
            status_code if status_code is not None else "dependent",
            self.parent_id,
            sequence,
            kind,
            target_session_id,
            native_epoch,
            record.get("epoch_ordinal"),
            record.get("source_id"),
            _cg_prefix(data.get("context_generation")),
            body_summary,
            extra={"session_id": self.parent_id},
        )
        self._dead_lettered.add(sequence)
        self._dead_lettered_count += 1
        if kind == "association.patch":
            if isinstance(target_session_id, str) and target_session_id:
                self._dead_lettered_targets.add((native_epoch, target_session_id))
        self._processed.add(sequence)
        self._mark_report_channel_broken(f"dead-lettered seq {sequence} ({kind}): {body_summary}")

    async def _ack_ready_prefix(self) -> None:
        through = self._acknowledged
        while through + 1 in self._processed:
            through += 1
        if through == self._acknowledged:
            return
        response = await self._harness_client.post(
            f"/v1/sessions/{quote(self.parent_id, safe='')}/reports/ack",
            json={"through_sequence": through, "subscriber_generation": self.generation},
            timeout=10.0,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("acknowledged_sequence") != through:
            raise RuntimeError("harness did not confirm the ACP report acknowledgment")
        for sequence in range(self._acknowledged + 1, through + 1):
            record = self._pending.get(sequence)
            if (
                record is not None
                and record.get("kind") == "association.patch"
                and sequence not in self._dead_lettered
            ):
                source_id = record["source_id"]
                self._associations_by_source[source_id] = record
                self._restored_association_sources.pop(source_id, None)
            self._dead_lettered.discard(sequence)
            self._processed.discard(sequence)
            self._pending.pop(sequence, None)
        self._acknowledged = through
        self._refresh_active_origins()
        self._association_changed.set()

    async def _settle_source_failure(self, reason: str) -> None:
        if self._source_failure_settled:
            return
        self._source_failure_reason = reason
        self._source_failure_settling = True
        try:
            for child_key in tuple(self._active_children):
                with contextlib.suppress(Exception):
                    if await self._clear_child_lease(child_key):
                        self._active_children.discard(child_key)
            self._active_children.clear()
            with contextlib.suppress(Exception):
                await self._activity_callback(self.parent_id, False)
            was_extension_active = self._extension_session_active
            self._extension_session_active = False
            self._last_relay_activity_count = 0
            self._relay_activity_epoch = None
            if was_extension_active and self._extension_activity_callback is not None:
                with contextlib.suppress(Exception):
                    await self._extension_activity_callback(self.parent_id, "release")
            self._source_failure_settled = True
        finally:
            self._source_failure_settling = False

    async def _publish_activity(self, _running: bool) -> None:
        await self._activity_callback(self.parent_id, bool(self._active_children))

    def _mark_report_channel_broken(self, reason: str) -> None:
        self._report_channel_broken = True
        callback = self._report_channel_state_callback
        if callback is not None:
            try:
                callback(self.parent_id, True, reason)
            except Exception:
                _logger.exception(
                    "ACP report channel state callback failed",
                    extra={"session_id": self.parent_id},
                )

    def _clear_report_channel_broken(self) -> None:
        was_broken = self._report_channel_broken
        self._report_channel_broken = False
        callback = self._report_channel_state_callback
        if was_broken and callback is not None:
            try:
                callback(self.parent_id, False, None)
            except Exception:
                _logger.exception(
                    "ACP report channel state callback failed",
                    extra={"session_id": self.parent_id},
                )

    def _mark_source_failed(self, reason: object) -> None:
        self._source_failed = True
        resolved_reason = (
            reason if isinstance(reason, str) and reason else "ACP report source failed."
        )
        self._source_failure_reason = resolved_reason
        self._mark_report_channel_broken(resolved_reason)


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 2**63 - 1:
        raise RuntimeError(f"harness returned an invalid ACP {name}")
    return value


def _nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RuntimeError(f"harness returned an invalid ACP {name}")
    return value


async def ensure_session_report_capability(
    *,
    parent_id: str,
    harness_client: httpx.AsyncClient,
    generation: str,
    require_full_reporting: bool = False,
) -> bool:
    """Probe optional v3 support; only explicitly required reporting fails closed."""
    try:
        response = await harness_client.get(
            f"/v1/sessions/{quote(parent_id, safe='')}/reports/capabilities", timeout=10.0
        )
        if response.status_code in {404, 501}:
            if require_full_reporting:
                raise RuntimeError("configured ACP reporting requires private report protocol v3")
            return False
        response.raise_for_status()
    except httpx.RequestError as exc:
        raise RuntimeError("could not verify ACP report-channel capabilities") from exc
    except httpx.HTTPStatusError as exc:
        raise RuntimeError("ACP report-channel capability request failed") from exc
    try:
        capabilities = response.json()
    except ValueError as exc:
        raise RuntimeError("harness returned malformed ACP report capabilities") from exc
    if isinstance(capabilities, dict) and capabilities.get("subscriber_generation") != generation:
        raise RuntimeError("harness returned a stale ACP report capability generation")
    supported = (
        isinstance(capabilities, dict)
        and capabilities.get("protocol") == _PROTOCOL
        and capabilities.get("version") == _VERSION
        and capabilities.get("subscriber_generation") == generation
        and isinstance(capabilities.get("features"), list)
        and _REQUIRED_FEATURES.issubset(
            {feature for feature in capabilities["features"] if isinstance(feature, str)}
        )
    )
    if not supported and require_full_reporting:
        raise RuntimeError("configured ACP reporting requires private report protocol v3")
    return bool(supported)
