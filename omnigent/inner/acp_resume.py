"""ACP session/resume capability parsing, bounded transient retry, and continuity handoff.

Handles opted ACP sessions that already bound a native session: when an executor
is discarded, a harness/agent process respawns, a replacement runner takes over,
or a turn is reaped by a watchdog, this module checks whether the agent
advertises ``agentCapabilities.sessionCapabilities.resume`` and resumes the
original ``sessionId`` via ``session/resume`` instead of silently forking a
fresh native epoch.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import secrets
import weakref
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from omnigent.inner import _proc
from omnigent.inner import acp_config_options as _acp_cfg
from omnigent.inner import acp_extension_relay as _acp_relay
from omnigent.inner.acp_diagnostics import (
    AcpDiagnosticPhase,
    AcpExitDiagnostics,
    classify_acp_exit_reason,
    sanitize_acp_diagnostic_text,
    snapshot_acp_process_exit,
)
from omnigent.inner.acp_negotiation import AcpExtensionError, journal_extension_negotiation
from omnigent.inner.executor import describe_exception

_logger = logging.getLogger(__name__)

AGENT_METHOD_SESSION_RESUME = "session/resume"
DEFAULT_RESUME_MAX_ATTEMPTS = 3
DEFAULT_RESUME_BACKOFF_SECONDS: tuple[float, ...] = (0.25, 0.75)
_TRANSIENT_RESUME_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    TimeoutError,
    EOFError,
)


@dataclass(frozen=True)
class ResumeTarget:
    """Original ACP session identity to resume for an opted session."""

    session_id: str
    native_epoch: str | None = None
    context_generation: str | None = None
    next_ingress_sequence: int = 1


def supports_session_resume(initialize_result: object) -> bool:
    """Return True when ``initialize`` advertises ``agentCapabilities.sessionCapabilities.resume``.

    Per the ACP unstable resume capability, an empty object ``{}`` (or any other
    non-null, non-False value) advertises support; ``None``, ``False``, or an
    omitted key means resume is not supported.
    """
    if not isinstance(initialize_result, Mapping):
        return False
    agent_caps = initialize_result.get("agentCapabilities")
    if not isinstance(agent_caps, Mapping):
        return False
    session_caps = agent_caps.get("sessionCapabilities")
    if not isinstance(session_caps, Mapping):
        return False
    if "resume" not in session_caps:
        return False
    resume_cap = session_caps["resume"]
    return resume_cap is not None and resume_cap is not False


def session_lost_error(
    reason: str,
    *,
    attempted_resume: bool,
    diagnostics: Mapping[str, Any] | None = None,
) -> AcpExtensionError:
    """Build the single fatal ``acp_extension_session_lost`` error with no continue hint."""
    safe_reason = sanitize_acp_diagnostic_text(reason, max_chars=600) or reason
    if attempted_resume:
        message = (
            "ACP extension session could not be resumed "
            f"(session/resume was attempted): {safe_reason}"
        )
    else:
        message = f"ACP extension session ended and cannot be resumed: {safe_reason}"
    return AcpExtensionError(
        "acp_extension_session_lost",
        message,
        remediation=None,
        diagnostics=diagnostics,
    )


async def drain_and_snapshot_acp_exit(
    executor: Any,
    *,
    wait_briefly: bool = False,
    drain_timeout_s: float = 0.2,
) -> tuple[int | None, str | None, str | None]:
    """Drain recent stderr briefly on process exit and capture exit metadata before cleanup."""
    proc = getattr(executor, "_proc", None)
    if proc is not None and getattr(proc, "returncode", None) is None and wait_briefly:
        wait_fn = getattr(proc, "wait", None)
        if callable(wait_fn):
            try:
                wait_res = wait_fn()
                if inspect.isawaitable(wait_res):
                    await asyncio.wait_for(wait_res, timeout=min(0.2, drain_timeout_s))
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                pass
    if proc is not None and getattr(proc, "returncode", None) is not None:
        stderr_task = getattr(executor, "_stderr_task", None)
        if isinstance(stderr_task, asyncio.Task) and not stderr_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(stderr_task), timeout=drain_timeout_s)
            except asyncio.CancelledError:
                current = asyncio.current_task()
                caller_cancelled = current is not None and current.cancelling() > 0
                if caller_cancelled or not stderr_task.cancelled():
                    raise
            except Exception:  # noqa: BLE001
                pass
    return snapshot_acp_process_exit(proc, getattr(executor, "_recent_stderr", None))


def should_abandon_dead_opted_executor(executor: Any) -> bool:
    """Return True when a live-slot opted executor must be torn down and resumed.

    Genuine durable journal write failures (including sink ``EOFError``)
    return False so they remain ``acp_extension_delivery_failed``.
    """
    if executor is None:
        return False
    from omnigent.inner.acp_extension_relay import AcpTransportEofError

    report_failure = getattr(executor, "_report_failure", None)
    if report_failure is not None:
        return isinstance(report_failure, AcpTransportEofError)
    if getattr(executor, "_unsolicited_cancelled", False):
        return True
    proc = getattr(executor, "_proc", None)
    return proc is not None and getattr(proc, "returncode", None) is not None


def attach_resume_target(executor: Any, target: ResumeTarget | None) -> None:
    """Attach *target* onto *executor* so startup uses ``session/resume``."""
    if target is None:
        return
    executor._resume_target = target
    executor._expected_resume_session_id = target.session_id


def _extract_epoch_order(
    journal_id: str | None, epoch_ordinal: int | None
) -> tuple[str | None, int] | None:
    if isinstance(epoch_ordinal, bool) or not isinstance(epoch_ordinal, int) or epoch_ordinal < 1:
        return None
    valid_jid = journal_id if isinstance(journal_id, str) and journal_id else None
    return (valid_jid, epoch_ordinal)


def _advance_latest_relay_epoch(
    adapter: Any,
    native_epoch: str,
    *,
    journal_id: str | None = None,
    epoch_ordinal: int | None = None,
    allow_unordered_live: bool = False,
) -> bool:
    """Advance adapter._latest_relay_epoch monotonically by (journal_id, epoch_ordinal)."""
    current_epoch = getattr(adapter, "_latest_relay_epoch", None)
    current_order = getattr(adapter, "_latest_relay_epoch_order", None)
    new_order = _extract_epoch_order(journal_id, epoch_ordinal)
    if new_order is not None:
        new_jid, new_ord = new_order
        if isinstance(current_order, tuple) and len(current_order) == 2:
            cur_jid, cur_ord = current_order
            same_journal = cur_jid is None or new_jid is None or cur_jid == new_jid
            if same_journal:
                if new_ord < cur_ord:
                    return False
                if (
                    new_ord == cur_ord
                    and isinstance(current_epoch, str)
                    and current_epoch
                    and current_epoch != native_epoch
                ):
                    return False
                merged_jid = new_jid if new_jid is not None else cur_jid
                adapter._latest_relay_epoch = native_epoch
                adapter._latest_relay_epoch_order = (merged_jid, new_ord)
                return True
        adapter._latest_relay_epoch = native_epoch
        adapter._latest_relay_epoch_order = new_order
        return True

    if current_order is None or allow_unordered_live:
        adapter._latest_relay_epoch = native_epoch
        return True
    return current_epoch == native_epoch


def note_committed_native_epoch(
    executor: Any,
    native_epoch: str,
    *,
    journal_id: str | None = None,
    epoch_ordinal: int | None = None,
) -> None:
    """Record a durably bound native epoch on the executor and its adapter."""
    executor._native_epoch = native_epoch
    order = _extract_epoch_order(journal_id, epoch_ordinal)
    if order is not None:
        executor._native_epoch_order = order
    adapter_ref = getattr(executor, "_report_adapter_ref", None)
    adapter: Any = adapter_ref() if callable(adapter_ref) else None
    if adapter is None:
        return
    adapter_journal = getattr(adapter, "_session_report_journal", None)
    executor_sink = getattr(executor, "_session_report_sink", None)
    if (
        adapter_journal is not None
        and executor_sink is not None
        and adapter_journal is not executor_sink
    ):
        return
    current_executor = getattr(adapter, "_executor", None)
    if order is not None:
        _advance_latest_relay_epoch(
            adapter,
            native_epoch,
            journal_id=order[0],
            epoch_ordinal=order[1],
        )
    elif current_executor is None or current_executor is executor:
        _advance_latest_relay_epoch(
            adapter,
            native_epoch,
            allow_unordered_live=current_executor is executor,
        )


def note_adapter_report_source(adapter: Any, executor: Any) -> None:
    """Latch report-source and relay-feature support across executor abandonment."""
    if executor is None or not adapter._supports_standard_report_source(executor):
        return
    executor._report_adapter_ref = _router_weakref(adapter)
    adapter._standard_report_source_supported = True
    ext_policy = getattr(executor, "_ext_policy", None)
    if getattr(ext_policy, "grants", None):
        adapter._opted_report_source_supported = True
    if getattr(getattr(executor, "_config", None), "acp_extensions", ()):
        adapter._relay_feature_supported = True
    if getattr(adapter, "_executor", None) is executor:
        session_report_poll_state(adapter)


def is_abandoned_opted_awaiting_resume(adapter: Any, journal: Any = None) -> bool:
    """Return True when an abandoned opted adapter still serves v3 capabilities awaiting resume."""
    active_journal = (
        journal if journal is not None else getattr(adapter, "_session_report_journal", None)
    )
    return (
        getattr(adapter, "_executor", None) is None
        and active_journal is not None
        and getattr(adapter, "_standard_report_source_supported", False)
        and (
            getattr(adapter, "_opted_report_source_supported", False)
            or getattr(adapter, "_opted_epoch_seen", False)
            or getattr(adapter, "_opted_session_requested", False)
        )
    )


def _router_weakref(router: Any) -> Callable[[], Any] | None:
    if router is None:
        return None
    try:
        return weakref.ref(router)
    except TypeError:
        return None


_MAX_TRACKED_RELAY_EPOCHS = 16
_RelayEpochEntry = tuple[int, Callable[[], Any] | None, int | None, int]


def _get_relay_activity_map(adapter: Any) -> dict[str, _RelayEpochEntry]:
    by_epoch = getattr(adapter, "_relay_activity_by_epoch", None)
    if not isinstance(by_epoch, dict):
        by_epoch = {}
        adapter._relay_activity_by_epoch = by_epoch
    return by_epoch


def _put_relay_epoch_entry(
    by_epoch: dict[str, _RelayEpochEntry],
    epoch_key: str,
    entry: _RelayEpochEntry,
) -> None:
    by_epoch.pop(epoch_key, None)
    by_epoch[epoch_key] = entry
    while len(by_epoch) > _MAX_TRACKED_RELAY_EPOCHS:
        by_epoch.pop(next(iter(by_epoch)))


def _fold_relay_entry(
    entry: _RelayEpochEntry | None,
    router: Any,
    raw_count: int,
) -> _RelayEpochEntry:
    if entry is None:
        offset = 0
        last_router_ref: Callable[[], Any] | None = None
        last_router_id: int | None = None
        last_raw = 0
    else:
        offset, last_router_ref, last_router_id, last_raw = entry

    if router is None:
        return (offset + last_raw, None, None, 0)

    same_router = (last_router_ref is not None and last_router_ref() is router) or (
        last_router_ref is None and last_router_id is not None and last_router_id == id(router)
    )
    if not same_router or raw_count < last_raw:
        offset += last_raw
        last_router_ref = _router_weakref(router)
        last_router_id = id(router)
    return (offset, last_router_ref, last_router_id, raw_count)


def session_report_poll_state(
    adapter: Any,
    *,
    native_epoch: str | None = None,
    epoch_ordinal: int | None = None,
) -> tuple[bool, int]:
    """Return ``(executor_retired, relay_activity_count)`` monotonic per report epoch.

    Tracks relay activity in a bounded per-epoch map. ``_latest_relay_epoch`` is updated
    exclusively from live executor observation (direct polls and abandonment), while
    capabilities queries (``native_epoch`` passed) read/update only their own epoch entry
    and never rewind ``_latest_relay_epoch``. Never performs disk I/O.
    """
    journal = getattr(adapter, "_session_report_journal", None)
    committed = getattr(journal, "_committed_epoch", None)
    if (
        isinstance(committed, tuple)
        and len(committed) == 3
        and isinstance(committed[0], str)
        and isinstance(committed[1], str)
        and committed[1]
        and isinstance(committed[2], int)
        and not isinstance(committed[2], bool)
    ):
        _advance_latest_relay_epoch(
            adapter,
            committed[1],
            journal_id=committed[0],
            epoch_ordinal=committed[2],
        )

    executor = getattr(adapter, "_executor", None)
    passed_epoch = native_epoch if isinstance(native_epoch, str) and native_epoch else None
    by_epoch = _get_relay_activity_map(adapter)

    if executor is None:
        if not is_abandoned_opted_awaiting_resume(adapter):
            return True, 0
        if passed_epoch is not None:
            entry = by_epoch.get(passed_epoch)
            if entry is None:
                return False, 0
            folded = _fold_relay_entry(entry, None, 0)
            _put_relay_epoch_entry(by_epoch, passed_epoch, folded)
            return False, folded[0]
        latest_epoch = getattr(adapter, "_latest_relay_epoch", None)
        target_key = latest_epoch if isinstance(latest_epoch, str) and latest_epoch else ""
        entry = by_epoch.get(target_key)
        if entry is None:
            return False, 0
        folded = _fold_relay_entry(entry, None, 0)
        _put_relay_epoch_entry(by_epoch, target_key, folded)
        return False, folded[0]

    current_epoch_raw = getattr(executor, "_native_epoch", None)
    executor_epoch = (
        current_epoch_raw if isinstance(current_epoch_raw, str) and current_epoch_raw else None
    )
    router = getattr(executor, "_agent_request_router", None)
    raw_count = _acp_relay.router_relay_activity_count(router)

    if passed_epoch is not None:
        if executor_epoch == passed_epoch:
            existing_order = getattr(executor, "_native_epoch_order", None)
            existing_jid = (
                existing_order[0]
                if isinstance(existing_order, tuple) and len(existing_order) == 2
                else None
            )
            order = _extract_epoch_order(existing_jid, epoch_ordinal)
            if order is not None:
                executor._native_epoch_order = order
                _advance_latest_relay_epoch(
                    adapter,
                    passed_epoch,
                    journal_id=order[0],
                    epoch_ordinal=order[1],
                )
            updated = _fold_relay_entry(by_epoch.get(passed_epoch), router, raw_count)
            _put_relay_epoch_entry(by_epoch, passed_epoch, updated)
            return False, updated[0] + updated[3]
        # Executor is unbound or already on a different epoch: read strictly passed_epoch
        # without attributing another epoch's router or mutating _latest_relay_epoch.
        entry = by_epoch.get(passed_epoch)
        return False, (entry[0] + entry[3]) if entry is not None else 0

    if executor_epoch is not None:
        exec_order = getattr(executor, "_native_epoch_order", None)
        if isinstance(exec_order, tuple) and len(exec_order) == 2:
            advanced = _advance_latest_relay_epoch(
                adapter,
                executor_epoch,
                journal_id=exec_order[0],
                epoch_ordinal=exec_order[1],
            )
        else:
            advanced = _advance_latest_relay_epoch(
                adapter,
                executor_epoch,
                allow_unordered_live=True,
            )
        updated = _fold_relay_entry(by_epoch.get(executor_epoch), router, raw_count)
        _put_relay_epoch_entry(by_epoch, executor_epoch, updated)
        if not advanced:
            latest = getattr(adapter, "_latest_relay_epoch", None)
            if isinstance(latest, str) and latest and latest != executor_epoch:
                latest_entry = by_epoch.get(latest)
                return False, (
                    latest_entry[0] + latest_entry[3]
                ) if latest_entry is not None else 0
        return False, updated[0] + updated[3]

    # Live executor has not bound its native_epoch yet (startup or mid-resume):
    # preserve any already-active epoch's watermark without mutating its router slot.
    latest_epoch = getattr(adapter, "_latest_relay_epoch", None)
    if isinstance(latest_epoch, str) and latest_epoch:
        entry = by_epoch.get(latest_epoch)
        return False, (entry[0] + entry[3]) if entry is not None else 0
    updated = _fold_relay_entry(by_epoch.get(""), router, raw_count)
    _put_relay_epoch_entry(by_epoch, "", updated)
    return False, updated[0] + updated[3]


async def abandoned_report_capabilities(adapter: Any, journal: Any) -> dict[str, object] | None:
    """Serve v3 report capabilities while an opted executor is abandoned awaiting resume."""
    if not is_abandoned_opted_awaiting_resume(adapter, journal):
        return None
    from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE
    from omnigent.runtime.harnesses.session_reports import SESSION_REPORT_FEATURES

    assert adapter._session_report_subscriber_generation is not None
    highest, acknowledged = await asyncio.to_thread(
        journal.snapshot,
        subscriber_generation=adapter._session_report_subscriber_generation,
    )
    source_status = adapter._session_report_status_payload(adapter._session_report_status())
    bound = await asyncio.to_thread(journal.bound_epoch)
    native_epoch = bound[0] if isinstance(bound, tuple) and bound else None
    journal_id, epoch_ordinal = await asyncio.to_thread(journal.identity_for_epoch, native_epoch)
    if isinstance(native_epoch, str) and native_epoch and epoch_ordinal is not None:
        _advance_latest_relay_epoch(
            adapter,
            native_epoch,
            journal_id=journal_id,
            epoch_ordinal=epoch_ordinal,
        )
    features = list(SESSION_REPORT_FEATURES)
    if getattr(adapter, "_relay_feature_supported", False):
        features.append(EXTENSION_RELAY_FEATURE)
    caps: dict[str, object] = {
        "protocol": "acp-session-reports",
        "version": 3,
        "features": features,
        "subscriber_generation": adapter._session_report_subscriber_generation,
        "journal_id": journal_id,
        "native_epoch": native_epoch,
        "epoch_ordinal": epoch_ordinal,
        "highest_sequence": highest,
        "acknowledged_sequence": acknowledged,
        "source_status": source_status,
    }
    _, relay_count = session_report_poll_state(
        adapter, native_epoch=native_epoch, epoch_ordinal=epoch_ordinal
    )
    if relay_count > 0:
        caps["relay_activity_count"] = relay_count
    return caps


def live_model_switch_capabilities(adapter: Any) -> dict[str, object]:
    """Report whether *adapter*'s live executor can switch models without respawning."""
    executor = adapter._executor
    ext_policy = getattr(executor, "_ext_policy", None) if executor is not None else None
    opted_session = bool(adapter._opted_epoch_seen or (ext_policy and ext_policy.grants))
    advertises_model_option = bool(
        executor is not None
        and getattr(executor, "_model_switch_supported", False)
        and (
            getattr(executor, "_model_config_option_id", None) is not None
            or bool(getattr(executor, "_session_model_ids", ()))
        )
    )
    payload: dict[str, object] = {
        "advertises_model_option": advertises_model_option,
        "opted_session": opted_session,
    }
    active_model = getattr(executor, "_active_model", None) if executor is not None else None
    if isinstance(active_model, str) and active_model:
        payload["active_model"] = active_model
    return payload


async def prepare_adapter_executor(adapter: Any, request: Any) -> Any:
    """Resolve any opted-session resume target and attach it to the adapter's executor."""
    from omnigent.runtime.harnesses._executor_adapter import InnerExecutorError

    try:
        resume_target = await resolve_adapter_resume_target(adapter, request)
    except AcpExtensionError as exc:
        raise InnerExecutorError(
            str(exc),
            code=exc.code,
            remediation=exc.remediation,
            diagnostics=exc.diagnostics,
        ) from exc
    executor = adapter._ensure_executor()
    executor._report_adapter_ref = _router_weakref(adapter)
    attach_resume_target(executor, resume_target)
    return executor


async def resolve_adapter_resume_target(adapter: Any, request: Any) -> ResumeTarget | None:
    """Resolve the opted-session resume target for an adapter turn, if any.

    Abandons a dead opted executor whose subprocess exited between turns so the
    replacement executor runs ``session/resume``. Fails closed with
    ``acp_extension_session_lost`` if a prior opted epoch was seen with no
    persisted session id anywhere.
    """
    if not getattr(request, "_acp_extensions", None):
        return None
    if should_abandon_dead_opted_executor(adapter._executor):
        adapter._abandon_executor(adapter._executor)
    if (
        adapter._executor is not None
        and getattr(adapter._executor, "_session_id", None) is not None
    ):
        return None
    cleanup = getattr(adapter, "_abandoned_executor_cleanup", None)
    if cleanup is not None:
        try:
            teardown_ok = await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise session_lost_error(
                f"prior ACP executor teardown failed before resume: {describe_exception(exc)}",
                attempted_resume=False,
                diagnostics=AcpExitDiagnostics(
                    phase="session_resume", reason_category="runner_lost"
                ).to_dict(),
            ) from exc
        if teardown_ok is not True:
            raise session_lost_error(
                "prior ACP executor teardown did not complete cleanly before resume.",
                attempted_resume=False,
                diagnostics=AcpExitDiagnostics(
                    phase="session_resume", reason_category="runner_lost"
                ).to_dict(),
            )

    target: ResumeTarget | None = None
    journal = adapter._session_report_journal
    if journal is not None:
        bound_fn = getattr(journal, "bound_epoch", None)
        if callable(bound_fn):
            try:
                bound: Any = await asyncio.to_thread(bound_fn)
            except Exception as exc:
                raise session_lost_error(
                    f"failed to read persisted ACP journal epoch: {describe_exception(exc)}",
                    attempted_resume=False,
                    diagnostics=AcpExitDiagnostics(
                        phase="report_channel", reason_category="runner_lost"
                    ).to_dict(),
                ) from exc
            if isinstance(bound, tuple) and len(bound) == 4:
                native_epoch, native_session_id, context_generation, next_ingress_sequence = bound
                target = ResumeTarget(
                    session_id=native_session_id,
                    native_epoch=native_epoch,
                    context_generation=context_generation,
                    next_ingress_sequence=next_ingress_sequence,
                )

    if target is None:
        opted_sid = getattr(adapter, "_opted_session_id", None)
        if isinstance(opted_sid, str) and opted_sid:
            target = ResumeTarget(session_id=opted_sid)

    if target is None:
        server_sid = getattr(request, "_acp_resume_session_id", None)
        if isinstance(server_sid, str) and server_sid:
            target = ResumeTarget(session_id=server_sid)

    if target is None:
        if getattr(adapter, "_opted_epoch_seen", False):
            raise session_lost_error(
                "no persisted session id was found to resume.",
                attempted_resume=False,
                diagnostics=AcpExitDiagnostics(
                    phase="session_resume", reason_category="runner_lost"
                ).to_dict(),
            )
        return None

    from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE

    report_features = getattr(request, "_standard_acp_report_features", None)
    if (
        journal is None
        or report_features is None
        or EXTENSION_RELAY_FEATURE not in report_features
    ):
        raise session_lost_error(
            "extension relay channel is unavailable to resume the session.",
            attempted_resume=False,
            diagnostics=AcpExitDiagnostics(
                phase="report_channel", reason_category="runner_lost"
            ).to_dict(),
        )
    return target


async def resolve_executor_resume_target(executor: Any) -> ResumeTarget | None:
    """Return the ``ResumeTarget`` when an opted executor must resume."""
    policy = getattr(executor, "_ext_policy", None)
    if policy is None or not policy.grants:
        return None
    if getattr(executor, "_session_id", None) is not None:
        return None
    target = getattr(executor, "_resume_target", None)
    if target is not None:
        return target
    sink = getattr(executor, "_session_report_sink", None)
    bound_fn = getattr(sink, "bound_epoch", None)
    if callable(bound_fn):
        bound: Any = await asyncio.to_thread(bound_fn)
        if isinstance(bound, tuple) and len(bound) == 4:
            native_epoch, native_session_id, context_generation, next_ingress_sequence = bound
            return ResumeTarget(
                session_id=native_session_id,
                native_epoch=native_epoch,
                context_generation=context_generation,
                next_ingress_sequence=next_ingress_sequence,
            )
    expected_sid = getattr(executor, "_expected_resume_session_id", None)
    if isinstance(expected_sid, str) and expected_sid:
        return ResumeTarget(session_id=expected_sid)
    return None


async def confirm_process_exit(proc: Any, *, terminate_timeout: float = 2.0) -> bool:
    """Terminate/kill *proc* and return True only when ``proc.returncode`` is observed."""
    if proc is None or getattr(proc, "returncode", None) is not None:
        return True
    term_wait = False
    try:
        _proc.terminate_tree(proc)
        term_wait = True
    except ProcessLookupError:
        term_wait = True
    except Exception:  # noqa: BLE001
        pass
    if term_wait:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), timeout=terminate_timeout)
        if getattr(proc, "returncode", None) is not None:
            return True

    kill_wait = False
    try:
        _proc.kill_tree(proc)
        kill_wait = True
    except ProcessLookupError:
        kill_wait = True
    except Exception:  # noqa: BLE001
        pass
    if kill_wait:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), timeout=1.0)
    return getattr(proc, "returncode", None) is not None


async def _cleanup_failed_resume_attempt(executor: Any) -> bool:
    """Tear down a failed startup/resume subprocess and return whether exit was confirmed."""
    pending = list(executor._pending.values())
    executor._pending.clear()
    for fut in pending:
        if not fut.done():
            fut.cancel()
    while not executor._queue.empty():
        with contextlib.suppress(asyncio.QueueEmpty):
            executor._queue.get_nowait()

    for attr in (
        "_report_failure_shutdown_task",
        "_session_action_failure_task",
        "_reader_task",
        "_stderr_task",
    ):
        task = getattr(executor, attr, None)
        if task is not None:
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
            setattr(executor, attr, None)

    exited = True
    proc = executor._proc
    if proc is not None:
        if proc.stdin is not None:
            with contextlib.suppress(Exception):
                proc.stdin.close()
        exited = await confirm_process_exit(proc, terminate_timeout=2.0)
        if exited:
            executor._proc = None

    executor._initialized = False
    executor._session_reports_negotiated = False
    executor._resume_supported = False
    executor._authenticated = False
    executor._auth_advertisement = {}
    executor._report_failure = None
    recent_stderr = getattr(executor, "_recent_stderr", None)
    if hasattr(recent_stderr, "clear"):
        recent_stderr.clear()
    if hasattr(executor, "_stderr_pem_label"):
        executor._stderr_pem_label = None
    if hasattr(executor, "_stderr_in_sensitive_header"):
        executor._stderr_in_sensitive_header = False
    return exited


async def _authenticate_and_retry_resume(
    executor: Any,
    resp: dict[str, Any],
    params: dict[str, Any],
    *,
    timeout: float,
) -> dict[str, Any]:
    """Authenticate once with an advertised headless method and retry ``session/resume``."""
    from omnigent.inner.acp_executor import (
        _AGENT_METHOD_AUTHENTICATE,
        _unattended_auth_method_id,
    )

    method_id = _unattended_auth_method_id(executor._auth_advertisement)
    if method_id is None:
        if executor._auth_advertisement.get("authMethods"):
            error = resp["error"]
            message = error.get("message", error) if isinstance(error, dict) else error
            raise session_lost_error(
                "ACP session/resume requires authentication, but the agent advertises "
                f"no headless auth method: {message}",
                attempted_resume=True,
                diagnostics=AcpExitDiagnostics(
                    phase="session_resume", reason_category="auth_expired"
                ).to_dict(),
            )
        return resp
    auth_resp = await executor._rpc(
        _AGENT_METHOD_AUTHENTICATE,
        {"methodId": method_id},
        timeout=timeout,
    )
    if "error" in auth_resp:
        detail = _format_rpc_error(auth_resp["error"])
        await _cleanup_failed_resume_attempt(executor)
        raise session_lost_error(
            f"ACP authenticate refused during session/resume: {detail}",
            attempted_resume=True,
            diagnostics=AcpExitDiagnostics(
                phase="session_resume", reason_category="auth_expired"
            ).to_dict(),
        )
    executor._authenticated = True
    return await executor._rpc(AGENT_METHOD_SESSION_RESUME, params, timeout=timeout)


def _format_rpc_error(error: object) -> str:
    if isinstance(error, Mapping):
        code = error.get("code")
        msg = error.get("message", error)
        if code is not None:
            return f"{msg} (code {code})"
        return str(msg)
    return str(error)


async def start_and_resume_session(
    executor: Any,
    target: ResumeTarget,
    *,
    max_attempts: int | None = None,
    backoff_seconds: Sequence[float] | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> str:
    """Start/initialize the ACP agent and resume *target* via ``session/resume``.

    - Unadvertised resume (older agent) fails immediately with
      ``acp_extension_session_lost`` and never calls ``session/new``.
    - A JSON-RPC error from ``session/resume`` is a definitive refusal and fails
      immediately with ``acp_extension_session_lost`` noting resume was attempted.
    - Transient startup/connect/EOF/timeout failures retry with bounded backoff;
      exhausted retries fail with ``acp_extension_session_lost`` noting resume
      was attempted.
    """
    from omnigent.inner.acp_executor import (
        _INIT_TIMEOUT_SECONDS,
        _is_auth_required_error,
        _SessionTranslationContext,
        _StandardSessionAssociation,
    )

    attempts = max(
        1,
        max_attempts
        if max_attempts is not None
        else getattr(executor, "_resume_max_attempts", DEFAULT_RESUME_MAX_ATTEMPTS),
    )
    delays = tuple(
        backoff_seconds
        if backoff_seconds is not None
        else getattr(executor, "_resume_backoff_seconds", DEFAULT_RESUME_BACKOFF_SECONDS)
    )
    sleep_fn = getattr(executor, "_resume_sleep", sleep)

    _acp_cfg.reset(executor)
    executor._resume_target = target
    executor._expected_resume_session_id = target.session_id

    # Phase 1: bounded retries cover strictly process start, initialize, and
    # transport failures before a JSON-RPC response from session/resume.
    resumed_result: object = None
    resumed = False
    for attempt in range(attempts):
        phase: AcpDiagnosticPhase = "pre_initialize"
        try:
            if executor._proc is None or executor._proc.returncode is not None:
                await executor._start_process()
            await executor._ensure_initialized()
            phase = "session_resume"

            if not getattr(executor, "_resume_supported", False):
                await _cleanup_failed_resume_attempt(executor)
                raise session_lost_error(
                    "ACP agent does not advertise session/resume; starting a fresh native "
                    "epoch is refused.",
                    attempted_resume=False,
                    diagnostics=AcpExitDiagnostics(
                        phase="session_resume",
                        reason_category="resume_unsupported",
                        attempts=attempt + 1,
                    ).to_dict(),
                )

            params: dict[str, Any] = {
                "sessionId": target.session_id,
                "cwd": executor._cwd,
                "mcpServers": executor._session_mcp_servers(),
            }
            resp = await executor._rpc(
                AGENT_METHOD_SESSION_RESUME, params, timeout=_INIT_TIMEOUT_SECONDS
            )
            if (
                "error" in resp
                and not executor._authenticated
                and _is_auth_required_error(resp["error"])
            ):
                resp = await _authenticate_and_retry_resume(
                    executor, resp, params, timeout=_INIT_TIMEOUT_SECONDS
                )
            if "error" in resp:
                detail = _format_rpc_error(resp["error"])
                await _cleanup_failed_resume_attempt(executor)
                raise session_lost_error(
                    f"agent refused session/resume: {detail}",
                    attempted_resume=True,
                    diagnostics=AcpExitDiagnostics(
                        phase="session_resume",
                        reason_category="resume_refused",
                        attempts=attempt + 1,
                    ).to_dict(),
                )

            result = resp.get("result", {})
            server_session_id = result.get("sessionId") if isinstance(result, dict) else None
            if server_session_id is not None and (
                not isinstance(server_session_id, str)
                or not server_session_id
                or server_session_id != target.session_id
            ):
                await _cleanup_failed_resume_attempt(executor)
                raise session_lost_error(
                    f"agent returned mismatched sessionId {server_session_id!r} "
                    f"(expected {target.session_id!r})",
                    attempted_resume=True,
                    diagnostics=AcpExitDiagnostics(
                        phase="session_resume",
                        reason_category="resume_refused",
                        attempts=attempt + 1,
                    ).to_dict(),
                )
            resumed_result = result
            resumed = True
            break
        except AcpExtensionError:
            await _cleanup_failed_resume_attempt(executor)
            raise
        except asyncio.CancelledError:
            await _cleanup_failed_resume_attempt(executor)
            raise
        except _TRANSIENT_RESUME_ERRORS as exc:
            try:
                exit_code, exit_signal, stderr_summary = await drain_and_snapshot_acp_exit(
                    executor, wait_briefly=not isinstance(exc, TimeoutError)
                )
            except asyncio.CancelledError:
                await _cleanup_failed_resume_attempt(executor)
                raise
            reason_category = classify_acp_exit_reason(
                phase=phase,
                exc=exc,
                stderr_summary=stderr_summary,
                exit_code=exit_code,
                exit_signal=exit_signal,
            )
            diagnostics = AcpExitDiagnostics(
                phase=phase,
                reason_category=reason_category,
                exit_code=exit_code,
                exit_signal=exit_signal,
                attempts=attempt + 1,
                stderr_summary=stderr_summary,
            ).to_dict()
            exited = await _cleanup_failed_resume_attempt(executor)
            if phase == "pre_initialize" and reason_category == "auth_expired":
                detail = stderr_summary or sanitize_acp_diagnostic_text(describe_exception(exc))
                raise session_lost_error(
                    f"ACP agent exited before initialize (auth expired): {detail}",
                    attempted_resume=True,
                    diagnostics=diagnostics,
                ) from exc
            if attempt + 1 < attempts:
                if not exited:
                    raise session_lost_error(
                        "prior ACP subprocess exit could not be confirmed before retry: "
                        f"{describe_exception(exc)}",
                        attempted_resume=True,
                        diagnostics=diagnostics,
                    ) from exc
                delay = delays[min(attempt, len(delays) - 1)] if delays else 0.0
                _logger.warning(
                    "acp[%s] session/resume attempt %d/%d failed transiently (%s); "
                    "retrying in %.2fs",
                    executor._config.name,
                    attempt + 1,
                    attempts,
                    describe_exception(exc),
                    delay,
                )
                if delay > 0:
                    await sleep_fn(delay)
                continue
            reason = f"resume failed after {attempts} attempt(s): {describe_exception(exc)}"
            if stderr_summary and stderr_summary not in reason:
                reason = f"{reason}; stderr: {stderr_summary}"
            raise session_lost_error(
                reason,
                attempted_resume=True,
                diagnostics=diagnostics,
            ) from exc
        except Exception as exc:
            try:
                exit_code, exit_signal, stderr_summary = await drain_and_snapshot_acp_exit(
                    executor, wait_briefly=False
                )
            except asyncio.CancelledError:
                await _cleanup_failed_resume_attempt(executor)
                raise
            reason_category = classify_acp_exit_reason(
                phase=phase,
                exc=exc,
                stderr_summary=stderr_summary,
                exit_code=exit_code,
                exit_signal=exit_signal,
            )
            diagnostics = AcpExitDiagnostics(
                phase=phase,
                reason_category=reason_category,
                exit_code=exit_code,
                exit_signal=exit_signal,
                attempts=attempt + 1,
                stderr_summary=stderr_summary,
            ).to_dict()
            await _cleanup_failed_resume_attempt(executor)
            reason = f"ACP handshake failed before session/resume: {describe_exception(exc)}"
            if stderr_summary and stderr_summary not in reason:
                reason = f"{reason}; stderr: {stderr_summary}"
            raise session_lost_error(
                reason,
                attempted_resume=True,
                diagnostics=diagnostics,
            ) from exc

    if not resumed:
        raise session_lost_error(
            "resume attempts exhausted.",
            attempted_resume=True,
            diagnostics=AcpExitDiagnostics(
                phase="session_resume", reason_category="startup_failed", attempts=attempts
            ).to_dict(),
        )

    # Phase 2: post-resume journal binding and executor setup run once and
    # never retry or send a second session/resume.
    session_id = target.session_id
    try:
        active_context_generation = (
            executor._active_session_action_origin[3]
            if executor._active_session_action_origin is not None
            else None
        )
        # Reuse the prior report epoch only when its context_generation matches
        # the active runner's bound action origin. After a runner relaunch
        # (new runner_id), context_generation changes; keep the resumed ACP
        # sessionId but open a new report native_epoch under the new context.
        reuse_existing_epoch = target.native_epoch is not None and (
            active_context_generation is None
            or target.context_generation is None
            or target.context_generation == active_context_generation
        )
        if reuse_existing_epoch:
            if isinstance(target.native_epoch, str) and target.native_epoch:
                sink = executor._session_report_sink
                reuse_jid: str | None = None
                reuse_ord: int | None = None
                identity_fn = getattr(sink, "identity_for_epoch", None)
                if callable(identity_fn):
                    try:
                        identity = await asyncio.to_thread(identity_fn, target.native_epoch)
                        if isinstance(identity, tuple) and len(identity) == 2:
                            reuse_jid, reuse_ord = identity
                    except (OSError, RuntimeError, ValueError):
                        pass
                if reuse_ord is None:
                    committed = getattr(sink, "_committed_epoch", None)
                    if (
                        isinstance(committed, tuple)
                        and len(committed) == 3
                        and committed[1] == target.native_epoch
                    ):
                        reuse_jid, reuse_ord = committed[0], committed[2]
                note_committed_native_epoch(
                    executor,
                    target.native_epoch,
                    journal_id=reuse_jid,
                    epoch_ordinal=reuse_ord,
                )
            else:
                executor._native_epoch = target.native_epoch
            executor._next_ingress_sequence = target.next_ingress_sequence
            executor._native_context_generation = (
                target.context_generation
                if target.context_generation is not None
                else active_context_generation
            )
        else:
            sink = executor._session_report_sink
            if sink is not None:
                native_epoch = secrets.token_urlsafe(24)
                await executor._call_report_sink(sink.begin_native_epoch, native_epoch)

                def _bind_and_record(epoch: str, sid: str) -> Any:
                    binding = sink.bind_native_session(epoch, sid)
                    bind_jid: str | None = None
                    bind_ord: int | None = None
                    committed = getattr(sink, "_committed_epoch", None)
                    if (
                        isinstance(committed, tuple)
                        and len(committed) == 3
                        and committed[1] == epoch
                    ):
                        bind_jid, bind_ord = committed[0], committed[2]
                    else:
                        identity_fn = getattr(sink, "identity_for_epoch", None)
                        if callable(identity_fn):
                            try:
                                identity = identity_fn(epoch)
                                if isinstance(identity, tuple) and len(identity) == 2:
                                    bind_jid, bind_ord = identity
                            except (OSError, RuntimeError, ValueError):
                                pass
                    note_committed_native_epoch(
                        executor,
                        epoch,
                        journal_id=bind_jid,
                        epoch_ordinal=bind_ord,
                    )
                    return binding

                await executor._call_report_sink(_bind_and_record, native_epoch, session_id)
            else:
                executor._native_epoch = None
            executor._next_ingress_sequence = 1
            executor._native_context_generation = active_context_generation

        executor._session_id = session_id
        executor._report_event_count = 0
        executor._next_child_request_invocation_id = 0
        executor._standard_associations.clear()
        executor._session_translation_contexts.clear()
        executor._root_tool_call_scopes.clear()
        executor._extension_negotiation_committed = False
        _acp_relay.reset_router(executor._agent_request_router)
        executor._session_reports_negotiated = executor._session_reports_enabled
        # Resumed session already holds conversation history and instructions;
        # prevent history replay and duplicate system-prompt injection.
        executor._system_prompt_sent = True
        executor._resume_target = None

        await journal_extension_negotiation(
            executor, executor._ext_policy, executor._extension_negotiation
        )
        if executor._standard_subagents_enabled:
            executor._standard_associations[session_id] = _StandardSessionAssociation(
                parent_session_id=None,
                association_source_id="",
                origin=executor._active_session_action_origin,
            )
            executor._session_translation_contexts[session_id] = _SessionTranslationContext()
        if isinstance(resumed_result, dict):
            executor._note_config_options(resumed_result.get("configOptions"))
            executor._note_session_models(resumed_result.get("models"))
        await _acp_cfg.after_session_new(executor, resumed_result)
        executor._initial_model = executor._active_model
        return session_id
    except AcpExtensionError:
        await _cleanup_failed_resume_attempt(executor)
        raise
    except asyncio.CancelledError:
        await _cleanup_failed_resume_attempt(executor)
        raise
    except Exception as exc:
        exit_code, exit_signal, stderr_summary = await drain_and_snapshot_acp_exit(
            executor, wait_briefly=False
        )
        reason_category = classify_acp_exit_reason(
            phase="session_resume",
            exc=exc,
            stderr_summary=stderr_summary,
            exit_code=exit_code,
            exit_signal=exit_signal,
        )
        await _cleanup_failed_resume_attempt(executor)
        raise session_lost_error(
            f"post-resume initialization failed: {describe_exception(exc)}",
            attempted_resume=True,
            diagnostics=AcpExitDiagnostics(
                phase="session_resume",
                reason_category=reason_category,
                exit_code=exit_code,
                exit_signal=exit_signal,
                stderr_summary=stderr_summary,
            ).to_dict(),
        ) from exc
