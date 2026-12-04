"""ACP session config-option state, planning, apply, and update journaling.

Isolates C3 config-option logic from ``acp_executor.py``: tracks verbatim
``SessionConfigOption`` payloads, computes desired-vs-advertised plans, applies
desired values via ``session/set_config_option`` after ``session/new`` and live
on demand, and journals root observation patches for ACP-observed sessions.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from omnigent.acp_extensions import advertised_option_values, find_config_option
from omnigent.inner.acp_model_options import (
    extract_model_config_option,
    merge_config_options_for_observation,
)
from omnigent.inner.acp_port import AcpClientPort

_logger = logging.getLogger(__name__)

_AGENT_METHOD_SET_CONFIG_OPTION = "session/set_config_option"
_CLIENT_NOTIFICATION_SESSION_UPDATE = "session/update"
_UPDATE_CONFIG_OPTION = "config_option_update"

Outcome = Literal[
    "applied",
    "already_set",
    "unknown_option",
    "unknown_value",
    "rejected",
]
ConfigOptionsSource = Literal["session_new", "set_config_option", "agent_update"]
SendSetFn = Callable[[str, str, str], Awaitable[dict[str, Any]]]
OnEchoFn = Callable[[list[dict[str, Any]]], Any]


class _OrderedRpcFuture(asyncio.Future[dict[str, Any]]):
    """Future that captures wire order synchronously when ``_read_stdout`` resolves it."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        on_wire_reply: Callable[[dict[str, Any]], None],
    ) -> None:
        super().__init__(loop=loop)
        self._on_wire_reply = on_wire_reply

    def set_result(self, result: dict[str, Any]) -> None:
        self._on_wire_reply(result)
        super().set_result(result)


@dataclass
class ConfigOptionState:
    """Per-executor ACP session config-option state."""

    options: list[dict[str, Any]] | None = None
    desired: dict[str, str] = field(default_factory=dict)
    results: dict[str, Outcome] = field(default_factory=dict)
    apply_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    journal_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    session_epoch: int = 0
    wire_seq: int = 0
    options_seq: int = 0
    last_model_seq: int = -1
    last_ordered_reply: tuple[int, int] | None = None
    startup_ready: bool = False
    pending_startup_updates: list[tuple[list[dict[str, Any]], Mapping[str, Any]]] = field(
        default_factory=list
    )
    staged_startup_ids: set[int] = field(default_factory=set)
    live_tasks: set[asyncio.Task[None]] = field(default_factory=set)

    def next_wire_seq(self) -> int:
        """Advance and return the monotonic wire arrival sequence."""
        self.wire_seq += 1
        return self.wire_seq

    def note_at(
        self,
        options: object,
        seq: int,
        *,
        preserve_unlisted: bool = False,
        known_model_id: str | None = None,
    ) -> list[dict[str, Any]] | None:
        """Store *options* if *seq* is not older than current state.

        When *preserve_unlisted* is True (``session/set_config_option`` echoes),
        merge with existing state so unlisted sibling options and omitted
        ``options`` arrays are preserved."""
        if not isinstance(options, list):
            return None
        if seq < self.options_seq:
            return None
        model_opt_id, _, _ = extract_model_config_option(options, known_option_id=known_model_id)
        if preserve_unlisted:
            merged = merge_config_options_for_observation(
                self.options,
                options,
                preserve_unlisted=True,
            )
            if merged is None:
                return None
            self.options = merged
            self.options_seq = seq
            if model_opt_id is not None:
                self.last_model_seq = max(self.last_model_seq, seq)
            return merged
        copied = [dict(opt) if isinstance(opt, dict) else opt for opt in options]
        self.options = copied
        self.options_seq = seq
        self.last_model_seq = max(self.last_model_seq, seq)
        return copied

    def note(
        self,
        options: object,
        *,
        preserve_unlisted: bool = False,
        known_model_id: str | None = None,
    ) -> list[dict[str, Any]] | None:
        """Store *options* at the next wire sequence."""
        if not isinstance(options, list):
            return None
        return self.note_at(
            options,
            self.next_wire_seq(),
            preserve_unlisted=preserve_unlisted,
            known_model_id=known_model_id,
        )

    def note_model_value(
        self,
        model: str,
        seq: int,
        *,
        known_model_id: str | None = None,
    ) -> bool:
        """Update the cached model option value after a no-echo model switch."""
        if self.options is None or seq < self.last_model_seq:
            return False
        model_opt_id, _, _ = extract_model_config_option(
            self.options, known_option_id=known_model_id
        )
        if model_opt_id is None:
            return False
        updated: list[dict[str, Any]] = []
        changed = False
        for opt in self.options:
            if isinstance(opt, dict) and opt.get("id") == model_opt_id:
                entry = dict(opt)
                entry["currentValue"] = model
                updated.append(entry)
                changed = True
            else:
                updated.append(dict(opt) if isinstance(opt, dict) else opt)
        if not changed:
            return False
        self.options = updated
        self.options_seq = max(self.options_seq, seq)
        self.last_model_seq = max(self.last_model_seq, seq)
        return True

    def reset_session(self) -> None:
        """Invalidate in-flight live applies and clear per-session state, keeping desired."""
        self.session_epoch += 1
        self.options = None
        self.options_seq = 0
        self.last_model_seq = -1
        self.last_ordered_reply = None
        self.startup_ready = False
        self.pending_startup_updates.clear()
        self.staged_startup_ids.clear()
        self.results.clear()
        for task in list(self.live_tasks):
            if not task.done():
                task.cancel()
        self.live_tasks.clear()

    def plan(self, desired: Mapping[str, str]) -> list[tuple[str, str | None, Outcome | None]]:
        """Classify each desired ``config_id -> value`` pair per ACP C3 rules (pure)."""
        steps: list[tuple[str, str | None, Outcome | None]] = []
        for config_id, value in desired.items():
            option = find_config_option(self.options, config_id)
            if option is None:
                steps.append((config_id, None, "unknown_option"))
                continue
            allowed = advertised_option_values(option)
            if allowed is not None and value not in allowed:
                steps.append((config_id, None, "unknown_value"))
                continue
            if option.get("currentValue") == value:
                steps.append((config_id, None, "already_set"))
                continue
            steps.append((config_id, value, None))
        return steps


def observation_patch(
    options: list[dict[str, Any]] | None,
    source: ConfigOptionsSource,
    results: Mapping[str, Outcome] | None,
) -> dict[str, Any]:
    """Build an ``observation.patch`` dict for ACP config options.

    ``config_options`` is omitted when *options* is ``None`` (preserving the
    distinction between unknown/unadvertised options and an explicitly empty
    list). ``config_option_results`` is attached only when
    ``source == "set_config_option"``.
    """
    patch: dict[str, Any] = {"config_options_source": source}
    if options is not None:
        patch["config_options"] = list(options)
    if source == "set_config_option" and results is not None:
        patch["config_option_results"] = dict(results)
    return patch


def _session_matches(
    port: AcpClientPort, state: ConfigOptionState, session_id: str, epoch: int
) -> bool:
    """Return True only when *session_id* and *epoch* are still the active session."""
    return state.session_epoch == epoch and port.root_session_id == session_id


def _can_use_ordered_rpc(port: Any, send_set: SendSetFn) -> bool:
    """True when *port* can dispatch ``session/set_config_option`` via ``_OrderedRpcFuture``."""
    from omnigent.inner.acp_executor import AcpExecutor

    is_unmodified_send = (
        getattr(send_set, "__self__", None) is port
        and getattr(send_set, "__func__", None) is AcpExecutor._send_set_config_option
    ) or bool(getattr(send_set, "_acp_cfg_ordered_wrapper", False))
    return (
        isinstance(port, AcpExecutor)
        and is_unmodified_send
        and getattr(getattr(port, "_rpc", None), "__func__", None) is AcpExecutor._rpc
        and isinstance(getattr(port, "_pending", None), dict)
        and callable(getattr(port, "_send", None))
    )


async def _dispatch_ordered_set_rpc(
    port: Any,
    state: ConfigOptionState,
    session_id: str,
    config_id: str,
    value: str,
    *,
    epoch: int,
    on_echo: OnEchoFn | None,
    record_reply_for_result: bool = False,
) -> tuple[dict[str, Any], int | None]:
    """Send ``session/set_config_option`` using ``_OrderedRpcFuture`` for stdout wire order."""
    from omnigent.inner import acp_executor as acp_exec_mod

    reply_seq: list[int] = []

    def _on_wire_reply(msg: dict[str, Any]) -> None:
        seq = state.next_wire_seq()
        reply_seq.append(seq)
        if not _session_matches(port, state, session_id, epoch):
            return
        if not isinstance(msg, Mapping) or "error" in msg:
            return
        result = msg.get("result")
        if record_reply_for_result and isinstance(result, Mapping):
            state.last_ordered_reply = (id(result), seq)
        echoed = result.get("configOptions") if isinstance(result, Mapping) else None
        known_model_id = getattr(port, "_model_config_option_id", None)
        noted = state.note_at(echoed, seq, preserve_unlisted=True, known_model_id=known_model_id)
        if noted is not None and isinstance(echoed, list) and on_echo is not None:
            # Pass only the raw echoed options so unlisted cached values (such as a
            # stale model entry) never overwrite the executor's live _active_model.
            on_echo(echoed)

    port._rpc_id += 1
    req_id = port._rpc_id
    loop = asyncio.get_running_loop()
    fut = _OrderedRpcFuture(loop, _on_wire_reply)
    port._pending[req_id] = fut
    timeout = float(acp_exec_mod._INIT_TIMEOUT_SECONDS)

    try:
        await port._send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": _AGENT_METHOD_SET_CONFIG_OPTION,
                "params": {
                    "sessionId": session_id,
                    "configId": config_id,
                    "value": value,
                },
            }
        )
        response = await asyncio.wait_for(fut, timeout=timeout)
    except TimeoutError as exc:
        raise TimeoutError(
            f"ACP agent {port._config.name!r} did not answer {_AGENT_METHOD_SET_CONFIG_OPTION} "
            f"within {timeout:g}s (command: {port._config.command!r})"
        ) from exc
    finally:
        port._pending.pop(req_id, None)
    return response, (reply_seq[0] if reply_seq else None)


def _install_ordered_send_set(executor: Any) -> None:
    """Wrap ``_send_set_config_option`` on an observed executor to stamp reader-arrival order."""
    from omnigent.inner.acp_executor import AcpExecutor

    current = getattr(executor, "_send_set_config_option", None)
    if not isinstance(executor, AcpExecutor) or current is None:
        return
    if getattr(current, "_acp_cfg_ordered_wrapper", False):
        return
    if (
        getattr(current, "__self__", None) is not executor
        or getattr(current, "__func__", None) is not AcpExecutor._send_set_config_option
    ):
        return

    async def _ordered_send_set(session_id: str, config_id: str, value: str) -> dict[str, Any]:
        if getattr(getattr(executor, "_rpc", None), "__func__", None) is not AcpExecutor._rpc:
            return await AcpExecutor._send_set_config_option(
                executor, session_id, config_id, value
            )
        state = state_of(executor)
        response, _ = await _dispatch_ordered_set_rpc(
            executor,
            state,
            session_id,
            config_id,
            value,
            epoch=state.session_epoch,
            on_echo=executor._note_config_options,
            record_reply_for_result=True,
        )
        return response

    _ordered_send_set._acp_cfg_ordered_wrapper = True  # type: ignore[attr-defined]
    executor._send_set_config_option = _ordered_send_set


async def _send_set_with_wire_order(
    port: Any,
    state: ConfigOptionState,
    session_id: str,
    config_id: str,
    value: str,
    send_set: SendSetFn,
    *,
    epoch: int,
    on_echo: OnEchoFn | None,
) -> tuple[dict[str, Any], int | None]:
    """Send ``session/set_config_option``, stamping exact stdout wire order when possible."""
    if not _can_use_ordered_rpc(port, send_set):
        response = await send_set(session_id, config_id, value)
        return response, None
    return await _dispatch_ordered_set_rpc(
        port,
        state,
        session_id,
        config_id,
        value,
        epoch=epoch,
        on_echo=on_echo,
    )


async def _run_set_rpc(
    port: AcpClientPort,
    state: ConfigOptionState,
    session_id: str,
    config_id: str,
    value: str,
    send_set: SendSetFn,
    *,
    epoch: int,
    on_echo: OnEchoFn | None = None,
) -> Outcome | None:
    """Invoke ``session/set_config_option`` and update *state* if still on the same epoch.

    Returns ``None`` when the session was reset or replaced while the RPC was in flight.
    """
    try:
        response, wire_reply_seq = await _send_set_with_wire_order(
            port,
            state,
            session_id,
            config_id,
            value,
            send_set,
            epoch=epoch,
            on_echo=on_echo,
        )
    except (TimeoutError, RuntimeError, OSError) as exc:
        if not _session_matches(port, state, session_id, epoch):
            return None
        _logger.warning(
            "ACP session/set_config_option(%s=%r) failed: %s",
            config_id,
            value,
            exc,
        )
        return "rejected"
    if not _session_matches(port, state, session_id, epoch):
        return None
    port.note_agent_activity()
    if not isinstance(response, Mapping) or "error" in response:
        err = response.get("error") if isinstance(response, Mapping) else response
        _logger.warning(
            "ACP session/set_config_option(%s=%r) rejected: %s",
            config_id,
            value,
            err,
        )
        return "rejected"
    if wire_reply_seq is None:
        result = response.get("result")
        echoed = result.get("configOptions") if isinstance(result, Mapping) else None
        known_model_id = getattr(port, "_model_config_option_id", None)
        noted = state.note(echoed, preserve_unlisted=True, known_model_id=known_model_id)
        if noted is not None and isinstance(echoed, list) and on_echo is not None:
            on_echo(echoed)
    return "applied"


async def apply_desired(
    port: AcpClientPort,
    state: ConfigOptionState,
    session_id: str,
    send_set: SendSetFn,
    *,
    journal: bool,
    on_echo: OnEchoFn | None = None,
) -> None:
    """Apply ``state.desired`` after ``session/new`` and journal outcomes when observed."""
    if not state.desired:
        return
    plan = state.plan(dict(state.desired))
    if not plan:
        return
    epoch = state.session_epoch
    async with state.apply_lock:
        if not _session_matches(port, state, session_id, epoch):
            return
        for config_id, value, pre_outcome in plan:
            if not _session_matches(port, state, session_id, epoch):
                return
            if pre_outcome is not None:
                state.results[config_id] = pre_outcome
                continue
            assert value is not None
            outcome = await _run_set_rpc(
                port,
                state,
                session_id,
                config_id,
                value,
                send_set,
                epoch=epoch,
                on_echo=on_echo,
            )
            if outcome is None or not _session_matches(port, state, session_id, epoch):
                return
            state.results[config_id] = outcome
        if (
            journal
            and _session_matches(port, state, session_id, epoch)
            and port.report_identity_ready()
        ):
            async with state.journal_lock:
                if (
                    _session_matches(port, state, session_id, epoch)
                    and port.report_identity_ready()
                ):
                    await port.append_root_observation(
                        observation_patch(state.options, "set_config_option", state.results),
                        latch_on_failure=True,
                    )


async def apply_single_config_option(
    port: AcpClientPort,
    state: ConfigOptionState,
    session_id: str,
    config_id: str,
    value: str,
    send_set: SendSetFn,
    *,
    journal: bool,
    on_echo: OnEchoFn | None = None,
    expected_epoch: int | None = None,
) -> None:
    """Apply one live config option change and journal the confirmed options + outcome."""
    epoch = state.session_epoch if expected_epoch is None else expected_epoch
    async with state.apply_lock:
        if not _session_matches(port, state, session_id, epoch):
            return
        outcome = await _run_set_rpc(
            port,
            state,
            session_id,
            config_id,
            value,
            send_set,
            epoch=epoch,
            on_echo=on_echo,
        )
        if outcome is None or not _session_matches(port, state, session_id, epoch):
            return
        state.results[config_id] = outcome
        if journal and port.report_identity_ready():
            try:
                async with state.journal_lock:
                    if (
                        _session_matches(port, state, session_id, epoch)
                        and port.report_identity_ready()
                    ):
                        await port.append_root_observation(
                            observation_patch(state.options, "set_config_option", state.results),
                            latch_on_failure=True,
                        )
            except Exception as exc:  # noqa: BLE001
                _logger.warning(
                    "Failed to journal ACP config_option result for %s: %s",
                    config_id,
                    exc,
                )


def _extract_root_config_update(
    session_id: str | None, message: Mapping[str, Any]
) -> list[Any] | None:
    """Return ``configOptions`` list if *message* is a root ``config_option_update``."""
    if session_id is None:
        return None
    params = message.get("params")
    if not isinstance(params, Mapping) or params.get("sessionId") != session_id:
        return None
    update = params.get("update")
    if not isinstance(update, Mapping):
        return None
    if update.get("sessionUpdate") != _UPDATE_CONFIG_OPTION:
        return None
    raw_options = update.get("configOptions")
    return raw_options if isinstance(raw_options, list) else None


async def handle_config_option_update(
    port: AcpClientPort,
    state: ConfigOptionState,
    session_id: str | None,
    message: Mapping[str, Any],
    *,
    on_echo: OnEchoFn | None = None,
    journal: bool = True,
) -> bool:
    """Note and optionally journal root ``config_option_update`` notifications.

    Returns ``True`` when the message was a root ``config_option_update`` with
    a valid ``configOptions`` list so the caller can avoid duplicate subagent
    journaling while still letting normal update translation run.
    """
    raw_options = _extract_root_config_update(session_id, message)
    if raw_options is None or session_id is None:
        return False
    if not state.startup_ready:
        # Stage live updates arriving while ``_ensure_session`` is still awaiting
        # negotiation journaling so ``after_session_new`` journals in causal order:
        # session_new -> pre-binding buffered updates -> staged live updates.
        copied = [dict(opt) if isinstance(opt, dict) else opt for opt in raw_options]
        state.pending_startup_updates.append((copied, message))
        state.staged_startup_ids.add(id(message))
        return True
    expected_epoch = state.session_epoch
    seq = state.next_wire_seq()
    noted = state.note_at(raw_options, seq)
    if noted is None:
        return False
    if on_echo is not None:
        on_echo(noted)
    if journal and port.report_identity_ready():
        async with state.journal_lock:
            if (
                _session_matches(port, state, session_id, expected_epoch)
                and port.report_identity_ready()
                and seq >= state.options_seq
            ):
                await port.append_root_observation(
                    observation_patch(noted, "agent_update", None),
                    latch_on_failure=True,
                )
    return True


def state_of(executor: Any) -> ConfigOptionState:
    """Return (or lazily attach) the executor's :class:`ConfigOptionState`."""
    state = getattr(executor, "_config_options", None)
    if not isinstance(state, ConfigOptionState):
        state = ConfigOptionState()
        executor._config_options = state
    return state


def set_desired(executor: Any, desired: Mapping[str, str]) -> None:
    """Merge *desired* config options onto *executor* without reapplying immediately."""
    state_of(executor).desired.update(desired)


def request_option(executor: Any, config_id: str, value: str) -> None:
    """Record a desired config option and schedule a live apply when a session is active."""
    state = state_of(executor)
    state.desired[config_id] = value
    session_id = executor.root_session_id
    if session_id is None or not state.startup_ready:
        return
    epoch = state.session_epoch
    task = asyncio.create_task(
        apply_single_config_option(
            executor,
            state,
            session_id,
            config_id,
            value,
            executor._send_set_config_option,
            journal=bool(getattr(executor, "_observation_enabled", False)),
            on_echo=executor._note_config_options,
            expected_epoch=epoch,
        )
    )
    state.live_tasks.add(task)
    task.add_done_callback(state.live_tasks.discard)
    tasks: set[asyncio.Task[None]] = executor._detached_request_tasks
    tasks.add(task)
    task.add_done_callback(tasks.discard)


def _pop_buffered_config_updates(
    executor: Any, session_id: str, staged_ids: set[int]
) -> tuple[list[list[Any]], set[int]]:
    """Synchronously remove pre-binding startup ``config_option_update`` frames."""
    queue = getattr(executor, "_queue", None)
    if not isinstance(queue, asyncio.Queue) or queue.empty():
        return [], set()
    buffered: list[Any] = []
    while not queue.empty():
        try:
            buffered.append(queue.get_nowait())
        except asyncio.QueueEmpty:
            break
    updates: list[list[Any]] = []
    popped_staged_ids: set[int] = set()
    kept: list[Any] = []
    for item in buffered:
        if (
            isinstance(item, Mapping)
            and item.get("method") == _CLIENT_NOTIFICATION_SESSION_UPDATE
            and (raw_opts := _extract_root_config_update(session_id, item)) is not None
        ):
            if id(item) in staged_ids:
                popped_staged_ids.add(id(item))
            else:
                updates.append(raw_opts)
            continue
        kept.append(item)
    for item in kept:
        queue.put_nowait(item)
    return updates, popped_staged_ids


async def after_session_new(executor: Any, result: object) -> None:
    """Note ``session/new`` options, drain startup updates (observed only), journal, and apply."""
    state = state_of(executor)
    observed = bool(getattr(executor, "_observation_enabled", False))
    session_id = executor.root_session_id
    epoch = state.session_epoch
    raw_options = result.get("configOptions") if isinstance(result, Mapping) else None
    noted_new = state.note_at(raw_options, 0)

    pre_binding_noted: list[list[dict[str, Any]]] = []
    if observed:
        _install_ordered_send_set(executor)
        staged_ids = set(state.staged_startup_ids)
        state.staged_startup_ids.clear()
        popped_staged_ids: set[int] = set()
        if session_id is not None:
            pre_binding_raw, popped_staged_ids = _pop_buffered_config_updates(
                executor, session_id, staged_ids
            )
            for raw_upd in pre_binding_raw:
                seq = state.next_wire_seq()
                noted_upd = state.note_at(raw_upd, seq)
                if noted_upd is not None:
                    executor._note_config_options(noted_upd)
                    pre_binding_noted.append(noted_upd)

        # Keep startup_ready=False until session_new, pre-binding updates, and any
        # staged live updates have been journaled in order under journal_lock.
        async with state.journal_lock:
            if (
                session_id is not None
                and noted_new is not None
                and _session_matches(executor, state, session_id, epoch)
                and executor.report_identity_ready()
            ):
                await executor.append_root_observation(
                    observation_patch(noted_new, "session_new", None),
                    latch_on_failure=True,
                )
            for noted_upd in pre_binding_noted:
                if (
                    session_id is not None
                    and _session_matches(executor, state, session_id, epoch)
                    and executor.report_identity_ready()
                ):
                    await executor.append_root_observation(
                        observation_patch(noted_upd, "agent_update", None),
                        latch_on_failure=True,
                    )
            while state.pending_startup_updates:
                batch = list(state.pending_startup_updates)
                state.pending_startup_updates.clear()
                state.staged_startup_ids.clear()
                if session_id is None or not _session_matches(executor, state, session_id, epoch):
                    break
                for raw_upd, staged_message in batch:
                    seq = state.next_wire_seq()
                    noted_upd = state.note_at(raw_upd, seq)
                    if noted_upd is None:
                        continue
                    executor._note_config_options(noted_upd)
                    if id(staged_message) not in popped_staged_ids:
                        _mark_noted(executor, staged_message)
                    if (
                        _session_matches(executor, state, session_id, epoch)
                        and executor.report_identity_ready()
                    ):
                        await executor.append_root_observation(
                            observation_patch(noted_upd, "agent_update", None),
                            latch_on_failure=True,
                        )
            if session_id is None or _session_matches(executor, state, session_id, epoch):
                state.startup_ready = True
    else:
        state.startup_ready = True

    if session_id is not None and state.desired:
        await apply_desired(
            executor,
            state,
            session_id,
            executor._send_set_config_option,
            journal=observed,
            on_echo=executor._note_config_options,
        )


async def after_model_override(
    executor: Any,
    session_id: str,
    result: object,
    *,
    fallback_model: str | None = None,
) -> None:
    """Journal echoed ``configOptions`` from warm ``_apply_model_override`` when observed."""
    if not getattr(executor, "_observation_enabled", False):
        return
    state = state_of(executor)
    epoch = state.session_epoch
    if not _session_matches(executor, state, session_id, epoch):
        return
    echoed = result.get("configOptions") if isinstance(result, Mapping) else None
    reply_seq: int | None = None
    if state.last_ordered_reply is not None and state.last_ordered_reply[0] == id(result):
        reply_seq = state.last_ordered_reply[1]
        state.last_ordered_reply = None
    known_model_id = getattr(executor, "_model_config_option_id", None)
    has_echoed_list = isinstance(echoed, list)
    if not has_echoed_list and fallback_model is None:
        return
    updated_fallback = False
    if has_echoed_list:
        if reply_seq is not None:
            # Reply was already stamped at reader arrival; keep any newer agent_update.
            state.note_at(echoed, reply_seq, preserve_unlisted=True, known_model_id=known_model_id)
            if state.options is not None and state.last_model_seq > reply_seq:
                executor._note_config_options(state.options)
        else:
            state.note(echoed, preserve_unlisted=True, known_model_id=known_model_id)
    if fallback_model is not None:
        target_seq = reply_seq if reply_seq is not None else state.next_wire_seq()
        if reply_seq is not None and state.last_model_seq > reply_seq:
            if state.options is not None:
                executor._note_config_options(state.options)
        else:
            updated_fallback = state.note_model_value(
                fallback_model, target_seq, known_model_id=known_model_id
            )
    if not has_echoed_list and not updated_fallback:
        return
    if state.options is None or not executor.report_identity_ready():
        return
    async with state.journal_lock:
        if (
            _session_matches(executor, state, session_id, epoch)
            and executor.report_identity_ready()
        ):
            await executor.append_root_observation(
                observation_patch(state.options, "set_config_option", state.results or None),
                latch_on_failure=True,
            )


def _mark_noted(executor: Any, message: Mapping[str, Any]) -> None:
    """Record *message* as noted so abnormal-exit/stale drains do not roll back caches."""
    noted_frames = getattr(executor, "_noted_config_option_updates", None)
    if isinstance(noted_frames, list) and not any(prev is message for prev in noted_frames):
        noted_frames.append(message)


def consume_noted(executor: Any, update: Mapping[str, Any]) -> bool:
    """Consume and return ``True`` when *update* belongs to an already-noted frame."""
    noted_frames = getattr(executor, "_noted_config_option_updates", None)
    if not isinstance(noted_frames, list) or not noted_frames:
        return False
    for idx, prev in enumerate(noted_frames):
        params = prev.get("params") if isinstance(prev, Mapping) else None
        prev_update = params.get("update") if isinstance(params, Mapping) else None
        if prev_update is update:
            del noted_frames[idx]
            return True
    return False


async def on_update(executor: Any, message: Mapping[str, Any]) -> bool:
    """Executor hook for root ``config_option_update`` notifications."""

    def _on_echo(options: object) -> None:
        executor._note_config_options(options)
        _mark_noted(executor, message)

    return await handle_config_option_update(
        executor,
        state_of(executor),
        executor.root_session_id,
        message,
        on_echo=_on_echo,
    )


METHODS = (set_desired, request_option)


def reset(executor: Any) -> None:
    """Reset per-session config option state while keeping desired options."""
    state = getattr(executor, "_config_options", None)
    if isinstance(state, ConfigOptionState):
        state.reset_session()
