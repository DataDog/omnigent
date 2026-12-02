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
    live_tasks: set[asyncio.Task[None]] = field(default_factory=set)

    def next_wire_seq(self) -> int:
        """Advance and return the monotonic wire arrival sequence."""
        self.wire_seq += 1
        return self.wire_seq

    def note_at(self, options: object, seq: int) -> list[dict[str, Any]] | None:
        """Store a verbatim copy of *options* if *seq* is not older than current state."""
        if not isinstance(options, list):
            return None
        if seq < self.options_seq:
            return None
        copied = [dict(opt) if isinstance(opt, dict) else opt for opt in options]
        self.options = copied
        self.options_seq = seq
        return copied

    def note(self, options: object) -> list[dict[str, Any]] | None:
        """Store a verbatim copy of *options* at the next wire sequence."""
        if not isinstance(options, list):
            return None
        return self.note_at(options, self.next_wire_seq())

    def reset_session(self) -> None:
        """Invalidate in-flight live applies and clear per-session state, keeping desired."""
        self.session_epoch += 1
        self.options = None
        self.options_seq = 0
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


def _is_default_executor_send_set(port: Any, send_set: SendSetFn) -> bool:
    """True when *send_set* and ``_rpc`` are unmodified ``AcpExecutor`` methods."""
    from omnigent.inner.acp_executor import AcpExecutor

    return (
        isinstance(port, AcpExecutor)
        and getattr(send_set, "__self__", None) is port
        and getattr(send_set, "__func__", None) is AcpExecutor._send_set_config_option
        and getattr(getattr(port, "_rpc", None), "__func__", None) is AcpExecutor._rpc
        and isinstance(getattr(port, "_pending", None), dict)
        and callable(getattr(port, "_send", None))
    )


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
    if not _is_default_executor_send_set(port, send_set):
        response = await send_set(session_id, config_id, value)
        return response, None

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
        echoed = result.get("configOptions") if isinstance(result, Mapping) else None
        noted = state.note_at(echoed, seq)
        if noted is not None and on_echo is not None:
            on_echo(noted)

    port._rpc_id += 1
    req_id = port._rpc_id
    loop = asyncio.get_running_loop()
    fut = _OrderedRpcFuture(loop, _on_wire_reply)
    port._pending[req_id] = fut
    timeout = float(acp_exec_mod._INIT_TIMEOUT_SECONDS)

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
    try:
        response = await asyncio.wait_for(fut, timeout=timeout)
    except TimeoutError as exc:
        port._pending.pop(req_id, None)
        raise TimeoutError(
            f"ACP agent {port._config.name!r} did not answer {_AGENT_METHOD_SET_CONFIG_OPTION} "
            f"within {timeout:g}s (command: {port._config.command!r})"
        ) from exc
    except asyncio.CancelledError:
        port._pending.pop(req_id, None)
        raise
    return response, (reply_seq[0] if reply_seq else None)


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
        noted = state.note(echoed)
        if noted is not None and on_echo is not None:
            on_echo(noted)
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
                if _session_matches(port, state, session_id, epoch):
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
                    if _session_matches(port, state, session_id, epoch):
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
    if session_id is None:
        return False
    params = message.get("params")
    if not isinstance(params, Mapping) or params.get("sessionId") != session_id:
        return False
    update = params.get("update")
    if not isinstance(update, Mapping):
        return False
    if update.get("sessionUpdate") != _UPDATE_CONFIG_OPTION:
        return False
    raw_options = update.get("configOptions")
    if not isinstance(raw_options, list):
        return False
    seq = state.next_wire_seq()
    noted = state.note_at(raw_options, seq)
    if noted is None:
        return False
    if on_echo is not None:
        on_echo(noted)
    if journal and port.report_identity_ready():
        async with state.journal_lock:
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
    if session_id is None:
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


async def _drain_buffered_config_updates(
    executor: Any,
    state: ConfigOptionState,
    session_id: str,
    *,
    observed: bool,
) -> None:
    """Consume startup ``config_option_update`` frames buffered before ``_session_id`` bound."""
    queue = getattr(executor, "_queue", None)
    if not isinstance(queue, asyncio.Queue) or queue.empty():
        return
    buffered: list[Any] = []
    while not queue.empty():
        try:
            buffered.append(queue.get_nowait())
        except asyncio.QueueEmpty:
            break
    kept: list[Any] = []
    for item in buffered:
        if (
            isinstance(item, Mapping)
            and item.get("method") == _CLIENT_NOTIFICATION_SESSION_UPDATE
            and await handle_config_option_update(
                executor,
                state,
                session_id,
                item,
                on_echo=executor._note_config_options,
                journal=observed,
            )
        ):
            continue
        kept.append(item)
    for item in kept:
        queue.put_nowait(item)


async def after_session_new(executor: Any, result: object) -> None:
    """Note ``session/new`` options, drain startup updates, journal, and apply desired values."""
    state = state_of(executor)
    observed = bool(getattr(executor, "_observation_enabled", False))
    raw_options = result.get("configOptions") if isinstance(result, Mapping) else None
    # ``session/new`` precedes any ``config_option_update`` (seq >= 1), so seq=0
    # never overwrites an update that arrived while binding/journaling negotiation.
    noted = state.note_at(raw_options, 0)
    if observed and noted is not None and executor.report_identity_ready():
        async with state.journal_lock:
            await executor.append_root_observation(
                observation_patch(noted, "session_new", None),
                latch_on_failure=True,
            )
    session_id = executor.root_session_id
    if session_id is not None:
        await _drain_buffered_config_updates(executor, state, session_id, observed=observed)
    if session_id is not None and state.desired:
        await apply_desired(
            executor,
            state,
            session_id,
            executor._send_set_config_option,
            journal=observed,
            on_echo=executor._note_config_options,
        )


async def after_model_override(executor: Any, session_id: str, result: object) -> None:
    """Journal echoed ``configOptions`` from warm ``_apply_model_override`` when observed."""
    if not getattr(executor, "_observation_enabled", False):
        return
    if executor.root_session_id != session_id:
        return
    echoed = result.get("configOptions") if isinstance(result, Mapping) else None
    if not isinstance(echoed, list):
        return
    state = state_of(executor)
    noted = state.note(echoed)
    if noted is None or not executor.report_identity_ready():
        return
    async with state.journal_lock:
        if executor.root_session_id == session_id:
            await executor.append_root_observation(
                observation_patch(state.options, "set_config_option", state.results or None),
                latch_on_failure=True,
            )


async def on_update(executor: Any, message: Mapping[str, Any]) -> bool:
    """Executor hook for root ``config_option_update`` notifications."""
    return await handle_config_option_update(
        executor,
        state_of(executor),
        executor.root_session_id,
        message,
        on_echo=executor._note_config_options,
    )


METHODS = (set_desired, request_option)


def reset(executor: Any) -> None:
    """Reset per-session config option state while keeping desired options."""
    state = getattr(executor, "_config_options", None)
    if isinstance(state, ConfigOptionState):
        state.reset_session()
