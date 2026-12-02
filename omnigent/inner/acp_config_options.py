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


@dataclass
class ConfigOptionState:
    """Per-executor ACP session config-option state."""

    options: list[dict[str, Any]] | None = None
    desired: dict[str, str] = field(default_factory=dict)
    results: dict[str, Outcome] = field(default_factory=dict)
    apply_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def note(self, options: object) -> list[dict[str, Any]] | None:
        """Store a verbatim copy of *options* when it is a list."""
        if not isinstance(options, list):
            return None
        copied = [dict(opt) if isinstance(opt, dict) else opt for opt in options]
        self.options = copied
        return copied

    def reset_session(self) -> None:
        """Clear per-session options and outcomes while preserving desired values."""
        self.options = None
        self.results.clear()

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
    options: list[dict[str, Any]],
    source: ConfigOptionsSource,
    results: Mapping[str, Outcome] | None,
) -> dict[str, Any]:
    """Build an ``observation.patch`` dict for ACP config options.

    ``config_option_results`` is attached only when ``source == "set_config_option"``.
    """
    patch: dict[str, Any] = {
        "config_options": list(options),
        "config_options_source": source,
    }
    if source == "set_config_option" and results is not None:
        patch["config_option_results"] = dict(results)
    return patch


async def _run_set_rpc(
    port: AcpClientPort,
    state: ConfigOptionState,
    session_id: str,
    config_id: str,
    value: str,
    send_set: SendSetFn,
    *,
    on_echo: OnEchoFn | None = None,
) -> Outcome:
    """Invoke ``session/set_config_option`` and update *state* from any echoed list."""
    try:
        response = await send_set(session_id, config_id, value)
    except (TimeoutError, RuntimeError, OSError) as exc:
        _logger.warning(
            "ACP session/set_config_option(%s=%r) failed: %s",
            config_id,
            value,
            exc,
        )
        return "rejected"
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
    async with state.apply_lock:
        for config_id, value, pre_outcome in plan:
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
                on_echo=on_echo,
            )
            state.results[config_id] = outcome
        if journal and port.report_identity_ready():
            await port.append_root_observation(
                observation_patch(state.options or [], "set_config_option", state.results),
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
) -> None:
    """Apply one live config option change and journal the confirmed options + outcome."""
    async with state.apply_lock:
        if port.root_session_id != session_id:
            return
        outcome = await _run_set_rpc(
            port,
            state,
            session_id,
            config_id,
            value,
            send_set,
            on_echo=on_echo,
        )
        state.results[config_id] = outcome
        if journal and port.report_identity_ready():
            try:
                await port.append_root_observation(
                    observation_patch(state.options or [], "set_config_option", state.results),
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
) -> bool:
    """Journal root ``config_option_update`` notifications for observed sessions.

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
    if update.get("sessionUpdate") != "config_option_update":
        return False
    noted = state.note(update.get("configOptions"))
    if noted is None:
        return False
    if on_echo is not None:
        on_echo(noted)
    if port.report_identity_ready():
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
        )
    )
    tasks: set[asyncio.Task[None]] = executor._detached_request_tasks
    tasks.add(task)
    task.add_done_callback(tasks.discard)


async def after_session_new(executor: Any, result: object) -> None:
    """Note ``session/new`` options, journal when observed, and apply desired values."""
    state = state_of(executor)
    observed = bool(getattr(executor, "_observation_enabled", False))
    raw_options = result.get("configOptions") if isinstance(result, Mapping) else None
    noted = state.note(raw_options)
    if observed and noted is not None and executor.report_identity_ready():
        await executor.append_root_observation(
            observation_patch(noted, "session_new", None),
            latch_on_failure=True,
        )
    session_id = executor.root_session_id
    if session_id is not None and state.desired:
        await apply_desired(
            executor,
            state,
            session_id,
            executor._send_set_config_option,
            journal=observed,
            on_echo=executor._note_config_options,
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


def reset(executor: Any) -> None:
    """Reset per-session config option state while keeping desired options."""
    state = getattr(executor, "_config_options", None)
    if isinstance(state, ConfigOptionState):
        state.reset_session()
