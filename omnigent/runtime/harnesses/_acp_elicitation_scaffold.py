"""ACP form-elicitation scaffold helpers extracted from budgeted harness files.

Keeps long-human-wait ceiling holds, settle-reason resolution, bounded 409
tombstones, and snapshotted adapter interrupts out of the upstream-tracked
``_scaffold.py`` and ``_executor_adapter.py`` files.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import Response

from omnigent.errors import ErrorCode, OmnigentError

_DEFAULT_SETTLE_REASON = object()
_ACP_ELICITATION_PREFIX = "elicit_acp_"
_MAX_SETTLED_ACP_ELICITATIONS = 256


def init_turn_state(
    ctx: Any,
    on_acp_elicitation_settled: Callable[[str], None] | None,
) -> None:
    """Attach per-turn ACP elicitation settle-reason and long-wait state to *ctx*."""
    ctx._elicitation_settle_reasons = {}
    ctx._on_acp_elicitation_settled = on_acp_elicitation_settled
    ctx._long_human_waits = 0
    ctx._interrupted_executor = None


def mark_executor_interrupted(ctx: Any, executor: Any) -> None:
    """Record that *executor* has already been interrupted for *ctx*'s turn."""
    if ctx is not None:
        ctx._interrupted_executor = executor


def is_executor_interrupted(ctx: Any, executor: Any) -> bool:
    """Return True if *executor* was already interrupted for *ctx*'s turn."""
    return getattr(ctx, "_interrupted_executor", None) is executor


async def interrupt_executor_once(ctx: Any, executor: Any, session_key: str) -> bool:
    """Interrupt *executor* at most once per turn context, allowing retries after failure."""
    if is_executor_interrupted(ctx, executor):
        return False
    interrupted = bool(await executor.interrupt_session(session_key))
    if interrupted:
        mark_executor_interrupted(ctx, executor)
    return interrupted


def set_settle_reason(ctx: Any, elicitation_id: str, reason: str | None) -> None:
    """Record an explicit settle reason override for *elicitation_id* on *ctx*."""
    ctx._elicitation_settle_reasons[elicitation_id] = reason


def enter_elicit(ctx: Any, hold_absolute: bool) -> None:
    """Increment *ctx*'s long-human-wait counter when *hold_absolute* is set."""
    if hold_absolute:
        ctx._long_human_waits += 1


def leave_elicit(ctx: Any, hold_absolute: bool) -> None:
    """Decrement *ctx*'s long-human-wait counter when *hold_absolute* is set."""
    if hold_absolute:
        ctx._long_human_waits -= 1


def settle_elicit(
    ctx: Any,
    elicitation_id: str,
    result: Any,
    hold_absolute: bool,
) -> tuple[Any, Any]:
    """Finalize an elicitation wait and return ``(action, reason)`` for the resolved event."""
    if hold_absolute:
        ctx._long_human_waits -= 1
    if ctx._on_acp_elicitation_settled is not None:
        ctx._on_acp_elicitation_settled(elicitation_id)
    raw_reason: Any = ctx._elicitation_settle_reasons.pop(elicitation_id, _DEFAULT_SETTLE_REASON)
    reason: Any = (
        ("unanswered" if result is None else None)
        if raw_reason is _DEFAULT_SETTLE_REASON
        else raw_reason
    )
    action: Any = (
        result.action if result is not None else ("cancel" if raw_reason is None else None)
    )
    return action, reason


def hold_idle(
    ctx: Any,
    loop: Any,
    idle_wd: Any,
    absolute_wd: Any,
    idle_timeout: float,
) -> None:
    """Hold the idle watchdog and monotonically extend the absolute ceiling for long waits."""
    ctx_durable = getattr(ctx, "_durable_human_waits", 0) + getattr(ctx, "_long_human_waits", 0)
    now = loop.time()
    if not idle_wd.expired():
        idle_wd.reschedule(now + idle_timeout)
    absolute_deadline = absolute_wd.when()
    if (
        ctx_durable > 0
        and not absolute_wd.expired()
        and absolute_deadline is not None
        and absolute_deadline < now + idle_timeout
    ):
        absolute_wd.reschedule(now + idle_timeout)


def record_settled(settled: OrderedDict[str, None], elicitation_id: str) -> None:
    """Record a bounded FIFO tombstone for settled ``elicit_acp_`` elicitations."""
    if not elicitation_id.startswith(_ACP_ELICITATION_PREFIX):
        return
    settled.pop(elicitation_id, None)
    settled[elicitation_id] = None
    if len(settled) > _MAX_SETTLED_ACP_ELICITATIONS:
        settled.popitem(last=False)


def raise_if_settled(settled: OrderedDict[str, None], elicitation_id: str) -> None:
    """Raise 409 ``elicitation_already_resolved`` when *elicitation_id* has a tombstone."""
    if elicitation_id in settled:
        raise OmnigentError(
            f"elicitation {elicitation_id!r} was already resolved",
            code=ErrorCode.ELICITATION_ALREADY_RESOLVED,
        )


async def elicit_form(
    ctx: Any,
    elicitation_id: str,
    params: Any,
    hold_absolute: bool,
) -> Any:
    """Forward a form elicitation, passing ``hold_absolute`` only when truthy."""
    if hold_absolute:
        return await ctx.elicit(elicitation_id, params, hold_absolute=True)
    return await ctx.elicit(elicitation_id, params)


async def interrupt_adapter_session(
    adapter: Any,
    base_interrupt: Callable[[], Awaitable[Response]],
) -> Response:
    """Snapshot admitted turns, interrupt executor first, then cancel only admitted turns."""
    if not adapter._in_flight or adapter._executor is None:
        return await base_interrupt()
    targets = tuple(adapter._in_flight.items())
    target_ctxs = {ctx for _, ctx in targets}
    executor = adapter._executor
    try:
        if any(not is_executor_interrupted(ctx, executor) for _, ctx in targets):
            if await executor.interrupt_session(adapter._session_key):
                for _, ctx in targets:
                    mark_executor_interrupted(ctx, executor)
    finally:
        for response_id, ctx in targets:
            if adapter._in_flight.get(response_id) is ctx:
                ctx.cancelled.set()
                ctx._cancel_pending()
        if adapter._active_turn_ctx in target_ctxs:
            async with adapter._lock:
                if adapter._active_turn_ctx in target_ctxs:
                    adapter._active_turn_ctx = None
    return Response(status_code=204)
