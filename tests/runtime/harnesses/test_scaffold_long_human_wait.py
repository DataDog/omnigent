"""Tests for scaffold long-human-wait ceiling holds, settle reasons, and ACP tombstones."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import time as _time
from collections.abc import Callable
from typing import Any

import pytest

from omnigent.errors import ErrorCode, OmnigentError
from omnigent.runtime.harnesses import _scaffold
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
from omnigent.runtime.harnesses._scaffold import HarnessApp, TurnContext
from omnigent.server.schemas import (
    CompletedEvent,
    CreateResponseRequest,
    ElicitationRequestEvent,
    ElicitationRequestParams,
    ElicitationResolvedEvent,
    ElicitationResult,
    HeartbeatEvent,
    ResponseObject,
)
from tests._helpers.polling import poll_until_async


def _response(status: str = "completed") -> ResponseObject:
    return ResponseObject(
        id="resp_test",
        status=status,
        model="test-model",
        created_at=int(_time.time()),
    )


def _request() -> CreateResponseRequest:
    return CreateResponseRequest.model_validate(
        {"model": "test-model", "input": [{"type": "message", "role": "user", "content": "hi"}]}
    )


def _heartbeat() -> HeartbeatEvent:
    return HeartbeatEvent(
        type="response.heartbeat",
        server_time=_time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
        last_event_seq=0,
    )


class _VirtualTimerHandle:
    """Minimal asyncio.TimerHandle stand-in driven by _VirtualClock."""

    def __init__(
        self,
        when: float,
        callback: Callable[..., Any],
        args: tuple[Any, ...],
        context: contextvars.Context | None,
    ) -> None:
        self.when = when
        self.callback = callback
        self.args = args
        self.context = context
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def cancelled(self) -> bool:
        return self._cancelled


class _VirtualClock:
    """Deterministic loop clock driving real asyncio.timeout watchdogs without sleeps."""

    def __init__(self, loop: asyncio.AbstractEventLoop, monkeypatch: pytest.MonkeyPatch) -> None:
        self._now = 1_000.0
        self._timers: list[_VirtualTimerHandle] = []
        monkeypatch.setattr(loop, "time", self.time)
        monkeypatch.setattr(loop, "call_at", self.call_at)

    def time(self) -> float:
        return self._now

    def call_at(
        self,
        when: float,
        callback: Callable[..., Any],
        *args: Any,
        context: contextvars.Context | None = None,
    ) -> _VirtualTimerHandle:
        handle = _VirtualTimerHandle(when, callback, args, context)
        self._timers.append(handle)
        return handle

    async def advance(self, seconds: float) -> None:
        """Advance virtual time by *seconds* and fire due timers in order."""
        target = self._now + seconds
        while True:
            due = [h for h in self._timers if not h.cancelled() and h.when <= target]
            if not due:
                break
            due.sort(key=lambda h: h.when)
            nxt = due[0]
            self._timers.remove(nxt)
            self._now = max(self._now, nxt.when)
            if nxt.context is not None:
                nxt.context.run(nxt.callback, *nxt.args)
            else:
                nxt.callback(*nxt.args)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
        self._now = target
        await asyncio.sleep(0)


async def _yield_until(predicate: Callable[[], object], *, max_ticks: int = 50) -> None:
    """Bounded zero-sleep yield loop for virtual-clock tests."""
    for _ in range(max_ticks):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError(f"condition not met within {max_ticks} loop ticks")


class _SequenceElicitHarness(HarnessApp):
    """Parks on a sequence of ctx.elicit calls so tests can drive heartbeats deterministically."""

    def __init__(self, steps: list[tuple[str, bool]]) -> None:
        super().__init__()
        self._steps = steps
        self.results: list[ElicitationResult] = []

    async def run_turn(self, request: CreateResponseRequest, ctx: TurnContext) -> None:
        for elicitation_id, hold_absolute in self._steps:
            result = await ctx.elicit(
                elicitation_id,
                ElicitationRequestParams(mode="form", message="Please answer"),
                hold_absolute=hold_absolute,
            )
            self.results.append(result)
        ctx.emit(CompletedEvent(type="response.completed", response=_response()))

    def _build_terminal_event(self, ctx: TurnContext) -> dict[str, Any]:
        return {
            "type": "response.completed",
            "response": {"id": "resp_test", "status": "completed"},
        }


@pytest.fixture()
async def _controlled_watchdog(monkeypatch: pytest.MonkeyPatch) -> _VirtualClock:
    """Install a deterministic loop clock with 10s idle and 30s absolute budgets."""
    monkeypatch.setattr(_scaffold, "_TURN_IDLE_TIMEOUT_S", 10.0)
    monkeypatch.setattr(_scaffold, "_TURN_ABSOLUTE_TIMEOUT_S", 30.0)
    monkeypatch.setattr(_scaffold, "_WEDGED_TURN_RECOVERY_RETRIES", 0)
    return _VirtualClock(asyncio.get_running_loop(), monkeypatch)


@pytest.mark.asyncio
async def test_absolute_ceiling_held_for_long_wait(
    _controlled_watchdog: _VirtualClock,
) -> None:
    """hold_absolute=True keeps the turn alive past the absolute ceiling on heartbeats."""
    clock = _controlled_watchdog
    app = _SequenceElicitHarness([("elicit_acp_long", True)])
    ctx = TurnContext(
        "resp_long",
        asyncio.Queue(),
        asyncio.Event(),
        on_acp_elicitation_settled=app._record_settled_acp_elicitation,
    )
    app._in_flight["resp_long"] = ctx
    task = asyncio.create_task(app._guarded_run_turn(_request(), ctx))
    try:
        await _yield_until(lambda: "elicit_acp_long" in ctx._pending_elicitations)
        assert ctx._long_human_waits == 1

        # Step 9 x 5s = 45s (> 30s absolute ceiling and > 10s idle window) with heartbeats.
        for _ in range(9):
            await clock.advance(5.0)
            ctx.emit(_heartbeat())
        assert not task.done(), "hold_absolute=True must extend the absolute ceiling while parked"

        resolved = ctx._complete_elicitation(
            "elicit_acp_long", ElicitationResult(action="accept", content={"ok": True})
        )
        assert resolved
        await _yield_until(task.done)
        assert task.done()
        await task
        assert app.results == [ElicitationResult(action="accept", content={"ok": True})]
        assert ctx._long_human_waits == 0
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_absolute_ceiling_still_applies_without_hold(
    _controlled_watchdog: _VirtualClock,
) -> None:
    """Default hold_absolute=False keeps the absolute ceiling intact during heartbeats."""
    clock = _controlled_watchdog
    app = _SequenceElicitHarness([("elicit_plain", False)])
    ctx = TurnContext("resp_plain", asyncio.Queue(), asyncio.Event())
    app._in_flight["resp_plain"] = ctx
    task = asyncio.create_task(app._guarded_run_turn(_request(), ctx))
    try:
        await _yield_until(lambda: "elicit_plain" in ctx._pending_elicitations)
        assert ctx._long_human_waits == 0

        # Heartbeats hold the 10s idle window through t=25s, but not the 30s absolute cap.
        for _ in range(5):
            await clock.advance(5.0)
            ctx.emit(_heartbeat())
        assert not task.done()

        await clock.advance(5.0)
        await _yield_until(task.done)
        assert task.done()
        with pytest.raises(RuntimeError, match="absolute watchdog"):
            await task
        assert ctx._long_human_waits == 0
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_early_held_wait_does_not_shorten_absolute_ceiling(
    _controlled_watchdog: _VirtualClock,
) -> None:
    """A brief early hold_absolute=True wait must never shorten the original absolute ceiling."""
    clock = _controlled_watchdog
    app = _SequenceElicitHarness(
        [
            ("elicit_acp_brief", True),
            ("elicit_plain_after", False),
        ]
    )
    ctx = TurnContext(
        "resp_transition",
        asyncio.Queue(),
        asyncio.Event(),
        on_acp_elicitation_settled=app._record_settled_acp_elicitation,
    )
    app._in_flight["resp_transition"] = ctx
    task = asyncio.create_task(app._guarded_run_turn(_request(), ctx))
    try:
        await _yield_until(lambda: "elicit_acp_brief" in ctx._pending_elicitations)
        assert ctx._long_human_waits == 1

        # At t=1s, now + idle_timeout = 11s < 30s original absolute deadline.
        await clock.advance(1.0)
        ctx.emit(_heartbeat())
        assert ctx._complete_elicitation("elicit_acp_brief", ElicitationResult(action="accept"))

        await _yield_until(lambda: "elicit_plain_after" in ctx._pending_elicitations)
        assert ctx._long_human_waits == 0

        # Advance past t=11s through t=26s with heartbeats: the turn must stay alive until t=30s.
        for _ in range(5):
            await clock.advance(5.0)
            ctx.emit(_heartbeat())
        assert not task.done(), "early held wait must not shorten the 30s absolute ceiling to 11s"

        # Reaching t=30s trips the original absolute ceiling.
        await clock.advance(4.0)
        await _yield_until(task.done)
        assert task.done()
        with pytest.raises(RuntimeError, match="absolute watchdog"):
            await task
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_disabled_absolute_watchdog_stays_disabled_after_held_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With _TURN_ABSOLUTE_TIMEOUT_S=0, a held wait must not arm the disabled absolute cap."""
    monkeypatch.setattr(_scaffold, "_TURN_IDLE_TIMEOUT_S", 10.0)
    monkeypatch.setattr(_scaffold, "_TURN_ABSOLUTE_TIMEOUT_S", 0.0)
    monkeypatch.setattr(_scaffold, "_WEDGED_TURN_RECOVERY_RETRIES", 0)
    clock = _VirtualClock(asyncio.get_running_loop(), monkeypatch)
    app = _SequenceElicitHarness(
        [
            ("elicit_acp_brief", True),
            ("elicit_plain_after", False),
        ]
    )
    ctx = TurnContext(
        "resp_disabled_cap",
        asyncio.Queue(),
        asyncio.Event(),
        on_acp_elicitation_settled=app._record_settled_acp_elicitation,
    )
    app._in_flight["resp_disabled_cap"] = ctx
    task = asyncio.create_task(app._guarded_run_turn(_request(), ctx))
    try:
        await _yield_until(lambda: "elicit_acp_brief" in ctx._pending_elicitations)
        await clock.advance(1.0)
        ctx.emit(_heartbeat())
        assert ctx._complete_elicitation("elicit_acp_brief", ElicitationResult(action="accept"))

        await _yield_until(lambda: "elicit_plain_after" in ctx._pending_elicitations)
        assert ctx._long_human_waits == 0

        # Advance 50s (far past idle=10s) with heartbeats: disabled absolute cap must not fire.
        for _ in range(10):
            await clock.advance(5.0)
            ctx.emit(_heartbeat())
        assert not task.done(), "held wait must not re-arm a disabled absolute watchdog"

        assert ctx._complete_elicitation("elicit_plain_after", ElicitationResult(action="accept"))
        await _yield_until(task.done)
        assert task.done()
        await task
        assert app.results == [
            ElicitationResult(action="accept"),
            ElicitationResult(action="accept"),
        ]
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def _drain_resolved_event(queue: asyncio.Queue[Any]) -> ElicitationResolvedEvent:
    events: list[ElicitationResolvedEvent] = []
    while not queue.empty():
        item = queue.get_nowait()
        if isinstance(item, ElicitationResolvedEvent):
            events.append(item)
    assert len(events) == 1, f"expected one ElicitationResolvedEvent, got {events!r}"
    return events[0]


@pytest.mark.asyncio
async def test_settle_reason_explicit_none_omits_reason_key() -> None:
    """An explicit None settle reason suppresses the default unanswered key."""
    queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx = TurnContext("resp_none", queue, asyncio.Event())
    task = asyncio.create_task(
        ctx.elicit("elicit_acp_interrupt", ElicitationRequestParams(mode="form", message="q"))
    )
    try:
        await poll_until_async(
            lambda: "elicit_acp_interrupt" in ctx._pending_elicitations,
            timeout_s=2.0,
            interval_s=0.005,
        )
        ctx.set_elicitation_settle_reason("elicit_acp_interrupt", None)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    resolved = _drain_resolved_event(queue)
    assert resolved.action == "cancel"
    assert resolved.reason is None
    wire = json.loads(resolved.model_dump_json(exclude_none=True))
    assert wire["action"] == "cancel"
    assert "reason" not in wire


@pytest.mark.asyncio
@pytest.mark.parametrize("expected_reason", ["withdrawn", "agent_gone"])
async def test_settle_reason_explicit_values(expected_reason: str) -> None:
    """Explicit withdrawn and agent_gone reasons serialize onto the resolved event."""
    queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx = TurnContext("resp_reason", queue, asyncio.Event())
    eid = f"elicit_acp_{expected_reason}"
    task = asyncio.create_task(ctx.elicit(eid, ElicitationRequestParams(mode="form", message="q")))
    try:
        await poll_until_async(
            lambda: eid in ctx._pending_elicitations,
            timeout_s=2.0,
            interval_s=0.005,
        )
        ctx.set_elicitation_settle_reason(eid, expected_reason)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    resolved = _drain_resolved_event(queue)
    assert resolved.action is None
    assert resolved.reason == expected_reason
    wire = json.loads(resolved.model_dump_json(exclude_none=True))
    assert "action" not in wire
    assert wire["reason"] == expected_reason


@pytest.mark.asyncio
async def test_settle_reason_default_unanswered() -> None:
    """Without an override, a cancelled elicit emits reason="unanswered"."""
    queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx = TurnContext("resp_default", queue, asyncio.Event())
    task = asyncio.create_task(
        ctx.elicit("elicit_default", ElicitationRequestParams(mode="form", message="q"))
    )
    try:
        await poll_until_async(
            lambda: "elicit_default" in ctx._pending_elicitations,
            timeout_s=2.0,
            interval_s=0.005,
        )
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    resolved = _drain_resolved_event(queue)
    assert resolved.action is None
    assert resolved.reason == "unanswered"
    wire = json.loads(resolved.model_dump_json(exclude_none=True))
    assert "action" not in wire
    assert wire["reason"] == "unanswered"


@pytest.mark.asyncio
async def test_interrupt_runs_executor_before_cancelling_elicit() -> None:
    """_handle_interrupt_event lets interrupt_session record None settle reason first."""
    queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx = TurnContext("resp_interrupt_order", queue, asyncio.Event())
    eid = "elicit_acp_interrupt_order"
    saw_pending_during_interrupt = False

    class _RecordingInterruptExecutor:
        async def interrupt_session(self, session_key: str) -> bool:
            nonlocal saw_pending_during_interrupt
            assert session_key == "sk_int"
            saw_pending_during_interrupt = eid in ctx._pending_elicitations
            ctx.set_elicitation_settle_reason(eid, None)
            return True

    executor = _RecordingInterruptExecutor()
    adapter = ExecutorAdapter(executor_factory=lambda: executor, session_key="sk_int")
    adapter._executor = executor  # type: ignore[assignment]
    adapter._in_flight["resp_interrupt_order"] = ctx

    elicit_task = asyncio.create_task(
        ctx.elicit(eid, ElicitationRequestParams(mode="form", message="Confirm"))
    )
    try:
        await poll_until_async(
            lambda: eid in ctx._pending_elicitations,
            timeout_s=2.0,
            interval_s=0.005,
        )
        resp = await adapter._handle_interrupt_event()
        assert resp.status_code == 204
        assert saw_pending_during_interrupt
        assert ctx.cancelled.is_set()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(elicit_task, timeout=2.0)
    finally:
        if not elicit_task.done():
            elicit_task.cancel()
        await asyncio.gather(elicit_task, return_exceptions=True)

    resolved = _drain_resolved_event(queue)
    assert resolved.action == "cancel"
    assert resolved.reason is None
    wire = json.loads(resolved.model_dump_json(exclude_none=True))
    assert wire["action"] == "cancel"
    assert "reason" not in wire


@pytest.mark.asyncio
async def test_interrupt_still_cancels_on_executor_error_and_404s_when_idle() -> None:
    """_handle_interrupt_event cancels the turn even if interrupt_session raises, and 404s idle."""
    called: list[str] = []

    class _FailingInterruptExecutor:
        async def interrupt_session(self, session_key: str) -> bool:
            called.append(session_key)
            raise RuntimeError("boom")

    executor = _FailingInterruptExecutor()
    adapter = ExecutorAdapter(executor_factory=lambda: executor, session_key="sk_err")
    adapter._executor = executor  # type: ignore[assignment]

    # Idle (no in-flight turn): 404 without calling interrupt_session.
    with pytest.raises(OmnigentError) as idle_exc:
        await adapter._handle_interrupt_event()
    assert idle_exc.value.code == ErrorCode.NOT_FOUND
    assert called == []

    # Active turn: interrupt_session raises, yet base interrupt still cancels the turn.
    ctx = TurnContext("resp_err", asyncio.Queue(), asyncio.Event())
    adapter._in_flight["resp_err"] = ctx
    with pytest.raises(RuntimeError, match="boom"):
        await adapter._handle_interrupt_event()
    assert called == ["sk_err"]
    assert ctx.cancelled.is_set()


@pytest.mark.asyncio
async def test_interrupt_returns_204_when_admitted_turn_finishes_during_interrupt_session() -> (
    None
):
    """An admitted turn completing while interrupt_session awaits still returns 204."""
    ctx_a = TurnContext("resp_a", asyncio.Queue(), asyncio.Event())

    class _CompletingTurnExecutor:
        async def interrupt_session(self, session_key: str) -> bool:
            assert session_key == "sk_finish"
            adapter._in_flight.pop("resp_a", None)
            adapter._active_turn_ctx = None
            return True

    executor = _CompletingTurnExecutor()
    adapter = ExecutorAdapter(executor_factory=lambda: executor, session_key="sk_finish")
    adapter._executor = executor  # type: ignore[assignment]
    adapter._in_flight["resp_a"] = ctx_a
    adapter._active_turn_ctx = ctx_a

    resp = await adapter._handle_interrupt_event()
    assert resp.status_code == 204
    assert not ctx_a.cancelled.is_set()


@pytest.mark.asyncio
async def test_interrupt_does_not_cancel_successor_turn_started_during_interrupt_session() -> None:
    """A successor turn B started while interrupt_session awaits is never cancelled."""
    ctx_a = TurnContext("resp_a", asyncio.Queue(), asyncio.Event())
    ctx_b = TurnContext("resp_b", asyncio.Queue(), asyncio.Event())
    eid_b = "elicit_acp_turn_b"
    elicit_b_task: asyncio.Task[ElicitationResult] | None = None

    class _TurnSwapExecutor:
        async def interrupt_session(self, session_key: str) -> bool:
            nonlocal elicit_b_task
            assert session_key == "sk_swap"
            adapter._in_flight.pop("resp_a", None)
            adapter._in_flight["resp_b"] = ctx_b
            adapter._active_turn_ctx = ctx_b
            elicit_b_task = asyncio.create_task(
                ctx_b.elicit(eid_b, ElicitationRequestParams(mode="form", message="Turn B"))
            )
            await poll_until_async(
                lambda: eid_b in ctx_b._pending_elicitations,
                timeout_s=2.0,
                interval_s=0.005,
            )
            return True

    executor = _TurnSwapExecutor()
    adapter = ExecutorAdapter(executor_factory=lambda: executor, session_key="sk_swap")
    adapter._executor = executor  # type: ignore[assignment]
    adapter._in_flight["resp_a"] = ctx_a
    adapter._active_turn_ctx = ctx_a

    try:
        resp = await adapter._handle_interrupt_event()
        assert resp.status_code == 204
        assert not ctx_b.cancelled.is_set()
        assert adapter._active_turn_ctx is ctx_b
        assert elicit_b_task is not None and not elicit_b_task.done()
        assert eid_b in ctx_b._pending_elicitations

        assert ctx_b._complete_elicitation(eid_b, ElicitationResult(action="accept"))
        result_b = await asyncio.wait_for(elicit_b_task, timeout=2.0)
        assert result_b == ElicitationResult(action="accept")
    finally:
        if elicit_b_task is not None and not elicit_b_task.done():
            elicit_b_task.cancel()
        if elicit_b_task is not None:
            await asyncio.gather(elicit_b_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_interrupt_cancels_admitted_turn_on_cancelled_error() -> None:
    """CancelledError from interrupt_session still cancels the turn and propagates."""
    ctx = TurnContext("resp_cancel_err", asyncio.Queue(), asyncio.Event())
    eid = "elicit_acp_cancel_err"

    class _CancelledInterruptExecutor:
        async def interrupt_session(self, session_key: str) -> bool:
            assert session_key == "sk_cancel_err"
            raise asyncio.CancelledError()

    executor = _CancelledInterruptExecutor()
    adapter = ExecutorAdapter(executor_factory=lambda: executor, session_key="sk_cancel_err")
    adapter._executor = executor  # type: ignore[assignment]
    adapter._in_flight["resp_cancel_err"] = ctx
    adapter._active_turn_ctx = ctx

    elicit_task = asyncio.create_task(
        ctx.elicit(eid, ElicitationRequestParams(mode="form", message="Confirm"))
    )
    try:
        await poll_until_async(
            lambda: eid in ctx._pending_elicitations,
            timeout_s=2.0,
            interval_s=0.005,
        )
        with pytest.raises(asyncio.CancelledError):
            await adapter._handle_interrupt_event()
        assert ctx.cancelled.is_set()
        assert adapter._active_turn_ctx is None
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(elicit_task, timeout=2.0)
    finally:
        if not elicit_task.done():
            elicit_task.cancel()
        await asyncio.gather(elicit_task, return_exceptions=True)


def test_elicitation_request_params_omits_unset_acp() -> None:
    """Legacy ElicitationRequestParams dumps omit acp when unset and include it when set."""
    legacy = ElicitationRequestParams(
        mode="form",
        message="Approve tool?",
        phase="pre_tool_use",
        policy_name="approve_shell_commands",
    )
    dumped = legacy.model_dump()
    assert "acp" not in dumped
    assert "acp" not in json.loads(legacy.model_dump_json())

    legacy_event = ElicitationRequestEvent(
        type="response.elicitation_request",
        elicitation_id="elicit_legacy_1",
        params=legacy,
    )
    event_dumped = legacy_event.model_dump()
    assert "acp" not in event_dumped["params"]
    assert set(event_dumped["params"].keys()) == {
        "mode",
        "message",
        "requestedSchema",
        "url",
        "phase",
        "policy_name",
        "content_preview",
        "target_session_id",
    }

    acp_meta = {"diag": {"requestId": 7, "sessionId": "s1"}}
    with_acp = ElicitationRequestParams(mode="form", message="Confirm", acp=acp_meta)
    assert with_acp.model_dump()["acp"] == acp_meta
    assert json.loads(with_acp.model_dump_json())["acp"] == acp_meta


@pytest.mark.asyncio
async def test_acp_tombstone_set_is_bounded_to_256() -> None:
    """_settled_acp_elicitations evicts the oldest tombstone once past 256 entries."""
    app = _SequenceElicitHarness([])
    for idx in range(260):
        app._record_settled_acp_elicitation(f"elicit_acp_{idx}")
    assert len(app._settled_acp_elicitations) == 256
    assert "elicit_acp_0" not in app._settled_acp_elicitations
    assert "elicit_acp_3" not in app._settled_acp_elicitations
    assert "elicit_acp_4" in app._settled_acp_elicitations
    assert "elicit_acp_259" in app._settled_acp_elicitations

    with pytest.raises(OmnigentError) as exc_info:
        await app._resolve_elicitation("elicit_acp_259", ElicitationResult(action="accept"))
    assert exc_info.value.code == ErrorCode.ELICITATION_ALREADY_RESOLVED
    assert exc_info.value.http_status == 409

    with pytest.raises(OmnigentError) as evicted_exc:
        await app._resolve_elicitation("elicit_acp_0", ElicitationResult(action="accept"))
    assert evicted_exc.value.code == ErrorCode.NOT_FOUND


@pytest.mark.asyncio
async def test_stable_form_elicitation_handler_forwards_hold_absolute() -> None:
    """_stable_form_elicitation_handler forwards hold_absolute and keeps default False."""
    captured: list[tuple[str, bool]] = []

    class _FakeCtx:
        async def elicit(
            self,
            elicitation_id: str,
            params: ElicitationRequestParams,
            *,
            hold_absolute: bool = False,
        ) -> ElicitationResult:
            captured.append((elicitation_id, hold_absolute))
            return ElicitationResult(action="accept")

    adapter = object.__new__(ExecutorAdapter)
    adapter._callback_context = lambda: _FakeCtx()  # type: ignore[method-assign,assignment]
    params = ElicitationRequestParams(
        mode="form",
        message="Choose",
        acp={"diag": {"requestId": 1, "sessionId": "s1"}},
    )
    assert params.acp == {"diag": {"requestId": 1, "sessionId": "s1"}}

    res_default = await adapter._stable_form_elicitation_handler("elicit_pi_1", params)
    res_held = await adapter._stable_form_elicitation_handler(
        "elicit_acp_1", params, hold_absolute=True
    )
    assert res_default.action == "accept"
    assert res_held.action == "accept"
    assert captured == [("elicit_pi_1", False), ("elicit_acp_1", True)]
