"""Tests for scaffold long-human-wait ceiling holds, settle reasons, and ACP tombstones."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time as _time
from typing import Any

import pytest

from omnigent.errors import ErrorCode, OmnigentError
from omnigent.runtime.harnesses import _scaffold
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
from omnigent.runtime.harnesses._scaffold import HarnessApp, TurnContext
from omnigent.server.schemas import (
    CompletedEvent,
    CreateResponseRequest,
    ElicitationRequestParams,
    ElicitationResolvedEvent,
    ElicitationResult,
    HeartbeatEvent,
    ResponseObject,
)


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


class _ElicitWaitHarness(HarnessApp):
    """Parks on ctx.elicit while emitting heartbeats until answered or cancelled."""

    def __init__(self, *, elicitation_id: str, hold_absolute: bool) -> None:
        super().__init__()
        self._elicitation_id = elicitation_id
        self._hold_absolute = hold_absolute
        self.parked = asyncio.Event()
        self.result: ElicitationResult | None = None

    async def run_turn(self, request: CreateResponseRequest, ctx: TurnContext) -> None:
        async def _pump_heartbeats() -> None:
            while True:
                await asyncio.sleep(0.005)
                ctx.emit(_heartbeat())

        hb_task = asyncio.create_task(_pump_heartbeats())
        try:
            elicit_task = asyncio.create_task(
                ctx.elicit(
                    self._elicitation_id,
                    ElicitationRequestParams(mode="form", message="Please answer"),
                    hold_absolute=self._hold_absolute,
                )
            )
            while self._elicitation_id not in ctx._pending_elicitations:
                await asyncio.sleep(0)
            self.parked.set()
            self.result = await elicit_task
            ctx.emit(CompletedEvent(type="response.completed", response=_response()))
        finally:
            hb_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await hb_task


@pytest.fixture()
def _tiny_budgets(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(_scaffold, "_TURN_IDLE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(_scaffold, "_TURN_ABSOLUTE_TIMEOUT_S", 0.15)
    return _scaffold


@pytest.mark.asyncio
async def test_absolute_ceiling_held_for_long_wait(_tiny_budgets: Any) -> None:
    """elicit(..., hold_absolute=True) holds the absolute ceiling open while parked."""
    app = _ElicitWaitHarness(elicitation_id="elicit_acp_long", hold_absolute=True)
    ctx = TurnContext(
        "resp_long",
        asyncio.Queue(),
        asyncio.Event(),
        on_acp_elicitation_settled=app._record_settled_acp_elicitation,
    )
    app._in_flight["resp_long"] = ctx
    task = asyncio.create_task(app._guarded_run_turn(_request(), ctx))
    await asyncio.wait_for(app.parked.wait(), timeout=1.0)
    assert ctx._long_human_waits == 1

    # Wait well past both the 0.05s idle window and the 0.15s absolute ceiling.
    await asyncio.sleep(0.35)  # custom-lint: disable=sleep-then-assert -- outlast 0.15s cap
    assert not task.done(), "hold_absolute=True must extend the absolute ceiling while parked"

    resolved = ctx._complete_elicitation(
        "elicit_acp_long", ElicitationResult(action="accept", content={"ok": True})
    )
    assert resolved
    await asyncio.wait_for(task, timeout=2.0)
    assert app.result == ElicitationResult(action="accept", content={"ok": True})
    assert ctx._long_human_waits == 0


@pytest.mark.asyncio
async def test_absolute_ceiling_still_applies_without_hold(_tiny_budgets: Any) -> None:
    """Default elicit (hold_absolute=False) still terminates at the absolute ceiling."""
    app = _ElicitWaitHarness(elicitation_id="elicit_plain", hold_absolute=False)
    ctx = TurnContext("resp_plain", asyncio.Queue(), asyncio.Event())
    app._in_flight["resp_plain"] = ctx
    task = asyncio.create_task(app._guarded_run_turn(_request(), ctx))
    await asyncio.wait_for(app.parked.wait(), timeout=1.0)
    assert ctx._long_human_waits == 0

    with pytest.raises(RuntimeError, match="absolute watchdog"):
        await asyncio.wait_for(task, timeout=2.0)
    assert ctx._long_human_waits == 0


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
    while "elicit_acp_interrupt" not in ctx._pending_elicitations:
        await asyncio.sleep(0)

    ctx.set_elicitation_settle_reason("elicit_acp_interrupt", None)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    resolved = _drain_resolved_event(queue)
    assert resolved.reason is None
    wire = json.loads(resolved.model_dump_json(exclude_none=True))
    assert "reason" not in wire


@pytest.mark.asyncio
@pytest.mark.parametrize("expected_reason", ["withdrawn", "agent_gone"])
async def test_settle_reason_explicit_values(expected_reason: str) -> None:
    """Explicit withdrawn and agent_gone reasons serialize onto the resolved event."""
    queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx = TurnContext("resp_reason", queue, asyncio.Event())
    eid = f"elicit_acp_{expected_reason}"
    task = asyncio.create_task(ctx.elicit(eid, ElicitationRequestParams(mode="form", message="q")))
    while eid not in ctx._pending_elicitations:
        await asyncio.sleep(0)

    ctx.set_elicitation_settle_reason(eid, expected_reason)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    resolved = _drain_resolved_event(queue)
    assert resolved.reason == expected_reason
    wire = json.loads(resolved.model_dump_json(exclude_none=True))
    assert wire["reason"] == expected_reason


@pytest.mark.asyncio
async def test_settle_reason_default_unanswered() -> None:
    """Without an override, a cancelled elicit emits reason="unanswered"."""
    queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx = TurnContext("resp_default", queue, asyncio.Event())
    task = asyncio.create_task(
        ctx.elicit("elicit_default", ElicitationRequestParams(mode="form", message="q"))
    )
    while "elicit_default" not in ctx._pending_elicitations:
        await asyncio.sleep(0)

    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    resolved = _drain_resolved_event(queue)
    assert resolved.reason == "unanswered"
    wire = json.loads(resolved.model_dump_json(exclude_none=True))
    assert wire["reason"] == "unanswered"


@pytest.mark.asyncio
async def test_acp_tombstone_set_is_bounded_to_256() -> None:
    """_settled_acp_elicitations evicts the oldest tombstone once past 256 entries."""
    app = _ElicitWaitHarness(elicitation_id="elicit_acp_0", hold_absolute=False)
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
