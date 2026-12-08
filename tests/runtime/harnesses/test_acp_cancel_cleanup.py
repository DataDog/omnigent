"""ACP response grace and single-cancel guarantees through interrupt and reap."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import AsyncMock, Mock, patch

import pytest

from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE
from omnigent.db.utils import generate_task_id
from omnigent.inner import acp_executor as acp
from omnigent.inner.acp_standard_subagents import REPORT_FEATURES
from omnigent.inner.executor import TextChunk, TurnCancelled, TurnComplete
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
from omnigent.runtime.harnesses._scaffold import MessageEvent, TurnContext
from omnigent.runtime.harnesses.session_reports import SessionReportJournal
from omnigent.server.schemas import CreateResponseRequest

_OPTED_EXTENSIONS = ("com.example/demo@1",)
_OPTED_REPORT_FEATURES = (*REPORT_FEATURES, EXTENSION_RELAY_FEATURE)

_AnswerMode = Literal["immediate", "delayed", "missing", "error"]
_TIMING_SLACK_SECONDS = 0.5


@dataclass
class _CancelScenario:
    events: list[tuple[str, float]]
    cancel_at: float
    logs_at_stdin: str
    prompt_id: int


@dataclass
class _AcpStdioHarness:
    adapter: ExecutorAdapter
    executor: acp.AcpExecutor
    process: Any
    events: list[tuple[str, float]]
    logs_at_stdin: list[str]
    init_messages: list[dict[str, Any]]
    prompt_messages: list[dict[str, Any]]
    cancel_messages: list[dict[str, Any]]
    prompt_ready: asyncio.Event
    session_new_received: asyncio.Event
    release_session_new: asyncio.Event
    cancel_drain_entered: asyncio.Event
    release_cancel_drain: asyncio.Event
    reset_prompt_ready: Callable[[], None]
    get_prompt_id: Callable[[], int | None]
    get_active_prompt_id: Callable[[], int | None]
    get_cancel_at: Callable[[], float | None]
    complete_active_prompt: Callable[[], None]
    cleanup_timers: Callable[[], None]


def _make_turn_ctx(*, opted: bool) -> TurnContext:
    ctx = TurnContext(
        response_id=generate_task_id(),
        session_id="conv_opted_cancel" if opted else None,
        event_queue=asyncio.Queue(),
        cancelled=asyncio.Event(),
    )
    if opted:
        ctx._session_action_origin_token = "tok-1"
        ctx._session_action_origin_generation = "gen-1"
        ctx._session_action_context_generation = "ctx-1"
    return ctx


async def _complete_and_await_turn(harness: _AcpStdioHarness, task: asyncio.Task[None]) -> None:
    harness.complete_active_prompt()
    journal = harness.adapter._session_report_journal
    if journal is None:
        await asyncio.wait_for(task, timeout=2)
        return
    deadline = asyncio.get_running_loop().time() + 2.0
    while not task.done():
        page = journal.get_after(0, subscriber_generation="sub-1")
        if page.exposed_through > 0:
            journal.ack(page.exposed_through, subscriber_generation="sub-1")
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError("timed out waiting for opted turn completion")
        await asyncio.sleep(0.01)
    await task


def _build_turn_request(
    text: str, *, opted: bool, instructions: str | None = None
) -> CreateResponseRequest:
    if not opted:
        return CreateResponseRequest(model="agent", input=text, instructions=instructions)
    payload: dict[str, Any] = {
        "type": "message",
        "role": "user",
        "content": text,
        "model": "agent",
        "_omnigent_acp_extensions": list(_OPTED_EXTENSIONS),
        "_omnigent_acp_report_features": list(_OPTED_REPORT_FEATURES),
    }
    if instructions is not None:
        payload["instructions"] = instructions
    return MessageEvent.model_validate(payload).to_create_request()


def _make_acp_stdio_harness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    caplog: pytest.LogCaptureFixture | None = None,
    opted: bool = False,
    answer: _AnswerMode = "immediate",
    exit_on_term: bool = True,
    hold_session_new: bool = False,
    pause_cancel_drain: bool = False,
    fail_first_cancel_before_write: bool = False,
) -> _AcpStdioHarness:
    """Create a real ExecutorAdapter + AcpExecutor over one controlled stdio subprocess."""
    loop = asyncio.get_running_loop()
    grace = acp.ACP_CANCEL_GRACE_SECONDS
    events: list[tuple[str, float]] = []
    logs_at_stdin: list[str] = []
    init_messages: list[dict[str, Any]] = []
    prompt_messages: list[dict[str, Any]] = []
    cancel_messages: list[dict[str, Any]] = []
    prompt_ready = asyncio.Event()
    session_new_received = asyncio.Event()
    release_session_new = asyncio.Event()
    cancel_drain_entered = asyncio.Event()
    release_cancel_drain = asyncio.Event()
    exited = asyncio.Event()
    stdout = asyncio.StreamReader()
    process = Mock(spec=asyncio.subprocess.Process, returncode=None, stdout=stdout)
    process.stderr = asyncio.StreamReader()
    process.stdin = Mock()
    process.wait = exited.wait

    prompt_id: int | None = None
    active_prompt_id: int | None = None
    cancel_at: float | None = None
    response_timer: asyncio.TimerHandle | None = None
    pending_session_new_task: asyncio.Task[None] | None = None
    pause_next_drain = False
    failed_once = False

    def record(name: str) -> None:
        events.append((name, loop.time()))

    def respond(request_id: int, result: dict[str, Any]) -> None:
        stdout.feed_data(json.dumps({"id": request_id, "result": result}).encode() + b"\n")

    def answer_cancel() -> None:
        nonlocal active_prompt_id
        assert prompt_id is not None
        record("response_written")
        active_prompt_id = None
        if answer == "error":
            stdout.feed_data(
                json.dumps(
                    {"id": prompt_id, "error": {"code": -32603, "message": "cancel failed"}}
                ).encode()
                + b"\n"
            )
        else:
            respond(prompt_id, {"stopReason": "cancelled"})

    def write(data: bytes) -> None:
        nonlocal prompt_id, active_prompt_id, cancel_at, response_timer
        nonlocal pending_session_new_task, pause_next_drain, failed_once
        message = json.loads(data)
        method = message["method"]
        if method == "initialize":
            init_messages.append(message)
            agent_caps: dict[str, Any] = (
                {"_meta": {"com.example/demo": {"version": 1, "features": []}}} if opted else {}
            )
            respond(message["id"], {"protocolVersion": 1, "agentCapabilities": agent_caps})
        elif method == "session/new":
            session_new_received.set()
            if hold_session_new:
                req_id = message["id"]

                async def _delayed_session_new() -> None:
                    await release_session_new.wait()
                    respond(req_id, {"sessionId": "stub"})

                pending_session_new_task = asyncio.create_task(_delayed_session_new())
            else:
                respond(message["id"], {"sessionId": "stub"})
        elif method == "session/prompt":
            prompt_messages.append(message)
            prompt_id = message["id"]
            active_prompt_id = prompt_id
            prompt_ready.set()
        elif method == "session/cancel":
            if fail_first_cancel_before_write and not failed_once:
                failed_once = True
                raise OSError("temporary write failure")
            cancel_messages.append(message)
            record("cancel")
            if pause_cancel_drain and not cancel_drain_entered.is_set():
                pause_next_drain = True
            if cancel_at is None:
                cancel_at = loop.time()
            if active_prompt_id is not None:
                if answer in {"immediate", "error"}:
                    answer_cancel()
                elif answer == "delayed":
                    response_timer = loop.call_later(grace / 2, answer_cancel)

    async def drain() -> None:
        nonlocal pause_next_drain
        if pause_next_drain:
            pause_next_drain = False
            cancel_drain_entered.set()
            await release_cancel_drain.wait()

    def close_stdin() -> None:
        record("stdin_eof")
        if caplog is not None:
            logs_at_stdin.append(caplog.text)

    def terminate(target: object) -> None:
        assert target is process
        record("terminate")
        if exit_on_term:
            process.returncode = -15
            exited.set()

    def kill(target: object) -> None:
        assert target is process
        record("kill")
        process.returncode = -9
        exited.set()

    def complete_active_prompt() -> None:
        nonlocal active_prompt_id
        assert active_prompt_id is not None
        pid = active_prompt_id
        active_prompt_id = None
        respond(pid, {"stopReason": "end_turn"})

    def cleanup_timers() -> None:
        if response_timer is not None:
            response_timer.cancel()
        if pending_session_new_task is not None and not pending_session_new_task.done():
            pending_session_new_task.cancel()

    process.stdin.write.side_effect = write
    process.stdin.drain = AsyncMock(side_effect=drain)
    process.stdin.close.side_effect = close_stdin
    # The existing ACP primitive always completes prompts; cancellation requires
    # a caller-controlled response and signal/EOF observations at this boundary.
    monkeypatch.setattr(
        acp,
        "asyncio",
        SimpleNamespace(
            **(vars(asyncio) | {"create_subprocess_exec": AsyncMock(return_value=process)})
        ),
    )
    monkeypatch.setattr(acp._proc, "terminate_tree", terminate)
    monkeypatch.setattr(acp._proc, "kill_tree", kill)

    config = acp.AcpAgentConfig(
        command="stub-agent",
        name="stub",
        omnigent_mcp=False,
        acp_extensions=_OPTED_EXTENSIONS if opted else (),
        standard_subagents=not opted,
    )
    executor = acp.AcpExecutor(config, cwd=str(tmp_path))
    if opted:
        conv_id = "conv_opted_cancel"
        journal = SessionReportJournal(
            conv_id,
            server_identity="srv-1",
            subscriber_generation="sub-1",
            root=tmp_path / "reports",
        )
        journal.acquire_owner()
        adapter = ExecutorAdapter(
            lambda: executor,
            session_key="stub",
            harness_label="ACP",
            session_report_protocol="acp-session-reports/3",
            session_report_server_identity="srv-1",
            session_report_subscriber_generation="sub-1",
            session_report_root=tmp_path / "reports",
        )
        adapter._session_report_journal = journal
        adapter._session_report_conversation_id = conv_id
    else:
        adapter = ExecutorAdapter(lambda: executor, session_key="stub")

    return _AcpStdioHarness(
        adapter=adapter,
        executor=executor,
        process=process,
        events=events,
        logs_at_stdin=logs_at_stdin,
        init_messages=init_messages,
        prompt_messages=prompt_messages,
        cancel_messages=cancel_messages,
        prompt_ready=prompt_ready,
        session_new_received=session_new_received,
        release_session_new=release_session_new,
        cancel_drain_entered=cancel_drain_entered,
        release_cancel_drain=release_cancel_drain,
        reset_prompt_ready=prompt_ready.clear,
        get_prompt_id=lambda: prompt_id,
        get_active_prompt_id=lambda: active_prompt_id,
        get_cancel_at=lambda: cancel_at,
        complete_active_prompt=complete_active_prompt,
        cleanup_timers=cleanup_timers,
    )


@pytest.fixture
def cancel_scenario(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> Callable[[_AnswerMode, bool], Awaitable[_CancelScenario]]:
    """Drive the real adapter and ACP reader with a controlled subprocess boundary."""

    async def run(answer: _AnswerMode, exit_on_term: bool) -> _CancelScenario:
        loop = asyncio.get_running_loop()
        grace = acp.ACP_CANCEL_GRACE_SECONDS
        harness = _make_acp_stdio_harness(
            monkeypatch,
            tmp_path,
            caplog=caplog,
            answer=answer,
            exit_on_term=exit_on_term,
        )
        ctx = _make_turn_ctx(opted=False)
        harness.adapter._in_flight[ctx.response_id] = ctx
        task = asyncio.create_task(
            harness.adapter.run_turn(_build_turn_request("hi", opted=False), ctx)
        )

        with caplog.at_level(logging.DEBUG, logger=acp.__name__):
            try:
                await asyncio.wait_for(harness.prompt_ready.wait(), timeout=2)
                # The HTTP interrupt path returns while the delayed response is outstanding.
                reply = await asyncio.wait_for(
                    harness.adapter._handle_interrupt_event(), timeout=grace / 4
                )
                assert reply.status_code == 204
                assert not any(name == "terminate" for name, _ in harness.events)
                if answer == "delayed":
                    assert not any(name == "response_written" for name, _ in harness.events)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                await asyncio.wait_for(
                    harness.adapter.on_shutdown(), timeout=acp.ACP_REAP_TIMEOUT_SECONDS + 1
                )
            finally:
                harness.cleanup_timers()
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                await harness.adapter.on_shutdown()

        cancel_at = harness.get_cancel_at()
        prompt_id = harness.get_prompt_id()
        assert cancel_at is not None
        assert prompt_id is not None
        names = [name for name, _ in harness.events]
        assert names.count("cancel") == 1
        assert ("kill" in names) == (not exit_on_term)
        assert loop.time() - cancel_at < (
            grace + acp._ACP_TERMINATION_TIMEOUT_SECONDS + _TIMING_SLACK_SECONDS
        )
        assert not any("teardown failed" in record.message for record in caplog.records)
        assert harness.executor._reader_task is None
        assert harness.executor._proc is None
        return _CancelScenario(harness.events, cancel_at, harness.logs_at_stdin[0], prompt_id)

    return run


@pytest.mark.parametrize("answer", ["immediate", "delayed"])
async def test_cancel_reads_response_before_teardown(
    answer: _AnswerMode,
    cancel_scenario: Callable[[_AnswerMode, bool], Awaitable[_CancelScenario]],
) -> None:
    scenario = await cancel_scenario(answer, True)
    names = [name for name, _ in scenario.events]
    assert names.index("response_written") < names.index("stdin_eof") < names.index("terminate")
    times = dict(scenario.events)
    assert times["terminate"] - times["response_written"] < acp.ACP_CANCEL_GRACE_SECONDS / 2
    assert f"session/prompt {scenario.prompt_id} stopReason=cancelled" in scenario.logs_at_stdin
    assert "cancel grace expired" not in scenario.logs_at_stdin


@pytest.mark.parametrize("exit_on_term", [True, False])
async def test_cancel_reaps_after_response_grace_expires(
    exit_on_term: bool,
    cancel_scenario: Callable[[_AnswerMode, bool], Awaitable[_CancelScenario]],
) -> None:
    scenario = await cancel_scenario("missing", exit_on_term)
    times = dict(scenario.events)
    assert "response_written" not in times
    grace = acp.ACP_CANCEL_GRACE_SECONDS
    assert grace - 0.01 <= times["terminate"] - scenario.cancel_at < grace + _TIMING_SLACK_SECONDS
    assert "stopReason=cancelled" not in scenario.logs_at_stdin
    assert (
        f"session/prompt {scenario.prompt_id} cancel grace expired without a response"
        in scenario.logs_at_stdin
    )


async def test_cancel_logs_prompt_error_before_teardown(
    cancel_scenario: Callable[[_AnswerMode, bool], Awaitable[_CancelScenario]],
) -> None:
    scenario = await cancel_scenario("error", True)
    assert (
        f"session/prompt {scenario.prompt_id} error code=-32603 message=cancel failed"
        in scenario.logs_at_stdin
    )
    assert "stopReason=None" not in scenario.logs_at_stdin
    assert "cancel grace expired" not in scenario.logs_at_stdin


def test_reap_budget_is_executor_owned() -> None:
    from omnigent.inner.executor import MockExecutor

    executor = acp.AcpExecutor(acp.AcpAgentConfig(command="stub-agent"))
    assert executor.close_timeout() > (
        acp.ACP_CANCEL_GRACE_SECONDS + acp._ACP_TERMINATION_TIMEOUT_SECONDS
    )
    assert MockExecutor().close_timeout() == 3.0


@pytest.mark.parametrize("opted", [False, True], ids=["non_opted", "opted"])
@pytest.mark.parametrize("unwind", ["clean", "abandoned"])
async def test_interrupt_sends_single_session_cancel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    opted: bool,
    unwind: Literal["clean", "abandoned"],
) -> None:
    """One interrupt sends exactly one session/cancel for both opted and non-opted chats."""
    harness = _make_acp_stdio_harness(monkeypatch, tmp_path, opted=opted)
    ctx = _make_turn_ctx(opted=opted)
    harness.adapter._in_flight[ctx.response_id] = ctx
    task = asyncio.create_task(
        harness.adapter.run_turn(_build_turn_request("hi", opted=opted), ctx)
    )
    try:
        await asyncio.wait_for(harness.prompt_ready.wait(), timeout=2)
        assert len(harness.init_messages) == 1
        client_meta = harness.init_messages[0]["params"]["clientCapabilities"].get("_meta") or {}
        assert ("ai.omnigent/extensionRelay" in client_meta) is opted

        reply = await asyncio.wait_for(harness.adapter._handle_interrupt_event(), timeout=2)
        assert reply.status_code == 204
        assert ctx.cancelled.is_set()

        if unwind == "clean":
            await asyncio.wait_for(task, timeout=2)
        else:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.wait_for(
                harness.adapter.on_shutdown(), timeout=acp.ACP_REAP_TIMEOUT_SECONDS + 1
            )

        assert len(harness.cancel_messages) == 1

        # On opted clean unwind, the executor survives; a later interrupt on turn 2
        # must still send one fresh session/cancel (per-prompt deduplication).
        if opted and unwind == "clean":
            assert harness.adapter._executor is harness.executor
            harness.adapter._in_flight.pop(ctx.response_id, None)
            harness.reset_prompt_ready()
            ctx2 = _make_turn_ctx(opted=True)
            harness.adapter._in_flight[ctx2.response_id] = ctx2
            task2 = asyncio.create_task(
                harness.adapter.run_turn(_build_turn_request("second turn", opted=True), ctx2)
            )
            try:
                await asyncio.wait_for(harness.prompt_ready.wait(), timeout=2)
                reply2 = await asyncio.wait_for(
                    harness.adapter._handle_interrupt_event(), timeout=2
                )
                assert reply2.status_code == 204
                await asyncio.wait_for(task2, timeout=2)
                assert ctx2.cancelled.is_set()
                assert len(harness.cancel_messages) == 2
            finally:
                task2.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task2
    finally:
        harness.cleanup_timers()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await harness.adapter.on_shutdown()


@pytest.mark.parametrize("opted", [False, True], ids=["non_opted", "opted"])
async def test_overlapping_stop_and_reap_sends_single_session_cancel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    opted: bool,
) -> None:
    """Overlapping Stop (paused in stdin.drain) + abandoned reap sends exactly one cancel."""
    harness = _make_acp_stdio_harness(
        monkeypatch,
        tmp_path,
        opted=opted,
        answer="delayed",
        pause_cancel_drain=True,
    )
    interrupt_calls = 0
    second_interrupt_entered = asyncio.Event()
    real_interrupt = harness.executor.interrupt_session

    async def tracked_interrupt(session_key: str) -> bool:
        nonlocal interrupt_calls
        interrupt_calls += 1
        if interrupt_calls >= 2:
            second_interrupt_entered.set()
        return await real_interrupt(session_key)

    monkeypatch.setattr(harness.executor, "interrupt_session", tracked_interrupt)

    ctx = _make_turn_ctx(opted=opted)
    harness.adapter._in_flight[ctx.response_id] = ctx
    turn_task = asyncio.create_task(
        harness.adapter.run_turn(_build_turn_request("hi", opted=opted), ctx)
    )
    stop_task: asyncio.Task[Any] | None = None
    try:
        await asyncio.wait_for(harness.prompt_ready.wait(), timeout=2)
        stop_task = asyncio.create_task(harness.adapter._handle_interrupt_event())
        await asyncio.wait_for(harness.cancel_drain_entered.wait(), timeout=2)

        # Cancel the turn while Stop is still suspended inside stdin.drain().
        turn_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn_task
        await asyncio.wait_for(second_interrupt_entered.wait(), timeout=2)

        harness.release_cancel_drain.set()
        reply = await asyncio.wait_for(stop_task, timeout=2)
        assert reply.status_code == 204
        await asyncio.wait_for(
            harness.adapter.on_shutdown(), timeout=acp.ACP_REAP_TIMEOUT_SECONDS + 1
        )
        assert len(harness.cancel_messages) == 1
    finally:
        harness.release_cancel_drain.set()
        harness.cleanup_timers()
        if stop_task is not None and not stop_task.done():
            stop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stop_task
        turn_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await turn_task
        await harness.adapter.on_shutdown()


@pytest.mark.parametrize("opted", [False, True], ids=["non_opted", "opted"])
@pytest.mark.parametrize("phase", ["session_new", "after_session"])
async def test_pre_prompt_stop_does_not_leave_prompt_running(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    opted: bool,
    phase: Literal["session_new", "after_session"],
) -> None:
    """Stopping before session/prompt is sent cancels cleanly without starting a prompt."""
    harness = _make_acp_stdio_harness(
        monkeypatch,
        tmp_path,
        opted=opted,
        hold_session_new=(phase == "session_new"),
    )
    pre_prompt_paused = asyncio.Event()
    release_pre_prompt = asyncio.Event()
    if phase == "after_session":
        real_drain_stale = harness.executor._drain_stale_queue

        async def paused_drain_stale() -> None:
            await real_drain_stale()
            if not pre_prompt_paused.is_set():
                pre_prompt_paused.set()
                await release_pre_prompt.wait()

        monkeypatch.setattr(harness.executor, "_drain_stale_queue", paused_drain_stale)

    ctx = _make_turn_ctx(opted=opted)
    harness.adapter._in_flight[ctx.response_id] = ctx
    task = asyncio.create_task(
        harness.adapter.run_turn(_build_turn_request("hi", opted=opted), ctx)
    )
    try:
        if phase == "session_new":
            await asyncio.wait_for(harness.session_new_received.wait(), timeout=2)
        else:
            await asyncio.wait_for(pre_prompt_paused.wait(), timeout=2)
            assert harness.executor._session_id == "stub"

        reply = await asyncio.wait_for(harness.adapter._handle_interrupt_event(), timeout=2)
        assert reply.status_code == 204
        assert ctx.cancelled.is_set()

        if phase == "session_new":
            harness.release_session_new.set()
        else:
            release_pre_prompt.set()

        await asyncio.wait_for(task, timeout=2)
        assert harness.prompt_messages == []
        assert harness.cancel_messages == []
        assert harness.get_active_prompt_id() is None
    finally:
        harness.release_session_new.set()
        release_pre_prompt.set()
        harness.cleanup_timers()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await harness.adapter.on_shutdown()


@pytest.mark.parametrize("opted", [False, True], ids=["non_opted", "opted"])
async def test_pre_write_cancel_failure_allows_retry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    opted: bool,
) -> None:
    """If an interrupt fails before writing session/cancel, teardown retries once."""
    harness = _make_acp_stdio_harness(
        monkeypatch,
        tmp_path,
        opted=opted,
        fail_first_cancel_before_write=True,
    )
    ctx = _make_turn_ctx(opted=opted)
    harness.adapter._in_flight[ctx.response_id] = ctx
    task = asyncio.create_task(
        harness.adapter.run_turn(_build_turn_request("hi", opted=opted), ctx)
    )
    try:
        await asyncio.wait_for(harness.prompt_ready.wait(), timeout=2)
        reply = await asyncio.wait_for(harness.adapter._handle_interrupt_event(), timeout=2)
        assert reply.status_code == 204
        assert harness.cancel_messages == []

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(
            harness.adapter.on_shutdown(), timeout=acp.ACP_REAP_TIMEOUT_SECONDS + 1
        )
        assert len(harness.cancel_messages) == 1
    finally:
        harness.cleanup_timers()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await harness.adapter.on_shutdown()


@pytest.mark.parametrize("opted", [False, True], ids=["non_opted", "opted"])
async def test_watchdog_abnormal_exit_still_sends_session_cancel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    opted: bool,
) -> None:
    """Watchdog/abnormal cancellation without prior interrupt still sends session/cancel."""
    harness = _make_acp_stdio_harness(monkeypatch, tmp_path, opted=opted)
    ctx = _make_turn_ctx(opted=opted)
    harness.adapter._in_flight[ctx.response_id] = ctx
    task = asyncio.create_task(
        harness.adapter.run_turn(_build_turn_request("hi", opted=opted), ctx)
    )
    try:
        await asyncio.wait_for(harness.prompt_ready.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(
            harness.adapter.on_shutdown(), timeout=acp.ACP_REAP_TIMEOUT_SECONDS + 1
        )
        assert len(harness.cancel_messages) == 1
    finally:
        harness.cleanup_timers()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await harness.adapter.on_shutdown()


@pytest.mark.parametrize("opted", [False, True], ids=["non_opted", "opted"])
async def test_pre_prompt_stop_before_executor_entry_sends_no_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    opted: bool,
) -> None:
    """Stop after warm-session admission before executor.run_turn sends no prompt."""
    from omnigent.inner import acp_resume as _acp_resume

    harness = _make_acp_stdio_harness(monkeypatch, tmp_path, opted=opted)
    ctx1 = _make_turn_ctx(opted=opted)
    harness.adapter._in_flight[ctx1.response_id] = ctx1
    task1 = asyncio.create_task(
        harness.adapter.run_turn(_build_turn_request("turn 1", opted=opted), ctx1)
    )
    prepare_paused = asyncio.Event()
    release_prepare = asyncio.Event()
    task2: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(harness.prompt_ready.wait(), timeout=2)
        await _complete_and_await_turn(harness, task1)
        harness.adapter._in_flight.pop(ctx1.response_id, None)
        assert len(harness.prompt_messages) == 1
        assert harness.executor._session_id == "stub"

        real_prepare = _acp_resume.prepare_adapter_executor

        async def paused_prepare(adapter: Any, request: Any) -> Any:
            executor = await real_prepare(adapter, request)
            if not prepare_paused.is_set():
                prepare_paused.set()
                await release_prepare.wait()
            return executor

        monkeypatch.setattr(_acp_resume, "prepare_adapter_executor", paused_prepare)
        harness.reset_prompt_ready()
        ctx2 = _make_turn_ctx(opted=opted)
        harness.adapter._in_flight[ctx2.response_id] = ctx2
        task2 = asyncio.create_task(
            harness.adapter.run_turn(_build_turn_request("turn 2", opted=opted), ctx2)
        )
        await asyncio.wait_for(prepare_paused.wait(), timeout=2)
        reply = await asyncio.wait_for(harness.adapter._handle_interrupt_event(), timeout=2)
        assert reply.status_code == 204
        assert ctx2.cancelled.is_set()
        release_prepare.set()
        await asyncio.wait_for(task2, timeout=2)
        assert len(harness.prompt_messages) == 1
        assert harness.cancel_messages == []
        assert harness.get_active_prompt_id() is None
    finally:
        release_prepare.set()
        harness.cleanup_timers()
        for pending_task in (task1, task2):
            if pending_task is not None and not pending_task.done():
                pending_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await pending_task
        await harness.adapter.on_shutdown()


@pytest.mark.parametrize("opted", [False, True], ids=["non_opted", "opted"])
async def test_pre_prompt_stop_while_waiting_on_write_lock_sends_no_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    opted: bool,
) -> None:
    """Stop while session/prompt is queued on _write_lock aborts before writing the prompt."""
    harness = _make_acp_stdio_harness(monkeypatch, tmp_path, opted=opted)
    lock_acquired = asyncio.Event()
    release_lock = asyncio.Event()
    prompt_waiting_on_lock = asyncio.Event()
    lock_holder: asyncio.Task[None] | None = None

    async def _hold_write_lock() -> None:
        async with harness.executor._write_lock:
            lock_acquired.set()
            await release_lock.wait()

    real_drain_stale = harness.executor._drain_stale_queue
    real_send = harness.executor._send
    drain_count = 0

    async def hold_lock_before_prompt() -> None:
        nonlocal lock_holder, drain_count
        await real_drain_stale()
        drain_count += 1
        # Hold _write_lock right after the second _drain_stale_queue (immediately before prompt).
        if drain_count == 2 and lock_holder is None:
            lock_holder = asyncio.create_task(_hold_write_lock())
            await lock_acquired.wait()

    async def tracked_send(msg: dict[str, Any]) -> None:
        if msg.get("method") == "session/prompt":
            prompt_waiting_on_lock.set()
        await real_send(msg)

    monkeypatch.setattr(harness.executor, "_drain_stale_queue", hold_lock_before_prompt)
    monkeypatch.setattr(harness.executor, "_send", tracked_send)

    ctx = _make_turn_ctx(opted=opted)
    harness.adapter._in_flight[ctx.response_id] = ctx
    task = asyncio.create_task(
        harness.adapter.run_turn(_build_turn_request("hi", opted=opted), ctx)
    )
    try:
        await asyncio.wait_for(prompt_waiting_on_lock.wait(), timeout=2)
        # Yield once so tracked_send enters real_send and queues on _write_lock.
        await asyncio.sleep(0)
        reply = await asyncio.wait_for(harness.adapter._handle_interrupt_event(), timeout=2)
        assert reply.status_code == 204
        assert ctx.cancelled.is_set()
        release_lock.set()
        if lock_holder is not None:
            await asyncio.wait_for(lock_holder, timeout=2)
        await asyncio.wait_for(task, timeout=2)
        assert harness.prompt_messages == []
        assert harness.cancel_messages == []
        assert harness.get_active_prompt_id() is None
    finally:
        release_lock.set()
        harness.cleanup_timers()
        if lock_holder is not None and not lock_holder.done():
            lock_holder.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await lock_holder
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await harness.adapter.on_shutdown()


@pytest.mark.parametrize("opted", [False, True], ids=["non_opted", "opted"])
async def test_overlapping_stop_and_reap_retries_after_pre_write_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    opted: bool,
) -> None:
    """When a shared in-flight cancel fails before writing bytes, the waiting reap retries once."""
    harness = _make_acp_stdio_harness(
        monkeypatch,
        tmp_path,
        opted=opted,
        fail_first_cancel_before_write=True,
    )
    pre_write_entered = asyncio.Event()
    release_pre_write = asyncio.Event()
    second_interrupt_entered = asyncio.Event()
    interrupt_calls = 0
    real_interrupt = harness.executor.interrupt_session
    real_cancel_elicitations = acp._acp_relay.cancel_router_elicitations

    async def paused_cancel_elicitations(router: Any) -> None:
        if not pre_write_entered.is_set():
            pre_write_entered.set()
            await release_pre_write.wait()
        await real_cancel_elicitations(router)

    async def tracked_interrupt(session_key: str) -> bool:
        nonlocal interrupt_calls
        interrupt_calls += 1
        if interrupt_calls >= 2:
            second_interrupt_entered.set()
        return await real_interrupt(session_key)

    monkeypatch.setattr(acp._acp_relay, "cancel_router_elicitations", paused_cancel_elicitations)
    monkeypatch.setattr(harness.executor, "interrupt_session", tracked_interrupt)

    ctx = _make_turn_ctx(opted=opted)
    harness.adapter._in_flight[ctx.response_id] = ctx
    turn_task = asyncio.create_task(
        harness.adapter.run_turn(_build_turn_request("hi", opted=opted), ctx)
    )
    stop_task: asyncio.Task[Any] | None = None
    try:
        await asyncio.wait_for(harness.prompt_ready.wait(), timeout=2)
        stop_task = asyncio.create_task(harness.adapter._handle_interrupt_event())
        await asyncio.wait_for(pre_write_entered.wait(), timeout=2)

        turn_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn_task
        await asyncio.wait_for(second_interrupt_entered.wait(), timeout=2)
        # Yield once so _safe_interrupt joins the shared in-flight cancel task.
        await asyncio.sleep(0)

        release_pre_write.set()
        reply = await asyncio.wait_for(stop_task, timeout=2)
        assert reply.status_code == 204
        await asyncio.wait_for(
            harness.adapter.on_shutdown(), timeout=acp.ACP_REAP_TIMEOUT_SECONDS + 1
        )
        assert len(harness.cancel_messages) == 1
    finally:
        release_pre_write.set()
        harness.cleanup_timers()
        if stop_task is not None and not stop_task.done():
            stop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stop_task
        turn_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await turn_task
        await harness.adapter.on_shutdown()


@pytest.mark.parametrize("opted", [False, True], ids=["non_opted", "opted"])
async def test_pre_prompt_abort_preserves_system_prompt_on_next_turn(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    opted: bool,
) -> None:
    """Pre-prompt abort during session/new keeps system instructions for turn 2."""
    instructions = "You are a concise test assistant."
    harness = _make_acp_stdio_harness(
        monkeypatch,
        tmp_path,
        opted=opted,
        hold_session_new=True,
    )
    ctx1 = _make_turn_ctx(opted=opted)
    harness.adapter._in_flight[ctx1.response_id] = ctx1
    task1 = asyncio.create_task(
        harness.adapter.run_turn(
            _build_turn_request("first", opted=opted, instructions=instructions), ctx1
        )
    )
    task2: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(harness.session_new_received.wait(), timeout=2)
        reply = await asyncio.wait_for(harness.adapter._handle_interrupt_event(), timeout=2)
        assert reply.status_code == 204
        harness.release_session_new.set()
        await asyncio.wait_for(task1, timeout=2)
        harness.adapter._in_flight.pop(ctx1.response_id, None)
        assert harness.prompt_messages == []
        assert harness.executor._system_prompt_sent is False

        harness.reset_prompt_ready()
        ctx2 = _make_turn_ctx(opted=opted)
        harness.adapter._in_flight[ctx2.response_id] = ctx2
        task2 = asyncio.create_task(
            harness.adapter.run_turn(
                _build_turn_request("second", opted=opted, instructions=instructions), ctx2
            )
        )
        await asyncio.wait_for(harness.prompt_ready.wait(), timeout=2)
        await _complete_and_await_turn(harness, task2)
        assert len(harness.prompt_messages) == 1
        prompt_blocks = harness.prompt_messages[0]["params"]["prompt"]
        prompt_text = "\n".join(
            block.get("text", "") for block in prompt_blocks if isinstance(block, dict)
        )
        assert instructions in prompt_text
        assert "second" in prompt_text
    finally:
        harness.release_session_new.set()
        harness.cleanup_timers()
        for pending_task in (task1, task2):
            if pending_task is not None and not pending_task.done():
                pending_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await pending_task
        await harness.adapter.on_shutdown()


@pytest.mark.parametrize("opted", [False, True], ids=["non_opted", "opted"])
async def test_followup_while_stopped_prompt_waits_on_write_lock_sends_only_followup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    opted: bool,
) -> None:
    """Follow-up admitted while a stopped prompt waits on _write_lock sends only the follow-up."""
    harness = _make_acp_stdio_harness(monkeypatch, tmp_path, opted=opted)
    ctx1 = _make_turn_ctx(opted=opted)
    harness.adapter._in_flight[ctx1.response_id] = ctx1
    task1 = asyncio.create_task(
        harness.adapter.run_turn(_build_turn_request("warmup", opted=opted), ctx1)
    )
    lock_acquired = asyncio.Event()
    release_lock = asyncio.Event()
    stopped_prompt_queued = asyncio.Event()
    followup_prompt_queued = asyncio.Event()
    lock_holder: asyncio.Task[None] | None = None
    task2: asyncio.Task[None] | None = None
    task3: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(harness.prompt_ready.wait(), timeout=2)
        await _complete_and_await_turn(harness, task1)
        harness.adapter._in_flight.pop(ctx1.response_id, None)
        assert len(harness.prompt_messages) == 1
        assert harness.executor._session_id == "stub"

        async def _hold_write_lock() -> None:
            async with harness.executor._write_lock:
                lock_acquired.set()
                await release_lock.wait()

        real_send = harness.executor._send

        async def tracked_send(msg: dict[str, Any]) -> None:
            if msg.get("method") == "session/prompt":
                prompt_text = "\n".join(
                    block.get("text", "")
                    for block in msg["params"]["prompt"]
                    if isinstance(block, dict)
                )
                if "stopped prompt" in prompt_text:
                    stopped_prompt_queued.set()
                elif "followup prompt" in prompt_text:
                    followup_prompt_queued.set()
            await real_send(msg)

        monkeypatch.setattr(harness.executor, "_send", tracked_send)
        lock_holder = asyncio.create_task(_hold_write_lock())
        await asyncio.wait_for(lock_acquired.wait(), timeout=2)

        harness.reset_prompt_ready()
        ctx2 = _make_turn_ctx(opted=opted)
        harness.adapter._in_flight[ctx2.response_id] = ctx2
        task2 = asyncio.create_task(
            harness.adapter.run_turn(_build_turn_request("stopped prompt", opted=opted), ctx2)
        )
        await asyncio.wait_for(stopped_prompt_queued.wait(), timeout=2)
        await asyncio.sleep(0)

        reply = await asyncio.wait_for(harness.adapter._handle_interrupt_event(), timeout=2)
        assert reply.status_code == 204
        assert ctx2.cancelled.is_set()
        harness.adapter._in_flight.pop(ctx2.response_id, None)

        ctx3 = _make_turn_ctx(opted=opted)
        harness.adapter._in_flight[ctx3.response_id] = ctx3
        task3 = asyncio.create_task(
            harness.adapter.run_turn(_build_turn_request("followup prompt", opted=opted), ctx3)
        )
        await asyncio.wait_for(followup_prompt_queued.wait(), timeout=2)
        await asyncio.sleep(0)

        release_lock.set()
        await asyncio.wait_for(lock_holder, timeout=2)
        await asyncio.wait_for(task2, timeout=2)
        await asyncio.wait_for(harness.prompt_ready.wait(), timeout=2)
        await _complete_and_await_turn(harness, task3)

        post_warmup_texts = [
            "\n".join(
                block.get("text", "")
                for block in msg["params"]["prompt"]
                if isinstance(block, dict)
            )
            for msg in harness.prompt_messages[1:]
        ]
        assert len(post_warmup_texts) == 1
        assert "followup prompt" in post_warmup_texts[0]
        assert "stopped prompt" not in post_warmup_texts[0]
        assert harness.cancel_messages == []
    finally:
        release_lock.set()
        harness.cleanup_timers()
        for pending_task in (lock_holder, task1, task2, task3):
            if pending_task is not None and not pending_task.done():
                pending_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await pending_task
        await harness.adapter.on_shutdown()


@pytest.mark.parametrize("opted", [False, True], ids=["non_opted", "opted"])
async def test_pre_entry_stop_with_followup_running_sends_no_stray_cancel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    opted: bool,
) -> None:
    """Pre-entry stopped turn resuming while a follow-up runs must not cancel the follow-up."""
    harness = _make_acp_stdio_harness(monkeypatch, tmp_path, opted=opted)
    ctx1 = _make_turn_ctx(opted=opted)
    harness.adapter._in_flight[ctx1.response_id] = ctx1
    task1 = asyncio.create_task(
        harness.adapter.run_turn(_build_turn_request("warmup", opted=opted), ctx1)
    )
    task3: asyncio.Task[None] | None = None
    stream2: Any = None
    try:
        await asyncio.wait_for(harness.prompt_ready.wait(), timeout=2)
        await _complete_and_await_turn(harness, task1)
        harness.adapter._in_flight.pop(ctx1.response_id, None)
        assert len(harness.prompt_messages) == 1
        assert harness.executor._session_id == "stub"

        # Start turn 2 via the real SSE stream and pause after its initial
        # response.created / response.in_progress events, before _guarded_run_turn
        # has even been spawned.
        harness.reset_prompt_ready()
        req2 = _build_turn_request("stopped before entry", opted=opted)
        ctx2 = _make_turn_ctx(opted=opted)
        harness.adapter._in_flight[ctx2.response_id] = ctx2
        stream2 = harness.adapter._stream_turn(req2, ctx2, model=req2.model or "agent")
        first_chunk = await asyncio.wait_for(anext(stream2), timeout=2)
        second_chunk = await asyncio.wait_for(anext(stream2), timeout=2)
        assert b"response.created" in first_chunk
        assert b"response.in_progress" in second_chunk

        # Stop turn 2 before its run_turn starts.
        reply = await asyncio.wait_for(harness.adapter._handle_interrupt_event(), timeout=2)
        assert reply.status_code == 204
        assert ctx2.cancelled.is_set()
        harness.adapter._in_flight.pop(ctx2.response_id, None)

        # Start follow-up turn 3 and wait until its session/prompt reaches the agent.
        ctx3 = _make_turn_ctx(opted=opted)
        harness.adapter._in_flight[ctx3.response_id] = ctx3
        task3 = asyncio.create_task(
            harness.adapter.run_turn(_build_turn_request("followup active", opted=opted), ctx3)
        )
        await asyncio.wait_for(harness.prompt_ready.wait(), timeout=2)
        assert len(harness.prompt_messages) == 2
        assert harness.cancel_messages == []

        # Now resume the earlier stopped stream to completion while turn 3 is active.
        remaining_chunks = [chunk async for chunk in stream2]
        stream2 = None
        # Turn 2 must NOT have sent a stray session/cancel or clobbered turn 3.
        assert harness.cancel_messages == []
        assert any(b"response.cancelled" in chunk for chunk in remaining_chunks)
        assert harness.adapter._current_ctx is ctx3

        # Follow-up turn 3 finishes cleanly on its own prompt.
        await _complete_and_await_turn(harness, task3)
        assert harness.cancel_messages == []
        assert len(harness.prompt_messages) == 2
        prompt_texts = [
            "\n".join(
                block.get("text", "")
                for block in msg["params"]["prompt"]
                if isinstance(block, dict)
            )
            for msg in harness.prompt_messages
        ]
        assert "warmup" in prompt_texts[0]
        assert "followup active" in prompt_texts[1]
        assert all("stopped before entry" not in text for text in prompt_texts)
    finally:
        harness.cleanup_timers()
        if stream2 is not None:
            with contextlib.suppress(Exception):
                await stream2.aclose()
        for pending_task in (task1, task3):
            if pending_task is not None and not pending_task.done():
                pending_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await pending_task
        await harness.adapter.on_shutdown()


async def test_old_transport_drain_timeout_does_not_cancel_waiting_followup_turn(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Retiring a timed-out transport must not cancel a waiting follow-up turn."""
    from tests.acp_fakes.scripted_agent import make_scripted_acp_agent

    monkeypatch.setattr(acp, "_ABNORMAL_EXIT_DRAIN_TIMEOUT_SECONDS", 0.25)
    agent = make_scripted_acp_agent(
        tmp_path,
        name="drain_timeout_followup",
        prompt_steps=[
            {"op": "chunk", "text": "old-turn"},
            {"op": "request", "id": 995, "method": "custom/stuck_old_proc", "params": {}},
            {"op": "wait_replies", "ids": [995]},
            {"op": "done", "stop_reason": "cancelled"},
        ],
    )
    ex = agent.executor
    seen_old_request = asyncio.Event()
    orig_put = ex._queue.put

    async def track_put(item: dict[str, Any]) -> None:
        await orig_put(item)
        if item.get("id") == 995:
            seen_old_request.set()

    monkeypatch.setattr(ex._queue, "put", track_put)
    lock_acquired = asyncio.Event()
    release_lock = asyncio.Event()

    async def hold_write_lock() -> None:
        async with ex._write_lock:
            lock_acquired.set()
            await release_lock.wait()

    gen1 = ex.run_turn([{"role": "user", "content": "turn 1"}], [], "")
    assert isinstance(gen1, AsyncGenerator)
    holder: asyncio.Task[None] | None = None
    followup_task: asyncio.Task[list[Any]] | None = None
    try:
        first = await asyncio.wait_for(gen1.__anext__(), timeout=2.0)
        assert isinstance(first, TextChunk)
        assert first.text == "old-turn"
        await asyncio.wait_for(seen_old_request.wait(), timeout=2.0)

        holder = asyncio.create_task(hold_write_lock())
        await asyncio.wait_for(lock_acquired.wait(), timeout=2.0)

        aclose_task = asyncio.create_task(gen1.aclose())
        while not ex._abnormal_exit_tasks:
            await asyncio.sleep(0)
        aclose_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await aclose_task

        # Rewrite the scripted agent spec for the replacement subprocess before
        # the follow-up turn starts waiting on the old drain.
        script_path = tmp_path / "scripted_spec_drain_timeout_followup.json"
        script_path.write_text(
            json.dumps(
                {
                    "session_id": "scripted-session-2",
                    "prompt_steps": [
                        {"op": "chunk", "text": "fresh-followup"},
                        {"op": "done", "stop_reason": "end_turn"},
                    ],
                }
            ),
            encoding="utf-8",
        )

        async def _collect_followup() -> list[Any]:
            return [
                ev async for ev in ex.run_turn([{"role": "user", "content": "turn 2"}], [], "")
            ]

        followup_task = asyncio.create_task(_collect_followup())
        while ex._pre_prompt_cancel is None:
            await asyncio.sleep(0)

        # Let the old drain time out and retire the stuck transport, then release the lock.
        await asyncio.wait_for(ex._await_abnormal_exit_tasks(), timeout=2.0)
        release_lock.set()
        await asyncio.wait_for(holder, timeout=2.0)

        followup_events = await asyncio.wait_for(followup_task, timeout=5.0)
        assert not any(isinstance(ev, TurnCancelled) for ev in followup_events), followup_events
        assert any(
            isinstance(ev, TextChunk) and ev.text == "fresh-followup" for ev in followup_events
        ), followup_events
        assert any(isinstance(ev, TurnComplete) for ev in followup_events), followup_events
    finally:
        release_lock.set()
        for pending_task in (holder, followup_task):
            if pending_task is not None and not pending_task.done():
                pending_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await pending_task
        await ex.close()


async def test_pre_prompt_setup_exception_does_not_leak_cancel_event(
    tmp_path: Path,
) -> None:
    """An exception during pre-prompt setup must not leave a stale _pre_prompt_cancel."""
    from tests.acp_fakes.scripted_agent import make_scripted_acp_agent

    agent = make_scripted_acp_agent(
        tmp_path,
        name="pre_prompt_setup_error",
        prompt_steps=[
            {"op": "chunk", "text": "unused"},
            {"op": "done", "stop_reason": "end_turn"},
        ],
    )
    ex = agent.executor
    turn = ex.run_turn(
        [
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "earlier answer"},
            {"role": "user", "content": "latest question"},
        ],
        [],
        "",
    )
    assert isinstance(turn, AsyncGenerator)
    try:
        with patch.object(ex, "_history_prefix", side_effect=RuntimeError("prompt build failed")):
            with pytest.raises(RuntimeError, match="prompt build failed"):
                await asyncio.wait_for(anext(turn), timeout=5.0)
        await turn.aclose()
        assert ex._pre_prompt_cancel is None
        assert await ex.interrupt_session("session-key") is False
    finally:
        await ex.close()
