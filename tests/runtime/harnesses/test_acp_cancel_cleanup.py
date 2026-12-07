"""ACP response grace through the adapter's interrupt and abandoned-turn reap."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import AsyncMock, Mock

import pytest

from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE
from omnigent.db.utils import generate_task_id
from omnigent.inner import acp_executor as acp
from omnigent.inner.acp_standard_subagents import REPORT_FEATURES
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


@pytest.fixture
def cancel_scenario(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> Callable[[_AnswerMode, bool], Awaitable[_CancelScenario]]:
    """Drive the real adapter and ACP reader with a controlled subprocess boundary."""

    async def run(answer: _AnswerMode, exit_on_term: bool) -> _CancelScenario:
        loop = asyncio.get_running_loop()
        grace = acp.ACP_CANCEL_GRACE_SECONDS
        events: list[tuple[str, float]] = []
        logs_at_stdin: list[str] = []
        prompt_ready = asyncio.Event()
        exited = asyncio.Event()
        stdout = asyncio.StreamReader()
        process = Mock(spec=asyncio.subprocess.Process, returncode=None, stdout=stdout)
        process.stderr = asyncio.StreamReader()
        process.stdin = Mock()
        process.stdin.drain = AsyncMock()
        process.wait = exited.wait
        prompt_id: int | None = None
        cancel_at: float | None = None
        response_timer: asyncio.TimerHandle | None = None

        def record(name: str) -> None:
            events.append((name, loop.time()))

        def respond(request_id: int, result: dict) -> None:
            stdout.feed_data(json.dumps({"id": request_id, "result": result}).encode() + b"\n")

        def answer_cancel() -> None:
            assert prompt_id is not None
            record("response_written")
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
            nonlocal prompt_id, cancel_at, response_timer
            message = json.loads(data)
            method = message["method"]
            if method == "initialize":
                respond(message["id"], {"protocolVersion": 1, "agentCapabilities": {}})
            elif method == "session/new":
                respond(message["id"], {"sessionId": "stub"})
            elif method == "session/prompt":
                prompt_id = message["id"]
                prompt_ready.set()
            elif method == "session/cancel":
                record("cancel")
                if cancel_at is None:
                    cancel_at = loop.time()
                    if answer in {"immediate", "error"}:
                        answer_cancel()
                    elif answer == "delayed":
                        response_timer = loop.call_later(grace / 2, answer_cancel)

        def close_stdin() -> None:
            record("stdin_eof")
            logs_at_stdin.append(caplog.text)

        def terminate(target: object) -> None:
            assert target is process
            record("terminate")
            if exit_on_term:
                exited.set()

        def kill(target: object) -> None:
            assert target is process
            record("kill")
            exited.set()

        process.stdin.write.side_effect = write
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
        executor = acp.AcpExecutor(
            acp.AcpAgentConfig(command="stub-agent", name="stub", omnigent_mcp=False)
        )
        adapter = ExecutorAdapter(lambda: executor, session_key="stub")
        ctx = TurnContext(
            response_id=generate_task_id(), event_queue=asyncio.Queue(), cancelled=asyncio.Event()
        )
        adapter._in_flight[ctx.response_id] = ctx
        task = asyncio.create_task(
            adapter.run_turn(CreateResponseRequest(model="agent", input="hi"), ctx)
        )

        with caplog.at_level(logging.DEBUG, logger=acp.__name__):
            try:
                await asyncio.wait_for(prompt_ready.wait(), timeout=2)
                # The HTTP interrupt path returns while the delayed response is outstanding.
                reply = await asyncio.wait_for(
                    adapter._handle_interrupt_event(), timeout=grace / 4
                )
                assert reply.status_code == 204
                assert not any(name == "terminate" for name, _ in events)
                if answer == "delayed":
                    assert not any(name == "response_written" for name, _ in events)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                await asyncio.wait_for(
                    adapter.on_shutdown(), timeout=acp.ACP_REAP_TIMEOUT_SECONDS + 1
                )
            finally:
                if response_timer is not None:
                    response_timer.cancel()
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                await adapter.on_shutdown()

        assert cancel_at is not None
        assert prompt_id is not None
        names = [name for name, _ in events]
        assert names.count("cancel") == 1
        assert ("kill" in names) == (not exit_on_term)
        assert loop.time() - cancel_at < (
            grace + acp._ACP_TERMINATION_TIMEOUT_SECONDS + _TIMING_SLACK_SECONDS
        )
        assert not any("teardown failed" in record.message for record in caplog.records)
        assert executor._reader_task is None
        assert executor._proc is None
        return _CancelScenario(events, cancel_at, logs_at_stdin[0], prompt_id)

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


def _build_turn_request(text: str, *, opted: bool) -> CreateResponseRequest:
    if not opted:
        return CreateResponseRequest(model="agent", input=text)
    return MessageEvent.model_validate(
        {
            "type": "message",
            "role": "user",
            "content": text,
            "model": "agent",
            "_omnigent_acp_extensions": list(_OPTED_EXTENSIONS),
            "_omnigent_acp_report_features": list(_OPTED_REPORT_FEATURES),
        }
    ).to_create_request()


def _make_stub_acp_adapter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    opted: bool,
) -> tuple[
    ExecutorAdapter,
    acp.AcpExecutor,
    list[dict[str, Any]],
    list[dict[str, Any]],
    asyncio.Event,
    Callable[[], None],
]:
    """Create a real ExecutorAdapter + AcpExecutor over a controlled stdio subprocess."""
    prompt_ready = asyncio.Event()
    exited = asyncio.Event()
    stdout = asyncio.StreamReader()
    process = Mock(spec=asyncio.subprocess.Process, returncode=None, stdout=stdout)
    process.stderr = asyncio.StreamReader()
    process.stdin = Mock()
    process.stdin.drain = AsyncMock()
    process.wait = exited.wait

    init_messages: list[dict[str, Any]] = []
    cancel_messages: list[dict[str, Any]] = []
    prompt_id: int | None = None

    def respond(request_id: int, result: dict[str, Any]) -> None:
        stdout.feed_data(json.dumps({"id": request_id, "result": result}).encode() + b"\n")

    def reset_prompt_ready() -> None:
        prompt_ready.clear()

    def write(data: bytes) -> None:
        nonlocal prompt_id
        message = json.loads(data)
        method = message["method"]
        if method == "initialize":
            init_messages.append(message)
            agent_caps: dict[str, Any] = (
                {"_meta": {"com.example/demo": {"version": 1, "features": []}}} if opted else {}
            )
            respond(message["id"], {"protocolVersion": 1, "agentCapabilities": agent_caps})
        elif method == "session/new":
            respond(message["id"], {"sessionId": "stub"})
        elif method == "session/prompt":
            prompt_id = message["id"]
            prompt_ready.set()
        elif method == "session/cancel":
            cancel_messages.append(message)
            if prompt_id is not None:
                active_prompt_id = prompt_id
                prompt_id = None
                respond(active_prompt_id, {"stopReason": "cancelled"})

    def terminate(target: object) -> None:
        assert target is process
        process.returncode = -15
        exited.set()

    process.stdin.write.side_effect = write
    monkeypatch.setattr(
        acp,
        "asyncio",
        SimpleNamespace(
            **(vars(asyncio) | {"create_subprocess_exec": AsyncMock(return_value=process)})
        ),
    )
    monkeypatch.setattr(acp._proc, "terminate_tree", terminate)
    monkeypatch.setattr(acp._proc, "kill_tree", terminate)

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

    return adapter, executor, init_messages, cancel_messages, prompt_ready, reset_prompt_ready


@pytest.mark.parametrize("opted", [False, True], ids=["non_opted", "opted"])
@pytest.mark.parametrize("unwind", ["clean", "abandoned"])
async def test_interrupt_sends_single_session_cancel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    opted: bool,
    unwind: Literal["clean", "abandoned"],
) -> None:
    """One interrupt sends exactly one session/cancel for both opted and non-opted chats."""
    adapter, executor, init_messages, cancel_messages, prompt_ready, reset_prompt = (
        _make_stub_acp_adapter(monkeypatch, tmp_path, opted=opted)
    )
    ctx = _make_turn_ctx(opted=opted)
    adapter._in_flight[ctx.response_id] = ctx
    task = asyncio.create_task(adapter.run_turn(_build_turn_request("hi", opted=opted), ctx))
    try:
        await asyncio.wait_for(prompt_ready.wait(), timeout=2)
        assert len(init_messages) == 1
        client_meta = init_messages[0]["params"]["clientCapabilities"].get("_meta") or {}
        assert ("ai.omnigent/extensionRelay" in client_meta) is opted

        reply = await asyncio.wait_for(adapter._handle_interrupt_event(), timeout=2)
        assert reply.status_code == 204
        assert ctx.cancelled.is_set()

        if unwind == "clean":
            await asyncio.wait_for(task, timeout=2)
        else:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.wait_for(adapter.on_shutdown(), timeout=acp.ACP_REAP_TIMEOUT_SECONDS + 1)

        assert len(cancel_messages) == 1

        # On opted clean unwind, the executor survives; a later interrupt on turn 2
        # must still send one fresh session/cancel (per-turn deduplication).
        if opted and unwind == "clean":
            assert adapter._executor is executor
            adapter._in_flight.pop(ctx.response_id, None)
            reset_prompt()
            ctx2 = _make_turn_ctx(opted=True)
            adapter._in_flight[ctx2.response_id] = ctx2
            task2 = asyncio.create_task(
                adapter.run_turn(_build_turn_request("second turn", opted=True), ctx2)
            )
            try:
                await asyncio.wait_for(prompt_ready.wait(), timeout=2)
                reply2 = await asyncio.wait_for(adapter._handle_interrupt_event(), timeout=2)
                assert reply2.status_code == 204
                await asyncio.wait_for(task2, timeout=2)
                assert ctx2.cancelled.is_set()
                assert len(cancel_messages) == 2
            finally:
                task2.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task2
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await adapter.on_shutdown()


@pytest.mark.parametrize("opted", [False, True], ids=["non_opted", "opted"])
async def test_watchdog_abnormal_exit_still_sends_session_cancel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    opted: bool,
) -> None:
    """Watchdog/abnormal cancellation without prior interrupt still sends session/cancel."""
    adapter, _executor, _init_messages, cancel_messages, prompt_ready, _reset_prompt = (
        _make_stub_acp_adapter(monkeypatch, tmp_path, opted=opted)
    )
    ctx = _make_turn_ctx(opted=opted)
    adapter._in_flight[ctx.response_id] = ctx
    task = asyncio.create_task(adapter.run_turn(_build_turn_request("hi", opted=opted), ctx))
    try:
        await asyncio.wait_for(prompt_ready.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(adapter.on_shutdown(), timeout=acp.ACP_REAP_TIMEOUT_SECONDS + 1)
        assert len(cancel_messages) == 1
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await adapter.on_shutdown()
