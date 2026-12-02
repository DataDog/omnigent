"""Regression tests ensuring orphaned ACP agent requests always get a terminal reply."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any, Literal

import pytest

from omnigent.inner import acp_executor as acp_executor_module
from omnigent.inner.executor import ExecutorError, TextChunk, TurnComplete
from tests.acp_fakes.scripted_agent import make_scripted_acp_agent


class _RecordingBridge:
    """Minimal stand-in for the abnormal-exit bridge seam."""

    def __init__(self) -> None:
        self.reasons: list[str] = []

    async def cancel_all(self, *, reason: Literal["agent_gone"]) -> None:
        self.reasons.append(reason)


@pytest.mark.asyncio
async def test_permission_pending_when_consumer_cancels_gets_cancelled_outcome(
    tmp_path: Path,
) -> None:
    """Canceling mid-permission sends ACP cancelled outcome and cancels queued requests."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name="cancel_perm",
        prompt_steps=[
            {"op": "chunk", "text": "before "},
            {"op": "permission", "id": 601},
            {"op": "request", "id": 602, "method": "custom/pending_behind_perm", "params": {}},
            {"op": "wait_replies", "ids": [601, 602]},
            {"op": "done", "stop_reason": "cancelled"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge

    permission_started = asyncio.Event()
    permission_cancelled = asyncio.Event()

    async def block_permission(_tool_name: str, _tool_input: dict[str, Any]) -> bool:
        permission_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            permission_cancelled.set()
            raise
        return False

    ex._elicitation_handler = block_permission  # type: ignore[assignment]

    events: list[Any] = []

    async def consume() -> None:
        async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            events.append(ev)

    consumer = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(permission_started.wait(), timeout=2.0)
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer

        responses = await agent.wait_for_response_ids({601, 602})
    finally:
        await ex.close()

    assert permission_cancelled.is_set()
    assert len(responses[601]) == 1
    assert responses[601][0]["result"] == {"outcome": {"outcome": "cancelled"}}
    assert len(responses[602]) == 1
    assert responses[602][0]["error"]["code"] == -32800
    assert bridge.reasons == ["agent_gone"]


@pytest.mark.asyncio
async def test_non_permission_request_pending_when_consumer_cancels_gets_32800(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Canceling run_turn while a non-permission request is in-flight replies with -32800."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name="cancel_fs",
        fs_delegation=True,
        prompt_steps=[
            {
                "op": "request",
                "id": 701,
                "method": "fs/read_text_file",
                "params": {"path": "note.txt"},
            },
            {"op": "wait_replies", "ids": [701]},
            {"op": "done", "stop_reason": "cancelled"},
        ],
    )
    ex = agent.executor
    read_started = asyncio.Event()

    async def slow_fs_read(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        read_started.set()
        await asyncio.Future()
        return {"content": ""}

    monkeypatch.setattr(ex, "_handle_fs_read", slow_fs_read)

    async def consume() -> None:
        async for _ in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            pass

    consumer = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(read_started.wait(), timeout=2.0)
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer

        responses = await agent.wait_for_response_ids({701})
    finally:
        await ex.close()

    assert len(responses[701]) == 1
    assert responses[701][0]["error"]["code"] == -32800


@pytest.mark.asyncio
async def test_cancel_after_reply_written_does_not_duplicate_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Canceling once reply writing starts must not send a duplicate cancelled reply."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name="cancel_after_send",
        prompt_steps=[
            {"op": "permission", "id": 711},
            {"op": "wait_replies", "ids": [711]},
            {"op": "done"},
        ],
    )
    ex = agent.executor
    orig_send = ex._send
    consumer: asyncio.Task[None] | None = None

    async def cancel_during_reply_send(msg: dict[str, Any]) -> None:
        await orig_send(msg)
        if msg.get("id") == 711 and "method" not in msg:
            assert consumer is not None
            consumer.cancel()
            await asyncio.sleep(0)

    monkeypatch.setattr(ex, "_send", cancel_during_reply_send)

    async def consume() -> None:
        async for _ in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            pass

    consumer = asyncio.create_task(consume())
    try:
        with pytest.raises(asyncio.CancelledError):
            await consumer
        # FIFO barrier guarantees any stray duplicate reply would be logged before reading.
        responses = await agent.wait_for_barrier("after_cancel_711")
    finally:
        await ex.close()

    # Exactly one reply (the normal allow selection) — no duplicate cancelled outcome.
    assert len(responses[711]) == 1
    assert responses[711][0]["result"]["outcome"]["outcome"] == "selected"


@pytest.mark.asyncio
async def test_cancel_while_reply_waits_for_write_lock_sends_cancelled_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Canceling while _send waits on _write_lock sends the fallback cancelled outcome."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name="cancel_write_lock",
        prompt_steps=[
            {"op": "permission", "id": 721},
            {"op": "wait_replies", "ids": [721]},
            {"op": "done", "stop_reason": "cancelled"},
        ],
    )
    ex = agent.executor
    orig_send = ex._send
    lock_acquired = asyncio.Event()
    release_lock = asyncio.Event()
    send_entered = asyncio.Event()
    holder_task: asyncio.Task[None] | None = None

    async def hold_write_lock() -> None:
        async with ex._write_lock:
            lock_acquired.set()
            await release_lock.wait()

    async def approve_after_locking(_tool_name: str, _tool_input: dict[str, Any]) -> bool:
        nonlocal holder_task
        holder_task = asyncio.create_task(hold_write_lock())
        await asyncio.wait_for(lock_acquired.wait(), timeout=2.0)
        return True

    ex._elicitation_handler = approve_after_locking  # type: ignore[assignment]

    blocked_once = False

    async def observe_send(msg: dict[str, Any]) -> None:
        nonlocal blocked_once
        if not blocked_once and msg.get("id") == 721 and "method" not in msg:
            blocked_once = True
            send_entered.set()
            try:
                await orig_send(msg)
            except asyncio.CancelledError:
                release_lock.set()
                raise
            return
        await orig_send(msg)

    monkeypatch.setattr(ex, "_send", observe_send)

    async def consume() -> None:
        async for _ in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            pass

    consumer = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(send_entered.wait(), timeout=2.0)
        # Let _send enter `async with self._write_lock` before canceling.
        await asyncio.sleep(0)
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer
        if holder_task is not None:
            await asyncio.wait_for(holder_task, timeout=2.0)
        responses = await agent.wait_for_barrier("after_write_lock_cancel")
    finally:
        release_lock.set()
        await ex.close()

    assert len(responses[721]) == 1
    assert responses[721][0]["result"] == {"outcome": {"outcome": "cancelled"}}


@pytest.mark.asyncio
async def test_cancel_during_initial_prompt_send_answers_queued_requests_and_notifies_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Canceling during initial session/prompt send drains queued requests and calls bridge."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name="cancel_initial_prompt",
        prompt_steps=[],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge
    orig_send = ex._send
    prompt_send_started = asyncio.Event()

    async def block_prompt_send(msg: dict[str, Any]) -> None:
        if msg.get("method") == "session/prompt":
            ex._queue.put_nowait(
                {
                    "jsonrpc": "2.0",
                    "id": 731,
                    "method": "custom/queued_during_prompt_send",
                    "params": {"sessionId": "scripted-session-1"},
                }
            )
            ex._queue.put_nowait(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "scripted-session-1",
                        "update": {
                            "sessionUpdate": "config_option_update",
                            "configOptions": [
                                {"id": "model", "currentValue": "prompt-send-model"}
                            ],
                        },
                    },
                }
            )
            prompt_send_started.set()
            await asyncio.Future()
        await orig_send(msg)

    monkeypatch.setattr(ex, "_send", block_prompt_send)

    async def consume() -> None:
        async for _ in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            pass

    consumer = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(prompt_send_started.wait(), timeout=2.0)
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer
        responses = await agent.wait_for_barrier("after_prompt_send_cancel")
    finally:
        await ex.close()

    assert len(responses[731]) == 1
    assert responses[731][0]["error"]["code"] == -32800
    assert ex._active_model == "prompt-send-model"
    assert bridge.reasons == ["agent_gone"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_after_write", [False, True])
async def test_cancel_during_abnormal_exit_drain_completes_all_replies_and_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel_after_write: bool
) -> None:
    """Canceling mid-drain keeps unwritten requests, avoids duplicates, and calls bridge."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name=f"cancel_drain_{cancel_after_write}",
        prompt_steps=[],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge
    orig_send = ex._send
    consumer: asyncio.Task[None] | None = None
    cancelled_once = False

    async def intercept_send(msg: dict[str, Any]) -> None:
        nonlocal cancelled_once
        if msg.get("method") == "session/prompt":
            await orig_send(msg)
            ex._queue.put_nowait({"type": "error", "message": "reader failed"})
            ex._queue.put_nowait(
                {
                    "jsonrpc": "2.0",
                    "id": 741,
                    "method": "session/request_permission",
                    "params": {
                        "sessionId": "scripted-session-1",
                        "options": [{"optionId": "ok", "kind": "allow_once"}],
                    },
                }
            )
            ex._queue.put_nowait(
                {
                    "jsonrpc": "2.0",
                    "id": 742,
                    "method": "custom/second_in_drain",
                    "params": {"sessionId": "scripted-session-1"},
                }
            )
            ex._queue.put_nowait(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "scripted-session-1",
                        "update": {
                            "sessionUpdate": "config_option_update",
                            "configOptions": [
                                {"id": "model", "currentValue": "drain-cancel-model"}
                            ],
                        },
                    },
                }
            )
            return
        if not cancelled_once and msg.get("id") == 741 and "method" not in msg:
            cancelled_once = True
            assert consumer is not None
            if cancel_after_write:
                await orig_send(msg)
                consumer.cancel()
                await asyncio.sleep(0)
            else:
                consumer.cancel()
                await asyncio.sleep(0)
                await orig_send(msg)
            return
        await orig_send(msg)

    monkeypatch.setattr(ex, "_send", intercept_send)

    async def consume() -> None:
        async for _ in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            pass

    consumer = asyncio.create_task(consume())
    try:
        with pytest.raises(asyncio.CancelledError):
            await consumer
        responses = await agent.wait_for_barrier(f"after_drain_{cancel_after_write}")
    finally:
        await ex.close()

    assert len(responses[741]) == 1
    assert responses[741][0]["result"] == {"outcome": {"outcome": "cancelled"}}
    assert len(responses[742]) == 1
    assert responses[742][0]["error"]["code"] == -32800
    assert ex._active_model == "drain-cancel-model"
    assert bridge.reasons == ["agent_gone"]


@pytest.mark.asyncio
async def test_timeout_answers_queued_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Timeout answers queued requests, keeps config_option_update, and calls the bridge."""
    monkeypatch.setattr(acp_executor_module, "_PROMPT_TIMEOUT_SECONDS", 0.08)
    agent = make_scripted_acp_agent(
        tmp_path,
        name="timeout_queued",
        # Never answer session/prompt so the turn hits the idle timeout.
        prompt_steps=[],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge

    # Simulate the reader enqueuing a burst right as timeout teardown cancels the queue getter.
    orig_get = ex._queue.get
    injected = False

    async def get_with_teardown_burst() -> dict[str, Any]:
        nonlocal injected
        try:
            return await orig_get()
        except asyncio.CancelledError:
            if not injected:
                injected = True
                ex._queue.put_nowait(
                    {
                        "jsonrpc": "2.0",
                        "id": 801,
                        "method": "custom/pending_at_timeout",
                        "params": {"sessionId": "scripted-session-1"},
                    }
                )
                ex._queue.put_nowait(
                    {
                        "jsonrpc": "2.0",
                        "id": 802,
                        "method": "session/request_permission",
                        "params": {
                            "sessionId": "scripted-session-1",
                            "options": [{"optionId": "ok", "kind": "allow_once"}],
                        },
                    }
                )
                ex._queue.put_nowait(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": "scripted-session-1",
                            "update": {
                                "sessionUpdate": "config_option_update",
                                "configOptions": [
                                    {"id": "model", "currentValue": "timeout-model"}
                                ],
                            },
                        },
                    }
                )
            raise

    monkeypatch.setattr(ex._queue, "get", get_with_teardown_burst)

    events: list[Any] = []
    try:
        async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            events.append(ev)
        responses = await agent.wait_for_response_ids({801, 802})
    finally:
        await ex.close()

    assert len(events) == 1
    assert isinstance(events[0], ExecutorError)
    assert "Timeout" in events[0].message
    assert len(responses[801]) == 1
    assert responses[801][0]["error"]["code"] == -32800
    assert len(responses[802]) == 1
    assert responses[802][0]["result"] == {"outcome": {"outcome": "cancelled"}}
    assert ex._active_model == "timeout-model"
    assert bridge.reasons == ["agent_gone"]


@pytest.mark.asyncio
async def test_prompt_error_and_reader_error_answer_queued_requests(
    tmp_path: Path,
) -> None:
    """Prompt and stdout reader errors answer queued requests and notify the bridge."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name="prompt_error_queued",
        prompt_steps=[
            {"op": "permission", "id": 851},
            {"op": "request", "id": 852, "method": "custom/after_perm", "params": {}},
            {"op": "prompt_error", "code": -32000, "message": "turn failed"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge

    async def never_answer(_tool_name: str, _tool_input: dict[str, Any]) -> bool:
        await asyncio.Future()
        return False

    ex._elicitation_handler = never_answer  # type: ignore[assignment]

    events: list[Any] = []
    try:
        async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            events.append(ev)
        responses = await agent.wait_for_response_ids({851, 852})
    finally:
        await ex.close()

    assert isinstance(events[-1], ExecutorError)
    assert events[-1].message == "turn failed"
    assert len(responses[851]) == 1
    assert responses[851][0]["result"] == {"outcome": {"outcome": "cancelled"}}
    assert len(responses[852]) == 1
    assert responses[852][0]["error"]["code"] == -32800
    assert bridge.reasons == ["agent_gone"]

    # Reader error path: queued requests behind the error marker get -32800; config survives.
    reader_agent = make_scripted_acp_agent(
        tmp_path,
        name="reader_error_queued",
        prompt_steps=[],
    )
    rex = reader_agent.executor
    rbridge = _RecordingBridge()
    rex._elicitation_bridge = rbridge

    orig_send = rex._send

    async def inject_reader_error_on_prompt(msg: dict[str, Any]) -> None:
        await orig_send(msg)
        if msg.get("method") == "session/prompt":
            rex._queue.put_nowait({"type": "error", "message": "boom"})
            rex._queue.put_nowait(
                {
                    "jsonrpc": "2.0",
                    "id": 861,
                    "method": "custom/behind_reader_error",
                    "params": {"sessionId": "scripted-session-1"},
                }
            )
            rex._queue.put_nowait(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "scripted-session-1",
                        "update": {
                            "sessionUpdate": "config_option_update",
                            "configOptions": [{"id": "model", "currentValue": "reader-model"}],
                        },
                    },
                }
            )

    rex._send = inject_reader_error_on_prompt  # type: ignore[method-assign]

    reader_events: list[Any] = []
    try:
        async for ev in rex.run_turn([{"role": "user", "content": "go"}], [], ""):
            reader_events.append(ev)
        reader_responses = await reader_agent.wait_for_response_ids({861})
    finally:
        await rex.close()

    assert len(reader_events) == 1
    assert isinstance(reader_events[0], ExecutorError)
    assert "boom" in reader_events[0].message
    assert len(reader_responses[861]) == 1
    assert reader_responses[861][0]["error"]["code"] == -32800
    assert rex._active_model == "reader-model"
    assert rbridge.reasons == ["agent_gone"]


@pytest.mark.asyncio
async def test_eof_leaves_no_waiters(tmp_path: Path) -> None:
    """EOF mid-permission cancels waiters, clears pending futures, and notifies the bridge."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name="eof_mid_perm",
        prompt_steps=[
            {"op": "chunk", "text": "partial"},
            {"op": "permission", "id": 901},
            {"op": "request", "id": 902, "method": "custom/queued_before_eof", "params": {}},
            {"op": "wait_notification", "method": "test/trigger_eof"},
            {"op": "exit", "code": 0},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge

    permission_started = asyncio.Event()
    permission_cancelled = asyncio.Event()

    async def block_until_eof(_tool_name: str, _tool_input: dict[str, Any]) -> bool:
        permission_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            permission_cancelled.set()
            raise
        return False

    ex._elicitation_handler = block_until_eof  # type: ignore[assignment]

    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    loop_errors: list[dict[str, Any]] = []
    loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(ctx))

    events: list[Any] = []

    async def trigger_eof_once_waiting() -> None:
        await asyncio.wait_for(permission_started.wait(), timeout=2.0)
        await ex._send({"jsonrpc": "2.0", "method": "test/trigger_eof", "params": {}})

    trigger_task = asyncio.create_task(trigger_eof_once_waiting())
    try:
        async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            events.append(ev)
        await asyncio.wait_for(trigger_task, timeout=2.0)
        reader_task = ex._reader_task
        if reader_task is not None:
            await asyncio.wait_for(reader_task, timeout=2.0)
        gc.collect()
        await asyncio.sleep(0)
    finally:
        if not trigger_task.done():
            trigger_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await trigger_task
        loop.set_exception_handler(previous_handler)
        await ex.close()

    assert permission_started.is_set()
    assert permission_cancelled.is_set()
    assert any(isinstance(ev, TextChunk) and ev.text == "partial" for ev in events)
    assert isinstance(events[-1], ExecutorError)
    assert "ACP process error" in events[-1].message
    assert ex._pending == {}
    assert ex._turn_activity_event is None
    assert ex._queue.empty()
    assert bridge.reasons == ["agent_gone"]
    assert loop_errors == []


@pytest.mark.asyncio
async def test_normal_turn_wire_unchanged_and_skips_abnormal_exit_seam(
    tmp_path: Path,
) -> None:
    """Normal completion sends the single permission reply and skips abnormal-exit seam."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name="normal_path",
        prompt_steps=[
            {"op": "chunk", "text": "hello "},
            {"op": "permission", "id": 951},
            {"op": "wait_replies", "ids": [951]},
            {"op": "chunk", "text": "world"},
            {"op": "done"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge

    events: list[Any] = []
    try:
        async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            events.append(ev)
        responses = await agent.wait_for_response_ids({951})
    finally:
        await ex.close()

    assert isinstance(events[-1], TurnComplete)
    assert events[-1].response == "hello world"
    assert len(responses[951]) == 1
    assert responses[951][0]["result"] == {"outcome": {"outcome": "selected", "optionId": "ok"}}
    assert bridge.reasons == []


@pytest.mark.asyncio
async def test_generator_close_answers_queued_requests(tmp_path: Path) -> None:
    """Closing the run_turn async generator early (GeneratorExit) answers queued requests."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name="aclose_queued",
        prompt_steps=[
            {"op": "chunk", "text": "first"},
            {"op": "permission", "id": 961},
            {"op": "request", "id": 962, "method": "custom/behind_chunk", "params": {}},
            {"op": "wait_replies", "ids": [961, 962]},
            {"op": "done", "stop_reason": "cancelled"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge

    gen = ex.run_turn([{"role": "user", "content": "go"}], [], "")
    assert isinstance(gen, AsyncGenerator)
    try:
        first = await gen.__anext__()
        assert isinstance(first, TextChunk)
        assert first.text == "first"

        # Wait for the agent's two queued requests to arrive in the reader before closing.
        deadline = asyncio.get_running_loop().time() + 2.0
        while ex._queue.qsize() < 1 and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)

        await gen.aclose()
        responses = await agent.wait_for_response_ids({961, 962})
    finally:
        await ex.close()

    assert len(responses[961]) == 1
    assert responses[961][0]["result"] == {"outcome": {"outcome": "cancelled"}}
    assert len(responses[962]) == 1
    assert responses[962][0]["error"]["code"] == -32800
    assert bridge.reasons == ["agent_gone"]


@pytest.mark.asyncio
async def test_cancel_after_prompt_error_fallback_write_does_not_duplicate_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Canceling right after prompt-error fallback stdin.write() sends only one reply."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name="cancel_after_fallback",
        prompt_steps=[
            {"op": "permission", "id": 751},
            {"op": "wait_notification", "method": "test/send_prompt_error"},
            {"op": "prompt_error", "code": -32000, "message": "prompt boom"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge
    orig_send = ex._send
    permission_started = asyncio.Event()
    consumer: asyncio.Task[None] | None = None
    cancelled_once = False

    async def block_permission(_tool_name: str, _tool_input: dict[str, Any]) -> bool:
        permission_started.set()
        await asyncio.Future()
        return False

    ex._elicitation_handler = block_permission  # type: ignore[assignment]

    async def cancel_after_fallback_write(msg: dict[str, Any]) -> None:
        nonlocal cancelled_once
        await orig_send(msg)
        if not cancelled_once and msg.get("id") == 751 and "method" not in msg:
            cancelled_once = True
            assert consumer is not None
            consumer.cancel()
            await asyncio.sleep(0)

    monkeypatch.setattr(ex, "_send", cancel_after_fallback_write)

    async def trigger_prompt_error() -> None:
        await asyncio.wait_for(permission_started.wait(), timeout=2.0)
        await orig_send({"jsonrpc": "2.0", "method": "test/send_prompt_error", "params": {}})

    async def consume() -> None:
        async for _ in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            pass

    consumer = asyncio.create_task(consume())
    trigger_task = asyncio.create_task(trigger_prompt_error())
    try:
        with pytest.raises(asyncio.CancelledError):
            await consumer
        await asyncio.wait_for(trigger_task, timeout=2.0)
        responses = await agent.wait_for_barrier("after_fallback_cancel_751")
    finally:
        if not trigger_task.done():
            trigger_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await trigger_task
        await ex.close()

    assert len(responses[751]) == 1
    assert responses[751][0]["result"] == {"outcome": {"outcome": "cancelled"}}
    assert bridge.reasons == ["agent_gone"]


@pytest.mark.asyncio
async def test_aclose_cancelled_mid_drain_answers_queued_request_and_notifies_bridge(
    tmp_path: Path,
) -> None:
    """Canceling aclose() while _write_lock is held keeps cleanup alive until lock releases."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name="aclose_cancel_mid_drain",
        prompt_steps=[
            {"op": "chunk", "text": "first"},
            {"op": "request", "id": 971, "method": "custom/queued_for_aclose", "params": {}},
            {
                "op": "config_option_update",
                "config_options": [{"id": "model", "currentValue": "aclose-cancel-model"}],
            },
            {"op": "wait_replies", "ids": [971]},
            {"op": "done", "stop_reason": "cancelled"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge
    lock_acquired = asyncio.Event()
    release_lock = asyncio.Event()

    async def hold_write_lock() -> None:
        async with ex._write_lock:
            lock_acquired.set()
            await release_lock.wait()

    gen = ex.run_turn([{"role": "user", "content": "go"}], [], "")
    assert isinstance(gen, AsyncGenerator)
    holder: asyncio.Task[None] | None = None
    try:
        first = await gen.__anext__()
        assert isinstance(first, TextChunk)
        assert first.text == "first"

        # Wait until the queued request and config update have landed in _queue.
        deadline = asyncio.get_running_loop().time() + 2.0
        while ex._queue.qsize() < 1 and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)

        holder = asyncio.create_task(hold_write_lock())
        await asyncio.wait_for(lock_acquired.wait(), timeout=2.0)

        aclose_task = asyncio.create_task(gen.aclose())
        while not ex._abnormal_exit_tasks:
            await asyncio.sleep(0)
        aclose_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await aclose_task

        release_lock.set()
        await asyncio.wait_for(holder, timeout=2.0)
        await asyncio.wait_for(asyncio.gather(*tuple(ex._abnormal_exit_tasks)), timeout=2.0)
        responses = await agent.wait_for_barrier("after_aclose_cancel_971")
    finally:
        release_lock.set()
        if holder is not None and not holder.done():
            await holder
        await ex.close()

    assert len(responses[971]) == 1
    assert responses[971][0]["error"]["code"] == -32800
    assert ex._active_model == "aclose-cancel-model"
    assert bridge.reasons == ["agent_gone"]


@pytest.mark.asyncio
async def test_aclose_with_blocked_write_lock_times_out_and_closes_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blocked _write_lock hits drain timeout, closes transport, and notifies bridge."""
    monkeypatch.setattr(acp_executor_module, "_ABNORMAL_EXIT_DRAIN_TIMEOUT_SECONDS", 0.05)
    agent = make_scripted_acp_agent(
        tmp_path,
        name="aclose_blocked_timeout",
        prompt_steps=[
            {"op": "chunk", "text": "first"},
            {"op": "request", "id": 991, "method": "custom/blocked_write", "params": {}},
            {"op": "wait_replies", "ids": [991]},
            {"op": "done", "stop_reason": "cancelled"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge
    lock_acquired = asyncio.Event()
    release_lock = asyncio.Event()

    async def hold_write_lock() -> None:
        async with ex._write_lock:
            lock_acquired.set()
            await release_lock.wait()

    gen = ex.run_turn([{"role": "user", "content": "go"}], [], "")
    assert isinstance(gen, AsyncGenerator)
    holder: asyncio.Task[None] | None = None
    try:
        first = await gen.__anext__()
        assert isinstance(first, TextChunk)
        assert first.text == "first"

        deadline = asyncio.get_running_loop().time() + 2.0
        while ex._queue.qsize() < 1 and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)

        holder = asyncio.create_task(hold_write_lock())
        await asyncio.wait_for(lock_acquired.wait(), timeout=2.0)

        aclose_task = asyncio.create_task(gen.aclose())
        while not ex._abnormal_exit_tasks:
            await asyncio.sleep(0)
        # Repeated cancellations propagate cleanly while cleanup finishes under its deadline.
        aclose_task.cancel()
        aclose_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await aclose_task

        await asyncio.wait_for(asyncio.gather(*tuple(ex._abnormal_exit_tasks)), timeout=2.0)
        assert ex._proc is None
        assert not ex._abnormal_exit_tasks
        assert bridge.reasons == ["agent_gone"]
    finally:
        release_lock.set()
        if holder is not None and not holder.done():
            await holder
        await ex.close()


@pytest.mark.asyncio
async def test_outer_cancel_during_prompt_error_child_cleanup_propagates(
    tmp_path: Path,
) -> None:
    """Outer cancellation while awaiting child permission cleanup propagates CancelledError."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name="outer_cancel_child_cleanup",
        prompt_steps=[
            {"op": "permission", "id": 761},
            {"op": "wait_notification", "method": "test/send_prompt_error_2"},
            {"op": "prompt_error", "code": -32000, "message": "prompt boom"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge
    permission_started = asyncio.Event()
    child_cleanup_started = asyncio.Event()
    release_child_cleanup = asyncio.Event()

    async def block_with_async_cleanup(_tool_name: str, _tool_input: dict[str, Any]) -> bool:
        permission_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            child_cleanup_started.set()
            await release_child_cleanup.wait()
            raise
        return False

    ex._elicitation_handler = block_with_async_cleanup  # type: ignore[assignment]

    async def trigger_prompt_error() -> None:
        await asyncio.wait_for(permission_started.wait(), timeout=2.0)
        await ex._send({"jsonrpc": "2.0", "method": "test/send_prompt_error_2", "params": {}})

    async def consume() -> None:
        async for _ in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            pass

    consumer = asyncio.create_task(consume())
    trigger_task = asyncio.create_task(trigger_prompt_error())
    try:
        await asyncio.wait_for(child_cleanup_started.wait(), timeout=2.0)
        consumer.cancel()
        await asyncio.sleep(0)
        release_child_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await consumer
        await asyncio.wait_for(trigger_task, timeout=2.0)
        responses = await agent.wait_for_barrier("after_outer_cancel_761")
    finally:
        release_child_cleanup.set()
        if not trigger_task.done():
            trigger_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await trigger_task
        await ex.close()

    assert len(responses[761]) == 1
    assert responses[761][0]["result"] == {"outcome": {"outcome": "cancelled"}}
    assert bridge.reasons == ["agent_gone"]


@pytest.mark.asyncio
async def test_config_option_update_noted_only_once_across_abnormal_exit_and_reentry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserved config_option_update notes are applied only once even across re-drain."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name="config_once",
        prompt_steps=[
            {"op": "chunk", "text": "hi"},
            {"op": "request", "id": 995, "method": "custom/config_once", "params": {}},
            {
                "op": "config_option_update",
                "config_options": [{"id": "model", "currentValue": "once-model"}],
            },
            {"op": "wait_replies", "ids": [995]},
            {"op": "done", "stop_reason": "cancelled"},
        ],
    )
    ex = agent.executor
    orig_note = ex._note_config_options
    noted_calls: list[object] = []

    def spy_note(options: object) -> str | None:
        noted_calls.append(options)
        return orig_note(options)

    monkeypatch.setattr(ex, "_note_config_options", spy_note)
    lock_acquired = asyncio.Event()
    release_lock = asyncio.Event()

    async def hold_write_lock() -> None:
        async with ex._write_lock:
            lock_acquired.set()
            await release_lock.wait()

    gen = ex.run_turn([{"role": "user", "content": "go"}], [], "")
    assert isinstance(gen, AsyncGenerator)
    holder: asyncio.Task[None] | None = None
    try:
        first = await gen.__anext__()
        assert isinstance(first, TextChunk)
        assert first.text == "hi"
        noted_calls.clear()

        deadline = asyncio.get_running_loop().time() + 2.0
        while ex._queue.qsize() < 1 and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)

        holder = asyncio.create_task(hold_write_lock())
        await asyncio.wait_for(lock_acquired.wait(), timeout=2.0)

        aclose_task = asyncio.create_task(gen.aclose())
        while not ex._abnormal_exit_tasks:
            await asyncio.sleep(0)
        aclose_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await aclose_task

        release_lock.set()
        await asyncio.wait_for(holder, timeout=2.0)
        await asyncio.wait_for(asyncio.gather(*tuple(ex._abnormal_exit_tasks)), timeout=2.0)
        # Re-entering abnormal-exit drain and stale-queue drain must not re-note the item.
        await ex._answer_queued_agent_requests()
        await ex._drain_stale_queue()
        responses = await agent.wait_for_barrier("after_config_once_995")
    finally:
        release_lock.set()
        if holder is not None and not holder.done():
            await holder
        await ex.close()

    assert len(responses[995]) == 1
    assert responses[995][0]["error"]["code"] == -32800
    assert ex._active_model == "once-model"
    assert noted_calls == [[{"id": "model", "currentValue": "once-model"}]]


@pytest.mark.asyncio
async def test_followup_request_arriving_during_drain_is_also_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request arriving while draining an earlier reply is also answered."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name="followup_during_drain",
        prompt_steps=[
            {"op": "chunk", "text": "start"},
            {"op": "request", "id": 981, "method": "custom/first_in_drain", "params": {}},
            {
                "op": "config_option_update",
                "config_options": [{"id": "model", "currentValue": "drain-model-1"}],
            },
            {"op": "wait_replies", "ids": [981, 982]},
            {"op": "done", "stop_reason": "cancelled"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge
    orig_send = ex._send
    injected_followup = False

    async def enqueue_followup_during_first_reply(msg: dict[str, Any]) -> None:
        nonlocal injected_followup
        if not injected_followup and msg.get("id") == 981 and "method" not in msg:
            injected_followup = True
            ex._queue.put_nowait(
                {
                    "jsonrpc": "2.0",
                    "id": 982,
                    "method": "custom/arrived_during_drain",
                    "params": {"sessionId": "scripted-session-1"},
                }
            )
            ex._queue.put_nowait(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "scripted-session-1",
                        "update": {
                            "sessionUpdate": "config_option_update",
                            "configOptions": [{"id": "model", "currentValue": "drain-model-2"}],
                        },
                    },
                }
            )
        await orig_send(msg)

    monkeypatch.setattr(ex, "_send", enqueue_followup_during_first_reply)

    gen = ex.run_turn([{"role": "user", "content": "go"}], [], "")
    assert isinstance(gen, AsyncGenerator)
    try:
        first = await gen.__anext__()
        assert isinstance(first, TextChunk)
        assert first.text == "start"

        deadline = asyncio.get_running_loop().time() + 2.0
        while ex._queue.qsize() < 1 and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)

        await gen.aclose()
        responses = await agent.wait_for_barrier("after_followup_drain_982")

        remaining_items: list[dict[str, Any]] = []
        while not ex._queue.empty():
            remaining_items.append(ex._queue.get_nowait())
    finally:
        await ex.close()

    assert len(responses[981]) == 1
    assert responses[981][0]["error"]["code"] == -32800
    assert len(responses[982]) == 1
    assert responses[982][0]["error"]["code"] == -32800
    assert ex._active_model == "drain-model-2"
    assert bridge.reasons == ["agent_gone"]
    assert remaining_items
    assert all(
        item.get("method") == "session/update"
        and item.get("params", {}).get("update", {}).get("sessionUpdate") == "config_option_update"
        for item in remaining_items
    )


@pytest.mark.asyncio
async def test_drain_timeout_restart_does_not_leak_old_requests_or_config_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drain timeout discards dead transport frames before a replacement process runs."""
    monkeypatch.setattr(acp_executor_module, "_ABNORMAL_EXIT_DRAIN_TIMEOUT_SECONDS", 0.05)
    agent = make_scripted_acp_agent(
        tmp_path,
        name="drain_timeout_restart",
        prompt_steps=[
            {"op": "chunk", "text": "old-turn"},
            {"op": "request", "id": 992, "method": "custom/stale_old_proc", "params": {}},
            {
                "op": "config_option_update",
                "config_options": [{"id": "model", "currentValue": "stale-old-model"}],
            },
            {"op": "wait_replies", "ids": [992]},
            {"op": "done", "stop_reason": "cancelled"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge
    seen_old_request = asyncio.Event()
    seen_old_config = asyncio.Event()
    orig_put = ex._queue.put

    async def track_put(item: dict[str, Any]) -> None:
        await orig_put(item)
        if item.get("id") == 992:
            seen_old_request.set()
        elif (
            item.get("method") == "session/update"
            and isinstance(item.get("params"), dict)
            and isinstance(item["params"].get("update"), dict)
            and item["params"]["update"].get("sessionUpdate") == "config_option_update"
        ):
            seen_old_config.set()

    monkeypatch.setattr(ex._queue, "put", track_put)
    lock_acquired = asyncio.Event()
    release_lock = asyncio.Event()

    async def hold_write_lock() -> None:
        async with ex._write_lock:
            lock_acquired.set()
            await release_lock.wait()

    gen = ex.run_turn([{"role": "user", "content": "turn 1"}], [], "")
    assert isinstance(gen, AsyncGenerator)
    holder: asyncio.Task[None] | None = None
    try:
        first = await gen.__anext__()
        assert isinstance(first, TextChunk)
        assert first.text == "old-turn"

        # Wait until the reader has queued both the old request and old config update.
        await asyncio.wait_for(
            asyncio.gather(seen_old_request.wait(), seen_old_config.wait()), timeout=2.0
        )

        holder = asyncio.create_task(hold_write_lock())
        await asyncio.wait_for(lock_acquired.wait(), timeout=2.0)

        aclose_task = asyncio.create_task(gen.aclose())
        while not ex._abnormal_exit_tasks:
            await asyncio.sleep(0)
        aclose_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await aclose_task

        await asyncio.wait_for(ex._await_abnormal_exit_tasks(), timeout=2.0)
        assert ex._proc is None
        assert ex._queue.empty()
        assert ex._active_model is None
        assert bridge.reasons == ["agent_gone"]

        # Release the write lock, rewrite the script for the replacement process, and run turn 2.
        release_lock.set()
        await asyncio.wait_for(holder, timeout=2.0)
        script_path = tmp_path / "scripted_spec_drain_timeout_restart.json"
        script_path.write_text(
            json.dumps(
                {
                    "session_id": "scripted-session-2",
                    "prompt_steps": [
                        {"op": "chunk", "text": "fresh-turn"},
                        {"op": "done", "stop_reason": "end_turn"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        agent.log_path.write_text("", encoding="utf-8")

        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "turn 2"}], [], "")]
        assert any(isinstance(ev, TextChunk) and ev.text == "fresh-turn" for ev in events)
        assert any(isinstance(ev, TurnComplete) for ev in events)
        responses = await agent.wait_for_barrier("after_replacement_turn_2")
    finally:
        release_lock.set()
        if holder is not None and not holder.done():
            await holder
        await ex.close()

    assert 992 not in responses
    assert ex._active_model is None
    assert bridge.reasons == ["agent_gone"]


@pytest.mark.asyncio
async def test_cancel_in_flight_permission_with_blocked_write_lock_times_out_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Canceling an in-flight permission while _write_lock is held obeys drain timeout."""
    monkeypatch.setattr(acp_executor_module, "_ABNORMAL_EXIT_DRAIN_TIMEOUT_SECONDS", 0.05)
    agent = make_scripted_acp_agent(
        tmp_path,
        name="cancel_inflight_perm_blocked",
        prompt_steps=[
            {"op": "permission", "id": 993},
            {"op": "wait_replies", "ids": [993]},
            {"op": "done", "stop_reason": "cancelled"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge
    permission_started = asyncio.Event()
    lock_acquired = asyncio.Event()
    release_lock = asyncio.Event()

    async def block_permission(_tool_name: str, _tool_input: dict[str, Any]) -> bool:
        permission_started.set()
        await asyncio.Future()
        return False

    async def hold_write_lock() -> None:
        async with ex._write_lock:
            lock_acquired.set()
            await release_lock.wait()

    ex._elicitation_handler = block_permission  # type: ignore[assignment]

    async def consume() -> None:
        async for _ in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            pass

    consumer = asyncio.create_task(consume())
    holder: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(permission_started.wait(), timeout=2.0)
        holder = asyncio.create_task(hold_write_lock())
        await asyncio.wait_for(lock_acquired.wait(), timeout=2.0)

        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(consumer, timeout=2.0)

        await asyncio.wait_for(ex._await_abnormal_exit_tasks(), timeout=2.0)
        assert ex._proc is None
        assert ex._queue.empty()
        assert bridge.reasons == ["agent_gone"]
    finally:
        release_lock.set()
        if holder is not None and not holder.done():
            await holder
        await ex.close()


@pytest.mark.asyncio
async def test_cancelling_close_does_not_cancel_shared_abnormal_exit_cleanup_task(
    tmp_path: Path,
) -> None:
    """Canceling close() while it joins abnormal-exit cleanup keeps the cleanup task alive."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name="cancel_close_keeps_cleanup",
        prompt_steps=[
            {"op": "chunk", "text": "hi"},
            {"op": "request", "id": 994, "method": "custom/survive_close", "params": {}},
            {"op": "wait_replies", "ids": [994]},
            {"op": "done", "stop_reason": "cancelled"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge
    lock_acquired = asyncio.Event()
    release_lock = asyncio.Event()

    async def hold_write_lock() -> None:
        async with ex._write_lock:
            lock_acquired.set()
            await release_lock.wait()

    gen = ex.run_turn([{"role": "user", "content": "go"}], [], "")
    assert isinstance(gen, AsyncGenerator)
    holder: asyncio.Task[None] | None = None
    try:
        first = await gen.__anext__()
        assert isinstance(first, TextChunk)
        assert first.text == "hi"

        deadline = asyncio.get_running_loop().time() + 2.0
        while ex._queue.qsize() < 1 and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)

        holder = asyncio.create_task(hold_write_lock())
        await asyncio.wait_for(lock_acquired.wait(), timeout=2.0)

        aclose_task = asyncio.create_task(gen.aclose())
        while not ex._abnormal_exit_tasks:
            await asyncio.sleep(0)
        cleanup_task = next(iter(ex._abnormal_exit_tasks))
        aclose_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await aclose_task

        # Start close(), let it enter _await_abnormal_exit_tasks(), then cancel close().
        close_task = asyncio.create_task(ex.close())
        await asyncio.sleep(0)
        close_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await close_task
        assert not cleanup_task.cancelled()

        # Releasing the write lock lets the shielded cleanup task finish its reply and bridge.
        release_lock.set()
        await asyncio.wait_for(holder, timeout=2.0)
        await asyncio.wait_for(ex._await_abnormal_exit_tasks(), timeout=2.0)
        responses = await agent.wait_for_barrier("after_close_cancel_994")
    finally:
        release_lock.set()
        if holder is not None and not holder.done():
            await holder
        await ex.close()

    assert len(responses[994]) == 1
    assert responses[994][0]["error"]["code"] == -32800
    assert bridge.reasons == ["agent_gone"]


@pytest.mark.asyncio
async def test_prompt_error_with_blocked_write_lock_times_out_and_closes_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prompt error during a pending permission obeys drain timeout when _write_lock is held."""
    monkeypatch.setattr(acp_executor_module, "_ABNORMAL_EXIT_DRAIN_TIMEOUT_SECONDS", 0.05)
    agent = make_scripted_acp_agent(
        tmp_path,
        name="prompt_error_blocked_write",
        prompt_steps=[
            {"op": "permission", "id": 996},
            {"op": "wait_notification", "method": "test/send_prompt_error_blocked"},
            {"op": "prompt_error", "code": -32000, "message": "prompt boom"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge
    permission_started = asyncio.Event()
    child_cancelling = asyncio.Event()
    lock_acquired = asyncio.Event()
    release_lock = asyncio.Event()

    async def block_until_lock_held(_tool_name: str, _tool_input: dict[str, Any]) -> bool:
        permission_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            child_cancelling.set()
            await lock_acquired.wait()
            raise
        return False

    async def hold_write_lock() -> None:
        await asyncio.wait_for(child_cancelling.wait(), timeout=2.0)
        async with ex._write_lock:
            lock_acquired.set()
            await release_lock.wait()

    ex._elicitation_handler = block_until_lock_held  # type: ignore[assignment]

    async def trigger_prompt_error() -> None:
        await asyncio.wait_for(permission_started.wait(), timeout=2.0)
        await ex._send(
            {"jsonrpc": "2.0", "method": "test/send_prompt_error_blocked", "params": {}}
        )

    async def consume() -> list[object]:
        return [ev async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], "")]

    holder = asyncio.create_task(hold_write_lock())
    trigger_task = asyncio.create_task(trigger_prompt_error())
    try:
        events = await asyncio.wait_for(consume(), timeout=2.0)
        await asyncio.wait_for(trigger_task, timeout=2.0)
        # Assert timeout tore down the transport while _write_lock is held and before close().
        assert ex._proc is None
        assert ex._queue.empty()
        assert bridge.reasons == ["agent_gone"]
    finally:
        child_cancelling.set()
        lock_acquired.set()
        release_lock.set()
        for task in (holder, trigger_task):
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        await ex.close()

    assert any(isinstance(ev, ExecutorError) and "prompt boom" in ev.message for ev in events)


@pytest.mark.asyncio
async def test_prompt_error_while_permission_pending_preserves_buffered_text_chunk(
    tmp_path: Path,
) -> None:
    """Buffered text chunks are yielded before prompt error when a permission is pending."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name="prompt_error_buffered_chunk",
        prompt_steps=[
            {"op": "permission", "id": 997},
            {"op": "wait_notification", "method": "test/send_chunk_and_prompt_error"},
            {"op": "chunk", "text": "buffered before error"},
            {"op": "prompt_error", "code": -32000, "message": "prompt boom"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge
    permission_started = asyncio.Event()

    async def block_permission(_tool_name: str, _tool_input: dict[str, Any]) -> bool:
        permission_started.set()
        await asyncio.Future()
        return False

    ex._elicitation_handler = block_permission  # type: ignore[assignment]

    async def trigger_chunk_and_error() -> None:
        await asyncio.wait_for(permission_started.wait(), timeout=2.0)
        await ex._send(
            {"jsonrpc": "2.0", "method": "test/send_chunk_and_prompt_error", "params": {}}
        )

    async def consume() -> list[object]:
        return [ev async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], "")]

    trigger_task = asyncio.create_task(trigger_chunk_and_error())
    try:
        events = await asyncio.wait_for(consume(), timeout=2.0)
        await asyncio.wait_for(trigger_task, timeout=2.0)
        responses = await agent.wait_for_barrier("after_buffered_chunk_997")
    finally:
        if not trigger_task.done():
            trigger_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await trigger_task
        await ex.close()

    text_indices = [
        idx
        for idx, ev in enumerate(events)
        if isinstance(ev, TextChunk) and ev.text == "buffered before error"
    ]
    error_indices = [
        idx
        for idx, ev in enumerate(events)
        if isinstance(ev, ExecutorError) and "prompt boom" in ev.message
    ]
    assert text_indices
    assert error_indices
    assert text_indices[0] < error_indices[0]
    assert len(responses[997]) == 1
    assert responses[997][0]["result"] == {"outcome": {"outcome": "cancelled"}}
    assert bridge.reasons == ["agent_gone"]


@pytest.mark.asyncio
async def test_reader_error_while_permission_pending_preserves_non_retryable_classification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stdout reader failure during a pending permission yields retryable=False."""
    agent = make_scripted_acp_agent(
        tmp_path,
        name="reader_error_pending_perm",
        prompt_steps=[
            {"op": "permission", "id": 998},
            {"op": "wait_notification", "method": "test/trigger_reader_error"},
            {"op": "chunk", "text": "trigger-readline"},
            {"op": "wait_replies", "ids": [998]},
            {"op": "done", "stop_reason": "cancelled"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge
    permission_started = asyncio.Event()
    fail_next_readline = False
    orig_start = ex._start_process

    async def wrapped_start() -> None:
        await orig_start()
        assert ex._proc is not None and ex._proc.stdout is not None
        orig_readline = ex._proc.stdout.readline

        async def failing_readline() -> bytes:
            line = await orig_readline()
            if fail_next_readline:
                raise RuntimeError("simulated stdout reader crash")
            return line

        monkeypatch.setattr(ex._proc.stdout, "readline", failing_readline)

    monkeypatch.setattr(ex, "_start_process", wrapped_start)

    async def block_permission(_tool_name: str, _tool_input: dict[str, Any]) -> bool:
        permission_started.set()
        await asyncio.Future()
        return False

    ex._elicitation_handler = block_permission  # type: ignore[assignment]

    async def trigger_reader_failure() -> None:
        nonlocal fail_next_readline
        await asyncio.wait_for(permission_started.wait(), timeout=2.0)
        fail_next_readline = True
        await ex._send({"jsonrpc": "2.0", "method": "test/trigger_reader_error", "params": {}})

    async def consume() -> list[object]:
        return [ev async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], "")]

    trigger_task = asyncio.create_task(trigger_reader_failure())
    try:
        events = await asyncio.wait_for(consume(), timeout=2.0)
        await asyncio.wait_for(trigger_task, timeout=2.0)
        responses = await agent.wait_for_barrier("after_reader_error_998")
    finally:
        if not trigger_task.done():
            trigger_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await trigger_task
        await ex.close()

    errors = [ev for ev in events if isinstance(ev, ExecutorError)]
    assert len(errors) == 1
    assert "ACP stdout reader failed" in errors[0].message
    assert "simulated stdout reader crash" in errors[0].message
    assert errors[0].retryable is False
    assert len(responses[998]) == 1
    assert responses[998][0]["result"] == {"outcome": {"outcome": "cancelled"}}
    assert bridge.reasons == ["agent_gone"]


@pytest.mark.asyncio
async def test_prompt_error_blocked_write_preserves_buffered_chunks_and_isolates_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Timed-out prompt-error fallback yields buffered chunks without leaking to restart."""
    monkeypatch.setattr(acp_executor_module, "_ABNORMAL_EXIT_DRAIN_TIMEOUT_SECONDS", 0.05)
    agent = make_scripted_acp_agent(
        tmp_path,
        name="prompt_error_blocked_chunks",
        prompt_steps=[
            {"op": "permission", "id": 999},
            {"op": "wait_notification", "method": "test/send_chunks_and_prompt_error"},
            {"op": "chunk", "text": "partial one"},
            {"op": "chunk", "text": "partial two"},
            {
                "op": "config_option_update",
                "config_options": [{"id": "model", "currentValue": "dead-transport-model"}],
            },
            {"op": "request", "id": 1000, "method": "custom/dead_queued_req", "params": {}},
            {"op": "prompt_error", "code": -32000, "message": "prompt boom"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge
    permission_started = asyncio.Event()
    child_cancelling = asyncio.Event()
    lock_acquired = asyncio.Event()
    release_lock = asyncio.Event()

    async def block_until_lock_held(_tool_name: str, _tool_input: dict[str, Any]) -> bool:
        permission_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            child_cancelling.set()
            await lock_acquired.wait()
            raise
        return False

    async def hold_write_lock() -> None:
        await asyncio.wait_for(child_cancelling.wait(), timeout=2.0)
        async with ex._write_lock:
            lock_acquired.set()
            await release_lock.wait()

    ex._elicitation_handler = block_until_lock_held  # type: ignore[assignment]

    async def trigger_error() -> None:
        await asyncio.wait_for(permission_started.wait(), timeout=2.0)
        await ex._send(
            {"jsonrpc": "2.0", "method": "test/send_chunks_and_prompt_error", "params": {}}
        )

    async def consume() -> list[object]:
        return [ev async for ev in ex.run_turn([{"role": "user", "content": "turn 1"}], [], "")]

    holder = asyncio.create_task(hold_write_lock())
    trigger_task = asyncio.create_task(trigger_error())
    try:
        events = await asyncio.wait_for(consume(), timeout=2.0)
        await asyncio.wait_for(trigger_task, timeout=2.0)
        # Assert timeout retired the transport before releasing the lock or calling close().
        assert ex._proc is None
        assert ex._queue.empty()
        assert ex._active_model is None
        assert bridge.reasons == ["agent_gone"]

        # Release lock and run a fresh replacement turn to prove no old frames leak.
        release_lock.set()
        await asyncio.wait_for(holder, timeout=2.0)
        script_path = tmp_path / "scripted_spec_prompt_error_blocked_chunks.json"
        script_path.write_text(
            json.dumps(
                {
                    "session_id": "scripted-session-2",
                    "prompt_steps": [
                        {"op": "chunk", "text": "replacement ok"},
                        {"op": "done", "stop_reason": "end_turn"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        agent.log_path.write_text("", encoding="utf-8")
        turn2_events = [
            ev async for ev in ex.run_turn([{"role": "user", "content": "turn 2"}], [], "")
        ]
        responses = await agent.wait_for_barrier("after_replacement_turn_999")
    finally:
        child_cancelling.set()
        lock_acquired.set()
        release_lock.set()
        for task in (holder, trigger_task):
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        await ex.close()

    texts = [ev.text for ev in events if isinstance(ev, TextChunk)]
    assert texts == ["partial one", "partial two"]
    errors = [ev for ev in events if isinstance(ev, ExecutorError)]
    assert len(errors) == 1
    assert "prompt boom" in errors[0].message
    assert any(isinstance(ev, TextChunk) and ev.text == "replacement ok" for ev in turn2_events)
    assert any(isinstance(ev, TurnComplete) for ev in turn2_events)
    assert 999 not in responses
    assert 1000 not in responses
    assert ex._active_model is None
    assert bridge.reasons == ["agent_gone"]


@pytest.mark.asyncio
async def test_reader_error_blocked_write_preserves_buffered_chunks_and_non_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Timed-out reader-error fallback yields buffered chunks and retryable=False."""
    monkeypatch.setattr(acp_executor_module, "_ABNORMAL_EXIT_DRAIN_TIMEOUT_SECONDS", 0.05)
    agent = make_scripted_acp_agent(
        tmp_path,
        name="reader_error_blocked_chunks",
        prompt_steps=[
            {"op": "permission", "id": 1001},
            {"op": "wait_notification", "method": "test/send_chunks_and_reader_error"},
            {"op": "chunk", "text": "partial one"},
            {"op": "chunk", "text": "partial two"},
            {"op": "chunk", "text": "trigger-reader-crash"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge
    permission_started = asyncio.Event()
    seen_reader_error = asyncio.Event()
    child_cancelling = asyncio.Event()
    lock_acquired = asyncio.Event()
    release_lock = asyncio.Event()
    orig_put = ex._queue.put

    async def track_put(item: dict[str, Any]) -> None:
        await orig_put(item)
        if isinstance(item, dict) and item.get("type") == "error":
            seen_reader_error.set()

    monkeypatch.setattr(ex._queue, "put", track_put)
    orig_start = ex._start_process

    async def wrapped_start() -> None:
        await orig_start()
        assert ex._proc is not None and ex._proc.stdout is not None
        orig_readline = ex._proc.stdout.readline

        async def failing_readline() -> bytes:
            line = await orig_readline()
            if b"trigger-reader-crash" in line:
                raise RuntimeError("simulated stdout reader crash")
            return line

        monkeypatch.setattr(ex._proc.stdout, "readline", failing_readline)

    monkeypatch.setattr(ex, "_start_process", wrapped_start)

    async def block_until_lock_held(_tool_name: str, _tool_input: dict[str, Any]) -> bool:
        permission_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            child_cancelling.set()
            await asyncio.wait_for(
                asyncio.gather(seen_reader_error.wait(), lock_acquired.wait()), timeout=2.0
            )
            raise
        return False

    async def hold_write_lock() -> None:
        await asyncio.wait_for(child_cancelling.wait(), timeout=2.0)
        async with ex._write_lock:
            lock_acquired.set()
            await release_lock.wait()

    ex._elicitation_handler = block_until_lock_held  # type: ignore[assignment]

    async def trigger_error() -> None:
        await asyncio.wait_for(permission_started.wait(), timeout=2.0)
        await ex._send(
            {"jsonrpc": "2.0", "method": "test/send_chunks_and_reader_error", "params": {}}
        )

    async def consume() -> list[object]:
        return [ev async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], "")]

    holder = asyncio.create_task(hold_write_lock())
    trigger_task = asyncio.create_task(trigger_error())
    try:
        events = await asyncio.wait_for(consume(), timeout=2.0)
        await asyncio.wait_for(trigger_task, timeout=2.0)
        assert ex._proc is None
        assert ex._queue.empty()
        assert bridge.reasons == ["agent_gone"]
    finally:
        seen_reader_error.set()
        child_cancelling.set()
        lock_acquired.set()
        release_lock.set()
        for task in (holder, trigger_task):
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        await ex.close()

    texts = [ev.text for ev in events if isinstance(ev, TextChunk)]
    assert texts == ["partial one", "partial two"]
    errors = [ev for ev in events if isinstance(ev, ExecutorError)]
    assert len(errors) == 1
    assert "ACP stdout reader failed" in errors[0].message
    assert "simulated stdout reader crash" in errors[0].message
    assert errors[0].retryable is False


@pytest.mark.asyncio
async def test_prompt_error_blocked_write_discards_prefetched_config_option_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prefetched config_option_update held by getter is discarded on fallback timeout."""
    monkeypatch.setattr(acp_executor_module, "_ABNORMAL_EXIT_DRAIN_TIMEOUT_SECONDS", 0.05)
    agent = make_scripted_acp_agent(
        tmp_path,
        name="prompt_error_prefetched_config",
        prompt_steps=[
            {"op": "permission", "id": 1002},
            {"op": "wait_notification", "method": "test/send_config_first_and_prompt_error"},
            {
                "op": "config_option_update",
                "config_options": [{"id": "model", "currentValue": "stale-prefetched"}],
            },
            {"op": "chunk", "text": "partial after stale config"},
            {"op": "request", "id": 1003, "method": "custom/stale_after_config", "params": {}},
            {"op": "prompt_error", "code": -32000, "message": "prompt boom"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge
    permission_started = asyncio.Event()
    child_cancelling = asyncio.Event()
    lock_acquired = asyncio.Event()
    release_lock = asyncio.Event()

    async def block_until_lock_held(_tool_name: str, _tool_input: dict[str, Any]) -> bool:
        permission_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            child_cancelling.set()
            await lock_acquired.wait()
            raise
        return False

    async def hold_write_lock() -> None:
        await asyncio.wait_for(child_cancelling.wait(), timeout=2.0)
        async with ex._write_lock:
            lock_acquired.set()
            await release_lock.wait()

    ex._elicitation_handler = block_until_lock_held  # type: ignore[assignment]

    async def trigger_error() -> None:
        await asyncio.wait_for(permission_started.wait(), timeout=2.0)
        await ex._send(
            {
                "jsonrpc": "2.0",
                "method": "test/send_config_first_and_prompt_error",
                "params": {},
            }
        )

    async def consume() -> list[object]:
        return [ev async for ev in ex.run_turn([{"role": "user", "content": "turn 1"}], [], "")]

    holder = asyncio.create_task(hold_write_lock())
    trigger_task = asyncio.create_task(trigger_error())
    try:
        events = await asyncio.wait_for(consume(), timeout=2.0)
        await asyncio.wait_for(trigger_task, timeout=2.0)
        # Assert timeout retired the transport and dropped stale-prefetched before close().
        assert ex._proc is None
        assert ex._queue.empty()
        assert ex._active_model is None
        assert ex._config_option_ids == set()
        assert bridge.reasons == ["agent_gone"]

        release_lock.set()
        await asyncio.wait_for(holder, timeout=2.0)
        script_path = tmp_path / "scripted_spec_prompt_error_prefetched_config.json"
        script_path.write_text(
            json.dumps(
                {
                    "session_id": "scripted-session-2",
                    "prompt_steps": [
                        {"op": "chunk", "text": "replacement ok"},
                        {"op": "done", "stop_reason": "end_turn"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        agent.log_path.write_text("", encoding="utf-8")
        turn2_events = [
            ev async for ev in ex.run_turn([{"role": "user", "content": "turn 2"}], [], "")
        ]
        responses = await agent.wait_for_barrier("after_prefetched_config_replacement_1002")
    finally:
        child_cancelling.set()
        lock_acquired.set()
        release_lock.set()
        for task in (holder, trigger_task):
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        await ex.close()

    texts = [ev.text for ev in events if isinstance(ev, TextChunk)]
    assert texts == ["partial after stale config"]
    errors = [ev for ev in events if isinstance(ev, ExecutorError)]
    assert len(errors) == 1
    assert "prompt boom" in errors[0].message
    assert any(isinstance(ev, TextChunk) and ev.text == "replacement ok" for ev in turn2_events)
    assert any(isinstance(ev, TurnComplete) for ev in turn2_events)
    assert 1002 not in responses
    assert 1003 not in responses
    assert ex._active_model is None
    assert ex._config_option_ids == set()
    assert bridge.reasons == ["agent_gone"]


@pytest.mark.asyncio
async def test_cancel_while_getter_unwinds_on_prompt_error_timeout_still_aborts_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling while the pending getter unwinds still shuts down the stuck transport."""
    monkeypatch.setattr(acp_executor_module, "_ABNORMAL_EXIT_DRAIN_TIMEOUT_SECONDS", 0.05)
    agent = make_scripted_acp_agent(
        tmp_path,
        name="cancel_during_getter_unwind",
        prompt_steps=[
            {"op": "permission", "id": 1004},
            {"op": "wait_notification", "method": "test/send_prompt_error"},
            {"op": "prompt_error", "code": -32000, "message": "prompt boom"},
        ],
    )
    ex = agent.executor
    bridge = _RecordingBridge()
    ex._elicitation_bridge = bridge
    permission_started = asyncio.Event()
    child_cancelling = asyncio.Event()
    lock_acquired = asyncio.Event()
    release_lock = asyncio.Event()
    getter_unwinding = asyncio.Event()
    allow_getter_unwind = asyncio.Event()
    orig_get = ex._queue.get

    async def tracked_get() -> dict[str, Any]:
        try:
            return await orig_get()
        except asyncio.CancelledError:
            if lock_acquired.is_set() and not getter_unwinding.is_set():
                getter_unwinding.set()
                await allow_getter_unwind.wait()
            raise

    monkeypatch.setattr(ex._queue, "get", tracked_get)

    async def block_until_lock_held(_tool_name: str, _tool_input: dict[str, Any]) -> bool:
        permission_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            child_cancelling.set()
            await lock_acquired.wait()
            raise
        return False

    async def hold_write_lock() -> None:
        await asyncio.wait_for(child_cancelling.wait(), timeout=2.0)
        async with ex._write_lock:
            lock_acquired.set()
            await release_lock.wait()

    ex._elicitation_handler = block_until_lock_held  # type: ignore[assignment]

    async def trigger_error() -> None:
        await asyncio.wait_for(permission_started.wait(), timeout=2.0)
        await ex._send({"jsonrpc": "2.0", "method": "test/send_prompt_error", "params": {}})

    async def consume() -> list[object]:
        return [ev async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], "")]

    holder = asyncio.create_task(hold_write_lock())
    trigger_task = asyncio.create_task(trigger_error())
    consume_task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(getter_unwinding.wait(), timeout=2.0)
        consume_task.cancel()
        await asyncio.sleep(0)
        allow_getter_unwind.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(consume_task, timeout=2.0)
        await asyncio.wait_for(trigger_task, timeout=2.0)
        # Assert the shielded abort task shut down the transport before close().
        assert ex._proc is None
        assert ex._queue.empty()
        assert bridge.reasons == ["agent_gone"]
    finally:
        child_cancelling.set()
        lock_acquired.set()
        allow_getter_unwind.set()
        release_lock.set()
        for task in (consume_task, holder, trigger_task):
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        await ex.close()
