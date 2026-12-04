"""Timing and cancellation regression tests for :meth:`AcpExecutor.run_turn`."""

from __future__ import annotations

import asyncio
import gc
import shlex
import sys
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest

from omnigent.inner import acp_executor as acp_executor_module
from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
from omnigent.inner.executor import ExecutorError, TextChunk, TurnComplete, TurnLiveness

# Hermetic stdio ACP agent driven by scenario name (arg 1).
_FAKE_AGENT_SCRIPT = r"""
import json
import sys
import time

SCENARIO = sys.argv[1]


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def chunk_msg(sid, text):
    return {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": sid,
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": text},
            },
        },
    }


def done_msg(prompt_id):
    return {"jsonrpc": "2.0", "id": prompt_id, "result": {"stopReason": "end_turn"}}


prompt_id = None
session_id = "timing-session-1"
waiting_permission = False
turn_count = 0

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")

    if method == "initialize":
        send(
            {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "protocolVersion": 1,
                    "agentCapabilities": {"promptCapabilities": {"image": False}},
                },
            }
        )
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": session_id}})
    elif method == "session/prompt":
        prompt_id = mid
        sid = msg["params"]["sessionId"]
        if SCENARIO == "perm":
            send(chunk_msg(sid, "A "))
            send(
                {
                    "jsonrpc": "2.0",
                    "id": 601,
                    "method": "session/request_permission",
                    "params": {
                        "sessionId": sid,
                        "toolCall": {
                            "title": "shell",
                            "kind": "execute",
                            "rawInput": {"command": "echo ok"},
                        },
                        "options": [
                            {"optionId": "ok", "kind": "allow_once"},
                            {"optionId": "no", "kind": "reject_once"},
                        ],
                    },
                }
            )
            send(chunk_msg(sid, "B "))
            waiting_permission = True
        elif SCENARIO == "delayed_done":
            send(chunk_msg(sid, "hello"))
            time.sleep(0.05)
            send(done_msg(prompt_id))
        elif SCENARIO == "trailing_burst":
            payload = (
                json.dumps(chunk_msg(sid, "first "))
                + "\n"
                + json.dumps(done_msg(prompt_id))
                + "\n"
                + json.dumps(chunk_msg(sid, "second "))
                + "\n"
                + json.dumps(chunk_msg(sid, "third"))
                + "\n"
            )
            sys.stdout.write(payload)
            sys.stdout.flush()
        elif SCENARIO == "slow_reply":
            time.sleep(0.45)
            send(chunk_msg(sid, "done"))
            send(done_msg(prompt_id))
        elif SCENARIO == "two_turns":
            turn_count += 1
            send(chunk_msg(sid, f"turn{turn_count}-a "))
            send(chunk_msg(sid, f"turn{turn_count}-b"))
            send(done_msg(prompt_id))
        elif SCENARIO == "exit_after_delay":
            time.sleep(0.35)
            sys.exit(0)
    elif mid == 601 and method is None and waiting_permission:
        waiting_permission = False
        send(done_msg(prompt_id))
"""


def _make_executor(tmp_path: Path, scenario: str) -> AcpExecutor:
    agent_path = tmp_path / f"fake_agent_{scenario}.py"
    agent_path.write_text(_FAKE_AGENT_SCRIPT)
    cmd = shlex.join([sys.executable, str(agent_path), scenario])
    return AcpExecutor(
        AcpAgentConfig(command=cmd, name="TimingTest", omnigent_mcp=False),
        cwd=str(tmp_path),
    )


@pytest.mark.asyncio
async def test_response_in_last_window_is_not_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prompt response arriving within the final <=2 s idle window completes normally."""
    monkeypatch.setattr(acp_executor_module, "_PROMPT_TIMEOUT_SECONDS", 2.0)
    ex = _make_executor(tmp_path, "perm")

    async def slow_permission(_tool_name: str, _tool_input: dict[str, Any]) -> bool:
        await asyncio.sleep(2.2)
        return True

    ex._elicitation_handler = slow_permission  # type: ignore[assignment]
    events = []
    try:
        async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            events.append(ev)
    finally:
        await ex.close()

    assert isinstance(events[-1], TurnComplete)
    assert not any(isinstance(ev, ExecutorError) for ev in events)
    assert events[-1].response == "A B "


@pytest.mark.asyncio
async def test_turn_completes_within_50ms_of_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TurnComplete is yielded within 50 ms of the prompt response resolving."""
    ex = _make_executor(tmp_path, "delayed_done")
    response_resolved_at: list[float] = []
    completed_at: float | None = None
    events = []

    # Attach the completion timestamp callback before session/prompt is written so
    # a fast response cannot resolve and pop the future before the test observes it.
    orig_send = ex._send

    async def _attach_on_prompt_send(msg: dict[str, Any]) -> None:
        if msg.get("method") == "session/prompt":
            fut = ex._pending[msg["id"]]
            fut.add_done_callback(lambda _: response_resolved_at.append(time.monotonic()))
        await orig_send(msg)

    monkeypatch.setattr(ex, "_send", _attach_on_prompt_send)

    try:
        async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            events.append(ev)
            if isinstance(ev, TurnComplete):
                completed_at = time.monotonic()
    finally:
        await ex.close()

    assert isinstance(events[-1], TurnComplete)
    assert events[-1].response == "hello"
    assert len(response_resolved_at) == 1
    assert completed_at is not None
    latency_s = completed_at - response_resolved_at[0]
    assert latency_s < 0.050, f"TurnComplete arrived {latency_s * 1000:.1f} ms after response"


@pytest.mark.asyncio
async def test_trailing_chunks_after_response_not_truncated(tmp_path: Path) -> None:
    """Chunks buffered alongside or after the prompt response are drained before TurnComplete."""
    ex = _make_executor(tmp_path, "trailing_burst")
    events = []

    try:
        async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            events.append(ev)
    finally:
        await ex.close()

    texts = [ev.text for ev in events if isinstance(ev, TextChunk)]
    assert texts == ["first ", "second ", "third"]
    assert isinstance(events[-1], TurnComplete)
    assert events[-1].response == "first second third"


@pytest.mark.asyncio
async def test_queue_item_not_lost_when_turn_returns(tmp_path: Path) -> None:
    """A prefetched getter item is restored to the front of _queue in FIFO order on exit."""
    ex = _make_executor(tmp_path, "delayed_done")

    def _config_update(model: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "timing-session-1",
                "update": {
                    "sessionUpdate": "config_option_update",
                    "configOptions": [{"id": "model", "currentValue": model}],
                },
            },
        }

    gen = ex.run_turn([{"role": "user", "content": "go"}], [], "")
    assert isinstance(gen, AsyncGenerator)
    try:
        first_event = await gen.__anext__()
        assert isinstance(first_event, TextChunk)
        assert first_event.text == "hello"

        # Enqueue an older update, let the persistent getter pop it, then enqueue a
        # newer update before closing the generator early.
        ex._queue.put_nowait(_config_update("older-model"))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert ex._queue.empty()
        ex._queue.put_nowait(_config_update("newer-model"))

        await gen.aclose()

        # Both updates must remain queued in FIFO order so newer-model wins.
        assert ex._queue.qsize() == 2
        await ex._drain_stale_queue()
        assert ex._active_model == "newer-model"
    finally:
        await ex.close()


@pytest.mark.asyncio
async def test_break_at_turn_complete_without_aclose_does_not_steal_next_turn(
    tmp_path: Path,
) -> None:
    """Breaking at TurnComplete without aclose() must not leave getter stealing turn 2."""
    ex = _make_executor(tmp_path, "two_turns")
    gen1 = ex.run_turn([{"role": "user", "content": "first"}], [], "")
    assert isinstance(gen1, AsyncGenerator)
    turn1_events = []
    turn2_events = []
    try:
        async for ev in gen1:
            turn1_events.append(ev)
            if isinstance(ev, TurnComplete):
                break

        # Retain gen1 without calling aclose() while driving a second turn.
        async for ev in ex.run_turn([{"role": "user", "content": "second"}], [], ""):
            turn2_events.append(ev)
        assert gen1 is not None
    finally:
        await gen1.aclose()
        await ex.close()

    assert isinstance(turn1_events[-1], TurnComplete)
    assert turn1_events[-1].response == "turn1-a turn1-b"
    assert [ev.text for ev in turn2_events if isinstance(ev, TextChunk)] == [
        "turn2-a ",
        "turn2-b",
    ]
    assert isinstance(turn2_events[-1], TurnComplete)
    assert turn2_events[-1].response == "turn2-a turn2-b"


@pytest.mark.asyncio
async def test_note_agent_activity_resets_idle_deadline_and_noop_outside_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """note_agent_activity() is a no-op outside a turn and extends the idle deadline mid-turn."""
    monkeypatch.setattr(acp_executor_module, "_PROMPT_TIMEOUT_SECONDS", 0.25)
    ex = _make_executor(tmp_path, "slow_reply")

    # Outside any active turn, note_agent_activity must be a safe no-op.
    ex.note_agent_activity()

    stop_poking = asyncio.Event()

    async def poke_activity() -> None:
        while not stop_poking.is_set():
            await asyncio.sleep(0.1)
            ex.note_agent_activity()

    poker = asyncio.create_task(poke_activity())
    events = []
    try:
        async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            events.append(ev)
    finally:
        stop_poking.set()
        await poker
        await ex.close()

    # Still a safe no-op after the turn exits.
    ex.note_agent_activity()

    assert any(isinstance(ev, TurnLiveness) for ev in events[:-1])
    assert isinstance(events[-1], TurnComplete)
    assert events[-1].response == "done"


@pytest.mark.asyncio
async def test_idle_agent_still_times_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A genuinely silent agent still yields retryable Timeout once the deadline elapses."""
    monkeypatch.setattr(acp_executor_module, "_PROMPT_TIMEOUT_SECONDS", 0.2)
    ex = _make_executor(tmp_path, "slow_reply")
    events = []
    try:
        async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            events.append(ev)
    finally:
        await ex.close()

    assert len(events) == 1
    assert isinstance(events[0], ExecutorError)
    assert "Timeout" in events[0].message
    assert events[0].retryable is True


@pytest.mark.asyncio
async def test_timeout_followed_by_delayed_eof_has_no_unretrieved_future_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A delayed EOF after a turn timeout must not trigger an unretrieved-exception warning."""
    monkeypatch.setattr(acp_executor_module, "_PROMPT_TIMEOUT_SECONDS", 0.15)
    ex = _make_executor(tmp_path, "exit_after_delay")
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    loop_errors: list[dict[str, Any]] = []
    loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(ctx))

    events = []
    try:
        async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            events.append(ev)

        assert len(events) == 1
        assert isinstance(events[0], ExecutorError)
        assert "Timeout" in events[0].message

        # Wait for the agent process to exit and stdout reader to fail the pending future.
        reader_task = ex._reader_task
        assert reader_task is not None
        await asyncio.wait_for(reader_task, timeout=2.0)
        ex._pending.clear()
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous_handler)
        await ex.close()

    assert loop_errors == []


@pytest.mark.asyncio
async def test_caller_cancellation_during_terminal_cleanup_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Canceling the consumer during terminal waiter cleanup must propagate CancelledError."""
    ex = _make_executor(tmp_path, "delayed_done")
    events = []
    consumer_task: asyncio.Task[None] | None = None

    orig_usage = ex._usage_with_active_model

    def _cancel_at_terminal_cleanup(result: dict[str, Any]) -> Any:
        assert consumer_task is not None
        consumer_task.cancel()
        return orig_usage(result)

    monkeypatch.setattr(ex, "_usage_with_active_model", _cancel_at_terminal_cleanup)

    async def _consume() -> None:
        async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            events.append(ev)

    try:
        consumer_task = asyncio.create_task(_consume())
        with pytest.raises(asyncio.CancelledError):
            await consumer_task
    finally:
        await ex.close()

    assert consumer_task is not None
    assert consumer_task.cancelled()
    assert not any(isinstance(ev, TurnComplete) for ev in events)
