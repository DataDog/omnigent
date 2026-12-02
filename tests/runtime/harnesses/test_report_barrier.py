"""Tests for the opted-session TurnComplete forward barrier."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from omnigent.inner.acp_standard_subagents import acp_standard_report_source_id
from omnigent.inner.executor import Executor, ExecutorEvent, SessionReport, TurnComplete
from omnigent.runtime.harnesses import report_barrier
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
from omnigent.runtime.harnesses._scaffold import MessageEvent, TurnContext
from omnigent.runtime.harnesses.session_reports import (
    SessionReportJournal,
    SessionReportJournalBusy,
    SessionReportJournalCorrupt,
)


def _make_journal(tmp_path: Path, conv_id: str, *, bind: bool = False) -> SessionReportJournal:
    journal = SessionReportJournal(
        conv_id,
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / f"j_{conv_id}",
    )
    journal.acquire_owner()
    if bind:
        journal.begin_native_epoch("epoch-1")
        journal.bind_native_session("epoch-1", "native-1")
    return journal


def _sample_report(conv_id: str, seq: int = 1) -> SessionReport:
    return SessionReport(
        native_epoch="epoch-1",
        ingress_sequence=seq,
        source_id=acp_standard_report_source_id("srv-1", conv_id, "epoch-1", seq),
        kind="observation.patch",
        data={
            "server_identity": "srv-1",
            "root_conversation_id": conv_id,
            "context_generation": "ctx-1",
            "root_native_session_id": "native-1",
            "target_session_id": "native-1",
            "parent_session_id": None,
            "operation": {
                "observation": {
                    "extensions": {
                        "com.example/demo/run_state": {"seq": seq, "value": {"ok": True}}
                    }
                }
            },
        },
    )


class _StubTurnExecutor(Executor):
    """Minimal Executor that appends one report entry and yields TurnComplete."""

    def __init__(
        self, journal: SessionReportJournal, conv_id: str, *, append: bool = True
    ) -> None:
        self._journal = journal
        self._conv_id = conv_id
        self._append = append

    async def run_turn(
        self,
        messages: list[Any],
        tools: list[Any],
        system_prompt: str,
        config: Any = None,
    ) -> AsyncIterator[ExecutorEvent]:
        del messages, tools, system_prompt, config
        if self._append:
            self._journal.begin_native_epoch("epoch-1")
            self._journal.bind_native_session("epoch-1", "native-1")
            self._journal.append(_sample_report(self._conv_id, 1))
        yield TurnComplete()


def _make_ctx(conv_id: str, response_id: str) -> TurnContext:
    return TurnContext(
        response_id=response_id,
        session_id=conv_id,
        event_queue=asyncio.Queue(),
        cancelled=asyncio.Event(),
    )


def _make_req(opted: bool) -> Any:
    extra: dict[str, Any] = {}
    if opted:
        extra["_omnigent_acp_extensions"] = ["com.example/demo@1"]
    return MessageEvent(
        type="message",
        role="user",
        content="hello",
        model="demo",
        **extra,
    ).to_create_request()


@pytest.mark.asyncio
async def test_turn_complete_after_journal_forwarded(tmp_path: Path) -> None:
    conv_id = "conv_barrier_ok"
    journal = _make_journal(tmp_path, conv_id)
    adapter = ExecutorAdapter(
        lambda: _StubTurnExecutor(journal, conv_id),
        harness_label="ACP",
        session_report_protocol="acp-session-reports",
        session_report_server_identity="srv-1",
        session_report_subscriber_generation="sub-1",
        session_report_root=tmp_path / "r_ok",
    )
    adapter._session_report_journal = journal
    adapter._session_report_conversation_id = conv_id

    events_timeline: list[tuple[str, float]] = []
    progress_calls = 0

    async def _delayed_forwarder() -> None:
        while journal.snapshot(subscriber_generation="sub-1")[0] < 1:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.30)
        journal.get_after(0, subscriber_generation="sub-1")
        events_timeline.append(("store_applied", time.monotonic()))
        journal.ack(1, subscriber_generation="sub-1")

    ctx = _make_ctx(conv_id, "resp-1")

    def _note_progress() -> None:
        nonlocal progress_calls
        progress_calls += 1

    ctx._reset_idle_watchdog = _note_progress
    orig_translate = adapter._translate_event

    def _spy_translate(event: ExecutorEvent, turn_ctx: TurnContext) -> None:
        if isinstance(event, TurnComplete):
            events_timeline.append(("turn_complete_translated", time.monotonic()))
        orig_translate(event, turn_ctx)

    adapter._translate_event = _spy_translate  # type: ignore[method-assign]
    req = _make_req(opted=True)

    fwd = asyncio.create_task(_delayed_forwarder())
    try:
        await adapter.run_turn(req, ctx)
    finally:
        if not fwd.done():
            fwd.cancel()
        await asyncio.gather(fwd, return_exceptions=True)

    names = [name for name, _ in events_timeline]
    assert names == ["store_applied", "turn_complete_translated"]
    assert events_timeline[1][1] - events_timeline[0][1] < 2.0
    assert progress_calls > 0


@pytest.mark.asyncio
async def test_barrier_timeout_completes_turn_and_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    conv_id = "conv_barrier_timeout"
    journal = _make_journal(tmp_path, conv_id)
    adapter = ExecutorAdapter(
        lambda: _StubTurnExecutor(journal, conv_id),
        harness_label="ACP",
        session_report_protocol="acp-session-reports",
        session_report_server_identity="srv-1",
        session_report_subscriber_generation="sub-1",
        session_report_root=tmp_path / "r_timeout",
    )
    adapter._session_report_journal = journal
    adapter._session_report_conversation_id = conv_id

    monkeypatch.setattr(report_barrier, "DEFAULT_FORWARD_BARRIER_TIMEOUT_S", 0.2)
    before_count = report_barrier.get_forward_timeouts_count()
    translated: list[ExecutorEvent] = []
    orig_translate = adapter._translate_event

    def _spy_translate(event: ExecutorEvent, turn_ctx: TurnContext) -> None:
        translated.append(event)
        orig_translate(event, turn_ctx)

    adapter._translate_event = _spy_translate  # type: ignore[method-assign]
    ctx = _make_ctx(conv_id, "resp-timeout")
    req = _make_req(opted=True)

    with caplog.at_level(logging.WARNING, logger=report_barrier.__name__):
        await adapter.run_turn(req, ctx)

    assert any(isinstance(ev, TurnComplete) for ev in translated)
    assert report_barrier.get_forward_timeouts_count() == before_count + 1
    assert any("forward barrier timed out" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_non_opted_turn_has_no_barrier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conv_id = "conv_barrier_non_opted"
    journal = _make_journal(tmp_path, conv_id)
    adapter = ExecutorAdapter(
        lambda: _StubTurnExecutor(journal, conv_id, append=False),
        harness_label="ACP",
        session_report_protocol="acp-session-reports",
        session_report_server_identity="srv-1",
        session_report_subscriber_generation="sub-1",
        session_report_root=tmp_path / "r_non_opted",
    )
    adapter._session_report_journal = journal
    adapter._session_report_conversation_id = conv_id

    snapshot_calls = 0
    real_snapshot = journal.snapshot

    def _counted_snapshot(*args: Any, **kwargs: Any) -> tuple[int, int]:
        nonlocal snapshot_calls
        snapshot_calls += 1
        return real_snapshot(*args, **kwargs)

    monkeypatch.setattr(journal, "snapshot", _counted_snapshot)
    translated: list[ExecutorEvent] = []
    orig_translate = adapter._translate_event

    def _spy_translate(event: ExecutorEvent, turn_ctx: TurnContext) -> None:
        translated.append(event)
        orig_translate(event, turn_ctx)

    adapter._translate_event = _spy_translate  # type: ignore[method-assign]
    ctx = _make_ctx(conv_id, "resp-plain")
    req = _make_req(opted=False)

    await adapter.run_turn(req, ctx)
    assert any(isinstance(ev, TurnComplete) for ev in translated)
    assert snapshot_calls == 0


@pytest.mark.asyncio
async def test_await_forwarded_retries_busy_and_propagates_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal = _make_journal(tmp_path, "conv_busy", bind=True)
    journal.append(_sample_report("conv_busy", 1))
    calls = {"n": 0}
    real_snapshot = journal.snapshot

    def _busy_then_ack(*args: Any, **kwargs: Any) -> tuple[int, int]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise SessionReportJournalBusy("lock held")
        journal.get_after(0, subscriber_generation="sub-1")
        journal.ack(1, subscriber_generation="sub-1")
        return real_snapshot(*args, **kwargs)

    monkeypatch.setattr(journal, "snapshot", _busy_then_ack)
    assert (
        await report_barrier.await_forwarded(
            journal, subscriber_generation="sub-1", through=1, timeout_s=1.0, poll_s=0.01
        )
        is True
    )
    assert calls["n"] == 2

    def _corrupt(*_args: Any, **_kwargs: Any) -> tuple[int, int]:
        raise SessionReportJournalCorrupt("bad sqlite")

    monkeypatch.setattr(journal, "snapshot", _corrupt)
    with pytest.raises(SessionReportJournalCorrupt):
        await report_barrier.await_forwarded(
            journal, subscriber_generation="sub-1", through=1, timeout_s=1.0, poll_s=0.01
        )
