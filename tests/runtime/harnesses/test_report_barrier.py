"""Tests for the opted-session TurnComplete forward barrier."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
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
from omnigent.stores.artifact_store.local import LocalArtifactStore
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore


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
    """response.completed arrives only after real store apply + journal ack."""
    store = SqlAlchemyConversationStore(
        f"sqlite:///{tmp_path / 'barrier.db'}",
        artifact_store=LocalArtifactStore(str(tmp_path / "artifacts")),
    )
    root = store.create_conversation(
        agent_id="ag_0123456789abcdef0123456789abcdef", runner_id="runner-1"
    )
    conv_id = root.id
    conn_id = hashlib.sha256(f"conn:{conv_id}".encode()).hexdigest()[:32]
    attempt_id = store.prepare_acp_report_connection_attempt(
        conv_id, "runner-1", "owner@example.test", conn_id
    )
    store.admit_acp_report_connection(
        attempt_id,
        SimpleNamespace(
            runner_id="runner-1",
            owner="owner@example.test",
            server_connection_id=conn_id,
            superseded=False,
        ),
    )
    journal_id = hashlib.sha256(f"j:{conv_id}".encode()).hexdigest()[:32]
    store.admit_acp_report_owner(conv_id, attempt_id, 1, journal_id)
    store.activate_acp_report_epoch(conv_id, attempt_id, 1, journal_id, "epoch-1", 1)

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
    real_apply = store.apply_acp_session_report

    def _spy_apply(**kwargs: Any) -> dict[str, Any]:
        res = real_apply(**kwargs)
        events_timeline.append(("store_applied", time.monotonic()))
        return res

    async def _delayed_forwarder() -> None:
        while journal.snapshot(subscriber_generation="sub-1")[0] < 1:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.25)
        batch = journal.get_after(0, subscriber_generation="sub-1")
        for rec in batch.records:
            operation = rec.data["operation"]
            payload_hash = hashlib.sha256(
                json.dumps(
                    {"sequence": rec.sequence, "operation": operation}, sort_keys=True
                ).encode()
            ).hexdigest()
            _spy_apply(
                root_conversation_id=conv_id,
                connection_admission_id=attempt_id,
                runtime_incarnation=1,
                journal_id=journal_id,
                journal_sequence=rec.sequence,
                epoch_ordinal=1,
                native_epoch=rec.native_epoch,
                ingress_sequence=rec.ingress_sequence,
                source_id=rec.source_id,
                payload_hash=payload_hash,
                context_generation=rec.data["context_generation"],
                root_native_session_id=rec.data["root_native_session_id"],
                target_session_id=rec.data["target_session_id"],
                parent_session_id=rec.data["parent_session_id"],
                conversation_id=conv_id,
                kind=rec.kind,
                operation=operation,
            )
        journal.ack(1, subscriber_generation="sub-1")
        events_timeline.append(("journal_acked", time.monotonic()))

    ctx = _make_ctx(conv_id, "resp-1")
    req = _make_req(opted=True)
    obs_at_completed: dict[str, Any] | None = None

    fwd = asyncio.create_task(_delayed_forwarder())
    try:
        async for raw_chunk in adapter._stream_turn(req, ctx, model="demo"):
            text = raw_chunk.decode("utf-8")
            if "event: response.completed" in text:
                events_timeline.append(("response_completed", time.monotonic()))
                obs_at_completed = store.get_acp_session_observation(conv_id)
    finally:
        if not fwd.done():
            fwd.cancel()
        await asyncio.gather(fwd, return_exceptions=True)

    names = [name for name, _ in events_timeline]
    assert names == ["store_applied", "journal_acked", "response_completed"]
    assert events_timeline[2][1] - events_timeline[0][1] < 2.0
    assert obs_at_completed is not None
    assert obs_at_completed["extensions"] == {
        "com.example/demo/run_state": {"seq": 1, "value": {"ok": True}}
    }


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


@pytest.mark.asyncio
async def test_barrier_respects_deadline_with_slow_and_busy_snapshot_no_post_deadline_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Slow/busy snapshot must stay bounded by timeout_s and never call snapshot post-deadline."""
    journal = _make_journal(tmp_path, "conv_slow_snap", bind=True)
    unblock = threading.Event()
    calls = 0

    def _blocking_snapshot(*_args: Any, **_kwargs: Any) -> tuple[int, int]:
        nonlocal calls
        calls += 1
        unblock.wait(timeout=2.0)
        return (1, 0)

    monkeypatch.setattr(journal, "snapshot", _blocking_snapshot)
    before = report_barrier.get_forward_timeouts_count()
    start = time.monotonic()
    try:
        ok = await report_barrier.wait_turn_complete_barrier(
            journal,
            subscriber_generation="sub-1",
            opted=True,
            timeout_s=0.15,
            poll_s=0.01,
        )
        elapsed = time.monotonic() - start
    finally:
        unblock.set()

    assert ok is False
    assert elapsed < 0.6
    assert calls == 1
    assert report_barrier.get_forward_timeouts_count() == before + 1

    # Case 2: initial snapshot succeeds (through=3, acked=1), poll hits Busy then slow snapshot.
    # Must log last observed watermark (acknowledged=1) with zero post-deadline snapshot calls.
    unblock2 = threading.Event()
    phase = 0
    post_deadline_calls = 0
    deadline_hit_at: list[float] = []

    def _busy_then_slow(*_args: Any, **_kwargs: Any) -> tuple[int, int]:
        nonlocal phase, post_deadline_calls
        phase += 1
        if deadline_hit_at and time.monotonic() > deadline_hit_at[0]:
            post_deadline_calls += 1
        if phase == 1:
            return (3, 1)
        if phase == 2:
            raise SessionReportJournalBusy("locked")
        unblock2.wait(timeout=2.0)
        return (3, 1)

    monkeypatch.setattr(journal, "snapshot", _busy_then_slow)
    start2 = time.monotonic()
    deadline_hit_at.append(start2 + 0.18)
    try:
        with caplog.at_level(logging.WARNING, logger=report_barrier.__name__):
            ok2 = await report_barrier.wait_turn_complete_barrier(
                journal,
                subscriber_generation="sub-1",
                opted=True,
                timeout_s=0.18,
                poll_s=0.01,
            )
        elapsed2 = time.monotonic() - start2
    finally:
        unblock2.set()

    assert ok2 is False
    assert elapsed2 < 0.6
    assert post_deadline_calls == 0
    assert phase == 3
    assert any("through=3, acknowledged=1" in rec.message for rec in caplog.records)
