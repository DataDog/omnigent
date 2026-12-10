"""Unit and integration tests for opted ACP session/resume recovery."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from omnigent.acp_extensions import (
    ACP_SESSION_SETTINGS_HEADER,
    EXTENSION_RELAY_FEATURE,
    await_cancel_grace,
    runner_report_unavailable_payload,
    sanitize_runner_acp_event,
)
from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
from omnigent.inner.acp_negotiation import AcpExtensionError, require_session_continuity
from omnigent.inner.acp_resume import supports_session_resume
from omnigent.inner.acp_standard_subagents import (
    REPORT_FEATURES,
    acp_standard_report_source_id,
)
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter, InnerExecutorError
from omnigent.runtime.harnesses._scaffold import MessageEvent, TurnContext
from omnigent.runtime.harnesses.session_reports import SessionReportJournal
from omnigent.server.acp_session_settings import (
    RUNNER_ACP_RESUME_SESSION_ID_KEY,
    AcpSessionSettings,
    attach_runner_body_acp_settings,
)
from omnigent.stores.artifact_store.local import LocalArtifactStore
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore
from tests.acp_fakes.scripted_agent import build_scripted_acp_command

_EXT_GRANT = ("com.example/demo@1",)
_EXT_ACK = {"com.example/demo": {"version": 1, "features": ["f1"]}}
_RELAY_REPORT_FEATURES = [*REPORT_FEATURES, EXTENSION_RELAY_FEATURE]


def _read_wire_log(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []
    frames: list[dict[str, Any]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        frames.append(json.loads(json.loads(line)["raw"]))
    return frames


def _make_journal(tmp_path: Path, conv_id: str, subdir: str = "journal") -> SessionReportJournal:
    journal = SessionReportJournal(
        conv_id,
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / subdir,
    )
    journal.acquire_owner()
    return journal


def _start_journal_acker(journal: SessionReportJournal) -> asyncio.Task[None]:
    """Acknowledge durable journal records so TurnComplete barrier finishes promptly."""

    async def _loop() -> None:
        while True:
            page = await asyncio.to_thread(journal.get_after, 0, subscriber_generation="sub-1")
            if page.highest_sequence > 0:
                await asyncio.to_thread(
                    journal.ack, page.highest_sequence, subscriber_generation="sub-1"
                )
            await asyncio.sleep(0.01)

    return asyncio.create_task(_loop())


def _msg_item(role: str, text: str) -> dict[str, Any]:
    part_type = "output_text" if role == "assistant" else "input_text"
    return {
        "type": "message",
        "role": role,
        "content": [{"type": part_type, "text": text}],
    }


def _configure_opted_executor(executor: AcpExecutor, journal: SessionReportJournal) -> None:
    executor.enable_session_extensions(
        requested=_EXT_GRANT,
        observed=True,
        report_features=_RELAY_REPORT_FEATURES,
    )
    executor.set_session_report_sink(journal)
    executor.bind_session_action_origin("tok-1", None, "gen-1", "ctx-1")


def _make_adapter(
    tmp_path: Path,
    cmd: str,
    conv_id: str,
    journal: SessionReportJournal,
    *,
    acp_extensions: tuple[str, ...] = _EXT_GRANT,
    standard_subagents: bool = False,
    resume_backoff: tuple[float, ...] = (0.0, 0.0),
) -> tuple[ExecutorAdapter, list[AcpExecutor]]:
    created: list[AcpExecutor] = []

    def _factory() -> AcpExecutor:
        ex = AcpExecutor(
            AcpAgentConfig(
                command=cmd,
                name="ScriptedResume",
                omnigent_mcp=False,
                acp_extensions=acp_extensions,
                standard_subagents=standard_subagents,
            ),
            cwd=str(tmp_path),
        )
        ex._resume_backoff_seconds = resume_backoff  # type: ignore[attr-defined]
        created.append(ex)
        return ex

    adapter = ExecutorAdapter(
        _factory,
        harness_label="ACP",
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-1",
        session_report_subscriber_generation="sub-1",
        session_report_root=journal.path.parents[1],
    )
    adapter._session_report_journal = journal
    adapter._session_report_conversation_id = conv_id
    return adapter, created


def _make_turn_request(
    content: str | list[dict[str, Any]],
    *,
    opted: bool = True,
    resume_session_id: str | None = None,
    instructions: str | None = None,
) -> Any:
    payload: dict[str, Any] = {
        "type": "message",
        "role": "user",
        "content": content,
        "model": "demo",
    }
    if instructions is not None:
        payload["instructions"] = instructions
    if opted:
        payload["_omnigent_acp_extensions"] = list(_EXT_GRANT)
        payload["_omnigent_acp_report_features"] = list(_RELAY_REPORT_FEATURES)
    if resume_session_id is not None:
        payload["_omnigent_acp_resume_session_id"] = resume_session_id
    return MessageEvent.model_validate(payload).to_create_request()


def _make_ctx(conv_id: str, response_id: str, ctx_gen: str = "ctx-1") -> TurnContext:
    ctx = TurnContext(
        response_id=response_id,
        session_id=conv_id,
        event_queue=asyncio.Queue(),
        cancelled=asyncio.Event(),
    )
    ctx._session_action_origin_token = "tok-1"
    ctx._session_action_origin_generation = "gen-1"
    ctx._session_action_context_generation = ctx_gen
    return ctx


def test_supports_session_resume_matrix() -> None:
    assert (
        supports_session_resume({"agentCapabilities": {"sessionCapabilities": {"resume": {}}}})
        is True
    )
    assert (
        supports_session_resume({"agentCapabilities": {"sessionCapabilities": {"resume": True}}})
        is True
    )
    assert (
        supports_session_resume(
            {"agentCapabilities": {"sessionCapabilities": {"resume": {"v": 1}}}}
        )
        is True
    )
    assert (
        supports_session_resume({"agentCapabilities": {"sessionCapabilities": {"resume": None}}})
        is False
    )
    assert (
        supports_session_resume({"agentCapabilities": {"sessionCapabilities": {"resume": False}}})
        is False
    )
    assert supports_session_resume({"agentCapabilities": {"sessionCapabilities": {}}}) is False
    assert supports_session_resume({"agentCapabilities": {}}) is False
    assert supports_session_resume({}) is False
    assert supports_session_resume(None) is False


def test_journal_bound_epoch_picks_latest_bound_ordinal(tmp_path: Path) -> None:
    journal = _make_journal(tmp_path, "conv_be")
    assert journal.bound_epoch() is None
    assert journal.has_bound_epoch() is False

    journal.begin_native_epoch("ep-unbound")
    assert journal.bound_epoch() is None

    journal.begin_native_epoch("ep-1")
    journal.bind_native_session("ep-1", "sid-1")
    assert journal.bound_epoch() == ("ep-1", "sid-1", None, 1)
    assert journal.has_bound_epoch() is True

    journal.begin_native_epoch("ep-2")
    journal.bind_native_session("ep-2", "sid-2")
    assert journal.bound_epoch() == ("ep-2", "sid-2", None, 1)


@pytest.mark.asyncio
async def test_resume_chosen_when_advertised_keeps_epoch_and_skips_replay(tmp_path: Path) -> None:
    conv_id = "conv_resume_ok"
    journal = _make_journal(tmp_path, conv_id)
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="resumable",
        session_id="orig-sid-42",
        extension_ack=_EXT_ACK,
        resume_capability={},
        turns=[
            [{"op": "chunk", "text": "turn1-reply"}, {"op": "done"}],
            [{"op": "chunk", "text": "turn2-reply"}, {"op": "done"}],
        ],
    )
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal)
    acker = _start_journal_acker(journal)
    try:
        req1 = _make_turn_request(
            "first message",
            instructions="SYSTEM INSTRUCTIONS DO NOT REPLAY",
        )
        await adapter.run_turn(req1, _make_ctx(conv_id, "resp_1", ctx_gen="ctx-1"))
        first_bound = journal.bound_epoch()
        assert first_bound is not None
        orig_epoch, orig_sid, orig_ctx_gen, seq_after_t1 = first_bound
        assert orig_sid == "orig-sid-42"
        assert orig_ctx_gen == "ctx-1"
        assert seq_after_t1 >= 2

        # Simulate executor discard (reap/abandonment).
        assert adapter._executor is not None
        old_executor = adapter._executor
        adapter._abandon_executor(old_executor)
        assert adapter._executor is None
        await adapter._prepare_turn_retry()

        # Turn 2 carries prior conversation messages + instructions in request.input
        # on the same runner (same action-origin context generation) — resume must
        # keep orig_epoch, keep orig_ctx_gen, use session/resume, and NOT replay
        # turn 1 text or system prompt.
        req2 = _make_turn_request(
            [
                _msg_item("user", "first message"),
                _msg_item("assistant", "turn1-reply"),
                _msg_item("user", "second message"),
            ],
            instructions="SYSTEM INSTRUCTIONS DO NOT REPLAY",
        )
        await adapter.run_turn(req2, _make_ctx(conv_id, "resp_2", ctx_gen="ctx-1"))
        assert len(created) == 2
        resumed_ex = created[1]
        assert resumed_ex._session_id == "orig-sid-42"
        assert resumed_ex._native_epoch == orig_epoch
        assert resumed_ex._native_context_generation == "ctx-1"
        assert resumed_ex.extension_relay_ready() is True
    finally:
        acker.cancel()
        await asyncio.gather(acker, return_exceptions=True)
        for ex in created:
            await ex.close()

    frames = _read_wire_log(log_path)
    methods = [f["method"] for f in frames if "method" in f and f["method"] != "session/cancel"]
    assert methods == [
        "initialize",
        "session/new",
        "session/prompt",
        "initialize",
        "session/resume",
        "session/prompt",
    ]
    resume_frames = [f for f in frames if f.get("method") == "session/resume"]
    assert len(resume_frames) == 1
    assert resume_frames[0]["params"] == {
        "sessionId": "orig-sid-42",
        "cwd": str(tmp_path),
        "mcpServers": [],
    }
    prompts = [f for f in frames if f.get("method") == "session/prompt"]
    assert len(prompts) == 2
    assert prompts[1]["params"]["sessionId"] == "orig-sid-42"
    turn2_text = prompts[1]["params"]["prompt"][0]["text"]
    assert turn2_text == "second message"
    assert "first message" not in turn2_text
    assert "turn1-reply" not in turn2_text
    assert "SYSTEM INSTRUCTIONS" not in turn2_text


@pytest.mark.asyncio
async def test_unadvertised_resume_refuses_immediately_with_session_lost(tmp_path: Path) -> None:
    conv_id = "conv_unadvertised"
    journal = _make_journal(tmp_path, conv_id)
    journal.begin_native_epoch("ep-1")
    journal.bind_native_session("ep-1", "orig-sid-1")

    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="older_agent",
        session_id="fresh-sid-should-never-happen",
        extension_ack=_EXT_ACK,
        prompt_steps=[{"op": "done"}],
    )
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal)
    try:
        with pytest.raises(InnerExecutorError) as exc_info:
            await adapter.run_turn(_make_turn_request("turn 2"), _make_ctx(conv_id, "resp_2"))
        assert exc_info.value.code == "acp_extension_session_lost"
        assert exc_info.value.remediation is None
    finally:
        for ex in created:
            await ex.close()

    frames = _read_wire_log(log_path)
    methods = [f["method"] for f in frames if "method" in f]
    # Only one initialize attempt — no retry, no session/resume, and never session/new.
    assert methods == ["initialize"]


@pytest.mark.asyncio
async def test_transient_resume_failures_retry_with_backoff_then_succeed(tmp_path: Path) -> None:
    conv_id = "conv_transient_ok"
    journal = _make_journal(tmp_path, conv_id)
    journal.begin_native_epoch("ep-1")
    journal.bind_native_session("ep-1", "orig-sid-retry")

    # Exits immediately on the first 2 launches, succeeds on launch 3.
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="flaky_start",
        session_id="orig-sid-retry",
        extension_ack=_EXT_ACK,
        resume_capability={},
        fail_start_count=2,
        prompt_steps=[{"op": "chunk", "text": "recovered"}, {"op": "done"}],
    )
    sleep_calls: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal, resume_backoff=(0.1, 0.25))
    orig_factory = adapter._executor_factory

    def _wrapped_factory() -> AcpExecutor:
        ex = orig_factory()
        ex._resume_sleep = _fake_sleep  # type: ignore[attr-defined]
        return ex

    adapter._executor_factory = _wrapped_factory
    acker = _start_journal_acker(journal)
    try:
        await adapter.run_turn(_make_turn_request("after crash"), _make_ctx(conv_id, "resp_2"))
        assert created[0]._session_id == "orig-sid-retry"
        assert created[0]._native_epoch == "ep-1"
        assert sleep_calls == [0.1, 0.25]
    finally:
        acker.cancel()
        await asyncio.gather(acker, return_exceptions=True)
        for ex in created:
            await ex.close()

    frames = _read_wire_log(log_path)
    methods = [f["method"] for f in frames if "method" in f]
    assert "session/new" not in methods
    assert "session/resume" in methods
    assert "session/prompt" in methods


@pytest.mark.asyncio
async def test_definitive_jsonrpc_resume_refusal_fails_immediately_with_session_lost(
    tmp_path: Path,
) -> None:
    conv_id = "conv_refused"
    journal = _make_journal(tmp_path, conv_id)
    journal.begin_native_epoch("ep-1")
    journal.bind_native_session("ep-1", "orig-sid-gone")

    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="refuse_resume",
        extension_ack=_EXT_ACK,
        resume_capability={},
        resume_error={"code": -32004, "message": "Session state not found"},
        prompt_steps=[{"op": "done"}],
    )
    sleep_calls: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal, resume_backoff=(0.1, 0.25))
    orig_factory = adapter._executor_factory

    def _wrapped_factory() -> AcpExecutor:
        ex = orig_factory()
        ex._resume_sleep = _fake_sleep  # type: ignore[attr-defined]
        return ex

    adapter._executor_factory = _wrapped_factory
    try:
        with pytest.raises(InnerExecutorError) as exc_info:
            await adapter.run_turn(_make_turn_request("turn 2"), _make_ctx(conv_id, "resp_2"))
        assert exc_info.value.code == "acp_extension_session_lost"
        assert exc_info.value.remediation is None
        assert "session/resume was attempted" in str(exc_info.value)
        assert "Session state not found" in str(exc_info.value)
        # Definitive JSON-RPC refusal must NOT retry.
        assert sleep_calls == []
    finally:
        for ex in created:
            await ex.close()

    frames = _read_wire_log(log_path)
    methods = [f["method"] for f in frames if "method" in f]
    assert methods == ["initialize", "session/resume"]


@pytest.mark.asyncio
async def test_exhausted_transient_retries_fail_with_session_lost(tmp_path: Path) -> None:
    conv_id = "conv_exhausted"
    journal = _make_journal(tmp_path, conv_id)
    journal.begin_native_epoch("ep-1")
    journal.bind_native_session("ep-1", "orig-sid-exhaust")

    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="always_crash_on_resume",
        extension_ack=_EXT_ACK,
        resume_capability={},
        fail_before_resume_count=5,
        prompt_steps=[{"op": "done"}],
    )
    sleep_calls: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal, resume_backoff=(0.1, 0.25))
    orig_factory = adapter._executor_factory

    def _wrapped_factory() -> AcpExecutor:
        ex = orig_factory()
        ex._resume_sleep = _fake_sleep  # type: ignore[attr-defined]
        return ex

    adapter._executor_factory = _wrapped_factory
    try:
        with pytest.raises(InnerExecutorError) as exc_info:
            await adapter.run_turn(_make_turn_request("turn 2"), _make_ctx(conv_id, "resp_2"))
        assert exc_info.value.code == "acp_extension_session_lost"
        assert exc_info.value.remediation is None
        assert "session/resume was attempted" in str(exc_info.value)
        assert sleep_calls == [0.1, 0.25]
    finally:
        for ex in created:
            await ex.close()

    frames = _read_wire_log(log_path)
    resume_frames = [f for f in frames if f.get("method") == "session/resume"]
    assert len(resume_frames) == 3
    assert not any(f.get("method") == "session/new" for f in frames)


@pytest.mark.asyncio
async def test_inflight_turn_ends_cleanly_on_process_kill_before_next_turn_resumes(
    tmp_path: Path,
) -> None:
    conv_id = "conv_inflight_kill"
    journal = _make_journal(tmp_path, conv_id)
    pid_path = tmp_path / "agent.pid"
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="inflight_kill",
        session_id="orig-sid-inflight",
        extension_ack=_EXT_ACK,
        resume_capability={},
        pid_path=pid_path,
        turns=[
            [{"op": "chunk", "text": "t1"}, {"op": "done"}],
            [{"op": "chunk", "text": "partial"}, {"op": "sleep", "seconds": 30.0}, {"op": "done"}],
            [{"op": "chunk", "text": "t3-resumed"}, {"op": "done"}],
        ],
    )
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal)
    acker = _start_journal_acker(journal)
    try:
        # Turn 1 binds orig-sid-inflight.
        await adapter.run_turn(_make_turn_request("turn 1"), _make_ctx(conv_id, "resp_1"))
        pid1 = int(pid_path.read_text(encoding="utf-8").strip())

        # Start Turn 2; wait until partial chunk arrives, then SIGKILL the agent mid-turn.
        ctx2 = _make_ctx(conv_id, "resp_2")
        turn2_task = asyncio.create_task(adapter.run_turn(_make_turn_request("turn 2"), ctx2))
        while ctx2._event_queue.empty():
            await asyncio.sleep(0.01)
        os.kill(pid1, signal.SIGKILL)

        with pytest.raises((InnerExecutorError, RuntimeError)):
            await asyncio.wait_for(turn2_task, timeout=5.0)

        # Turn 2 terminated cleanly and abandoned the dead executor BEFORE any resume ran.
        assert adapter._executor is None
        frames_after_t2 = _read_wire_log(log_path)
        assert not any(f.get("method") == "session/resume" for f in frames_after_t2)

        # Turn 3 spawns a new agent process and resumes orig-sid-inflight.
        await adapter._prepare_turn_retry()
        await adapter.run_turn(_make_turn_request("turn 3"), _make_ctx(conv_id, "resp_3"))
        pid2 = int(pid_path.read_text(encoding="utf-8").strip())
        assert pid2 != pid1
        assert len(created) == 2
        assert created[1]._session_id == "orig-sid-inflight"
    finally:
        acker.cancel()
        await asyncio.gather(acker, return_exceptions=True)
        for ex in created:
            await ex.close()

    frames = _read_wire_log(log_path)
    assert [
        f["method"] for f in frames if f.get("method") in ("session/new", "session/resume")
    ] == [
        "session/new",
        "session/resume",
    ]


@pytest.mark.asyncio
async def test_watchdog_reap_keeps_capabilities_and_resumes_next_turn(tmp_path: Path) -> None:
    conv_id = "conv_watchdog"
    journal = _make_journal(tmp_path, conv_id)
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="watchdog_reap",
        session_id="orig-sid-wd",
        extension_ack=_EXT_ACK,
        resume_capability={},
        turns=[
            [{"op": "chunk", "text": "t1"}, {"op": "done"}],
            [{"op": "sleep", "seconds": 30.0}, {"op": "done"}],
            [{"op": "chunk", "text": "after-reap"}, {"op": "done"}],
        ],
    )
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal)
    acker = _start_journal_acker(journal)
    try:
        await adapter.run_turn(_make_turn_request("turn 1"), _make_ctx(conv_id, "resp_1"))
        caps_before = await adapter.session_report_capabilities(conv_id)
        assert caps_before is not None
        assert EXTENSION_RELAY_FEATURE in caps_before["features"]
        bound_epoch = caps_before["native_epoch"]
        assert isinstance(bound_epoch, str) and bound_epoch

        # Simulate harness watchdog reaping an in-flight Turn 2 via cancellation.
        turn2_task = asyncio.create_task(
            adapter.run_turn(_make_turn_request("turn 2"), _make_ctx(conv_id, "resp_2"))
        )
        await asyncio.sleep(0.05)
        turn2_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn2_task
        assert adapter._executor is None

        # Capabilities MUST stay available after _abandon_executor so the runner does
        # not hit 404 -> acp_session_reports_unavailable before Turn 3 can resume.
        caps_after_reap = await adapter.session_report_capabilities(conv_id)
        assert caps_after_reap is not None
        assert caps_after_reap["native_epoch"] == bound_epoch
        assert caps_after_reap["epoch_ordinal"] == caps_before["epoch_ordinal"]
        assert EXTENSION_RELAY_FEATURE in caps_after_reap["features"]

        await adapter._prepare_turn_retry()
        # Turn 3 resumes the same session id and epoch.
        await adapter.run_turn(_make_turn_request("turn 3"), _make_ctx(conv_id, "resp_3"))
        assert len(created) == 2
        assert created[1]._session_id == "orig-sid-wd"
        assert created[1]._native_epoch == bound_epoch
    finally:
        acker.cancel()
        await asyncio.gather(acker, return_exceptions=True)
        for ex in created:
            await ex.close()

    frames = _read_wire_log(log_path)
    resume_frames = [f for f in frames if f.get("method") == "session/resume"]
    assert len(resume_frames) == 1
    assert resume_frames[0]["params"]["sessionId"] == "orig-sid-wd"


@pytest.mark.asyncio
async def test_replacement_runner_fresh_disk_resumes_from_server_session_id(
    tmp_path: Path,
) -> None:
    conv_id = "conv_fresh_runner"
    # Fresh empty journal simulates a replacement runner with clean disk.
    fresh_journal = _make_journal(tmp_path, conv_id, subdir="fresh_journal")
    assert fresh_journal.bound_epoch() is None

    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="fresh_runner",
        session_id="should-not-use-new-id",
        extension_ack=_EXT_ACK,
        resume_capability={},
        prompt_steps=[{"op": "chunk", "text": "resumed on new runner"}, {"op": "done"}],
    )
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, fresh_journal)
    acker = _start_journal_acker(fresh_journal)
    try:
        req = _make_turn_request(
            [
                _msg_item("user", "old turn"),
                _msg_item("assistant", "old reply"),
                _msg_item("user", "new turn on replacement runner"),
            ],
            resume_session_id="persisted-root-sid-99",
        )
        await adapter.run_turn(req, _make_ctx(conv_id, "resp_rep"))
        assert created[0]._session_id == "persisted-root-sid-99"
        bound = fresh_journal.bound_epoch()
        assert bound is not None
        assert bound[1] == "persisted-root-sid-99"
    finally:
        acker.cancel()
        await asyncio.gather(acker, return_exceptions=True)
        for ex in created:
            await ex.close()

    frames = _read_wire_log(log_path)
    methods = [f["method"] for f in frames if "method" in f]
    assert methods == ["initialize", "session/resume", "session/prompt"]
    assert frames[1]["params"]["sessionId"] == "persisted-root-sid-99"
    assert frames[2]["params"]["prompt"][0]["text"] == "new turn on replacement runner"


@pytest.mark.asyncio
async def test_attach_runner_body_injects_persisted_root_session_id_and_sanitizes(
    tmp_path: Path,
) -> None:
    db_uri = f"sqlite:///{tmp_path / 'resume_settings.db'}"
    store = SqlAlchemyConversationStore(
        db_uri,
        artifact_store=LocalArtifactStore(str(tmp_path / "artifacts")),
    )
    settings = AcpSessionSettings(extensions=_EXT_GRANT, config_desired={})
    conv = store.create_conversation(
        runner_id="runner-1",
        acp_session_settings=settings.to_dict(),
    )
    # Before any root association is persisted, _omnigent_acp_resume_session_id is omitted
    # and any client-spoofed value is stripped.
    body_t1: dict[str, Any] = {RUNNER_ACP_RESUME_SESSION_ID_KEY: "spoofed-sid"}
    headers_t1 = await attach_runner_body_acp_settings(body_t1, store, conv.id)
    assert headers_t1 == {ACP_SESSION_SETTINGS_HEADER: "1"}
    assert RUNNER_ACP_RESUME_SESSION_ID_KEY not in body_t1

    # Once a root association is persisted, attach_runner_body_acp_settings injects it.
    conn_id = hashlib.sha256(f"conn:{conv.id}".encode()).hexdigest()[:32]
    attempt_id = store.prepare_acp_report_connection_attempt(
        conv.id, "runner-1", "owner@example.test", conn_id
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
    journal_id = hashlib.sha256(f"j:{conv.id}".encode()).hexdigest()[:32]
    store.admit_acp_report_owner(conv.id, attempt_id, 1, journal_id)
    store.activate_acp_report_epoch(conv.id, attempt_id, 1, journal_id, "ep-1", 1)
    operation = {"observation": {"extension_negotiation": {}}}
    payload_hash = hashlib.sha256(
        json.dumps({"sequence": 1, "operation": operation}, sort_keys=True).encode()
    ).hexdigest()
    store.apply_acp_session_report(
        root_conversation_id=conv.id,
        connection_admission_id=attempt_id,
        runtime_incarnation=1,
        journal_id=journal_id,
        journal_sequence=1,
        epoch_ordinal=1,
        native_epoch="ep-1",
        ingress_sequence=1,
        source_id=acp_standard_report_source_id("srv-1", conv.id, "ep-1", 1),
        payload_hash=payload_hash,
        context_generation="ctx-1",
        root_native_session_id="persisted-root-sid",
        target_session_id="persisted-root-sid",
        parent_session_id=None,
        conversation_id=conv.id,
        kind="observation.patch",
        operation=operation,
    )

    body_t2: dict[str, Any] = {RUNNER_ACP_RESUME_SESSION_ID_KEY: "spoofed-sid"}
    headers_t2 = await attach_runner_body_acp_settings(body_t2, store, conv.id)
    assert headers_t2 == {ACP_SESSION_SETTINGS_HEADER: "1"}
    assert body_t2[RUNNER_ACP_RESUME_SESSION_ID_KEY] == "persisted-root-sid"

    # Runner sanitization strips untrusted resume key and caches trusted server key.
    cache: dict[str, dict[str, Any]] = {}
    untrusted = {
        RUNNER_ACP_RESUME_SESSION_ID_KEY: "evil",
        "_omnigent_acp_extensions": ["com.example/demo@1"],
    }
    sanitize_runner_acp_event({}, cache, conv.id, untrusted)
    assert RUNNER_ACP_RESUME_SESSION_ID_KEY not in untrusted
    assert conv.id not in cache

    trusted = dict(body_t2)
    sanitize_runner_acp_event({ACP_SESSION_SETTINGS_HEADER: "1"}, cache, conv.id, trusted)
    assert cache[conv.id][RUNNER_ACP_RESUME_SESSION_ID_KEY] == "persisted-root-sid"


def test_runner_report_unavailable_payload_maps_opted_to_session_lost() -> None:
    opted_cache = {"s1": {"_omnigent_acp_extensions": ["com.example/demo@1"]}}
    opted_resp = runner_report_unavailable_payload(opted_cache, "s1", {}, "channel closed")
    assert opted_resp["error"] == "acp_extension_session_lost"
    assert "resume was attempted" in opted_resp["detail"]

    body_opted = {"_omnigent_acp_extensions": ["com.example/demo@1"]}
    opted_resp2 = runner_report_unavailable_payload({}, "s2", body_opted, "channel closed")
    assert opted_resp2["error"] == "acp_extension_session_lost"

    plain_resp = runner_report_unavailable_payload({}, "s3", {}, "channel closed")
    assert plain_resp == {"error": "acp_session_reports_unavailable", "detail": "channel closed"}


def test_continuity_guard_blocks_session_new_for_resume_session_id() -> None:
    from omnigent.inner.acp_negotiation import build_session_extension_policy

    policy = build_session_extension_policy(
        requested=_EXT_GRANT,
        allowed=_EXT_GRANT,
        observed=True,
        report_features=_RELAY_REPORT_FEATURES,
    )
    with pytest.raises(AcpExtensionError) as exc_info:
        require_session_continuity(None, policy, resume_session_id="orig-sid")
    assert exc_info.value.code == "acp_extension_session_lost"
    assert exc_info.value.remediation is None


@pytest.mark.asyncio
async def test_non_opted_session_unchanged_creates_fresh_session_and_replays(
    tmp_path: Path,
) -> None:
    conv_id = "conv_non_opted"
    journal = _make_journal(tmp_path, conv_id)
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="non_opted",
        session_id="plain-sid",
        resume_capability={},
        turns=[
            [{"op": "chunk", "text": "plain-1"}, {"op": "done"}],
            [{"op": "chunk", "text": "plain-2"}, {"op": "done"}],
        ],
    )
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal, acp_extensions=())
    try:
        await adapter.run_turn(_make_turn_request("hello", opted=False), _make_ctx(conv_id, "r1"))
        assert adapter._executor is not None
        adapter._abandon_executor(adapter._executor)
        await adapter._prepare_turn_retry()
        req2 = _make_turn_request(
            [
                _msg_item("user", "hello"),
                _msg_item("assistant", "plain-1"),
                _msg_item("user", "followup"),
            ],
            opted=False,
        )
        await adapter.run_turn(req2, _make_ctx(conv_id, "r2"))
    finally:
        for ex in created:
            await ex.close()

    frames = _read_wire_log(log_path)
    methods = [f["method"] for f in frames if "method" in f]
    assert "session/resume" not in methods
    assert methods.count("session/new") == 2
    prompts = [f for f in frames if f.get("method") == "session/prompt"]
    assert "hello" in prompts[1]["params"]["prompt"][0]["text"]


@pytest.mark.asyncio
async def test_idle_process_kill_between_turns_abandons_and_resumes(tmp_path: Path) -> None:
    conv_id = "conv_idle_kill"
    journal = _make_journal(tmp_path, conv_id)
    pid_path = tmp_path / "idle_agent.pid"
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="idle_kill",
        session_id="orig-sid-idle",
        extension_ack=_EXT_ACK,
        resume_capability={},
        pid_path=pid_path,
        turns=[
            [{"op": "chunk", "text": "t1-ok"}, {"op": "done"}],
            [{"op": "chunk", "text": "t2-resumed"}, {"op": "done"}],
        ],
    )
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal)
    acker = _start_journal_acker(journal)
    try:
        await adapter.run_turn(_make_turn_request("turn 1"), _make_ctx(conv_id, "r1"))
        pid1 = int(pid_path.read_text(encoding="utf-8").strip())
        assert adapter._executor is not None
        # Kill the agent subprocess while idle between turns without calling _abandon_executor.
        os.kill(pid1, signal.SIGKILL)
        proc = adapter._executor._proc  # type: ignore[attr-defined]
        assert proc is not None
        await asyncio.wait_for(proc.wait(), timeout=5.0)
        # Give stdout reader a moment to observe EOF.
        await asyncio.sleep(0.05)

        req2 = _make_turn_request(
            [
                _msg_item("user", "turn 1"),
                _msg_item("assistant", "t1-ok"),
                _msg_item("user", "turn 2 after idle death"),
            ]
        )
        await adapter.run_turn(req2, _make_ctx(conv_id, "r2"))
        pid2 = int(pid_path.read_text(encoding="utf-8").strip())
        assert pid2 != pid1
        assert len(created) == 2
        assert created[1]._session_id == "orig-sid-idle"
    finally:
        acker.cancel()
        await asyncio.gather(acker, return_exceptions=True)
        for ex in created:
            await ex.close()

    frames = _read_wire_log(log_path)
    methods = [f["method"] for f in frames if "method" in f and f["method"] != "session/cancel"]
    assert methods == [
        "initialize",
        "session/new",
        "session/prompt",
        "initialize",
        "session/resume",
        "session/prompt",
    ]
    prompts = [f for f in frames if f.get("method") == "session/prompt"]
    assert prompts[1]["params"]["prompt"][0]["text"] == "turn 2 after idle death"


@pytest.mark.asyncio
async def test_cancel_abandon_preserves_report_capabilities_and_resumes_next_turn(
    tmp_path: Path,
) -> None:
    """Abnormal cancel unwind preserves report capabilities and resumes on the next turn."""
    conv_id = "conv_cancel_abandon"
    journal = _make_journal(tmp_path, conv_id)
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="cancel_abandon",
        session_id="orig-sid-cancel",
        extension_ack=_EXT_ACK,
        resume_capability={},
        turns=[
            [{"op": "chunk", "text": "ok"}, {"op": "done"}],
            [
                {"op": "chunk", "text": "t2-started"},
                {"op": "sleep", "seconds": 30.0},
                {"op": "done"},
            ],
        ],
    )
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal)
    acker = _start_journal_acker(journal)
    try:
        # Turn 1 binds orig-sid-cancel.
        await adapter.run_turn(_make_turn_request("turn 1"), _make_ctx(conv_id, "r1"))
        # Start Turn 2 and force-cancel it mid-flight (mirroring an SSE disconnect race).
        ctx2 = _make_ctx(conv_id, "r2")
        adapter._in_flight[ctx2.response_id] = ctx2
        turn2 = asyncio.create_task(adapter.run_turn(_make_turn_request("turn 2"), ctx2))
        while ctx2._event_queue.empty():
            await asyncio.sleep(0.01)
        assert adapter._executor is not None
        await adapter._handle_interrupt_event()
        turn2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(turn2, timeout=5.0)
        # Executor was abandoned on abnormal cancel unwind.
        assert adapter._executor is None

        # Report capabilities must stay available (no HTTP 404 / acp_session_reports_unavailable).
        caps = await adapter.session_report_capabilities(conv_id)
        assert caps is not None
        assert caps["protocol"] == "acp-session-reports"
        assert EXTENSION_RELAY_FEATURE in caps["features"]
        assert caps["native_epoch"] is not None

        # Turn 3 awaits abandoned teardown and resumes the original session via session/resume.
        await adapter.run_turn(_make_turn_request("turn 3 after cancel"), _make_ctx(conv_id, "r3"))
        assert len(created) == 2
        assert created[1]._session_id == "orig-sid-cancel"
    finally:
        acker.cancel()
        await asyncio.gather(acker, return_exceptions=True)
        for ex in created:
            await ex.close()

    frames = _read_wire_log(log_path)
    methods = [f["method"] for f in frames if "method" in f and f["method"] != "session/cancel"]
    assert methods == [
        "initialize",
        "session/new",
        "session/prompt",
        "session/prompt",
        "initialize",
        "session/resume",
        "session/prompt",
    ]
    prompts = [f for f in frames if f.get("method") == "session/prompt"]
    assert prompts[-1]["params"]["sessionId"] == "orig-sid-cancel"
    assert prompts[-1]["params"]["prompt"][0]["text"] == "turn 3 after cancel"


@pytest.mark.asyncio
async def test_await_cancel_grace_lets_acp_turn_unwind_cleanly_and_bounds_wedged_turns() -> None:
    opted_cache = {"s_opted": {"_omnigent_acp_extensions": ["com.example/demo@1"]}}

    # Clean opted ACP unwind completes inside grace without forcing cancellation.
    async def _quick_unwind() -> str:
        await asyncio.sleep(0.02)
        return "cancelled"

    quick = asyncio.create_task(_quick_unwind())
    await await_cancel_grace(
        quick,
        cache=opted_cache,
        session_id="s_opted",
        harness="acp:demo",
        desynced=False,
        timeout=0.5,
    )
    assert quick.done()
    assert not quick.cancelled()

    # Wedged opted ACP turn times out cleanly at the bounded grace window.
    wedged = asyncio.create_task(asyncio.sleep(10.0))
    try:
        await await_cancel_grace(
            wedged,
            cache=opted_cache,
            session_id="s_opted",
            harness="acp:demo",
            desynced=False,
            timeout=0.05,
        )
        assert not wedged.done()
    finally:
        wedged.cancel()
        await asyncio.gather(wedged, return_exceptions=True)

    # Non-opted ACP, non-ACP, and desynced turns bypass grace immediately.
    other = asyncio.create_task(asyncio.sleep(10.0))
    try:
        await asyncio.wait_for(
            await_cancel_grace(
                other,
                cache={},
                session_id="s_plain",
                harness="acp:demo",
                desynced=False,
                timeout=5.0,
            ),
            timeout=0.2,
        )
        assert not other.done()
        await asyncio.wait_for(
            await_cancel_grace(
                other,
                cache=opted_cache,
                session_id="s_opted",
                harness="claude-sdk",
                desynced=False,
                timeout=5.0,
            ),
            timeout=0.2,
        )
        assert not other.done()
        await asyncio.wait_for(
            await_cancel_grace(
                other,
                cache=opted_cache,
                session_id="s_opted",
                harness="acp:demo",
                desynced=True,
                timeout=5.0,
            ),
            timeout=0.2,
        )
        assert not other.done()
    finally:
        other.cancel()
        await asyncio.gather(other, return_exceptions=True)


def test_runner_response_failed_preserves_acp_extension_session_lost_code() -> None:
    from fastapi.responses import JSONResponse

    from omnigent.runner.app import (
        _harness_error_response_error,
        _normalize_turn_error,
        _response_failed_payload,
    )

    opted_cache = {"s1": {"_omnigent_acp_extensions": ["com.example/demo@1"]}}
    opted_body = runner_report_unavailable_payload(
        opted_cache, "s1", {}, "report subscriber channel closed"
    )
    opted_resp = JSONResponse(status_code=503, content=opted_body)
    opted_err = _harness_error_response_error(opted_resp)
    assert opted_err["code"] == "acp_extension_session_lost"
    assert "resume was attempted" in opted_err["message"]

    failed_event = _response_failed_payload(
        {**opted_err, "undelivered": True},
        source="harness",
        input_identity={"client_request_id": "req-1"},
    )
    assert failed_event["type"] == "response.failed"
    failed_err = failed_event["error"]
    assert isinstance(failed_err, dict) and failed_err["code"] == "acp_extension_session_lost"
    failed_resp = failed_event["response"]
    assert (
        isinstance(failed_resp, dict)
        and isinstance(failed_resp["error"], dict)
        and failed_resp["error"]["code"] == "acp_extension_session_lost"
    )
    assert _normalize_turn_error(opted_err)["code"] == "acp_extension_session_lost"

    # Plain non-opted sessions still project runner_error.
    plain_body = runner_report_unavailable_payload({}, "s2", {}, "channel closed")
    plain_err = _harness_error_response_error(JSONResponse(status_code=503, content=plain_body))
    assert "code" not in plain_err
    assert _normalize_turn_error(plain_err)["code"] == "runner_error"


@pytest.mark.asyncio
async def test_persisted_root_lookup_fault_fails_closed_and_paginates(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from omnigent.server.acp_session_settings import attach_runner_body_acp_settings
    from omnigent.stores.conversation_store import PagedList

    opted_settings = {"extensions": ["com.example/demo@1"], "observed": True}

    # 1. Lookup exception fails closed instead of omitting _omnigent_acp_resume_session_id.
    class _FaultyStore:
        def get_acp_session_settings(self, _sid: str) -> dict[str, Any]:
            return opted_settings

        def get_latest_root_acp_session_id(self, _sid: str) -> str | None:
            raise RuntimeError("sqlite database is locked")

    runner_dispatched = False
    body: dict[str, Any] = {}
    with pytest.raises(RuntimeError, match="sqlite database is locked"):
        await attach_runner_body_acp_settings(body, _FaultyStore(), "conv_fault")  # type: ignore[arg-type]
        runner_dispatched = True
    assert not runner_dispatched
    assert RUNNER_ACP_RESUME_SESSION_ID_KEY not in body

    # 2. Pagination fallback scans past a non-root page 1 to find the root on page 2.
    class _PaginatedStore:
        def get_acp_session_settings(self, _sid: str) -> dict[str, Any]:
            return opted_settings

        def list_acp_session_associations(
            self, _sid: str, *, after: str | None = None
        ) -> PagedList[dict[str, Any]]:
            if after is None:
                return PagedList(
                    data=[
                        {
                            "native_epoch": "ep-1",
                            "native_session_id": "child-1",
                            "parent_native_session_id": "root-on-page-2",
                        }
                    ],
                    first_id='["ep-1","child-1"]',
                    last_id='["ep-1","child-1"]',
                    has_more=True,
                )
            return PagedList(
                data=[
                    {
                        "native_epoch": "ep-1",
                        "native_session_id": "root-on-page-2",
                        "parent_native_session_id": None,
                    }
                ],
                first_id='["ep-1","root-on-page-2"]',
                last_id='["ep-1","root-on-page-2"]',
                has_more=False,
            )

    body2: dict[str, Any] = {}
    await attach_runner_body_acp_settings(body2, _PaginatedStore(), "conv_paged")  # type: ignore[arg-type]
    assert body2[RUNNER_ACP_RESUME_SESSION_ID_KEY] == "root-on-page-2"

    # 3. Store with no lookup capability fails closed for opted sessions.
    no_lookup = SimpleNamespace(get_acp_session_settings=lambda _sid: opted_settings)
    with pytest.raises(RuntimeError, match="authoritatively verify"):
        await attach_runner_body_acp_settings({}, no_lookup, "conv_nolookup")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_resume_fails_closed_when_prior_teardown_fails_or_returns_false(
    tmp_path: Path,
) -> None:
    conv_id = "conv_bad_teardown"
    journal = _make_journal(tmp_path, conv_id)
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="bad_teardown",
        session_id="orig-sid-td",
        extension_ack=_EXT_ACK,
        resume_capability={},
        turns=[[{"op": "chunk", "text": "t1"}, {"op": "done"}]],
    )
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal)
    acker = _start_journal_acker(journal)
    try:
        await adapter.run_turn(_make_turn_request("turn 1"), _make_ctx(conv_id, "r1"))
        assert adapter._executor is not None
        await adapter._executor.close()
        adapter._executor = None

        # Case A: already-completed cleanup task returned False (teardown timed out/failed).
        async def _return_false() -> bool:
            return False

        done_false = asyncio.create_task(_return_false())
        await done_false
        adapter._abandoned_executor_cleanup = done_false
        with pytest.raises(InnerExecutorError) as exc_a:
            await adapter.run_turn(_make_turn_request("turn 2"), _make_ctx(conv_id, "r2"))
        assert exc_a.value.code == "acp_extension_session_lost"
        assert exc_a.value.remediation is None
        assert len(created) == 1

        # Case B: in-flight cleanup task raises an exception.
        async def _raise_err() -> bool:
            await asyncio.sleep(0.01)
            raise RuntimeError("close hung")

        adapter._abandoned_executor_cleanup = asyncio.create_task(_raise_err())
        with pytest.raises(InnerExecutorError) as exc_b:
            await adapter.run_turn(_make_turn_request("turn 3"), _make_ctx(conv_id, "r3"))
        assert exc_b.value.code == "acp_extension_session_lost"
        assert len(created) == 1
    finally:
        acker.cancel()
        await asyncio.gather(acker, return_exceptions=True)
        for ex in created:
            await ex.close()

    frames = _read_wire_log(log_path)
    assert not any(f.get("method") == "session/resume" for f in frames)


@pytest.mark.asyncio
async def test_resume_auth_refusal_and_post_resume_setup_failure_do_not_retry(
    tmp_path: Path,
) -> None:
    from unittest.mock import AsyncMock

    from omnigent.inner.acp_resume import ResumeTarget, start_and_resume_session

    # Case A: authenticate JSON-RPC refusal must NOT trigger a second process or resume.
    start_calls_a = 0
    resume_calls_a = 0
    auth_calls_a = 0
    sleeps_a: list[float] = []

    class _AuthRefuseExecutor:
        _config = type("Cfg", (), {"name": "demo"})()
        _cwd = "/tmp"
        _proc = None
        _pending: dict[Any, Any] = {}
        _queue: asyncio.Queue[Any] = asyncio.Queue()
        _initialized = False
        _session_reports_negotiated = False
        _resume_supported = True
        _authenticated = False
        _auth_advertisement: dict[str, Any] = {
            "authMethods": [{"id": "cached_token", "name": "Cached token"}],
            "_meta": {"defaultAuthMethodId": "cached_token"},
        }
        _report_failure = None

        def _session_mcp_servers(self) -> list[Any]:
            return []

        async def _start_process(self) -> None:
            nonlocal start_calls_a
            start_calls_a += 1
            self._proc = type("Proc", (), {"returncode": None, "stdin": None})()

        async def _ensure_initialized(self) -> None:
            self._initialized = True
            self._resume_supported = True

        async def _rpc(
            self, method: str, params: dict[str, Any], *, timeout: float
        ) -> dict[str, Any]:
            nonlocal resume_calls_a, auth_calls_a
            if method == "session/resume":
                resume_calls_a += 1
                return {"error": {"code": -32000, "message": "Authentication required"}}
            if method == "authenticate":
                auth_calls_a += 1
                return {"error": {"code": -32001, "message": "invalid token"}}
            raise AssertionError(f"unexpected RPC {method}")

    async def _rec_sleep_a(delay: float) -> None:
        sleeps_a.append(delay)

    with pytest.raises(AcpExtensionError) as exc_a:
        await start_and_resume_session(
            _AuthRefuseExecutor(),
            ResumeTarget(session_id="orig-auth-sid"),
            max_attempts=3,
            backoff_seconds=(0.01, 0.02),
            sleep=_rec_sleep_a,
        )
    assert exc_a.value.code == "acp_extension_session_lost"
    assert "authenticate" in str(exc_a.value).lower()
    assert exc_a.value.remediation is None
    assert start_calls_a == 1
    assert resume_calls_a == 1
    assert auth_calls_a == 1
    assert sleeps_a == []

    # Case B: post-resume journal binding failure must NOT retry or resend session/resume.
    start_calls_b = 0
    resume_calls_b = 0
    sleeps_b: list[float] = []

    class _PostResumeFailExecutor:
        _config = type("Cfg", (), {"name": "demo"})()
        _cwd = "/tmp"
        _proc = None
        _pending: dict[Any, Any] = {}
        _queue: asyncio.Queue[Any] = asyncio.Queue()
        _initialized = False
        _session_reports_negotiated = False
        _resume_supported = True
        _authenticated = False
        _auth_advertisement: dict[str, Any] = {}
        _report_failure = None
        _session_report_sink = type("Sink", (), {"begin_native_epoch": object()})()
        _active_session_action_origin = None
        _call_report_sink = AsyncMock(side_effect=OSError("disk full"))

        def _session_mcp_servers(self) -> list[Any]:
            return []

        async def _start_process(self) -> None:
            nonlocal start_calls_b
            start_calls_b += 1
            self._proc = type("Proc", (), {"returncode": None, "stdin": None})()

        async def _ensure_initialized(self) -> None:
            self._initialized = True
            self._resume_supported = True

        async def _rpc(
            self, method: str, params: dict[str, Any], *, timeout: float
        ) -> dict[str, Any]:
            nonlocal resume_calls_b
            assert method == "session/resume"
            resume_calls_b += 1
            return {"result": {"sessionId": "orig-post-sid"}}

    async def _rec_sleep_b(delay: float) -> None:
        sleeps_b.append(delay)

    with pytest.raises(AcpExtensionError) as exc_b:
        await start_and_resume_session(
            _PostResumeFailExecutor(),
            ResumeTarget(session_id="orig-post-sid"),
            max_attempts=3,
            backoff_seconds=(0.01, 0.02),
            sleep=_rec_sleep_b,
        )
    assert exc_b.value.code == "acp_extension_session_lost"
    assert "disk full" in str(exc_b.value)
    assert exc_b.value.remediation is None
    assert start_calls_b == 1
    assert resume_calls_b == 1
    assert sleeps_b == []


@pytest.mark.asyncio
async def test_teardown_unconfirmed_process_exit_blocks_resume_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from omnigent.inner import _proc as inner_proc
    from omnigent.inner.acp_resume import ResumeTarget, start_and_resume_session

    def _fail_signal(_proc_obj: Any) -> None:
        raise OSError("Operation not permitted")

    # Case A: AcpExecutor.close() fails closed when terminate_tree & kill_tree raise OSError
    # and returncode stays None, so _safe_interrupt returns False and adapter refuses resume.
    conv_id = "conv_unconfirmed_exit"
    journal = _make_journal(tmp_path, conv_id)
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="unconfirmed_exit",
        session_id="orig-sid-unconfirmed",
        extension_ack=_EXT_ACK,
        resume_capability={},
        turns=[[{"op": "chunk", "text": "t1"}, {"op": "done"}]],
    )
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal)
    acker = _start_journal_acker(journal)
    real_proc = None
    try:
        await adapter.run_turn(_make_turn_request("turn 1"), _make_ctx(conv_id, "r1"))
        assert adapter._executor is not None
        real_proc = adapter._executor._proc  # type: ignore[attr-defined]
        assert real_proc is not None and real_proc.returncode is None

        monkeypatch.setattr(inner_proc, "terminate_tree", _fail_signal)
        monkeypatch.setattr(inner_proc, "kill_tree", _fail_signal)
        adapter._abandon_executor(adapter._executor)
        assert adapter._abandoned_executor_cleanup is not None
        teardown_ok = await adapter._abandoned_executor_cleanup
        assert teardown_ok is False

        with pytest.raises(InnerExecutorError) as exc_a:
            await adapter.run_turn(_make_turn_request("turn 2"), _make_ctx(conv_id, "r2"))
        assert exc_a.value.code == "acp_extension_session_lost"
        assert exc_a.value.remediation is None
        assert len(created) == 1
    finally:
        monkeypatch.undo()
        acker.cancel()
        await asyncio.gather(acker, return_exceptions=True)
        if real_proc is not None and real_proc.returncode is None:
            with contextlib.suppress(Exception):
                inner_proc.kill_tree(real_proc)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(real_proc.wait(), timeout=2.0)
        for ex in created:
            await ex.close()

    frames = _read_wire_log(log_path)
    assert not any(f.get("method") == "session/resume" for f in frames)

    # Case B: retry loop must not launch attempt 2 if attempt 1 process exit is unconfirmed.
    monkeypatch.setattr(inner_proc, "terminate_tree", _fail_signal)
    monkeypatch.setattr(inner_proc, "kill_tree", _fail_signal)
    start_calls = 0
    sleeps: list[float] = []

    class _StubbornProc:
        returncode: int | None = None
        stdin = None

        async def wait(self) -> int:
            await asyncio.sleep(10.0)
            return 0

    class _StubbornExecutor:
        _config = type("Cfg", (), {"name": "demo"})()
        _cwd = "/tmp"
        _proc: Any = None
        _pending: dict[Any, Any] = {}
        _queue: asyncio.Queue[Any] = asyncio.Queue()
        _initialized = False
        _session_reports_negotiated = False
        _resume_supported = False
        _authenticated = False
        _auth_advertisement: dict[str, Any] = {}
        _report_failure = None

        async def _start_process(self) -> None:
            nonlocal start_calls
            start_calls += 1
            self._proc = _StubbornProc()

        async def _ensure_initialized(self) -> None:
            raise EOFError("premature eof")

    async def _rec_sleep(delay: float) -> None:
        sleeps.append(delay)

    with pytest.raises(AcpExtensionError) as exc_b:
        await start_and_resume_session(
            _StubbornExecutor(),
            ResumeTarget(session_id="orig-stubborn-sid"),
            max_attempts=3,
            backoff_seconds=(0.01, 0.02),
            sleep=_rec_sleep,
        )
    assert exc_b.value.code == "acp_extension_session_lost"
    assert "exit could not be confirmed" in str(exc_b.value)
    assert exc_b.value.remediation is None
    assert start_calls == 1
    assert sleeps == []


@pytest.mark.asyncio
async def test_resume_definitive_initialize_rejection_does_not_retry() -> None:
    from omnigent.inner.acp_resume import ResumeTarget, start_and_resume_session

    start_calls = 0
    init_calls = 0
    sleeps: list[float] = []

    class _InitRejectExecutor:
        _config = type("Cfg", (), {"name": "demo"})()
        _cwd = "/tmp"
        _proc = None
        _pending: dict[Any, Any] = {}
        _queue: asyncio.Queue[Any] = asyncio.Queue()
        _initialized = False
        _session_reports_negotiated = False
        _resume_supported = False
        _authenticated = False
        _auth_advertisement: dict[str, Any] = {}
        _report_failure = None

        async def _start_process(self) -> None:
            nonlocal start_calls
            start_calls += 1
            self._proc = type("Proc", (), {"returncode": 0, "stdin": None})()

        async def _ensure_initialized(self) -> None:
            nonlocal init_calls
            init_calls += 1
            raise RuntimeError("ACP initialize failed: Unsupported protocol version")

    async def _rec_sleep(delay: float) -> None:
        sleeps.append(delay)

    with pytest.raises(AcpExtensionError) as exc_info:
        await start_and_resume_session(
            _InitRejectExecutor(),
            ResumeTarget(session_id="orig-init-reject-sid"),
            max_attempts=3,
            backoff_seconds=(0.01, 0.02),
            sleep=_rec_sleep,
        )
    assert exc_info.value.code == "acp_extension_session_lost"
    assert "ACP handshake failed before session/resume" in str(exc_info.value)
    assert "Unsupported protocol version" not in str(exc_info.value)
    assert exc_info.value.diagnostics == {
        "phase": "pre_initialize",
        "reason_category": "startup_failed",
        "exit_code": 0,
        "attempts": 1,
    }
    assert exc_info.value.remediation is None
    assert start_calls == 1
    assert init_calls == 1
    assert sleeps == []


@pytest.mark.asyncio
async def test_confirm_process_exit_requires_returncode_even_on_process_lookup_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from omnigent.inner import _proc as inner_proc
    from omnigent.inner.acp_resume import confirm_process_exit

    def _raise_lookup(_proc_obj: Any) -> None:
        raise ProcessLookupError("no such process group")

    monkeypatch.setattr(inner_proc, "terminate_tree", _raise_lookup)
    monkeypatch.setattr(inner_proc, "kill_tree", _raise_lookup)

    class _StillAliveProc:
        returncode: int | None = None

        async def wait(self) -> int:
            await asyncio.sleep(10.0)
            return 0

    assert await confirm_process_exit(_StillAliveProc(), terminate_timeout=0.02) is False

    class _ExitedAfterLookupProc:
        returncode: int | None = None

        async def wait(self) -> int:
            self.returncode = 0
            return 0

    assert await confirm_process_exit(_ExitedAfterLookupProc(), terminate_timeout=0.05) is True


@pytest.mark.asyncio
async def test_failed_resume_cleanup_and_abort_preserve_proc_for_subsequent_reap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from omnigent.inner import _proc as inner_proc
    from omnigent.inner.acp_resume import ResumeTarget, start_and_resume_session

    def _fail_signal(_proc_obj: Any) -> None:
        raise OSError("Operation not permitted")

    monkeypatch.setattr(inner_proc, "terminate_tree", _fail_signal)
    monkeypatch.setattr(inner_proc, "kill_tree", _fail_signal)

    class _UnkillableProc:
        returncode: int | None = None
        stdin = None

        async def wait(self) -> int:
            await asyncio.sleep(10.0)
            return 0

    # 1. Opted executor whose resume attempt hits EOF + failed TERM/KILL keeps _proc,
    #    so a subsequent adapter _safe_interrupt() returns False and blocks next-turn resume.
    conv_id = "conv_preserve_proc"
    journal = _make_journal(tmp_path, conv_id)
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="preserve_proc",
        session_id="orig-sid-preserve",
        extension_ack=_EXT_ACK,
        resume_capability={},
        turns=[[{"op": "chunk", "text": "t1"}, {"op": "done"}]],
    )
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal)
    acker = _start_journal_acker(journal)
    try:
        # Turn 1 binds orig-sid-preserve cleanly before monkeypatching signals.
        monkeypatch.undo()
        await adapter.run_turn(_make_turn_request("turn 1"), _make_ctx(conv_id, "r1"))
        assert adapter._executor is not None
        await adapter._executor.close()
        adapter._executor = None

        # Simulate a second executor whose resume hits EOF and cannot confirm exit.
        monkeypatch.setattr(inner_proc, "terminate_tree", _fail_signal)
        monkeypatch.setattr(inner_proc, "kill_tree", _fail_signal)
        ex2 = AcpExecutor(
            AcpAgentConfig(name="demo", command=cmd, acp_extensions=_EXT_GRANT),
            cwd=str(tmp_path),
        )
        ex2.enable_session_extensions(
            requested=_EXT_GRANT,
            observed=True,
            report_features=_RELAY_REPORT_FEATURES,
        )
        unkillable = _UnkillableProc()

        async def _fake_start() -> None:
            ex2._proc = unkillable  # type: ignore[assignment]

        async def _fake_init() -> None:
            raise EOFError("premature eof")

        monkeypatch.setattr(ex2, "_start_process", _fake_start)
        monkeypatch.setattr(ex2, "_ensure_initialized", _fake_init)
        with pytest.raises(AcpExtensionError):
            await start_and_resume_session(
                ex2,
                ResumeTarget(session_id="orig-sid-preserve"),
                max_attempts=2,
                backoff_seconds=(0.0,),
            )
        # _proc was preserved because exit was not confirmed.
        assert ex2._proc is unkillable

        # Subsequent adapter reap must return False and block the next turn from resuming.
        adapter._executor = ex2
        adapter._abandon_executor(ex2)
        assert adapter._abandoned_executor_cleanup is not None
        assert await adapter._abandoned_executor_cleanup is False
        with pytest.raises(InnerExecutorError) as exc_next:
            await adapter.run_turn(_make_turn_request("turn 2"), _make_ctx(conv_id, "r2"))
        assert exc_next.value.code == "acp_extension_session_lost"
        assert len(created) == 1

        # 2. _abort_stuck_transport also preserves _proc when exit cannot be confirmed.
        ex3 = AcpExecutor(
            AcpAgentConfig(name="demo", command=cmd, acp_extensions=_EXT_GRANT),
            cwd=str(tmp_path),
        )
        ex3.enable_session_extensions(
            requested=_EXT_GRANT,
            observed=True,
            report_features=_RELAY_REPORT_FEATURES,
        )
        ex3._proc = _UnkillableProc()  # type: ignore[assignment]
        await ex3._abort_stuck_transport(preserve_turn_events=False)
        assert ex3._proc is not None
        with pytest.raises(RuntimeError, match="exit could not be confirmed"):
            await ex3.close()
    finally:
        monkeypatch.undo()
        acker.cancel()
        await asyncio.gather(acker, return_exceptions=True)
        for ex in created:
            await ex.close()

    frames = _read_wire_log(log_path)
    assert not any(f.get("method") == "session/resume" for f in frames)


@pytest.mark.asyncio
async def test_observation_only_policy_keeps_non_opted_close_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from omnigent.inner import _proc as inner_proc

    def _fail_signal(_proc_obj: Any) -> None:
        raise OSError("Operation not permitted")

    monkeypatch.setattr(inner_proc, "terminate_tree", _fail_signal)
    monkeypatch.setattr(inner_proc, "kill_tree", _fail_signal)

    class _StubProc:
        returncode: int | None = None
        stdin = None

        async def wait(self) -> int:
            await asyncio.sleep(10.0)
            return 0

    ex = AcpExecutor(AcpAgentConfig(name="demo", command="echo ok"), cwd=str(tmp_path))
    ex.enable_session_extensions(
        requested=(),
        observed=True,
        report_features=_RELAY_REPORT_FEATURES,
    )
    assert ex._ext_policy is not None and ex._ext_policy.grants == ()
    ex._proc = _StubProc()  # type: ignore[assignment]

    # Observation-only non-opted session keeps best-effort close without raising.
    await ex.close()
    assert ex._proc is None


@pytest.mark.asyncio
async def test_resume_populates_config_options_journals_patch_and_reconciles_desired(
    tmp_path: Path,
) -> None:
    """session/resume with configOptions + _meta (no sessionId) runs after_session_new."""
    from omnigent.inner import acp_config_options as _acp_cfg

    conv_id = "conv_resume_cfg"
    journal = _make_journal(tmp_path, conv_id)
    resumed_config_options = [
        {
            "id": "model",
            "name": "Model",
            "category": "model",
            "type": "select",
            "currentValue": "model-alpha",
            "options": [
                {"value": "model-alpha", "name": "Alpha"},
                {"value": "model-beta", "name": "Beta"},
            ],
        },
        {
            "id": "effort",
            "name": "Effort",
            "category": "thought_level",
            "type": "select",
            "currentValue": "medium",
            "options": [
                {"value": "medium", "name": "Medium"},
                {"value": "high", "name": "High"},
            ],
        },
        {
            "id": "interaction_mode",
            "name": "Interaction mode",
            "category": "mode",
            "type": "select",
            "currentValue": "supervised",
            "options": [
                {"value": "supervised", "name": "Supervised"},
                {"value": "autonomous", "name": "Autonomous"},
            ],
        },
    ]
    # Matches the exact piece B session/resume response shape: no sessionId,
    # configOptions for model/effort/interaction_mode, and root _meta.
    resume_result = {
        "configOptions": resumed_config_options,
        "_meta": {"com.datadog.vitrine/root": {"version": 1, "features": []}},
    }
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="resume_cfg",
        session_id="orig-sid-cfg",
        extension_ack=_EXT_ACK,
        resume_capability={},
        resume_result=resume_result,
        turns=[
            [{"op": "chunk", "text": "turn1"}, {"op": "done"}],
            [{"op": "chunk", "text": "turn2-resumed"}, {"op": "done"}],
            [{"op": "chunk", "text": "turn3-reconciled"}, {"op": "done"}],
        ],
    )
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal)
    seen_records: dict[int, Any] = {}

    async def _recording_acker() -> None:
        while True:
            page = await asyncio.to_thread(journal.get_after, 0, subscriber_generation="sub-1")
            for rec in page.records:
                seen_records[rec.sequence] = rec
            if page.highest_sequence > 0:
                await asyncio.to_thread(
                    journal.ack, page.highest_sequence, subscriber_generation="sub-1"
                )
            await asyncio.sleep(0.01)

    acker = asyncio.create_task(_recording_acker())
    try:
        # Turn 1 binds orig-sid-cfg.
        await adapter.run_turn(_make_turn_request("turn 1"), _make_ctx(conv_id, "r1"))
        assert adapter._executor is not None
        adapter._abandon_executor(adapter._executor)
        await adapter._prepare_turn_retry()

        # Turn 2 resumes with observed={} (no desired overrides): configOptions populated,
        # startup_ready=True, root observation.patch journaled, and _meta accepted without error.
        req2 = _make_turn_request("turn 2")
        req2._acp_initial_config_options = {}
        await adapter.run_turn(req2, _make_ctx(conv_id, "r2"))
        for rec in journal.get_after(0, subscriber_generation="sub-1").records:
            seen_records[rec.sequence] = rec
        resumed_exec = adapter._executor
        assert resumed_exec is not None
        state2 = _acp_cfg.state_of(resumed_exec)
        assert state2.startup_ready is True
        assert state2.options == resumed_config_options
        assert resumed_exec._active_model == "model-alpha"
        assert resumed_exec._initial_model == "model-alpha"

        obs_patches_after_t2 = [
            rec.data["operation"]["observation"]
            for _, rec in sorted(seen_records.items())
            if rec.kind == "observation.patch"
            and isinstance(rec.data.get("operation"), dict)
            and isinstance(rec.data["operation"].get("observation"), dict)
            and "config_options" in rec.data["operation"]["observation"]
        ]
        assert len(obs_patches_after_t2) == 1
        assert obs_patches_after_t2[0]["config_options_source"] == "session_new"
        assert obs_patches_after_t2[0]["config_options"] == resumed_config_options

        # Turn 3 discards executor again and resumes with desired options set:
        # desired options are reconciled via session/set_config_option and journaled.
        adapter._abandon_executor(resumed_exec)
        await adapter._prepare_turn_retry()
        req3 = _make_turn_request("turn 3")
        req3._acp_initial_config_options = {
            "effort": "high",
            "interaction_mode": "autonomous",
        }
        await adapter.run_turn(req3, _make_ctx(conv_id, "r3"))
        for rec in journal.get_after(0, subscriber_generation="sub-1").records:
            seen_records[rec.sequence] = rec
        resumed_exec3 = adapter._executor
        assert resumed_exec3 is not None
        state3 = _acp_cfg.state_of(resumed_exec3)
        assert state3.startup_ready is True
        assert state3.results == {"effort": "applied", "interaction_mode": "applied"}
        assert state3.options is not None
        by_id = {opt["id"]: opt["currentValue"] for opt in state3.options}
        assert by_id == {
            "model": "model-alpha",
            "effort": "high",
            "interaction_mode": "autonomous",
        }

        obs_patches_after_t3 = [
            rec.data["operation"]["observation"]
            for _, rec in sorted(seen_records.items())
            if rec.kind == "observation.patch"
            and isinstance(rec.data.get("operation"), dict)
            and isinstance(rec.data["operation"].get("observation"), dict)
            and "config_options" in rec.data["operation"]["observation"]
        ]
        sources = [p["config_options_source"] for p in obs_patches_after_t3]
        assert sources == ["session_new", "session_new", "set_config_option"]
        assert obs_patches_after_t3[-1]["config_option_results"] == {
            "effort": "applied",
            "interaction_mode": "applied",
        }
    finally:
        acker.cancel()
        await asyncio.gather(acker, return_exceptions=True)
        for ex in created:
            await ex.close()

    frames = _read_wire_log(log_path)
    set_calls = [f for f in frames if f.get("method") == "session/set_config_option"]
    assert [
        (c["params"]["sessionId"], c["params"]["configId"], c["params"]["value"])
        for c in set_calls
    ] == [
        ("orig-sid-cfg", "effort", "high"),
        ("orig-sid-cfg", "interaction_mode", "autonomous"),
    ]
    assert [f.get("method") for f in frames if f.get("method") == "session/new"] == ["session/new"]
    assert [f.get("method") for f in frames if f.get("method") == "session/resume"] == [
        "session/resume",
        "session/resume",
    ]


@pytest.mark.asyncio
async def test_non_opted_acp_abandoned_executor_returns_none_capabilities(
    tmp_path: Path,
) -> None:
    """Non-opted ACP sessions (no grants) return None capabilities after abandonment."""
    conv_id = "conv_non_opted_abandoned"
    journal = _make_journal(tmp_path, conv_id)
    cmd, _ = build_scripted_acp_command(
        tmp_path,
        name="non_opted_abandon",
        session_id="orig-sid-non-opted",
        extension_ack=_EXT_ACK,
        resume_capability={},
        turns=[[{"op": "chunk", "text": "hello"}, {"op": "done"}]],
    )
    # Agent config advertises acp_extensions, but the turn carries NO per-session grants.
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal)
    acker = _start_journal_acker(journal)
    try:
        req = _make_turn_request("turn 1", opted=False)
        await adapter.run_turn(req, _make_ctx(conv_id, "resp_1"))
        caps_before = await adapter.session_report_capabilities(conv_id)
        assert caps_before is not None
        assert adapter._executor is not None
        adapter._abandon_executor(adapter._executor)
        assert adapter._executor is None
        assert await adapter.session_report_capabilities(conv_id) is None
    finally:
        acker.cancel()
        await asyncio.gather(acker, return_exceptions=True)
        for ex in created:
            await ex.close()


@pytest.mark.asyncio
async def test_resume_rolls_report_epoch_when_runner_context_generation_changes(
    tmp_path: Path,
) -> None:
    """Relaunched runner (new context_generation) opens a fresh report epoch on session/resume."""
    conv_id = "conv_relaunch_cg"
    journal_r1 = _make_journal(tmp_path, conv_id, subdir="shared_journal")
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="relaunch_cg",
        session_id="orig-sid-relaunch",
        extension_ack=_EXT_ACK,
        resume_capability={},
        turns=[
            [{"op": "chunk", "text": "t1"}, {"op": "done"}],
            [{"op": "chunk", "text": "t2-same-runner"}, {"op": "done"}],
            [{"op": "chunk", "text": "t3-new-runner"}, {"op": "done"}],
        ],
    )

    # Capture every durable journal record emitted across turns before acking.
    captured_records: list[dict[str, Any]] = []

    def _start_capturing_acker(journal: SessionReportJournal, sub_gen: str) -> asyncio.Task[None]:
        async def _loop() -> None:
            cursor = 0
            while True:
                page = await asyncio.to_thread(
                    journal.get_after, cursor, subscriber_generation=sub_gen
                )
                for rec in page.records:
                    captured_records.append(
                        {
                            "sequence": rec.sequence,
                            "epoch_ordinal": rec.epoch_ordinal,
                            "native_epoch": rec.native_epoch,
                            "kind": rec.kind,
                            "context_generation": rec.data.get("context_generation"),
                            "root_native_session_id": rec.data.get("root_native_session_id"),
                        }
                    )
                    cursor = rec.sequence
                if page.highest_sequence > 0:
                    await asyncio.to_thread(
                        journal.ack, page.highest_sequence, subscriber_generation=sub_gen
                    )
                await asyncio.sleep(0.01)

        return asyncio.create_task(_loop())

    # Runner 1 (context_generation = cg-runner-1): Turn 1 establishes E1, Turn 2 reuses E1.
    adapter1, created1 = _make_adapter(tmp_path, cmd, conv_id, journal_r1)
    acker1 = _start_capturing_acker(journal_r1, "sub-1")
    try:
        req1 = _make_turn_request("turn 1")
        await adapter1.run_turn(req1, _make_ctx(conv_id, "resp_1", ctx_gen="cg-runner-1"))
        bound_r1 = journal_r1.bound_epoch()
        assert bound_r1 is not None
        epoch_r1, sid_r1, cg_r1, _ = bound_r1
        assert sid_r1 == "orig-sid-relaunch"
        assert cg_r1 == "cg-runner-1"

        # Same runner discards executor -> resume keeps exact same native_epoch & cg.
        assert adapter1._executor is not None
        adapter1._abandon_executor(adapter1._executor)
        await adapter1._prepare_turn_retry()
        req2 = _make_turn_request("turn 2")
        await adapter1.run_turn(req2, _make_ctx(conv_id, "resp_2", ctx_gen="cg-runner-1"))
        assert created1[1]._session_id == "orig-sid-relaunch"
        assert created1[1]._native_epoch == epoch_r1
        assert created1[1]._native_context_generation == "cg-runner-1"
    finally:
        acker1.cancel()
        await asyncio.gather(acker1, return_exceptions=True)
        for ex in created1:
            await ex.close()

    # Runner 2 (relaunched with new runner_id -> cg-runner-2) opens the SAME surviving journal.
    journal_r2 = SessionReportJournal(
        conv_id,
        server_identity="srv-1",
        subscriber_generation="sub-2",
        root=tmp_path / "shared_journal",
    )
    journal_r2.acquire_owner()
    adapter2, created2 = _make_adapter(tmp_path, cmd, conv_id, journal_r2)
    adapter2._session_report_subscriber_generation = "sub-2"
    acker2 = _start_capturing_acker(journal_r2, "sub-2")
    try:
        before_count = len(captured_records)
        req3 = _make_turn_request("turn 3 after runner relaunch")
        await adapter2.run_turn(req3, _make_ctx(conv_id, "resp_3", ctx_gen="cg-runner-2"))
        # Wait briefly for capturing acker to read Turn 3 records.
        for _ in range(50):
            if len(captured_records) > before_count:
                break
            await asyncio.sleep(0.01)
        assert len(created2) == 1
        assert created2[0]._session_id == "orig-sid-relaunch"
        assert created2[0]._native_epoch != epoch_r1
        assert created2[0]._native_context_generation == "cg-runner-2"
        bound_r2 = journal_r2.bound_epoch()
        assert bound_r2 is not None
        assert bound_r2[0] == created2[0]._native_epoch
        assert bound_r2[1] == "orig-sid-relaunch"
        assert bound_r2[2] == "cg-runner-2"
        caps_r2 = await adapter2.session_report_capabilities(conv_id)
        assert caps_r2 is not None
        assert caps_r2["native_epoch"] == created2[0]._native_epoch
        assert caps_r2["epoch_ordinal"] == 2
    finally:
        acker2.cancel()
        await asyncio.gather(acker2, return_exceptions=True)
        for ex in created2:
            await ex.close()

    r2_records = [r for r in captured_records if r["epoch_ordinal"] == 2]
    assert r2_records, "Expected Turn 3 reports under new epoch_ordinal=2"
    assert all(r["context_generation"] == "cg-runner-2" for r in r2_records)
    assert all(r["root_native_session_id"] == "orig-sid-relaunch" for r in r2_records)

    frames = _read_wire_log(log_path)
    assert [
        f["method"] for f in frames if f.get("method") in ("session/new", "session/resume")
    ] == ["session/new", "session/resume", "session/resume"]


@pytest.mark.asyncio
async def test_same_context_resume_ignores_transient_busy_on_optional_identity_lookup(
    tmp_path: Path,
) -> None:
    """A transient SessionReportJournalBusy on the optional same-context identity lookup during
    resume must not go through _call_report_sink or fail/kill the resumed session."""
    from omnigent.runtime.harnesses.session_reports import SessionReportJournalBusy

    cmd, _log_path = build_scripted_acp_command(
        tmp_path,
        name="busy_identity_lookup",
        session_id="orig-sid-busy-id",
        extension_ack=_EXT_ACK,
        resume_capability={},
        turns=[
            [{"op": "chunk", "text": "ok"}, {"op": "done"}],
            [{"op": "chunk", "text": "ok"}, {"op": "done"}],
        ],
    )
    conv_id = "conv-resume-busy-identity"
    journal = _make_journal(tmp_path, conv_id)
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal)
    acker = _start_journal_acker(journal)
    try:
        req1 = _make_turn_request("turn 1")
        await adapter.run_turn(req1, _make_ctx(conv_id, "resp_1", ctx_gen="cg-busy-1"))
        bound = journal.bound_epoch()
        assert bound is not None
        epoch1, sid1, _, _ = bound
        assert sid1 == "orig-sid-busy-id"

        assert adapter._executor is not None
        adapter._abandon_executor(adapter._executor)
        await adapter._prepare_turn_retry()

        orig_identity_for_epoch = journal.identity_for_epoch
        injected_busy = 0

        def _busy_once(native_epoch: str | None) -> tuple[str, int | None]:
            nonlocal injected_busy
            if injected_busy == 0:
                injected_busy += 1
                raise SessionReportJournalBusy("simulated busy lock on optional identity lookup")
            return orig_identity_for_epoch(native_epoch)

        journal.identity_for_epoch = _busy_once  # type: ignore[method-assign]
        try:
            req2 = _make_turn_request("turn 2")
            await adapter.run_turn(req2, _make_ctx(conv_id, "resp_2", ctx_gen="cg-busy-1"))
        finally:
            journal.identity_for_epoch = orig_identity_for_epoch  # type: ignore[method-assign]

        assert injected_busy == 1
        assert len(created) == 2
        assert created[1]._session_id == "orig-sid-busy-id"
        assert created[1]._native_epoch == epoch1
        assert created[1].session_report_status().state != "failed"
    finally:
        acker.cancel()
        await asyncio.gather(acker, return_exceptions=True)
        for ex in created:
            await ex.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_delay", [0.0, 0.5], ids=["immediate_eof", "delayed_eof_500ms"])
async def test_unsolicited_cancelled_stop_reason_ends_as_cancelled_and_resumes(
    tmp_path: Path, exit_delay: float
) -> None:
    """SIGTERM-driven stopReason=cancelled emits response.cancelled; immediate Continue resumes."""
    pid_path = tmp_path / f"agent-{exit_delay}.pid"
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name=f"sigterm_cancel_{str(exit_delay).replace('.', '_')}",
        session_id="orig-sid-sigterm",
        extension_ack=_EXT_ACK,
        resume_capability={},
        pid_path=pid_path,
        sigterm_cancel_exit_delay=exit_delay,
        turns=[
            [
                {
                    "op": "request",
                    "id": 901,
                    "method": "_com.example/demo/run_state",
                    "params": {
                        "sessionId": "orig-sid-sigterm",
                        "seq": 1,
                        "state": {"stage": "working"},
                    },
                },
                {"op": "chunk", "text": "in-flight"},
                {"op": "wait_notification", "method": "never/sent"},
            ]
        ],
        resume_turns=[
            [
                {"op": "chunk", "text": "resumed-ok"},
                {"op": "done", "stop_reason": "end_turn"},
            ]
        ],
    )

    conv_id = f"conv-sigterm-cancel-{exit_delay}"
    journal = _make_journal(tmp_path, conv_id, subdir=f"journal-{exit_delay}")
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal)
    acker = _start_journal_acker(journal)
    try:
        req1 = _make_turn_request("turn 1 work")
        ctx1 = _make_ctx(conv_id, "resp_1", ctx_gen="cg-sigterm")
        adapter._in_flight[ctx1.response_id] = ctx1
        task1 = asyncio.create_task(adapter.run_turn(req1, ctx1))

        for _ in range(200):
            if any(f.get("id") == 901 and "result" in f for f in _read_wire_log(log_path)):
                break
            await asyncio.sleep(0.02)
        else:
            pytest.fail("Extension run_state report was not acked before SIGTERM")

        pid1 = int(pid_path.read_text(encoding="utf-8").strip())
        # Kill subprocess mid-turn with SIGTERM — NO client session/cancel is sent.
        os.kill(pid1, signal.SIGTERM)

        await asyncio.wait_for(task1, timeout=10.0)
        terminal1 = await adapter._build_terminal_event(ctx1, "demo", task1, sequence=1)
        assert ctx1.cancelled.is_set() is True
        assert terminal1.type == "response.cancelled"
        assert terminal1.response.status == "cancelled"

        # Send Continue IMMEDIATELY after terminal1 with no polling for EOF or exit.
        req2 = _make_turn_request("continue")
        ctx2 = _make_ctx(conv_id, "resp_2", ctx_gen="cg-sigterm")
        adapter._in_flight[ctx2.response_id] = ctx2
        task2 = asyncio.create_task(adapter.run_turn(req2, ctx2))
        await asyncio.wait_for(task2, timeout=10.0)
        terminal2 = await adapter._build_terminal_event(ctx2, "demo", task2, sequence=2)
        assert ctx2.cancelled.is_set() is False
        assert terminal2.type == "response.completed"
        assert terminal2.response.status == "completed"

        frames = _read_wire_log(log_path)
        methods = [f.get("method") for f in frames if f.get("method")]
        assert "session/cancel" not in methods
        assert methods.count("session/new") == 1
        assert methods.count("session/resume") == 1
        resume_frame = next(f for f in frames if f.get("method") == "session/resume")
        assert resume_frame["params"]["sessionId"] == "orig-sid-sigterm"
        assert len(created) == 2
        assert created[1]._session_id == "orig-sid-sigterm"
    finally:
        acker.cancel()
        await asyncio.gather(acker, return_exceptions=True)
        for ex in created:
            await ex.close()


@pytest.mark.asyncio
async def test_user_stop_session_cancel_ends_as_cancelled_and_continues_live(
    tmp_path: Path,
) -> None:
    """User-pressed Stop sends session/cancel, ends as response.cancelled, and reuses session."""
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="user_stop_live",
        session_id="orig-sid-stop",
        extension_ack=_EXT_ACK,
        resume_capability={},
        turns=[
            [
                {"op": "chunk", "text": "started"},
                {"op": "wait_notification", "method": "session/cancel"},
                {"op": "done", "stop_reason": "cancelled"},
            ],
            [
                {"op": "chunk", "text": "followup-ok"},
                {"op": "done", "stop_reason": "end_turn"},
            ],
        ],
    )
    conv_id = "conv-user-stop-live"
    journal = _make_journal(tmp_path, conv_id)
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal)
    acker = _start_journal_acker(journal)
    try:
        req1 = _make_turn_request("turn 1")
        ctx1 = _make_ctx(conv_id, "resp_1", ctx_gen="cg-stop")
        adapter._in_flight[ctx1.response_id] = ctx1
        task1 = asyncio.create_task(adapter.run_turn(req1, ctx1))

        for _ in range(200):
            if any(f.get("method") == "session/prompt" for f in _read_wire_log(log_path)):
                break
            await asyncio.sleep(0.02)
        else:
            pytest.fail("Turn 1 prompt did not reach subprocess")

        reply = await adapter._handle_interrupt_event()
        assert reply.status_code == 204
        await asyncio.wait_for(task1, timeout=10.0)
        terminal1 = await adapter._build_terminal_event(ctx1, "demo", task1, sequence=1)
        assert ctx1.cancelled.is_set() is True
        assert terminal1.type == "response.cancelled"
        assert terminal1.response.status == "cancelled"

        # Turn 2 continues on the SAME live process without respawning or calling session/resume.
        req2 = _make_turn_request("turn 2 after stop")
        ctx2 = _make_ctx(conv_id, "resp_2", ctx_gen="cg-stop")
        adapter._in_flight[ctx2.response_id] = ctx2
        task2 = asyncio.create_task(adapter.run_turn(req2, ctx2))
        await asyncio.wait_for(task2, timeout=10.0)
        terminal2 = await adapter._build_terminal_event(ctx2, "demo", task2, sequence=2)
        assert ctx2.cancelled.is_set() is False
        assert terminal2.type == "response.completed"
        assert terminal2.response.status == "completed"

        frames = _read_wire_log(log_path)
        methods = [f.get("method") for f in frames if f.get("method")]
        assert methods.count("session/new") == 1
        assert methods.count("session/cancel") >= 1
        assert methods.count("session/resume") == 0
        assert methods.count("session/prompt") == 2
        assert len(created) == 1
    finally:
        acker.cancel()
        await asyncio.gather(acker, return_exceptions=True)
        for ex in created:
            await ex.close()


@pytest.mark.asyncio
async def test_non_opted_unsolicited_cancelled_stop_reason_preserves_base_behavior(
    tmp_path: Path,
) -> None:
    """Non-opted ACP sessions preserve base completion behavior on unsolicited cancelled."""
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="non_opted_cancel",
        session_id="non-opted-sid-1",
        turns=[
            [
                {"op": "chunk", "text": "partial"},
                {"op": "done", "stop_reason": "cancelled"},
            ],
            [
                {"op": "chunk", "text": "stopped"},
                {"op": "wait_notification", "method": "session/cancel"},
                {"op": "done", "stop_reason": "cancelled"},
            ],
        ],
    )
    conv_id = "conv-non-opted-cancel"
    created: list[AcpExecutor] = []

    def _factory() -> AcpExecutor:
        ex = AcpExecutor(
            AcpAgentConfig(
                command=cmd,
                name="non-opted-demo",
                omnigent_mcp=False,
                acp_extensions=(),
                standard_subagents=True,
            ),
            cwd=str(tmp_path),
        )
        created.append(ex)
        return ex

    adapter = ExecutorAdapter(_factory, harness_label="ACP")
    try:
        req1 = _make_turn_request("turn 1", opted=False)
        ctx1 = _make_ctx(conv_id, "resp_1", ctx_gen="cg-non-opted")
        adapter._in_flight[ctx1.response_id] = ctx1
        task1 = asyncio.create_task(adapter.run_turn(req1, ctx1))
        await asyncio.wait_for(task1, timeout=10.0)
        terminal1 = await adapter._build_terminal_event(ctx1, "demo", task1, sequence=1)
        assert ctx1.cancelled.is_set() is False
        assert terminal1.type == "response.completed"
        assert terminal1.response.status == "completed"

        # User-pressed Stop on a non-opted session still ends as response.cancelled.
        req2 = _make_turn_request("turn 2", opted=False)
        ctx2 = _make_ctx(conv_id, "resp_2", ctx_gen="cg-non-opted")
        adapter._in_flight[ctx2.response_id] = ctx2
        task2 = asyncio.create_task(adapter.run_turn(req2, ctx2))
        for _ in range(200):
            prompts = [f for f in _read_wire_log(log_path) if f.get("method") == "session/prompt"]
            if len(prompts) >= 2:
                break
            await asyncio.sleep(0.02)
        else:
            pytest.fail("Turn 2 prompt did not reach subprocess")
        reply = await adapter._handle_interrupt_event()
        assert reply.status_code == 204
        await asyncio.wait_for(task2, timeout=10.0)
        terminal2 = await adapter._build_terminal_event(ctx2, "demo", task2, sequence=2)
        assert ctx2.cancelled.is_set() is True
        assert terminal2.type == "response.cancelled"
        assert terminal2.response.status == "cancelled"
    finally:
        for ex in created:
            await ex.close()


@pytest.mark.asyncio
async def test_sink_eof_error_fails_with_delivery_failed_while_transport_eof_cancels(
    tmp_path: Path,
) -> None:
    """Sink EOFError from journal.append fails as delivery_failed; transport EOF cancels."""
    from omnigent.acp_extensions import to_grants
    from omnigent.inner.acp_extension_relay import AcpTransportEofError, opted_fatal_error
    from omnigent.inner.acp_negotiation import SessionExtensionPolicy
    from omnigent.inner.acp_resume import should_abandon_dead_opted_executor

    policy = SessionExtensionPolicy(grants=to_grants(_EXT_GRANT))
    transport_eof = AcpTransportEofError(
        "ACP subprocess exited while session reporting was active"
    )
    sink_eof = EOFError("truncated journal file")

    assert opted_fatal_error(policy, transport_eof, stop_reason="cancelled") is None
    sink_err = opted_fatal_error(policy, sink_eof, stop_reason="cancelled")
    assert sink_err is not None
    assert sink_err.code == "acp_extension_delivery_failed"
    eof_on_end_turn = opted_fatal_error(policy, transport_eof, stop_reason="end_turn")
    assert eof_on_end_turn is not None
    assert eof_on_end_turn.code == "acp_extension_delivery_failed"

    class _FakeExec:
        def __init__(self, failure: BaseException) -> None:
            self._report_failure = failure
            self._proc = None

    assert should_abandon_dead_opted_executor(_FakeExec(transport_eof)) is True
    assert should_abandon_dead_opted_executor(_FakeExec(sink_eof)) is False

    # End-to-end: fail ONLY the in-turn extension observation append so setup completes,
    # session/prompt runs, and SIGTERM causes the agent to reply stopReason=cancelled.
    cmd, log_path = build_scripted_acp_command(
        tmp_path,
        name="sink_eof_cancel",
        session_id="orig-sid-sink-eof",
        extension_ack=_EXT_ACK,
        resume_capability={},
        sigterm_cancel_exit_delay=0.0,
        turns=[
            [
                {
                    "op": "request",
                    "id": 911,
                    "method": "_com.example/demo/run_state",
                    "params": {
                        "sessionId": "orig-sid-sink-eof",
                        "seq": 1,
                        "state": {"stage": "working"},
                    },
                },
                {"op": "wait_notification", "method": "never/sent"},
            ]
        ],
    )
    conv_id = "conv-sink-eof-cancel"
    journal = _make_journal(tmp_path, conv_id)
    orig_append = journal.append
    injected_sink_eof = 0

    def _failing_in_turn_append(report: Any) -> Any:
        nonlocal injected_sink_eof
        obs = report.data.get("operation", {}).get("observation", {})
        if report.kind == "observation.patch" and isinstance(obs, dict) and "extensions" in obs:
            injected_sink_eof += 1
            raise EOFError("simulated journal EOF")
        return orig_append(report)

    journal.append = _failing_in_turn_append  # type: ignore[method-assign]
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal)
    acker = _start_journal_acker(journal)
    try:
        req = _make_turn_request("turn 1")
        ctx = _make_ctx(conv_id, "resp_1", ctx_gen="cg-sink-eof")
        adapter._in_flight[ctx.response_id] = ctx
        task = asyncio.create_task(adapter.run_turn(req, ctx))
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=10.0)
        terminal = await adapter._build_terminal_event(ctx, "demo", task, sequence=1)
        assert injected_sink_eof == 1
        assert any(f.get("method") == "session/prompt" for f in _read_wire_log(log_path))
        assert ctx.cancelled.is_set() is False
        assert terminal.type == "response.failed"
        assert terminal.response.error is not None
        assert terminal.response.error.code == "acp_extension_delivery_failed"
    finally:
        acker.cancel()
        await asyncio.gather(acker, return_exceptions=True)
        journal.append = orig_append  # type: ignore[method-assign]
        for ex in created:
            await ex.close()


@pytest.mark.asyncio
async def test_pre_initialize_auth_expired_exit_fast_fails_with_sanitized_diagnostics(
    tmp_path: Path,
) -> None:
    """Pre-initialize auth-expired exit fast-fails with structured non-secret diagnostics."""
    import json as _json
    import sys as _sys

    from omnigent.runner.app import _normalize_turn_error, _response_failed_payload
    from omnigent.runner.app_support import finalize_failed_turn
    from omnigent.server.routes._sessions.common import (
        _LAST_TASK_ERROR_CODE_LABEL_KEY,
        _LAST_TASK_ERROR_DIAGNOSTICS_LABEL_KEY,
        _LAST_TASK_ERROR_MESSAGE_LABEL_KEY,
    )
    from omnigent.server.routes._sessions.helpers import (
        _error_item_from_sse,
        _last_task_error_from_labels,
        _serialize_error_diagnostics_label,
    )

    secret_bearer = "syntheticBearerSecret987654"
    secret_cookie = "syntheticSessionCookieValue4321"
    secret_query = "syntheticQueryToken5555"
    secret_env = "syntheticEnvApiSecret7777"
    script = tmp_path / "auth_expired_agent.py"
    script.write_text(
        "import sys\n"
        f"sys.stderr.write('Authorization: Bearer {secret_bearer}\\n')\n"
        f"sys.stderr.write('Cookie: session={secret_cookie}\\n')\n"
        f"sys.stderr.write('https://auth.example.invalid/login?token={secret_query}\\n')\n"
        f"sys.stderr.write('API_TOKEN={secret_env} Workspace token expired; please log in\\n')\n"
        "sys.stderr.flush()\n"
        "sys.exit(1)\n"
    )
    cmd = f"{_sys.executable} {script}"

    conv_id = "conv_pre_init_auth_expired"
    journal = _make_journal(tmp_path, conv_id)
    journal.begin_native_epoch("ep-1")
    journal.bind_native_session("ep-1", "orig-sid-auth")

    sleep_calls: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal, resume_backoff=(0.1, 0.25))
    orig_factory = adapter._executor_factory

    def _wrapped_factory() -> AcpExecutor:
        ex = orig_factory()
        ex._resume_sleep = _fake_sleep  # type: ignore[attr-defined]
        return ex

    adapter._executor_factory = _wrapped_factory
    try:
        with pytest.raises(InnerExecutorError) as exc_info:
            await adapter.run_turn(_make_turn_request("resume turn"), _make_ctx(conv_id, "resp_2"))
        err = exc_info.value
        assert err.code == "acp_extension_session_lost"
        assert err.remediation is None
        # Deterministic pre-initialize auth_expired fast-fails without burning retries.
        assert sleep_calls == []
        assert isinstance(err.diagnostics, dict)
        assert err.diagnostics == {
            "phase": "pre_initialize",
            "reason_category": "auth_expired",
            "exit_code": 1,
            "attempts": 1,
        }
        assert "stderr_summary" not in err.diagnostics
        assert "Workspace token expired" not in str(err)

        # Propagate through ErrorDetail -> response.failed -> ErrorData -> last_task_error.
        detail = adapter._build_error_detail(err)
        assert detail.code == "acp_extension_session_lost"
        assert detail.remediation is None
        assert detail.diagnostics == err.diagnostics

        detail_dict = detail.model_dump()
        failed_event = _response_failed_payload(detail_dict, source="harness")
        assert failed_event["response"]["error"]["diagnostics"] == err.diagnostics
        finalized = finalize_failed_turn(conv_id, detail_dict, _normalize_turn_error, {}, {})
        assert finalized["diagnostics"] == err.diagnostics

        item = _error_item_from_sse(failed_event, response_id="resp_2")
        assert item is not None
        assert item.data.diagnostics == err.diagnostics

        labels = {
            _LAST_TASK_ERROR_CODE_LABEL_KEY: detail.code,
            _LAST_TASK_ERROR_MESSAGE_LABEL_KEY: detail.message,
            _LAST_TASK_ERROR_DIAGNOSTICS_LABEL_KEY: _serialize_error_diagnostics_label(
                detail.diagnostics
            ),
        }
        projected = _last_task_error_from_labels(labels)
        assert projected is not None
        projected_diag = projected["diagnostics"]
        assert isinstance(projected_diag, dict)
        assert projected_diag == {
            "phase": "pre_initialize",
            "reason_category": "auth_expired",
            "exit_code": 1,
            "attempts": 1,
        }
        assert "stderr_summary" not in projected_diag

        serialized_all = _json.dumps(
            {
                "message": str(err),
                "detail": detail_dict,
                "failed_event": failed_event,
                "error_data": item.data.model_dump(),
                "last_task_error": projected,
            }
        )
        for secret in (secret_bearer, secret_cookie, secret_query, secret_env):
            assert secret not in serialized_all, f"leaked secret {secret} in ACP diagnostics"
    finally:
        for ex in created:
            await ex.close()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.asyncio
async def test_pre_initialize_signal_exit_classifies_runner_lost(tmp_path: Path) -> None:
    """Pre-initialize signal kill reports exit_signal and runner_lost (not auth_expired)."""
    import sys as _sys

    script = tmp_path / "killed_agent.py"
    script.write_text(
        "import os, signal, sys\n"
        "sys.stderr.write('process killed unexpectedly\\n')\n"
        "sys.stderr.flush()\n"
        "os.kill(os.getpid(), signal.SIGKILL)\n"
    )
    cmd = f"{_sys.executable} {script}"

    conv_id = "conv_pre_init_sigkill"
    journal = _make_journal(tmp_path, conv_id)
    journal.begin_native_epoch("ep-1")
    journal.bind_native_session("ep-1", "orig-sid-sigkill")

    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal, resume_backoff=(0.0, 0.0))
    orig_factory = adapter._executor_factory

    def _wrapped_factory() -> AcpExecutor:
        ex = orig_factory()
        ex._resume_max_attempts = 2  # type: ignore[attr-defined]
        return ex

    adapter._executor_factory = _wrapped_factory
    try:
        with pytest.raises(InnerExecutorError) as exc_info:
            await adapter.run_turn(_make_turn_request("resume turn"), _make_ctx(conv_id, "resp_2"))
        err = exc_info.value
        assert err.code == "acp_extension_session_lost"
        assert err.remediation is None
        assert isinstance(err.diagnostics, dict)
        assert err.diagnostics["phase"] == "pre_initialize"
        assert err.diagnostics["reason_category"] == "runner_lost"
        assert err.diagnostics["exit_signal"] == "SIGKILL"
        assert "exit_code" not in err.diagnostics
        assert err.diagnostics["attempts"] == 2
    finally:
        for ex in created:
            await ex.close()


@pytest.mark.asyncio
async def test_cold_start_pre_initialize_exit_sanitizes_stderr_and_attaches_diagnostics(
    tmp_path: Path,
) -> None:
    """Cold-start pre-initialize failure attaches sanitized diagnostics and scrubs secrets."""
    import sys as _sys

    secret = "sk-syntheticColdStartSecret9876543210"
    script = tmp_path / "cold_start_auth_fail.py"
    script.write_text(
        "import sys\n"
        f"sys.stderr.write('Authentication required: key={secret} token expired\\n')\n"
        "sys.stderr.flush()\n"
        "sys.exit(1)\n"
    )
    cmd = f"{_sys.executable} {script}"

    conv_id = "conv_cold_start_diag"
    journal = _make_journal(tmp_path, conv_id)
    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal)
    try:
        with pytest.raises(InnerExecutorError) as exc_info:
            await adapter.run_turn(_make_turn_request("first turn"), _make_ctx(conv_id, "resp_1"))
        err = exc_info.value
        assert err.code == "acp_extension_session_lost"
        assert err.remediation is None
        assert secret not in str(err)
        assert "Authentication required" not in str(err)
        assert err.diagnostics == {
            "phase": "pre_initialize",
            "reason_category": "auth_expired",
            "exit_code": 1,
            "attempts": 1,
        }
        assert "stderr_summary" not in err.diagnostics

        detail = adapter._build_error_detail(err)
        assert detail.code == "acp_extension_session_lost"
        assert detail.remediation is None
        assert detail.diagnostics == err.diagnostics
        assert secret not in detail.message
    finally:
        for ex in created:
            await ex.close()


def test_runner_report_unavailable_session_lost_propagates_runner_lost_diagnostics() -> None:
    """503 runner_report_unavailable_payload carries report_channel/runner_lost diagnostics."""
    from fastapi.responses import JSONResponse

    from omnigent.errors import OmnigentError
    from omnigent.runner.app import _harness_error_response_error
    from omnigent.server.acp_session_settings import raise_if_session_lost

    opted_cache = {"s1": {"_omnigent_acp_extensions": ["com.example/demo@1"]}}
    body = runner_report_unavailable_payload(
        opted_cache, "s1", {}, "report subscriber channel closed"
    )
    assert body["diagnostics"] == {"phase": "report_channel", "reason_category": "runner_lost"}

    harness_err = _harness_error_response_error(JSONResponse(status_code=503, content=body))
    assert harness_err["diagnostics"] == {
        "phase": "report_channel",
        "reason_category": "runner_lost",
    }

    class _FakeResp:
        status_code = 503

        def json(self) -> dict[str, Any]:
            return body

    with pytest.raises(OmnigentError) as exc_info:
        raise_if_session_lost(_FakeResp())
    assert exc_info.value.code == "acp_extension_session_lost"
    assert exc_info.value.diagnostics == {
        "phase": "report_channel",
        "reason_category": "runner_lost",
    }


@pytest.mark.asyncio
async def test_stream_report_unavailable_propagates_diagnostics_to_response_failed() -> None:
    """Live-stream report failure propagates runner_lost diagnostics into response.failed."""
    from omnigent.acp_extensions import ensure_stream_report_subscriber
    from omnigent.runner.app import _response_failed_payload

    class _FailingManager:
        async def get_client(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("runner harness socket closed")

    opted_cache = {"s1": {"_omnigent_acp_extensions": ["com.example/demo@1"]}}
    client, err_dict = await ensure_stream_report_subscriber(
        _FailingManager(),
        lambda *_a, **_k: asyncio.sleep(0),  # type: ignore[arg-type,return-value]
        "s1",
        "acp:demo",
        {},
        opted_cache,
        {},
        lambda exc, *, context: f"{context}: {exc}",
        0.05,
        delays=(0.0,),
    )
    assert client is None
    assert err_dict is not None
    assert err_dict["code"] == "acp_extension_session_lost"
    assert err_dict["diagnostics"] == {
        "phase": "report_channel",
        "reason_category": "runner_lost",
    }

    failed_event = _response_failed_payload(err_dict, source="stream")
    assert failed_event["response"]["error"]["code"] == "acp_extension_session_lost"
    assert failed_event["response"]["error"]["diagnostics"] == {
        "phase": "report_channel",
        "reason_category": "runner_lost",
    }


@pytest.mark.asyncio
async def test_last_task_error_diagnostics_persist_and_reload_via_store(tmp_path: Path) -> None:
    """_persist_session_status_error_labels writes diagnostics to the store and reloads them."""
    from omnigent.server.routes._sessions.helpers import (
        _last_task_error_from_labels,
        _persist_session_status_error_labels,
    )
    from omnigent.server.schemas import ErrorDetail
    from omnigent.stores.conversation_store.sqlalchemy_store import (
        SqlAlchemyConversationStore,
    )

    store = SqlAlchemyConversationStore(f"sqlite:///{tmp_path / 'conv.db'}")
    conv = store.create_conversation(title="acp diag persistence")
    detail = ErrorDetail(
        code="acp_extension_session_lost",
        message="ACP session startup failed: auth expired",
        remediation=None,
        diagnostics={
            "phase": "pre_initialize",
            "reason_category": "auth_expired",
            "exit_code": 1,
            "attempts": 1,
        },
    )
    await _persist_session_status_error_labels(conv.id, detail, store, require_durable=True)

    reloaded = store.get_conversation(conv.id)
    assert reloaded is not None
    projected = _last_task_error_from_labels(reloaded.labels)
    assert projected is not None
    assert projected["code"] == "acp_extension_session_lost"
    assert "remediation" not in projected
    assert projected["diagnostics"] == detail.diagnostics

    # Clearing error labels clears persisted diagnostics as well.
    await _persist_session_status_error_labels(conv.id, None, store, require_durable=True)
    cleared = store.get_conversation(conv.id)
    assert cleared is not None
    assert _last_task_error_from_labels(cleared.labels) is None


@pytest.mark.asyncio
async def test_drain_and_snapshot_acp_exit_propagates_caller_cancellation() -> None:
    """Caller cancellation during stderr drain propagates CancelledError cleanly."""
    from omnigent.inner.acp_resume import drain_and_snapshot_acp_exit

    started = asyncio.Event()

    async def _slow_stderr() -> None:
        started.set()
        await asyncio.sleep(10.0)

    stderr_task = asyncio.create_task(_slow_stderr())
    await started.wait()
    fake_executor = SimpleNamespace(
        _proc=SimpleNamespace(returncode=1),
        _stderr_task=stderr_task,
        _recent_stderr=[],
    )
    drain_task = asyncio.create_task(
        drain_and_snapshot_acp_exit(fake_executor, drain_timeout_s=5.0)
    )
    await asyncio.sleep(0.01)
    drain_task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await drain_task
    finally:
        stderr_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await stderr_task


@pytest.mark.asyncio
async def test_pre_initialize_jsonrpc_error_does_not_leak_secret_from_initialize_reply(
    tmp_path: Path,
) -> None:
    """An ACP initialize JSON-RPC error reply classifies internally without leaking its text."""
    import json as _json
    import sys as _sys

    from omnigent.inner.acp_resume import ResumeTarget, start_and_resume_session
    from omnigent.runner.app import _response_failed_payload
    from omnigent.server.routes._sessions.helpers import _error_item_from_sse

    secret = "syntheticInitErrorSecret9999"
    script = tmp_path / "init_error_agent.py"
    script.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if msg.get('method') == 'initialize':\n"
        "        reply = {\n"
        "            'jsonrpc': '2.0',\n"
        "            'id': msg['id'],\n"
        "            'error': {\n"
        "                'code': -32000,\n"
        f"                'message': 'Workspace token expired; Bearer {secret}',\n"
        "            },\n"
        "        }\n"
        "        sys.stdout.write(json.dumps(reply) + '\\n')\n"
        "        sys.stdout.flush()\n"
        "        break\n"
    )
    cmd = f"{_sys.executable} {script}"

    conv_id = "conv_pre_init_rpc_error_secret"
    journal = _make_journal(tmp_path, conv_id)
    journal.begin_native_epoch("ep-1")
    journal.bind_native_session("ep-1", "orig-sid-init-err")

    adapter, created = _make_adapter(tmp_path, cmd, conv_id, journal, resume_backoff=(0.01,))
    direct_exec = adapter._executor_factory()
    try:
        with pytest.raises(AcpExtensionError) as direct_exc:
            await start_and_resume_session(
                direct_exec,
                ResumeTarget(session_id="orig-sid-init-err"),
                max_attempts=3,
                backoff_seconds=(0.01,),
            )
        assert direct_exc.value.code == "acp_extension_session_lost"
        assert direct_exc.value.remediation is None
        assert secret not in str(direct_exc.value)
        assert direct_exc.value.diagnostics is not None
        assert direct_exc.value.diagnostics["phase"] == "pre_initialize"
        assert direct_exc.value.diagnostics["reason_category"] == "auth_expired"
        assert direct_exc.value.diagnostics["attempts"] == 1
        assert secret not in _json.dumps(direct_exc.value.diagnostics)

        with pytest.raises(InnerExecutorError) as err_info:
            await adapter.run_turn(_make_turn_request("resume turn"), _make_ctx(conv_id, "resp_2"))
        err = err_info.value
        assert err.code == "acp_extension_session_lost"
        assert err.remediation is None
        assert err.diagnostics is not None
        assert err.diagnostics["phase"] == "pre_initialize"
        assert err.diagnostics["reason_category"] == "auth_expired"

        detail = adapter._build_error_detail(err)
        detail_dict = detail.model_dump()
        failed_event = _response_failed_payload(detail_dict, source="harness")
        item = _error_item_from_sse(failed_event, response_id="resp_2")
        assert item is not None
        assert item.data.diagnostics == err.diagnostics

        for surface in (
            str(direct_exc.value),
            str(err),
            _json.dumps(detail_dict),
            _json.dumps(failed_event),
            _json.dumps(item.data.model_dump()),
        ):
            assert secret not in surface
    finally:
        await direct_exec.close()
        for ex in created:
            await ex.close()
