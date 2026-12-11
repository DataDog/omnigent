"""Unit tests for opted ACP extension idle exemption (OMNIGENT_ACP_EXTENSION_IDLE_TIMEOUT_S)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from omnigent.inner.acp_standard_subagents import (
    ACTION_FEATURES,
    REPORT_FEATURES,
    acp_standard_report_source_id,
)
from omnigent.runner import app as runner_app_module
from omnigent.runner import create_runner_app
from omnigent.runner._entry import _run_inactivity_monitor
from omnigent.runner.acp_extension_idle import (
    ACP_EXTENSION_IDLE_TIMEOUT_ENV,
    ACP_EXTENSION_RELAY_ACTIVITY_ID,
    DEFAULT_ACP_EXTENSION_IDLE_TIMEOUT_S,
    AcpExtensionIdleLeaseManager,
    resolve_acp_extension_idle_timeout_s,
)
from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber
from omnigent.runtime.harnesses.process_manager import (
    HarnessProcessManager,
    _SubprocessEntry,
)
from tests.runner.conftest import _runner_client
from tests.runner.helpers import NullServerClient
from tests.runtime.harnesses.test_process_manager import (
    _FakeEndpoint,
    _FakeReapProc,
    _SlowCloseClient,
)

_GENERATION = "gen-idle-test"
_JOURNAL_ID = "b" * 32
_SERVER_ID = "server-idle-test"
_CONTEXT = "ctx-idle-test"
_EPOCH = "epoch-live-1"
_ROOT_NATIVE = "native-root-1"


@pytest.fixture(autouse=True)
def _isolate_runner_session_histories() -> Any:
    """Prevent test sessions from leaking in module-level ``_session_histories_ref``."""
    before = set(runner_app_module._session_histories_ref)
    try:
        yield
    finally:
        for sid in set(runner_app_module._session_histories_ref) - before:
            runner_app_module._session_histories_ref.pop(sid, None)


def _make_root_observation_record(
    *,
    session_id: str,
    sequence: int,
    observation: dict[str, Any],
    native_epoch: str = _EPOCH,
) -> dict[str, Any]:
    return {
        "sequence": sequence,
        "journal_id": _JOURNAL_ID,
        "epoch_ordinal": 1,
        "native_epoch": native_epoch,
        "ingress_sequence": sequence,
        "source_id": acp_standard_report_source_id(_SERVER_ID, session_id, native_epoch, sequence),
        "kind": "observation.patch",
        "data": {
            "server_identity": _SERVER_ID,
            "root_conversation_id": session_id,
            "context_generation": _CONTEXT,
            "root_native_session_id": _ROOT_NATIVE,
            "target_session_id": _ROOT_NATIVE,
            "parent_session_id": None,
            "operation": {
                "observation": observation,
            },
        },
    }


class _ReportDouble:
    """Minimal report harness + server HTTP double for subscriber tests."""

    def __init__(self, *, native_epoch: str | None = _EPOCH) -> None:
        self.native_epoch = native_epoch
        self.records: list[dict[str, Any]] = []
        self.acknowledged = 0
        self.source_status: dict[str, Any] = {"state": "active", "prompt_started": True}
        self.relay_activity_count: int = 0
        self.capabilities_response: httpx.Response | None = None
        self.capabilities_error: Exception | None = None

    def capabilities(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "protocol": "acp-session-reports",
            "version": 3,
            "features": sorted(REPORT_FEATURES | ACTION_FEATURES),
            "subscriber_generation": _GENERATION,
            "journal_id": _JOURNAL_ID,
            "acknowledged_sequence": self.acknowledged,
            "highest_sequence": len(self.records),
            "native_epoch": self.native_epoch,
            "epoch_ordinal": 1 if self.native_epoch is not None else None,
            "source_status": self.source_status,
        }
        if self.relay_activity_count > 0:
            payload["relay_activity_count"] = self.relay_activity_count
        return payload

    async def harness_handler(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/reports/capabilities"):
            if self.capabilities_error is not None:
                raise self.capabilities_error
            if self.capabilities_response is not None:
                return self.capabilities_response
            return httpx.Response(200, json=self.capabilities())
        if request.method == "GET" and request.url.path.endswith("/reports"):
            after = int(request.url.params["after"])
            recs = [r for r in self.records if r["sequence"] > after]
            if not recs and int(request.url.params.get("wait_ms", "0")) > 0:
                await asyncio.sleep(0.01)
            return httpx.Response(
                200, json={**self.capabilities(), "records": recs, "more": False}
            )
        if request.method == "POST" and request.url.path.endswith("/reports/ack"):
            payload = json.loads(request.content)
            self.acknowledged = max(self.acknowledged, int(payload["through_sequence"]))
            return httpx.Response(200, json={"acknowledged_sequence": self.acknowledged})
        return httpx.Response(404)

    async def server_handler(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if payload.get("type") in {
            "external_acp_report_owner_admit",
            "external_acp_report_epoch_activate",
        }:
            return httpx.Response(200, json={"accepted": True})
        return httpx.Response(200, json={"durable": True})


def _null_server() -> httpx.AsyncClient:
    return cast(httpx.AsyncClient, NullServerClient())


def _make_live_entry() -> tuple[_SubprocessEntry, _FakeReapProc]:
    proc = _FakeReapProc()
    entry = _SubprocessEntry(proc, _SlowCloseClient(0.0), _FakeEndpoint(), "acp")  # type: ignore[arg-type]
    entry.last_used_at = time.monotonic()
    return entry, proc


def test_resolve_acp_extension_idle_timeout_defaults_when_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ACP_EXTENSION_IDLE_TIMEOUT_ENV, raising=False)
    assert resolve_acp_extension_idle_timeout_s() == float(DEFAULT_ACP_EXTENSION_IDLE_TIMEOUT_S)
    assert resolve_acp_extension_idle_timeout_s() == 86400.0


def test_resolve_acp_extension_idle_timeout_reads_valid_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ACP_EXTENSION_IDLE_TIMEOUT_ENV, "3600")
    assert resolve_acp_extension_idle_timeout_s() == 3600.0
    monkeypatch.setenv(ACP_EXTENSION_IDLE_TIMEOUT_ENV, "12.5")
    assert resolve_acp_extension_idle_timeout_s() == 12.5
    monkeypatch.setenv(ACP_EXTENSION_IDLE_TIMEOUT_ENV, "0")
    assert resolve_acp_extension_idle_timeout_s() == 0.0


@pytest.mark.parametrize("bad", ["abc", "-1", "-0.5", "nan", "inf", "-inf", "", "   "])
def test_resolve_acp_extension_idle_timeout_invalid_falls_back(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    monkeypatch.setenv(ACP_EXTENSION_IDLE_TIMEOUT_ENV, bad)
    assert resolve_acp_extension_idle_timeout_s() == float(DEFAULT_ACP_EXTENSION_IDLE_TIMEOUT_S)


@pytest.mark.asyncio
async def test_opted_session_keeps_runner_and_harness_alive_past_idle_until_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An opted ACP session holds acp-extension-relay past normal idle and releases at cap."""
    monkeypatch.setenv(ACP_EXTENSION_IDLE_TIMEOUT_ENV, "0.28")
    pm = HarnessProcessManager(idle_timeout_s=0.06, reaper_interval_s=0.02, tmp_parent=tmp_path)
    session_id = "conv_opted_cap"
    entry, proc = _make_live_entry()
    pm._entries[session_id] = entry
    app = create_runner_app(server_client=_null_server(), process_manager=pm)
    idle_mgr: AcpExtensionIdleLeaseManager = app.state.acp_extension_idle
    assert idle_mgr.timeout_s == pytest.approx(0.28)

    loop = asyncio.get_running_loop()
    shutdowns: list[float] = []
    assert await idle_mgr.on_negotiated(session_id) is True
    assert ACP_EXTENSION_RELAY_ACTIVITY_ID in pm._background_activities[session_id]
    assert app.state.has_active_work() is True
    assert app.state.has_sandbox_work() is True

    # Age entry past process_manager idle timeout (0.06s) to prove reaper respects the lease.
    entry.last_used_at = time.monotonic() - 10.0
    reaper_task = asyncio.create_task(pm._idle_reaper_loop())
    monitor_task = asyncio.create_task(
        _run_inactivity_monitor(
            idle_timeout_s=0.05,
            get_last_activity=lambda: loop.time() - 10.0,
            has_active_work=app.state.has_active_work,
            request_shutdown=lambda: shutdowns.append(time.monotonic()),
            poll_interval_s=0.02,
        )
    )
    try:
        # Well past both runner (0.05s) and harness (0.06s) idle timeouts, but before cap (0.28s).
        # custom-lint: disable-next=sleep-then-assert -- verify runner stays alive past idle window
        await asyncio.sleep(0.14)
        assert shutdowns == [], "runner must stay alive while opted session lease is held"
        assert not proc.killed, "process manager must not reap opted harness early"
        assert pm.has_active_background_activity(session_id) is True

        # Once the cap (0.28s) elapses with no turn/relay activity, lease clears and both fire.
        await asyncio.wait_for(monitor_task, timeout=2.0)
        assert len(shutdowns) == 1
        assert pm.has_active_background_activity(session_id) is False
        assert app.state.has_active_work() is False

        deadline = time.monotonic() + 1.5
        while not proc.killed:
            assert time.monotonic() < deadline, "process manager did not reap harness after cap"
            await asyncio.sleep(0.02)
    finally:
        monitor_task.cancel()
        reaper_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await monitor_task
        with contextlib.suppress(asyncio.CancelledError):
            await reaper_task
        await idle_mgr.shutdown()


@pytest.mark.asyncio
async def test_turn_and_relay_activity_extend_cap_without_cutting_off_active_sessions(
    tmp_path: Path,
) -> None:
    """Turns and relay patches refresh the cap deadline; active turns never expire."""
    pm = HarnessProcessManager(idle_timeout_s=10.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    session_id = "conv_opted_refresh"
    pm._entries[session_id] = _make_live_entry()[0]
    turn_active = False
    now = 1000.0
    sleep_gate = asyncio.Event()
    sleep_started = asyncio.Event()

    async def _fake_sleep(_seconds: float) -> None:
        sleep_started.set()
        await sleep_gate.wait()
        sleep_gate.clear()

    async def _advance(delta_s: float) -> None:
        nonlocal now
        await sleep_started.wait()
        now += delta_s
        sleep_started.clear()
        sleep_gate.set()
        await asyncio.sleep(0)

    idle_mgr = AcpExtensionIdleLeaseManager(
        process_manager=pm,
        is_turn_active=lambda sid: turn_active and sid == session_id,
        timeout_s=86400.0,
        clock=lambda: now,
        sleep=_fake_sleep,
        active_turn_poll_s=5.0,
    )
    try:
        assert await idle_mgr.on_negotiated(session_id) is True
        await sleep_started.wait()

        # Relay activity at 20 h pushes the 24 h expiry out past t=24 h.
        now += 20 * 3600.0
        await idle_mgr.on_report_event(session_id, "relay")
        await _advance(10 * 3600.0)  # t=30 h (only 10 h since relay)
        assert idle_mgr.is_holding(session_id) is True
        assert pm.has_active_background_activity(session_id) is True

        # An active turn prevents cap expiry even past 24 h since the last relay.
        turn_active = True
        await _advance(20 * 3600.0)  # t=50 h (30 h since relay, turn still active)
        assert idle_mgr.is_holding(session_id) is True

        # Completing the turn refreshes activity so a full fresh 24 h window begins.
        idle_mgr.note_activity(session_id)
        turn_active = False
        await _advance(23 * 3600.0)  # t=73 h (23 h since turn ended)
        assert idle_mgr.is_holding(session_id) is True

        # After 24 h of true inactivity, the cap expires and clears the lease.
        await _advance(2 * 3600.0)  # t=75 h (25 h since turn ended)
        await asyncio.sleep(0)
        assert pm.has_active_background_activity(session_id) is False
        assert idle_mgr.is_holding(session_id) is False
    finally:
        sleep_gate.set()
        await idle_mgr.shutdown()


@pytest.mark.asyncio
async def test_session_end_releases_extension_idle_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DELETE /v1/sessions/{id} releases the acp-extension-relay lease and lets runner exit."""
    monkeypatch.setenv(ACP_EXTENSION_IDLE_TIMEOUT_ENV, "3600")
    pm = HarnessProcessManager(idle_timeout_s=60.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    session_id = "conv_opted_delete"
    pm._entries[session_id] = _make_live_entry()[0]
    app = create_runner_app(server_client=_null_server(), process_manager=pm)
    idle_mgr: AcpExtensionIdleLeaseManager = app.state.acp_extension_idle
    try:
        assert await idle_mgr.on_negotiated(session_id) is True
        assert app.state.has_active_work() is True

        async with _runner_client(app) as client:
            resp = await client.delete(f"/v1/sessions/{session_id}")
            assert resp.status_code == 200

        assert idle_mgr.is_holding(session_id) is False
        assert pm.has_active_background_activity(session_id) is False
        assert app.state.has_active_work() is False
    finally:
        await idle_mgr.shutdown()


@pytest.mark.asyncio
async def test_harness_exit_releases_extension_idle_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exited harness immediately stops exempting the runner from idle shutdown."""
    monkeypatch.setenv(ACP_EXTENSION_IDLE_TIMEOUT_ENV, "3600")
    pm = HarnessProcessManager(idle_timeout_s=60.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    session_id = "conv_opted_exit"
    entry, proc = _make_live_entry()
    pm._entries[session_id] = entry
    app = create_runner_app(server_client=_null_server(), process_manager=pm)
    idle_mgr: AcpExtensionIdleLeaseManager = app.state.acp_extension_idle
    loop = asyncio.get_running_loop()
    shutdowns: list[str] = []
    monitor_task = asyncio.create_task(
        _run_inactivity_monitor(
            idle_timeout_s=0.04,
            get_last_activity=lambda: loop.time() - 10.0,
            has_active_work=app.state.has_active_work,
            request_shutdown=lambda: shutdowns.append("shutdown"),
            poll_interval_s=0.02,
        )
    )
    try:
        assert await idle_mgr.on_negotiated(session_id) is True
        # custom-lint: disable-next=sleep-then-assert -- verify runner stays alive past idle window
        await asyncio.sleep(0.08)
        assert shutdowns == []

        # Simulate harness subprocess crash/exit.
        proc.returncode = 1
        assert pm.has_active_background_activity(session_id) is False
        assert pm.has_any_active_background_activity() is False
        assert app.state.has_active_work() is False

        await asyncio.wait_for(monitor_task, timeout=1.5)
        assert shutdowns == ["shutdown"]
    finally:
        monitor_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await monitor_task
        await idle_mgr.shutdown()


@pytest.mark.asyncio
async def test_zero_cap_disables_idle_exemption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMNIGENT_ACP_EXTENSION_IDLE_TIMEOUT_S=0 disables the idle exemption."""
    monkeypatch.setenv(ACP_EXTENSION_IDLE_TIMEOUT_ENV, "0")
    pm = HarnessProcessManager(idle_timeout_s=60.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    session_id = "conv_opted_zero"
    pm._entries[session_id] = _make_live_entry()[0]
    app = create_runner_app(server_client=_null_server(), process_manager=pm)
    idle_mgr: AcpExtensionIdleLeaseManager = app.state.acp_extension_idle
    try:
        assert await idle_mgr.on_negotiated(session_id) is False
        assert pm.has_active_background_activity(session_id) is False
        assert app.state.has_active_work() is False
    finally:
        await idle_mgr.shutdown()


@pytest.mark.asyncio
async def test_report_subscriber_drives_negotiated_relay_and_release_only_for_live_opted_sessions(
    tmp_path: Path,
) -> None:
    """Subscriber arms on negotiation, refreshes on relay, and ignores non-opted sessions."""
    pm = HarnessProcessManager(idle_timeout_s=60.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    opted_id = "conv_sub_opted"
    plain_id = "conv_sub_plain"
    dead_epoch_id = "conv_sub_dead_epoch"
    pm._entries[opted_id] = _make_live_entry()[0]
    pm._entries[plain_id] = _make_live_entry()[0]
    pm._entries[dead_epoch_id] = _make_live_entry()[0]

    events_seen: list[tuple[str, str]] = []
    idle_mgr = AcpExtensionIdleLeaseManager(
        process_manager=pm,
        is_turn_active=lambda _sid: False,
        timeout_s=60.0,
    )

    async def _recording_callback(sid: str, event: str) -> None:
        events_seen.append((sid, event))
        await idle_mgr.on_report_event(sid, event)

    async def _noop_activity(_sid: str, _running: bool) -> None:
        pass

    async def _noop_lease(_sid: str, _child: str, _running: bool) -> None:
        pass

    async def _noop_lookup(_sid: str) -> dict[str, dict[str, Any]]:
        return {}

    async def _noop_recover(_sid: str, _child: str, _epoch: str) -> None:
        pass

    opted_double = _ReportDouble(native_epoch=_EPOCH)
    opted_double.records.append(
        _make_root_observation_record(
            session_id=opted_id,
            sequence=1,
            observation={
                "extension_negotiation": {
                    "com.example/demo": {"offered": [1], "acked": 1, "features": []},
                }
            },
        )
    )
    opted_double.records.append(
        _make_root_observation_record(
            session_id=opted_id,
            sequence=2,
            observation={
                "extensions": {
                    "com.example/demo/state": {"seq": 1, "value": {"step": "ready"}},
                }
            },
        )
    )

    plain_double = _ReportDouble(native_epoch=_EPOCH)
    plain_double.records.append(
        _make_root_observation_record(
            session_id=plain_id,
            sequence=1,
            observation={"state": {"present": True, "value": "idle"}},
        )
    )

    # Replacement harness after crash has native_epoch=None while replaying old journal history.
    dead_epoch_double = _ReportDouble(native_epoch=None)
    dead_epoch_double.records.append(
        _make_root_observation_record(
            session_id=dead_epoch_id,
            sequence=1,
            native_epoch="old-crashed-epoch",
            observation={
                "extension_negotiation": {
                    "com.example/demo": {"offered": [1], "acked": 1, "features": []},
                }
            },
        )
    )

    def _build_sub(sid: str, double: _ReportDouble) -> AcpSessionReportSubscriber:
        return AcpSessionReportSubscriber(
            parent_id=sid,
            harness_client=httpx.AsyncClient(
                base_url="http://harness", transport=httpx.MockTransport(double.harness_handler)
            ),
            server_client=httpx.AsyncClient(
                base_url="http://server", transport=httpx.MockTransport(double.server_handler)
            ),
            generation=_GENERATION,
            connection_admission_id="adm-1",
            runtime_incarnation=1,
            activity_callback=_noop_activity,
            lease_callback=_noop_lease,
            note_activity=pm.note_activity,
            lookup_children=_noop_lookup,
            recover_open_child=_noop_recover,
            extension_activity_callback=_recording_callback,
        )

    opted_sub = _build_sub(opted_id, opted_double)
    plain_sub = _build_sub(plain_id, plain_double)
    dead_sub = _build_sub(dead_epoch_id, dead_epoch_double)
    try:
        await opted_sub.start()
        await plain_sub.start()
        await dead_sub.start()

        assert (opted_id, "negotiated") in events_seen
        assert (opted_id, "relay") in events_seen
        assert pm.has_active_background_activity(opted_id) is True
        assert idle_mgr.is_holding(opted_id) is True

        # Non-opted session and replacement harness with dead historical epoch never hold leases.
        assert pm.has_active_background_activity(plain_id) is False
        assert idle_mgr.is_holding(plain_id) is False
        assert pm.has_active_background_activity(dead_epoch_id) is False
        assert idle_mgr.is_holding(dead_epoch_id) is False

        # Stopping the subscriber (e.g. on harness exit or teardown) releases the lease.
        await opted_sub.stop(settle=False)
        assert (opted_id, "release") in events_seen
        assert pm.has_active_background_activity(opted_id) is False
        assert idle_mgr.is_holding(opted_id) is False
    finally:
        await opted_sub.stop(settle=False)
        await plain_sub.stop(settle=False)
        await dead_sub.stop(settle=False)
        await idle_mgr.shutdown()


@pytest.mark.asyncio
async def test_non_opted_session_keeps_unchanged_idle_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without root extension negotiation, runner and harness idle shutdown remain unchanged."""
    monkeypatch.setenv(ACP_EXTENSION_IDLE_TIMEOUT_ENV, "86400")
    pm = HarnessProcessManager(idle_timeout_s=0.06, reaper_interval_s=0.02, tmp_parent=tmp_path)
    session_id = "conv_plain_idle"
    entry, proc = _make_live_entry()
    entry.last_used_at = time.monotonic() - 10.0
    pm._entries[session_id] = entry
    app = create_runner_app(server_client=_null_server(), process_manager=pm)

    loop = asyncio.get_running_loop()
    shutdowns: list[str] = []
    reaper_task = asyncio.create_task(pm._idle_reaper_loop())
    try:
        assert app.state.has_active_work() is False
        await asyncio.wait_for(
            _run_inactivity_monitor(
                idle_timeout_s=0.04,
                get_last_activity=lambda: loop.time() - 10.0,
                has_active_work=app.state.has_active_work,
                request_shutdown=lambda: shutdowns.append("shutdown"),
                poll_interval_s=0.02,
            ),
            timeout=1.5,
        )
        assert shutdowns == ["shutdown"]
        deadline = time.monotonic() + 1.5
        while not proc.killed:
            assert time.monotonic() < deadline
            await asyncio.sleep(0.02)
    finally:
        reaper_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await reaper_task
        await app.state.acp_extension_idle.shutdown()


@pytest.mark.asyncio
async def test_extension_lease_coexists_with_subagent_child_leases(tmp_path: Path) -> None:
    """Expiring acp-extension-relay leaves other background child leases untouched."""
    pm = HarnessProcessManager(idle_timeout_s=10.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    session_id = "conv_coexist"
    pm._entries[session_id] = _make_live_entry()[0]
    idle_mgr = AcpExtensionIdleLeaseManager(
        process_manager=pm,
        is_turn_active=lambda _sid: False,
        timeout_s=0.10,
    )
    try:
        assert await pm.register_background_activity(session_id, "child-a") is True
        assert await idle_mgr.on_negotiated(session_id) is True
        assert pm._background_activities[session_id] == {
            "child-a",
            ACP_EXTENSION_RELAY_ACTIVITY_ID,
        }

        deadline = time.monotonic() + 1.0
        while ACP_EXTENSION_RELAY_ACTIVITY_ID in pm._background_activities.get(session_id, set()):
            assert time.monotonic() < deadline
            await asyncio.sleep(0.02)

        assert pm._background_activities[session_id] == {"child-a"}
        assert pm.has_active_background_activity(session_id) is True
    finally:
        await idle_mgr.shutdown()


@pytest.mark.asyncio
async def test_confirmed_native_session_retirement_releases_lease_promptly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """404 unsupported releases the lease on executor retirement; transient errors do not."""
    monkeypatch.setenv(ACP_EXTENSION_IDLE_TIMEOUT_ENV, "86400")
    pm = HarnessProcessManager(idle_timeout_s=10.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    session_id = "conv_retired"
    pm._entries[session_id] = _make_live_entry()[0]
    app = create_runner_app(server_client=_null_server(), process_manager=pm)
    idle_mgr: AcpExtensionIdleLeaseManager = app.state.acp_extension_idle

    double = _ReportDouble()
    double.records.append(
        _make_root_observation_record(
            session_id=session_id,
            sequence=1,
            observation={"extension_negotiation": {"com.example/demo": {"version": 1}}},
        )
    )

    async def _noop_activity(_pid: str, _active: bool) -> None:
        return None

    async def _noop_lease(_pid: str, _child: str, _active: bool) -> None:
        return None

    async def _noop_lookup(_pid: str) -> dict[str, dict[str, Any]]:
        return {}

    async def _noop_recover(_pid: str, _child: str, _target: str) -> None:
        return None

    sub = AcpSessionReportSubscriber(
        parent_id=session_id,
        harness_client=httpx.AsyncClient(
            base_url="http://harness", transport=httpx.MockTransport(double.harness_handler)
        ),
        server_client=httpx.AsyncClient(
            base_url="http://server", transport=httpx.MockTransport(double.server_handler)
        ),
        generation=_GENERATION,
        connection_admission_id="adm-1",
        runtime_incarnation=1,
        activity_callback=_noop_activity,
        lease_callback=_noop_lease,
        note_activity=pm.note_activity,
        lookup_children=_noop_lookup,
        recover_open_child=_noop_recover,
        extension_activity_callback=idle_mgr.on_report_event,
    )
    try:
        await sub.start()
        assert app.state.has_active_work() is True
        assert idle_mgr.is_holding(session_id) is True

        # Transient capability errors (503, transport error, null epoch) keep the lease.
        double.capabilities_response = httpx.Response(503, json={"detail": "transient"})
        with pytest.raises(httpx.HTTPStatusError):
            await sub._get_capabilities()
        assert idle_mgr.is_holding(session_id) is True

        double.capabilities_response = None
        double.capabilities_error = httpx.ConnectError("transient network drop")
        with pytest.raises(httpx.ConnectError):
            await sub._get_capabilities()
        assert idle_mgr.is_holding(session_id) is True

        double.capabilities_error = None
        double.native_epoch = None
        await sub._get_capabilities()
        assert idle_mgr.is_holding(session_id) is True

        # Confirmed executor retirement (Session not found -> _abandon_executor -> 404 unsupported)
        # releases the lease immediately so the runner exits at its normal idle timeout.
        double.capabilities_response = httpx.Response(
            404,
            json={"error": "unsupported", "detail": "Session reports are not enabled."},
        )
        with pytest.raises(httpx.HTTPStatusError):
            await sub._get_capabilities()
        assert idle_mgr.is_holding(session_id) is False
        assert pm.has_active_background_activity(session_id) is False
        assert app.state.has_active_work() is False

        loop = asyncio.get_running_loop()
        shutdowns: list[str] = []
        await asyncio.wait_for(
            _run_inactivity_monitor(
                idle_timeout_s=0.04,
                get_last_activity=lambda: loop.time() - 10.0,
                has_active_work=app.state.has_active_work,
                request_shutdown=lambda: shutdowns.append("shutdown"),
                poll_interval_s=0.02,
            ),
            timeout=1.5,
        )
        assert shutdowns == ["shutdown"]
    finally:
        await sub.stop(settle=False)
        await idle_mgr.shutdown()


@pytest.mark.asyncio
async def test_concurrent_activity_during_expiry_clear_preserves_lease(
    tmp_path: Path,
) -> None:
    """Activity arriving while cap expiry awaits _registry_lock prevents dropping the lease."""
    pm = HarnessProcessManager(idle_timeout_s=10.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    session_id = "conv_concurrent_expiry"
    pm._entries[session_id] = _make_live_entry()[0]

    now = [100.0]
    wake_event = asyncio.Event()
    sleep_calls: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)
        wake_event.clear()
        await wake_event.wait()

    idle_mgr = AcpExtensionIdleLeaseManager(
        process_manager=pm,
        is_turn_active=lambda _sid: False,
        timeout_s=10.0,
        clock=lambda: now[0],
        sleep=_fake_sleep,
    )
    try:
        assert await idle_mgr.on_negotiated(session_id) is True
        while not sleep_calls:
            await asyncio.sleep(0)

        # Hold _registry_lock so cap expiry suspends inside clear_background_activity.
        async with pm._registry_lock:
            now[0] = 110.0
            wake_event.set()
            for _ in range(5):
                await asyncio.sleep(0)
            # Relay arrives concurrently while expiry waits for _registry_lock.
            await idle_mgr.on_report_event(session_id, "relay")

        # Let the watchdog observe can_clear() == False and re-enter sleep.
        while len(sleep_calls) < 2:
            await asyncio.sleep(0)

        assert pm.has_active_background_activity(session_id) is True
        assert idle_mgr.is_holding(session_id) is True
        assert sleep_calls[-1] == pytest.approx(10.0)

        # Once the fresh window elapses with no further activity, the lease expires.
        now[0] = 120.0
        wake_event.set()
        for _ in range(10):
            if not idle_mgr.is_holding(session_id):
                break
            await asyncio.sleep(0)
        assert idle_mgr.is_holding(session_id) is False
        assert pm.has_active_background_activity(session_id) is False
    finally:
        wake_event.set()
        await idle_mgr.shutdown()


@pytest.mark.asyncio
async def test_expired_lease_rearms_on_subsequent_relay_or_turn_while_harness_live(
    tmp_path: Path,
) -> None:
    """A live negotiated session re-arms on a later relay or turn; a dead/released one does not."""
    pm = HarnessProcessManager(idle_timeout_s=10.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    session_id = "conv_rearm"
    entry, proc = _make_live_entry()
    pm._entries[session_id] = entry

    now = [0.0]
    wake_event = asyncio.Event()
    sleep_calls: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)
        wake_event.clear()
        await wake_event.wait()

    idle_mgr = AcpExtensionIdleLeaseManager(
        process_manager=pm,
        is_turn_active=lambda _sid: False,
        timeout_s=10.0,
        clock=lambda: now[0],
        sleep=_fake_sleep,
    )
    try:
        assert await idle_mgr.on_negotiated(session_id) is True
        while len(sleep_calls) < 1:
            await asyncio.sleep(0)

        # 1. Cap expires while harness remains alive.
        now[0] = 10.0
        wake_event.set()
        for _ in range(10):
            if not idle_mgr.is_holding(session_id):
                break
            await asyncio.sleep(0)
        assert idle_mgr.is_holding(session_id) is False
        assert pm.has_active_background_activity(session_id) is False

        # 2. Later relay on the still-live session re-arms a fresh idle window.
        now[0] = 12.0
        await idle_mgr.on_report_event(session_id, "relay")
        assert idle_mgr.is_holding(session_id) is True
        assert pm.has_active_background_activity(session_id) is True
        while len(sleep_calls) < 2:
            await asyncio.sleep(0)
        assert sleep_calls[-1] == pytest.approx(10.0)

        # 3. Expire again, then re-arm via synchronous turn activity (note_activity).
        now[0] = 22.0
        wake_event.set()
        for _ in range(10):
            if not idle_mgr.is_holding(session_id):
                break
            await asyncio.sleep(0)
        assert idle_mgr.is_holding(session_id) is False

        now[0] = 24.0
        idle_mgr.note_activity(session_id)
        for _ in range(10):
            if idle_mgr.is_holding(session_id):
                break
            await asyncio.sleep(0)
        assert idle_mgr.is_holding(session_id) is True
        assert pm.has_active_background_activity(session_id) is True

        # 4. Once the harness process exits, activity cannot re-arm a lease.
        now[0] = 34.0
        wake_event.set()
        for _ in range(10):
            if not idle_mgr.is_holding(session_id):
                break
            await asyncio.sleep(0)
        proc.returncode = 0
        now[0] = 35.0
        await idle_mgr.on_report_event(session_id, "relay")
        assert idle_mgr.is_holding(session_id) is False
        assert pm.has_active_background_activity(session_id) is False
    finally:
        wake_event.set()
        await idle_mgr.shutdown()


@pytest.mark.asyncio
async def test_accepted_relay_retry_refreshes_idle_deadline_between_turns(
    tmp_path: Path,
) -> None:
    """Accepted duplicate/older seq relay acks increment activity_count and refresh the cap."""
    from omnigent.inner.acp_extension_relay import (
        AgentRequestRouter,
        ExtensionRelay,
        router_relay_activity_count,
    )
    from omnigent.inner.acp_negotiation import NamespaceGrant

    sent: list[dict[str, Any]] = []
    appended: list[dict[str, Any]] = []
    activity_notes: list[int] = []

    class _FakePort:
        root_session_id = _ROOT_NATIVE

        def report_identity_ready(self) -> bool:
            return True

        def extension_relay_ready(self) -> bool:
            return True

        async def send_raw(self, payload: dict[str, Any]) -> None:
            sent.append(payload)

        async def reply_error(
            self, req_id: Any, code: int, message: str, data: Any = None
        ) -> None:
            raise AssertionError(f"unexpected error reply: {code} {message} {data}")

        async def append_root_observation(
            self, observation: dict[str, Any], *, latch_on_failure: bool = True
        ) -> None:
            appended.append(observation)

        def fail_report_delivery(self, exc: BaseException) -> None:
            raise exc

        def note_agent_activity(self) -> None:
            activity_notes.append(1)

    relay = ExtensionRelay(
        port=cast(Any, _FakePort()),
        grants=(NamespaceGrant(namespace="com.example/demo", majors=(1,)),),
    )
    router = AgentRequestRouter(relay=relay)
    assert router_relay_activity_count(router) == 0

    # Initial seq=2 writes a journal observation and increments activity_count.
    await relay.handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "_com.example/demo/state",
            "params": {"sessionId": _ROOT_NATIVE, "seq": 2, "state": {"n": 1}},
        }
    )
    assert len(appended) == 1
    assert router_relay_activity_count(router) == 1

    # Duplicate (seq=2) and older (seq=1) retries emit no journal patch, but still count.
    await relay.handle(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "_com.example/demo/state",
            "params": {"sessionId": _ROOT_NATIVE, "seq": 2, "state": {"n": 1}},
        }
    )
    await relay.handle(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "_com.example/demo/state",
            "params": {"sessionId": _ROOT_NATIVE, "seq": 1, "state": {"n": 0}},
        }
    )
    assert len(appended) == 1
    assert router_relay_activity_count(router) == 3
    assert [msg["result"]["persistedSeq"] for msg in sent] == [2, 2, 2]

    # Subscriber propagates relay_activity_count on empty /reports pages to refresh the cap.
    pm = HarnessProcessManager(idle_timeout_s=10.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    session_id = "conv_relay_retry"
    pm._entries[session_id] = _make_live_entry()[0]
    now = [0.0]
    wake_event = asyncio.Event()
    sleep_calls: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)
        wake_event.clear()
        await wake_event.wait()

    idle_mgr = AcpExtensionIdleLeaseManager(
        process_manager=pm,
        is_turn_active=lambda _sid: False,
        timeout_s=10.0,
        clock=lambda: now[0],
        sleep=_fake_sleep,
    )
    double = _ReportDouble()
    double.records.append(
        _make_root_observation_record(
            session_id=session_id,
            sequence=1,
            observation={"extension_negotiation": {"com.example/demo": {"version": 1}}},
        )
    )
    double.relay_activity_count = 1

    async def _noop_activity(_pid: str, _active: bool) -> None:
        return None

    async def _noop_lease(_pid: str, _child: str, _active: bool) -> None:
        return None

    async def _noop_lookup(_pid: str) -> dict[str, dict[str, Any]]:
        return {}

    async def _noop_recover(_pid: str, _child: str, _target: str) -> None:
        return None

    sub = AcpSessionReportSubscriber(
        parent_id=session_id,
        harness_client=httpx.AsyncClient(
            base_url="http://harness", transport=httpx.MockTransport(double.harness_handler)
        ),
        server_client=httpx.AsyncClient(
            base_url="http://server", transport=httpx.MockTransport(double.server_handler)
        ),
        generation=_GENERATION,
        connection_admission_id="adm-1",
        runtime_incarnation=1,
        activity_callback=_noop_activity,
        lease_callback=_noop_lease,
        note_activity=pm.note_activity,
        lookup_children=_noop_lookup,
        recover_open_child=_noop_recover,
        extension_activity_callback=idle_mgr.on_report_event,
    )
    try:
        await sub.start()
        while len(sleep_calls) < 1:
            await asyncio.sleep(0)

        # At t=7s, an accepted relay retry occurs between turns with no new journal records.
        now[0] = 7.0
        double.relay_activity_count = 2
        await sub._read_available_reports(wait_ms=0)

        # At t=10s (original cap), the watchdog wakes and sees 7s remaining until t=17s.
        now[0] = 10.0
        wake_event.set()
        while len(sleep_calls) < 2:
            await asyncio.sleep(0)
        assert sleep_calls[-1] == pytest.approx(7.0)
        assert idle_mgr.is_holding(session_id) is True
    finally:
        wake_event.set()
        await sub.stop(settle=False)
        await idle_mgr.shutdown()


@pytest.mark.asyncio
async def test_real_harness_report_routes_wake_immediately_across_capabilities_to_reports_gap(
    tmp_path: Path,
) -> None:
    """Real report routes wake immediately on a gap relay retry or executor retirement."""
    from types import SimpleNamespace

    from omnigent.inner.acp_extension_relay import AgentRequestRouter, ExtensionRelay
    from omnigent.inner.acp_negotiation import NamespaceGrant
    from omnigent.inner.executor import SessionReport, SessionReportStatus
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    session_id = "conv_gap_routes"
    sent: list[dict[str, Any]] = []

    class _FakePort:
        root_session_id = _ROOT_NATIVE

        def report_identity_ready(self) -> bool:
            return True

        def extension_relay_ready(self) -> bool:
            return True

        async def send_raw(self, payload: dict[str, Any]) -> None:
            sent.append(payload)

        async def reply_error(
            self, req_id: Any, code: int, message: str, data: Any = None
        ) -> None:
            raise AssertionError(f"unexpected error reply: {code} {message} {data}")

        async def append_root_observation(
            self, observation: dict[str, Any], *, latch_on_failure: bool = True
        ) -> None:
            del observation, latch_on_failure

        def fail_report_delivery(self, exc: BaseException) -> None:
            raise exc

        def note_agent_activity(self) -> None:
            return None

    relay = ExtensionRelay(
        port=cast(Any, _FakePort()),
        grants=(NamespaceGrant(namespace="com.example/demo", majors=(1,)),),
    )
    router = AgentRequestRouter(relay=relay)

    class _StubExecutor:
        def __init__(self) -> None:
            self._native_epoch = _EPOCH
            self._agent_request_router = router
            self._config = SimpleNamespace(acp_extensions=("com.example/demo",))

        def supports_session_reports(self) -> bool:
            return True

        def session_report_status(self) -> SessionReportStatus:
            return SessionReportStatus(state="active", prompt_started=True)

        def enable_standard_subagents(self) -> None:
            return None

        def bind_session_action_origin(self, _token: str | None) -> None:
            return None

        def set_session_report_sink(self, _sink: Any) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    executor = _StubExecutor()
    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, executor),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity=_SERVER_ID,
        session_report_subscriber_generation=_GENERATION,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch(_EPOCH)
    journal.bind_native_session(_EPOCH, _ROOT_NATIVE)

    try:
        # Initial relay establishes activity_count == 1 without writing journal records.
        await relay.handle(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "_com.example/demo/state",
                "params": {"sessionId": _ROOT_NATIVE, "seq": 2, "state": {"n": 1}},
            }
        )

        async with httpx.AsyncClient(
            base_url="http://harness",
            transport=httpx.ASGITransport(app=harness_app),
            headers={"Authorization": "Bearer test-token"},
        ) as client:
            # 1. Subscriber reads /reports/capabilities -> observes relay_activity_count == 1.
            caps_resp = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps_resp.status_code == 200
            assert caps_resp.json()["relay_activity_count"] == 1

            # 2. Duplicate relay arrives in the gap BEFORE /reports starts (no journal record).
            await relay.handle(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "_com.example/demo/state",
                    "params": {"sessionId": _ROOT_NATIVE, "seq": 2, "state": {"n": 1}},
                }
            )
            t0 = time.monotonic()
            reports_resp = await client.get(
                f"/v1/sessions/{session_id}/reports",
                params={
                    "after": 0,
                    "subscriber_generation": _GENERATION,
                    "limit": 100,
                    "wait_ms": 10_000,
                    "after_relay_activity": 1,
                },
            )
            elapsed = time.monotonic() - t0
            assert reports_resp.status_code == 200
            body = reports_resp.json()
            assert body["records"] == []
            assert body["relay_activity_count"] == 2
            assert elapsed < 1.0

            # 3. Steady-state idle still respects wait_ms when no new relay or retirement occurs.
            t_idle = time.monotonic()
            idle_resp = await client.get(
                f"/v1/sessions/{session_id}/reports",
                params={
                    "after": 0,
                    "subscriber_generation": _GENERATION,
                    "limit": 100,
                    "wait_ms": 200,
                    "after_relay_activity": 2,
                },
            )
            assert idle_resp.status_code == 200
            assert time.monotonic() - t_idle >= 0.15

            # 4. Executor retires in the gap AFTER /reports/capabilities and BEFORE /reports.
            caps_before_retire = await client.get(
                f"/v1/sessions/{session_id}/reports/capabilities"
            )
            assert caps_before_retire.status_code == 200
            adapter._executor = None

            t_retire = time.monotonic()
            retire_resp = await client.get(
                f"/v1/sessions/{session_id}/reports",
                params={
                    "after": 0,
                    "subscriber_generation": _GENERATION,
                    "limit": 100,
                    "wait_ms": 10_000,
                    "after_relay_activity": 2,
                },
            )
            assert retire_resp.status_code == 200
            assert time.monotonic() - t_retire < 1.0

            # Next capabilities check immediately reports 404 unsupported.
            caps_after_retire = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps_after_retire.status_code == 404
            assert caps_after_retire.json()["error"] == "unsupported"

        # 5. Subscriber + idle lease manager release immediately on a gap retirement.
        adapter._executor = cast(Any, executor)
        journal.append(
            SessionReport(
                native_epoch=_EPOCH,
                ingress_sequence=1,
                source_id=acp_standard_report_source_id(_SERVER_ID, session_id, _EPOCH, 1),
                kind="observation.patch",
                data={
                    "server_identity": _SERVER_ID,
                    "root_conversation_id": session_id,
                    "context_generation": _CONTEXT,
                    "root_native_session_id": _ROOT_NATIVE,
                    "target_session_id": _ROOT_NATIVE,
                    "parent_session_id": None,
                    "operation": {
                        "observation": {
                            "extension_negotiation": {"com.example/demo": {"version": 1}},
                        }
                    },
                },
            )
        )

        pm = HarnessProcessManager(idle_timeout_s=10.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
        pm._entries[session_id] = _make_live_entry()[0]
        idle_mgr = AcpExtensionIdleLeaseManager(
            process_manager=pm,
            is_turn_active=lambda _sid: False,
            timeout_s=86_400.0,
        )
        caps_calls = [0]
        allow_long_poll = asyncio.Event()
        retired_in_gap = [False]
        gap_reports_wait_ms: list[str | None] = []
        asgi = httpx.ASGITransport(app=harness_app)

        class _GapRetireTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                if request.url.path.endswith("/reports/capabilities") and caps_calls[0] >= 2:
                    await allow_long_poll.wait()
                if retired_in_gap[0] and request.url.path.endswith("/reports"):
                    gap_reports_wait_ms.append(request.url.params.get("wait_ms"))
                resp = await asgi.handle_async_request(request)
                if request.url.path.endswith("/reports/capabilities") and resp.status_code == 200:
                    caps_calls[0] += 1
                    # Calls #1-#2 belong to start() (initial capabilities + wait_ms=0 replay);
                    # call #3 is _poll()'s first long-poll cycle right before wait_ms=25000.
                    if caps_calls[0] == 3:
                        adapter._executor = None
                        retired_in_gap[0] = True
                return resp

        async def _server_ok(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            if payload.get("type") in {
                "external_acp_report_owner_admit",
                "external_acp_report_epoch_activate",
            }:
                return httpx.Response(200, json={"accepted": True})
            return httpx.Response(200, json={"durable": True})

        async def _noop_activity(_pid: str, _active: bool) -> None:
            return None

        async def _noop_lease(_pid: str, _child: str, _active: bool) -> None:
            return None

        async def _noop_lookup(_pid: str) -> dict[str, dict[str, Any]]:
            return {}

        async def _noop_recover(_pid: str, _child: str, _target: str) -> None:
            return None

        sub = AcpSessionReportSubscriber(
            parent_id=session_id,
            harness_client=httpx.AsyncClient(
                base_url="http://harness",
                transport=_GapRetireTransport(),
                headers={"Authorization": "Bearer test-token"},
            ),
            server_client=httpx.AsyncClient(
                base_url="http://server",
                transport=httpx.MockTransport(_server_ok),
            ),
            generation=_GENERATION,
            connection_admission_id="adm-1",
            runtime_incarnation=1,
            activity_callback=_noop_activity,
            lease_callback=_noop_lease,
            note_activity=pm.note_activity,
            lookup_children=_noop_lookup,
            recover_open_child=_noop_recover,
            extension_activity_callback=idle_mgr.on_report_event,
        )
        try:
            await sub.start()
            assert idle_mgr.is_holding(session_id) is True

            # Release _poll()'s first long-poll cycle (call #3 to /reports/capabilities),
            # retire the executor in the gap before GET /reports?wait_ms=25000, and verify
            # the long poll wakes immediately and releases the lease.
            t_start = time.monotonic()
            allow_long_poll.set()
            while idle_mgr.is_holding(session_id):
                assert time.monotonic() - t_start < 2.0
                await asyncio.sleep(0.02)
            assert caps_calls[0] == 3
            assert gap_reports_wait_ms == ["25000"]
            assert pm.has_active_background_activity(session_id) is False
        finally:
            allow_long_poll.set()
            await sub.stop(settle=False)
            await idle_mgr.shutdown()
    finally:
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_refresh_delivery_owner_same_epoch_does_not_extend_idle_deadline(
    tmp_path: Path,
) -> None:
    """Re-admitting the same live epoch with unchanged relay count does not extend the cap."""
    pm = HarnessProcessManager(idle_timeout_s=10.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    session_id = "conv_reconnect_same_epoch"
    pm._entries[session_id] = _make_live_entry()[0]

    now = [0.0]
    wake_event = asyncio.Event()
    sleep_calls: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)
        wake_event.clear()
        await wake_event.wait()

    idle_mgr = AcpExtensionIdleLeaseManager(
        process_manager=pm,
        is_turn_active=lambda _sid: False,
        timeout_s=10.0,
        clock=lambda: now[0],
        sleep=_fake_sleep,
    )
    double = _ReportDouble()
    double.records.append(
        _make_root_observation_record(
            session_id=session_id,
            sequence=1,
            observation={"extension_negotiation": {"com.example/demo": {"version": 1}}},
        )
    )
    double.relay_activity_count = 3

    async def _noop_activity(_pid: str, _active: bool) -> None:
        return None

    async def _noop_lease(_pid: str, _child: str, _active: bool) -> None:
        return None

    async def _noop_lookup(_pid: str) -> dict[str, dict[str, Any]]:
        return {}

    async def _noop_recover(_pid: str, _child: str, _target: str) -> None:
        return None

    sub = AcpSessionReportSubscriber(
        parent_id=session_id,
        harness_client=httpx.AsyncClient(
            base_url="http://harness", transport=httpx.MockTransport(double.harness_handler)
        ),
        server_client=httpx.AsyncClient(
            base_url="http://server", transport=httpx.MockTransport(double.server_handler)
        ),
        generation=_GENERATION,
        connection_admission_id="adm-1",
        runtime_incarnation=1,
        activity_callback=_noop_activity,
        lease_callback=_noop_lease,
        note_activity=pm.note_activity,
        lookup_children=_noop_lookup,
        recover_open_child=_noop_recover,
        extension_activity_callback=idle_mgr.on_report_event,
    )
    try:
        await sub.start()
        while len(sleep_calls) < 1:
            await asyncio.sleep(0)
        assert idle_mgr.is_holding(session_id) is True

        # Reconnect at t=7s with a new admission id, same incarnation/epoch/relay count.
        now[0] = 7.0
        await sub.refresh_delivery_owner("adm-2", 1)

        # At t=10s (original cap), the lease must expire rather than extending to t=17s.
        now[0] = 10.0
        wake_event.set()
        for _ in range(15):
            if not idle_mgr.is_holding(session_id):
                break
            await asyncio.sleep(0)
        assert idle_mgr.is_holding(session_id) is False
        assert pm.has_active_background_activity(session_id) is False
        assert len(sleep_calls) == 1
    finally:
        wake_event.set()
        await sub.stop(settle=False)
        await idle_mgr.shutdown()


@pytest.mark.asyncio
async def test_real_subscriber_forwards_after_relay_activity_across_duplicate_relay_gap(
    tmp_path: Path,
) -> None:
    """Real subscriber forwards after_relay_activity so a gap relay retry wakes and refreshes."""
    from types import SimpleNamespace

    from omnigent.inner.acp_extension_relay import AgentRequestRouter, ExtensionRelay
    from omnigent.inner.acp_negotiation import NamespaceGrant
    from omnigent.inner.executor import SessionReport, SessionReportStatus
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    session_id = "conv_sub_gap_relay"

    class _FakePort:
        root_session_id = _ROOT_NATIVE

        def report_identity_ready(self) -> bool:
            return True

        def extension_relay_ready(self) -> bool:
            return True

        async def send_raw(self, payload: dict[str, Any]) -> None:
            del payload

        async def reply_error(
            self, req_id: Any, code: int, message: str, data: Any = None
        ) -> None:
            raise AssertionError(f"unexpected error reply: {code} {message} {data}")

        async def append_root_observation(
            self, observation: dict[str, Any], *, latch_on_failure: bool = True
        ) -> None:
            del observation, latch_on_failure

        def fail_report_delivery(self, exc: BaseException) -> None:
            raise exc

        def note_agent_activity(self) -> None:
            return None

    relay = ExtensionRelay(
        port=cast(Any, _FakePort()),
        grants=(NamespaceGrant(namespace="com.example/demo", majors=(1,)),),
    )
    router = AgentRequestRouter(relay=relay)

    class _StubExecutor:
        def __init__(self) -> None:
            self._native_epoch = _EPOCH
            self._agent_request_router = router
            self._config = SimpleNamespace(acp_extensions=("com.example/demo",))

        def supports_session_reports(self) -> bool:
            return True

        def session_report_status(self) -> SessionReportStatus:
            return SessionReportStatus(state="active", prompt_started=True)

        def enable_standard_subagents(self) -> None:
            return None

        def bind_session_action_origin(self, _token: str | None) -> None:
            return None

        def set_session_report_sink(self, _sink: Any) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    executor = _StubExecutor()
    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, executor),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity=_SERVER_ID,
        session_report_subscriber_generation=_GENERATION,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch(_EPOCH)
    journal.bind_native_session(_EPOCH, _ROOT_NATIVE)
    journal.append(
        SessionReport(
            native_epoch=_EPOCH,
            ingress_sequence=1,
            source_id=acp_standard_report_source_id(_SERVER_ID, session_id, _EPOCH, 1),
            kind="observation.patch",
            data={
                "server_identity": _SERVER_ID,
                "root_conversation_id": session_id,
                "context_generation": _CONTEXT,
                "root_native_session_id": _ROOT_NATIVE,
                "target_session_id": _ROOT_NATIVE,
                "parent_session_id": None,
                "operation": {
                    "observation": {
                        "extension_negotiation": {"com.example/demo": {"version": 1}},
                    }
                },
            },
        )
    )
    await relay.handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "_com.example/demo/state",
            "params": {"sessionId": _ROOT_NATIVE, "seq": 2, "state": {"n": 1}},
        }
    )

    pm = HarnessProcessManager(idle_timeout_s=10.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    pm._entries[session_id] = _make_live_entry()[0]
    now = [0.0]
    wake_event = asyncio.Event()
    sleep_calls: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)
        wake_event.clear()
        await wake_event.wait()

    idle_mgr = AcpExtensionIdleLeaseManager(
        process_manager=pm,
        is_turn_active=lambda _sid: False,
        timeout_s=10.0,
        clock=lambda: now[0],
        sleep=_fake_sleep,
    )
    caps_calls = [0]
    allow_long_poll = asyncio.Event()
    injected_gap_relay = [False]
    gap_reports_params: list[tuple[str | None, str | None]] = []
    relay_refreshed = asyncio.Event()
    asgi = httpx.ASGITransport(app=harness_app)

    class _GapRelayTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/reports/capabilities") and caps_calls[0] >= 2:
                await allow_long_poll.wait()
            if injected_gap_relay[0] and request.url.path.endswith("/reports"):
                gap_reports_params.append(
                    (
                        request.url.params.get("wait_ms"),
                        request.url.params.get("after_relay_activity"),
                    )
                )
            resp = await asgi.handle_async_request(request)
            if request.url.path.endswith("/reports/capabilities") and resp.status_code == 200:
                caps_calls[0] += 1
                # Calls #1-#2 belong to start() (initial capabilities + wait_ms=0 replay);
                # call #3 is _poll()'s first long-poll cycle right before wait_ms=25000.
                if caps_calls[0] == 3:
                    await relay.handle(
                        {
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "_com.example/demo/state",
                            "params": {
                                "sessionId": _ROOT_NATIVE,
                                "seq": 2,
                                "state": {"n": 1},
                            },
                        }
                    )
                    injected_gap_relay[0] = True
            return resp

    async def _server_ok(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if payload.get("type") in {
            "external_acp_report_owner_admit",
            "external_acp_report_epoch_activate",
        }:
            return httpx.Response(200, json={"accepted": True})
        return httpx.Response(200, json={"durable": True})

    async def _noop_activity(_pid: str, _active: bool) -> None:
        return None

    async def _noop_lease(_pid: str, _child: str, _active: bool) -> None:
        return None

    async def _noop_lookup(_pid: str) -> dict[str, dict[str, Any]]:
        return {}

    async def _noop_recover(_pid: str, _child: str, _target: str) -> None:
        return None

    async def _recording_ext_callback(sid: str, event: str) -> None:
        await idle_mgr.on_report_event(sid, event)
        if event == "relay":
            relay_refreshed.set()

    sub = AcpSessionReportSubscriber(
        parent_id=session_id,
        harness_client=httpx.AsyncClient(
            base_url="http://harness",
            transport=_GapRelayTransport(),
            headers={"Authorization": "Bearer test-token"},
        ),
        server_client=httpx.AsyncClient(
            base_url="http://server",
            transport=httpx.MockTransport(_server_ok),
        ),
        generation=_GENERATION,
        connection_admission_id="adm-1",
        runtime_incarnation=1,
        activity_callback=_noop_activity,
        lease_callback=_noop_lease,
        note_activity=pm.note_activity,
        lookup_children=_noop_lookup,
        recover_open_child=_noop_recover,
        extension_activity_callback=_recording_ext_callback,
    )
    try:
        await sub.start()
        while len(sleep_calls) < 1:
            await asyncio.sleep(0)
        assert idle_mgr.is_holding(session_id) is True
        assert now[0] == 0.0
        assert sleep_calls == [pytest.approx(10.0)]
        assert relay_refreshed.is_set() is False

        # At t=7s, release _poll()'s first long-poll cycle (wait_ms=25000) and inject a
        # duplicate relay retry in the gap between /reports/capabilities and /reports.
        now[0] = 7.0
        t_start = time.monotonic()
        allow_long_poll.set()
        await asyncio.wait_for(relay_refreshed.wait(), timeout=2.0)
        assert time.monotonic() - t_start < 2.0
        assert gap_reports_params[0] == ("25000", "1")

        # At t=10s (original cap), the watchdog wakes and sees 7s remaining until t=17s.
        now[0] = 10.0
        wake_event.set()
        while len(sleep_calls) < 2:
            await asyncio.sleep(0)
        assert sleep_calls == [pytest.approx(10.0), pytest.approx(7.0)]
        assert idle_mgr.is_holding(session_id) is True

        # At t=17s with no further activity, the refreshed cap expires cleanly.
        now[0] = 17.0
        wake_event.set()
        for _ in range(15):
            if not idle_mgr.is_holding(session_id):
                break
            await asyncio.sleep(0)
        assert idle_mgr.is_holding(session_id) is False
    finally:
        allow_long_poll.set()
        wake_event.set()
        await sub.stop(settle=False)
        await idle_mgr.shutdown()
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_release_keeps_is_holding_true_until_clear_background_activity_completes(
    tmp_path: Path,
) -> None:
    """release() must not report is_holding(session_id) == False before clear finishes."""
    session_id = "conv_release_order"
    pm = HarnessProcessManager(idle_timeout_s=10.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    pm._entries[session_id] = _make_live_entry()[0]

    clear_started = asyncio.Event()
    allow_clear_finish = asyncio.Event()
    orig_clear = pm.clear_background_activity

    async def _slow_clear(*args: Any, **kwargs: Any) -> bool:
        clear_started.set()
        await allow_clear_finish.wait()
        return await orig_clear(*args, **kwargs)

    pm.clear_background_activity = _slow_clear  # type: ignore[method-assign]
    idle_mgr = AcpExtensionIdleLeaseManager(
        process_manager=pm,
        is_turn_active=lambda _sid: False,
        timeout_s=86_400.0,
    )
    try:
        assert await idle_mgr.on_negotiated(session_id) is True
        assert idle_mgr.is_holding(session_id) is True
        assert pm.has_active_background_activity(session_id) is True

        release_task = asyncio.create_task(idle_mgr.release(session_id))
        await asyncio.wait_for(clear_started.wait(), timeout=2.0)

        # While clear_background_activity is still suspended, both observers agree.
        assert pm.has_active_background_activity(session_id) is True
        assert idle_mgr.is_holding(session_id) is True

        allow_clear_finish.set()
        await asyncio.wait_for(release_task, timeout=2.0)
        assert idle_mgr.is_holding(session_id) is False
        assert pm.has_active_background_activity(session_id) is False
    finally:
        allow_clear_finish.set()
        await idle_mgr.shutdown()


@pytest.mark.asyncio
async def test_canceled_release_on_registry_lock_still_clears_and_preserves_reacquire(
    tmp_path: Path,
) -> None:
    """Canceling release() on pm._registry_lock finishes clearing without dropping re-acquire."""
    session_id = "conv_cancel_release"
    pm = HarnessProcessManager(idle_timeout_s=10.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    pm._entries[session_id] = _make_live_entry()[0]

    clear_entered = asyncio.Event()
    orig_clear = pm.clear_background_activity

    async def _observing_clear(*args: Any, **kwargs: Any) -> bool:
        clear_entered.set()
        return await orig_clear(*args, **kwargs)

    pm.clear_background_activity = _observing_clear  # type: ignore[method-assign]
    idle_mgr = AcpExtensionIdleLeaseManager(
        process_manager=pm,
        is_turn_active=lambda _sid: False,
        timeout_s=86_400.0,
    )
    try:
        # 1. Cancel release() while it is blocked on the real pm._registry_lock.
        assert await idle_mgr.on_negotiated(session_id) is True
        assert pm.has_active_background_activity(session_id) is True

        async with pm._registry_lock:
            release_task = asyncio.create_task(idle_mgr.release(session_id))
            await asyncio.wait_for(clear_entered.wait(), timeout=2.0)
            await asyncio.sleep(0)
            assert idle_mgr.is_holding(session_id) is True
            assert pm.has_active_background_activity(session_id) is True

            release_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(release_task, timeout=2.0)

            # Still blocked on _registry_lock, so both observers remain True.
            assert idle_mgr.is_holding(session_id) is True
            assert pm.has_active_background_activity(session_id) is True

        # Releasing _registry_lock lets the shielded clear finish without a second release().
        pending_releases = list(idle_mgr._release_tasks)
        if pending_releases:
            await asyncio.wait_for(asyncio.gather(*pending_releases), timeout=2.0)
        assert pm.has_active_background_activity(session_id) is False
        assert idle_mgr.is_holding(session_id) is False

        # 2. A concurrent on_negotiated() while a cancelled release() awaits _registry_lock
        #    must serialize after the old clear and keep its newly registered lease.
        clear_entered.clear()
        assert await idle_mgr.on_negotiated(session_id) is True
        assert pm.has_active_background_activity(session_id) is True

        async with pm._registry_lock:
            release_task = asyncio.create_task(idle_mgr.release(session_id))
            await asyncio.wait_for(clear_entered.wait(), timeout=2.0)
            await asyncio.sleep(0)

            release_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(release_task, timeout=2.0)

            reacquire_task = asyncio.create_task(idle_mgr.on_negotiated(session_id))
            await asyncio.sleep(0)
            assert not reacquire_task.done()

        assert await asyncio.wait_for(reacquire_task, timeout=2.0) is True
        assert idle_mgr.is_holding(session_id) is True
        assert pm.has_active_background_activity(session_id) is True
    finally:
        await idle_mgr.shutdown()


@pytest.mark.asyncio
async def test_canceled_release_queued_behind_another_release_still_clears(
    tmp_path: Path,
) -> None:
    """Canceling release(B) while queued behind release(A) on self._lock still clears B."""
    session_a = "conv_queued_rel_a"
    session_b = "conv_queued_rel_b"
    pm = HarnessProcessManager(idle_timeout_s=10.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    pm._entries[session_a] = _make_live_entry()[0]
    pm._entries[session_b] = _make_live_entry()[0]

    clear_a_entered = asyncio.Event()
    orig_clear = pm.clear_background_activity

    async def _observing_clear(parent_id: str, *args: Any, **kwargs: Any) -> bool:
        if parent_id == session_a:
            clear_a_entered.set()
        return await orig_clear(parent_id, *args, **kwargs)

    pm.clear_background_activity = _observing_clear  # type: ignore[method-assign]
    idle_mgr = AcpExtensionIdleLeaseManager(
        process_manager=pm,
        is_turn_active=lambda _sid: False,
        timeout_s=86_400.0,
    )
    try:
        assert await idle_mgr.on_negotiated(session_a) is True
        assert await idle_mgr.on_negotiated(session_b) is True

        async with pm._registry_lock:
            rel_a = asyncio.create_task(idle_mgr.release(session_a))
            await asyncio.wait_for(clear_a_entered.wait(), timeout=2.0)
            await asyncio.sleep(0)

            # release(B) cannot acquire self._lock yet; cancel its caller while queued.
            rel_b = asyncio.create_task(idle_mgr.release(session_b))
            await asyncio.sleep(0)
            rel_b.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(rel_b, timeout=2.0)

        await asyncio.wait_for(rel_a, timeout=2.0)
        pending = list(idle_mgr._release_tasks)
        if pending:
            await asyncio.wait_for(asyncio.gather(*pending), timeout=2.0)
        assert pm.has_active_background_activity(session_a) is False
        assert pm.has_active_background_activity(session_b) is False
        assert idle_mgr.is_holding(session_a) is False
        assert idle_mgr.is_holding(session_b) is False
    finally:
        await idle_mgr.shutdown()


@pytest.mark.asyncio
async def test_canceling_inner_release_task_before_first_step_does_not_orphan_lock(
    tmp_path: Path,
) -> None:
    """Canceling the inner release task before its first step never strands self._lock."""
    session_id = "conv_cancel_before_step"
    pm = HarnessProcessManager(idle_timeout_s=10.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    pm._entries[session_id] = _make_live_entry()[0]

    idle_mgr = AcpExtensionIdleLeaseManager(
        process_manager=pm,
        is_turn_active=lambda _sid: False,
        timeout_s=86_400.0,
    )
    assert await idle_mgr.on_negotiated(session_id) is True

    # Step release() once up to await asyncio.shield(task) so the inner task is scheduled
    # on the loop but has not taken its first step yet, then cancel that inner task.
    coro = idle_mgr.release(session_id)
    coro.send(None)
    assert len(idle_mgr._release_tasks) == 1
    inner_task = next(iter(idle_mgr._release_tasks))
    inner_task.cancel()
    coro.close()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(inner_task, timeout=2.0)
    assert idle_mgr._lock.locked() is False
    await asyncio.wait_for(idle_mgr.shutdown(), timeout=2.0)


@pytest.mark.asyncio
async def test_shutdown_rejects_queued_on_negotiated_behind_blocked_release(
    tmp_path: Path,
) -> None:
    """shutdown() prevents a queued on_negotiated() from installing a new lease or watchdog."""
    session_a = "conv_shutdown_rel_a"
    session_b = "conv_shutdown_neg_b"
    pm = HarnessProcessManager(idle_timeout_s=10.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    pm._entries[session_a] = _make_live_entry()[0]
    pm._entries[session_b] = _make_live_entry()[0]

    clear_entered = asyncio.Event()
    orig_clear = pm.clear_background_activity

    async def _observing_clear(*args: Any, **kwargs: Any) -> bool:
        clear_entered.set()
        return await orig_clear(*args, **kwargs)

    pm.clear_background_activity = _observing_clear  # type: ignore[method-assign]
    idle_mgr = AcpExtensionIdleLeaseManager(
        process_manager=pm,
        is_turn_active=lambda _sid: False,
        timeout_s=86_400.0,
    )
    assert await idle_mgr.on_negotiated(session_a) is True

    async with pm._registry_lock:
        rel_a = asyncio.create_task(idle_mgr.release(session_a))
        await asyncio.wait_for(clear_entered.wait(), timeout=2.0)
        await asyncio.sleep(0)

        # Queue both a pre-shutdown on_negotiated() and shutdown(), plus a post-shutdown call.
        neg_before = asyncio.create_task(idle_mgr.on_negotiated(session_b))
        await asyncio.sleep(0)
        shutdown_task = asyncio.create_task(idle_mgr.shutdown())
        await asyncio.sleep(0)
        neg_after = asyncio.create_task(idle_mgr.on_negotiated(session_b))

    await asyncio.wait_for(rel_a, timeout=2.0)
    await asyncio.wait_for(shutdown_task, timeout=2.0)
    assert await asyncio.wait_for(neg_before, timeout=2.0) is False
    assert await asyncio.wait_for(neg_after, timeout=2.0) is False
    assert idle_mgr.is_holding(session_b) is False
    assert pm.has_active_background_activity(session_b) is False
    assert idle_mgr._timer_tasks == {}
    assert idle_mgr._rearm_tasks == {}


@pytest.mark.asyncio
async def test_stale_pending_release_does_not_clear_newer_on_negotiated_lease(
    tmp_path: Path,
) -> None:
    """An older pending release() must not clear a lease installed by a newer on_negotiated()."""
    session_id = "conv_stale_release_seq"
    pm = HarnessProcessManager(idle_timeout_s=10.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    pm._entries[session_id] = _make_live_entry()[0]

    clear_calls = 0
    orig_clear = pm.clear_background_activity

    async def _counting_clear(*args: Any, **kwargs: Any) -> bool:
        nonlocal clear_calls
        clear_calls += 1
        return await orig_clear(*args, **kwargs)

    pm.clear_background_activity = _counting_clear  # type: ignore[method-assign]
    idle_mgr = AcpExtensionIdleLeaseManager(
        process_manager=pm,
        is_turn_active=lambda _sid: False,
        timeout_s=86_400.0,
    )
    try:
        assert await idle_mgr.on_negotiated(session_id) is True
        first_seq = idle_mgr._active_lease_seq[session_id]

        # Schedule release() (bumping release_seq) so _do_release is pending on the loop
        # without having acquired self._lock yet, then close the caller.
        rel_coro = idle_mgr.release(session_id)
        rel_coro.send(None)
        assert len(idle_mgr._release_tasks) == 1
        stale_release = next(iter(idle_mgr._release_tasks))
        rel_coro.close()

        # Newer on_negotiated() acquires self._lock first and records a higher op_seq.
        assert await idle_mgr.on_negotiated(session_id) is True
        assert idle_mgr._active_lease_seq[session_id] > first_seq

        # Now let the stale _do_release task run; the sequence guard must preserve the new lease.
        await asyncio.wait_for(stale_release, timeout=2.0)
        assert clear_calls == 0
        assert idle_mgr.is_holding(session_id) is True
        assert pm.has_active_background_activity(session_id) is True
        assert session_id in idle_mgr._timer_tasks
        assert not idle_mgr._timer_tasks[session_id].done()
    finally:
        await idle_mgr.shutdown()


@pytest.mark.asyncio
async def test_failed_startup_subscriber_stop_does_not_release_existing_extension_lease(
    tmp_path: Path,
) -> None:
    """A subscriber whose start() failed before negotiating must not release an active lease."""
    from unittest.mock import AsyncMock

    session_id = "conv_failed_start_no_release"
    pm = HarnessProcessManager(idle_timeout_s=10.0, reaper_interval_s=1.0, tmp_parent=tmp_path)
    pm._entries[session_id] = _make_live_entry()[0]
    idle_mgr = AcpExtensionIdleLeaseManager(
        process_manager=pm,
        is_turn_active=lambda _sid: False,
        timeout_s=86_400.0,
    )
    double = _ReportDouble()
    double.capabilities_response = httpx.Response(503, json={"error": "capabilities_unavailable"})
    harness_client = httpx.AsyncClient(
        transport=httpx.MockTransport(double.harness_handler),
        base_url="http://harness.test",
    )
    server_client = httpx.AsyncClient(
        transport=httpx.MockTransport(double.server_handler),
        base_url="http://server.test",
    )
    try:
        assert await idle_mgr.on_negotiated(session_id) is True
        assert idle_mgr.is_holding(session_id) is True

        sub = AcpSessionReportSubscriber(
            parent_id=session_id,
            harness_client=harness_client,
            server_client=server_client,
            generation=_GENERATION,
            connection_admission_id="conn-failed-start",
            runtime_incarnation=1,
            activity_callback=AsyncMock(),
            lease_callback=AsyncMock(),
            note_activity=lambda _sid: None,
            lookup_children=AsyncMock(return_value={}),
            recover_open_child=AsyncMock(),
            lookup_associations=AsyncMock(return_value=[]),
            extension_activity_callback=idle_mgr.on_report_event,
        )
        with pytest.raises(httpx.HTTPStatusError):
            await sub.start()
        await sub.stop(settle=False)

        assert idle_mgr.is_holding(session_id) is True
        assert pm.has_active_background_activity(session_id) is True
    finally:
        await harness_client.aclose()
        await server_client.aclose()
        await idle_mgr.shutdown()
