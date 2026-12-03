"""Unit tests for server-side ACP extension relay OpenTelemetry counters (VIT-2220)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from opentelemetry.util.types import Attributes
from pydantic import BaseModel, ValidationError

from omnigent.acp_extensions import NamespaceGrant, apply_observation_patch
from omnigent.errors import ErrorCode, OmnigentError
from omnigent.inner.acp_extension_relay import ExtensionRelay, report_failure_executor_error
from omnigent.inner.acp_negotiation import SessionExtensionPolicy
from omnigent.inner.acp_standard_subagents import acp_standard_report_source_id
from omnigent.runner.acp_elicitation_ledger import AcpElicitationLedger
from omnigent.runtime import pending_elicitations
from omnigent.runtime.harnesses.session_reports import SessionReportJournalError
from omnigent.server.acp_extension_metrics import (
    B10_TURN_FAILURE_CODES,
    ELICITATION_OPENED_COUNTER_NAME,
    ELICITATION_RESOLVED_COUNTER_NAME,
    NEGOTIATIONS_COUNTER_NAME,
    RELAY_WRITES_COUNTER_NAME,
    TURN_FAILURES_COUNTER_NAME,
    AcpExtensionMetricsRecorder,
    TurnFailureObserver,
    record_elicitation_opened,
    record_elicitation_settled,
    record_negotiation_outcome,
    record_relay_writes,
    record_turn_failure,
    reset_acp_extension_metrics_for_testing,
    set_acp_extension_metrics_recorder_for_testing,
)
from omnigent.server.acp_observation_events import handle_root_observation_patch
from omnigent.server.acp_session_settings import (
    raise_if_acp_field_validation_error,
    validate_create,
)
from omnigent.server.schemas import AcpSessionObservation
from omnigent.stores.artifact_store.local import LocalArtifactStore
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore
from omnigent.stores.host_store import Host

_NS = "com.example/test"
_GRANT = f"{_NS}@1"
_ALLOWED_ATTR_KEYS = frozenset({"outcome", "applied", "result", "code"})


@dataclass
class _RecordingCounter:
    """Recording OpenTelemetry counter matching :class:`CounterInstrument`."""

    name: str
    unit: str
    description: str
    records: list[tuple[int, dict[str, Any]]] = field(default_factory=list)

    def add(self, amount: int | float, attributes: Attributes = None) -> None:
        attrs = dict(attributes or {})
        assert set(attrs.keys()) <= _ALLOWED_ATTR_KEYS, (
            f"Unexpected high-cardinality attributes on {self.name}: {attrs}"
        )
        self.records.append((int(amount), attrs))


@dataclass
class _RecordingMeter:
    """Recording OpenTelemetry meter matching :class:`MeterLike`."""

    counters: dict[str, _RecordingCounter] = field(default_factory=dict)

    def create_counter(
        self,
        name: str,
        unit: str = "",
        description: str = "",
    ) -> _RecordingCounter:
        counter = _RecordingCounter(name=name, unit=unit, description=description)
        self.counters[name] = counter
        return counter


class _MetricsHarness:
    """In-memory meter harness wired into the global ACP extension recorder."""

    def __init__(self) -> None:
        self.meter = _RecordingMeter()
        self.recorder = AcpExtensionMetricsRecorder(self.meter)
        set_acp_extension_metrics_recorder_for_testing(self.recorder)

    def snapshot(self) -> dict[str, dict[tuple[tuple[str, Any], ...], int]]:
        """Return ``{metric_name: {sorted_attr_items: total_value}}``."""
        out: dict[str, dict[tuple[tuple[str, Any], ...], int]] = {}
        for name, counter in self.meter.counters.items():
            if not counter.records:
                continue
            points: dict[tuple[tuple[str, Any], ...], int] = {}
            for amount, attrs in counter.records:
                key = tuple(sorted(attrs.items()))
                points[key] = points.get(key, 0) + amount
            out[name] = points
        return out

    def count(self, metric_name: str, **attrs: str) -> int:
        snap = self.snapshot()
        key = tuple(sorted(attrs.items()))
        return snap.get(metric_name, {}).get(key, 0)

    def close(self) -> None:
        reset_acp_extension_metrics_for_testing()


@pytest.fixture
def metrics_harness() -> Iterator[_MetricsHarness]:
    pending_elicitations.reset_for_tests()
    harness = _MetricsHarness()
    try:
        yield harness
    finally:
        harness.close()
        pending_elicitations.reset_for_tests()


class _FakeConversationStore:
    def __init__(self, settings_by_id: dict[str, dict[str, Any] | None]) -> None:
        self._settings = settings_by_id
        self.lookups = 0

    def get_acp_session_settings(self, session_id: str) -> dict[str, Any] | None:
        self.lookups += 1
        return self._settings.get(session_id)


class _FakeSessionStream:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def publish(self, session_id: str, event: dict[str, Any]) -> None:
        self.events.append((session_id, event))


@dataclass
class _FakeRelayPort:
    root_session_id: str | None = "s-root"
    native_epoch: str | None = "epoch-1"
    ready: bool = True
    sent: list[dict[str, Any]] = field(default_factory=list)
    errors: list[tuple[Any, int, str, dict[str, Any] | None]] = field(default_factory=list)
    appends: list[dict[str, Any]] = field(default_factory=list)

    async def send_raw(self, msg: dict[str, Any]) -> None:
        self.sent.append(msg)

    async def reply_error(
        self, request_id: Any, code: int, message: str, data: dict[str, Any] | None = None
    ) -> None:
        self.errors.append((request_id, code, message, data))

    async def append_root_observation(
        self, observation: dict[str, Any], *, latch_on_failure: bool = True
    ) -> None:
        del latch_on_failure
        self.appends.append(observation)

    def report_identity_ready(self) -> bool:
        return self.ready

    def fail_report_delivery(self, exc: BaseException) -> None:
        raise AssertionError(f"Unexpected fatal report delivery error: {exc}")

    def note_agent_activity(self) -> None:
        return

    def form_elicitation_handler(self) -> Any:
        return None

    def is_known_root_tool_call(self, tool_call_id: str) -> bool:
        del tool_call_id
        return False


def _make_relay_req(
    req_id: int,
    *,
    method: str = f"_{_NS}/run_state",
    session_id: Any = "s-root",
    seq: Any = 1,
    state: Any = None,
) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": method,
        "params": {
            "sessionId": session_id,
            "seq": seq,
            "state": {"ok": True} if state is None else state,
        },
    }


def test_recorder_allowlists_and_fail_safe_isolation(metrics_harness: _MetricsHarness) -> None:
    # Unused recorder emits nothing.
    assert metrics_harness.snapshot() == {}

    # Unrecognized negotiation outcomes, non-B10 codes, non-positive / bool counts are ignored.
    record_negotiation_outcome("unknown_outcome")
    record_relay_writes(applied=0, stale=-1, invalid_params=False)
    assert record_turn_failure("internal_error") is False
    assert record_turn_failure(None) is False
    record_elicitation_opened("elicit_standard_123")
    record_elicitation_settled("elicit_standard_123", {"action": "accept"})
    assert metrics_harness.snapshot() == {}

    # Broken meter creation and broken counter add must never raise.
    class _BrokenMeter:
        def create_counter(self, name: str, unit: str = "", description: str = "") -> Any:
            raise RuntimeError("otel meter unavailable")

    broken = AcpExtensionMetricsRecorder(_BrokenMeter())
    broken.record_negotiation_outcome("acked")
    broken.record_relay_writes(applied=2, stale=1, invalid_params=1)
    assert broken.record_turn_failure("acp_extension_delivery_failed") is True
    broken.record_elicitation_opened("elicit_acp_1")
    broken.record_elicitation_settled("elicit_acp_1", {"action": "accept"})

    class _FailingCounter:
        def add(self, amount: int | float, attributes: Any = None) -> None:
            raise RuntimeError("exporter broken")

    class _FailingCounterMeter:
        def create_counter(self, name: str, unit: str = "", description: str = "") -> Any:
            return _FailingCounter()

    failing = AcpExtensionMetricsRecorder(_FailingCounterMeter())
    failing.record_negotiation_outcome("rejected")
    failing.record_relay_writes(applied=1)
    failing.record_elicitation_opened("elicit_acp_2")


def test_negotiation_rejected_on_create_validation_and_field_errors(
    metrics_harness: _MetricsHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host_without_grant = Host(
        host_id="host_1",
        name="h1",
        user_id="user@example.test",
        status="online",
        created_at=0,
        updated_at=0,
        acp_extensions={"acp:demo": ["com.other/x@1"]},
    )

    # Invalid extension syntax -> rejected
    with pytest.raises(OmnigentError) as exc_info:
        validate_create(
            acp_extensions=["not-a-valid-ns"],
            acp_config_options=None,
            agent_harness="acp:demo",
            launch_host=host_without_grant,
        )
    assert exc_info.value.code == ErrorCode.ACP_EXTENSION_NOT_ALLOWED

    # Kill switch disabled -> rejected
    monkeypatch.setenv("OMNIGENT_ACP_EXTENSION_RELAY", "0")
    with pytest.raises(OmnigentError):
        validate_create(
            acp_extensions=[_GRANT],
            acp_config_options=None,
            agent_harness="acp:demo",
            launch_host=host_without_grant,
        )
    monkeypatch.delenv("OMNIGENT_ACP_EXTENSION_RELAY", raising=False)

    # Multipart, child session, managed host, non-ACP harness, ungranted host -> 5 more rejections
    rejection_cases: tuple[dict[str, Any], ...] = (
        {"is_multipart": True, "agent_harness": "acp:demo", "launch_host": host_without_grant},
        {
            "parent_session_id": "conv_parent",
            "agent_harness": "acp:demo",
            "launch_host": host_without_grant,
        },
        {"host_type": "managed", "agent_harness": "acp:demo", "launch_host": host_without_grant},
        {"agent_harness": "claude-code", "launch_host": host_without_grant},
        {"agent_harness": "acp:demo", "launch_host": host_without_grant, "host_id": "host_1"},
    )
    for kwargs in rejection_cases:
        with pytest.raises(OmnigentError) as err:
            validate_create(acp_extensions=[_GRANT], acp_config_options=None, **kwargs)
        assert err.value.code == ErrorCode.ACP_EXTENSION_NOT_ALLOWED

    # Pydantic validation error on acp_extensions -> rejected; acp_config_options -> not counted.
    class _CreatePayload(BaseModel):
        acp_extensions: list[str] | None = None
        acp_config_options: dict[str, str] | None = None

    with pytest.raises(ValidationError) as v_ext:
        _CreatePayload(acp_extensions="not-a-list")  # type: ignore[arg-type]
    with pytest.raises(OmnigentError) as mapped_ext:
        raise_if_acp_field_validation_error(v_ext.value)
    assert mapped_ext.value.code == ErrorCode.ACP_EXTENSION_NOT_ALLOWED

    with pytest.raises(ValidationError) as v_cfg:
        _CreatePayload(acp_config_options=["bad"])  # type: ignore[arg-type]
    with pytest.raises(OmnigentError) as mapped_cfg:
        raise_if_acp_field_validation_error(v_cfg.value)
    assert mapped_cfg.value.code == ErrorCode.ACP_CONFIG_OPTIONS_INVALID

    assert metrics_harness.count(NEGOTIATIONS_COUNTER_NAME, outcome="rejected") == 8
    assert metrics_harness.count(NEGOTIATIONS_COUNTER_NAME, outcome="acked") == 0


@pytest.mark.asyncio
async def test_root_observation_patch_emits_acked_and_relay_write_deltas(
    metrics_harness: _MetricsHarness,
) -> None:
    store = _FakeConversationStore({"conv_opted": {"extensions": [_GRANT]}})
    stream = _FakeSessionStream()

    # Negotiation acked patch -> negotiations{outcome="acked"} = 1, zero relay writes.
    published = await handle_root_observation_patch(
        store,  # type: ignore[arg-type]
        stream,
        root_id="conv_opted",
        native_epoch="epoch-1",
        operation_observation={
            "extension_negotiation": {_NS: {"offered": [1], "acked": 1, "features": []}}
        },
        applied_keys=None,
    )
    assert published == 0
    assert metrics_harness.count(NEGOTIATIONS_COUNTER_NAME, outcome="acked") == 1

    # Real ExtensionRelay: 1 clean write, 2 stale, 2 invalid_params, then 1 applied write.
    port = _FakeRelayPort()
    relay = ExtensionRelay(port, (NamespaceGrant(namespace=_NS, majors=(1,)),))
    await relay.handle(_make_relay_req(1, seq=2, state={"phase": "a"}))
    assert "extension_relay_stats" not in port.appends[0]

    # Server tolerates absence of extension_relay_stats with zero errors.
    pub0 = await handle_root_observation_patch(
        store,  # type: ignore[arg-type]
        stream,
        root_id="conv_opted",
        native_epoch="epoch-1",
        operation_observation=port.appends[0],
        applied_keys=[f"{_NS}/run_state"],
    )
    assert pub0 == 1
    assert len(stream.events) == 1
    assert "extension_relay_stats" not in stream.events[0][1]

    # Two stale writes + two -32602 rejections on runner.
    await relay.handle(_make_relay_req(2, seq=2, state={"phase": "dup"}))
    await relay.handle(_make_relay_req(3, seq=1, state={"phase": "old"}))
    await relay.handle(_make_relay_req(4, session_id="wrong-session", seq=3))
    await relay.handle(_make_relay_req(5, seq=0))
    await relay.handle(_make_relay_req(6, seq=3, state={"phase": "b"}))
    assert port.appends[1]["extension_relay_stats"] == {"stale": 2, "invalid_params": 2}

    epoch1_obs: dict[str, Any] = {}
    res1 = apply_observation_patch(epoch1_obs, port.appends[1])
    pub1 = await handle_root_observation_patch(
        store,  # type: ignore[arg-type]
        stream,
        root_id="conv_opted",
        native_epoch="epoch-1",
        operation_observation=port.appends[1],
        applied_keys=res1,
        relay_stats_delta=getattr(res1, "relay_stats_delta", None),
    )
    assert pub1 == 1

    # Third write after 1 more stale write -> cumulative (3, 2) -> delta=(1, 0).
    await relay.handle(_make_relay_req(7, seq=3, state={"phase": "dup3"}))
    await relay.handle(_make_relay_req(8, seq=4, state={"phase": "c"}))
    assert port.appends[2]["extension_relay_stats"] == {"stale": 3, "invalid_params": 2}

    # Also include one store-side CAS stale key and one invalid store entry in the same patch.
    epoch1_obs.setdefault("extensions", {})[f"{_NS}/cas_stale"] = {"seq": 5, "value": {"k": "v"}}
    obs2 = {
        **port.appends[2],
        "extensions": {
            **port.appends[2]["extensions"],
            f"{_NS}/cas_stale": {"seq": 1, "value": {"k": "v"}},
            f"{_NS}/bad_entry": {"seq": "not-an-int", "value": {}},
        },
    }
    res2 = apply_observation_patch(epoch1_obs, obs2)
    pub2 = await handle_root_observation_patch(
        store,  # type: ignore[arg-type]
        stream,
        root_id="conv_opted",
        native_epoch="epoch-1",
        operation_observation=obs2,
        applied_keys=res2,
        relay_stats_delta=getattr(res2, "relay_stats_delta", None),
    )
    assert pub2 == 1

    # Reset epoch -> fresh epoch observation computes delta cleanly on epoch-2.
    relay.reset_epoch()
    await relay.handle(_make_relay_req(9, seq=1, state={"phase": "e2"}))
    await relay.handle(_make_relay_req(10, seq=1, state={"phase": "e2-dup"}))
    await relay.handle(_make_relay_req(11, seq=2, state={"phase": "e2-next"}))
    assert port.appends[4]["extension_relay_stats"] == {"stale": 1, "invalid_params": 0}
    epoch2_obs: dict[str, Any] = {}
    res4 = apply_observation_patch(epoch2_obs, port.appends[4])
    await handle_root_observation_patch(
        store,  # type: ignore[arg-type]
        stream,
        root_id="conv_opted",
        native_epoch="epoch-2",
        operation_observation=port.appends[4],
        applied_keys=res4,
        relay_stats_delta=getattr(res4, "relay_stats_delta", None),
    )

    # Totals: applied=4, stale=2 (runner) + 1 (runner delta) + 1 (store CAS) + 1 (epoch-2) = 5,
    # invalid_params=2 (runner) + 0 (delta) + 1 (store invalid) = 3.
    assert metrics_harness.count(RELAY_WRITES_COUNTER_NAME, applied="true", result="ok") == 4
    assert metrics_harness.count(RELAY_WRITES_COUNTER_NAME, applied="false", result="ok") == 5
    assert (
        metrics_harness.count(RELAY_WRITES_COUNTER_NAME, applied="false", result="invalid_params")
        == 3
    )


def test_relay_stats_never_exposed_in_client_observation_snapshot(tmp_path: Path) -> None:
    store = SqlAlchemyConversationStore(
        f"sqlite:///{tmp_path / 'obs_stats.db'}",
        artifact_store=LocalArtifactStore(str(tmp_path / "artifacts")),
    )
    root = store.create_conversation(
        agent_id="ag_0123456789abcdef0123456789abcdef",
        runner_id="runner-1",
        acp_session_settings={"extensions": [_GRANT]},
    )
    stored_obs: dict[str, Any] = {}
    applied = apply_observation_patch(
        stored_obs,
        {
            "extensions": {f"{_NS}/run_state": {"seq": 1, "value": {"step": 1}}},
            "extension_relay_stats": {"stale": 4, "invalid_params": 1},
        },
    )
    assert applied == [f"{_NS}/run_state"]
    # Apply through real store report path and inspect public projection.
    conn_id = hashlib.sha256(f"conn:{root.id}".encode()).hexdigest()[:32]
    attempt_id = store.prepare_acp_report_connection_attempt(
        root.id, "runner-1", "owner@example.test", conn_id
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
    journal_id = hashlib.sha256(f"j:{root.id}".encode()).hexdigest()[:32]
    store.admit_acp_report_owner(root.id, attempt_id, 1, journal_id)
    store.activate_acp_report_epoch(root.id, attempt_id, 1, journal_id, "epoch-1", 1)
    operation = {
        "observation": {
            "extensions": {f"{_NS}/run_state": {"seq": 1, "value": {"step": 1}}},
            "extension_relay_stats": {"stale": 4, "invalid_params": 1},
        }
    }
    payload_hash = hashlib.sha256(
        json.dumps({"sequence": 1, "operation": operation}, sort_keys=True).encode()
    ).hexdigest()
    store.apply_acp_session_report(
        root_conversation_id=root.id,
        connection_admission_id=attempt_id,
        runtime_incarnation=1,
        journal_id=journal_id,
        journal_sequence=1,
        epoch_ordinal=1,
        native_epoch="epoch-1",
        ingress_sequence=1,
        source_id=acp_standard_report_source_id("srv-1", root.id, "epoch-1", 1),
        payload_hash=payload_hash,
        context_generation="ctx-1",
        root_native_session_id="native-root",
        target_session_id="native-root",
        parent_session_id=None,
        conversation_id=root.id,
        kind="observation.patch",
        operation=operation,
    )
    public_obs = store.get_acp_session_observation(root.id)
    assert public_obs is not None
    assert "extension_relay_stats" not in public_obs
    validated = AcpSessionObservation.model_validate(public_obs)
    assert "extension_relay_stats" not in validated.model_dump()


@pytest.mark.asyncio
async def test_relay_stats_delta_survives_cold_cache_replica_boundary(
    tmp_path: Path,
    metrics_harness: _MetricsHarness,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'replica_stats.db'}"
    artifacts = LocalArtifactStore(str(tmp_path / "artifacts"))
    store_a = SqlAlchemyConversationStore(db_url, artifact_store=artifacts)
    root = store_a.create_conversation(
        agent_id="ag_0123456789abcdef0123456789abcdef",
        runner_id="runner-1",
        acp_session_settings={"extensions": [_GRANT]},
    )
    conn_id = hashlib.sha256(f"conn:{root.id}".encode()).hexdigest()[:32]
    attempt_id = store_a.prepare_acp_report_connection_attempt(
        root.id, "runner-1", "owner@example.test", conn_id
    )
    store_a.admit_acp_report_connection(
        attempt_id,
        SimpleNamespace(
            runner_id="runner-1",
            owner="owner@example.test",
            server_connection_id=conn_id,
            superseded=False,
        ),
    )
    journal_id = hashlib.sha256(f"j:{root.id}".encode()).hexdigest()[:32]
    store_a.admit_acp_report_owner(root.id, attempt_id, 1, journal_id)
    store_a.activate_acp_report_epoch(root.id, attempt_id, 1, journal_id, "epoch-1", 1)
    stream = _FakeSessionStream()

    def _send_report(
        store: SqlAlchemyConversationStore,
        seq: int,
        obs: dict[str, Any],
    ) -> dict[str, Any]:
        operation = {"observation": obs}
        payload_hash = hashlib.sha256(
            json.dumps({"sequence": seq, "operation": operation}, sort_keys=True).encode()
        ).hexdigest()
        return store.apply_acp_session_report(
            root_conversation_id=root.id,
            connection_admission_id=attempt_id,
            runtime_incarnation=1,
            journal_id=journal_id,
            journal_sequence=seq,
            epoch_ordinal=1,
            native_epoch="epoch-1",
            ingress_sequence=seq,
            source_id=acp_standard_report_source_id("srv-1", root.id, "epoch-1", seq),
            payload_hash=payload_hash,
            context_generation="ctx-1",
            root_native_session_id="native-root",
            target_session_id="native-root",
            parent_session_id=None,
            conversation_id=root.id,
            kind="observation.patch",
            operation=operation,
        )

    # Replica A ingests cumulative stale=3, invalid_params=1.
    obs1 = {
        "extensions": {f"{_NS}/run_state": {"seq": 1, "value": {"step": 1}}},
        "extension_relay_stats": {"stale": 3, "invalid_params": 1},
    }
    res1 = _send_report(store_a, 1, obs1)
    await handle_root_observation_patch(
        store_a,
        stream,
        root_id=root.id,
        native_epoch="epoch-1",
        operation_observation=obs1,
        applied_keys=res1.get("extensions_applied"),
        relay_stats_delta=res1.get("extension_relay_stats_delta"),
    )
    assert metrics_harness.count(RELAY_WRITES_COUNTER_NAME, applied="false", result="ok") == 3

    # Replica B (fresh store instance, cold process) ingests cumulative stale=4, invalid_params=1.
    store_b = SqlAlchemyConversationStore(db_url, artifact_store=artifacts)
    obs2 = {
        "extensions": {f"{_NS}/run_state": {"seq": 2, "value": {"step": 2}}},
        "extension_relay_stats": {"stale": 4, "invalid_params": 1},
    }
    res2 = _send_report(store_b, 2, obs2)
    assert res2.get("extension_relay_stats_delta") == {"stale": 1, "invalid_params": 0}
    await handle_root_observation_patch(
        store_b,
        stream,
        root_id=root.id,
        native_epoch="epoch-1",
        operation_observation=obs2,
        applied_keys=res2.get("extensions_applied"),
        relay_stats_delta=res2.get("extension_relay_stats_delta"),
    )
    # Total emitted across both replicas is 4 (3 + 1), not 7.
    assert metrics_harness.count(RELAY_WRITES_COUNTER_NAME, applied="false", result="ok") == 4
    assert (
        metrics_harness.count(RELAY_WRITES_COUNTER_NAME, applied="false", result="invalid_params")
        == 1
    )


@pytest.mark.asyncio
async def test_malformed_relay_stats_preserves_prior_persisted_totals(
    metrics_harness: _MetricsHarness,
) -> None:
    store = _FakeConversationStore({"conv_opted": {"extensions": [_GRANT]}})
    stream = _FakeSessionStream()
    persisted_obs: dict[str, Any] = {}

    # 1. Valid stats {stale: 3, invalid_params: 1} -> delta (3, 1).
    obs1 = {
        "extensions": {f"{_NS}/run_state": {"seq": 1, "value": {"step": 1}}},
        "extension_relay_stats": {"stale": 3, "invalid_params": 1},
    }
    res1 = apply_observation_patch(persisted_obs, obs1)
    await handle_root_observation_patch(
        store,  # type: ignore[arg-type]
        stream,
        root_id="conv_opted",
        native_epoch="epoch-1",
        operation_observation=obs1,
        applied_keys=res1,
        relay_stats_delta=getattr(res1, "relay_stats_delta", None),
    )

    # 2. Malformed {} and non-dict stats must NOT wipe previously persisted totals.
    for bad_stats in ({}, "invalid", {"stale": -1}):
        bad_obs = {"state": {"present": True, "value": "busy"}, "extension_relay_stats": bad_stats}
        bad_res = apply_observation_patch(persisted_obs, bad_obs)
        assert getattr(bad_res, "relay_stats_delta", None) is None
        assert persisted_obs["extension_relay_stats"] == {"stale": 3, "invalid_params": 1}
        await handle_root_observation_patch(
            store,  # type: ignore[arg-type]
            stream,
            root_id="conv_opted",
            native_epoch="epoch-1",
            operation_observation=bad_obs,
            applied_keys=bad_res,
            relay_stats_delta=getattr(bad_res, "relay_stats_delta", None),
        )

    # 3. Subsequent valid stats {stale: 4, invalid_params: 1} -> delta (1, 0), totals (4, 1).
    obs3 = {
        "extensions": {f"{_NS}/run_state": {"seq": 2, "value": {"step": 2}}},
        "extension_relay_stats": {"stale": 4, "invalid_params": 1},
    }
    res3 = apply_observation_patch(persisted_obs, obs3)
    assert getattr(res3, "relay_stats_delta", None) == {"stale": 1, "invalid_params": 0}
    await handle_root_observation_patch(
        store,  # type: ignore[arg-type]
        stream,
        root_id="conv_opted",
        native_epoch="epoch-1",
        operation_observation=obs3,
        applied_keys=res3,
        relay_stats_delta=getattr(res3, "relay_stats_delta", None),
    )
    assert metrics_harness.count(RELAY_WRITES_COUNTER_NAME, applied="false", result="ok") == 4
    assert (
        metrics_harness.count(RELAY_WRITES_COUNTER_NAME, applied="false", result="invalid_params")
        == 1
    )


@pytest.mark.asyncio
async def test_metrics_only_settings_lookup_failure_is_fail_open(
    metrics_harness: _MetricsHarness,
) -> None:
    class _BrokenSettingsStore:
        def get_acp_session_settings(self, session_id: str) -> dict[str, Any] | None:
            del session_id
            raise RuntimeError("transient db read error")

    store = _BrokenSettingsStore()
    stream = _FakeSessionStream()

    # Negotiation-only patch (no applied extension keys) fails open without raising.
    pub_neg = await handle_root_observation_patch(
        store,  # type: ignore[arg-type]
        stream,
        root_id="conv_opted",
        native_epoch="epoch-1",
        operation_observation={
            "extension_negotiation": {_NS: {"offered": [1], "acked": 1, "features": []}}
        },
        applied_keys=None,
    )
    assert pub_neg == 0

    # Stale-only extension patch (applied_keys empty) also fails open.
    pub_stale = await handle_root_observation_patch(
        store,  # type: ignore[arg-type]
        stream,
        root_id="conv_opted",
        native_epoch="epoch-1",
        operation_observation={"extensions": {f"{_NS}/run_state": {"seq": 1, "value": {}}}},
        applied_keys=[],
    )
    assert pub_stale == 0
    assert metrics_harness.snapshot() == {}

    # SSE-publishing patch (applied_keys non-empty) preserves existing error propagation.
    with pytest.raises(RuntimeError, match="transient db read error"):
        await handle_root_observation_patch(
            store,  # type: ignore[arg-type]
            stream,
            root_id="conv_opted",
            native_epoch="epoch-1",
            operation_observation={
                "extensions": {f"{_NS}/run_state": {"seq": 2, "value": {"a": 1}}}
            },
            applied_keys=[f"{_NS}/run_state"],
        )


def test_turn_failure_observer_all_b10_codes_dedup_and_reset(
    metrics_harness: _MetricsHarness,
) -> None:
    observer = TurnFailureObserver()

    # Every B10 code (built + section 3.6 aliases) is counted when emitted on response.failed,
    # and the trailing session.status(failed) in the same turn is deduped.
    for code in sorted(B10_TURN_FAILURE_CODES):
        observer.observe({"type": "response.in_progress", "response": {"id": f"resp_{code}"}})
        observer.observe({"type": "response.error", "error": {"code": code, "message": "err"}})
        observer.observe(
            {"type": "response.failed", "response": {"error": {"code": code, "message": "fail"}}}
        )
        # Inferred running status must NOT clear the dedup marker.
        observer.observe({"type": "session.status", "status": "running", "inferred": True})
        observer.observe(
            {
                "type": "session.status",
                "status": "failed",
                "error": {"code": code, "message": "fail"},
            }
        )

    # Setup-phase failure with only session.status(failed) (no prior response.failed) is counted.
    observer.observe(
        {
            "type": "session.status",
            "status": "failed",
            "error": {"code": "acp_extension_not_acknowledged", "message": "not acked"},
        }
    )

    # A real running status resets the marker so a second turn with the same code is counted.
    observer.observe({"type": "session.status", "status": "running"})
    observer.observe(
        {
            "type": "response.failed",
            "error": {"code": "acp_extension_delivery_failed", "message": "journal failed"},
        }
    )

    # Non-B10 errors are ignored.
    observer.observe(
        {
            "type": "response.failed",
            "response": {"error": {"code": "rate_limited", "message": "429"}},
        }
    )
    observer.observe(
        {
            "type": "session.status",
            "status": "failed",
            "error": {"code": "internal_error", "message": "500"},
        }
    )

    # acp_extension_delivery_failed normalizes to canonical acp_extension_relay_failed:
    # loop hit both codes once + extra delivery_failed turn -> relay_failed=3, delivery_failed=0.
    for code in B10_TURN_FAILURE_CODES:
        if code == "acp_extension_delivery_failed":
            expected = 0
        elif code == "acp_extension_relay_failed":
            expected = 3
        elif code == "acp_extension_not_acknowledged":
            expected = 2
        else:
            expected = 1
        assert metrics_harness.count(TURN_FAILURES_COUNTER_NAME, code=code) == expected

    # Negotiation outcome derivation from B10 codes:
    # not_acked: acp_extension_not_acknowledged (x2) + acp_extension_not_acked (x1) = 3
    # rejected: acp_extension_not_permitted (x1) + acp_extension_relay_unavailable (x1) = 2
    assert metrics_harness.count(NEGOTIATIONS_COUNTER_NAME, outcome="not_acked") == 3
    assert metrics_harness.count(NEGOTIATIONS_COUNTER_NAME, outcome="rejected") == 2


def test_journal_error_emits_acp_extension_relay_failed_counter(
    metrics_harness: _MetricsHarness,
) -> None:
    opted_policy = SessionExtensionPolicy(grants=(NamespaceGrant(namespace=_NS, majors=(1,)),))
    err = report_failure_executor_error(
        opted_policy,
        SessionReportJournalError("journal capacity exceeded"),
        default_message="fallback",
        default_retryable=True,
    )
    # Wire error code remains unchanged (no behavior change).
    assert err.code == "acp_extension_delivery_failed"

    observer = TurnFailureObserver()
    observer.observe({"type": "response.in_progress", "response": {"id": "resp_j1"}})
    observer.observe(
        {
            "type": "response.failed",
            "response": {"error": {"code": err.code, "message": err.message}},
        }
    )
    observer.observe(
        {
            "type": "session.status",
            "status": "failed",
            "error": {"code": err.code, "message": err.message},
        }
    )
    assert (
        metrics_harness.count(TURN_FAILURES_COUNTER_NAME, code="acp_extension_relay_failed") == 1
    )
    assert (
        metrics_harness.count(TURN_FAILURES_COUNTER_NAME, code="acp_extension_delivery_failed")
        == 0
    )


def test_elicitation_opened_and_settled_counters_and_dedup(
    metrics_harness: _MetricsHarness,
) -> None:
    conv_id = "conv_elicit"

    # Open + duplicate re-publish -> opened counted once.
    req_event = {
        "type": "response.elicitation_request",
        "elicitation_id": "elicit_acp_1",
        "params": {"mode": "form", "message": "Choose"},
    }
    pending_elicitations.record_publish(conv_id, req_event)
    pending_elicitations.record_publish(conv_id, req_event)
    assert metrics_harness.count(ELICITATION_OPENED_COUNTER_NAME) == 1

    # First resolve (e.g. server approval route) counts once; runner finally duplicate is ignored.
    resolved_event = {
        "type": "response.elicitation_resolved",
        "elicitation_id": "elicit_acp_1",
        "action": "accept",
    }
    pending_elicitations.record_publish(conv_id, resolved_event)
    pending_elicitations.record_publish(conv_id, resolved_event)
    assert metrics_harness.count(ELICITATION_RESOLVED_COUNTER_NAME, outcome="accept") == 1

    # Exercise all remaining bounded outcomes + fallback to "other".
    cases = [
        ("elicit_acp_2", {"action": "decline"}, "decline"),
        ("elicit_acp_3", {"action": "cancel"}, "cancel"),
        ("elicit_acp_4", {"reason": "unanswered"}, "unanswered"),
        ("elicit_acp_5", {"reason": "withdrawn"}, "withdrawn"),
        ("elicit_acp_6", {"reason": "agent_gone"}, "agent_gone"),
        ("elicit_acp_7", {"reason": "timeout"}, "timeout"),
        ("elicit_acp_8", {"reason": "unexpected_reason"}, "other"),
        ("elicit_acp_9", {}, "other"),
    ]
    for elicit_id, fields, expected_outcome in cases:
        pending_elicitations.record_publish(
            conv_id,
            {"type": "response.elicitation_request", "elicitation_id": elicit_id, "params": {}},
        )
        pending_elicitations.record_publish(
            conv_id,
            {"type": "response.elicitation_resolved", "elicitation_id": elicit_id, **fields},
        )
        assert (
            metrics_harness.count(ELICITATION_RESOLVED_COUNTER_NAME, outcome=expected_outcome) >= 1
        )

    assert metrics_harness.count(ELICITATION_OPENED_COUNTER_NAME) == 9
    assert metrics_harness.count(ELICITATION_RESOLVED_COUNTER_NAME, outcome="other") == 2

    # Standard non-ACP elicitations emit zero ACP counters.
    pending_elicitations.record_publish(
        conv_id,
        {"type": "response.elicitation_request", "elicitation_id": "elicit_std_1", "params": {}},
    )
    pending_elicitations.record_publish(
        conv_id,
        {
            "type": "response.elicitation_resolved",
            "elicitation_id": "elicit_std_1",
            "action": "accept",
        },
    )
    assert metrics_harness.count(ELICITATION_OPENED_COUNTER_NAME) == 9
    assert metrics_harness.count(ELICITATION_RESOLVED_COUNTER_NAME, outcome="accept") == 1


def test_elicitation_reconnect_ledger_republish_does_not_double_count(
    metrics_harness: _MetricsHarness,
) -> None:
    conv_id = "conv_elicit_reconnect"
    ledger = AcpElicitationLedger()
    req_event = {
        "type": "response.elicitation_request",
        "elicitation_id": "elicit_acp_reconnect_1",
        "params": {"mode": "form", "message": "Approve?"},
    }

    # Initial runner publish populates both ledger and server pending index.
    ledger.observe(conv_id, req_event)
    pending_elicitations.record_publish(conv_id, req_event)
    assert metrics_harness.count(ELICITATION_OPENED_COUNTER_NAME) == 1

    # Tunnel reconnect replays pending cards verbatim; opened must not double-count.
    republished = ledger.republish(
        lambda sid, ev: pending_elicitations.record_publish(sid, dict(ev))
    )
    assert republished == 1
    assert metrics_harness.count(ELICITATION_OPENED_COUNTER_NAME) == 1

    # 24h max-wait expiration settles with reason="unanswered" once and clears the ledger.
    resolved_event = {
        "type": "response.elicitation_resolved",
        "elicitation_id": "elicit_acp_reconnect_1",
        "action": "cancel",
        "reason": "unanswered",
    }
    ledger.observe(conv_id, resolved_event)
    pending_elicitations.record_publish(conv_id, resolved_event)
    assert ledger.pending(conv_id) == []
    assert metrics_harness.count(ELICITATION_RESOLVED_COUNTER_NAME, outcome="unanswered") == 1


def test_elicitation_dedup_across_server_verdict_then_reconnect_republish_then_runner_settle(
    metrics_harness: _MetricsHarness,
) -> None:
    conv_id = "conv_elicit_verdict_race"
    ledger = AcpElicitationLedger()
    req_event = {
        "type": "response.elicitation_request",
        "elicitation_id": "elicit_acp_race_1",
        "params": {"mode": "form", "message": "Confirm?"},
    }
    verdict_event = {
        "type": "response.elicitation_resolved",
        "elicitation_id": "elicit_acp_race_1",
        "action": "accept",
    }

    # 1. Initial request observed on runner ledger and server pending index.
    ledger.observe(conv_id, req_event)
    pending_elicitations.record_publish(conv_id, req_event)

    # 2. Server publishes verdict first (removes from _pending before runner sees it).
    pending_elicitations.record_publish(conv_id, verdict_event)
    assert pending_elicitations.lookup("elicit_acp_race_1", conversation_id=conv_id) is None

    # 3. Tunnel reconnect replays the card from the runner ledger (not in _pending anymore).
    republished = ledger.republish(
        lambda sid, ev: pending_elicitations.record_publish(sid, dict(ev))
    )
    assert republished == 1

    # 4. Runner finishes settling and publishes its own resolved event.
    ledger.observe(conv_id, verdict_event)
    pending_elicitations.record_publish(conv_id, verdict_event)

    # Neither opened nor resolved double-counts.
    assert metrics_harness.count(ELICITATION_OPENED_COUNTER_NAME) == 1
    assert metrics_harness.count(ELICITATION_RESOLVED_COUNTER_NAME, outcome="accept") == 1


@pytest.mark.asyncio
async def test_non_opted_session_emits_zero_counters(metrics_harness: _MetricsHarness) -> None:
    # 1. Non-opted session create (acp_extensions=None or empty list).
    assert (
        validate_create(
            acp_extensions=None,
            acp_config_options=None,
            agent_harness="acp:demo",
            launch_host=None,
        )
        is None
    )
    assert (
        validate_create(
            acp_extensions=[],
            acp_config_options=None,
            agent_harness="acp:demo",
            launch_host=None,
        )
        is None
    )

    # 2. Root observation patch without extension keys skips DB lookup entirely.
    store = _FakeConversationStore({"conv_plain": None})
    stream = _FakeSessionStream()
    await handle_root_observation_patch(
        store,  # type: ignore[arg-type]
        stream,
        root_id="conv_plain",
        native_epoch="epoch-1",
        operation_observation={"state": {"present": True, "value": "idle"}},
        applied_keys=None,
    )
    assert store.lookups == 0

    # Even if an observation patch carries extension keys on a non-opted session, emit nothing.
    await handle_root_observation_patch(
        store,  # type: ignore[arg-type]
        stream,
        root_id="conv_plain",
        native_epoch="epoch-1",
        operation_observation={
            "extensions": {f"{_NS}/run_state": {"seq": 1, "value": {"a": 1}}},
            "extension_negotiation": {_NS: {"offered": [1], "acked": 1, "features": []}},
            "extension_relay_stats": {"stale": 3, "invalid_params": 1},
        },
        applied_keys=[f"{_NS}/run_state"],
    )
    assert stream.events == []

    # 3. Ordinary non-B10 turn failure on stream observer.
    observer = TurnFailureObserver()
    observer.observe({"type": "response.in_progress", "response": {"id": "resp_1"}})
    observer.observe(
        {
            "type": "response.failed",
            "response": {"error": {"code": "upstream_error", "message": "boom"}},
        }
    )
    observer.observe(
        {
            "type": "session.status",
            "status": "failed",
            "error": {"code": "upstream_error", "message": "boom"},
        }
    )

    # 4. Standard (non-ACP) elicitation open + resolve.
    pending_elicitations.record_publish(
        "conv_plain",
        {"type": "response.elicitation_request", "elicitation_id": "elicit_plain_1", "params": {}},
    )
    pending_elicitations.record_publish(
        "conv_plain",
        {
            "type": "response.elicitation_resolved",
            "elicitation_id": "elicit_plain_1",
            "action": "accept",
        },
    )

    assert metrics_harness.snapshot() == {}


def test_otel_sdk_in_memory_metric_reader_integration() -> None:
    """Exercise the real OpenTelemetry SDK MeterProvider + InMemoryMetricReader when installed."""
    sdk_metrics = pytest.importorskip("opentelemetry.sdk.metrics")
    sdk_export = pytest.importorskip("opentelemetry.sdk.metrics.export")

    reader = sdk_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    try:
        recorder = AcpExtensionMetricsRecorder(provider.get_meter("omnigent.server.acp_extension"))
        recorder.record_negotiation_outcome("acked")
        recorder.record_relay_writes(applied=2, stale=1, invalid_params=1)
        recorder.record_turn_failure("acp_extension_relay_failed")
        recorder.record_elicitation_opened("elicit_acp_sdk_1")
        recorder.record_elicitation_settled("elicit_acp_sdk_1", {"action": "accept"})

        data = reader.get_metrics_data()
        assert data is not None
        observed: dict[str, dict[tuple[tuple[str, Any], ...], int]] = {}
        for rm in data.resource_metrics:
            for sm in rm.scope_metrics:
                for metric in sm.metrics:
                    points: dict[tuple[tuple[str, Any], ...], int] = {}
                    for dp in metric.data.data_points:
                        attrs = dict(dp.attributes or {})
                        assert set(attrs.keys()) <= _ALLOWED_ATTR_KEYS
                        points[tuple(sorted(attrs.items()))] = int(dp.value)
                    observed[metric.name] = points

        assert observed[NEGOTIATIONS_COUNTER_NAME][(("outcome", "acked"),)] == 1
        assert observed[RELAY_WRITES_COUNTER_NAME][(("applied", "true"), ("result", "ok"))] == 2
        assert observed[RELAY_WRITES_COUNTER_NAME][(("applied", "false"), ("result", "ok"))] == 1
        assert (
            observed[RELAY_WRITES_COUNTER_NAME][
                (("applied", "false"), ("result", "invalid_params"))
            ]
            == 1
        )
        assert observed[TURN_FAILURES_COUNTER_NAME][(("code", "acp_extension_relay_failed"),)] == 1
        assert observed[ELICITATION_OPENED_COUNTER_NAME][()] == 1
        assert observed[ELICITATION_RESOLVED_COUNTER_NAME][(("outcome", "accept"),)] == 1
    finally:
        provider.shutdown()
