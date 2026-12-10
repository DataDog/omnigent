"""Schema-v3 durable standard ACP report journal and adapter contracts."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
from omnigent.inner.acp_standard_subagents import (
    ACTION_FEATURES,
    REPORT_FEATURES,
    REPORT_PROTOCOL,
    REPORT_PROTOCOL_VERSION,
    acp_standard_report_source_id,
    acp_standard_tool_entity_id,
)
from omnigent.inner.executor import (
    ExecutorConfig,
    Message,
    MockExecutor,
    SessionReport,
    SessionReportSink,
    SessionReportStatus,
    TextChunk,
    ToolSpec,
    TurnComplete,
)
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
from omnigent.runtime.harnesses.session_reports import (
    SessionReportJournal,
    SessionReportJournalConflict,
    SessionReportJournalCorrupt,
    SessionReportJournalVersionMismatch,
)

_PARENT_SESSION_ID = "conv_standard_report_parent"
_SERVER_IDENTITY = "server-scope-test"
_SUBSCRIBER_GENERATION = "spawn-generation-one"
_NATIVE_EPOCH = "native-epoch-one"
_ROOT_NATIVE_SESSION_ID = "native-root-one"
_CONTEXT_GENERATION = "a" * 64
_OMITTED = object()


def _report(
    ingress_sequence: int,
    *,
    operation: dict[str, Any] | None = None,
    target: str = _ROOT_NATIVE_SESSION_ID,
) -> SessionReport:
    resolved_operation = operation or {"observation": {"state": "idle"}}
    return SessionReport(
        native_epoch=_NATIVE_EPOCH,
        ingress_sequence=ingress_sequence,
        source_id=acp_standard_report_source_id(
            _SERVER_IDENTITY, _PARENT_SESSION_ID, _NATIVE_EPOCH, ingress_sequence
        ),
        kind="observation.patch",
        data={
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": _PARENT_SESSION_ID,
            "context_generation": _CONTEXT_GENERATION,
            "root_native_session_id": _ROOT_NATIVE_SESSION_ID,
            "target_session_id": target,
            "parent_session_id": None,
            "operation": resolved_operation,
        },
    )


def _tool_references_report(
    ingress_sequence: int,
    *,
    call_id: str = "root-tool-reference-call",
    response_id: str | None = None,
    references: object = _OMITTED,
    action_origin: dict[str, Any] | None = None,
    kind: str = "tool.references",
) -> SessionReport:
    """Build a root tool-reference report, preserving omitted vs explicit references."""
    operation: dict[str, Any] = {
        "entity_id": acp_standard_tool_entity_id(call_id),
        "call_id": call_id,
    }
    if response_id is not None:
        operation["response_id"] = response_id
    if references is not _OMITTED:
        operation["references"] = references
    data: dict[str, Any] = {
        "server_identity": _SERVER_IDENTITY,
        "root_conversation_id": _PARENT_SESSION_ID,
        "context_generation": _CONTEXT_GENERATION,
        "root_native_session_id": _ROOT_NATIVE_SESSION_ID,
        "target_session_id": _ROOT_NATIVE_SESSION_ID,
        "parent_session_id": None,
        "operation": operation,
    }
    if action_origin is not None:
        data["_omnigent_action_origin"] = action_origin
    return SessionReport(
        native_epoch=_NATIVE_EPOCH,
        ingress_sequence=ingress_sequence,
        source_id=acp_standard_report_source_id(
            _SERVER_IDENTITY, _PARENT_SESSION_ID, _NATIVE_EPOCH, ingress_sequence
        ),
        kind=kind,
        data=data,
    )


def _journal(root: Path, *, generation: str = _SUBSCRIBER_GENERATION) -> SessionReportJournal:
    return SessionReportJournal(
        _PARENT_SESSION_ID,
        server_identity=_SERVER_IDENTITY,
        subscriber_generation=generation,
        root=root,
    )


def test_schema_v3_journal_replays_operations_and_acknowledges_only_exposed_prefix(
    tmp_path: Path,
) -> None:
    journal = _journal(tmp_path)
    journal.acquire_owner()
    assert journal.root_conversation_id == _PARENT_SESSION_ID
    journal.begin_native_epoch(_NATIVE_EPOCH)
    journal_id = journal.journal_id
    assert journal.identity_for_epoch(_NATIVE_EPOCH) == (journal_id, 1)
    journal.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)

    first = _report(1)
    second = _report(2, operation={"observation": {"usage": {"tokens": 3}}})
    first_result = journal.append(first)
    duplicate = journal.append(first)
    second_result = journal.append(second)

    assert first_result.inserted is True
    assert first_result.record.journal_id == journal_id
    assert first_result.record.epoch_ordinal == 1
    assert duplicate.inserted is False
    assert duplicate.record == first_result.record
    assert second_result.record.sequence == first_result.record.sequence + 1
    with pytest.raises(SessionReportJournalConflict, match="different report content"):
        journal.append(_report(1, operation={"observation": {"usage": {"tokens": 4}}}))
    with pytest.raises(SessionReportJournalConflict, match="contiguous"):
        journal.append(_report(4))

    first_page = journal.get_after(0, subscriber_generation=_SUBSCRIBER_GENERATION, limit=1)
    assert first_page.records == (first_result.record,)
    assert first_page.highest_sequence == second_result.record.sequence
    assert first_page.exposed_through == first_result.record.sequence
    assert first_page.more is True
    with pytest.raises(SessionReportJournalConflict, match="exposed"):
        journal.ack(second_result.record.sequence, subscriber_generation=_SUBSCRIBER_GENERATION)
    assert (
        journal.ack(first_result.record.sequence, subscriber_generation=_SUBSCRIBER_GENERATION)
        == 1
    )

    second_page = journal.get_after(1, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10)
    assert second_page.records == (second_result.record,)
    assert (
        journal.ack(second_result.record.sequence, subscriber_generation=_SUBSCRIBER_GENERATION)
        == 2
    )
    assert journal.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (2, 2)
    journal.close()

    replacement = _journal(tmp_path, generation="spawn-generation-two")
    replacement.acquire_owner()
    assert replacement.journal_id == journal_id
    assert replacement.epoch_ordinal(_NATIVE_EPOCH) == 1
    replacement.begin_native_epoch("native-epoch-two")
    assert replacement.epoch_ordinal("native-epoch-two") == 2
    replacement.bind_native_session("native-epoch-two", "native-root-two")
    pending = SessionReport(
        native_epoch="native-epoch-two",
        ingress_sequence=1,
        source_id=acp_standard_report_source_id(
            _SERVER_IDENTITY, _PARENT_SESSION_ID, "native-epoch-two", 1
        ),
        kind="observation.patch",
        data={
            "server_identity": _SERVER_IDENTITY,
            "root_conversation_id": _PARENT_SESSION_ID,
            "context_generation": _CONTEXT_GENERATION,
            "root_native_session_id": "native-root-two",
            "target_session_id": "native-root-two",
            "parent_session_id": None,
            "operation": {"observation": {"mode": "plan"}},
        },
    )
    appended = replacement.append(pending)
    assert appended.record.journal_id == journal_id
    assert appended.record.epoch_ordinal == 2
    replacement.close()

    replay = _journal(tmp_path, generation="spawn-generation-three")
    replay.acquire_owner()
    replayed_page = replay.get_after(0, subscriber_generation="spawn-generation-three")
    assert [record.source_id for record in replayed_page.records] == [pending.source_id]
    assert replayed_page.records[0].sequence == appended.record.sequence
    assert replayed_page.records[0].journal_id == journal_id
    assert replayed_page.records[0].epoch_ordinal == 2
    assert replay.append(pending).inserted is False
    replay.close()


def test_root_tool_reference_anchor_and_explicit_updates_replay_without_losing_presence(
    tmp_path: Path,
) -> None:
    """An identity anchor permits exact-value array updates with or without provenance."""
    journal = _journal(tmp_path)
    journal.acquire_owner()
    journal.begin_native_epoch(_NATIVE_EPOCH)
    journal.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)
    origin = {
        "token": "a" * 32,
        "agent": "worker-agent",
        "generation": "trusted-root-tool-generation",
    }
    anchor = _tool_references_report(
        1,
        response_id="original-root-response",
        action_origin=origin,
    )
    explicit_empty = _tool_references_report(2, references=[])
    explicit_array = _tool_references_report(
        3,
        references=["native-child-reference"],
        action_origin=origin,
    )

    first = journal.append(anchor)
    assert first.inserted is True
    assert journal.append(anchor).inserted is False
    empty_result = journal.append(explicit_empty)
    array_result = journal.append(explicit_array)
    assert empty_result.inserted is True
    assert array_result.inserted is True

    records = journal.get_after(
        0,
        subscriber_generation=_SUBSCRIBER_GENERATION,
        limit=10,
    ).records
    assert [record.kind for record in records] == [
        "tool.references",
        "tool.references",
        "tool.references",
    ]
    assert records[0].data["operation"]["response_id"] == "original-root-response"
    assert "references" not in records[0].data["operation"]
    assert records[0].data["_omnigent_action_origin"] == origin
    assert records[1].data["operation"]["references"] == []
    assert "_omnigent_action_origin" not in records[1].data
    assert records[2].data["operation"]["references"] == ["native-child-reference"]
    assert records[2].data["_omnigent_action_origin"] == origin
    journal.close()

    reopened = _journal(tmp_path, generation="spawn-generation-two")
    reopened.acquire_owner()
    replayed = reopened.get_after(
        0,
        subscriber_generation="spawn-generation-two",
        limit=10,
    ).records
    assert replayed == records
    assert reopened.append(anchor).inserted is False
    assert reopened.append(explicit_empty).inserted is False
    assert reopened.append(explicit_array).inserted is False
    reopened.close()


@pytest.mark.parametrize(
    "case",
    [
        "origin_on_unrelated_kind",
        "malformed_origin_on_explicit_references",
        "missing_origin_token",
        "unexpected_origin_field",
        "missing_anchor_response",
        "oversized_anchor_response",
    ],
)
def test_private_tool_origin_is_limited_to_well_formed_identity_only_root_anchor(
    tmp_path: Path,
    case: str,
) -> None:
    """Unrelated operations and malformed origins or anchors are rejected."""
    journal = _journal(tmp_path)
    journal.acquire_owner()
    journal.begin_native_epoch(_NATIVE_EPOCH)
    journal.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)
    origin = {
        "token": "a" * 32,
        "agent": "worker-agent",
        "generation": "trusted-root-tool-generation",
    }
    kind = "tool.references"
    response_id: str | None = "original-root-response"
    references: object = _OMITTED
    sequence = 1
    if case == "origin_on_unrelated_kind":
        kind = "entity.upsert"
    elif case == "malformed_origin_on_explicit_references":
        journal.append(
            _tool_references_report(
                1,
                response_id=response_id,
                action_origin=origin,
            )
        )
        sequence = 2
        references = ["native-child-reference"]
        origin = {**origin, "token": "b" * 31}
    elif case == "missing_origin_token":
        origin.pop("token")
    elif case == "unexpected_origin_field":
        origin["unexpected"] = "not-allowed"
    elif case == "missing_anchor_response":
        response_id = None
    elif case == "oversized_anchor_response":
        response_id = "r" * 65

    report = _tool_references_report(
        sequence,
        response_id=response_id,
        references=references,
        action_origin=origin,
        kind=kind,
    )
    try:
        with pytest.raises(ValueError):
            journal.append(report)
    finally:
        journal.close()


def test_epoch_ordinal_is_allocated_before_native_session_creation_and_survives_failure(
    tmp_path: Path,
) -> None:
    journal = _journal(tmp_path)
    journal.acquire_owner()

    journal.begin_native_epoch("native-session-create-failed")
    failed_ordinal = journal.epoch_ordinal("native-session-create-failed")
    journal.close()

    replacement = _journal(tmp_path, generation="spawn-generation-two")
    replacement.acquire_owner()
    replacement.begin_native_epoch("native-session-created-next")
    replacement.bind_native_session("native-session-created-next", "native-root-next")

    assert failed_ordinal == 1
    assert replacement.epoch_ordinal("native-session-create-failed") == 1
    assert replacement.epoch_ordinal("native-session-created-next") == 2
    replacement.close()


def test_schema_one_report_journal_is_rejected_without_reinterpretation(tmp_path: Path) -> None:
    journal = _journal(tmp_path)
    journal.acquire_owner()
    path = journal.path
    journal.close()
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "parent_session_id": _PARENT_SESSION_ID,
                "server_identity_hash": journal.server_identity_hash,
                "subscriber_generation": _SUBSCRIBER_GENERATION,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(SessionReportJournalVersionMismatch, match=r"schema 1.*schema 3"):
        _journal(tmp_path, generation="spawn-generation-two").acquire_owner()

    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 1


@pytest.mark.parametrize("field", ["journal_id", "next_epoch_ordinal"])
def test_schema_three_journal_requires_persisted_lineage_and_ordinal_metadata(
    tmp_path: Path, field: str
) -> None:
    journal = _journal(tmp_path)
    journal.acquire_owner()
    journal.begin_native_epoch(_NATIVE_EPOCH)
    path = journal.path
    journal.close()

    value = json.loads(path.read_text(encoding="utf-8"))
    value.pop(field)
    path.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(SessionReportJournalCorrupt):
        _journal(tmp_path, generation="spawn-generation-two").acquire_owner()


def test_true_journal_recreation_allocates_a_new_lineage_and_epoch_ordinal(
    tmp_path: Path,
) -> None:
    original = _journal(tmp_path)
    original.acquire_owner()
    original.begin_native_epoch(_NATIVE_EPOCH)
    old_journal_id = original.journal_id
    path = original.path
    original.close()
    path.unlink()

    recreated = _journal(tmp_path, generation="spawn-generation-two")
    recreated.acquire_owner()
    recreated.begin_native_epoch("native-epoch-recreated")

    assert recreated.journal_id != old_journal_id
    assert recreated.epoch_ordinal("native-epoch-recreated") == 1
    recreated.close()


class _NegotiatingExecutor(MockExecutor):
    def __init__(self) -> None:
        super().__init__()
        self.negotiation: tuple[tuple[str, ...], tuple[str, ...]] | None = None
        self.sink: SessionReportSink | None = None
        self.events: list[str] = []

    def supports_session_reports(self) -> bool:
        return True

    def enable_standard_subagents(
        self, report_features: tuple[str, ...], action_features: tuple[str, ...]
    ) -> None:
        self.events.append("enable")
        self.negotiation = (report_features, action_features)

    def bind_session_action_origin(
        self,
        token: str | None,
        agent: str | None,
        generation: str | None = None,
        context_generation: str | None = None,
        *,
        response_id: str | None = None,
    ) -> None:
        del token, agent, generation, context_generation, response_id

    def set_session_report_sink(self, sink: SessionReportSink) -> None:
        self.events.append("sink")
        self.sink = sink

    def session_report_status(self) -> SessionReportStatus:
        return SessionReportStatus(state="ready", prompt_started=False)

    async def run_turn(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system_prompt: str,
        config: ExecutorConfig | None = None,
    ) -> Any:
        del messages, tools, system_prompt, config
        if self.sink is None:
            raise AssertionError("the trusted v3 report journal must be bound before a turn")
        yield TurnComplete(response="ready")


@pytest.mark.asyncio
async def test_adapter_negotiates_report_v3_and_action_v2_before_injecting_sink(
    tmp_path: Path,
) -> None:
    from omnigent.runtime.harnesses._scaffold import TurnContext
    from omnigent.server.schemas import CreateResponseRequest

    executor = _NegotiatingExecutor()
    adapter = ExecutorAdapter(
        executor_factory=lambda: executor,
        session_key=_PARENT_SESSION_ID,
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity=_SERVER_IDENTITY,
        session_report_subscriber_generation=_SUBSCRIBER_GENERATION,
        session_report_root=tmp_path,
    )

    await adapter.on_startup(_PARENT_SESSION_ID)
    assert executor.events == []

    request = CreateResponseRequest(model="agent", input="hello")
    request._standard_acp_report_features = tuple(REPORT_FEATURES)
    request._standard_acp_action_features = tuple(ACTION_FEATURES)
    context = TurnContext(
        response_id="response-standard-report-negotiation",
        event_queue=asyncio.Queue(),
        cancelled=asyncio.Event(),
        session_id=_PARENT_SESSION_ID,
    )
    await adapter.run_turn(request, context)

    assert executor.events == ["enable", "sink"]
    assert executor.negotiation == (
        tuple(REPORT_FEATURES),
        tuple(ACTION_FEATURES),
    )
    assert adapter._session_report_journal is executor.sink
    assert adapter._session_report_journal.root_conversation_id == _PARENT_SESSION_ID
    assert REPORT_PROTOCOL == "acp-session-reports"
    assert REPORT_PROTOCOL_VERSION == 3
    await adapter.on_shutdown()


class _InterruptibleAcpExecutor(AcpExecutor):
    """Real AcpExecutor negotiation/sink contract with an in-process turn stub."""

    def __init__(
        self,
        *,
        epoch: str,
        session_id: str,
        block_until_cancelled: bool,
        acp_extensions: tuple[str, ...] = (),
        standard_subagents: bool = True,
    ) -> None:
        super().__init__(
            AcpAgentConfig(
                command="unused",
                acp_extensions=acp_extensions,
                standard_subagents=standard_subagents,
            )
        )
        self.epoch = epoch
        self.native_session_id = session_id
        self.block_until_cancelled = block_until_cancelled
        self.started = asyncio.Event()
        self.received_prompts: list[str] = []
        self.lifecycle: list[str] = []

    def enable_standard_subagents(
        self,
        report_features: Sequence[str],
        action_features: Sequence[str],
    ) -> None:
        self.lifecycle.append("enable")
        super().enable_standard_subagents(report_features, action_features)

    def set_session_report_sink(self, sink: SessionReportSink) -> None:
        self.lifecycle.append("sink")
        super().set_session_report_sink(sink)

    async def interrupt_session(self, session_key: str) -> bool:
        del session_key
        return True

    async def close_session(self, session_key: str) -> None:
        del session_key

    async def close(self) -> None:
        return None

    async def run_turn(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system_prompt: str,
        config: ExecutorConfig | None = None,
    ) -> Any:
        del tools, system_prompt, config
        for msg in messages:
            role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
            content = (
                msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
            )
            if role == "user" and isinstance(content, str):
                self.received_prompts.append(content)
        assert self._session_report_sink is not None
        self._native_epoch = self.epoch
        self._session_id = self.native_session_id
        self._session_report_sink.begin_native_epoch(self.epoch)
        self._session_report_sink.bind_native_session(self.epoch, self.native_session_id)
        self._session_report_sink.append(
            SessionReport(
                native_epoch=self.epoch,
                ingress_sequence=1,
                source_id=acp_standard_report_source_id(
                    _SERVER_IDENTITY, _PARENT_SESSION_ID, self.epoch, 1
                ),
                kind="observation.patch",
                data={
                    "server_identity": _SERVER_IDENTITY,
                    "root_conversation_id": _PARENT_SESSION_ID,
                    "context_generation": _CONTEXT_GENERATION,
                    "root_native_session_id": self.native_session_id,
                    "target_session_id": self.native_session_id,
                    "parent_session_id": None,
                    "operation": {"observation": {"state": f"epoch-{self.epoch}"}},
                },
            )
        )
        self.started.set()
        if self.block_until_cancelled:
            await asyncio.Future()
        yield TextChunk(text="AFTER")
        yield TurnComplete(response="AFTER")


@pytest.mark.asyncio
async def test_non_opted_acp_interrupt_re_enables_standard_subagents_on_followup(
    tmp_path: Path,
) -> None:
    from omnigent.runtime.harnesses._scaffold import TurnContext
    from omnigent.server.schemas import CreateResponseRequest

    executors: list[_InterruptibleAcpExecutor] = []

    def make_executor() -> _InterruptibleAcpExecutor:
        idx = len(executors) + 1
        instance = _InterruptibleAcpExecutor(
            epoch=f"native-epoch-{idx}",
            session_id=f"native-root-{idx}",
            block_until_cancelled=(idx == 1),
        )
        executors.append(instance)
        return instance

    adapter = ExecutorAdapter(
        executor_factory=make_executor,
        session_key=_PARENT_SESSION_ID,
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity=_SERVER_IDENTITY,
        session_report_subscriber_generation=_SUBSCRIBER_GENERATION,
        session_report_root=tmp_path,
    )
    await adapter.on_startup(_PARENT_SESSION_ID)
    assert len(executors) == 1

    def _make_request(prompt: str) -> CreateResponseRequest:
        req = CreateResponseRequest(model="agent", input=prompt)
        req._standard_acp_report_features = tuple(REPORT_FEATURES)
        req._standard_acp_action_features = tuple(ACTION_FEATURES)
        return req

    # Turn 1: negotiate standard subagents, record an epoch-1 report, then interrupt mid-turn.
    turn1_ctx = TurnContext(
        response_id="resp-turn-1",
        event_queue=asyncio.Queue(),
        cancelled=asyncio.Event(),
        session_id=_PARENT_SESSION_ID,
    )
    turn1_task = asyncio.create_task(adapter.run_turn(_make_request("sleep 60"), turn1_ctx))
    await asyncio.wait_for(executors[0].started.wait(), timeout=2.0)

    turn1_ctx.cancelled.set()
    turn1_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn1_task

    # Interrupt abandons the executor while keeping the report journal open.
    assert adapter._executor is None
    assert adapter._standard_subagents_negotiated is True

    # Capability probes between interrupt and follow-up must not 404 while the executor is absent.
    caps = await adapter.session_report_capabilities(_PARENT_SESSION_ID)
    assert caps is not None
    assert caps["protocol"] == REPORT_PROTOCOL
    assert caps["version"] == REPORT_PROTOCOL_VERSION
    assert caps["native_epoch"] is None
    assert caps["epoch_ordinal"] is None

    # Turn 2: follow-up rebuilds a fresh AcpExecutor, re-enables standard subagents before
    # attaching the existing report journal, delivers the prompt, and preserves report continuity.
    turn2_queue: asyncio.Queue[Any] = asyncio.Queue()
    turn2_ctx = TurnContext(
        response_id="resp-turn-2",
        event_queue=turn2_queue,
        cancelled=asyncio.Event(),
        session_id=_PARENT_SESSION_ID,
    )
    await adapter.run_turn(_make_request("Reply with AFTER"), turn2_ctx)

    assert len(executors) == 2
    rebuilt = executors[1]
    assert rebuilt.lifecycle == ["enable", "sink"]
    assert rebuilt._standard_subagents_enabled is True
    assert rebuilt._session_report_sink is adapter._session_report_journal
    assert "Reply with AFTER" in rebuilt.received_prompts

    deltas: list[str] = []
    while not turn2_queue.empty():
        item = turn2_queue.get_nowait()
        if getattr(item, "type", None) == "response.output_text.delta":
            deltas.append(item.delta)
    assert "".join(deltas) == "AFTER"

    # Both pre-interrupt (epoch 1) and post-interrupt (epoch 2) reports persist in order.
    page = await adapter.read_session_reports(
        _PARENT_SESSION_ID,
        after_sequence=0,
        subscriber_generation=_SUBSCRIBER_GENERATION,
        limit=10,
    )
    assert page is not None
    assert [(report.native_epoch, report.epoch_ordinal) for report in page.records] == [
        ("native-epoch-1", 1),
        ("native-epoch-2", 2),
    ]
    await adapter.on_shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("standard_subagents", [False, True])
async def test_opted_acp_interrupt_serves_detached_capabilities_for_resume(
    tmp_path: Path,
    standard_subagents: bool,
) -> None:
    from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE
    from omnigent.runtime.harnesses._scaffold import TurnContext
    from omnigent.server.schemas import CreateResponseRequest

    executors: list[_InterruptibleAcpExecutor] = []

    def make_executor() -> _InterruptibleAcpExecutor:
        instance = _InterruptibleAcpExecutor(
            epoch="native-epoch-1",
            session_id="native-root-1",
            block_until_cancelled=True,
            acp_extensions=("com.example/demo@1",),
            standard_subagents=standard_subagents,
        )
        executors.append(instance)
        return instance

    adapter = ExecutorAdapter(
        executor_factory=make_executor,
        session_key=_PARENT_SESSION_ID,
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity=_SERVER_IDENTITY,
        session_report_subscriber_generation=_SUBSCRIBER_GENERATION,
        session_report_root=tmp_path,
    )
    await adapter.on_startup(_PARENT_SESSION_ID)

    req = CreateResponseRequest(model="agent", input="sleep 60")
    req._standard_acp_report_features = (*REPORT_FEATURES, EXTENSION_RELAY_FEATURE)
    req._standard_acp_action_features = tuple(ACTION_FEATURES)
    req._acp_extensions = ("com.example/demo@1",)

    turn1_ctx = TurnContext(
        response_id="resp-opted-1",
        event_queue=asyncio.Queue(),
        cancelled=asyncio.Event(),
        session_id=_PARENT_SESSION_ID,
    )
    turn1_task = asyncio.create_task(adapter.run_turn(req, turn1_ctx))
    await asyncio.wait_for(executors[0].started.wait(), timeout=2.0)

    turn1_ctx.cancelled.set()
    turn1_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn1_task

    assert adapter._executor is None
    assert adapter._opted_epoch_seen is True
    caps = await adapter.session_report_capabilities(_PARENT_SESSION_ID)
    assert caps is not None
    assert caps["protocol"] == REPORT_PROTOCOL
    assert caps["version"] == REPORT_PROTOCOL_VERSION
    assert caps["native_epoch"] == "native-epoch-1"
    assert caps["epoch_ordinal"] == 1
    assert EXTENSION_RELAY_FEATURE in caps["features"]
    await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_opted_acp_in_flight_orphan_resync_serves_detached_capabilities_for_resume(
    tmp_path: Path,
) -> None:
    from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE
    from omnigent.runtime.harnesses._scaffold import TurnContext
    from omnigent.server.schemas import CreateResponseRequest

    executors: list[_InterruptibleAcpExecutor] = []

    def make_executor() -> _InterruptibleAcpExecutor:
        instance = _InterruptibleAcpExecutor(
            epoch="native-epoch-1",
            session_id="native-root-1",
            block_until_cancelled=True,
            acp_extensions=("com.example/demo@1",),
            standard_subagents=True,
        )
        executors.append(instance)
        return instance

    adapter = ExecutorAdapter(
        executor_factory=make_executor,
        session_key=_PARENT_SESSION_ID,
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity=_SERVER_IDENTITY,
        session_report_subscriber_generation=_SUBSCRIBER_GENERATION,
        session_report_root=tmp_path,
    )
    await adapter.on_startup(_PARENT_SESSION_ID)

    req = CreateResponseRequest(model="agent", input="sleep 60")
    req._standard_acp_report_features = (*REPORT_FEATURES, EXTENSION_RELAY_FEATURE)
    req._standard_acp_action_features = tuple(ACTION_FEATURES)
    req._acp_extensions = ("com.example/demo@1",)

    turn1_ctx = TurnContext(
        response_id="resp-opted-orphan-1",
        event_queue=asyncio.Queue(),
        cancelled=asyncio.Event(),
        session_id=_PARENT_SESSION_ID,
    )
    turn1_task = asyncio.create_task(adapter.run_turn(req, turn1_ctx))
    await asyncio.wait_for(executors[0].started.wait(), timeout=2.0)

    # Detach while the first opted standard_subagents=True turn is still in flight
    # (before run_turn cleanup sets _opted_epoch_seen); opted resume keeps v3 capabilities open.
    await adapter._maybe_resync_on_orphan(force=True)
    assert adapter._executor is None
    assert adapter._standard_subagents_negotiated is True
    assert adapter._opted_epoch_seen is False
    caps = await adapter.session_report_capabilities(_PARENT_SESSION_ID)
    assert caps is not None
    assert caps["protocol"] == REPORT_PROTOCOL
    assert caps["version"] == REPORT_PROTOCOL_VERSION
    assert caps["native_epoch"] == "native-epoch-1"
    assert caps["epoch_ordinal"] == 1
    assert EXTENSION_RELAY_FEATURE in caps["features"]

    turn1_ctx.cancelled.set()
    turn1_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn1_task
    await adapter.on_shutdown()


def test_journal_byte_exact_cache_invalidates_on_external_write_and_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Steady-state reads hit the byte-exact cache; external writes and tampering miss it."""
    from omnigent.runtime.harnesses.session_reports import SessionReportJournalFenced

    journal = _journal(tmp_path)
    journal.acquire_owner()
    journal.begin_native_epoch(_NATIVE_EPOCH)
    journal.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)
    journal.append(_report(1))

    validate_calls = 0
    real_validate = journal._validate_state

    def _counting_validate(state: Any) -> None:
        nonlocal validate_calls
        validate_calls += 1
        real_validate(state)

    monkeypatch.setattr(journal, "_validate_state", _counting_validate)

    # Cached reads must skip JSON/Pydantic parsing and _validate_state.
    assert journal.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (1, 0)
    highest, acked, jid, ordinal = journal.capabilities_snapshot(
        _NATIVE_EPOCH, subscriber_generation=_SUBSCRIBER_GENERATION
    )
    assert (highest, acked, ordinal) == (1, 0, 1)
    assert jid == journal.journal_id
    assert validate_calls == 0

    # A replacement owner writing on disk invalidates the old instance's cache and fences it.
    replacement = _journal(tmp_path, generation="spawn-generation-two")
    replacement.acquire_owner()
    with pytest.raises(SessionReportJournalFenced):
        journal.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION)
    assert validate_calls == 1

    # On-disk corruption is detected immediately on the replacement instance too.
    replacement.path.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(SessionReportJournalCorrupt):
        replacement.snapshot(subscriber_generation="spawn-generation-two")


def test_journal_cache_invalidates_before_mutation_so_failed_write_stays_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed write must never leave mutated state cached in memory."""
    import os

    from omnigent.runtime.harnesses.session_reports import SessionReportJournalError

    journal = _journal(tmp_path)
    journal.acquire_owner()
    journal.begin_native_epoch(_NATIVE_EPOCH)
    journal.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)
    for seq in range(1, 51):
        journal.append(_report(seq))
    assert journal.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (50, 0)

    def _fail_replace(_src: Any, _dst: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", _fail_replace)
    with pytest.raises(SessionReportJournalError):
        journal.append(_report(51))
    monkeypatch.undo()

    # The cache was invalidated before mutation, so the next read observes the
    # untouched on-disk state (50 records) and can continue appending sequence 51.
    assert journal.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (50, 0)
    appended = journal.append(_report(51))
    assert appended.record.sequence == 51
    assert journal.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (51, 0)


def test_journal_returned_records_isolate_nested_payload_mutations(tmp_path: Path) -> None:
    """Mutating nested fields on input or returned records cannot corrupt the cached state."""
    journal = _journal(tmp_path)
    journal.acquire_owner()
    journal.begin_native_epoch(_NATIVE_EPOCH)
    journal.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)

    report = _report(1, operation={"nested": {"status": "ok", "items": [1, 2]}})
    appended = journal.append(report)
    # Mutate both the caller-owned input report and the appended return value.
    report.data["operation"]["nested"]["status"] = "mutated-input"  # type: ignore[index]
    appended.record.data["operation"]["nested"]["items"].append(99)  # type: ignore[index]

    first_page = journal.get_after(0, subscriber_generation=_SUBSCRIBER_GENERATION)
    assert len(first_page.records) == 1
    assert first_page.records[0].data["operation"] == {"nested": {"status": "ok", "items": [1, 2]}}

    # Mutate a nested field on the returned record and verify the next get_after() stays clean.
    first_page.records[0].data["operation"]["nested"]["status"] = "corrupted"  # type: ignore[index]
    second_page = journal.get_after(0, subscriber_generation=_SUBSCRIBER_GENERATION)
    assert len(second_page.records) == 1
    assert second_page.records[0].data["operation"] == {
        "nested": {"status": "ok", "items": [1, 2]}
    }


def test_journal_concurrent_append_get_ack_and_capabilities_under_load(tmp_path: Path) -> None:
    """Concurrent append, get_after, ack, and capabilities_snapshot succeed without busy errors."""
    import concurrent.futures

    journal = _journal(tmp_path)
    journal.acquire_owner()
    journal.begin_native_epoch(_NATIVE_EPOCH)
    journal.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)
    total_reports = 40
    received: list[int] = []

    def _writer() -> None:
        for seq in range(1, total_reports + 1):
            journal.append(_report(seq, operation={"observation": {"seq": seq}}))

    def _reader_and_acker() -> None:
        cursor = 0
        while cursor < total_reports:
            page = journal.get_after(
                cursor, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10
            )
            if page.records:
                for rec in page.records:
                    received.append(rec.sequence)
                cursor = page.records[-1].sequence
                journal.ack(cursor, subscriber_generation=_SUBSCRIBER_GENERATION)

    def _capabilities_poller() -> None:
        for _ in range(40):
            highest, acked, _, ordinal = journal.capabilities_snapshot(
                _NATIVE_EPOCH, subscriber_generation=_SUBSCRIBER_GENERATION
            )
            assert ordinal == 1
            assert acked <= highest

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(_writer),
            pool.submit(_reader_and_acker),
            pool.submit(_capabilities_poller),
        ]
        for fut in futures:
            fut.result()

    assert received == list(range(1, total_reports + 1))
    assert journal.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (
        total_reports,
        total_reports,
    )


@pytest.mark.asyncio
async def test_get_session_reports_wakes_on_append_and_retries_transient_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /reports wakes promptly on append and retries transient Busy within wait_ms."""
    import time

    import httpx

    from omnigent.runtime.harnesses.session_reports import SessionReportJournalBusy

    adapter = ExecutorAdapter(
        executor_factory=lambda: _InterruptibleAcpExecutor(
            epoch=_NATIVE_EPOCH,
            session_id=_ROOT_NATIVE_SESSION_ID,
            block_until_cancelled=False,
            standard_subagents=True,
        ),
        session_key=_PARENT_SESSION_ID,
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity=_SERVER_IDENTITY,
        session_report_subscriber_generation=_SUBSCRIBER_GENERATION,
        session_report_root=tmp_path,
    )
    app = adapter.build()
    app.state.harness_auth_token = "test-token"
    app.state.conversation_id = _PARENT_SESSION_ID
    await adapter.on_startup(_PARENT_SESSION_ID)
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch(_NATIVE_EPOCH)
    journal.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://harness",
        headers={"Authorization": "Bearer test-token"},
    ) as client:
        # 1. Event-driven wakeup on in-process append during a 3s long-poll.
        async def _append_soon() -> None:
            await asyncio.sleep(0.05)
            await asyncio.to_thread(journal.append, _report(1))

        start = time.monotonic()
        writer_task = asyncio.create_task(_append_soon())
        resp = await client.get(
            f"/v1/sessions/{_PARENT_SESSION_ID}/reports",
            params={
                "after": 0,
                "subscriber_generation": _SUBSCRIBER_GENERATION,
                "wait_ms": 3000,
            },
        )
        await writer_task
        elapsed = time.monotonic() - start
        assert resp.status_code == 200
        assert [r["sequence"] for r in resp.json()["records"]] == [1]
        assert elapsed < 0.8

        # 2. Transient SessionReportJournalBusy retries inside wait_ms and succeeds.
        journal.append(_report(2))
        real_read = adapter.read_session_reports
        attempts = 0

        async def _flaky_read(*args: Any, **kwargs: Any) -> Any:
            nonlocal attempts
            attempts += 1
            if attempts <= 2:
                raise SessionReportJournalBusy("lock held transiently")
            return await real_read(*args, **kwargs)

        monkeypatch.setattr(adapter, "read_session_reports", _flaky_read)
        resp_retry = await client.get(
            f"/v1/sessions/{_PARENT_SESSION_ID}/reports",
            params={
                "after": 1,
                "subscriber_generation": _SUBSCRIBER_GENERATION,
                "wait_ms": 1000,
            },
        )
        assert resp_retry.status_code == 200
        assert [r["sequence"] for r in resp_retry.json()["records"]] == [2]
        assert attempts == 3

        # 3. Persistent Busy with wait_ms=0 still returns HTTP 503 report_journal_busy.
        async def _always_busy(*_args: Any, **_kwargs: Any) -> Any:
            raise SessionReportJournalBusy("lock held")

        monkeypatch.setattr(adapter, "read_session_reports", _always_busy)
        resp_503 = await client.get(
            f"/v1/sessions/{_PARENT_SESSION_ID}/reports",
            params={
                "after": 2,
                "subscriber_generation": _SUBSCRIBER_GENERATION,
                "wait_ms": 0,
            },
        )
        assert resp_503.status_code == 503
        assert resp_503.json() == {"error": "report_journal_busy"}

        # 4. Held FileLock with wait_ms=100 returns 503 promptly near wait_ms (not 5s).
        monkeypatch.undo()
        from filelock import FileLock

        lock_path = str(journal.path) + ".lock"
        with FileLock(lock_path, timeout=1.0):
            start_busy = time.monotonic()
            resp_held = await client.get(
                f"/v1/sessions/{_PARENT_SESSION_ID}/reports",
                params={
                    "after": 2,
                    "subscriber_generation": _SUBSCRIBER_GENERATION,
                    "wait_ms": 100,
                },
            )
            held_elapsed = time.monotonic() - start_busy
        assert resp_held.status_code == 503
        assert resp_held.json() == {"error": "report_journal_busy"}
        assert held_elapsed < 1.0

        # 5. A separate SessionReportJournal instance appending mid-poll is returned
        # within the same long-poll via the final disk check at deadline.
        external_writer = _journal(tmp_path)

        async def _external_append() -> None:
            await asyncio.sleep(0.05)
            await asyncio.to_thread(external_writer.append, _report(3))

        ext_task = asyncio.create_task(_external_append())
        resp_ext = await client.get(
            f"/v1/sessions/{_PARENT_SESSION_ID}/reports",
            params={
                "after": 2,
                "subscriber_generation": _SUBSCRIBER_GENERATION,
                "wait_ms": 300,
            },
        )
        await ext_task
        assert resp_ext.status_code == 200
        assert [r["sequence"] for r in resp_ext.json()["records"]] == [3]

    await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_acp_executor_call_report_sink_retries_transient_busy_without_skipping_sequence(
    tmp_path: Path,
) -> None:
    """Transient SessionReportJournalBusy in _append_standard_report retries cleanly."""
    from omnigent.inner.acp_standard_subagents import AcpSessionReportIdentity
    from omnigent.runtime.harnesses.session_reports import SessionReportJournalBusy

    journal = _journal(tmp_path)
    journal.acquire_owner()
    journal.begin_native_epoch(_NATIVE_EPOCH)
    journal.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)

    attempts = 0
    real_append = journal.append

    def _flaky_append(report: SessionReport) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise SessionReportJournalBusy("transient lock contention")
        return real_append(report)

    journal.append = _flaky_append  # type: ignore[method-assign]

    executor = AcpExecutor(AcpAgentConfig(command="true"))
    executor.enable_standard_subagents(REPORT_FEATURES, ACTION_FEATURES)
    executor.set_session_report_sink(journal)
    identity = AcpSessionReportIdentity(
        server_identity=_SERVER_IDENTITY,
        root_conversation_id=_PARENT_SESSION_ID,
        native_epoch=_NATIVE_EPOCH,
        context_generation=_CONTEXT_GENERATION,
        root_native_session_id=_ROOT_NATIVE_SESSION_ID,
        target_session_id=_ROOT_NATIVE_SESSION_ID,
        parent_session_id=None,
    )

    source_id = await executor._append_standard_report(
        identity, "observation.patch", {"observation": {"state": "running"}}
    )
    assert source_id
    assert attempts == 3
    assert executor._report_failure is None
    page = journal.get_after(0, subscriber_generation=_SUBSCRIBER_GENERATION)
    assert len(page.records) == 1
    assert page.records[0].ingress_sequence == 1
