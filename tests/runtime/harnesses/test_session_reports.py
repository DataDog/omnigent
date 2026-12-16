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
    """Failed delta appends and failed compaction replaces never leave mutated state cached."""
    import os

    import omnigent.runtime.harnesses.session_reports as sr_mod
    from omnigent.runtime.harnesses.session_reports import SessionReportJournalError

    journal = _journal(tmp_path)
    journal.acquire_owner()
    journal.begin_native_epoch(_NATIVE_EPOCH)
    journal.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)
    for seq in range(1, 51):
        journal.append(_report(seq))
    assert journal.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (50, 0)

    # 1. Failed delta append rolls back partial bytes and keeps cache clean.
    real_fsync = os.fsync
    failed_once = False

    def _fail_delta_fsync(fd: int) -> None:
        nonlocal failed_once
        if not failed_once:
            failed_once = True
            raise OSError("disk full on delta")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _fail_delta_fsync)
    with pytest.raises(SessionReportJournalError):
        journal.append(_report(51))
    monkeypatch.undo()

    assert journal.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (50, 0)
    appended = journal.append(_report(51))
    assert appended.record.sequence == 51
    assert journal.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (51, 0)

    # 2. Failed compaction os.replace keeps cache and on-disk state untouched.
    def _fail_replace(_src: Any, _dst: Any) -> None:
        raise OSError("disk full on compact")

    monkeypatch.setattr(sr_mod, "_COMPACT_MAX_DELTA_RECORDS", 1)
    monkeypatch.setattr(os, "replace", _fail_replace)
    with pytest.raises(SessionReportJournalError):
        journal.append(_report(52))
    monkeypatch.undo()

    assert journal.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (51, 0)
    appended52 = journal.append(_report(52))
    assert appended52.record.sequence == 52
    assert journal.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (52, 0)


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


def _seed_large_v3_journal(journal: SessionReportJournal, *, count: int = 4000) -> int:
    """Populate a pure single-file schema v3 snapshot with *count* acknowledged tombstones."""
    journal.acquire_owner()
    raw = json.loads(journal.path.read_text(encoding="utf-8"))
    journal_id = raw["journal_id"]
    seen_sources: dict[str, dict[str, Any]] = {}
    for seq in range(1, count + 1):
        report = _report(seq)
        source_key = SessionReportJournal._source_key(_NATIVE_EPOCH, report.source_id)
        payload_hash = SessionReportJournal._payload_hash(
            journal_id,
            1,
            _NATIVE_EPOCH,
            seq,
            report.source_id,
            report.kind,
            report.data,
        )
        seen_sources[source_key] = {
            "sequence": seq,
            "payload_hash": payload_hash,
            "native_epoch": _NATIVE_EPOCH,
            "ingress_sequence": seq,
            "source_id": report.source_id,
        }
    raw["next_epoch_ordinal"] = 2
    raw["next_sequence"] = count + 1
    raw["acknowledged_sequence"] = count
    raw["exposed_sequence"] = count
    raw["reports"] = []
    raw["seen_sources"] = seen_sources
    raw["native_epochs"] = {
        _NATIVE_EPOCH: {
            "epoch_ordinal": 1,
            "native_session_id": _ROOT_NATIVE_SESSION_ID,
            "context_generation": _CONTEXT_GENERATION,
            "next_ingress_sequence": count + 1,
        }
    }
    journal.path.with_suffix(".delta.jsonl").unlink(missing_ok=True)
    journal.path.write_text(json.dumps(raw) + "\n", encoding="utf-8")
    journal._invalidate_cache()
    return journal.path.stat().st_size


def test_large_journal_incremental_writes_are_o_delta_and_stay_responsive_under_contention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Incremental mutations on a multi-MB journal write O(delta) bytes and avoid busy stalls."""
    import concurrent.futures
    import os

    journal = _journal(tmp_path)
    base_size = _seed_large_v3_journal(journal, count=4000)
    assert base_size > 1_000_000
    assert journal.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (4000, 4000)

    base_ino = journal.path.stat().st_ino
    snapshot_bytes_written = 0
    real_fdopen = os.fdopen

    class _CountingStream:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def write(self, data: bytes) -> int:
            nonlocal snapshot_bytes_written
            written = self._inner.write(data)
            snapshot_bytes_written += len(data)
            return written

        def __enter__(self) -> _CountingStream:
            self._inner.__enter__()
            return self

        def __exit__(self, *args: Any) -> Any:
            return self._inner.__exit__(*args)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    def _counting_fdopen(fd: int, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        stream = real_fdopen(fd, mode, *args, **kwargs)
        if "w" in mode or "a" in mode:
            return _CountingStream(stream)
        return stream

    monkeypatch.setattr(os, "fdopen", _counting_fdopen)
    delta_path = journal.path.with_suffix(".delta.jsonl")
    delta_before = delta_path.stat().st_size if delta_path.exists() else 0

    for seq in range(4001, 4011):
        res = journal.append(_report(seq, operation={"observation": {"seq": seq}}))
        assert res.inserted is True
        assert res.record.sequence == seq
        page = journal.get_after(seq - 1, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10)
        assert [rec.sequence for rec in page.records] == [seq]
        assert journal.ack(seq, subscriber_generation=_SUBSCRIBER_GENERATION) == seq

    monkeypatch.undo()
    delta_after = delta_path.stat().st_size if delta_path.exists() else 0
    total_written = snapshot_bytes_written + max(0, delta_after - delta_before)

    assert journal.path.stat().st_ino == base_ino
    assert total_written < base_size // 10, (
        f"expected O(delta) writes (< {base_size // 10} B), got {total_written} B "
        f"(base snapshot {base_size} B)"
    )

    reopened = _journal(tmp_path)
    assert reopened.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (4010, 4010)
    assert reopened.epoch_next_ingress_sequence(_NATIVE_EPOCH) == 4011
    reopened.close()

    # Concurrent append, get_after, ack, and capabilities_snapshot on the large journal.
    received: list[int] = []

    def _writer() -> None:
        for seq in range(4011, 4031):
            journal.append(_report(seq, operation={"observation": {"seq": seq}}))

    def _reader_and_acker() -> None:
        cursor = 4010
        while cursor < 4030:
            page = journal.get_after(
                cursor, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10
            )
            if page.records:
                for rec in page.records:
                    received.append(rec.sequence)
                cursor = page.records[-1].sequence
                journal.ack(cursor, subscriber_generation=_SUBSCRIBER_GENERATION)

    def _capabilities_poller() -> None:
        for _ in range(30):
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

    assert received == list(range(4011, 4031))
    assert journal.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (4030, 4030)
    journal.close()


@pytest.mark.asyncio
async def test_acp_executor_degrades_on_persistent_busy_buffers_fifo_and_recovers(
    tmp_path: Path,
) -> None:
    """Persistent SessionReportJournalBusy buffers FIFO reports and surfaces degraded status."""
    from omnigent.inner.acp_standard_subagents import AcpSessionReportIdentity
    from omnigent.runtime.harnesses.session_reports import SessionReportJournalBusy

    journal = _journal(tmp_path)
    journal.acquire_owner()
    journal.begin_native_epoch(_NATIVE_EPOCH)
    journal.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)

    busy = True
    real_append = journal.append

    def _gated_append(report: SessionReport) -> Any:
        if busy:
            raise SessionReportJournalBusy("persistent lock contention")
        return real_append(report)

    journal.append = _gated_append  # type: ignore[method-assign]

    executor = AcpExecutor(AcpAgentConfig(command="true"))
    executor.enable_standard_subagents(REPORT_FEATURES, ACTION_FEATURES)
    executor.set_session_report_sink(journal)
    executor._session_reports_negotiated = True
    executor._native_epoch = _NATIVE_EPOCH
    executor._session_id = _ROOT_NATIVE_SESSION_ID
    executor._native_context_generation = _CONTEXT_GENERATION
    executor._report_sink_busy_retry_delays = (0.01, 0.01)  # type: ignore[attr-defined]
    executor._buffered_report_flush_backoff_s = (0.02, 0.02)  # type: ignore[attr-defined]

    identity = AcpSessionReportIdentity(
        server_identity=_SERVER_IDENTITY,
        root_conversation_id=_PARENT_SESSION_ID,
        native_epoch=_NATIVE_EPOCH,
        context_generation=_CONTEXT_GENERATION,
        root_native_session_id=_ROOT_NATIVE_SESSION_ID,
        target_session_id=_ROOT_NATIVE_SESSION_ID,
        parent_session_id=None,
    )

    try:
        source_ids = [
            await executor._append_standard_report(
                identity, "observation.patch", {"observation": {"step": idx}}
            )
            for idx in (1, 2, 3)
        ]
        assert all(source_ids)
        assert len(set(source_ids)) == 3
        assert executor._report_failure is None
        assert executor._report_failure_shutdown_task is None
        status = executor.session_report_status()
        assert status is not None
        assert status.state == "degraded"
        assert status.error

        # Still buffered while busy.
        assert journal.get_after(0, subscriber_generation=_SUBSCRIBER_GENERATION).records == ()

        # Release contention and wait for background flush to drain in FIFO order.
        busy = False
        for _ in range(100):
            cur = executor.session_report_status()
            if cur is not None and cur.state == "active":
                break
            await asyncio.sleep(0.02)

        recovered = executor.session_report_status()
        assert recovered is not None
        assert recovered.state == "active"
        assert recovered.error is None

        page = journal.get_after(0, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10)
        assert [rec.ingress_sequence for rec in page.records] == [1, 2, 3]
        assert [rec.source_id for rec in page.records] == source_ids
        assert [rec.data["operation"]["observation"]["step"] for rec in page.records] == [1, 2, 3]

        fourth = await executor._append_standard_report(
            identity, "observation.patch", {"observation": {"step": 4}}
        )
        assert fourth
        page2 = journal.get_after(3, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10)
        assert [rec.ingress_sequence for rec in page2.records] == [4]
    finally:
        await executor.close()
        journal.close()


@pytest.mark.asyncio
async def test_acp_executor_busy_buffer_full_tail_drop_relay_and_non_busy_fail_closed(
    tmp_path: Path,
) -> None:
    """Buffer-full tail-drop stays contiguous; relay stays retryable; fatal errors fail closed."""
    from omnigent.inner.acp_standard_subagents import AcpSessionReportIdentity
    from omnigent.runtime.harnesses.session_reports import (
        SessionReportJournalBusy,
        SessionReportJournalCapacity,
        SessionReportJournalFenced,
    )

    journal = _journal(tmp_path)
    journal.acquire_owner()
    journal.begin_native_epoch(_NATIVE_EPOCH)
    journal.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)

    busy = True
    real_append = journal.append

    def _gated_append(report: SessionReport) -> Any:
        if busy:
            raise SessionReportJournalBusy("lock held")
        return real_append(report)

    journal.append = _gated_append  # type: ignore[method-assign]

    executor = AcpExecutor(AcpAgentConfig(command="true"))
    executor.enable_standard_subagents(REPORT_FEATURES, ACTION_FEATURES)
    executor.set_session_report_sink(journal)
    executor._session_reports_negotiated = True
    executor._native_epoch = _NATIVE_EPOCH
    executor._session_id = _ROOT_NATIVE_SESSION_ID
    executor._native_context_generation = _CONTEXT_GENERATION
    executor._report_sink_busy_retry_delays = (0.01,)  # type: ignore[attr-defined]
    executor._buffered_report_flush_backoff_s = (0.05,)  # type: ignore[attr-defined]
    executor._max_buffered_reports = 2  # type: ignore[attr-defined]

    identity = AcpSessionReportIdentity(
        server_identity=_SERVER_IDENTITY,
        root_conversation_id=_PARENT_SESSION_ID,
        native_epoch=_NATIVE_EPOCH,
        context_generation=_CONTEXT_GENERATION,
        root_native_session_id=_ROOT_NATIVE_SESSION_ID,
        target_session_id=_ROOT_NATIVE_SESSION_ID,
        parent_session_id=None,
    )

    try:
        s1 = await executor._append_standard_report(
            identity, "observation.patch", {"observation": {"n": 1}}
        )
        s2 = await executor._append_standard_report(
            identity, "observation.patch", {"observation": {"n": 2}}
        )
        dropped = await executor._append_standard_report(
            identity, "observation.patch", {"observation": {"n": 3}}
        )
        assert s1 and s2
        assert dropped == ""
        assert executor._report_failure is None
        degraded = executor.session_report_status()
        assert degraded is not None
        assert degraded.state == "degraded"
        assert degraded.error and "dropped" in degraded.error.lower()

        # Relay path (latch_on_failure=False) still raises retryable Busy without skipping seq.
        with pytest.raises(SessionReportJournalBusy):
            await executor._append_standard_report(
                identity,
                "observation.patch",
                {"observation": {"relay": True}},
                latch_on_failure=False,
            )
        assert executor._report_failure is None

        # Once unblocked, relay call flushes buffered reports first and appends contiguously.
        busy = False
        relay_src = await executor._append_standard_report(
            identity,
            "observation.patch",
            {"observation": {"relay": True}},
            latch_on_failure=False,
        )
        assert relay_src
        page = journal.get_after(0, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10)
        assert [rec.ingress_sequence for rec in page.records] == [1, 2, 3]
        assert [rec.data["operation"]["observation"] for rec in page.records] == [
            {"n": 1},
            {"n": 2},
            {"relay": True},
        ]

        # Non-busy journal errors still fail closed.
        for error_cls in (
            SessionReportJournalCapacity,
            SessionReportJournalFenced,
            SessionReportJournalCorrupt,
        ):
            fail_exec = AcpExecutor(AcpAgentConfig(command="true"))
            fail_exec.enable_standard_subagents(REPORT_FEATURES, ACTION_FEATURES)
            fail_exec.set_session_report_sink(journal)
            fail_exec._session_reports_negotiated = True
            fail_exec._native_epoch = _NATIVE_EPOCH
            fail_exec._session_id = _ROOT_NATIVE_SESSION_ID
            fail_exec._native_context_generation = _CONTEXT_GENERATION

            def _raise_fatal(_report: SessionReport, _cls: type[Exception] = error_cls) -> Any:
                raise _cls("fatal journal error")

            journal.append = _raise_fatal  # type: ignore[method-assign]
            try:
                with pytest.raises(error_cls):
                    await fail_exec._append_standard_report(
                        identity, "observation.patch", {"observation": {"fatal": True}}
                    )
                assert isinstance(fail_exec._report_failure, error_cls)
                fail_status = fail_exec.session_report_status()
                assert fail_status is not None and fail_status.state == "failed"
            finally:
                await fail_exec.close()
    finally:
        await executor.close()
        journal.close()


@pytest.mark.asyncio
async def test_record_transport_diagnostic_resyncs_on_sequence_conflict_and_is_idempotent(
    tmp_path: Path,
) -> None:
    """Transport-loss recording resyncs drifted sequences and deduplicates repeat calls."""
    from omnigent.inner.acp_executor import _StandardSessionAssociation

    journal = _journal(tmp_path)
    journal.acquire_owner()
    journal.begin_native_epoch(_NATIVE_EPOCH)
    journal.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)
    journal.append(_report(1))
    journal.append(_report(2))

    executor = AcpExecutor(AcpAgentConfig(command="true"))
    executor.enable_standard_subagents(REPORT_FEATURES, ACTION_FEATURES)
    executor.set_session_report_sink(journal)
    executor._session_reports_negotiated = True
    executor._native_epoch = _NATIVE_EPOCH
    executor._session_id = _ROOT_NATIVE_SESSION_ID
    executor._native_context_generation = _CONTEXT_GENERATION
    # Executor sequence is behind durable journal (1 vs durable next 3).
    executor._next_ingress_sequence = 1
    executor._standard_associations["child-1"] = _StandardSessionAssociation(
        parent_session_id=_ROOT_NATIVE_SESSION_ID,
        association_source_id="src-1",
        origin=None,
    )
    executor._standard_associations["child-2"] = _StandardSessionAssociation(
        parent_session_id=_ROOT_NATIVE_SESSION_ID,
        association_source_id="src-2",
        origin=None,
    )

    try:
        await executor._record_transport_diagnostic("unconfirmed", "stdout_reader_error")
        assert executor._report_failure is None
        page = journal.get_after(0, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10)
        diag_records = page.records[2:]
        assert [rec.ingress_sequence for rec in diag_records] == [3, 4]
        assert [rec.data["target_session_id"] for rec in diag_records] == ["child-1", "child-2"]
        assert all(
            rec.data["operation"]["observation"]["transport"]
            == {"state": "unconfirmed", "reason": "stdout_reader_error"}
            for rec in diag_records
        )

        # Second call with the same diagnostic is an idempotent no-op.
        await executor._record_transport_diagnostic("unconfirmed", "stdout_reader_error")
        assert executor._report_failure is None
        assert journal.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (4, 0)

        # Executor sequence ahead of durable journal (10 vs durable next 5).
        executor._next_ingress_sequence = 10
        await executor._record_transport_diagnostic("disconnected", "stdout_eof")
        assert executor._report_failure is None
        page2 = journal.get_after(4, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10)
        assert [rec.ingress_sequence for rec in page2.records] == [5, 6]
        assert [rec.data["target_session_id"] for rec in page2.records] == ["child-1", "child-2"]
    finally:
        await executor.close()
        journal.close()


def test_journal_legacy_v3_migration_compaction_and_stale_delta_crash_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing single-file v3 journals migrate seamlessly, compact, and recover stale deltas."""
    import omnigent.runtime.harnesses.session_reports as sr_mod

    # 1. Start from a pure single-file schema v3 snapshot (no .delta.jsonl sibling).
    journal = _journal(tmp_path)
    _seed_large_v3_journal(journal, count=20)
    delta_path = journal.path.with_suffix(".delta.jsonl")
    assert not delta_path.exists()
    journal.close()

    # Reopen, append/expose/ack via delta log, and verify fresh instance replay.
    live = _journal(tmp_path)
    live.append(_report(21, operation={"observation": {"v": 21}}))
    live.append(_report(22, operation={"observation": {"v": 22}}))
    page = live.get_after(20, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10)
    assert [rec.sequence for rec in page.records] == [21, 22]
    assert live.ack(21, subscriber_generation=_SUBSCRIBER_GENERATION) == 21
    assert delta_path.exists()
    stale_delta_bytes = delta_path.read_bytes()
    assert stale_delta_bytes

    reopened = _journal(tmp_path)
    assert reopened.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (22, 21)
    replayed = reopened.get_after(21, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10)
    assert [rec.sequence for rec in replayed.records] == [22]
    reopened.close()

    # 2. Trigger compaction via threshold and verify .delta.jsonl is cleaned up and .json is v3.
    monkeypatch.setattr(sr_mod, "_COMPACT_MAX_DELTA_RECORDS", 5)
    live.ack(22, subscriber_generation=_SUBSCRIBER_GENERATION)
    assert not delta_path.exists()
    compacted_json = json.loads(journal.path.read_text(encoding="utf-8"))
    assert compacted_json["schema_version"] == 3
    assert compacted_json["next_sequence"] == 23
    assert compacted_json["acknowledged_sequence"] == 22
    monkeypatch.undo()
    live.close()

    # 3. Simulate crash between snapshot os.replace and delta unlink: restore stale delta file
    # carrying the pre-compaction base fingerprint and same journal_id.
    delta_path.write_bytes(stale_delta_bytes)
    recovered = _journal(tmp_path)
    assert recovered.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (22, 22)
    # Next write succeeds and replaces/cleans the stale delta cleanly.
    recovered.append(_report(23, operation={"observation": {"v": 23}}))
    rec_page = recovered.get_after(22, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10)
    assert [rec.sequence for rec in rec_page.records] == [23]
    recovered.ack(23, subscriber_generation=_SUBSCRIBER_GENERATION)
    assert recovered.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (23, 23)
    recovered.close()

    # 4. Compaction near max_journal_bytes reclaims acknowledged delta payloads before rejecting.
    small_root = tmp_path / "tight"
    tight = SessionReportJournal(
        _PARENT_SESSION_ID,
        server_identity=_SERVER_IDENTITY,
        subscriber_generation=_SUBSCRIBER_GENERATION,
        root=small_root,
        max_journal_bytes=16 * 1024,
    )
    tight.acquire_owner()
    tight.begin_native_epoch(_NATIVE_EPOCH)
    tight.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)
    for seq in range(1, 12):
        tight.append(_report(seq, operation={"observation": {"blob": "x" * 1800}}))
        tight.get_after(seq - 1, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10)
        tight.ack(seq, subscriber_generation=_SUBSCRIBER_GENERATION)
    assert tight.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (11, 11)
    tight.close()


def test_journal_recovers_from_torn_trailing_delta_write_and_still_rejects_corrupt_complete_lines(
    tmp_path: Path,
) -> None:
    """Unterminated trailing delta bytes are ignored on load and truncated before next append."""
    journal = _journal(tmp_path)
    journal.acquire_owner()
    journal.begin_native_epoch(_NATIVE_EPOCH)
    journal.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)
    journal.append(_report(1, operation={"observation": {"v": 1}}))
    delta_path = journal.path.with_suffix(".delta.jsonl")
    assert delta_path.exists()
    valid_prefix = delta_path.read_bytes()

    # Append a torn (unterminated) partial JSON fragment simulating a crash mid-write.
    delta_path.write_bytes(valid_prefix + b'{"journal_id":"partial","op":"app')
    journal.close()

    # Fresh instance ignores the torn tail and replays all complete records.
    recovered = _journal(tmp_path)
    assert recovered.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (1, 0)
    page = recovered.get_after(0, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10)
    assert [rec.sequence for rec in page.records] == [1]

    # Subsequent append truncates the torn fragment before writing the next complete delta.
    res2 = recovered.append(_report(2, operation={"observation": {"v": 2}}))
    assert res2.record.sequence == 2
    assert delta_path.read_bytes().endswith(b"\n")
    recovered.close()

    reopened = _journal(tmp_path)
    assert reopened.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (2, 0)
    page2 = reopened.get_after(1, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10)
    assert [rec.sequence for rec in page2.records] == [2]

    # A torn tail seen via incremental tail replay on a cached instance is also ignored
    # and truncated on the next write.
    delta_path.write_bytes(delta_path.read_bytes() + b'{"journal_id":"torn-tail')
    assert reopened.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION) == (2, 0)
    res3 = reopened.append(_report(3, operation={"observation": {"v": 3}}))
    assert res3.record.sequence == 3
    assert delta_path.read_bytes().endswith(b"\n")

    # A complete newline-terminated malformed line is still rejected as corrupt.
    delta_path.write_bytes(delta_path.read_bytes() + b"{not valid json\n")
    reopened._invalidate_cache()
    with pytest.raises(SessionReportJournalCorrupt):
        reopened.snapshot(subscriber_generation=_SUBSCRIBER_GENERATION)
    reopened.close()


@pytest.mark.asyncio
async def test_resync_emptying_buffered_reports_clears_degraded_status(
    tmp_path: Path,
) -> None:
    """When sequence resync drops all stale buffered entries, status returns to active."""
    from omnigent.inner.acp_standard_subagents import AcpSessionReportIdentity
    from omnigent.runtime.harnesses.session_reports import SessionReportJournalBusy

    journal = _journal(tmp_path)
    journal.acquire_owner()
    journal.begin_native_epoch(_NATIVE_EPOCH)
    journal.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)

    busy = True
    real_append = journal.append

    def _gated_append(report: SessionReport) -> Any:
        if busy:
            raise SessionReportJournalBusy("lock held")
        return real_append(report)

    journal.append = _gated_append  # type: ignore[method-assign]

    executor = AcpExecutor(AcpAgentConfig(command="true"))
    executor.enable_standard_subagents(REPORT_FEATURES, ACTION_FEATURES)
    executor.set_session_report_sink(journal)
    executor._session_reports_negotiated = True
    executor._native_epoch = _NATIVE_EPOCH
    executor._session_id = _ROOT_NATIVE_SESSION_ID
    executor._native_context_generation = _CONTEXT_GENERATION
    executor._report_sink_busy_retry_delays = (0.01,)
    executor._buffered_report_flush_backoff_s = (5.0,)

    identity = AcpSessionReportIdentity(
        server_identity=_SERVER_IDENTITY,
        root_conversation_id=_PARENT_SESSION_ID,
        native_epoch=_NATIVE_EPOCH,
        context_generation=_CONTEXT_GENERATION,
        root_native_session_id=_ROOT_NATIVE_SESSION_ID,
        target_session_id=_ROOT_NATIVE_SESSION_ID,
        parent_session_id=None,
    )

    try:
        src = await executor._append_standard_report(
            identity, "observation.patch", {"observation": {"step": 1}}
        )
        assert src
        degraded = executor.session_report_status()
        assert degraded is not None and degraded.state == "degraded"

        # Advance durable journal past the buffered sequence, then resync.
        busy = False
        real_append(_report(1))
        real_append(_report(2))
        assert executor._resync_ingress_sequence_from_sink_sync() is True
        assert not executor._buffered_reports
        assert executor._next_ingress_sequence == 3

        status = executor.session_report_status()
        assert status is not None
        assert status.state == "active"
        assert status.error is None
    finally:
        await executor.close()
        journal.close()


@pytest.mark.asyncio
async def test_acp_executor_reserves_buffer_for_critical_reports_and_fails_closed_on_overflow(
    tmp_path: Path,
) -> None:
    """Critical run_state and association reports use reserved buffer and never silently drop."""
    from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
    from omnigent.inner.acp_standard_subagents import (
        ACTION_FEATURES,
        REPORT_FEATURES,
        AcpSessionReportIdentity,
    )
    from omnigent.runtime.harnesses.session_reports import (
        SessionReportJournalBusy,
        SessionReportJournalCapacity,
    )

    journal = SessionReportJournal(
        _PARENT_SESSION_ID,
        server_identity=_SERVER_IDENTITY,
        subscriber_generation=_SUBSCRIBER_GENERATION,
        root=tmp_path,
    )
    journal.acquire_owner()
    journal.begin_native_epoch(_NATIVE_EPOCH)
    journal.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)

    busy = True
    real_append = journal.append

    def _gated_append(report: SessionReport) -> Any:
        if busy:
            raise SessionReportJournalBusy("lock held")
        return real_append(report)

    journal.append = _gated_append  # type: ignore[method-assign]

    executor = AcpExecutor(AcpAgentConfig(command="true"))
    executor.enable_standard_subagents(tuple(REPORT_FEATURES), tuple(ACTION_FEATURES))
    executor.set_session_report_sink(journal)
    executor._session_reports_negotiated = True
    executor._native_epoch = _NATIVE_EPOCH
    executor._session_id = _ROOT_NATIVE_SESSION_ID
    executor._native_context_generation = _CONTEXT_GENERATION
    executor._report_sink_busy_retry_delays = (0.01,)  # type: ignore[attr-defined]
    executor._buffered_report_flush_backoff_s = (5.0,)  # type: ignore[attr-defined]
    executor._max_buffered_reports = 2  # type: ignore[attr-defined]
    executor._reserved_critical_buffered_reports = 2  # type: ignore[attr-defined]

    identity = AcpSessionReportIdentity(
        server_identity=_SERVER_IDENTITY,
        root_conversation_id=_PARENT_SESSION_ID,
        native_epoch=_NATIVE_EPOCH,
        context_generation=_CONTEXT_GENERATION,
        root_native_session_id=_ROOT_NATIVE_SESSION_ID,
        target_session_id=_ROOT_NATIVE_SESSION_ID,
        parent_session_id=None,
    )

    try:
        # Fill non-critical capacity (2) and verify a 3rd non-critical report still drops.
        assert await executor._append_standard_report(
            identity, "observation.patch", {"observation": {"n": 1}}
        )
        assert await executor._append_standard_report(
            identity, "observation.patch", {"observation": {"n": 2}}
        )
        assert (
            await executor._append_standard_report(
                identity, "observation.patch", {"observation": {"n": 3}}
            )
            == ""
        )
        assert executor._report_failure is None

        # Critical run_state and association.patch use reserved headroom without dropping.
        state_src = await executor._append_standard_report(
            identity,
            "observation.patch",
            {"observation": {"state": {"present": True, "value": {"state": "idle"}}}},
        )
        child_identity = AcpSessionReportIdentity(
            server_identity=_SERVER_IDENTITY,
            root_conversation_id=_PARENT_SESSION_ID,
            native_epoch=_NATIVE_EPOCH,
            context_generation=_CONTEXT_GENERATION,
            root_native_session_id=_ROOT_NATIVE_SESSION_ID,
            target_session_id="child-critical",
            parent_session_id=_ROOT_NATIVE_SESSION_ID,
        )
        assoc_src = await executor._append_standard_report(
            child_identity,
            "association.patch",
            {
                "session_id": "child-critical",
                "parent_session_id": _ROOT_NATIVE_SESSION_ID,
                "patch": {"title": "worker"},
            },
        )
        assert state_src and assoc_src
        assert executor._report_failure is None
        assert len(executor._buffered_reports) == 4

        # Unblock and verify all 4 buffered reports flush contiguously in exact FIFO order.
        busy = False
        assert executor._flush_buffered_reports_sync() is True
        page = journal.get_after(0, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10)
        assert [rec.ingress_sequence for rec in page.records] == [1, 2, 3, 4]
        assert [rec.kind for rec in page.records] == [
            "observation.patch",
            "observation.patch",
            "observation.patch",
            "association.patch",
        ]
        assert page.records[2].data["operation"]["observation"]["state"]["value"] == {
            "state": "idle"
        }

        # Now exhaust both normal and critical reserve: next critical report fails closed.
        busy = True
        failure_handler_fired = asyncio.Event()

        async def _on_failure() -> None:
            failure_handler_fired.set()

        executor._session_action_failure_handler = _on_failure
        for step in range(4):
            assert await executor._append_standard_report(
                identity,
                "observation.patch",
                {"observation": {"state": {"present": True, "value": {"state": f"s-{step}"}}}},
            )
        with pytest.raises(SessionReportJournalCapacity):
            await executor._append_standard_report(
                identity,
                "observation.patch",
                {"observation": {"state": {"present": True, "value": {"state": "idle"}}}},
            )
        assert isinstance(executor._report_failure, SessionReportJournalCapacity)
        failed_status = executor.session_report_status()
        assert failed_status is not None and failed_status.state == "failed"
        await asyncio.wait_for(failure_handler_fired.wait(), timeout=2.0)
    finally:
        await executor.close()
        journal.close()


@pytest.mark.asyncio
async def test_record_transport_diagnostic_uses_critical_buffer_and_fails_closed_on_overflow(
    tmp_path: Path,
) -> None:
    """Transport-loss state invalidations use critical reserve and fail closed on overflow."""
    from omnigent.inner.acp_executor import (
        AcpSessionReportIdentity,
        _StandardSessionAssociation,
    )
    from omnigent.runtime.harnesses.session_reports import (
        SessionReportJournalBusy,
        SessionReportJournalCapacity,
    )

    journal = _journal(tmp_path)
    journal.acquire_owner()
    journal.begin_native_epoch(_NATIVE_EPOCH)
    journal.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)

    executor = AcpExecutor(AcpAgentConfig(command="true"))
    executor.enable_standard_subagents(tuple(REPORT_FEATURES), tuple(ACTION_FEATURES))
    executor.set_session_report_sink(journal)
    executor._session_reports_negotiated = True
    executor._native_epoch = _NATIVE_EPOCH
    executor._session_id = _ROOT_NATIVE_SESSION_ID
    executor._native_context_generation = _CONTEXT_GENERATION
    executor._report_sink_busy_retry_delays = (0.0,)
    executor._max_buffered_reports = 1
    executor._reserved_critical_buffered_reports = 1
    executor._standard_associations[_ROOT_NATIVE_SESSION_ID] = _StandardSessionAssociation(
        parent_session_id=None,
        association_source_id="",
        origin=None,
    )

    busy = True
    real_append = journal.append

    def _gated_append(report: SessionReport) -> None:
        if busy:
            raise SessionReportJournalBusy("journal locked")
        real_append(report)

    journal.append = _gated_append  # type: ignore[method-assign]
    identity = AcpSessionReportIdentity(
        server_identity=_SERVER_IDENTITY,
        root_conversation_id=_PARENT_SESSION_ID,
        native_epoch=_NATIVE_EPOCH,
        context_generation=_CONTEXT_GENERATION,
        root_native_session_id=_ROOT_NATIVE_SESSION_ID,
        target_session_id=_ROOT_NATIVE_SESSION_ID,
        parent_session_id=None,
    )

    try:
        # Fill normal buffer capacity with a non-critical report.
        assert await executor._append_standard_report(
            identity,
            "observation.patch",
            {"observation": {"title": {"present": True, "value": "fill"}}},
        )
        # Real transport-loss producer must be admitted to critical reserve while busy.
        await executor._record_transport_diagnostic("disconnected", "stdout_eof")
        assert executor._report_failure is None
        assert len(executor._buffered_reports) == 2
        assert executor._buffered_reports[-1].data["operation"]["observation"]["state"] == {
            "present": False
        }

        # Unblocking flushes the buffered transport-loss state invalidation durably.
        busy = False
        assert executor._flush_buffered_reports_sync() is True
        page = journal.get_after(0, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10)
        assert [rec.ingress_sequence for rec in page.records] == [1, 2]
        assert page.records[1].data["operation"]["observation"] == {
            "state": {"present": False},
            "transport": {"state": "disconnected", "reason": "stdout_eof"},
        }

        # If critical reserve itself overflows during transport-loss recording, latch failure.
        busy = True
        failure_fired = asyncio.Event()

        async def _on_failure() -> None:
            failure_fired.set()

        executor._session_action_failure_handler = _on_failure
        for step in range(2):
            assert await executor._append_standard_report(
                identity,
                "observation.patch",
                {"observation": {"state": {"present": True, "value": {"state": f"s-{step}"}}}},
            )
        await executor._record_transport_diagnostic("unconfirmed", "stdout_reader_error")
        assert isinstance(executor._report_failure, SessionReportJournalCapacity)
        status = executor.session_report_status()
        assert status is not None and status.state == "failed"
        await asyncio.wait_for(failure_fired.wait(), timeout=2.0)
    finally:
        await executor.close()
        journal.close()


@pytest.mark.asyncio
async def test_stdout_eof_drains_buffered_transport_loss_before_latching_failure(
    tmp_path: Path,
) -> None:
    """Stdout EOF drains critical transport-loss state while busy, or fails closed at timeout."""
    from omnigent.inner import acp_extension_relay as _acp_relay
    from omnigent.inner.acp_executor import _StandardSessionAssociation
    from omnigent.runtime.harnesses.session_reports import SessionReportJournalBusy

    class _EofStdout:
        async def readline(self) -> bytes:
            return b""

    class _FakeProc:
        def __init__(self) -> None:
            self.stdout = _EofStdout()
            self.returncode = 1

        def poll(self) -> int:
            return 1

    # Case A: Sink is busy when EOF arrives, then unblocks within the bounded drain window.
    journal_a = _journal(tmp_path / "case_a")
    journal_a.acquire_owner()
    journal_a.begin_native_epoch(_NATIVE_EPOCH)
    journal_a.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)
    executor_a = AcpExecutor(AcpAgentConfig(command="true"))
    executor_a.enable_standard_subagents(tuple(REPORT_FEATURES), tuple(ACTION_FEATURES))
    executor_a.set_session_report_sink(journal_a)
    executor_a._session_reports_negotiated = True
    executor_a._native_epoch = _NATIVE_EPOCH
    executor_a._session_id = _ROOT_NATIVE_SESSION_ID
    executor_a._native_context_generation = _CONTEXT_GENERATION
    executor_a._report_sink_busy_retry_delays = (0.0,)
    executor_a._buffered_report_flush_backoff_s = (0.01,)
    executor_a._shutdown_report_drain_timeout_s = 0.5
    executor_a._proc = _FakeProc()  # type: ignore[assignment]
    executor_a._standard_associations[_ROOT_NATIVE_SESSION_ID] = _StandardSessionAssociation(
        parent_session_id=None,
        association_source_id="",
        origin=None,
    )
    attempts_a = 0
    real_append_a = journal_a.append

    def _unblocking_append(report: SessionReport) -> None:
        nonlocal attempts_a
        attempts_a += 1
        if attempts_a <= 3:
            raise SessionReportJournalBusy("temporarily locked")
        real_append_a(report)

    journal_a.append = _unblocking_append  # type: ignore[method-assign]
    try:
        await executor_a._read_stdout()
        assert attempts_a >= 4
        assert not executor_a._buffered_reports
        assert isinstance(executor_a._report_failure, _acp_relay.AcpTransportEofError)
        page_a = journal_a.get_after(0, subscriber_generation=_SUBSCRIBER_GENERATION, limit=10)
        assert len(page_a.records) == 1
        assert page_a.records[0].data["operation"]["observation"] == {
            "state": {"present": False},
            "transport": {"state": "disconnected", "reason": "stdout_eof"},
        }
    finally:
        executor_a._proc = None
        await executor_a.close()
        journal_a.close()

    # Case B: Sink remains busy past the bounded drain window -> fail closed promptly.
    journal_b = _journal(tmp_path / "case_b")
    journal_b.acquire_owner()
    journal_b.begin_native_epoch(_NATIVE_EPOCH)
    journal_b.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)
    executor_b = AcpExecutor(AcpAgentConfig(command="true"))
    executor_b.enable_standard_subagents(tuple(REPORT_FEATURES), tuple(ACTION_FEATURES))
    executor_b.set_session_report_sink(journal_b)
    executor_b._session_reports_negotiated = True
    executor_b._native_epoch = _NATIVE_EPOCH
    executor_b._session_id = _ROOT_NATIVE_SESSION_ID
    executor_b._native_context_generation = _CONTEXT_GENERATION
    executor_b._report_sink_busy_retry_delays = (0.0,)
    executor_b._buffered_report_flush_backoff_s = (0.01,)
    executor_b._shutdown_report_drain_timeout_s = 0.04
    executor_b._proc = _FakeProc()  # type: ignore[assignment]
    executor_b._standard_associations[_ROOT_NATIVE_SESSION_ID] = _StandardSessionAssociation(
        parent_session_id=None,
        association_source_id="",
        origin=None,
    )
    failure_fired = asyncio.Event()

    async def _on_failure_b() -> None:
        failure_fired.set()

    executor_b._session_action_failure_handler = _on_failure_b

    def _always_busy(_report: SessionReport) -> None:
        raise SessionReportJournalBusy("permanently locked")

    journal_b.append = _always_busy  # type: ignore[method-assign]
    try:
        await asyncio.wait_for(executor_b._read_stdout(), timeout=2.0)
        assert len(executor_b._buffered_reports) == 1
        assert isinstance(executor_b._report_failure, _acp_relay.AcpTransportEofError)
        status_b = executor_b.session_report_status()
        assert status_b is not None and status_b.state == "failed"
        await asyncio.wait_for(failure_fired.wait(), timeout=2.0)
    finally:
        executor_b._proc = None
        await executor_b.close()
        journal_b.close()

    # Case C: Real journal FileLock held past the EOF drain deadline bounds promptly
    # instead of waiting for the 5s default journal lock timeout.
    import time

    from filelock import FileLock

    journal_c = _journal(tmp_path / "case_c")
    journal_c.acquire_owner()
    journal_c.begin_native_epoch(_NATIVE_EPOCH)
    journal_c.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)
    executor_c = AcpExecutor(AcpAgentConfig(command="true"))
    executor_c.enable_standard_subagents(tuple(REPORT_FEATURES), tuple(ACTION_FEATURES))
    executor_c.set_session_report_sink(journal_c)
    executor_c._session_reports_negotiated = True
    executor_c._native_epoch = _NATIVE_EPOCH
    executor_c._session_id = _ROOT_NATIVE_SESSION_ID
    executor_c._native_context_generation = _CONTEXT_GENERATION
    executor_c._report_sink_busy_retry_delays = (0.05, 0.5, 1.0)
    executor_c._buffered_report_flush_backoff_s = (0.02,)
    executor_c._shutdown_report_drain_timeout_s = 0.12
    executor_c._proc = _FakeProc()  # type: ignore[assignment]
    executor_c._standard_associations[_ROOT_NATIVE_SESSION_ID] = _StandardSessionAssociation(
        parent_session_id=None,
        association_source_id="",
        origin=None,
    )
    failure_fired_c = asyncio.Event()

    async def _on_failure_c() -> None:
        failure_fired_c.set()

    executor_c._session_action_failure_handler = _on_failure_c
    contending_lock = FileLock(str(journal_c.path) + ".lock")
    contending_lock.acquire(timeout=1.0)
    try:
        started = time.monotonic()
        await asyncio.wait_for(executor_c._read_stdout(), timeout=2.0)
        elapsed = time.monotonic() - started
        assert elapsed < 1.5, f"EOF drain exceeded bounded deadline: {elapsed:.2f}s"
        assert len(executor_c._buffered_reports) == 1
        assert isinstance(executor_c._report_failure, _acp_relay.AcpTransportEofError)
        status_c = executor_c.session_report_status()
        assert status_c is not None and status_c.state == "failed"
        await asyncio.wait_for(failure_fired_c.wait(), timeout=2.0)
    finally:
        contending_lock.release()
        executor_c._proc = None
        await executor_c.close()
        journal_c.close()

    # Case D: Background flush is already in flight holding _report_append_lock while
    # blocked on a real FileLock when EOF arrives; EOF still completes within its
    # bounded drain deadline and latches failure.
    journal_d = _journal(tmp_path / "case_d")
    journal_d.acquire_owner()
    journal_d.begin_native_epoch(_NATIVE_EPOCH)
    journal_d.bind_native_session(_NATIVE_EPOCH, _ROOT_NATIVE_SESSION_ID)
    executor_d = AcpExecutor(AcpAgentConfig(command="true"))
    executor_d.enable_standard_subagents(tuple(REPORT_FEATURES), tuple(ACTION_FEATURES))
    executor_d.set_session_report_sink(journal_d)
    executor_d._session_reports_negotiated = True
    executor_d._native_epoch = _NATIVE_EPOCH
    executor_d._session_id = _ROOT_NATIVE_SESSION_ID
    executor_d._native_context_generation = _CONTEXT_GENERATION
    executor_d._report_sink_busy_retry_delays = (0.05, 0.5, 1.0)
    executor_d._buffered_report_flush_backoff_s = (0.01,)
    executor_d._background_flush_lock_timeout_s = 2.0
    executor_d._shutdown_report_drain_timeout_s = 0.15
    executor_d._proc = _FakeProc()  # type: ignore[assignment]
    executor_d._standard_associations[_ROOT_NATIVE_SESSION_ID] = _StandardSessionAssociation(
        parent_session_id=None,
        association_source_id="",
        origin=None,
    )
    failure_fired_d = asyncio.Event()

    async def _on_failure_d() -> None:
        failure_fired_d.set()

    executor_d._session_action_failure_handler = _on_failure_d
    contending_lock_d = FileLock(str(journal_d.path) + ".lock")
    contending_lock_d.acquire(timeout=1.0)
    try:
        with executor_d._report_append_lock:
            executor_d._enqueue_buffered_report_locked(
                executor_d._report_identity(_ROOT_NATIVE_SESSION_ID, None),
                "observation.patch",
                {"observation": {"state": {"present": True, "value": "idle"}}},
                None,
                SessionReportJournalBusy("seed buffered report"),
            )
        executor_d._schedule_buffered_report_flush()
        # Wait until the background flush worker actually holds _report_append_lock
        # while waiting on the contended real FileLock.
        wait_deadline = time.monotonic() + 2.0
        while time.monotonic() < wait_deadline:
            if not executor_d._report_append_lock.acquire(blocking=False):
                break
            executor_d._report_append_lock.release()
            await asyncio.sleep(0.01)
        assert not executor_d._report_append_lock.acquire(blocking=False), (
            "expected background flush worker to hold _report_append_lock"
        )
        started_d = time.monotonic()
        await asyncio.wait_for(executor_d._read_stdout(), timeout=1.5)
        elapsed_d = time.monotonic() - started_d
        assert elapsed_d < 0.8, (
            f"EOF drain blocked on in-flight background flush: {elapsed_d:.2f}s"
        )
        assert isinstance(executor_d._report_failure, _acp_relay.AcpTransportEofError)
        status_d = executor_d.session_report_status()
        assert status_d is not None and status_d.state == "failed"
        await asyncio.wait_for(failure_fired_d.wait(), timeout=2.0)
    finally:
        contending_lock_d.release()
        executor_d._proc = None
        await executor_d.close()
        journal_d.close()
