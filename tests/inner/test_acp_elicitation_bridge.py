"""Tests for the generic ACP form-elicitation bridge and AcpExecutor wiring."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import shlex
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE
from omnigent.inner import acp_executor as acp_executor_module
from omnigent.inner.acp_elicitation_bridge import (
    ELICITATION_ID_PREFIX,
    MAX_PENDING_ELICITATIONS,
    AcpElicitationBridge,
    to_elicitation_params,
)
from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
from omnigent.inner.executor import ExecutorError, TextChunk, TurnCancelled, TurnComplete
from omnigent.runtime.harnesses._scaffold import TurnContext, _format_sse_event
from omnigent.runtime.harnesses.session_reports import SessionReportJournal
from omnigent.server.schemas import (
    ElicitationRequestEvent,
    ElicitationRequestParams,
    ElicitationResolvedEvent,
    ElicitationResult,
)

_NS = "com.example/demo"
_ENTRY = "com.example/demo@1"

_SCRIPTED_AGENT = r"""
import json, sys, time

LOG, SCEN = sys.argv[1], sys.argv[2]
T0 = time.monotonic()
log = open(LOG, "a", encoding="utf-8")


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def chunk(sid, text):
    send({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": sid,
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": text},
            },
        },
    })


def req(rid, method, params):
    send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})


def elicit(rid, sid, msg, extra=None):
    params = {
        "sessionId": sid,
        "mode": "form",
        "message": msg,
        "requestedSchema": {
            "type": "object",
            "properties": {"choice": {"type": "string"}},
            "required": ["choice"],
        },
    }
    if extra:
        params.update(extra)
    req(rid, "elicitation/create", params)


def done(reason="end_turn"):
    send({"jsonrpc": "2.0", "id": prompt_id, "result": {"stopReason": reason}})


waiting = set()
prompt_id = None
prompt_num = 0
sid = None
got_cancel = False
for line in sys.stdin:
    raw = line.rstrip("\n")
    if not raw.strip():
        continue
    log.write(json.dumps({"t": round(time.monotonic() - T0, 3), "raw": raw}) + "\n")
    log.flush()
    msg = json.loads(raw)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        caps = {"promptCapabilities": {"image": False}, "loadSession": True}
        cc = (msg.get("params") or {}).get("clientCapabilities") or {}
        if "ai.omnigent/extensionRelay" in (cc.get("_meta") or {}):
            caps["_meta"] = {"com.example/demo": {"version": 1, "features": ["forms"]}}
        res = {"protocolVersion": 1, "agentCapabilities": caps}
        send({"jsonrpc": "2.0", "id": mid, "result": res})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "acp-s1"}})
    elif method == "session/load":
        send({"jsonrpc": "2.0", "id": mid, "result": {}})
    elif method == "session/prompt":
        prompt_num += 1
        prompt_id, sid = mid, msg["params"]["sessionId"]
        if SCEN == "two":
            elicit(201, sid, "first")
            elicit(202, sid, "second")
            chunk(sid, "B ")
            waiting = {201, 202}
        elif SCEN == "agent_cancel":
            elicit(301, sid, "will be withdrawn")
            req(
                302,
                "_com.example/demo/run_state",
                {"sessionId": sid, "seq": 1, "state": {"phase": "ask"}},
            )
            waiting = {301, 302}
        elif SCEN == "interrupt":
            elicit(401, sid, "pending at interrupt")
            chunk(sid, "B ")
            waiting = {401}
        elif SCEN == "silent":
            elicit(501, sid, "slow human")
            waiting = {501}
        elif SCEN == "hang_pending":
            elicit(601, sid, "will be abandoned on timeout")
            waiting = {601}
        elif SCEN == "eof_pending":
            elicit(701, sid, "agent dies immediately")
            time.sleep(0.1)
            sys.exit(0)
        elif SCEN == "non_opted":
            chunk(sid, "A ")
            elicit(801, sid, "should fail -32601")
            waiting = {801}
        elif SCEN == "non_root":
            elicit(901, "child-session-99", "wrong session")
            waiting = {901}
        elif SCEN == "tool_call_known":
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": "tc_root_1",
                        "title": "Ask",
                    },
                },
            })
            elicit(951, sid, "with known toolCallId", {"toolCallId": "tc_root_1"})
            elicit(952, sid, "with unknown toolCallId", {"toolCallId": "tc_unknown_2"})
            waiting = {951, 952}
        elif SCEN == "max_wait_followup":
            if prompt_num == 1:
                elicit(1001, sid, "expires after max wait")
                waiting = {1001}
            else:
                elicit(1002, sid, "second turn works")
                waiting = {1002}
        elif SCEN == "max_wait_blocked_write":
            elicit(1011, sid, "expires while write lock is held")
            waiting = {1011}
    elif method == "session/cancel":
        got_cancel = True
        if not waiting:
            done("cancelled")
    elif mid is not None and method is None and mid in waiting:
        waiting.discard(mid)
        if mid == 302:
            send({"jsonrpc": "2.0", "method": "$/cancel_request", "params": {"requestId": 301}})
            send({"jsonrpc": "2.0", "method": "$/cancel_request", "params": {"requestId": 99999}})
        if mid in (201, 202, 401, 501, 801, 901, 951, 952, 1001, 1002, 1011):
            chunk(sid, "C%s:%s " % (mid, json.dumps(msg.get("result", msg.get("error")))))
        if SCEN == "hang_pending":
            continue
        if not waiting:
            done("cancelled" if got_cancel or SCEN == "interrupt" else "end_turn")
"""


class _FakePort:
    """Minimal AcpClientPort fake for fast unit coverage of AcpElicitationBridge."""

    def __init__(
        self,
        *,
        root_session_id: str | None = "root-s1",
        handler: Any = None,
        known_tool_calls: set[str] | None = None,
    ) -> None:
        self._root_session_id = root_session_id
        self._handler = handler
        self._known_tool_calls = set(known_tool_calls or ())
        self.sent: list[dict[str, Any]] = []
        self.errors: list[tuple[Any, int, str, dict[str, Any] | None]] = []
        self.settle_reasons: list[tuple[str, str | None]] = []
        self.activity_notes = 0

    @property
    def root_session_id(self) -> str | None:
        return self._root_session_id

    @property
    def native_epoch(self) -> str | None:
        return "ep-1"

    def report_identity_ready(self) -> bool:
        return True

    async def send_raw(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)

    async def reply_error(
        self, req_id: Any, code: int, message: str, data: dict[str, Any] | None = None
    ) -> None:
        self.errors.append((req_id, code, message, data))

    async def append_root_observation(
        self, observation: dict[str, Any], *, latch_on_failure: bool = True
    ) -> None:
        return None

    def note_agent_activity(self) -> None:
        self.activity_notes += 1

    def fail_report_delivery(self, exc: BaseException) -> None:
        raise AssertionError(f"unexpected fatal error: {exc}")

    def form_elicitation_handler(self) -> Any:
        return self._handler

    def is_known_root_tool_call(self, tool_call_id: str) -> bool:
        return tool_call_id in self._known_tool_calls

    def set_elicitation_settle_reason(self, elicitation_id: str, reason: str | None) -> None:
        self.settle_reasons.append((elicitation_id, reason))


def _make_create(
    req_id: Any = 1,
    *,
    session_id: Any = "root-s1",
    mode: Any = "form",
    message: Any = "Choose an option",
    schema: Any = None,
    meta: Any = None,
    tool_call_id: Any = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "sessionId": session_id,
        "mode": mode,
        "message": message,
        "requestedSchema": (
            {"type": "object", "properties": {"choice": {"type": "string"}}}
            if schema is None
            else schema
        ),
    }
    if meta is not None:
        params["_meta"] = meta
    if tool_call_id is not None:
        params["toolCallId"] = tool_call_id
    return {"jsonrpc": "2.0", "id": req_id, "method": "elicitation/create", "params": params}


def _setup_executor(
    tmp_path: Path, scenario: str, *, opted: bool = True
) -> tuple[AcpExecutor, Path]:
    agent = tmp_path / "agent.py"
    agent.write_text(_SCRIPTED_AGENT, encoding="utf-8")
    log = tmp_path / "recv.jsonl"
    cmd = shlex.join([sys.executable, str(agent), str(log), scenario])
    ex = AcpExecutor(
        AcpAgentConfig(
            command=cmd,
            name="ElicitTest",
            omnigent_mcp=False,
            acp_extensions=(_ENTRY,) if opted else (),
            standard_subagents=False,
        ),
        cwd=str(tmp_path),
    )
    if opted:
        journal = SessionReportJournal(
            f"conv_{scenario}",
            server_identity="srv-1",
            subscriber_generation="sub-1",
            root=tmp_path / f"journal_{scenario}",
        )
        journal.acquire_owner()
        ex.enable_session_extensions(
            requested=(_ENTRY,),
            observed=True,
            report_features=(EXTENSION_RELAY_FEATURE,),
        )
        ex.set_session_report_sink(journal)
        ex.bind_session_action_origin("tok-1", None, "gen-1", "ctx-1", response_id="resp-1")
    return ex, log


def _received(log: Path) -> list[dict[str, Any]]:
    if not log.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in log.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        out.append({"t": rec["t"], **json.loads(rec["raw"])})
    return out


def _responses(log: Path) -> dict[Any, dict[str, Any]]:
    return {m["id"]: m for m in _received(log) if "method" not in m and m.get("id") is not None}


async def _drive(ex: AcpExecutor, on_event: Any = None) -> list[Any]:
    events: list[Any] = []
    try:
        async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            events.append(ev)
            if on_event is not None:
                await on_event(ev)
    finally:
        await ex.close()
    return events


async def _drain_bridge(bridge: AcpElicitationBridge) -> None:
    for _ in range(50):
        if not bridge.pending:
            break
        await asyncio.sleep(0)


# ── Subprocess / executor integration scenarios (promoted from spike Q2/Q3) ──


@pytest.mark.asyncio
async def test_q2_two_concurrent_elicitations(tmp_path: Path) -> None:
    ex, log = _setup_executor(tmp_path, "two", opted=True)
    gates: dict[Any, asyncio.Future[dict[str, Any]]] = {}
    both = asyncio.Event()

    async def handler(eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
        assert eid.startswith(ELICITATION_ID_PREFIX)
        req_id = params.model_dump()["acp"]["diag"]["requestId"]
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        gates[req_id] = fut
        if len(gates) == 2:
            both.set()
        return await fut

    ex._form_elicitation_handler = handler

    async def on_event(ev: Any) -> None:
        if isinstance(ev, TextChunk) and ev.text == "B ":
            await asyncio.wait_for(both.wait(), 5)
            # Answer out of order; decline must strip extraneous content.
            gates[202].set_result({"action": "decline", "content": {"ignored": "yes"}})
            await asyncio.sleep(0.05)
            gates[201].set_result({"action": "accept", "content": {"choice": "x"}})

    events = await asyncio.wait_for(_drive(ex, on_event), timeout=15)
    resp = _responses(log)
    assert resp[202]["result"] == {"action": "decline"}
    assert resp[201]["result"] == {"action": "accept", "content": {"choice": "x"}}
    order = [m["id"] for m in _received(log) if m.get("id") in (201, 202)]
    assert order == [202, 201]
    assert isinstance(events[-1], TurnComplete)


@pytest.mark.asyncio
async def test_q2_agent_cancel_request_yields_32800(tmp_path: Path) -> None:
    ex, log = _setup_executor(tmp_path, "agent_cancel", opted=True)
    cancelled = asyncio.Event()
    recorded_reasons: list[tuple[str, str | None]] = []

    class _RecordingHandler:
        def set_elicitation_settle_reason(self, eid: str, reason: str | None) -> None:
            recorded_reasons.append((eid, reason))

        async def __call__(self, eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return {"action": "cancel"}

    ex._form_elicitation_handler = _RecordingHandler()
    events = await asyncio.wait_for(_drive(ex), timeout=15)
    resp = _responses(log)
    assert resp[301]["error"] == {"code": -32800, "message": "Request cancelled"}
    assert 99999 not in resp
    assert cancelled.is_set()
    assert len(recorded_reasons) == 1
    assert recorded_reasons[0][0].startswith(ELICITATION_ID_PREFIX)
    assert recorded_reasons[0][1] == "withdrawn"
    assert not ex._agent_request_router.elicitation_bridge.pending
    assert isinstance(events[-1], TurnComplete)


@pytest.mark.asyncio
async def test_q2_client_interrupt_cancels_pending_elicitation(tmp_path: Path) -> None:
    ex, log = _setup_executor(tmp_path, "interrupt", opted=True)

    async def handler(eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
        await asyncio.Event().wait()
        return {"action": "cancel"}

    ex._form_elicitation_handler = handler

    async def on_event(ev: Any) -> None:
        if isinstance(ev, TextChunk) and ev.text == "B ":
            assert ex._agent_request_router.elicitation_bridge.pending
            assert await ex.interrupt_session("k") is True

    events = await asyncio.wait_for(_drive(ex, on_event), timeout=15)
    recv = _received(log)
    resp = _responses(log)
    assert resp[401]["result"] == {"action": "cancel"}
    names = [m.get("method") or m.get("id") for m in recv]
    assert names.index(401) < names.index("session/cancel")
    assert isinstance(events[-1], TurnCancelled)
    assert events[-1].reason == "user_cancelled"
    assert not [e for e in events if isinstance(e, ExecutorError)]


@pytest.mark.asyncio
async def test_q3_idle_deadline_with_pending_elicitation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(acp_executor_module, "_PROMPT_TIMEOUT_SECONDS", 0.6)
    ex, log = _setup_executor(tmp_path, "silent", opted=True)

    async def handler(eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
        await asyncio.sleep(1.5)
        return {"action": "accept", "content": {"choice": "late"}}

    ex._form_elicitation_handler = handler
    t0 = time.monotonic()
    events = await asyncio.wait_for(_drive(ex), timeout=15)
    dt = time.monotonic() - t0
    assert isinstance(events[-1], TurnComplete)
    assert dt >= 1.4
    assert _responses(log)[501]["result"] == {"action": "accept", "content": {"choice": "late"}}


@pytest.mark.asyncio
async def test_timeout_with_pending_answers_cancel_agent_gone(tmp_path: Path) -> None:
    ex, log = _setup_executor(tmp_path, "hang_pending", opted=True)
    parked = asyncio.Event()
    cancelled = asyncio.Event()
    recorded_reasons: list[tuple[str, str | None]] = []

    class _RecordingHandler:
        def set_elicitation_settle_reason(self, eid: str, reason: str | None) -> None:
            recorded_reasons.append((eid, reason))

        async def __call__(self, eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
            parked.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return {"action": "cancel"}

    ex._form_elicitation_handler = _RecordingHandler()
    gen = ex.run_turn([{"role": "user", "content": "go"}], [], "")

    async def _consume() -> None:
        async for _ in gen:
            pass

    turn_task = asyncio.create_task(_consume())
    try:
        await asyncio.wait_for(parked.wait(), timeout=10)
        turn_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn_task
    finally:
        await gen.aclose()
        await ex.close()

    assert cancelled.is_set()
    assert len(recorded_reasons) == 1
    assert recorded_reasons[0][1] == "agent_gone"
    assert _responses(log)[601]["result"] == {"action": "cancel"}


@pytest.mark.asyncio
async def test_eof_marks_cards_agent_gone(tmp_path: Path) -> None:
    ex, log = _setup_executor(tmp_path, "eof_pending", opted=True)
    cancelled = asyncio.Event()
    recorded_reasons: list[tuple[str, str | None]] = []

    class _RecordingHandler:
        def set_elicitation_settle_reason(self, eid: str, reason: str | None) -> None:
            recorded_reasons.append((eid, reason))

        async def __call__(self, eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return {"action": "cancel"}

    ex._form_elicitation_handler = _RecordingHandler()
    events = await asyncio.wait_for(_drive(ex), timeout=15)
    assert isinstance(events[-1], ExecutorError)
    assert cancelled.is_set()
    assert len(recorded_reasons) == 1
    assert recorded_reasons[0][1] == "agent_gone"
    assert 701 not in _responses(log)


@pytest.mark.asyncio
async def test_non_opted_elicitation_create_gets_32601(tmp_path: Path) -> None:
    ex, log = _setup_executor(tmp_path, "non_opted", opted=False)
    assert ex._agent_request_router is None
    assert ex._elicitation_bridge is None
    events = await asyncio.wait_for(_drive(ex), timeout=15)
    recv = _received(log)
    assert "elicitation" not in recv[0]["params"]["clientCapabilities"]
    assert _responses(log)[801]["error"]["code"] == -32601
    assert isinstance(events[-1], TurnComplete)


@pytest.mark.asyncio
async def test_non_root_session_via_executor_reader_gets_32602(tmp_path: Path) -> None:
    ex, log = _setup_executor(tmp_path, "non_root", opted=True)
    called = False

    async def handler(eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
        nonlocal called
        called = True
        return {"action": "accept"}

    ex._form_elicitation_handler = handler
    events = await asyncio.wait_for(_drive(ex), timeout=15)
    assert not called
    err = _responses(log)[901]["error"]
    assert err["code"] == -32602
    assert err["data"] == {"reason": "bad_session"}
    assert isinstance(events[-1], TurnComplete)


@pytest.mark.asyncio
async def test_tool_call_id_passed_only_if_known_in_executor(tmp_path: Path) -> None:
    ex, _log = _setup_executor(tmp_path, "tool_call_known", opted=True)
    seen_diags: dict[Any, dict[str, Any]] = {}

    async def handler(eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
        diag = params.model_dump()["acp"]["diag"]
        seen_diags[diag["requestId"]] = diag
        return {"action": "accept", "content": {"choice": "ok"}}

    ex._form_elicitation_handler = handler
    events = await asyncio.wait_for(_drive(ex), timeout=15)
    assert isinstance(events[-1], TurnComplete)
    assert seen_diags[951] == {
        "requestId": 951,
        "sessionId": "acp-s1",
        "toolCallId": "tc_root_1",
    }
    assert seen_diags[952] == {
        "requestId": 952,
        "sessionId": "acp-s1",
    }


# ── Unit coverage for AcpElicitationBridge & to_elicitation_params ───────────


@pytest.mark.asyncio
async def test_duplicate_request_id_32600() -> None:
    gate: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()

    async def handler(eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
        return await gate

    port = _FakePort(handler=handler)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)
    await bridge.handle(_make_create(10))
    await bridge.handle(_make_create(10))
    assert len(port.errors) == 1
    assert port.errors[0][0] is None
    assert port.errors[0][1] == -32600
    assert port.errors[0][3] == {"reason": "duplicate_id", "requestId": 10}
    assert bridge.pending
    gate.set_result({"action": "accept", "content": {"choice": "a"}})
    await _drain_bridge(bridge)
    assert port.sent == [
        {"jsonrpc": "2.0", "id": 10, "result": {"action": "accept", "content": {"choice": "a"}}},
    ]
    correlated_10 = [m for m in port.sent if m.get("id") == 10] + [
        e for e in port.errors if e[0] == 10
    ]
    assert len(correlated_10) == 1


@pytest.mark.asyncio
async def test_url_mode_32602_mode_not_supported() -> None:
    port = _FakePort()
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)
    await bridge.handle(_make_create(11, mode="url"))
    assert len(port.errors) == 1
    req_id, code, _msg, data = port.errors[0]
    assert req_id == 11
    assert code == -32602
    assert data == {"reason": "mode_not_supported"}


@pytest.mark.asyncio
async def test_non_object_schema_32602() -> None:
    port = _FakePort()
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)
    for idx, bad_schema in enumerate([{"type": "string"}, "not-a-dict", []], start=1):
        await bridge.handle(_make_create(idx, schema=bad_schema))
    # Also missing requestedSchema entirely.
    await bridge.handle(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "elicitation/create",
            "params": {"sessionId": "root-s1", "mode": "form", "message": "Hi"},
        }
    )
    assert len(port.errors) == 4
    for _req_id, code, _msg, data in port.errors:
        assert code == -32602
        assert data == {"reason": "bad_schema"}


@pytest.mark.asyncio
async def test_non_root_session_32602() -> None:
    port = _FakePort(root_session_id="root-s1")
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)
    await bridge.handle(_make_create(12, session_id="child-s2"))
    assert len(port.errors) == 1
    assert port.errors[0][1] == -32602
    assert port.errors[0][3] == {"reason": "bad_session"}


@pytest.mark.asyncio
async def test_max_pending_limit_32603_bridge_failed() -> None:
    gate: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()

    async def handler(eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
        return await gate

    port = _FakePort(handler=handler)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)
    for i in range(MAX_PENDING_ELICITATIONS):
        await bridge.handle(_make_create(i))
    await bridge.handle(_make_create(MAX_PENDING_ELICITATIONS))
    assert len(port.errors) == 1
    assert port.errors[0][0] == MAX_PENDING_ELICITATIONS
    assert port.errors[0][1] == -32603
    assert port.errors[0][3] == {"reason": "bridge_failed"}
    bridge.abandon_all()


@pytest.mark.asyncio
async def test_handler_exception_replies_32603_bridge_failed() -> None:
    async def boom(eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
        raise ValueError("exploded")

    port = _FakePort(handler=boom)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)
    await bridge.handle(_make_create(20))
    await _drain_bridge(bridge)
    assert len(port.errors) == 1
    assert port.errors[0][0] == 20
    assert port.errors[0][1] == -32603
    assert port.errors[0][3] == {"reason": "bridge_failed"}


def test_meta_filtered_to_opted_namespaces() -> None:
    params = to_elicitation_params(
        {
            "sessionId": "root-s1",
            "mode": "form",
            "message": "Pick",
            "requestedSchema": {"type": "object", "properties": {}},
            "_meta": {
                f"{_NS}/prompt": {"v": 1, "gate": None},
                f"{_NS}kit/spoof": {"bad": True},
                "com.other/ns/prompt": {"bad": True},
            },
        },
        request_id=5,
        tool_call_known=False,
        meta_namespaces=(_NS,),
    )
    dumped = params.model_dump(mode="json", exclude_none=True)
    assert dumped["acp"]["_meta"] == {f"{_NS}/prompt": {"v": 1, "gate": None}}

    no_meta = to_elicitation_params(
        {
            "sessionId": "root-s1",
            "mode": "form",
            "message": "Pick",
            "requestedSchema": {"type": "object", "properties": {}},
            "_meta": {"com.other/ns/prompt": {"bad": True}},
        },
        request_id=6,
        tool_call_known=False,
        meta_namespaces=(_NS,),
    )
    assert "_meta" not in no_meta.model_dump(mode="json", exclude_none=True)["acp"]


def test_tool_call_id_passed_only_if_known() -> None:
    known = to_elicitation_params(
        {
            "sessionId": "root-s1",
            "toolCallId": "tc_1",
            "mode": "form",
            "message": "Pick",
            "requestedSchema": {"type": "object", "properties": {}},
        },
        request_id=1,
        tool_call_known=True,
        meta_namespaces=(_NS,),
    )
    unknown = to_elicitation_params(
        {
            "sessionId": "root-s1",
            "toolCallId": "tc_unknown",
            "mode": "form",
            "message": "Pick",
            "requestedSchema": {"type": "object", "properties": {}},
        },
        request_id=2,
        tool_call_known=False,
        meta_namespaces=(_NS,),
    )
    assert known.model_dump()["acp"]["diag"]["toolCallId"] == "tc_1"
    assert "toolCallId" not in unknown.model_dump()["acp"]["diag"]


@pytest.mark.asyncio
async def test_elicitation_id_unguessable_and_unique_across_epochs() -> None:
    seen_ids: list[str] = []

    async def handler(eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
        seen_ids.append(eid)
        return {"action": "decline"}

    port = _FakePort(handler=handler)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)
    await bridge.handle(_make_create(42))
    await _drain_bridge(bridge)
    bridge.reset_epoch()
    await bridge.handle(_make_create(42))
    await _drain_bridge(bridge)
    assert len(seen_ids) == 2
    assert seen_ids[0] != seen_ids[1]
    for eid in seen_ids:
        assert re.fullmatch(r"elicit_acp_[0-9a-f]{32}", eid)
        assert eid != "elicit_acp_42"


@pytest.mark.asyncio
async def test_handler_missing_between_turns_replies_cancel() -> None:
    port = _FakePort(handler=None)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)
    await bridge.handle(_make_create(77))
    assert port.sent == [{"jsonrpc": "2.0", "id": 77, "result": {"action": "cancel"}}]
    assert not bridge.pending
    assert bridge.settle_epoch == 1


@pytest.mark.asyncio
async def test_first_terminal_wins() -> None:
    # Case 1: custom handler finishing an intermediate await does NOT suppress $/cancel_request.
    step1: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    step2: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
    started = asyncio.Event()

    async def handler(eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
        started.set()
        await step1
        return await step2

    port = _FakePort(handler=handler)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)
    await bridge.handle(_make_create(55))
    await started.wait()

    step1.set_result(None)
    await bridge.handle(
        {"jsonrpc": "2.0", "method": "$/cancel_request", "params": {"requestId": 55}}
    )
    await _drain_bridge(bridge)
    assert port.sent == []
    assert port.errors == [(55, -32800, "Request cancelled", None)]
    assert len(port.settle_reasons) == 1
    assert port.settle_reasons[0][1] == "withdrawn"

    # Case 2: real TurnContext.elicit resolved (204) before $/cancel_request -> accept wins.
    queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx = TurnContext("resp_race", queue, asyncio.Event(), session_id="conv_race")

    class _AdapterStub:
        def __init__(self, turn_ctx: TurnContext) -> None:
            self._current_ctx = turn_ctx

        def _callback_context(self) -> TurnContext:
            return self._current_ctx

        async def _stable_form_elicitation_handler(
            self, eid: str, params: ElicitationRequestParams
        ) -> ElicitationResult:
            return await self._current_ctx.elicit(eid, params)

    adapter = _AdapterStub(ctx)
    port2 = _FakePort(handler=adapter._stable_form_elicitation_handler)
    bridge2 = AcpElicitationBridge(port2, meta_namespaces=(_NS,), hold_absolute=True)
    await bridge2.handle(_make_create(56))
    req_ev = await asyncio.wait_for(queue.get(), timeout=5)
    assert isinstance(req_ev, ElicitationRequestEvent)

    assert ctx._complete_elicitation(
        req_ev.elicitation_id,
        ElicitationResult(action="accept", content={"choice": "confirmed"}),
    )
    await bridge2.handle(
        {"jsonrpc": "2.0", "method": "$/cancel_request", "params": {"requestId": 56}}
    )
    await _drain_bridge(bridge2)
    assert port2.sent == [
        {
            "jsonrpc": "2.0",
            "id": 56,
            "result": {"action": "accept", "content": {"choice": "confirmed"}},
        },
    ]
    assert port2.errors == []
    assert port2.settle_reasons == []

    # Case 3: $/cancel_request arrives first while still parked -> -32800 wins.
    gate3: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
    started3 = asyncio.Event()

    async def handler3(eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
        started3.set()
        return await gate3

    port3 = _FakePort(handler=handler3)
    bridge3 = AcpElicitationBridge(port3, meta_namespaces=(_NS,), hold_absolute=True)
    await bridge3.handle(_make_create(57))
    await started3.wait()
    await bridge3.handle(
        {"jsonrpc": "2.0", "method": "$/cancel_request", "params": {"requestId": 57}}
    )
    if not gate3.done():
        gate3.set_result({"action": "accept", "content": {"choice": "too_late"}})
    await _drain_bridge(bridge3)
    assert port3.sent == []
    assert port3.errors == [(57, -32800, "Request cancelled", None)]
    assert len(port3.settle_reasons) == 1
    assert port3.settle_reasons[0][1] == "withdrawn"


@pytest.mark.asyncio
async def test_interrupt_settles_cancel_without_reason() -> None:
    """CCR-7: interrupt settles with action=cancel and NO reason key in serialized SSE."""
    queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx = TurnContext("resp_int", queue, asyncio.Event(), session_id="conv_int")
    recorded_reasons: list[tuple[str, str | None]] = []
    ctx.set_elicitation_settle_reason = lambda eid, reason: recorded_reasons.append(  # type: ignore[attr-defined]
        (eid, reason)
    )

    class _AdapterStub:
        def __init__(self, turn_ctx: TurnContext) -> None:
            self._current_ctx = turn_ctx

        def _callback_context(self) -> TurnContext:
            return self._current_ctx

        async def _stable_form_elicitation_handler(
            self, eid: str, params: ElicitationRequestParams
        ) -> ElicitationResult:
            return await self._current_ctx.elicit(eid, params)

    adapter = _AdapterStub(ctx)
    port = _FakePort(handler=adapter._stable_form_elicitation_handler)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)

    await bridge.handle(_make_create(88))
    # Wait for TurnContext.elicit to emit the request event.
    req_event = await asyncio.wait_for(queue.get(), timeout=5)
    assert isinstance(req_event, ElicitationRequestEvent)

    await bridge.cancel_all(reason="interrupted")
    resolved_event = await asyncio.wait_for(queue.get(), timeout=5)
    assert isinstance(resolved_event, ElicitationResolvedEvent)
    assert resolved_event.action == "cancel"
    assert resolved_event.reason is None

    sse_bytes = _format_sse_event(resolved_event).decode("utf-8")
    data_line = next(line for line in sse_bytes.splitlines() if line.startswith("data: "))
    payload = json.loads(data_line.removeprefix("data: "))
    assert payload["action"] == "cancel"
    assert "reason" not in payload
    assert recorded_reasons == [(req_event.elicitation_id, None)]
    assert port.sent == [{"jsonrpc": "2.0", "id": 88, "result": {"action": "cancel"}}]


def test_params_acp_shape() -> None:
    """CCR-6: params.acp carries only _meta (when non-empty) and diag."""
    with_meta = to_elicitation_params(
        {
            "sessionId": "root-s1",
            "toolCallId": "tc_1",
            "mode": "form",
            "message": "Review",
            "requestedSchema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
            "_meta": {f"{_NS}/prompt": {"v": 1}},
        },
        request_id="req-str-1",
        tool_call_known=True,
        meta_namespaces=(_NS,),
    )
    acp = with_meta.model_dump(mode="json", exclude_none=True)["acp"]
    assert set(acp.keys()) == {"_meta", "diag"}
    assert acp["diag"] == {
        "requestId": "req-str-1",
        "sessionId": "root-s1",
        "toolCallId": "tc_1",
    }

    without_meta_or_tc = to_elicitation_params(
        {
            "sessionId": "root-s1",
            "toolCallId": "tc_unknown",
            "mode": "form",
            "message": "Review",
            "requestedSchema": {"type": "object", "properties": {}},
        },
        request_id=0,
        tool_call_known=False,
        meta_namespaces=(_NS,),
    )
    acp2 = without_meta_or_tc.model_dump(mode="json", exclude_none=True)["acp"]
    assert set(acp2.keys()) == {"diag"}
    assert acp2["diag"] == {"requestId": 0, "sessionId": "root-s1"}


@pytest.mark.asyncio
async def test_hold_absolute_forwarded_when_handler_accepts_it() -> None:
    seen_hold: list[bool] = []

    async def kw_handler(
        eid: str, params: ElicitationRequestParams, *, hold_absolute: bool = False
    ) -> dict[str, Any]:
        seen_hold.append(hold_absolute)
        return {"action": "accept", "content": {"choice": "ok"}}

    port = _FakePort(handler=kw_handler)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)
    await bridge.handle(_make_create(100))
    await _drain_bridge(bridge)
    assert seen_hold == [True]


def test_executor_exposes_form_elicitation_handler_slot_for_adapter_wiring(
    tmp_path: Path,
) -> None:
    ex = AcpExecutor(AcpAgentConfig(command="true", omnigent_mcp=False), cwd=str(tmp_path))
    assert hasattr(ex, "_form_elicitation_handler")
    assert ex._form_elicitation_handler is None
    assert ex.form_elicitation_handler() is None

    async def _stub(eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
        return {"action": "cancel"}

    ex._form_elicitation_handler = _stub
    assert ex.form_elicitation_handler() is _stub


@pytest.mark.asyncio
async def test_cancel_all_blocked_write_cancels_all_cards_without_orphans() -> None:
    """Cancelling cancel_all while blocked on the first write leaves zero parked cards."""
    queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx = TurnContext("resp_blk", queue, asyncio.Event(), session_id="conv_blk")
    recorded_reasons: list[tuple[str, str | None]] = []
    ctx.set_elicitation_settle_reason = lambda eid, reason: recorded_reasons.append(  # type: ignore[attr-defined]
        (eid, reason)
    )

    class _AdapterStub:
        def __init__(self, turn_ctx: TurnContext) -> None:
            self._current_ctx = turn_ctx

        def _callback_context(self) -> TurnContext:
            return self._current_ctx

        async def _stable_form_elicitation_handler(
            self, eid: str, params: ElicitationRequestParams
        ) -> ElicitationResult:
            return await self._current_ctx.elicit(eid, params)

    write_started = asyncio.Event()
    unblock_write = asyncio.Event()

    class _BlockingPort(_FakePort):
        async def send_raw(self, payload: dict[str, Any]) -> None:
            write_started.set()
            await unblock_write.wait()
            await super().send_raw(payload)

    adapter = _AdapterStub(ctx)
    port = _BlockingPort(handler=adapter._stable_form_elicitation_handler)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)

    await bridge.handle(_make_create(101))
    await bridge.handle(_make_create(102))
    ev1 = await asyncio.wait_for(queue.get(), timeout=5)
    ev2 = await asyncio.wait_for(queue.get(), timeout=5)
    assert isinstance(ev1, ElicitationRequestEvent)
    assert isinstance(ev2, ElicitationRequestEvent)
    assert len(ctx._pending_elicitations) == 2

    cancel_task = asyncio.create_task(bridge.cancel_all(reason="agent_gone"))
    await asyncio.wait_for(write_started.wait(), timeout=5)
    cancel_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancel_task

    bridge.abandon_all()
    await asyncio.sleep(0)
    assert not bridge.pending
    assert ctx._pending_elicitations == {}
    assert sorted(eid for eid, _ in recorded_reasons) == sorted(
        [ev1.elicitation_id, ev2.elicitation_id]
    )
    assert all(reason == "agent_gone" for _, reason in recorded_reasons)


@pytest.mark.asyncio
async def test_abnormal_exit_elicitation_cancel_respects_drain_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stuck _write_lock during abnormal-exit bridge cancel_all obeys the drain deadline."""
    monkeypatch.setattr(acp_executor_module, "_ABNORMAL_EXIT_DRAIN_TIMEOUT_SECONDS", 0.05)
    ex, _log = _setup_executor(tmp_path, "hang_pending", opted=True)
    parked = asyncio.Event()
    cancelled = asyncio.Event()
    recorded_reasons: list[tuple[str, str | None]] = []

    class _RecordingHandler:
        def set_elicitation_settle_reason(self, eid: str, reason: str | None) -> None:
            recorded_reasons.append((eid, reason))

        async def __call__(self, eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
            parked.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return {"action": "cancel"}

    ex._form_elicitation_handler = _RecordingHandler()
    gen = ex.run_turn([{"role": "user", "content": "go"}], [], "")

    async def _consume() -> None:
        async for _ in gen:
            pass

    lock_acquired = asyncio.Event()
    release_lock = asyncio.Event()

    async def _hold_lock() -> None:
        async with ex._write_lock:
            lock_acquired.set()
            await release_lock.wait()

    turn_task = asyncio.create_task(_consume())
    holder: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(parked.wait(), timeout=10)
        holder = asyncio.create_task(_hold_lock())
        await asyncio.wait_for(lock_acquired.wait(), timeout=5)
        turn_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(turn_task, timeout=2.0)
        await asyncio.wait_for(gen.aclose(), timeout=2.0)
        assert ex._proc is None
        assert cancelled.is_set()
        assert len(recorded_reasons) == 1
        assert recorded_reasons[0][1] == "agent_gone"
    finally:
        release_lock.set()
        if holder is not None and not holder.done():
            await holder
        await ex.close()


@pytest.mark.asyncio
async def test_abnormal_exit_zero_remaining_drain_budget_still_settles_cards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When queued-request drain exhausts the budget (remaining=0), cards are still settled."""
    monkeypatch.setattr(acp_executor_module, "_ABNORMAL_EXIT_DRAIN_TIMEOUT_SECONDS", 0.05)
    ex, _log = _setup_executor(tmp_path, "hang_pending", opted=True)
    queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx = TurnContext("resp_zero", queue, asyncio.Event(), session_id="conv_zero")
    recorded_reasons: list[tuple[str, str | None]] = []
    ctx.set_elicitation_settle_reason = lambda eid, reason: recorded_reasons.append(  # type: ignore[attr-defined]
        (eid, reason)
    )

    class _AdapterStub:
        def __init__(self, turn_ctx: TurnContext) -> None:
            self._current_ctx = turn_ctx

        def _callback_context(self) -> TurnContext:
            return self._current_ctx

        async def _stable_form_elicitation_handler(
            self, eid: str, params: ElicitationRequestParams
        ) -> ElicitationResult:
            return await self._current_ctx.elicit(eid, params)

    adapter = _AdapterStub(ctx)
    ex._form_elicitation_handler = adapter._stable_form_elicitation_handler

    orig_answer_queued = ex._answer_queued_agent_requests

    async def _slow_queued_drain(*, code: int = -32800) -> None:
        await orig_answer_queued(code=code)
        # Spend the full drain budget synchronously so remaining == 0.0 on return.
        time.sleep(0.06)

    monkeypatch.setattr(ex, "_answer_queued_agent_requests", _slow_queued_drain)
    state_at_abort: list[tuple[bool, bool]] = []
    orig_abort = ex._abort_stuck_transport

    async def _spy_abort() -> None:
        router = ex._agent_request_router
        br = router.elicitation_bridge if router is not None else None
        fut = next(iter(ctx._pending_elicitations.values()), None)
        state_at_abort.append((bool(br and br.pending), fut is None or fut.done()))
        await orig_abort()

    monkeypatch.setattr(ex, "_abort_stuck_transport", _spy_abort)
    gen = ex.run_turn([{"role": "user", "content": "go"}], [], "")

    async def _consume() -> None:
        async for _ in gen:
            pass

    turn_task = asyncio.create_task(_consume())
    try:
        req_ev = await asyncio.wait_for(queue.get(), timeout=10)
        assert isinstance(req_ev, ElicitationRequestEvent)
        assert req_ev.elicitation_id in ctx._pending_elicitations
        turn_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(turn_task, timeout=2.0)
        await asyncio.wait_for(gen.aclose(), timeout=2.0)
        assert state_at_abort == [(False, True)]
        assert ex._agent_request_router is not None
        bridge = ex._agent_request_router.elicitation_bridge
        assert bridge is not None
        assert not bridge.pending
        assert ctx._pending_elicitations == {}
        assert recorded_reasons == [(req_ev.elicitation_id, "agent_gone")]
    finally:
        await ex.close()


@pytest.mark.asyncio
async def test_queued_drain_timeout_settles_cards_before_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Queued-request drain timeout settles bridge cards before _abort_stuck_transport."""
    monkeypatch.setattr(acp_executor_module, "_ABNORMAL_EXIT_DRAIN_TIMEOUT_SECONDS", 0.05)
    ex, _log = _setup_executor(tmp_path, "hang_pending", opted=True)
    queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx = TurnContext("resp_qto", queue, asyncio.Event(), session_id="conv_qto")

    class _AdapterStub:
        def __init__(self, turn_ctx: TurnContext) -> None:
            self._current_ctx = turn_ctx

        def _callback_context(self) -> TurnContext:
            return self._current_ctx

        async def _stable_form_elicitation_handler(
            self, eid: str, params: ElicitationRequestParams
        ) -> ElicitationResult:
            return await self._current_ctx.elicit(eid, params)

    adapter = _AdapterStub(ctx)
    ex._form_elicitation_handler = adapter._stable_form_elicitation_handler

    async def _hung_queued_drain(*, code: int = -32800) -> None:
        await asyncio.Event().wait()

    state_at_abort: list[tuple[bool, bool]] = []
    orig_abort = ex._abort_stuck_transport

    async def _spy_abort() -> None:
        router = ex._agent_request_router
        br = router.elicitation_bridge if router is not None else None
        fut = next(iter(ctx._pending_elicitations.values()), None)
        state_at_abort.append((bool(br and br.pending), fut is None or fut.done()))
        await orig_abort()

    monkeypatch.setattr(ex, "_answer_queued_agent_requests", _hung_queued_drain)
    monkeypatch.setattr(ex, "_abort_stuck_transport", _spy_abort)
    gen = ex.run_turn([{"role": "user", "content": "go"}], [], "")

    async def _consume() -> None:
        async for _ in gen:
            pass

    turn_task = asyncio.create_task(_consume())
    try:
        req_ev = await asyncio.wait_for(queue.get(), timeout=10)
        assert isinstance(req_ev, ElicitationRequestEvent)
        turn_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(turn_task, timeout=2.0)
        await asyncio.wait_for(gen.aclose(), timeout=2.0)
        assert state_at_abort == [(False, True)]
        assert ctx._pending_elicitations == {}
    finally:
        await ex.close()


@pytest.mark.asyncio
async def test_withdrawal_first_not_overtaken_by_queued_resolve() -> None:
    """Queued withdrawal-first + resolve-second yields -32800; resolve-first yields accept."""
    queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx = TurnContext("resp_ord", queue, asyncio.Event(), session_id="conv_ord")
    recorded_reasons: list[tuple[str, str | None]] = []
    ctx.set_elicitation_settle_reason = lambda eid, reason: recorded_reasons.append(  # type: ignore[attr-defined]
        (eid, reason)
    )

    class _AdapterStub:
        def __init__(self, turn_ctx: TurnContext) -> None:
            self._current_ctx = turn_ctx

        def _callback_context(self) -> TurnContext:
            return self._current_ctx

        async def _stable_form_elicitation_handler(
            self, eid: str, params: ElicitationRequestParams
        ) -> ElicitationResult:
            return await self._current_ctx.elicit(eid, params)

    adapter = _AdapterStub(ctx)
    port = _FakePort(handler=adapter._stable_form_elicitation_handler)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)

    await bridge.handle(_make_create(120))
    req_ev = await asyncio.wait_for(queue.get(), timeout=5)
    assert isinstance(req_ev, ElicitationRequestEvent)

    # Queue withdrawal first and resolve second as separate loop callbacks.
    loop = asyncio.get_running_loop()
    cancel_task = asyncio.create_task(
        bridge.handle(
            {"jsonrpc": "2.0", "method": "$/cancel_request", "params": {"requestId": 120}}
        )
    )
    resolve_outcome: list[bool] = []

    def _late_resolve() -> None:
        resolve_outcome.append(
            ctx._complete_elicitation(
                req_ev.elicitation_id,
                ElicitationResult(action="accept", content={"choice": "late"}),
            )
        )

    loop.call_soon(_late_resolve)
    await asyncio.wait_for(cancel_task, timeout=5)
    await _drain_bridge(bridge)
    assert resolve_outcome == [False]
    assert port.sent == []
    assert port.errors == [(120, -32800, "Request cancelled", None)]
    assert recorded_reasons == [(req_ev.elicitation_id, "withdrawn")]

    # Drain the resolved event from req 120, then test resolve-first + withdrawal-second.
    resolved_ev = await asyncio.wait_for(queue.get(), timeout=5)
    assert resolved_ev.elicitation_id == req_ev.elicitation_id
    await bridge.handle(_make_create(121))
    req_ev2 = await asyncio.wait_for(queue.get(), timeout=5)
    assert isinstance(req_ev2, ElicitationRequestEvent)
    resolve2_outcome: list[bool] = []
    cancel2_holder: list[asyncio.Task[None]] = []

    def _first_resolve() -> None:
        resolve2_outcome.append(
            ctx._complete_elicitation(
                req_ev2.elicitation_id,
                ElicitationResult(action="accept", content={"choice": "first"}),
            )
        )

    def _second_cancel() -> None:
        cancel2_holder.append(
            asyncio.create_task(
                bridge.handle(
                    {"jsonrpc": "2.0", "method": "$/cancel_request", "params": {"requestId": 121}}
                )
            )
        )

    loop.call_soon(_first_resolve)
    loop.call_soon(_second_cancel)
    await asyncio.sleep(0)
    await asyncio.wait_for(cancel2_holder[0], timeout=5)
    await _drain_bridge(bridge)
    assert resolve2_outcome == [True]
    assert port.sent == [
        {
            "jsonrpc": "2.0",
            "id": 121,
            "result": {"action": "accept", "content": {"choice": "first"}},
        },
    ]
    assert len(port.errors) == 1


@pytest.mark.asyncio
async def test_duplicate_id_during_blocked_reply_write_rejected_with_32600() -> None:
    """A duplicate id arriving while the first reply is blocked on send_raw gets -32600."""
    gate: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
    write_started = asyncio.Event()
    release_write = asyncio.Event()

    async def handler(eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
        return await gate

    class _WriteLockedPort(_FakePort):
        async def send_raw(self, payload: dict[str, Any]) -> None:
            if payload.get("id") == 210:
                write_started.set()
                await release_write.wait()
            await super().send_raw(payload)

    port = _WriteLockedPort(handler=handler)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)
    await bridge.handle(_make_create(210))
    gate.set_result({"action": "accept", "content": {"choice": "first"}})
    await asyncio.wait_for(write_started.wait(), timeout=5)
    # First card is settled (bridge.pending is False) while its wire reply is still in flight.
    assert not bridge.pending

    await bridge.handle(_make_create(210))
    assert port.errors == [
        (
            None,
            -32600,
            "Duplicate in-flight elicitation request id: 210",
            {"reason": "duplicate_id", "requestId": 210},
        )
    ]
    release_write.set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert port.sent == [
        {
            "jsonrpc": "2.0",
            "id": 210,
            "result": {"action": "accept", "content": {"choice": "first"}},
        },
    ]
    correlated_210 = [m for m in port.sent if m.get("id") == 210] + [
        e for e in port.errors if e[0] == 210
    ]
    assert len(correlated_210) == 1


@pytest.mark.asyncio
async def test_cancel_all_finally_does_not_clear_reused_wire_id_reservation() -> None:
    """Old cancel_all finally preserves a reused id wire reservation after it leaves _pending."""
    write12_started = asyncio.Event()
    unblock_write12 = asyncio.Event()
    write11_reused_started = asyncio.Event()
    unblock_write11_reused = asyncio.Event()
    reused_gate: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
    call_count = 0

    async def handler(eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        if call_count <= 2:
            await asyncio.Event().wait()
            return {"action": "cancel"}
        return await reused_gate

    class _BlockWritesPort(_FakePort):
        async def send_raw(self, payload: dict[str, Any]) -> None:
            if payload.get("id") == 12:
                write12_started.set()
                await unblock_write12.wait()
            elif payload.get("id") == 11 and payload.get("result", {}).get("action") == "accept":
                write11_reused_started.set()
                await unblock_write11_reused.wait()
            await super().send_raw(payload)

    port = _BlockWritesPort(handler=handler)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)
    await bridge.handle(_make_create(11))
    await bridge.handle(_make_create(12))

    cancel_task = asyncio.create_task(bridge.cancel_all(reason="agent_gone"))
    await asyncio.wait_for(write12_started.wait(), timeout=5)
    # 11 finished writing, so reusing 11 is legal; resolve reused 11 so it leaves _pending
    # and blocks on its own wire write BEFORE the old cancel_task finishes.
    await bridge.handle(_make_create(11))
    reused_gate.set_result({"action": "accept", "content": {"choice": "fresh"}})
    await asyncio.wait_for(write11_reused_started.wait(), timeout=5)
    assert not bridge.pending

    cancel_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancel_task

    # Even though bridge.pending is False, the reused 11 wire reservation must survive.
    await bridge.handle(_make_create(11))
    assert port.errors == [
        (
            None,
            -32600,
            "Duplicate in-flight elicitation request id: 11",
            {"reason": "duplicate_id", "requestId": 11},
        )
    ]
    unblock_write11_reused.set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert [m for m in port.sent if m.get("id") == 11] == [
        {"jsonrpc": "2.0", "id": 11, "result": {"action": "cancel"}},
        {
            "jsonrpc": "2.0",
            "id": 11,
            "result": {"action": "accept", "content": {"choice": "fresh"}},
        },
    ]


@pytest.mark.asyncio
async def test_stale_handler_after_id_reuse_cannot_settle_new_request() -> None:
    """A withdrawn handler catching cancellation and finishing late cannot settle a reused id."""
    old_result_release = asyncio.Event()
    old_error_release = asyncio.Event()
    new_gate_1: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
    new_gate_2: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
    started_old_1 = asyncio.Event()
    started_old_2 = asyncio.Event()
    invocation = 0

    async def handler(eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
        nonlocal invocation
        invocation += 1
        if invocation == 1:
            started_old_1.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await old_result_release.wait()
                return {"action": "accept", "content": {"choice": "stale"}}
        if invocation == 2:
            return await new_gate_1
        if invocation == 3:
            started_old_2.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await old_error_release.wait()
                raise RuntimeError("stale boom") from None
        return await new_gate_2

    port = _FakePort(handler=handler)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)

    # Path 1: stale handler catches CancelledError and returns a late result.
    await bridge.handle(_make_create(401))
    await asyncio.wait_for(started_old_1.wait(), timeout=5)
    await bridge.handle(
        {"jsonrpc": "2.0", "method": "$/cancel_request", "params": {"requestId": 401}}
    )
    await bridge.handle(_make_create(401))
    old_result_release.set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert bridge.pending
    assert port.sent == []
    new_gate_1.set_result({"action": "accept", "content": {"choice": "fresh1"}})
    await _drain_bridge(bridge)
    assert port.sent == [
        {
            "jsonrpc": "2.0",
            "id": 401,
            "result": {"action": "accept", "content": {"choice": "fresh1"}},
        },
    ]

    # Path 2: stale handler catches CancelledError and raises a late error.
    await bridge.handle(_make_create(402))
    await asyncio.wait_for(started_old_2.wait(), timeout=5)
    await bridge.handle(
        {"jsonrpc": "2.0", "method": "$/cancel_request", "params": {"requestId": 402}}
    )
    await bridge.handle(_make_create(402))
    old_error_release.set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert bridge.pending
    new_gate_2.set_result({"action": "accept", "content": {"choice": "fresh2"}})
    await _drain_bridge(bridge)
    assert port.sent[-1] == {
        "jsonrpc": "2.0",
        "id": 402,
        "result": {"action": "accept", "content": {"choice": "fresh2"}},
    }
    assert port.errors == [
        (401, -32800, "Request cancelled", None),
        (402, -32800, "Request cancelled", None),
    ]


@pytest.mark.asyncio
async def test_elicitation_passes_hold_absolute() -> None:
    """Bridge passes hold_absolute=True to handlers that declare that kwarg."""
    received: list[tuple[str, bool]] = []

    async def handler(
        eid: str, params: ElicitationRequestParams, *, hold_absolute: bool = False
    ) -> dict[str, Any]:
        del params
        received.append((eid, hold_absolute))
        return {"action": "accept", "content": {"choice": "yes"}}

    port = _FakePort(handler=handler)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)
    await bridge.handle(_make_create(601))
    await _drain_bridge(bridge)
    assert len(received) == 1
    assert received[0][0].startswith(ELICITATION_ID_PREFIX)
    assert received[0][1] is True
    assert port.sent == [
        {
            "jsonrpc": "2.0",
            "id": 601,
            "result": {"action": "accept", "content": {"choice": "yes"}},
        },
    ]


@pytest.mark.asyncio
async def test_elicitation_max_wait_settles_without_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Max-wait expiry settles unanswered and replies cancel without tearing down the session."""
    monkeypatch.setenv("OMNIGENT_ACP_ELICITATION_MAX_WAIT_S", "0.08")
    ex, log = _setup_executor(tmp_path, "max_wait_followup", opted=True)
    queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx1 = TurnContext("resp_mw_1", queue, asyncio.Event(), session_id="conv_mw")
    recorded_reasons: list[tuple[str, str | None]] = []

    class _AdapterStub:
        def __init__(self, turn_ctx: TurnContext) -> None:
            self._current_ctx: TurnContext | None = turn_ctx

        def _callback_context(self) -> TurnContext | None:
            return self._current_ctx

        def set_elicitation_settle_reason(self, eid: str, reason: str | None) -> None:
            recorded_reasons.append((eid, reason))

        async def handle_form(
            self, eid: str, params: ElicitationRequestParams, *, hold_absolute: bool = False
        ) -> ElicitationResult:
            assert hold_absolute is True
            assert self._current_ctx is not None
            return await self._current_ctx.elicit(eid, params)

    adapter = _AdapterStub(ctx1)
    ex._form_elicitation_handler = adapter.handle_form

    try:
        # Turn 1: elicitation expires after 80ms; card clears unanswered and turn finishes cleanly.
        events1: list[Any] = []
        async for ev in ex.run_turn([{"role": "user", "content": "turn1"}], [], ""):
            events1.append(ev)
        assert any(isinstance(ev, TurnComplete) for ev in events1)
        assert not any(isinstance(ev, ExecutorError) for ev in events1)
        assert ex._proc is not None and ex._proc.returncode is None
        assert ctx1._pending_elicitations == {}

        emitted1: list[Any] = []
        while not queue.empty():
            emitted1.append(queue.get_nowait())
        req1 = next(e for e in emitted1 if isinstance(e, ElicitationRequestEvent))
        res1 = next(e for e in emitted1 if isinstance(e, ElicitationResolvedEvent))
        assert res1.elicitation_id == req1.elicitation_id
        assert res1.reason == "unanswered"
        assert recorded_reasons == [(req1.elicitation_id, "unanswered")]
        assert _responses(log)[1001]["result"] == {"action": "cancel"}

        # Turn 2 on the same live ACP process succeeds with a fresh elicitation.
        queue2: asyncio.Queue[Any] = asyncio.Queue()
        ctx2 = TurnContext("resp_mw_2", queue2, asyncio.Event(), session_id="conv_mw")
        adapter._current_ctx = ctx2

        async def _answer_turn2() -> None:
            req2 = await asyncio.wait_for(queue2.get(), timeout=5)
            assert isinstance(req2, ElicitationRequestEvent)
            ctx2._complete_elicitation(
                req2.elicitation_id,
                ElicitationResult(action="accept", content={"choice": "ok"}),
            )

        answerer = asyncio.create_task(_answer_turn2())
        events2: list[Any] = []
        async for ev in ex.run_turn([{"role": "user", "content": "turn2"}], [], ""):
            events2.append(ev)
        await answerer
        assert any(isinstance(ev, TurnComplete) for ev in events2)
        assert _responses(log)[1002]["result"] == {
            "action": "accept",
            "content": {"choice": "ok"},
        }
    finally:
        await ex.close()


@pytest.mark.asyncio
async def test_out_of_turn_elicitation_answered_cancel_without_card(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Between turns (handler None or _callback_context() -> None), reply cancel with no card."""
    caplog.set_level("ERROR", logger="omnigent.inner.acp_elicitation_bridge")

    # Case 1: handler is None.
    port_none = _FakePort(handler=None)
    bridge_none = AcpElicitationBridge(port_none, meta_namespaces=(_NS,), hold_absolute=True)
    await bridge_none.handle(_make_create(701))
    assert not bridge_none.pending
    assert port_none.sent == [{"jsonrpc": "2.0", "id": 701, "result": {"action": "cancel"}}]
    assert port_none.errors == []

    # Case 2: adapter-bound handler whose _callback_context() returns None (between turns).
    emitted: list[Any] = []
    invoked = False

    class _OutOfTurnAdapter:
        def _callback_context(self) -> Any:
            return None

        async def handle_form(self, eid: str, params: ElicitationRequestParams) -> dict[str, Any]:
            nonlocal invoked
            invoked = True
            emitted.append((eid, params))
            return {"action": "accept", "content": {"choice": "should-not-run"}}

    adapter = _OutOfTurnAdapter()
    port_oot = _FakePort(handler=adapter.handle_form)
    bridge_oot = AcpElicitationBridge(port_oot, meta_namespaces=(_NS,), hold_absolute=True)
    await bridge_oot.handle(_make_create(702))
    assert not bridge_oot.pending
    assert invoked is False
    assert emitted == []
    assert port_oot.sent == [{"jsonrpc": "2.0", "id": 702, "result": {"action": "cancel"}}]
    assert port_oot.errors == []
    assert caplog.records == []


@pytest.mark.asyncio
async def test_max_wait_expiry_blocked_on_write_lock_cancelled_on_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A blocked expiry reply is cancelled on close and never writes to a replacement child."""
    monkeypatch.setenv("OMNIGENT_ACP_ELICITATION_MAX_WAIT_S", "0.05")
    ex, log1 = _setup_executor(tmp_path, "max_wait_blocked_write", opted=True)
    card_opened = asyncio.Event()
    never: asyncio.Future[ElicitationResult] = asyncio.get_running_loop().create_future()

    async def handler(
        eid: str, params: ElicitationRequestParams, *, hold_absolute: bool = False
    ) -> ElicitationResult:
        del eid, params, hold_absolute
        card_opened.set()
        return await never

    ex._form_elicitation_handler = handler

    async def _consume() -> None:
        async for _ev in ex.run_turn([{"role": "user", "content": "turn1"}], [], ""):
            pass

    turn_task = asyncio.create_task(_consume())
    try:
        await asyncio.wait_for(card_opened.wait(), timeout=5)
        router = ex._agent_request_router
        assert router is not None
        bridge = router.elicitation_bridge
        assert bridge is not None

        # Hold _write_lock while the short max-wait timer expires.
        await ex._write_lock.acquire()
        try:
            for _ in range(100):
                if not bridge.pending and bridge._expire_tasks:
                    break
                await asyncio.sleep(0.01)
            assert not bridge.pending
            assert bridge._expire_tasks
            assert 1011 in bridge._in_flight_wire_ids

            # Let the expiry task start and block on _write_lock.acquire().
            await asyncio.sleep(0.02)
            expire_tasks = list(bridge._expire_tasks)

            # Close the executor while the expiry task is blocked on _write_lock.
            turn_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await turn_task
            await ex.close()

            # abandon_all() cancelled the blocked expiry task and cleared its reservation.
            assert bridge._expire_tasks == {}
            assert bridge._in_flight_wire_ids == {}
            assert all(t.cancelling() > 0 or t.cancelled() or t.done() for t in expire_tasks)

            # Spawn a replacement child attached to ex._proc BEFORE releasing _write_lock:
            # without cancellation on abandon_all(), the blocked expiry task would now
            # write a stale cancel for id 1011 straight to the replacement child stdin.
            before_replacement = len(_received(log1))
            await ex._start_process()
            assert ex._proc is not None and ex._proc.returncode is None
        finally:
            ex._write_lock.release()

        # Deterministically await the cancelled expiry tasks finishing after lock release.
        await asyncio.gather(*expire_tasks, return_exceptions=True)

        # Send an initialize probe so the replacement child stdin/log pipeline is proven live.
        await ex._rpc("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        replacement_msgs = _received(log1)[before_replacement:]
        assert any(m.get("method") == "initialize" for m in replacement_msgs)
        assert not any(m.get("id") == 1011 for m in replacement_msgs)
        assert 1011 not in _responses(log1)
        assert bridge._expire_tasks == {}
        assert bridge._in_flight_wire_ids == {}
    finally:
        if not turn_task.done():
            turn_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await turn_task
        await ex.close()


@pytest.mark.asyncio
async def test_elicitation_create_after_ctx_cancelled_replies_cancel_no_card() -> None:
    """An elicitation/create arriving after ctx.cancelled.set() replies cancel without a card."""
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cancelled = asyncio.Event()
    cancelled.set()
    ctx = TurnContext("resp_cancelled", queue, cancelled, session_id="conv_cancelled")
    handler_calls: list[str] = []

    class _AdapterStub:
        def __init__(self, turn_ctx: TurnContext) -> None:
            self._active_turn_ctx = turn_ctx

        def _callback_context(self) -> TurnContext | None:
            return self._active_turn_ctx

        async def _stable_form_elicitation_handler(
            self, eid: str, params: ElicitationRequestParams
        ) -> ElicitationResult:
            handler_calls.append(eid)
            assert self._active_turn_ctx is not None
            return await self._active_turn_ctx.elicit(eid, params)

    adapter = _AdapterStub(ctx)
    port = _FakePort(handler=adapter._stable_form_elicitation_handler)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)

    await bridge.handle(_make_create(1201))
    assert handler_calls == []
    assert not bridge.pending
    assert queue.empty()
    assert port.sent == [{"jsonrpc": "2.0", "id": 1201, "result": {"action": "cancel"}}]


@pytest.mark.asyncio
async def test_interrupt_adapter_cancels_elicitation_arriving_during_interrupt() -> None:
    """Late elicitation/create + peer $/cancel_request during interrupt_session replies cancel."""
    from fastapi import Response

    from omnigent.inner.acp_extension_relay import AgentRequestRouter
    from omnigent.runtime.harnesses import _acp_elicitation_scaffold as _elicit_scaffold

    queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx = TurnContext("resp_late_create", queue, asyncio.Event(), session_id="conv_late_create")

    class _AdapterStub:
        def __init__(self, turn_ctx: TurnContext) -> None:
            self._in_flight: dict[str, TurnContext] = {turn_ctx.response_id: turn_ctx}
            self._active_turn_ctx: TurnContext | None = turn_ctx
            self._lock = asyncio.Lock()
            self._session_key = "stub"
            self._executor: Any = None

        def _callback_context(self) -> TurnContext | None:
            return self._active_turn_ctx

        async def _stable_form_elicitation_handler(
            self, eid: str, params: ElicitationRequestParams
        ) -> ElicitationResult:
            assert self._active_turn_ctx is not None
            return await self._active_turn_ctx.elicit(eid, params)

    adapter = _AdapterStub(ctx)
    port = _FakePort(handler=adapter._stable_form_elicitation_handler)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)

    class _ExecutorStub:
        def __init__(self) -> None:
            self._agent_request_router = AgentRequestRouter(
                relay=None,  # type: ignore[arg-type]
                elicitation_bridge=bridge,
            )

        async def interrupt_session(self, session_key: str) -> bool:
            del session_key
            # The ACP elicitation bridge is fenced before interrupt_session awaits
            # without mutating ctx.cancelled early, so a late elicitation/create
            # followed by peer $/cancel_request never opens a card or emits withdrawn.
            assert not ctx.cancelled.is_set()
            await bridge.handle(_make_create(1202))
            await bridge.handle(
                {"jsonrpc": "2.0", "method": "$/cancel_request", "params": {"requestId": 1202}}
            )
            return True

    adapter._executor = _ExecutorStub()

    async def _base_interrupt() -> Response:
        return Response(status_code=204)

    resp = await _elicit_scaffold.interrupt_adapter_session(adapter, _base_interrupt)
    assert resp.status_code == 204
    assert ctx.cancelled.is_set()
    assert adapter._active_turn_ctx is None
    assert not bridge.pending
    assert queue.empty()
    assert port.sent == [{"jsonrpc": "2.0", "id": 1202, "result": {"action": "cancel"}}]


@pytest.mark.asyncio
async def test_interrupt_adapter_finally_sweep_settles_preexisting_elicitation_as_cancel() -> None:
    """Defense-in-depth finally sweep settles any still-pending elicitation as cancel."""
    from fastapi import Response

    from omnigent.inner.acp_extension_relay import AgentRequestRouter
    from omnigent.runtime.harnesses import _acp_elicitation_scaffold as _elicit_scaffold

    queue: asyncio.Queue[Any] = asyncio.Queue()
    ctx = TurnContext("resp_preexisting", queue, asyncio.Event(), session_id="conv_preexisting")

    class _AdapterStub:
        def __init__(self, turn_ctx: TurnContext) -> None:
            self._in_flight: dict[str, TurnContext] = {turn_ctx.response_id: turn_ctx}
            self._active_turn_ctx: TurnContext | None = turn_ctx
            self._lock = asyncio.Lock()
            self._session_key = "stub"
            self._executor: Any = None

        def _callback_context(self) -> TurnContext | None:
            return self._active_turn_ctx

        async def _stable_form_elicitation_handler(
            self, eid: str, params: ElicitationRequestParams
        ) -> ElicitationResult:
            assert self._active_turn_ctx is not None
            return await self._active_turn_ctx.elicit(eid, params)

    adapter = _AdapterStub(ctx)
    port = _FakePort(handler=adapter._stable_form_elicitation_handler)
    bridge = AcpElicitationBridge(port, meta_namespaces=(_NS,), hold_absolute=True)

    await bridge.handle(_make_create(1203))
    req_ev = await asyncio.wait_for(queue.get(), timeout=5)
    assert isinstance(req_ev, ElicitationRequestEvent)

    class _ExecutorStub:
        def __init__(self) -> None:
            self._agent_request_router = AgentRequestRouter(
                relay=None,  # type: ignore[arg-type]
                elicitation_bridge=bridge,
            )

        async def interrupt_session(self, session_key: str) -> bool:
            del session_key
            return True

    adapter._executor = _ExecutorStub()

    async def _base_interrupt() -> Response:
        return Response(status_code=204)

    resp = await _elicit_scaffold.interrupt_adapter_session(adapter, _base_interrupt)
    assert resp.status_code == 204
    assert not bridge.pending
    resolved_ev = await asyncio.wait_for(queue.get(), timeout=5)
    assert isinstance(resolved_ev, ElicitationResolvedEvent)
    assert resolved_ev.action == "cancel"
    assert resolved_ev.reason is None
    assert port.sent == [{"jsonrpc": "2.0", "id": 1203, "result": {"action": "cancel"}}]
