"""Tests for ACP extension request relay, router, limits, and between-turn handling."""

from __future__ import annotations

import asyncio
import json
import shlex
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE, NamespaceGrant
from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
from omnigent.inner.acp_extension_relay import (
    MAX_KEYS_PER_NAMESPACE,
    MAX_PARAMS_BYTES,
    MAX_SEQ,
    AgentRequestRouter,
    ExtensionRelay,
    get_relay_journal_bytes_total,
    store_key,
)
from omnigent.inner.acp_standard_subagents import ACTION_FEATURES, REPORT_FEATURES
from omnigent.inner.executor import ExecutorError, TurnComplete
from omnigent.runtime.harnesses.session_reports import (
    SessionReportJournal,
    SessionReportJournalBusy,
    SessionReportJournalCapacity,
)

_NS = "com.example/demo"
_ENTRY = "com.example/demo@1"


class _FakePort:
    """Minimal AcpClientPort fake for fast unit coverage of ExtensionRelay."""

    def __init__(
        self,
        *,
        root_session_id: str | None = "s-root",
        identity_ready: bool = True,
        append_exc: BaseException | None = None,
    ) -> None:
        self._root_session_id = root_session_id
        self._identity_ready = identity_ready
        self.append_exc = append_exc
        self.appends: list[dict[str, Any]] = []
        self.sent: list[dict[str, Any]] = []
        self.errors: list[tuple[Any, int, str, dict[str, Any] | None]] = []
        self.fatal_failures: list[BaseException] = []
        self.activity_notes = 0

    @property
    def root_session_id(self) -> str | None:
        return self._root_session_id

    def report_identity_ready(self) -> bool:
        return self._identity_ready

    async def send_raw(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)

    async def reply_error(
        self, req_id: Any, code: int, message: str, data: dict[str, Any] | None = None
    ) -> None:
        self.errors.append((req_id, code, message, data))

    async def append_root_observation(
        self, observation: dict[str, Any], *, latch_on_failure: bool = True
    ) -> None:
        assert latch_on_failure is False
        if self.append_exc is not None:
            raise self.append_exc
        self.appends.append(observation)

    def note_agent_activity(self) -> None:
        self.activity_notes += 1

    def fail_report_delivery(self, exc: BaseException) -> None:
        self.fatal_failures.append(exc)

    @property
    def native_epoch(self) -> str | None:
        return "ep-1"

    def form_elicitation_handler(self) -> Any:
        return None

    def is_known_root_tool_call(self, tool_call_id: str) -> bool:
        return False


def _make_req(
    req_id: int,
    method: str = f"_{_NS}/run_state",
    *,
    session_id: str = "s-root",
    seq: Any = 1,
    state: Any = None,
    slot: Any = ...,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "sessionId": session_id,
        "seq": seq,
        "state": {"phase": "plan"} if state is None else state,
    }
    if slot is not ...:
        params["slot"] = slot
    return {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}


@pytest.mark.asyncio
async def test_relay_stale_duplicate_second_key_and_slot_matrix() -> None:
    port = _FakePort()
    relay = ExtensionRelay(port, (NamespaceGrant(namespace=_NS, majors=(1,)),))
    bytes_before = get_relay_journal_bytes_total()

    # First write seq=2 -> journaled and acked with persistedSeq=2.
    await relay.handle(_make_req(1, seq=2, state={"phase": "plan", "note": None}))
    assert len(port.appends) == 1
    assert port.appends[0] == {
        "extensions": {f"{_NS}/run_state": {"seq": 2, "value": {"phase": "plan", "note": None}}}
    }
    assert port.sent[-1] == {"jsonrpc": "2.0", "id": 1, "result": {"persistedSeq": 2}}
    assert get_relay_journal_bytes_total() > bytes_before
    assert port.activity_notes == 1

    # Duplicate seq=2 and stale seq=1 -> acked with max=2, ZERO extra journal appends.
    await relay.handle(_make_req(2, seq=2, state={"phase": "dup"}))
    await relay.handle(_make_req(3, seq=1, state={"phase": "stale"}))
    assert len(port.appends) == 1
    assert port.sent[-2] == {"jsonrpc": "2.0", "id": 2, "result": {"persistedSeq": 2}}
    assert port.sent[-1] == {"jsonrpc": "2.0", "id": 3, "result": {"persistedSeq": 2}}
    assert port.activity_notes == 3

    # Second key via slot -> independent seq watermark.
    assert store_key(f"_{_NS}/artifact", "plan") == f"{_NS}/artifact#plan"
    await relay.handle(
        _make_req(4, method=f"_{_NS}/artifact", seq=1, state={"body": "md"}, slot="plan")
    )
    assert len(port.appends) == 2
    assert port.appends[1] == {
        "extensions": {f"{_NS}/artifact#plan": {"seq": 1, "value": {"body": "md"}}},
        "extension_relay_stats": {"stale": 2, "invalid_params": 0},
    }
    assert port.sent[-1] == {"jsonrpc": "2.0", "id": 4, "result": {"persistedSeq": 1}}


@pytest.mark.asyncio
async def test_relay_envelope_limits_and_unoffered_namespace() -> None:
    port = _FakePort()
    relay = ExtensionRelay(port, (NamespaceGrant(namespace=_NS, majors=(1,)),))

    # Un-offered namespace and lookalike prefix are not claimed.
    assert not relay.claims(_make_req(10, method="_com.example/other/run_state"))
    assert not relay.claims(_make_req(11, method=f"_{_NS}2/run_state"))
    assert not relay.claims({"jsonrpc": "2.0", "method": f"_{_NS}/run_state", "params": {}})

    # bad_session
    await relay.handle(_make_req(20, session_id="s-child"))
    assert port.errors[-1][1] == -32602
    assert port.errors[-1][3] == {"reason": "bad_session"}
    await relay.handle(_make_req(21, session_id=""))
    assert port.errors[-1][3] == {"reason": "bad_session"}

    # bad_envelope variants: non-dict params, bool seq, seq=0, seq=2**53, non-dict state, bad slot.
    await relay.handle({"jsonrpc": "2.0", "id": 30, "method": f"_{_NS}/run_state", "params": []})
    assert port.errors[-1][3] == {"reason": "bad_envelope"}
    for idx, kwargs in enumerate(
        [
            {"seq": True},
            {"seq": 0},
            {"seq": MAX_SEQ + 1},
            {"state": "not-a-dict"},
            {"slot": "bad/slot"},
            {"slot": ""},
            {"slot": "a" * 65},
            {"slot": None},
        ],
        start=31,
    ):
        await relay.handle(_make_req(idx, **kwargs))
        assert port.errors[-1][1] == -32602
        assert port.errors[-1][3] == {"reason": "bad_envelope"}

    # Exact 480 KiB canonical params accepted; 480 KiB + 1 rejected as too_large.
    shell = {"sessionId": "s-root", "seq": 1, "state": {"p": ""}}
    overhead = len(json.dumps(shell, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    exact_payload = "x" * (MAX_PARAMS_BYTES - overhead)
    await relay.handle(_make_req(50, seq=1, state={"p": exact_payload}))
    assert port.sent[-1] == {"jsonrpc": "2.0", "id": 50, "result": {"persistedSeq": 1}}
    await relay.handle(_make_req(51, seq=2, state={"p": exact_payload + "y"}))
    assert port.errors[-1][1] == -32602
    assert port.errors[-1][3] == {"reason": "too_large"}

    # 64 distinct keys accepted; 65th rejected as too_many_keys.
    relay.reset_epoch()
    port.errors.clear()
    for idx in range(MAX_KEYS_PER_NAMESPACE):
        await relay.handle(_make_req(100 + idx, method=f"_{_NS}/artifact", seq=1, slot=f"k{idx}"))
    assert port.errors == []
    await relay.handle(_make_req(999, method=f"_{_NS}/artifact", seq=1, slot="overflow"))
    assert port.errors[-1][1] == -32602
    assert port.errors[-1][3] == {"reason": "too_many_keys"}


@pytest.mark.asyncio
async def test_clock_floor_seq_accepted_and_supersedes() -> None:
    port = _FakePort()
    relay = ExtensionRelay(port, (NamespaceGrant(namespace=_NS, majors=(1,)),))
    await relay.handle(_make_req(1, seq=3, state={"step": "before"}))
    clock_seq = 1_800_000_000_000_000
    await relay.handle(_make_req(2, seq=clock_seq, state={"step": "after"}))
    assert port.sent[-1] == {"jsonrpc": "2.0", "id": 2, "result": {"persistedSeq": clock_seq}}
    assert port.appends[-1]["extensions"][f"{_NS}/run_state"]["seq"] == clock_seq

    await relay.handle(_make_req(3, seq=1 << 53, state={"step": "too-big"}))
    assert port.errors[-1][1] == -32602
    assert port.errors[-1][3] == {"reason": "bad_envelope"}


@pytest.mark.asyncio
async def test_router_elicitation_slot_sees_requests_and_notifications() -> None:
    port = _FakePort()
    relay = ExtensionRelay(port, (NamespaceGrant(namespace=_NS, majors=(1,)),))
    seen: list[dict[str, Any]] = []

    class _StubBridge:
        def claims(self, msg: dict[str, Any]) -> bool:
            return msg.get("method") in {"elicitation/create", "elicitation/complete"}

        async def handle(self, msg: dict[str, Any]) -> None:
            seen.append(msg)

    router = AgentRequestRouter(relay=relay, elicitation_bridge=_StubBridge())
    req = {"jsonrpc": "2.0", "id": 7, "method": "elicitation/create", "params": {}}
    notif = {"jsonrpc": "2.0", "method": "elicitation/complete", "params": {}}
    assert await router.dispatch(req) is True
    assert await router.dispatch(notif) is True
    assert seen == [req, notif]


@pytest.mark.asyncio
async def test_identity_runtime_error_is_transient_not_fatal() -> None:
    port = _FakePort(append_exc=RuntimeError("context generation missing"))
    relay = ExtensionRelay(port, (NamespaceGrant(namespace=_NS, majors=(1,)),))
    await relay.handle(_make_req(1, seq=1))
    assert port.fatal_failures == []
    assert port.errors[-1][1] == -32603
    assert port.errors[-1][3] == {"reason": "journal_failed", "retryable": True}

    # Retry after condition clears succeeds.
    port.append_exc = None
    await relay.handle(_make_req(2, seq=1))
    assert port.sent[-1] == {"jsonrpc": "2.0", "id": 2, "result": {"persistedSeq": 1}}


# ── Scripted stdio ACP agent tests exercising real AcpExecutor + SessionReportJournal ──

_SCRIPTED_RELAY_AGENT = r"""
import json, os, sys, time
record_path, mode = sys.argv[1], sys.argv[2]
turn = 0

def send(payload):
    print(json.dumps(payload), flush=True)

def read_msg():
    line = sys.stdin.readline()
    if not line:
        return None
    with open(record_path, "a", encoding="utf-8") as f:
        f.write(line)
    return json.loads(line)

def send_ext(req_id, method, seq, state):
    send({
        "jsonrpc": "2.0",
        "id": req_id,
        "method": method,
        "params": {"sessionId": "ext-s1", "seq": seq, "state": state},
    })

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    if method == "initialize":
        caps = {"_meta": {}}
        if mode != "non-opted":
            caps["_meta"]["com.example/demo"] = {"version": 1, "features": []}
        if mode == "std-subagents":
            caps["subagents"] = {}
        res = {"protocolVersion": 1, "agentCapabilities": caps}
        send({"jsonrpc": "2.0", "id": msg["id"], "result": res})
    elif method == "session/new":
        if mode == "before-bind":
            send_ext("ext-early", "_com.example/demo/run_state", 1, {"phase": "boot"})
            _early_reply = read_msg()
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"sessionId": "ext-s1"}})
        if mode == "startup-race":
            trigger = record_path + ".go"
            while not os.path.exists(trigger):
                time.sleep(0.005)
            send_ext("ext-pre", "_com.example/demo/run_state", 1, {"phase": "pre"})
            _pre_reply = read_msg()
            # Wait until test signals negotiation committed, then retry with same seq.
            retry_trigger = record_path + ".retry"
            while not os.path.exists(retry_trigger):
                time.sleep(0.005)
            send_ext("ext-retry", "_com.example/demo/run_state", 1, {"phase": "startup"})
    elif method == "session/prompt":
        turn += 1
        prompt_id = msg["id"]
        if mode == "inline-while-blocked":
            # Block run_turn on permission, then send extension request BEFORE it resolves.
            perm_params = {
                "sessionId": "ext-s1",
                "toolCall": {"toolCallId": "tc-1", "title": "run"},
                "options": [{"optionId": "allow", "name": "Allow", "kind": "allow_once"}],
            }
            send({
                "jsonrpc": "2.0",
                "id": "perm-1",
                "method": "session/request_permission",
                "params": perm_params,
            })
            send_ext("ext-1", "_com.example/demo/run_state", 1, {"phase": "running", "note": None})
            first = read_msg()
            second = read_msg()
            order = [first.get("id"), second.get("id")]
            res = {"stopReason": "end_turn", "order": order}
            send({"jsonrpc": "2.0", "id": prompt_id, "result": res})
        elif mode == "non-opted":
            send_ext("ext-1", "_com.example/demo/run_state", 1, {"phase": "running"})
            _reply = read_msg()
            send({"jsonrpc": "2.0", "id": prompt_id, "result": {"stopReason": "end_turn"}})
        elif mode == "unoffered":
            send_ext("ext-1", "_com.example/other/run_state", 1, {"phase": "running"})
            _reply = read_msg()
            send({"jsonrpc": "2.0", "id": prompt_id, "result": {"stopReason": "end_turn"}})
        elif mode == "busy-retry":
            send_ext("ext-1", "_com.example/demo/run_state", 1, {"try": 1})
            _r1 = read_msg()
            send_ext("ext-2", "_com.example/demo/run_state", 1, {"try": 2})
            _r2 = read_msg()
            send({"jsonrpc": "2.0", "id": prompt_id, "result": {"stopReason": "end_turn"}})
        elif mode == "fatal-capacity":
            send_ext("ext-1", "_com.example/demo/run_state", 1, {"big": 1})
            # Wait for EOF — no JSON-RPC reply should arrive; process should be stopped.
            _ = read_msg()
        elif mode == "before-bind":
            send_ext("ext-2", "_com.example/demo/run_state", 1, {"phase": "bound"})
            _r2 = read_msg()
            send({"jsonrpc": "2.0", "id": prompt_id, "result": {"stopReason": "end_turn"}})
        elif mode == "between-turns":
            if turn == 1:
                send({"jsonrpc": "2.0", "id": prompt_id, "result": {"stopReason": "end_turn"}})
                # Send extension request while idle BEFORE turn 2 starts.
                send_ext("ext-idle", "_com.example/demo/run_state", 1, {"phase": "between"})
                _idle_reply = read_msg()
            else:
                send({"jsonrpc": "2.0", "id": prompt_id, "result": {"stopReason": "end_turn"}})
        elif mode == "startup-race":
            send({"jsonrpc": "2.0", "id": prompt_id, "result": {"stopReason": "end_turn"}})
        elif mode == "cancel-lock":
            send_ext("ext-in-flight", "_com.example/demo/run_state", 1, {"phase": "first"})
            trigger = record_path + ".go2"
            while not os.path.exists(trigger):
                time.sleep(0.005)
            send_ext("ext-queued", "_com.example/demo/run_state", 2, {"phase": "second"})
            _ = read_msg()
            _ = read_msg()
            send({"jsonrpc": "2.0", "id": prompt_id, "result": {"stopReason": "end_turn"}})
        elif mode == "std-subagents":
            # Associate child-1, park a child permission gate, then send extension request.
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": "ext-s1",
                    "update": {
                        "sessionUpdate": "subagent_update",
                        "sessionId": "child-1",
                        "title": "worker",
                    },
                },
            })
            send({
                "jsonrpc": "2.0",
                "id": "child-perm-1",
                "method": "session/request_permission",
                "params": {
                    "sessionId": "child-1",
                    "toolCall": {"title": "shell", "rawInput": {"tool": "bash"}},
                    "options": [{"optionId": "allow-once", "kind": "allow_once"}],
                },
            })
            send_ext("ext-1", "_com.example/demo/run_state", 1, {"phase": "sub"})
            _first = read_msg()
            _second = read_msg()
            send({"jsonrpc": "2.0", "id": prompt_id, "result": {"stopReason": "end_turn"}})
"""


def _agent_cmd(tmp_path: Path, mode: str) -> tuple[str, Path]:
    script = tmp_path / f"relay_agent_{mode}.py"
    script.write_text(_SCRIPTED_RELAY_AGENT, encoding="utf-8")
    record = tmp_path / f"wire_{mode}.ndjson"
    return shlex.join([sys.executable, str(script), str(record), mode]), record


def _wire_messages(record: Path) -> list[dict[str, Any]]:
    if not record.exists():
        return []
    return [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines() if line]


def _setup_executor(
    tmp_path: Path,
    mode: str,
    *,
    opted: bool,
    standard_subagents: bool = False,
) -> tuple[AcpExecutor, SessionReportJournal, Path]:
    cmd, record = _agent_cmd(tmp_path, mode)
    journal = SessionReportJournal(
        f"conv_{mode}",
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / f"journal_{mode}",
    )
    journal.acquire_owner()
    ex = AcpExecutor(
        AcpAgentConfig(
            command=cmd,
            acp_extensions=("com.example/demo@1",) if opted else (),
            standard_subagents=standard_subagents,
        ),
        cwd=str(tmp_path),
    )
    if standard_subagents:
        ex.enable_standard_subagents(REPORT_FEATURES, ACTION_FEATURES)
    if opted:
        ex.enable_session_extensions(
            requested=("com.example/demo@1",),
            observed=True,
            report_features=(*REPORT_FEATURES, EXTENSION_RELAY_FEATURE),
        )
    if opted or standard_subagents:
        ex.set_session_report_sink(journal)
        ex.bind_session_action_origin("tok-1", None, "gen-1", "ctx-1", response_id="resp-1")
    return ex, journal, record


@pytest.mark.asyncio
async def test_inline_ack_while_turn_blocked_on_permission(tmp_path: Path) -> None:
    ex, journal, record = _setup_executor(tmp_path, "inline-while-blocked", opted=True)
    perm_gate = asyncio.Event()
    perm_started = asyncio.Event()

    async def _on_permission(_tool_name: str, _tool_input: dict[str, Any]) -> bool:
        perm_started.set()
        await perm_gate.wait()
        return True

    ex._elicitation_handler = _on_permission
    activity_calls = 0
    real_note_activity = ex.note_agent_activity

    def _spy_note_activity() -> None:
        nonlocal activity_calls
        activity_calls += 1
        real_note_activity()

    ex.note_agent_activity = _spy_note_activity  # type: ignore[method-assign]

    async def _drive() -> list[Any]:
        return [ev async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], "")]

    task = asyncio.create_task(_drive())
    try:
        await asyncio.wait_for(perm_started.wait(), timeout=5.0)
        # Wait until ext-1 reply is written while permission is still parked.
        for _ in range(100):
            msgs = _wire_messages(record)
            if any(m.get("id") == "ext-1" for m in msgs):
                break
            await asyncio.sleep(0.02)
        msgs_before = _wire_messages(record)
        assert any(
            m.get("id") == "ext-1" and m.get("result") == {"persistedSeq": 1} for m in msgs_before
        )
        assert not any(m.get("id") == "perm-1" for m in msgs_before)
        assert activity_calls >= 1

        perm_gate.set()
        events = await asyncio.wait_for(task, timeout=5.0)
    finally:
        await ex.close()

    assert any(isinstance(ev, TurnComplete) for ev in events)
    obs = [
        r.data["operation"]["observation"]
        for r in journal.get_after(0, subscriber_generation="sub-1").records
        if r.kind == "observation.patch"
    ]
    ext_obs = [o["extensions"] for o in obs if "extensions" in o]
    assert ext_obs == [
        {"com.example/demo/run_state": {"seq": 1, "value": {"phase": "running", "note": None}}}
    ]


@pytest.mark.asyncio
async def test_non_opted_extension_request_is_method_not_found(tmp_path: Path) -> None:
    ex, journal, record = _setup_executor(tmp_path, "non-opted", opted=False)
    assert ex._agent_request_router is None
    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], "")]
    finally:
        await ex.close()
    assert any(isinstance(ev, TurnComplete) for ev in events)
    ext_reply = next(m for m in _wire_messages(record) if m.get("id") == "ext-1")
    assert ext_reply["error"]["code"] == -32601
    assert not journal.get_after(0, subscriber_generation="sub-1").records


@pytest.mark.asyncio
async def test_unoffered_namespace_in_opted_session_is_method_not_found(tmp_path: Path) -> None:
    ex, _journal, record = _setup_executor(tmp_path, "unoffered", opted=True)
    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], "")]
    finally:
        await ex.close()
    assert any(isinstance(ev, TurnComplete) for ev in events)
    ext_reply = next(m for m in _wire_messages(record) if m.get("id") == "ext-1")
    assert ext_reply["error"]["code"] == -32601


@pytest.mark.asyncio
async def test_transient_journal_busy_returns_retryable_and_rolls_back_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex, journal, record = _setup_executor(tmp_path, "busy-retry", opted=True)
    real_append = journal.append
    busy_fired = False

    def _flaky_append(report: Any) -> Any:
        nonlocal busy_fired
        if (
            not busy_fired
            and report.kind == "observation.patch"
            and "extensions" in report.data["operation"]["observation"]
        ):
            busy_fired = True
            raise SessionReportJournalBusy("journal locked")
        return real_append(report)

    monkeypatch.setattr(journal, "append", _flaky_append)
    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], "")]
    finally:
        await ex.close()

    assert busy_fired is True
    assert any(isinstance(ev, TurnComplete) for ev in events)
    wire = _wire_messages(record)
    r1 = next(m for m in wire if m.get("id") == "ext-1")
    r2 = next(m for m in wire if m.get("id") == "ext-2")
    assert r1["error"]["code"] == -32603
    assert r1["error"]["data"] == {"reason": "journal_failed", "retryable": True}
    assert r2["result"] == {"persistedSeq": 1}


@pytest.mark.asyncio
async def test_fatal_journal_capacity_stops_process_and_fails_turn_with_delivery_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex, journal, record = _setup_executor(tmp_path, "fatal-capacity", opted=True)
    real_append = journal.append

    def _cap_append(report: Any) -> Any:
        if (
            report.kind == "observation.patch"
            and "extensions" in report.data["operation"]["observation"]
        ):
            raise SessionReportJournalCapacity("disk full")
        return real_append(report)

    monkeypatch.setattr(journal, "append", _cap_append)
    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], "")]
    finally:
        await ex.close()

    errors = [ev for ev in events if isinstance(ev, ExecutorError)]
    assert len(errors) == 1
    assert errors[0].code == "acp_extension_delivery_failed"
    assert errors[0].retryable is False
    # No JSON-RPC reply sent for the fatally failed extension frame.
    assert not any(m.get("id") == "ext-1" for m in _wire_messages(record))


@pytest.mark.asyncio
async def test_run_state_between_turns_acked(tmp_path: Path) -> None:
    ex, journal, record = _setup_executor(tmp_path, "between-turns", opted=True)
    try:
        ev1 = [ev async for ev in ex.run_turn([{"role": "user", "content": "turn 1"}], [], "")]
        assert any(isinstance(ev, TurnComplete) for ev in ev1)
        # Wait for the between-turn request to be acked BEFORE turn 2 starts.
        for _ in range(100):
            msgs = _wire_messages(record)
            if any(m.get("id") == "ext-idle" for m in msgs):
                break
            await asyncio.sleep(0.02)
        idle_reply = next(m for m in _wire_messages(record) if m.get("id") == "ext-idle")
        assert idle_reply["result"] == {"persistedSeq": 1}

        ev2 = [ev async for ev in ex.run_turn([{"role": "user", "content": "turn 2"}], [], "")]
        assert any(isinstance(ev, TurnComplete) for ev in ev2)
    finally:
        await ex.close()

    ext_values = [
        r.data["operation"]["observation"]["extensions"]
        for r in journal.get_after(0, subscriber_generation="sub-1").records
        if r.kind == "observation.patch" and "extensions" in r.data["operation"]["observation"]
    ]
    assert ext_values == [
        {"com.example/demo/run_state": {"seq": 1, "value": {"phase": "between"}}}
    ]


@pytest.mark.asyncio
async def test_run_state_before_bind_gets_retryable(tmp_path: Path) -> None:
    ex, _journal, record = _setup_executor(tmp_path, "before-bind", opted=True)
    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], "")]
    finally:
        await ex.close()

    assert any(isinstance(ev, TurnComplete) for ev in events)
    wire = _wire_messages(record)
    early = next(m for m in wire if m.get("id") == "ext-early")
    assert early["error"]["code"] == -32603
    assert early["error"]["data"] == {"reason": "journal_failed", "retryable": True}
    bound = next(m for m in wire if m.get("id") == "ext-2")
    assert bound["result"] == {"persistedSeq": 1}


@pytest.mark.asyncio
async def test_pre_lock_startup_relay_returns_retryable_then_succeeds_after_negotiation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relay arriving before initial negotiation acquires the lock gets retryable -32603."""
    ex, journal, record = _setup_executor(tmp_path, "startup-race", opted=True)
    orig_call_sink = ex._call_report_sink
    neg_paused = asyncio.Event()
    release_neg = asyncio.Event()

    async def _pause_before_lock(operation: Any, *args: Any) -> Any:
        if getattr(operation, "__name__", "") == "_locked" and not neg_paused.is_set():
            neg_paused.set()
            await release_neg.wait()
        return await orig_call_sink(operation, *args)

    monkeypatch.setattr(ex, "_call_report_sink", _pause_before_lock)

    async def _drive() -> list[Any]:
        return [ev async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], "")]

    task = asyncio.create_task(_drive())
    try:
        # Pause negotiation BEFORE it acquires _report_append_lock.
        await asyncio.wait_for(neg_paused.wait(), timeout=5.0)
        # Dispatch ext-pre while negotiation has not committed yet.
        Path(f"{record}.go").write_text("go", encoding="utf-8")
        for _ in range(100):
            if any(m.get("id") == "ext-pre" for m in _wire_messages(record)):
                break
            await asyncio.sleep(0.02)
        pre_reply = next(m for m in _wire_messages(record) if m.get("id") == "ext-pre")
        assert pre_reply["error"]["code"] == -32603
        assert pre_reply["error"]["data"] == {"reason": "journal_failed", "retryable": True}
        assert journal.get_after(0, subscriber_generation="sub-1").records == ()
        # Release negotiation so ingress 1 commits, then trigger the retry.
        release_neg.set()
        for _ in range(100):
            if ex.extension_relay_ready():
                break
            await asyncio.sleep(0.02)
        assert ex.extension_relay_ready() is True
        Path(f"{record}.retry").write_text("retry", encoding="utf-8")
        for _ in range(100):
            if any(m.get("id") == "ext-retry" for m in _wire_messages(record)):
                break
            await asyncio.sleep(0.02)
        events = await asyncio.wait_for(task, timeout=5.0)
    finally:
        release_neg.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await ex.close()

    assert any(isinstance(ev, TurnComplete) for ev in events)
    assert ex._report_failure is None
    retry_reply = next(m for m in _wire_messages(record) if m.get("id") == "ext-retry")
    assert retry_reply["result"] == {"persistedSeq": 1}
    records = journal.get_after(0, subscriber_generation="sub-1").records
    assert [r.ingress_sequence for r in records] == [1, 2]
    assert "extension_negotiation" in records[0].data["operation"]["observation"]
    assert "extensions" in records[1].data["operation"]["observation"]


@pytest.mark.asyncio
async def test_canceled_append_does_not_allow_concurrent_append_to_overtake_ingress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Canceling an awaiting append while sink.append runs keeps thread lock until finish."""
    ex, journal, _record = _setup_executor(tmp_path, "startup-race", opted=True)
    real_append = journal.append
    ingress1_started = threading.Event()
    release_ingress1 = threading.Event()
    observed_order: list[int] = []

    def _gated_append(report: Any) -> Any:
        observed_order.append(report.ingress_sequence)
        if report.ingress_sequence == 1:
            ingress1_started.set()
            release_ingress1.wait(timeout=5.0)
        return real_append(report)

    monkeypatch.setattr(journal, "append", _gated_append)

    async def _drive() -> list[Any]:
        return [ev async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], "")]

    task = asyncio.create_task(_drive())
    second_append: asyncio.Task[None] | None = None
    try:
        await asyncio.to_thread(ingress1_started.wait, 5.0)
        assert ingress1_started.is_set()
        # Queue a second append directly on the thread lock while ingress 1 is in flight.
        second_append = asyncio.create_task(
            ex.append_root_observation(
                {"extensions": {"com.example/demo/run_state": {"seq": 1, "value": {"p": 1}}}},
                latch_on_failure=False,
            )
        )
        # Cancel run_turn BEFORE releasing ingress 1.
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Second append must remain blocked behind ingress 1 while ingress 1 is in flight.
        await asyncio.sleep(0.1)  # custom-lint: disable=sleep-then-assert -- hold window
        assert observed_order == [1]
        release_ingress1.set()
        await asyncio.wait_for(second_append, timeout=5.0)
        assert ex.extension_relay_ready() is True
    finally:
        release_ingress1.set()
        if second_append is not None and not second_append.done():
            second_append.cancel()
            await asyncio.gather(second_append, return_exceptions=True)
        await ex.close()

    assert ex._report_failure is None
    assert observed_order == [1, 2]
    records = journal.get_after(0, subscriber_generation="sub-1").records
    assert [r.ingress_sequence for r in records] == [1, 2]
    assert "extension_negotiation" in records[0].data["operation"]["observation"]
    assert "extensions" in records[1].data["operation"]["observation"]


@pytest.mark.asyncio
async def test_relay_works_with_standard_subagents_enabled(tmp_path: Path) -> None:
    """M10: extension request acks inline while negotiated subagents child gate is pending."""
    ex, journal, record = _setup_executor(
        tmp_path, "std-subagents", opted=True, standard_subagents=True
    )
    assert ex._standard_subagents_enabled is True
    child_gate_entered = asyncio.Event()
    release_child_gate = asyncio.Event()
    child_bindings: list[Any] = []

    async def _on_child_action(request: dict[str, Any], binding: Any) -> None:
        child_bindings.append(binding)
        child_gate_entered.set()
        await release_child_gate.wait()
        await ex._send(
            {
                "jsonrpc": "2.0",
                "id": request["id"],
                "result": {"outcome": {"outcome": "selected", "optionId": "allow-once"}},
            }
        )

    ex._session_action_request_handler = _on_child_action  # type: ignore[assignment]

    async def _drive() -> list[Any]:
        return [ev async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], "")]

    task = asyncio.create_task(_drive())
    try:
        await asyncio.wait_for(child_gate_entered.wait(), timeout=5.0)
        # Extension request must be acked inline while child-perm-1 is still parked.
        for _ in range(100):
            msgs = _wire_messages(record)
            if any(m.get("id") == "ext-1" for m in msgs):
                break
            await asyncio.sleep(0.02)
        before_release = _wire_messages(record)
        assert any(
            m.get("id") == "ext-1" and m.get("result") == {"persistedSeq": 1}
            for m in before_release
        )
        assert not any(m.get("id") == "child-perm-1" for m in before_release)
        release_child_gate.set()
        events = await asyncio.wait_for(task, timeout=5.0)
    finally:
        release_child_gate.set()
        await ex.close()

    assert any(isinstance(ev, TurnComplete) for ev in events)
    assert len(child_bindings) == 1
    assert child_bindings[0].target_session_id == "child-1"
    wire = _wire_messages(record)
    assert any(m.get("id") == "child-perm-1" and "result" in m for m in wire)
    records = journal.get_after(0, subscriber_generation="sub-1").records
    assert any(r.kind == "association.patch" for r in records)
    assert any(
        r.kind == "observation.patch" and "extensions" in r.data["operation"]["observation"]
        for r in records
    )
