"""Unit and fake-subprocess tests for ACP session config options (I5)."""

from __future__ import annotations

import asyncio
import json
import shlex
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter

from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE
from omnigent.errors import OmnigentError
from omnigent.inner.acp_config_options import (
    ConfigOptionState,
    after_session_new,
    apply_single_config_option,
    observation_patch,
    on_update,
    state_of,
)
from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
from omnigent.inner.executor import ExecutorConfig, TurnComplete
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
from omnigent.runtime.harnesses._scaffold import AcpConfigOptionEvent, InboundEventRequest
from omnigent.runtime.harnesses.session_reports import SessionReportJournal
from omnigent.server.acp_session_settings import validate_config_option_known

_CONFIG_AGENT = r"""
import json, sys, time

record_path, mode = sys.argv[1], sys.argv[2]
state = {
    "interaction_mode": "autonomous",
    "thought_level": "medium",
    "model": "demo-v1",
}

def options_list():
    return [
        {
            "id": "model",
            "name": "Model",
            "category": "model",
            "type": "select",
            "currentValue": state["model"],
            "options": [
                {"value": "demo-v1", "name": "Demo v1"},
                {"value": "demo-v2", "name": "Demo v2"},
                {"value": "older", "name": "Older"},
                {"value": "newer", "name": "Newer"},
            ],
        },
        {
            "id": "interaction_mode",
            "name": "Interaction mode",
            "category": "mode",
            "type": "select",
            "currentValue": state["interaction_mode"],
            "options": [
                {"value": "supervised", "name": "Supervised"},
                {"value": "autonomous", "name": "Autonomous"},
            ],
        },
        {
            "id": "thought_level",
            "name": "Thought level",
            "type": "select",
            "currentValue": state["thought_level"],
            "options": [
                {
                    "group": "levels",
                    "options": [{"value": "low"}, {"value": "medium"}, {"value": "high"}],
                },
            ],
        },
        {
            "id": "reject_me",
            "name": "Reject me",
            "type": "select",
            "currentValue": "a",
            "options": [{"value": "a"}, {"value": "b"}],
        },
    ]

def send(payload):
    print(json.dumps(payload), flush=True)

pending_prompt_id = None
session_counter = 0

for line in sys.stdin:
    with open(record_path, "a", encoding="utf-8") as f:
        f.write(line)
    msg = json.loads(line)
    method = msg.get("method")
    if method == "initialize":
        caps = {}
        if mode == "negotiation-race":
            caps = {"_meta": {"example.com/test": {"version": 1, "features": []}}}
        res = {"protocolVersion": 1, "agentCapabilities": caps}
        send({"jsonrpc": "2.0", "id": msg["id"], "result": res})
    elif method == "session/new":
        session_counter += 1
        sid = f"cfg-s{session_counter}"
        if mode == "omit-config-options":
            send({"jsonrpc": "2.0", "id": msg["id"], "result": {"sessionId": sid}})
        elif mode == "startup-buffered-update":
            line1 = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"sessionId": sid}})
            line2 = json.dumps({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "config_option_update",
                        "configOptions": options_list(),
                    },
                },
            })
            sys.stdout.write(line1 + "\n" + line2 + "\n")
            sys.stdout.flush()
        elif mode == "negotiation-race":
            # Send session/new(initial) + pre-binding config_option_update(earlier) together,
            # then emit config_option_update(latest) shortly after so it arrives while the
            # I2 negotiation journal append is awaiting.
            state["interaction_mode"] = "initial"
            state["model"] = "demo-v1"
            initial_opts = options_list()
            state["interaction_mode"] = "earlier"
            earlier_opts = options_list()
            line1 = json.dumps({
                "jsonrpc": "2.0",
                "id": msg["id"],
                "result": {"sessionId": sid, "configOptions": initial_opts},
            })
            line2 = json.dumps({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "config_option_update",
                        "configOptions": earlier_opts,
                    },
                },
            })
            sys.stdout.write(line1 + "\n" + line2 + "\n")
            sys.stdout.flush()
            time.sleep(0.05)
            state["interaction_mode"] = "latest"
            state["model"] = "demo-v2"
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "config_option_update",
                        "configOptions": options_list(),
                    },
                },
            })
        elif mode == "startup-model-shift":
            initial_opts = options_list()
            state["model"] = "demo-v2"
            shifted_opts = options_list()
            line1 = json.dumps({
                "jsonrpc": "2.0",
                "id": msg["id"],
                "result": {"sessionId": sid, "configOptions": initial_opts},
            })
            line2 = json.dumps({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "config_option_update",
                        "configOptions": shifted_opts,
                    },
                },
            })
            sys.stdout.write(line1 + "\n" + line2 + "\n")
            sys.stdout.flush()
        else:
            send({
                "jsonrpc": "2.0",
                "id": msg["id"],
                "result": {"sessionId": sid, "configOptions": options_list()},
            })
    elif method == "session/set_config_option":
        params = msg["params"]
        cid = params["configId"]
        val = params["value"]
        if cid == "reject_me":
            err = {"code": -32000, "message": "refused"}
            send({"jsonrpc": "2.0", "id": msg["id"], "error": err})
            continue
        if mode == "warm-model-then-effective" and cid == "model":
            state[cid] = val
            state["interaction_mode"] = "earlier"
            earlier_opts = options_list()
            state["interaction_mode"] = "effective"
            effective_opts = options_list()
            line1 = json.dumps(
                {"jsonrpc": "2.0", "id": msg["id"], "result": {"configOptions": earlier_opts}}
            )
            line2 = json.dumps({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": params["sessionId"],
                    "update": {
                        "sessionUpdate": "config_option_update",
                        "configOptions": effective_opts,
                    },
                },
            })
            sys.stdout.write(line1 + "\n" + line2 + "\n")
            sys.stdout.flush()
            continue
        if mode == "reply-then-effective" and cid == "interaction_mode":
            state[cid] = val
            req_opts = options_list()
            state[cid] = "autonomous"
            eff_opts = options_list()
            line1 = json.dumps(
                {"jsonrpc": "2.0", "id": msg["id"], "result": {"configOptions": req_opts}}
            )
            line2 = json.dumps({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": params["sessionId"],
                    "update": {
                        "sessionUpdate": "config_option_update",
                        "configOptions": eff_opts,
                    },
                },
            })
            sys.stdout.write(line1 + "\n" + line2 + "\n")
            sys.stdout.flush()
            continue
        if mode == "slow-then-update" and cid == "interaction_mode":
            time.sleep(0.35)
            state[cid] = val
            send({"jsonrpc": "2.0", "id": msg["id"], "result": {"configOptions": options_list()}})
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": params["sessionId"],
                    "update": {
                        "sessionUpdate": "config_option_update",
                        "configOptions": options_list(),
                    },
                },
            })
            continue
        state[cid] = val
        if mode == "staged-then-newer" and cid == "interaction_mode":
            state["model"] = "newer"
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"configOptions": options_list()}})
        if mode == "mid-turn" and pending_prompt_id is not None:
            send({"jsonrpc": "2.0", "id": pending_prompt_id, "result": {"stopReason": "end_turn"}})
            pending_prompt_id = None
    elif method == "session/prompt":
        sid = msg["params"]["sessionId"]
        if mode == "mid-turn":
            pending_prompt_id = msg["id"]
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "waiting"},
                    },
                },
            })
            continue
        if mode == "in-prompt-update":
            state["model"] = "demo-v2"
            state["interaction_mode"] = "supervised"
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "config_option_update",
                        "configOptions": options_list(),
                    },
                },
            })
        if mode == "staged-then-newer":
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": f"prompt_model={state['model']}"},
                    },
                },
            })
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"stopReason": "end_turn"}})
"""


def _agent_cmd(tmp_path: Path, mode: str = "normal", *, label: str = "") -> tuple[str, Path]:
    suffix = f"{mode}_{label}" if label else mode
    script = tmp_path / f"cfg_agent_{suffix}.py"
    script.write_text(_CONFIG_AGENT, encoding="utf-8")
    record = tmp_path / f"wire_{suffix}.ndjson"
    return shlex.join([sys.executable, str(script), str(record), mode]), record


def _make_journal(tmp_path: Path, name: str) -> SessionReportJournal:
    journal = SessionReportJournal(
        name,
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / f"journal_{name}",
    )
    journal.acquire_owner()
    return journal


def _make_observed_executor(
    tmp_path: Path, cmd: str, journal: SessionReportJournal
) -> AcpExecutor:
    ex = AcpExecutor(AcpAgentConfig(command=cmd, standard_subagents=False), cwd=str(tmp_path))
    ex.enable_session_extensions(requested=(), observed=True, report_features=None)
    ex.set_session_report_sink(journal)
    ex.bind_session_action_origin("tok-1", None, "gen-1", "ctx-1")
    return ex


def test_config_option_state_plan_and_observation_patch() -> None:
    state = ConfigOptionState()
    state.note(
        [
            {
                "id": "interaction_mode",
                "currentValue": "autonomous",
                "options": [{"value": "supervised"}, {"value": "autonomous"}],
            },
            {
                "id": "thought_level",
                "currentValue": "medium",
                "options": [{"group": "g", "options": [{"value": "low"}, {"value": "medium"}]}],
            },
            {"id": "freeform", "currentValue": "old"},
        ]
    )
    plan = state.plan(
        {
            "interaction_mode": "supervised",
            "thought_level": "medium",
            "missing": "x",
            "freeform": "new",
        }
    )
    assert plan == [
        ("interaction_mode", "supervised", None),
        ("thought_level", None, "already_set"),
        ("missing", None, "unknown_option"),
        ("freeform", "new", None),
    ]
    assert state.plan({"thought_level": "invalid"}) == [("thought_level", None, "unknown_value")]

    # observation_patch includes config_option_results ONLY on set_config_option.
    p_new = observation_patch(state.options or [], "session_new", {"a": "applied"})
    assert p_new["config_options_source"] == "session_new"
    assert "config_option_results" not in p_new
    p_upd = observation_patch(state.options or [], "agent_update", {"a": "applied"})
    assert "config_option_results" not in p_upd
    p_set = observation_patch(state.options or [], "set_config_option", {"a": "applied"})
    assert p_set["config_option_results"] == {"a": "applied"}


@pytest.mark.asyncio
async def test_initial_config_options_apply_after_session_new_before_first_prompt(
    tmp_path: Path,
) -> None:
    cmd, record = _agent_cmd(tmp_path, "normal")
    journal = _make_journal(tmp_path, "conv_init")
    ex = _make_observed_executor(tmp_path, cmd, journal)
    ex.set_desired_config_options(
        {
            "interaction_mode": "supervised",
            "thought_level": "medium",
            "no_such_opt": "x",
            "reject_me": "b",
        }
    )
    # Also exercise unknown_value on an advertised option.
    ex.set_desired_config_options({"thought_level": "bogus"})
    # And verify already_set on a second run with grouped option value.
    try:
        events1 = [ev async for ev in ex.run_turn([{"role": "user", "content": "hi 1"}], [], "")]
        events2 = [ev async for ev in ex.run_turn([{"role": "user", "content": "hi 2"}], [], "")]
    finally:
        await ex.close()

    assert any(isinstance(ev, TurnComplete) for ev in events1)
    assert any(isinstance(ev, TurnComplete) for ev in events2)

    wire = [json.loads(line) for line in record.read_text().splitlines()]
    methods = [m["method"] for m in wire]
    assert methods == [
        "initialize",
        "session/new",
        "session/set_config_option",
        "session/set_config_option",
        "session/prompt",
        "session/prompt",
    ]
    set_calls = [m["params"] for m in wire if m["method"] == "session/set_config_option"]
    assert set_calls[0]["configId"] == "interaction_mode"
    assert set_calls[0]["value"] == "supervised"
    assert set_calls[1]["configId"] == "reject_me"

    obs_patches = [
        r.data["operation"]["observation"]
        for r in journal.get_after(0, subscriber_generation="sub-1").records
        if r.kind == "observation.patch"
    ]
    assert len(obs_patches) == 2
    assert obs_patches[0]["config_options_source"] == "session_new"
    assert "config_option_results" not in obs_patches[0]
    assert obs_patches[1]["config_options_source"] == "set_config_option"
    assert obs_patches[1]["config_option_results"] == {
        "interaction_mode": "applied",
        "thought_level": "unknown_value",
        "no_such_opt": "unknown_option",
        "reject_me": "rejected",
    }
    # Confirmed interaction_mode is now supervised in echoed config_options.
    mode_opt = next(o for o in obs_patches[1]["config_options"] if o["id"] == "interaction_mode")
    assert mode_opt["currentValue"] == "supervised"


@pytest.mark.asyncio
async def test_already_set_sends_no_rpc_and_journals_already_set(tmp_path: Path) -> None:
    cmd, record = _agent_cmd(tmp_path, "normal")
    journal = _make_journal(tmp_path, "conv_already")
    ex = _make_observed_executor(tmp_path, cmd, journal)
    ex.set_desired_config_options({"interaction_mode": "autonomous", "thought_level": "medium"})
    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "hi"}], [], "")]
    finally:
        await ex.close()
    assert any(isinstance(ev, TurnComplete) for ev in events)
    wire = [json.loads(line) for line in record.read_text().splitlines()]
    assert [m["method"] for m in wire] == ["initialize", "session/new", "session/prompt"]
    obs_patches = [
        r.data["operation"]["observation"]
        for r in journal.get_after(0, subscriber_generation="sub-1").records
        if r.kind == "observation.patch"
    ]
    assert obs_patches[1]["config_option_results"] == {
        "interaction_mode": "already_set",
        "thought_level": "already_set",
    }


@pytest.mark.asyncio
async def test_mid_turn_change_relayed_and_confirmed(tmp_path: Path) -> None:
    cmd, _ = _agent_cmd(tmp_path, "mid-turn")
    journal = _make_journal(tmp_path, "conv_midturn")
    ex = _make_observed_executor(tmp_path, cmd, journal)
    sent_live = False
    try:
        events: list[Any] = []
        async for ev in ex.run_turn([{"role": "user", "content": "go"}], [], ""):
            events.append(ev)
            if not sent_live and ex.root_session_id is not None:
                sent_live = True
                ex.request_config_option("interaction_mode", "supervised")
        if ex._detached_request_tasks:
            await asyncio.gather(*tuple(ex._detached_request_tasks))
    finally:
        await ex.close()

    assert any(isinstance(ev, TurnComplete) for ev in events)
    obs_patches = [
        r.data["operation"]["observation"]
        for r in journal.get_after(0, subscriber_generation="sub-1").records
        if r.kind == "observation.patch"
    ]
    set_patches = [p for p in obs_patches if p.get("config_options_source") == "set_config_option"]
    assert len(set_patches) == 1
    assert set_patches[0]["config_option_results"] == {"interaction_mode": "applied"}
    mode_opt = next(o for o in set_patches[0]["config_options"] if o["id"] == "interaction_mode")
    assert mode_opt["currentValue"] == "supervised"


@pytest.mark.asyncio
async def test_set_config_timeout_records_rejected_then_agent_update_converges(
    tmp_path: Path,
) -> None:
    cmd, _ = _agent_cmd(tmp_path, "slow-then-update")
    journal = _make_journal(tmp_path, "conv_timeout")
    ex = _make_observed_executor(tmp_path, cmd, journal)

    orig_rpc = ex._rpc

    async def _fast_timeout_rpc(
        method: str, params: dict[str, Any], timeout: float = 30.0
    ) -> dict[str, Any]:
        if method == "session/set_config_option":
            return await orig_rpc(method, params, timeout=0.12)
        return await orig_rpc(method, params, timeout=timeout)

    ex._rpc = _fast_timeout_rpc  # type: ignore[method-assign]
    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "hi"}], [], "")]
        assert any(isinstance(ev, TurnComplete) for ev in events)
        ex.request_config_option("interaction_mode", "supervised")
        if ex._detached_request_tasks:
            await asyncio.gather(*tuple(ex._detached_request_tasks))
        # Wait for the agent to finish its delayed apply and emit config_option_update.
        deadline = asyncio.get_running_loop().time() + 3.0
        while asyncio.get_running_loop().time() < deadline:
            patches = [
                r.data["operation"]["observation"]
                for r in journal.get_after(0, subscriber_generation="sub-1").records
                if r.kind == "observation.patch"
            ]
            if any(p.get("config_options_source") == "agent_update" for p in patches):
                break
            await asyncio.sleep(0.05)
    finally:
        await ex.close()

    obs_patches = [
        r.data["operation"]["observation"]
        for r in journal.get_after(0, subscriber_generation="sub-1").records
        if r.kind == "observation.patch"
    ]
    sources = [p["config_options_source"] for p in obs_patches]
    assert sources == ["session_new", "set_config_option", "agent_update"]
    assert obs_patches[1]["config_option_results"] == {"interaction_mode": "rejected"}
    assert "config_option_results" not in obs_patches[2]
    converged = next(o for o in obs_patches[2]["config_options"] if o["id"] == "interaction_mode")
    assert converged["currentValue"] == "supervised"


@pytest.mark.asyncio
async def test_change_before_session_applied_after_session_new(tmp_path: Path) -> None:
    cmd, record = _agent_cmd(tmp_path, "normal")
    journal = _make_journal(tmp_path, "conv_pre")
    ex = _make_observed_executor(tmp_path, cmd, journal)
    # Queued before session/new exists: no task spawned, applied after session/new.
    ex.request_config_option("interaction_mode", "supervised")
    assert not ex._detached_request_tasks
    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "hi"}], [], "")]
    finally:
        await ex.close()
    assert any(isinstance(ev, TurnComplete) for ev in events)
    wire = [json.loads(line) for line in record.read_text().splitlines()]
    assert [m["method"] for m in wire] == [
        "initialize",
        "session/new",
        "session/set_config_option",
        "session/prompt",
    ]


@pytest.mark.asyncio
async def test_in_prompt_config_option_update_journaled_only_when_observed(
    tmp_path: Path,
) -> None:
    # Observed session: journals agent_update AND keeps normal _note_config_options translation.
    cmd_obs, _ = _agent_cmd(tmp_path, "in-prompt-update", label="obs")
    journal_obs = _make_journal(tmp_path, "conv_inprompt_obs")
    ex_obs = _make_observed_executor(tmp_path, cmd_obs, journal_obs)
    try:
        events = [ev async for ev in ex_obs.run_turn([{"role": "user", "content": "go"}], [], "")]
        active_model_obs = ex_obs._active_model
    finally:
        await ex_obs.close()
    assert any(isinstance(ev, TurnComplete) for ev in events)
    assert active_model_obs == "demo-v2"
    obs_patches = [
        r.data["operation"]["observation"]
        for r in journal_obs.get_after(0, subscriber_generation="sub-1").records
        if r.kind == "observation.patch"
    ]
    assert [p["config_options_source"] for p in obs_patches] == ["session_new", "agent_update"]
    assert "config_option_results" not in obs_patches[1]

    # Non-observed session: zero config_option journaling, normal translation still works.
    cmd_plain, record_plain = _agent_cmd(tmp_path, "in-prompt-update", label="plain")
    ex_plain = AcpExecutor(
        AcpAgentConfig(command=cmd_plain, standard_subagents=False), cwd=str(tmp_path)
    )
    try:
        events_plain = [
            ev async for ev in ex_plain.run_turn([{"role": "user", "content": "go"}], [], "")
        ]
        active_model_plain = ex_plain._active_model
    finally:
        await ex_plain.close()
    assert any(isinstance(ev, TurnComplete) for ev in events_plain)
    assert active_model_plain == "demo-v2"
    wire_plain = [json.loads(line) for line in record_plain.read_text().splitlines()]
    assert [m["method"] for m in wire_plain] == ["initialize", "session/new", "session/prompt"]


@pytest.mark.asyncio
async def test_session_restart_preserves_desired_and_reapplies(tmp_path: Path) -> None:
    cmd, record = _agent_cmd(tmp_path, "normal")
    journal = _make_journal(tmp_path, "conv_restart")
    ex = _make_observed_executor(tmp_path, cmd, journal)
    ex.set_desired_config_options({"interaction_mode": "supervised"})
    try:
        _ = [ev async for ev in ex.run_turn([{"role": "user", "content": "t1"}], [], "")]
        # Reset session state (simulating a fresh ACP session without dropping desired).
        ex._reset_session_state()
        ex.set_desired_config_options({"thought_level": "high"})
        _ = [ev async for ev in ex.run_turn([{"role": "user", "content": "t2"}], [], "")]
    finally:
        await ex.close()
    wire = [json.loads(line) for line in record.read_text().splitlines()]
    set_calls = [m["params"] for m in wire if m["method"] == "session/set_config_option"]
    # Second session/new sees interaction_mode=supervised (already_set)
    # and applies thought_level=high.
    assert ("interaction_mode", "supervised") in [(c["configId"], c["value"]) for c in set_calls]
    assert ("thought_level", "high") in [(c["configId"], c["value"]) for c in set_calls]


@pytest.mark.asyncio
async def test_scaffold_and_adapter_dispatch_acp_config_option_event(tmp_path: Path) -> None:
    adapter_validator: TypeAdapter[InboundEventRequest] = TypeAdapter(InboundEventRequest)
    parsed = adapter_validator.validate_python(
        {"type": "acp_config_option", "config_id": "interaction_mode", "value": "supervised"}
    )
    assert isinstance(parsed, AcpConfigOptionEvent)

    recorded: list[tuple[str, str]] = []

    class _StubExecutor:
        def request_config_option(self, config_id: str, value: str) -> None:
            recorded.append((config_id, value))

    adapter = ExecutorAdapter(
        lambda: _StubExecutor(),  # type: ignore[arg-type,return-value]
        harness_label="ACP",
    )
    adapter._executor = _StubExecutor()  # type: ignore[assignment]
    resp = await adapter._handle_acp_config_option_event(parsed)
    assert resp.status_code == 204
    assert recorded == [("interaction_mode", "supervised")]


@pytest.mark.asyncio
async def test_wire_order_preserves_back_to_back_agent_update_over_rpc_reply(
    tmp_path: Path,
) -> None:
    cmd, _ = _agent_cmd(tmp_path, "reply-then-effective")
    journal = _make_journal(tmp_path, "conv_wire_order")
    ex = _make_observed_executor(tmp_path, cmd, journal)
    ex.set_desired_config_options({"interaction_mode": "supervised"})
    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "hi"}], [], "")]
        assert any(isinstance(ev, TurnComplete) for ev in events)
        opts = state_of(ex).options
        assert opts is not None
        by_id = {o["id"]: o["currentValue"] for o in opts}
        assert by_id["interaction_mode"] == "autonomous"
    finally:
        await ex.close()

    obs_patches = [
        r.data["operation"]["observation"]
        for r in journal.get_after(0, subscriber_generation="sub-1").records
        if r.kind == "observation.patch"
    ]
    assert obs_patches
    last_by_id = {o["id"]: o["currentValue"] for o in obs_patches[-1]["config_options"]}
    assert last_by_id["interaction_mode"] == "autonomous"
    set_patches = [p for p in obs_patches if p.get("config_options_source") == "set_config_option"]
    assert len(set_patches) == 1
    assert set_patches[0]["config_option_results"] == {"interaction_mode": "applied"}
    set_by_id = {o["id"]: o["currentValue"] for o in set_patches[0]["config_options"]}
    assert set_by_id["interaction_mode"] == "autonomous"


@pytest.mark.asyncio
async def test_in_flight_live_config_option_fenced_and_cancelled_across_session_reset(
    tmp_path: Path,
) -> None:
    cmd, _ = _agent_cmd(tmp_path, "normal", label="fence")
    journal = _make_journal(tmp_path, "conv_fence")
    ex = _make_observed_executor(tmp_path, cmd, journal)
    try:
        _ = [ev async for ev in ex.run_turn([{"role": "user", "content": "t1"}], [], "")]
        s1 = ex.root_session_id
        assert s1 is not None
        st = state_of(ex)
        epoch_s1 = st.session_epoch
        started = asyncio.Event()
        release = asyncio.Event()

        async def _blocking_send(sid: str, cid: str, val: str) -> dict[str, Any]:
            started.set()
            await release.wait()
            return {
                "jsonrpc": "2.0",
                "result": {
                    "configOptions": [{"id": cid, "currentValue": val}],
                },
            }

        # 1. Tracked live task via request_config_option is cancelled on reset.
        orig_send = ex._send_set_config_option
        ex._send_set_config_option = _blocking_send  # type: ignore[method-assign]
        ex.request_config_option("interaction_mode", "supervised")
        await asyncio.wait_for(started.wait(), timeout=2.0)
        tracked = list(st.live_tasks)
        assert len(tracked) == 1
        ex._reset_session_state()
        assert st.session_epoch == epoch_s1 + 1
        await asyncio.gather(*tracked, return_exceptions=True)
        assert tracked[0].cancelled()

        # 2. Even if an in-flight RPC ignores cancellation and resolves after
        # a replacement session binds, the epoch/session fence drops its mutation.
        ex._send_set_config_option = orig_send  # type: ignore[method-assign]
        st.desired.clear()
        _ = [ev async for ev in ex.run_turn([{"role": "user", "content": "t2"}], [], "")]
        s2 = ex.root_session_id
        assert s2 is not None and s2 != s1
        before_records = len(journal.get_after(0, subscriber_generation="sub-1").records)
        s2_opts_before = list(st.options or [])
        epoch_s2 = st.session_epoch

        started2 = asyncio.Event()
        release2 = asyncio.Event()

        async def _paused_unshielded(sid: str, cid: str, val: str) -> dict[str, Any]:
            started2.set()
            await release2.wait()
            return {
                "jsonrpc": "2.0",
                "result": {"configOptions": [{"id": cid, "currentValue": "stale-val"}]},
            }

        stale_task = asyncio.create_task(
            apply_single_config_option(
                ex,
                st,
                s2,
                "interaction_mode",
                "stale-val",
                _paused_unshielded,
                journal=True,
                on_echo=ex._note_config_options,
                expected_epoch=epoch_s2,
            )
        )
        await asyncio.wait_for(started2.wait(), timeout=2.0)
        # Reset and re-bind to a fresh session (s3) before the old reply resolves.
        ex._reset_session_state()
        ex._session_id = "cfg-s3"
        st.options = s2_opts_before
        release2.set()
        await stale_task
        assert st.options == s2_opts_before
        assert st.results == {}
        after_records = len(journal.get_after(0, subscriber_generation="sub-1").records)
        assert after_records == before_records
    finally:
        await ex.close()


@pytest.mark.asyncio
async def test_absent_config_options_not_coerced_to_empty_list(tmp_path: Path) -> None:
    cmd, _ = _agent_cmd(tmp_path, "omit-config-options")
    journal = _make_journal(tmp_path, "conv_absent")
    ex = _make_observed_executor(tmp_path, cmd, journal)
    ex.set_desired_config_options({"interaction_mode": "supervised"})
    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "hi"}], [], "")]
        assert any(isinstance(ev, TurnComplete) for ev in events)
        assert state_of(ex).options is None
    finally:
        await ex.close()

    obs_patches = [
        r.data["operation"]["observation"]
        for r in journal.get_after(0, subscriber_generation="sub-1").records
        if r.kind == "observation.patch"
    ]
    assert len(obs_patches) == 1
    patch = obs_patches[0]
    assert "config_options" not in patch
    assert patch["config_options_source"] == "set_config_option"
    assert patch["config_option_results"] == {"interaction_mode": "unknown_option"}
    # Absent config_options stays unknown (does NOT raise 422).
    validate_config_option_known(patch, "interaction_mode", "autonomous")
    # Explicitly advertised empty list DOES reject with 422.
    empty_patch = observation_patch([], "session_new", None)
    assert empty_patch["config_options"] == []
    with pytest.raises(OmnigentError) as exc_info:
        validate_config_option_known(empty_patch, "interaction_mode", "autonomous")
    assert exc_info.value.http_status == 422


@pytest.mark.asyncio
async def test_startup_buffered_config_option_update_journaled_and_used_for_initial_plan(
    tmp_path: Path,
) -> None:
    cmd, record = _agent_cmd(tmp_path, "startup-buffered-update")
    journal = _make_journal(tmp_path, "conv_startup_buf")
    ex = _make_observed_executor(tmp_path, cmd, journal)
    ex.set_desired_config_options({"interaction_mode": "supervised"})
    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "hi"}], [], "")]
        assert any(isinstance(ev, TurnComplete) for ev in events)
    finally:
        await ex.close()

    wire = [json.loads(line) for line in record.read_text().splitlines()]
    methods = [m["method"] for m in wire]
    assert methods == ["initialize", "session/new", "session/set_config_option", "session/prompt"]
    obs_patches = [
        r.data["operation"]["observation"]
        for r in journal.get_after(0, subscriber_generation="sub-1").records
        if r.kind == "observation.patch"
    ]
    sources = [p["config_options_source"] for p in obs_patches]
    assert sources == ["agent_update", "set_config_option"]
    assert obs_patches[1]["config_option_results"] == {"interaction_mode": "applied"}


@pytest.mark.asyncio
async def test_warm_model_override_echo_journaled_only_when_observed(tmp_path: Path) -> None:
    # Observed session: warm model switch journals echoed configOptions.
    cmd_obs, _ = _agent_cmd(tmp_path, "normal", label="model_obs")
    journal_obs = _make_journal(tmp_path, "conv_model_obs")
    ex_obs = _make_observed_executor(tmp_path, cmd_obs, journal_obs)
    try:
        _ = [ev async for ev in ex_obs.run_turn([{"role": "user", "content": "t1"}], [], "")]
        _ = [
            ev
            async for ev in ex_obs.run_turn(
                [{"role": "user", "content": "t2"}], [], "", ExecutorConfig(model="demo-v2")
            )
        ]
        assert ex_obs._active_model == "demo-v2"
        st_opts = state_of(ex_obs).options
        assert st_opts is not None
        assert {o["id"]: o["currentValue"] for o in st_opts}["model"] == "demo-v2"
    finally:
        await ex_obs.close()

    obs_patches = [
        r.data["operation"]["observation"]
        for r in journal_obs.get_after(0, subscriber_generation="sub-1").records
        if r.kind == "observation.patch"
    ]
    sources = [p["config_options_source"] for p in obs_patches]
    assert sources == ["session_new", "set_config_option"]
    assert {o["id"]: o["currentValue"] for o in obs_patches[1]["config_options"]}[
        "model"
    ] == "demo-v2"

    # Non-observed session: warm model switch still works with zero journaling.
    cmd_plain, _ = _agent_cmd(tmp_path, "normal", label="model_plain")
    ex_plain = AcpExecutor(AcpAgentConfig(command=cmd_plain, name="cfg-plain"))
    try:
        _ = [ev async for ev in ex_plain.run_turn([{"role": "user", "content": "t1"}], [], "")]
        _ = [
            ev
            async for ev in ex_plain.run_turn(
                [{"role": "user", "content": "t2"}], [], "", ExecutorConfig(model="demo-v2")
            )
        ]
        assert ex_plain._active_model == "demo-v2"
    finally:
        await ex_plain.close()


@pytest.mark.asyncio
async def test_warm_model_override_wire_order_preserves_back_to_back_agent_update(
    tmp_path: Path,
) -> None:
    cmd, _ = _agent_cmd(tmp_path, "warm-model-then-effective")
    journal = _make_journal(tmp_path, "conv_warm_model_wire")
    ex = _make_observed_executor(tmp_path, cmd, journal)
    try:
        _ = [ev async for ev in ex.run_turn([{"role": "user", "content": "t1"}], [], "")]
        events = [
            ev
            async for ev in ex.run_turn(
                [{"role": "user", "content": "t2"}], [], "", ExecutorConfig(model="demo-v2")
            )
        ]
        assert any(isinstance(ev, TurnComplete) for ev in events)
        opts = state_of(ex).options
        assert opts is not None
        by_id = {o["id"]: o["currentValue"] for o in opts}
        assert by_id["model"] == "demo-v2"
        assert by_id["interaction_mode"] == "effective"
    finally:
        await ex.close()

    obs_patches = [
        r.data["operation"]["observation"]
        for r in journal.get_after(0, subscriber_generation="sub-1").records
        if r.kind == "observation.patch"
    ]
    assert obs_patches
    last_by_id = {o["id"]: o["currentValue"] for o in obs_patches[-1]["config_options"]}
    assert last_by_id["interaction_mode"] == "effective"
    set_patches = [p for p in obs_patches if p.get("config_options_source") == "set_config_option"]
    assert len(set_patches) == 1
    set_by_id = {o["id"]: o["currentValue"] for o in set_patches[0]["config_options"]}
    assert set_by_id["interaction_mode"] == "effective"


@pytest.mark.asyncio
async def test_startup_buffered_update_ordered_before_live_update_during_session_new_journal(
    tmp_path: Path,
) -> None:
    cmd, _ = _agent_cmd(tmp_path, "normal", label="startup_order")
    journal = _make_journal(tmp_path, "conv_startup_order")
    ex = _make_observed_executor(tmp_path, cmd, journal)
    ex._session_id = "cfg-s1"
    ex._native_epoch = "epoch-1"
    ex._native_context_generation = "ctx-1"
    initial_opts = [{"id": "interaction_mode", "currentValue": "initial"}]
    earlier_opts = [{"id": "interaction_mode", "currentValue": "earlier"}]
    latest_opts = [{"id": "interaction_mode", "currentValue": "latest"}]
    # Buffer a pre-binding config_option_update in _queue.
    ex._queue.put_nowait(
        {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "cfg-s1",
                "update": {
                    "sessionUpdate": "config_option_update",
                    "configOptions": earlier_opts,
                },
            },
        }
    )
    live_msg = {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "cfg-s1",
            "update": {
                "sessionUpdate": "config_option_update",
                "configOptions": latest_opts,
            },
        },
    }
    recorded: list[tuple[str, str]] = []
    live_tasks: list[asyncio.Task[bool]] = []

    async def _fake_append(patch: dict[str, Any], *, latch_on_failure: bool = True) -> None:
        val = patch["config_options"][0]["currentValue"]
        src = patch["config_options_source"]
        if src == "session_new":
            # Fire live update while session_new journal append is awaiting.
            live_task = asyncio.create_task(on_update(ex, live_msg))
            live_tasks.append(live_task)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
        recorded.append((src, val))

    ex.append_root_observation = _fake_append  # type: ignore[method-assign]
    ex.report_identity_ready = lambda: True  # type: ignore[method-assign]

    await after_session_new(ex, {"sessionId": "cfg-s1", "configOptions": initial_opts})
    assert live_tasks
    await asyncio.gather(*live_tasks)

    assert recorded == [
        ("session_new", "initial"),
        ("agent_update", "earlier"),
        ("agent_update", "latest"),
    ]
    opts = state_of(ex).options
    assert opts is not None
    assert opts[0]["currentValue"] == "latest"


@pytest.mark.asyncio
async def test_config_option_update_rechecks_epoch_and_root_inside_journal_lock(
    tmp_path: Path,
) -> None:
    cmd, _ = _agent_cmd(tmp_path, "normal", label="lock_fence")
    journal = _make_journal(tmp_path, "conv_lock_fence")
    ex = _make_observed_executor(tmp_path, cmd, journal)
    ex._session_id = "cfg-s1"
    appended: list[dict[str, Any]] = []
    ready = True

    async def _capture_append(patch: dict[str, Any], *, latch_on_failure: bool = True) -> None:
        appended.append(patch)

    ex.append_root_observation = _capture_append  # type: ignore[method-assign]
    ex.report_identity_ready = lambda: ready  # type: ignore[method-assign]
    st = state_of(ex)
    msg_s1 = {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "cfg-s1",
            "update": {
                "sessionUpdate": "config_option_update",
                "configOptions": [{"id": "interaction_mode", "currentValue": "stale"}],
            },
        },
    }

    st.startup_ready = True
    # 1. Hold journal_lock across _reset_session_state + new root bind -> old update dropped.
    await st.journal_lock.acquire()
    try:
        pending = asyncio.create_task(on_update(ex, msg_s1))
        await asyncio.sleep(0)
        ex._reset_session_state()
        ex._session_id = "cfg-s2"
        st.startup_ready = True
    finally:
        st.journal_lock.release()
    assert await pending is True
    assert appended == []

    # 2. Hold journal_lock across same-root session_epoch bump -> old update dropped.
    msg_s2_epoch = {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "cfg-s2",
            "update": {
                "sessionUpdate": "config_option_update",
                "configOptions": [{"id": "interaction_mode", "currentValue": "old-epoch"}],
            },
        },
    }
    await st.journal_lock.acquire()
    try:
        pending_epoch = asyncio.create_task(on_update(ex, msg_s2_epoch))
        await asyncio.sleep(0)
        st.session_epoch += 1
    finally:
        st.journal_lock.release()
    assert await pending_epoch is True
    assert appended == []

    # 3. Hold journal_lock while a newer update supersedes an earlier waiter -> earlier dropped.
    msg_v1 = {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "cfg-s2",
            "update": {
                "sessionUpdate": "config_option_update",
                "configOptions": [{"id": "interaction_mode", "currentValue": "superseded"}],
            },
        },
    }
    msg_v2 = {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "cfg-s2",
            "update": {
                "sessionUpdate": "config_option_update",
                "configOptions": [{"id": "interaction_mode", "currentValue": "winner"}],
            },
        },
    }
    await st.journal_lock.acquire()
    try:
        waiter_old = asyncio.create_task(on_update(ex, msg_v1))
        await asyncio.sleep(0)
        waiter_new = asyncio.create_task(on_update(ex, msg_v2))
        await asyncio.sleep(0)
    finally:
        st.journal_lock.release()
    assert await waiter_old is True
    assert await waiter_new is True
    assert [p["config_options"][0]["currentValue"] for p in appended] == ["winner"]
    appended.clear()

    # 4. Hold journal_lock while report_identity_ready flips False -> update dropped.
    msg_s2 = {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "cfg-s2",
            "update": {
                "sessionUpdate": "config_option_update",
                "configOptions": [{"id": "interaction_mode", "currentValue": "unready"}],
            },
        },
    }
    await st.journal_lock.acquire()
    try:
        pending2 = asyncio.create_task(on_update(ex, msg_s2))
        await asyncio.sleep(0)
        ready = False
    finally:
        st.journal_lock.release()
    assert await pending2 is True
    assert appended == []


@pytest.mark.asyncio
async def test_non_observed_startup_notification_preserves_default_model_restoration(
    tmp_path: Path,
) -> None:
    cmd, record = _agent_cmd(tmp_path, "startup-model-shift")
    ex = AcpExecutor(AcpAgentConfig(command=cmd, name="cfg-nonobs", default_model=""))
    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "hi"}], [], "")]
        assert any(isinstance(ev, TurnComplete) for ev in events)
        assert ex._initial_model == "demo-v1"
        assert ex._active_model == "demo-v1"
    finally:
        await ex.close()

    wire = [json.loads(line) for line in record.read_text().splitlines()]
    set_calls = [m["params"] for m in wire if m["method"] == "session/set_config_option"]
    assert any(c["configId"] == "model" and c["value"] == "demo-v1" for c in set_calls)


@pytest.mark.asyncio
async def test_negotiation_await_preserves_session_new_earlier_and_latest_order_and_model(
    tmp_path: Path,
) -> None:
    cmd, _ = _agent_cmd(tmp_path, "negotiation-race")
    journal = _make_journal(tmp_path, "conv_neg_race")
    ex = AcpExecutor(
        AcpAgentConfig(
            command=cmd,
            standard_subagents=False,
            acp_extensions=("example.com/test@1",),
        ),
        cwd=str(tmp_path),
    )
    ex.enable_session_extensions(
        requested=["example.com/test@1"],
        observed=True,
        report_features=[EXTENSION_RELAY_FEATURE],
    )
    ex.set_session_report_sink(journal)
    ex.bind_session_action_origin("tok-1", None, "gen-1", "ctx-1")

    # Slow down the I2 negotiation observation append so the fake agent's
    # third notification ("latest", model="demo-v2") arrives during that await.
    orig_append = ex.append_root_observation
    saw_negotiation_append = False

    async def _slow_negotiation_append(
        patch: dict[str, Any], *, latch_on_failure: bool = True
    ) -> None:
        nonlocal saw_negotiation_append
        if "extension_negotiation" in patch:
            saw_negotiation_append = True
            await asyncio.sleep(0.2)
        await orig_append(patch, latch_on_failure=latch_on_failure)

    ex.append_root_observation = _slow_negotiation_append  # type: ignore[method-assign]
    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "hi"}], [], "")]
        assert any(isinstance(ev, TurnComplete) for ev in events)
        opts = state_of(ex).options
        assert opts is not None
        by_id = {o["id"]: o["currentValue"] for o in opts}
        assert by_id["interaction_mode"] == "latest"
        assert saw_negotiation_append is True
        assert by_id["model"] == "demo-v2"
        assert ex._active_model == "demo-v2"
    finally:
        await ex.close()

    cfg_patches = [
        r.data["operation"]["observation"]
        for r in journal.get_after(0, subscriber_generation="sub-1").records
        if r.kind == "observation.patch"
        and "config_options_source" in r.data["operation"]["observation"]
    ]
    seq_summary = [
        (
            p["config_options_source"],
            {o["id"]: o["currentValue"] for o in p["config_options"]}["interaction_mode"],
        )
        for p in cfg_patches
    ]
    assert seq_summary == [
        ("session_new", "initial"),
        ("agent_update", "earlier"),
        ("agent_update", "latest"),
    ]


@pytest.mark.asyncio
async def test_live_request_during_negotiation_await_deferred_until_after_session_new(
    tmp_path: Path,
) -> None:
    cmd, record = _agent_cmd(tmp_path, "negotiation-race", label="neg_live_req")
    journal = _make_journal(tmp_path, "conv_neg_live_req")
    ex = AcpExecutor(
        AcpAgentConfig(
            command=cmd,
            standard_subagents=False,
            acp_extensions=("example.com/test@1",),
        ),
        cwd=str(tmp_path),
    )
    ex.enable_session_extensions(
        requested=["example.com/test@1"],
        observed=True,
        report_features=[EXTENSION_RELAY_FEATURE],
    )
    ex.set_session_report_sink(journal)
    ex.bind_session_action_origin("tok-1", None, "gen-1", "ctx-1")

    orig_append = ex.append_root_observation
    queued_during_negotiation = False

    async def _slow_negotiation_append(
        patch: dict[str, Any], *, latch_on_failure: bool = True
    ) -> None:
        nonlocal queued_during_negotiation
        if "extension_negotiation" in patch:
            # Queue a live change while session_id is already bound but startup_ready is False.
            assert ex.root_session_id is not None
            assert state_of(ex).startup_ready is False
            ex.request_config_option("interaction_mode", "supervised")
            assert state_of(ex).live_tasks == set()
            queued_during_negotiation = True
            await asyncio.sleep(0.2)
        await orig_append(patch, latch_on_failure=latch_on_failure)

    ex.append_root_observation = _slow_negotiation_append  # type: ignore[method-assign]
    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "hi"}], [], "")]
        assert any(isinstance(ev, TurnComplete) for ev in events)
        assert queued_during_negotiation is True
    finally:
        await ex.close()

    wire = [json.loads(line) for line in record.read_text().splitlines()]
    set_calls = [m["params"] for m in wire if m["method"] == "session/set_config_option"]
    assert set_calls == [
        {"sessionId": "cfg-s1", "configId": "interaction_mode", "value": "supervised"}
    ]

    cfg_patches = [
        r.data["operation"]["observation"]
        for r in journal.get_after(0, subscriber_generation="sub-1").records
        if r.kind == "observation.patch"
        and "config_options_source" in r.data["operation"]["observation"]
    ]
    seq_summary = [
        (
            p["config_options_source"],
            {o["id"]: o["currentValue"] for o in p["config_options"]}["interaction_mode"],
        )
        for p in cfg_patches
    ]
    assert seq_summary == [
        ("session_new", "initial"),
        ("agent_update", "earlier"),
        ("agent_update", "latest"),
        ("set_config_option", "supervised"),
    ]
    assert cfg_patches[-1]["config_option_results"] == {"interaction_mode": "applied"}


@pytest.mark.asyncio
async def test_ordered_rpc_cleans_pending_when_canceled_during_send(tmp_path: Path) -> None:
    cmd, _ = _agent_cmd(tmp_path, "normal", label="send_cancel")
    journal = _make_journal(tmp_path, "conv_send_cancel")
    ex = _make_observed_executor(tmp_path, cmd, journal)
    try:
        _ = [ev async for ev in ex.run_turn([{"role": "user", "content": "t1"}], [], "")]
        send_entered = asyncio.Event()
        send_release = asyncio.Event()

        async def _paused_send(message: dict[str, Any]) -> None:
            send_entered.set()
            await send_release.wait()

        ex._send = _paused_send  # type: ignore[method-assign]
        ex.request_config_option("interaction_mode", "supervised")
        await asyncio.wait_for(send_entered.wait(), timeout=2.0)
        assert len(ex._pending) == 1
        tracked = list(state_of(ex).live_tasks)
        assert len(tracked) == 1
        ex._reset_session_state()
        await asyncio.gather(*tracked, return_exceptions=True)
        assert tracked[0].cancelled()
        assert ex._pending == {}
    finally:
        await ex.close()


@pytest.mark.asyncio
async def test_abnormal_exit_and_stale_drain_skip_already_noted_config_option_update(
    tmp_path: Path,
) -> None:
    """Cleanup and stale-queue drain must not roll back _active_model via an observed frame."""
    cmd, record = _agent_cmd(tmp_path, "normal", label="cleanup_cache_guard")
    journal = _make_journal(tmp_path, "conv_cleanup_cache_guard")
    ex = _make_observed_executor(tmp_path, cmd, journal)
    try:
        events = [ev async for ev in ex.run_turn([{"role": "user", "content": "t1"}], [], "")]
        assert any(isinstance(ev, TurnComplete) for ev in events)
        assert ex.root_session_id == "cfg-s1"

        # 1. Observed root config_option_update arrives (as in _read_stdout):
        #    _dispatch_session_report applies/journals "older", returns False, and
        #    the frame remains queued on ex._queue.
        older_msg: dict[str, Any] = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "cfg-s1",
                "update": {
                    "sessionUpdate": "config_option_update",
                    "configOptions": [
                        {
                            "id": "model",
                            "category": "model",
                            "type": "select",
                            "currentValue": "older",
                        }
                    ],
                },
            },
        }
        assert await ex._dispatch_session_report(older_msg) is False
        ex._queue.put_nowait(older_msg)
        assert ex._active_model == "older"

        # 2. A live request_config_option RPC confirms "newer" while older_msg is still queued.
        ex.request_config_option("model", "newer")
        live_tasks = list(state_of(ex).live_tasks)
        assert len(live_tasks) == 1
        await asyncio.wait_for(asyncio.gather(*live_tasks), timeout=5.0)
        assert ex._active_model == "newer"

        # 3. Abnormal-exit cleanup followed by stale-queue drain must preserve "newer".
        await ex._answer_queued_agent_requests()
        assert ex._active_model == "newer"
        await ex._drain_stale_queue()
        assert ex._active_model == "newer"
        assert ex._noted_config_option_updates == []

        # 4. Selecting "older" next via _apply_model_override must send exactly one RPC.
        before_count = len(
            [
                m
                for m in (json.loads(line) for line in record.read_text().splitlines())
                if m.get("method") == "session/set_config_option"
                and m.get("params", {}).get("configId") == "model"
            ]
        )
        await ex._apply_model_override("cfg-s1", "older")
        assert ex._active_model == "older"
        model_calls = [
            m["params"]
            for m in (json.loads(line) for line in record.read_text().splitlines())
            if m.get("method") == "session/set_config_option"
            and m.get("params", {}).get("configId") == "model"
        ]
        assert len(model_calls) == before_count + 1
        assert model_calls[-1] == {
            "sessionId": "cfg-s1",
            "configId": "model",
            "value": "older",
        }

        # 5. Normal turn translation (_handle_session_update) also skips stale re-noting
        #    and prunes _noted_config_option_updates so caches stay on the newer value.
        older2_msg: dict[str, Any] = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "cfg-s1",
                "update": {
                    "sessionUpdate": "config_option_update",
                    "configOptions": [
                        {
                            "id": "model",
                            "category": "model",
                            "type": "select",
                            "currentValue": "older-normal",
                        }
                    ],
                },
            },
        }
        assert await ex._dispatch_session_report(older2_msg) is False
        assert ex._active_model == "older-normal"
        ex.request_config_option("model", "newer-normal")
        await asyncio.wait_for(asyncio.gather(*list(state_of(ex).live_tasks)), timeout=5.0)
        assert ex._active_model == "newer-normal"
        assert ex._handle_session_update(older2_msg["params"]["update"]) == []
        assert ex._active_model == "newer-normal"
        assert ex._noted_config_option_updates == []
    finally:
        await ex.close()


@pytest.mark.asyncio
async def test_startup_staged_config_option_update_does_not_roll_back_model_on_first_turn(
    tmp_path: Path,
) -> None:
    """A staged update during session_new journaling must not roll back _active_model."""
    cmd, record = _agent_cmd(tmp_path, "staged-then-newer", label="staged_guard")
    journal = _make_journal(tmp_path, "conv_staged_guard")
    ex = _make_observed_executor(tmp_path, cmd, journal)
    ex.set_desired_config_options({"interaction_mode": "supervised"})

    orig_append = ex.append_root_observation
    injected_during_session_new = False

    async def _inject_staged_during_session_new(
        patch: dict[str, Any], *, latch_on_failure: bool = True
    ) -> None:
        nonlocal injected_during_session_new
        if patch.get("config_options_source") == "session_new":
            assert state_of(ex).startup_ready is False
            older_msg: dict[str, Any] = {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": "cfg-s1",
                    "update": {
                        "sessionUpdate": "config_option_update",
                        "configOptions": [
                            {
                                "id": "model",
                                "category": "model",
                                "type": "select",
                                "currentValue": "older",
                            },
                            {
                                "id": "interaction_mode",
                                "category": "mode",
                                "type": "select",
                                "currentValue": "autonomous",
                                "options": [
                                    {"value": "supervised", "name": "Supervised"},
                                    {"value": "autonomous", "name": "Autonomous"},
                                ],
                            },
                        ],
                    },
                },
            }
            assert await ex._dispatch_session_report(older_msg) is False
            ex._queue.put_nowait(older_msg)
            injected_during_session_new = True
        await orig_append(patch, latch_on_failure=latch_on_failure)

    ex.append_root_observation = _inject_staged_during_session_new  # type: ignore[method-assign]
    try:
        events = [
            ev
            async for ev in ex.run_turn(
                [{"role": "user", "content": "hi"}],
                [],
                "",
                config=ExecutorConfig(model="older"),
            )
        ]
        assert injected_during_session_new is True
        complete = [ev for ev in events if isinstance(ev, TurnComplete)]
        assert len(complete) == 1
        assert complete[0].response == "prompt_model=older"
        assert ex._active_model == "older"
        assert ex._noted_config_option_updates == []
    finally:
        await ex.close()

    wire = [json.loads(line) for line in record.read_text().splitlines()]
    methods_and_params = [
        (m["method"], m.get("params", {}))
        for m in wire
        if m["method"] in ("session/set_config_option", "session/prompt")
    ]
    assert [m for m, _ in methods_and_params] == [
        "session/set_config_option",
        "session/set_config_option",
        "session/prompt",
    ]
    assert methods_and_params[0][1] == {
        "sessionId": "cfg-s1",
        "configId": "interaction_mode",
        "value": "supervised",
    }
    assert methods_and_params[1][1] == {
        "sessionId": "cfg-s1",
        "configId": "model",
        "value": "older",
    }


@pytest.mark.asyncio
async def test_observed_partial_set_config_option_echo_preserves_siblings_and_options(
    tmp_path: Path,
) -> None:
    """Observed sessions keep unlisted siblings and omitted options on partial echoes."""
    initial_options = [
        {
            "id": "model",
            "category": "model",
            "name": "Model",
            "type": "select",
            "currentValue": "demo-v1",
            "options": [{"value": "demo-v1"}, {"value": "demo-v2"}, {"value": "demo-v3"}],
        },
        {
            "id": "effort",
            "category": "thought_level",
            "name": "Effort",
            "type": "select",
            "currentValue": "low",
            "options": [{"value": "low"}, {"value": "xhigh"}],
        },
        {
            "id": "interaction_mode",
            "name": "Interaction mode",
            "type": "select",
            "currentValue": "autonomous",
            "options": [{"value": "autonomous"}, {"value": "supervised"}],
        },
    ]

    async def _fake_rpc(method: str, params: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        if method == "session/new":
            return {"result": {"sessionId": "s-partial-obs", "configOptions": initial_options}}
        if method == "session/set_config_option":
            # Echo only the changed option with currentValue (no options array or siblings).
            return {
                "result": {
                    "configOptions": [{"id": params["configId"], "currentValue": params["value"]}]
                }
            }
        return {"result": {}}

    journal = _make_journal(tmp_path, "conv_partial_echo_obs")
    ex = _make_observed_executor(tmp_path, "fake-acp", journal)
    ex._initialized = True
    ex._native_epoch = "epoch-partial-obs"
    ex._session_reports_negotiated = True
    ex._rpc = _fake_rpc  # type: ignore[assignment]

    sid = await ex._ensure_session()
    assert sid == "s-partial-obs"

    # Warm model switch receives a partial echo containing only model.currentValue.
    await ex._apply_model_override(sid, "demo-v2")
    assert ex._active_model == "demo-v2"
    assert ex._advertised_model_values == ("demo-v1", "demo-v2", "demo-v3")

    # Live effort change receives a partial echo containing only effort.currentValue.
    ex.request_config_option("effort", "xhigh")
    await asyncio.gather(*list(state_of(ex).live_tasks))

    st_opts = state_of(ex).options
    assert st_opts is not None
    st_by_id = {opt["id"]: opt for opt in st_opts}
    assert set(st_by_id) == {"model", "effort", "interaction_mode"}
    assert st_by_id["model"]["currentValue"] == "demo-v2"
    assert st_by_id["model"]["options"] == [
        {"value": "demo-v1"},
        {"value": "demo-v2"},
        {"value": "demo-v3"},
    ]
    assert st_by_id["effort"]["currentValue"] == "xhigh"
    assert st_by_id["effort"]["options"] == [{"value": "low"}, {"value": "xhigh"}]
    assert st_by_id["interaction_mode"]["currentValue"] == "autonomous"

    obs_patches = [
        r.data["operation"]["observation"]
        for r in journal.get_after(0, subscriber_generation="sub-1").records
        if r.kind == "observation.patch"
    ]
    assert [p["config_options_source"] for p in obs_patches] == [
        "session_new",
        "set_config_option",
        "set_config_option",
    ]
    for patch in obs_patches[1:]:
        by_id = {opt["id"]: opt for opt in patch["config_options"]}
        assert set(by_id) == {"model", "effort", "interaction_mode"}
        assert by_id["model"]["options"] == [
            {"value": "demo-v1"},
            {"value": "demo-v2"},
            {"value": "demo-v3"},
        ]
    last_by_id = {opt["id"]: opt for opt in obs_patches[-1]["config_options"]}
    assert last_by_id["model"]["currentValue"] == "demo-v2"
    assert last_by_id["effort"]["currentValue"] == "xhigh"
    assert last_by_id["interaction_mode"]["currentValue"] == "autonomous"


@pytest.mark.asyncio
async def test_no_echo_model_switch_then_partial_effort_echo_preserves_active_model(
    tmp_path: Path,
) -> None:
    """A partial effort echo after a no-echo A->B switch must not reset _active_model."""
    initial_options = [
        {
            "id": "model",
            "category": "model",
            "name": "Model",
            "type": "select",
            "currentValue": "demo-v1",
            "options": [{"value": "demo-v1"}, {"value": "demo-v2"}],
        },
        {
            "id": "effort",
            "category": "thought_level",
            "name": "Effort",
            "type": "select",
            "currentValue": "low",
            "options": [{"value": "low"}, {"value": "xhigh"}],
        },
    ]
    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    async def _fake_rpc(method: str, params: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        rpc_calls.append((method, dict(params)))
        if method == "session/new":
            return {"result": {"sessionId": "s-no-echo", "configOptions": initial_options}}
        if method == "session/set_config_option":
            if params["configId"] == "model":
                # Agent accepts the model switch with an empty (no-echo) result.
                return {"result": {}}
            # Agent replies to effort with a partial echo omitting model.
            return {
                "result": {
                    "configOptions": [{"id": params["configId"], "currentValue": params["value"]}]
                }
            }
        return {"result": {}}

    journal = _make_journal(tmp_path, "conv_no_echo_effort_partial")
    ex = _make_observed_executor(tmp_path, "fake-acp", journal)
    ex._initialized = True
    ex._native_epoch = "epoch-no-echo"
    ex._session_reports_negotiated = True
    ex._rpc = _fake_rpc  # type: ignore[assignment]

    sid = await ex._ensure_session()
    assert sid == "s-no-echo"
    assert ex._active_model == "demo-v1"

    # 1. Switch demo-v1 -> demo-v2 with an empty/no-echo reply.
    await ex._apply_model_override(sid, "demo-v2")
    assert ex._active_model == "demo-v2"

    # 2. Live effort switch receives an effort-only partial echo.
    ex.request_config_option("effort", "xhigh")
    await asyncio.gather(*list(state_of(ex).live_tasks))
    assert ex._active_model == "demo-v2"

    # Both state and journaled observation keep demo-v2 and effort=xhigh.
    st_opts = state_of(ex).options
    assert st_opts is not None
    st_by_id = {opt["id"]: opt for opt in st_opts}
    assert st_by_id["model"]["currentValue"] == "demo-v2"
    assert st_by_id["model"]["options"] == [{"value": "demo-v1"}, {"value": "demo-v2"}]
    assert st_by_id["effort"]["currentValue"] == "xhigh"
    obs_patches = [
        r.data["operation"]["observation"]
        for r in journal.get_after(0, subscriber_generation="sub-1").records
        if r.kind == "observation.patch"
    ]
    last_by_id = {opt["id"]: opt for opt in obs_patches[-1]["config_options"]}
    assert last_by_id["model"]["currentValue"] == "demo-v2"
    assert last_by_id["effort"]["currentValue"] == "xhigh"

    # 3. Switching back to demo-v1 must send the model RPC (not short-circuit).
    await ex._apply_model_override(sid, "demo-v1")
    model_rpcs = [
        params
        for method, params in rpc_calls
        if method == "session/set_config_option" and params.get("configId") == "model"
    ]
    assert [p["value"] for p in model_rpcs] == ["demo-v2", "demo-v1"]
    assert ex._active_model == "demo-v1"
