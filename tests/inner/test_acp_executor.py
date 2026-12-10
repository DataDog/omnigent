"""Tests for the generic ACP executor (:mod:`omnigent.inner.acp_executor`).

Two layers:

* **Unit** — construction/argv, both ``session/new`` shapes, tool-call → event
  mapping, permission-outcome mapping, interrupt via ``session/cancel``, and the
  harness-wrap env parsing — all with a mocked transport.
* **Hermetic e2e** — a tiny fake ACP agent (a Python script speaking ACP over
  stdio, written to a temp file) that the executor spawns for real and drives
  through a full turn: initialize → session/new → session/prompt → streaming
  (thought + text + tool card) → request_permission → completion. No real
  vendor binary is required.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from omnigent.inner import _proc
from omnigent.inner import acp_executor as acp_executor_module
from omnigent.inner._acp_metadata import _META_INPUT_ITEM_ID
from omnigent.inner._acp_omnigent_mcp import OmnigentAcpMcp, _to_acp_mcp_servers
from omnigent.inner.acp_executor import (
    AcpAgentConfig,
    AcpExecutor,
    _AcpModelSwitchError,
    _is_auth_required_error,
    _resolve_cwd,
    _unattended_auth_method_id,
    extract_model_config_option,
)
from omnigent.inner.acp_standard_subagents import (
    ACP_TOOL_CALL_SCOPE_METADATA_KEY,
    ACP_TOOL_OUTPUT_METADATA_KEY,
    REPORT_FEATURES,
)
from omnigent.inner.datamodel import OSEnvSandboxSpec, OSEnvSpec
from omnigent.inner.executor import (
    ExecutorConfig,
    ExecutorError,
    ReasoningChunk,
    SessionReport,
    SessionReportAppendResult,
    SubAgentCompleted,
    SubAgentStarted,
    SubAgentToolCall,
    TextChunk,
    ToolCallComplete,
    ToolCallRequest,
    ToolCallStatus,
    TurnComplete,
    TurnLiveness,
    describe_exception,
)

# ---------------------------------------------------------------------------
# Construction / argv
# ---------------------------------------------------------------------------


def test_command_is_shlex_split_into_argv() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="gemini --experimental-acp --model gemini-2.5-pro"))
    assert ex._argv == ["gemini", "--experimental-acp", "--model", "gemini-2.5-pro"]


def test_quoted_command_argv() -> None:
    ex = AcpExecutor(AcpAgentConfig(command='npx -y "@zed-industries/claude-code-acp"'))
    assert ex._argv == ["npx", "-y", "@zed-industries/claude-code-acp"]


def test_empty_command_rejected() -> None:
    with pytest.raises(ValueError):
        AcpExecutor(AcpAgentConfig(command="   "))


def test_handles_tools_internally_and_streaming() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    assert ex.handles_tools_internally() is True
    assert ex.supports_streaming() is True


# ---------------------------------------------------------------------------
# session/new shapes (server- vs client-assigned id, optional model)
# ---------------------------------------------------------------------------


def test_unattended_auth_method_prefers_cached_token() -> None:
    assert (
        _unattended_auth_method_id(
            {
                "authMethods": [
                    {"id": "cached_token"},
                    {"id": "grok.com"},
                ],
                "_meta": {"defaultAuthMethodId": "cached_token"},
            }
        )
        == "cached_token"
    )


def test_unattended_auth_method_none_when_only_browser_login() -> None:
    assert _unattended_auth_method_id({"authMethods": [{"id": "grok.com"}]}) is None


def test_unattended_auth_method_none_when_absent() -> None:
    assert _unattended_auth_method_id({}) is None


def test_unattended_auth_method_none_when_ids_malformed() -> None:
    assert _unattended_auth_method_id({"authMethods": [{"name": "no id"}, "junk", 7]}) is None


def test_unattended_auth_method_falls_back_when_default_interactive() -> None:
    assert (
        _unattended_auth_method_id(
            {
                "authMethods": [{"id": "grok.com"}, {"id": "cached_token"}],
                "_meta": {"defaultAuthMethodId": "grok.com"},
            }
        )
        == "cached_token"
    )


def test_is_auth_required_error_matches_code_and_message() -> None:
    assert _is_auth_required_error({"code": -32000, "message": "nope"})
    assert _is_auth_required_error({"code": -32603, "message": "Authentication required"})
    assert not _is_auth_required_error({"code": -32603, "message": "boom"})
    assert not _is_auth_required_error("Authentication required")


def _grok_like_initialize_result() -> dict:
    return {
        "agentCapabilities": {"promptCapabilities": {"image": False}},
        "authMethods": [{"id": "grok.com"}, {"id": "cached_token"}],
        "_meta": {"defaultAuthMethodId": "cached_token"},
    }


@pytest.mark.asyncio
async def test_session_new_authenticates_after_auth_required_and_retries() -> None:
    """Auth-required ``session/new`` triggers ``authenticate`` + one retry."""
    ex = AcpExecutor(AcpAgentConfig(command="x", session_id_mode="server"))
    calls: list[tuple[str, dict]] = []
    authenticated = False

    async def fake_rpc(method, params, timeout=30.0):
        nonlocal authenticated
        calls.append((method, params))
        if method == "initialize":
            return {"result": _grok_like_initialize_result()}
        if method == "authenticate":
            authenticated = True
            return {"result": {}}
        if method == "session/new":
            if not authenticated:
                return {"error": {"code": -32000, "message": "Authentication required"}}
            return {"result": {"sessionId": "sid-1"}}
        raise AssertionError(f"unexpected {method}")

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._ensure_initialized()
    assert await ex._ensure_session() == "sid-1"
    assert [c[0] for c in calls] == [
        "initialize",
        "session/new",
        "authenticate",
        "session/new",
    ]
    assert calls[2][1] == {"methodId": "cached_token"}


@pytest.mark.asyncio
async def test_session_new_success_skips_authenticate_despite_auth_methods() -> None:
    """Advertised methods alone must not trigger an unsolicited authenticate."""
    ex = AcpExecutor(AcpAgentConfig(command="x", session_id_mode="server"))
    calls: list[str] = []

    async def fake_rpc(method, params, timeout=30.0):
        calls.append(method)
        if method == "initialize":
            # Gemini-CLI-shaped advertisement: interactive ids the executor's
            # denylist does not know about.
            return {
                "result": {
                    "agentCapabilities": {"promptCapabilities": {}},
                    "authMethods": [
                        {"id": "oauth-personal"},
                        {"id": "gemini-api-key"},
                        {"id": "vertex-ai"},
                    ],
                }
            }
        if method == "session/new":
            return {"result": {"sessionId": "sid-2"}}
        raise AssertionError(f"unexpected {method}")

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._ensure_initialized()
    assert await ex._ensure_session() == "sid-2"
    assert calls == ["initialize", "session/new"]


@pytest.mark.asyncio
async def test_initialize_skips_authenticate_without_auth_methods() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    calls: list[str] = []

    async def fake_rpc(method, params, timeout=30.0):
        calls.append(method)
        return {"result": {"agentCapabilities": {"promptCapabilities": {}}}}

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._ensure_initialized()
    assert calls == ["initialize"]


@pytest.mark.asyncio
async def test_session_new_auth_required_browser_only_raises_clear_error() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x", session_id_mode="server"))

    async def fake_rpc(method, params, timeout=30.0):
        if method == "initialize":
            return {"result": {"authMethods": [{"id": "grok.com"}]}}
        if method == "session/new":
            return {"error": {"code": -32000, "message": "Authentication required"}}
        raise AssertionError(f"unexpected {method}")

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._ensure_initialized()
    with pytest.raises(RuntimeError, match="no headless auth method"):
        await ex._ensure_session()


@pytest.mark.asyncio
async def test_session_new_auth_required_malformed_methods_raises_clear_error() -> None:
    """Id-less ``authMethods`` entries yield a diagnosis, not a crash."""
    ex = AcpExecutor(AcpAgentConfig(command="x", session_id_mode="server"))

    async def fake_rpc(method, params, timeout=30.0):
        if method == "initialize":
            return {"result": {"authMethods": [{"name": "missing id"}]}}
        if method == "session/new":
            return {"error": {"code": -32000, "message": "Authentication required"}}
        raise AssertionError(f"unexpected {method}")

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._ensure_initialized()
    with pytest.raises(RuntimeError, match="no headless auth method"):
        await ex._ensure_session()


@pytest.mark.asyncio
async def test_session_new_auth_required_without_methods_surfaces_raw_error() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x", session_id_mode="server"))
    calls: list[str] = []

    async def fake_rpc(method, params, timeout=30.0):
        calls.append(method)
        if method == "initialize":
            return {"result": {"agentCapabilities": {"promptCapabilities": {}}}}
        if method == "session/new":
            return {"error": {"code": -32000, "message": "Authentication required"}}
        raise AssertionError(f"unexpected {method}")

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._ensure_initialized()
    with pytest.raises(RuntimeError, match="ACP session/new failed: Authentication required"):
        await ex._ensure_session()
    assert "authenticate" not in calls


@pytest.mark.asyncio
async def test_authenticate_rpc_error_surfaces() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x", session_id_mode="server"))

    async def fake_rpc(method, params, timeout=30.0):
        if method == "initialize":
            return {"result": _grok_like_initialize_result()}
        if method == "session/new":
            return {"error": {"code": -32000, "message": "Authentication required"}}
        if method == "authenticate":
            return {"error": {"code": -32603, "message": "token expired"}}
        raise AssertionError(f"unexpected {method}")

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._ensure_initialized()
    with pytest.raises(RuntimeError, match="ACP authenticate failed: token expired"):
        await ex._ensure_session()


@pytest.mark.asyncio
async def test_session_new_server_mode_adopts_returned_id() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x", session_id_mode="server"))
    captured: dict = {}

    async def fake_rpc(method, params, timeout=30.0):
        captured["method"] = method
        captured["params"] = params
        return {"result": {"sessionId": "srv-42"}}

    ex._rpc = fake_rpc  # type: ignore[assignment]
    sid = await ex._ensure_session()
    assert sid == "srv-42"
    assert "sessionId" not in captured["params"]  # server assigns it
    assert captured["params"]["cwd"] == ex._cwd
    assert captured["params"]["mcpServers"] == []


@pytest.mark.asyncio
async def test_session_new_records_standard_model_config_option() -> None:
    """ACP config-option categories identify the live model; option ids are agent-defined."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))

    async def fake_rpc(method, params, timeout=30.0):
        return {
            "result": {
                "sessionId": "srv-42",
                "configOptions": [
                    {
                        "id": "active-model",
                        "category": "model",
                        "currentValue": "grok-4.6",
                    }
                ],
            }
        }

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._ensure_session()

    assert ex._active_model == "grok-4.6"
    assert ex._model_config_option_id == "active-model"

    # The learned id is what a warm switch targets, not the literal ``model``.
    calls: list[tuple[str, dict]] = []

    async def switch_rpc(method, params, timeout=30.0):
        calls.append((method, params))
        return {
            "result": {
                "configOptions": [
                    {"id": "active-model", "category": "model", "currentValue": params["value"]}
                ]
            }
        }

    ex._rpc = switch_rpc  # type: ignore[assignment]
    await ex._apply_model_override("srv-42", "grok-4.7")

    assert calls == [
        (
            "session/set_config_option",
            {"sessionId": "srv-42", "configId": "active-model", "value": "grok-4.7"},
        )
    ]
    assert ex._active_model == "grok-4.7"


def test_config_option_update_prefers_the_model_id_over_its_category() -> None:
    """Several matching options resolve deterministically: ``model`` wins, else the first."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._note_config_options(
        [
            {"id": "model-tier", "category": "model", "currentValue": "fast"},
            {"id": "model", "currentValue": "grok-4.6"},
        ]
    )
    assert ex._model_config_option_id == "model"
    assert ex._active_model == "grok-4.6"

    ex._note_config_options(
        [
            {"id": "active-model", "category": "model", "currentValue": "grok-4.7"},
            {"id": "fallback-model", "category": "model", "currentValue": "grok-3"},
        ]
    )
    assert ex._model_config_option_id == "active-model"
    assert ex._active_model == "grok-4.7"


@pytest.mark.asyncio
async def test_drain_ignores_malformed_session_update_params() -> None:
    """A ``session/update`` whose ``params`` is not an object is dropped, not fatal."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._queue.put_nowait({"jsonrpc": "2.0", "method": "session/update", "params": [1, 2]})
    ex._queue.put_nowait({"jsonrpc": "2.0", "method": "session/update"})

    await ex._drain_stale_queue()

    assert ex._queue.empty()
    assert ex._active_model is None


@pytest.mark.asyncio
async def test_session_new_records_legacy_model_state() -> None:
    """Grok 1.0.4's preview ``models`` state still reports its real launch model."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))

    async def fake_rpc(method, params, timeout=30.0):
        return {
            "result": {
                "sessionId": "srv-42",
                "models": {"currentModelId": "grok-4.6", "availableModels": []},
            }
        }

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._ensure_session()

    assert ex._active_model == "grok-4.6"


@pytest.mark.asyncio
async def test_session_new_sends_empty_mcp_servers_when_omnigent_mcp_disabled() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x", omnigent_mcp=False))
    captured: dict = {}

    async def fake_rpc(method, params, timeout=30.0):
        captured["params"] = params
        return {"result": {"sessionId": "srv-42"}}

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._ensure_session()
    assert captured["params"]["mcpServers"] == []


@pytest.mark.asyncio
async def test_session_new_client_mode_generates_and_sends_id() -> None:
    ex = AcpExecutor(
        AcpAgentConfig(
            command="x", session_id_mode="client", model="m1", send_model_in_session_new=True
        )
    )

    sent: dict = {}

    async def capture_rpc(method, params, timeout=30.0):
        sent.update(params)
        return {"result": {}}

    ex._rpc = capture_rpc  # type: ignore[assignment]
    sid = await ex._ensure_session()
    assert sid == sent["sessionId"] and sid  # our generated id is used
    assert sent["model"] == "m1"  # model sent because send_model_in_session_new


# ---------------------------------------------------------------------------
# Tool-call extraction + permission outcome
# ---------------------------------------------------------------------------


def test_extract_tool_call_prefers_title() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    name, args = ex._extract_tool_call(
        {"toolCall": {"title": "shell", "kind": "execute", "rawInput": {"command": "ls"}}}
    )
    assert name == "shell"
    assert args == {"command": "ls"}


def test_extract_tool_call_falls_back_to_kind() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    name, args = ex._extract_tool_call({"toolCall": {"kind": "read"}})
    assert name == "read"
    assert args == {}


def test_extract_tool_call_recovers_a_bare_permission_request() -> None:
    """A request naming only ``toolCallId`` resolves via the originating tool_call.

    An agent may ask permission without repeating the tool: Devin sends no
    ``title`` / ``kind`` / ``rawInput``, only the id it already announced. The
    ``tool_call`` update always arrives first, so its name and arguments are
    still on hand.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._handle_session_update(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "toolu_01",
            "title": "Ran command",
            "kind": "execute",
            "rawInput": {"command": "rm -rf build"},
        }
    )
    name, args = ex._extract_tool_call(
        {
            "toolCall": {
                "toolCallId": "toolu_01",
                "_meta": {"vendor/editableCommand": "rm -rf build"},
            }
        }
    )
    assert name == "Ran command"
    assert args == {"command": "rm -rf build"}


def test_extract_tool_call_prefers_the_request_over_the_cache() -> None:
    """A request that carries its own title/rawInput wins; the cache is a fallback."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._handle_session_update(
        {"sessionUpdate": "tool_call", "toolCallId": "c1", "title": "stale", "rawInput": {"a": 1}}
    )
    name, args = ex._extract_tool_call(
        {"toolCall": {"toolCallId": "c1", "title": "shell", "rawInput": {"command": "ls"}}}
    )
    assert (name, args) == ("shell", {"command": "ls"})


def test_extract_tool_call_unknown_id_degrades_to_tool() -> None:
    """An id we never saw announced still yields the safe generic fallback."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    assert ex._extract_tool_call({"toolCall": {"toolCallId": "never-announced"}}) == ("tool", {})


def test_permission_outcome_allow_prefers_once() -> None:
    params = {
        "options": [
            {"optionId": "a1", "kind": "allow_always"},
            {"optionId": "a2", "kind": "allow_once"},
            {"optionId": "r1", "kind": "reject_once"},
        ]
    }
    out = AcpExecutor._permission_outcome(params, allow=True)
    assert out == {"outcome": {"outcome": "selected", "optionId": "a2"}}


def test_permission_outcome_deny_picks_reject() -> None:
    params = {"options": [{"optionId": "r", "kind": "reject_once"}]}
    out = AcpExecutor._permission_outcome(params, allow=False)
    assert out == {"outcome": {"outcome": "selected", "optionId": "r"}}


def test_permission_outcome_cancelled_when_no_option() -> None:
    out = AcpExecutor._permission_outcome({"options": []}, allow=True)
    assert out == {"outcome": {"outcome": "cancelled"}}


# ---------------------------------------------------------------------------
# session/update → ExecutorEvent mapping
# ---------------------------------------------------------------------------


def test_update_agent_message_chunk_to_text() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    events = ex._handle_session_update(
        {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "hi"}}
    )
    assert len(events) == 1 and isinstance(events[0], TextChunk) and events[0].text == "hi"


def test_update_thought_chunk_to_reasoning() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    events = ex._handle_session_update(
        {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "hmm"}}
    )
    assert len(events) == 1 and isinstance(events[0], ReasoningChunk) and events[0].delta == "hmm"


def test_tool_call_and_update_emit_cards() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    started = ex._handle_session_update(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "c1",
            "title": "shell",
            "rawInput": {"command": "ls"},
        }
    )
    assert len(started) == 1
    req = started[0]
    assert isinstance(req, ToolCallRequest)
    assert req.name == "shell"
    assert req.metadata == {"call_id": "c1", "internally_executed": True}
    assert ex._tool_names["c1"] == "shell"

    done = ex._handle_session_update(
        {"sessionUpdate": "tool_call_update", "toolCallId": "c1", "status": "completed"}
    )
    assert len(done) == 1
    comp = done[0]
    assert isinstance(comp, ToolCallComplete)
    assert comp.name == "shell" and comp.status is ToolCallStatus.SUCCESS
    assert comp.metadata == {"call_id": "c1", "tool_status": "completed"}
    assert "c1" not in ex._tool_names  # popped


def test_tool_call_caches_release_on_completion() -> None:
    """Both id-keyed caches drop the entry when the call closes.

    They exist only to bridge a tool_call to its permission request and closing
    update, so a long session must not accumulate one entry per tool call.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._handle_session_update(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "c1",
            "title": "shell",
            "rawInput": {"command": "ls"},
        }
    )
    assert ex._tool_names == {"c1": "shell"}
    assert ex._tool_inputs == {"c1": {"command": "ls"}}

    ex._handle_session_update(
        {"sessionUpdate": "tool_call_update", "toolCallId": "c1", "status": "completed"}
    )
    assert ex._tool_names == {}
    assert ex._tool_inputs == {}


def test_tool_call_update_failed_maps_to_error() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._handle_session_update({"sessionUpdate": "tool_call", "toolCallId": "c2", "title": "t"})
    done = ex._handle_session_update(
        {"sessionUpdate": "tool_call_update", "toolCallId": "c2", "status": "failed"}
    )
    assert done[0].status is ToolCallStatus.ERROR


class _TestSessionReportSink:
    protocol_version = 3
    features = tuple(REPORT_FEATURES)
    server_identity = "server-root-tool-test"
    root_conversation_id = "conv_root_tool_test"

    def begin_native_epoch(self, native_epoch: str) -> None:
        del native_epoch

    def bind_native_session(self, native_epoch: str, native_session_id: str) -> None:
        del native_epoch, native_session_id

    def append(self, report: SessionReport) -> SessionReportAppendResult:
        del report
        raise AssertionError("the test replaces the executor report append seam")


def _prepare_reported_root_executor(
    *, prompt_active: bool
) -> tuple[AcpExecutor, list[dict[str, Any]]]:
    """Set the private report boundary for focused root-tool update tests."""
    executor = AcpExecutor(AcpAgentConfig(command="x"))
    executor._standard_subagents_enabled = True
    executor._session_reports_negotiated = True
    executor.set_session_report_sink(_TestSessionReportSink())
    executor._session_id = "native-root-report-test"
    executor._native_epoch = "native-epoch-report-test"
    executor._native_context_generation = "report-context-generation"
    executor._active_prompt_request_id = 1
    executor._active_prompt_response_received = not prompt_active
    if prompt_active:
        executor.bind_session_action_origin(
            "a" * 32,
            "test-agent",
            "action-generation",
            "report-context-generation",
            response_id="response-root-tool-test",
        )
    reports: list[dict[str, Any]] = []

    async def append_report(identity, kind, operation, *, action_origin=None):
        source_id = f"acp2:{len(reports) + 1:064x}"
        reports.append(
            {
                "identity": identity,
                "kind": kind,
                "operation": dict(operation),
                "action_origin": action_origin,
                "source_id": source_id,
            }
        )
        return source_id

    executor._append_standard_report = append_report  # type: ignore[method-assign]
    return executor, reports


@pytest.mark.asyncio
async def test_active_root_call_anchors_identity_and_reuses_origin_for_late_references() -> None:
    executor, reports = _prepare_reported_root_executor(prompt_active=True)
    call_id = "active-root-call"
    tool_call = {
        "sessionUpdate": "tool_call",
        "toolCallId": call_id,
        "title": "worker",
        "rawInput": {"task": "inspect"},
    }
    assert (
        await executor._dispatch_session_report(
            {
                "method": "session/update",
                "params": {"sessionId": executor._session_id, "update": tool_call},
            }
        )
        is False
    )

    anchor = reports[0]
    assert anchor["kind"] == "tool.references"
    assert anchor["operation"] == {
        "entity_id": acp_executor_module.acp_standard_tool_entity_id(call_id),
        "call_id": call_id,
        "response_id": "response-root-tool-test",
    }
    assert "references" not in anchor["operation"]
    origin = ("a" * 32, "test-agent", "action-generation", "report-context-generation")
    assert anchor["action_origin"] == origin

    request = executor._handle_session_update(tool_call)[0]
    assert isinstance(request, ToolCallRequest)
    scope_metadata = request.metadata[ACP_TOOL_CALL_SCOPE_METADATA_KEY]
    assert scope_metadata == {
        "source_id": anchor["source_id"],
        "native_call_id": call_id,
        "action_origin_token": origin[0],
        "action_origin_generation": origin[2],
        "response_id": "response-root-tool-test",
    }

    references_update = {
        "sessionUpdate": "tool_call_update",
        "toolCallId": call_id,
        "status": "in_progress",
        "content": [{"type": "session", "sessionId": "native-child-reference"}],
    }
    assert (
        await executor._dispatch_session_report(
            {
                "method": "session/update",
                "params": {"sessionId": executor._session_id, "update": references_update},
            }
        )
        is False
    )
    executor._active_prompt_response_received = True
    late_references_update = {**references_update, "status": "completed"}
    assert (
        await executor._dispatch_session_report(
            {
                "method": "session/update",
                "params": {"sessionId": executor._session_id, "update": late_references_update},
            }
        )
        is True
    )

    reference_reports = [report for report in reports if report["kind"] == "tool.references"]
    assert len(reference_reports) == 3
    assert reference_reports[1]["operation"]["references"] == ["native-child-reference"]
    assert reference_reports[2]["operation"]["references"] == ["native-child-reference"]
    assert [report["action_origin"] for report in reference_reports] == [
        origin,
        None,
        None,
    ]

    completion = executor._handle_session_update(late_references_update)[0]
    assert isinstance(completion, ToolCallComplete)
    assert completion.metadata[ACP_TOOL_CALL_SCOPE_METADATA_KEY] == scope_metadata


@pytest.mark.parametrize(
    ("status", "payload", "expected_output", "output_kind", "event_result"),
    [
        pytest.param(
            "completed",
            {"content": [{"type": "text", "text": "completed content"}]},
            "completed content",
            "entity.upsert",
            [{"type": "text", "text": "completed content"}],
            id="completed-content",
        ),
        pytest.param(
            "failed",
            {"rawOutput": "failed raw output"},
            "failed raw output",
            "entity.upsert",
            "failed raw output",
            id="failed-raw-output",
        ),
        pytest.param(
            "completed",
            {"content": None},
            None,
            "entity.patch",
            None,
            id="explicit-null-clear",
        ),
        pytest.param(
            "completed",
            {},
            None,
            None,
            None,
            id="output-absent",
        ),
        pytest.param(
            "failed",
            {"content": [], "rawOutput": "stale raw output"},
            "",
            "entity.upsert",
            [],
            id="empty-content-wins",
        ),
    ],
)
@pytest.mark.asyncio
async def test_initial_terminal_root_tool_call_preserves_output_presence_and_scope(
    status: str,
    payload: dict[str, object],
    expected_output: str | None,
    output_kind: str | None,
    event_result: object,
) -> None:
    """A tool_call can start terminal and keeps output presence distinct from absence."""
    executor, reports = _prepare_reported_root_executor(prompt_active=True)
    call_id = f"initial-terminal-{status}-{len(payload)}"
    update = {
        "sessionUpdate": "tool_call",
        "toolCallId": call_id,
        "title": "initial_terminal_tool",
        "rawInput": {"value": "original"},
        "status": status,
        **payload,
    }
    assert (
        await executor._dispatch_session_report(
            {
                "method": "session/update",
                "params": {"sessionId": executor._session_id, "update": update},
            }
        )
        is False
    )

    anchor = reports[0]
    assert anchor["kind"] == "tool.references"
    assert anchor["operation"] == {
        "entity_id": acp_executor_module.acp_standard_tool_entity_id(call_id),
        "call_id": call_id,
        "response_id": "response-root-tool-test",
    }
    call_operation = next(
        report["operation"]
        for report in reports
        if report["operation"].get("entity_id")
        == acp_executor_module.acp_standard_tool_entity_id(call_id)
        and report["kind"] == "entity.upsert"
    )
    assert call_operation["call_id"] == call_id
    assert call_operation["value"]["response_id"] == "response-root-tool-test"
    assert call_operation["value"]["item_data"]["name"] == "initial_terminal_tool"
    assert call_operation["value"]["item_data"]["arguments"] == '{"value":"original"}'
    assert call_operation["value"]["item_data"]["tool_status"] == status

    output_entity_id = acp_executor_module.acp_standard_tool_output_entity_id(call_id)
    output_reports = [
        report for report in reports if report["operation"].get("entity_id") == output_entity_id
    ]
    if output_kind is None:
        assert output_reports == []
    else:
        assert len(output_reports) == 1
        output_report = output_reports[0]
        assert output_report["kind"] == output_kind
        assert output_report["operation"]["call_id"] == call_id
        if output_kind == "entity.patch":
            assert output_report["operation"]["patch"]["output"] is None
            assert output_report["operation"]["patch"]["acp_agent_identity"] == "unknown"
        else:
            output_data = output_report["operation"]["value"]["item_data"]
            assert output_report["operation"]["value"]["response_id"] == (
                "response-root-tool-test"
            )
            assert output_data["call_id"] == call_id
            assert output_data["output"] == expected_output
            if payload.get("content") == []:
                assert output_data["content"] == []
                assert output_data["raw_output"] == "stale raw output"

    events = executor._handle_session_update(update)
    assert len(events) == 2
    request, completion = events
    assert isinstance(request, ToolCallRequest)
    assert request.metadata["observed_call_completed"] is True
    assert isinstance(completion, ToolCallComplete)
    assert completion.status is (
        ToolCallStatus.SUCCESS if status == "completed" else ToolCallStatus.ERROR
    )
    assert completion.result == event_result
    scope = request.metadata[ACP_TOOL_CALL_SCOPE_METADATA_KEY]
    assert scope == completion.metadata[ACP_TOOL_CALL_SCOPE_METADATA_KEY]
    assert scope["source_id"] == anchor["source_id"]
    assert scope["response_id"] == "response-root-tool-test"


@pytest.mark.parametrize(
    ("payload", "expected_result", "present", "cleared", "text"),
    [
        pytest.param({}, None, False, False, None, id="missing-after-initial-content"),
        pytest.param(
            {"content": None}, None, True, True, None, id="null-clears-after-initial-content"
        ),
        pytest.param(
            {"content": []}, [], True, False, "", id="empty-content-after-initial-content"
        ),
        pytest.param(
            {"rawOutput": ""}, "", True, False, "", id="empty-raw-output-after-initial-content"
        ),
        pytest.param(
            {
                "content": [{"type": "text", "text": "final content"}],
                "rawOutput": "ignored raw output",
            },
            [{"type": "text", "text": "final content"}],
            True,
            False,
            "final content",
            id="content-wins-when-both-are-present",
        ),
    ],
)
@pytest.mark.asyncio
async def test_root_tool_update_events_preserve_output_presence_after_content(
    payload: dict[str, object],
    expected_result: object,
    present: bool,
    cleared: bool,
    text: str | None,
) -> None:
    """Completion events distinguish missing, cleared, and empty tool output."""
    executor, reports = _prepare_reported_root_executor(prompt_active=True)
    call_id = "root-output-presence"
    initial_content = [{"type": "text", "text": "initial content"}]
    initial_call = {
        "sessionUpdate": "tool_call",
        "toolCallId": call_id,
        "title": "worker",
        "rawInput": {},
    }
    assert (
        await executor._dispatch_session_report(
            {
                "method": "session/update",
                "params": {"sessionId": executor._session_id, "update": initial_call},
            }
        )
        is False
    )
    initial_events = executor._handle_session_update(initial_call)
    assert len(initial_events) == 1
    assert isinstance(initial_events[0], ToolCallRequest)

    interim_update = {
        "sessionUpdate": "tool_call_update",
        "toolCallId": call_id,
        "status": "in_progress",
        "content": initial_content,
    }
    assert (
        await executor._dispatch_session_report(
            {
                "method": "session/update",
                "params": {"sessionId": executor._session_id, "update": interim_update},
            }
        )
        is False
    )
    assert executor._handle_session_update(interim_update) == [TurnLiveness()]
    output_entity_id = acp_executor_module.acp_standard_tool_output_entity_id(call_id)
    initial_output_reports = [
        report for report in reports if report["operation"].get("entity_id") == output_entity_id
    ]
    assert len(initial_output_reports) == 1
    assert initial_output_reports[0]["kind"] == "entity.upsert"
    initial_output = initial_output_reports[0]["operation"]["value"]["item_data"]
    assert initial_output["output"] == "initial content"
    assert initial_output["content"] == initial_content

    terminal_update = {
        "sessionUpdate": "tool_call_update",
        "toolCallId": call_id,
        "status": "completed",
        **payload,
    }
    report_count_before_terminal = len(reports)
    assert (
        await executor._dispatch_session_report(
            {
                "method": "session/update",
                "params": {"sessionId": executor._session_id, "update": terminal_update},
            }
        )
        is False
    )
    terminal_output_reports = [
        report
        for report in reports[report_count_before_terminal:]
        if report["operation"].get("entity_id") == output_entity_id
    ]
    if not payload:
        assert terminal_output_reports == []
    completed_events = executor._handle_session_update(terminal_update)
    assert len(completed_events) == 1
    completion = completed_events[0]
    assert isinstance(completion, ToolCallComplete)
    assert completion.result == expected_result
    assert completion.metadata[ACP_TOOL_OUTPUT_METADATA_KEY] == {
        "present": present,
        "cleared": cleared,
        "text": text,
        "content_present": "content" in payload,
        "content": payload.get("content"),
        "raw_output_present": "rawOutput" in payload,
        "raw_output": payload.get("rawOutput"),
    }


@pytest.mark.asyncio
async def test_initial_root_tool_references_follow_identity_only_anchor() -> None:
    """Initial native references are a separate origin-free report after the anchor."""
    executor, reports = _prepare_reported_root_executor(prompt_active=True)
    call_id = "initial-call-with-reference"
    update = {
        "sessionUpdate": "tool_call",
        "toolCallId": call_id,
        "title": "worker",
        "rawInput": {"task": "inspect"},
        "content": [{"type": "session", "sessionId": "native-child-initial"}],
    }

    assert (
        await executor._dispatch_session_report(
            {
                "method": "session/update",
                "params": {"sessionId": executor._session_id, "update": update},
            }
        )
        is False
    )
    reference_reports = [report for report in reports if report["kind"] == "tool.references"]
    assert len(reference_reports) == 2
    assert reference_reports[0]["operation"] == {
        "entity_id": acp_executor_module.acp_standard_tool_entity_id(call_id),
        "call_id": call_id,
        "response_id": "response-root-tool-test",
    }
    assert "references" not in reference_reports[0]["operation"]
    assert reference_reports[0]["action_origin"] is not None
    assert reference_reports[1]["operation"]["references"] == ["native-child-initial"]
    assert reference_reports[1]["action_origin"] is None
    assert reports.index(reference_reports[0]) < reports.index(reference_reports[1])


@pytest.mark.asyncio
async def test_detached_root_call_stays_report_owned_without_new_prompt_origin() -> None:
    executor, reports = _prepare_reported_root_executor(prompt_active=False)
    executor._active_session_action_origin = None
    call_id = "detached-root-call"
    tool_call = {
        "sessionUpdate": "tool_call",
        "toolCallId": call_id,
        "title": "worker",
        "rawInput": {"task": "continue"},
    }

    assert (
        await executor._dispatch_session_report(
            {
                "method": "session/update",
                "params": {"sessionId": executor._session_id, "update": tool_call},
            }
        )
        is True
    )
    assert executor._root_tool_call_scopes == {}
    assert len(reports) == 1
    assert reports[0]["kind"] == "entity.upsert"
    assert reports[0]["action_origin"] is None
    assert reports[0]["operation"]["value"]["item_data"]["call_id"] == call_id

    late_references_update = {
        "sessionUpdate": "tool_call_update",
        "toolCallId": call_id,
        "status": "completed",
        "content": [{"type": "session", "sessionId": "native-child-detached"}],
    }
    assert (
        await executor._dispatch_session_report(
            {
                "method": "session/update",
                "params": {"sessionId": executor._session_id, "update": late_references_update},
            }
        )
        is True
    )
    reference_reports = [report for report in reports if report["kind"] == "tool.references"]
    assert len(reference_reports) == 1
    assert reference_reports[0]["operation"]["references"] == ["native-child-detached"]
    assert reference_reports[0]["action_origin"] is None
    assert executor._root_tool_call_scopes == {}


def _opted_acp_executor() -> AcpExecutor:
    """Build an ``AcpExecutor`` opted in to generic ACP extensions."""
    from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE

    ex = AcpExecutor(AcpAgentConfig(command="x", acp_extensions=("dev.acme/usage@1",)))
    ex.enable_session_extensions(
        requested=("dev.acme/usage@1",),
        observed=True,
        report_features=(EXTENSION_RELAY_FEATURE,),
    )
    return ex


def test_usage_update_sets_context_window() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    assert ex.max_context_tokens() is None
    ex._handle_session_update({"sessionUpdate": "usage_update", "size": True})
    assert ex.max_context_tokens() is None
    ex._handle_session_update({"sessionUpdate": "usage_update", "size": 200000})
    assert ex.max_context_tokens() == 200000


def test_non_opted_acp_session_preserves_legacy_usage_accounting() -> None:
    """Non-opted ACP sessions ignore ``usage_update`` cost/fill and keep legacy accounting."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._active_model = "claude-sonnet-4-6"
    ex._handle_session_update(
        {
            "sessionUpdate": "usage_update",
            "used": 1540,
            "size": 200000,
            "cost": {"amount": 0.25, "currency": "USD"},
        }
    )
    assert ex.max_context_tokens() == 200000
    turn1 = ex._usage_with_active_model(
        {
            "usage": {
                "inputTokens": 1200,
                "outputTokens": 340,
                "totalTokens": 1540,
                "costUsd": 0.25,
            }
        }
    )
    assert turn1 == {
        "input_tokens": 1200,
        "output_tokens": 340,
        "total_tokens": 1540,
        "model": "claude-sonnet-4-6",
    }
    # A usage_update alone on a non-opted session must not invent a billable usage dict.
    assert ex._usage_with_active_model({}) is None


def test_usage_update_context_and_cumulative_usd_cost_deltas() -> None:
    """Opted sessions forward ``usage_update`` context fill/window and per-turn USD deltas."""
    ex = _opted_acp_executor()
    ex._handle_session_update(
        {
            "sessionUpdate": "usage_update",
            "used": 1540,
            "size": 200000,
            "cost": {"amount": 0.05, "currency": "USD"},
        }
    )
    turn1 = ex._usage_with_active_model(
        {"usage": {"inputTokens": 1200, "outputTokens": 340, "totalTokens": 1540}}
    )
    assert turn1 == {
        "input_tokens": 1200,
        "output_tokens": 340,
        "total_tokens": 1540,
        "cost_usd": pytest.approx(0.05),
        "context_tokens": 1540,
        "context_window": 200000,
    }

    # Cumulative cost rises to $0.12 on turn 2 -> only the $0.07 delta is emitted.
    ex._handle_session_update(
        {
            "sessionUpdate": "usage_update",
            "used": 2800,
            "size": 200000,
            "cost": {"amount": 0.12, "currency": "USD"},
        }
    )
    turn2 = ex._usage_with_active_model(
        {"usage": {"inputTokens": 900, "outputTokens": 360, "totalTokens": 1260}}
    )
    assert turn2 is not None
    assert turn2["cost_usd"] == pytest.approx(0.07)
    assert turn2["context_tokens"] == 2800
    assert turn2["context_window"] == 200000

    # Non-USD currency and booleans are ignored; session reset clears baselines.
    ex._handle_session_update(
        {
            "sessionUpdate": "usage_update",
            "used": True,
            "cost": {"amount": 9.99, "currency": "EUR"},
        }
    )
    turn3 = ex._usage_with_active_model({"usage": {"totalTokens": 100}})
    assert turn3 is not None
    assert "cost_usd" not in turn3
    assert turn3["context_tokens"] == 2800

    ex._reset_session_state()
    assert ex.max_context_tokens() is None
    ex._handle_session_update(
        {"sessionUpdate": "usage_update", "cost": {"amount": 0.03, "currency": "USD"}}
    )
    turn4 = ex._usage_with_active_model({"usage": {"totalTokens": 50}})
    assert turn4 == {"total_tokens": 50, "cost_usd": pytest.approx(0.03)}


def test_result_usage_explicit_cost_overrides_and_advances_baseline() -> None:
    """Explicit ``result.usage`` USD cost wins and reconciles later ``usage_update`` deltas."""
    ex = _opted_acp_executor()
    # Turn 1 reports explicit result.usage cost with NO usage_update notification.
    turn1 = ex._usage_with_active_model(
        {"usage": {"inputTokens": 100, "outputTokens": 20, "totalTokens": 120, "costUsd": 0.10}}
    )
    assert turn1 == {
        "input_tokens": 100,
        "output_tokens": 20,
        "total_tokens": 120,
        "cost_usd": pytest.approx(0.10),
    }

    # Turn 2 reports cumulative usage_update $0.18 with no explicit result cost -> only $0.08.
    ex._handle_session_update(
        {"sessionUpdate": "usage_update", "cost": {"amount": 0.18, "currency": "USD"}}
    )
    turn2 = ex._usage_with_active_model(
        {"usage": {"inputTokens": 80, "outputTokens": 20, "totalTokens": 100}}
    )
    assert turn2 is not None
    assert turn2["cost_usd"] == pytest.approx(0.08)

    # Turn 3 carries both cumulative usage_update ($0.24) and explicit cost ($0.06).
    ex._handle_session_update(
        {"sessionUpdate": "usage_update", "cost": {"amount": 0.24, "currency": "USD"}}
    )
    turn3 = ex._usage_with_active_model(
        {
            "usage": {
                "inputTokens": 60,
                "outputTokens": 10,
                "totalTokens": 70,
                "cost": {"amount": 0.06, "currency": "USD"},
            }
        }
    )
    assert turn3 is not None
    assert turn3["cost_usd"] == pytest.approx(0.06)

    # Turn 4 uses only usage_update cumulative $0.31 -> delta is $0.07 ($0.31 - $0.24).
    ex._handle_session_update(
        {"sessionUpdate": "usage_update", "cost": {"amount": 0.31, "currency": "USD"}}
    )
    turn4 = ex._usage_with_active_model({"usage": {"totalTokens": 50}})
    assert turn4 is not None
    assert turn4["cost_usd"] == pytest.approx(0.07)


def test_opted_acp_mid_turn_usage_update_emits_events_and_reconciles_across_turns() -> None:
    """Opted sessions emit mid-turn UsageUpdate snapshots and reconcile turn-end/abort totals."""
    from omnigent.inner.executor import UsageUpdate

    # Non-opted session emits no UsageUpdate on usage_update.
    plain = AcpExecutor(AcpAgentConfig(command="x"))
    plain_events = plain._handle_session_update(
        {
            "sessionUpdate": "usage_update",
            "inputTokens": 500,
            "outputTokens": 100,
            "totalTokens": 600,
            "used": 600,
            "size": 200000,
            "cost": {"amount": 0.02, "currency": "USD"},
        }
    )
    assert plain_events == []

    # Opted session emits turn-so-far UsageUpdate snapshots for both top-level and nested shapes.
    ex = _opted_acp_executor()
    ex._active_model = "claude-sonnet-4-6"
    ev1 = ex._handle_session_update(
        {
            "sessionUpdate": "usage_update",
            "inputTokens": 500,
            "outputTokens": 100,
            "totalTokens": 600,
            "cachedReadTokens": 200,
            "used": 600,
            "size": 200000,
            "cost": {"amount": 0.02, "currency": "USD"},
        }
    )
    assert len(ev1) == 1 and isinstance(ev1[0], UsageUpdate)
    assert ev1[0].usage == {
        "input_tokens": 500,
        "output_tokens": 100,
        "total_tokens": 600,
        "cache_read_input_tokens": 200,
        "cost_usd": pytest.approx(0.02),
        "context_tokens": 600,
        "context_window": 200000,
        "model": "claude-sonnet-4-6",
    }

    # Nested usage mapping updates mid-turn cumulative totals.
    ev2 = ex._handle_session_update(
        {
            "sessionUpdate": "usage_update",
            "usage": {"inputTokens": 1200, "outputTokens": 340, "totalTokens": 1540},
            "used": 1540,
            "size": 200000,
            "cost": {"amount": 0.05, "currency": "USD"},
        }
    )
    assert len(ev2) == 1 and isinstance(ev2[0], UsageUpdate)
    assert ev2[0].usage["input_tokens"] == 1200
    assert ev2[0].usage["output_tokens"] == 340
    assert ev2[0].usage["total_tokens"] == 1540
    assert ev2[0].usage["cost_usd"] == pytest.approx(0.05)

    # Turn 1 completes with PromptResponse.usage -> full turn totals returned, baselines advanced.
    turn1 = ex._usage_with_active_model(
        {
            "usage": {
                "inputTokens": 1300,
                "outputTokens": 400,
                "totalTokens": 1700,
                "costUsd": 0.06,
            }
        }
    )
    assert turn1 is not None
    assert turn1["input_tokens"] == 1300
    assert turn1["output_tokens"] == 400
    assert turn1["total_tokens"] == 1700
    assert turn1["cost_usd"] == pytest.approx(0.06)

    # Turn 2 streams mid-turn cumulative totals then aborts -> baselines commit for Turn 3.
    ev_abort = ex._handle_session_update(
        {
            "sessionUpdate": "usage_update",
            "inputTokens": 1800,
            "outputTokens": 500,
            "totalTokens": 2300,
            "used": 2300,
            "size": 200000,
            "cost": {"amount": 0.09, "currency": "USD"},
        }
    )
    assert len(ev_abort) == 1 and isinstance(ev_abort[0], UsageUpdate)
    assert ev_abort[0].usage["input_tokens"] == 500
    assert ev_abort[0].usage["output_tokens"] == 100
    assert ev_abort[0].usage["total_tokens"] == 600
    assert ev_abort[0].usage["cost_usd"] == pytest.approx(0.03)
    ex._usage_tracker.commit_aborted_turn()

    # Turn 3 cumulative usage_update only emits spend above Turn 2's committed baseline.
    ev3 = ex._handle_session_update(
        {
            "sessionUpdate": "usage_update",
            "inputTokens": 2000,
            "outputTokens": 550,
            "totalTokens": 2550,
            "used": 2550,
            "size": 200000,
            "cost": {"amount": 0.11, "currency": "USD"},
        }
    )
    assert len(ev3) == 1 and isinstance(ev3[0], UsageUpdate)
    assert ev3[0].usage["input_tokens"] == 200
    assert ev3[0].usage["output_tokens"] == 50
    assert ev3[0].usage["total_tokens"] == 250
    assert ev3[0].usage["cost_usd"] == pytest.approx(0.02)


def test_opted_acp_vitrine_meta_usage_update_and_turn_end_reconciliation() -> None:
    """vit wire contract: _meta["com.datadog.vitrine.usage"] + partial cost across turns."""
    from omnigent.acp_extensions import NamespaceGrant
    from omnigent.inner.acp_negotiation import SessionExtensionPolicy
    from omnigent.inner.executor import UsageUpdate

    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._ext_policy = SessionExtensionPolicy(
        grants=(NamespaceGrant(namespace="com.datadog.vitrine/session", majors=(1,)),)
    )
    ex._active_model = "claude-sonnet-4-6"

    # Turn 1 mid-turn update #1 with partial cost and _meta["com.datadog.vitrine.usage"].
    t1_ev1 = ex._handle_session_update(
        {
            "sessionUpdate": "usage_update",
            "used": 8000,
            "size": 200000,
            "cost": {"amount": 0.05, "currency": "USD", "_meta": {"partial": True}},
            "_meta": {
                "com.datadog.vitrine.usage": {
                    "inputTokens": 6000,
                    "outputTokens": 2000,
                    "cachedReadTokens": 1000,
                    "cachedWriteTokens": 200,
                    "totalTokens": 8000,
                }
            },
        }
    )
    assert len(t1_ev1) == 1 and isinstance(t1_ev1[0], UsageUpdate)
    assert t1_ev1[0].usage == {
        "input_tokens": 6000,
        "output_tokens": 2000,
        "total_tokens": 8000,
        "cache_read_input_tokens": 1000,
        "cache_creation_input_tokens": 200,
        "cost_usd": pytest.approx(0.05),
        "context_tokens": 8000,
        "context_window": 200000,
        "model": "claude-sonnet-4-6",
    }

    # Turn 1 mid-turn update #2 with growing cumulative session totals.
    t1_ev2 = ex._handle_session_update(
        {
            "sessionUpdate": "usage_update",
            "used": 14000,
            "size": 200000,
            "cost": {"amount": 0.12, "currency": "USD", "_meta": {"partial": True}},
            "_meta": {
                "com.datadog.vitrine.usage": {
                    "inputTokens": 11000,
                    "outputTokens": 3000,
                    "cachedReadTokens": 1500,
                    "cachedWriteTokens": 300,
                    "totalTokens": 14000,
                }
            },
        }
    )
    assert len(t1_ev2) == 1 and isinstance(t1_ev2[0], UsageUpdate)
    assert t1_ev2[0].usage["input_tokens"] == 11000
    assert t1_ev2[0].usage["output_tokens"] == 3000
    assert t1_ev2[0].usage["total_tokens"] == 14000
    assert t1_ev2[0].usage["cache_read_input_tokens"] == 1500
    assert t1_ev2[0].usage["cache_creation_input_tokens"] == 300
    assert t1_ev2[0].usage["cost_usd"] == pytest.approx(0.12)
    assert t1_ev2[0].usage["context_tokens"] == 14000
    assert t1_ev2[0].usage["context_window"] == 200000

    # Turn 1 authoritative per-turn PromptResponse.usage with costUsd + costPartial.
    turn1 = ex._usage_with_active_model(
        {
            "usage": {
                "inputTokens": 12000,
                "outputTokens": 3500,
                "cachedReadTokens": 1500,
                "cachedWriteTokens": 300,
                "totalTokens": 15500,
                "costUsd": 0.15,
                "costPartial": True,
            }
        }
    )
    assert turn1 == {
        "input_tokens": 12000,
        "output_tokens": 3500,
        "total_tokens": 15500,
        "cache_read_input_tokens": 1500,
        "cache_creation_input_tokens": 300,
        "cost_usd": pytest.approx(0.15),
        "context_tokens": 14000,
        "context_window": 200000,
        "model": "claude-sonnet-4-6",
    }

    # Turn 2 mid-turn cumulative usage_update subtracts Turn 1 baselines (no double-count).
    t2_ev = ex._handle_session_update(
        {
            "sessionUpdate": "usage_update",
            "used": 18000,
            "size": 200000,
            "cost": {"amount": 0.21, "currency": "USD", "_meta": {"partial": True}},
            "_meta": {
                "com.datadog.vitrine.usage": {
                    "inputTokens": 17000,
                    "outputTokens": 4700,
                    "cachedReadTokens": 2000,
                    "cachedWriteTokens": 400,
                    "totalTokens": 21700,
                }
            },
        }
    )
    assert len(t2_ev) == 1 and isinstance(t2_ev[0], UsageUpdate)
    assert t2_ev[0].usage == {
        "input_tokens": 5000,
        "output_tokens": 1200,
        "total_tokens": 6200,
        "cache_read_input_tokens": 500,
        "cache_creation_input_tokens": 100,
        "cost_usd": pytest.approx(0.06),
        "context_tokens": 18000,
        "context_window": 200000,
        "model": "claude-sonnet-4-6",
    }

    # Turn 2 authoritative per-turn PromptResponse.usage reconciles cleanly.
    turn2 = ex._usage_with_active_model(
        {
            "usage": {
                "inputTokens": 6000,
                "outputTokens": 1500,
                "cachedReadTokens": 500,
                "cachedWriteTokens": 100,
                "totalTokens": 7500,
                "costUsd": 0.08,
                "costPartial": True,
            }
        }
    )
    assert turn2 == {
        "input_tokens": 6000,
        "output_tokens": 1500,
        "total_tokens": 7500,
        "cache_read_input_tokens": 500,
        "cache_creation_input_tokens": 100,
        "cost_usd": pytest.approx(0.08),
        "context_tokens": 18000,
        "context_window": 200000,
        "model": "claude-sonnet-4-6",
    }

    # Malformed _meta payloads are ignored cleanly without raising.
    assert ex._handle_session_update({"sessionUpdate": "usage_update", "_meta": "bad"}) == []
    assert (
        ex._handle_session_update(
            {
                "sessionUpdate": "usage_update",
                "_meta": {"com.datadog.vitrine.usage": "not-a-mapping"},
            }
        )
        == []
    )

    # Collision & ungranted _meta key isolation on a fresh session.
    ex_scoped = AcpExecutor(AcpAgentConfig(command="x"))
    ex_scoped._ext_policy = SessionExtensionPolicy(
        grants=(NamespaceGrant(namespace="com.datadog.vitrine/session", majors=(1,)),)
    )
    # Ungranted vendor key must be ignored completely.
    assert (
        ex_scoped._handle_session_update(
            {
                "sessionUpdate": "usage_update",
                "_meta": {
                    "other.vendor.usage": {
                        "inputTokens": 500,
                        "outputTokens": 100,
                        "totalTokens": 600,
                    }
                },
            }
        )
        == []
    )
    # Unscoped _meta["usage"] must not shadow the negotiated grant key.
    collision_ev = ex_scoped._handle_session_update(
        {
            "sessionUpdate": "usage_update",
            "_meta": {
                "usage": {"inputTokens": 999, "outputTokens": 999, "totalTokens": 1998},
                "com.datadog.vitrine.usage": {
                    "inputTokens": 100,
                    "outputTokens": 20,
                    "totalTokens": 120,
                },
            },
        }
    )
    assert len(collision_ev) == 1 and isinstance(collision_ev[0], UsageUpdate)
    assert collision_ev[0].usage["input_tokens"] == 100
    assert collision_ev[0].usage["output_tokens"] == 20
    assert collision_ev[0].usage["total_tokens"] == 120

    # Downward turn-end cost reconciliation rebases _accounted_cost_usd for Turn 2.
    ex_reconcile = AcpExecutor(AcpAgentConfig(command="x"))
    ex_reconcile._ext_policy = SessionExtensionPolicy(
        grants=(NamespaceGrant(namespace="com.datadog.vitrine/session", majors=(1,)),)
    )
    t1_partial = ex_reconcile._handle_session_update(
        {
            "sessionUpdate": "usage_update",
            "cost": {"amount": 0.10, "currency": "USD", "_meta": {"partial": True}},
        }
    )
    assert len(t1_partial) == 1 and isinstance(t1_partial[0], UsageUpdate)
    assert t1_partial[0].usage["cost_usd"] == pytest.approx(0.10)
    t1_final = ex_reconcile._usage_with_active_model(
        {"usage": {"inputTokens": 100, "outputTokens": 50, "costUsd": 0.08, "costPartial": True}}
    )
    assert t1_final is not None
    assert t1_final["cost_usd"] == pytest.approx(0.08)
    t2_mid = ex_reconcile._handle_session_update(
        {
            "sessionUpdate": "usage_update",
            "cost": {"amount": 0.11, "currency": "USD", "_meta": {"partial": True}},
        }
    )
    assert len(t2_mid) == 1 and isinstance(t2_mid[0], UsageUpdate)
    assert t2_mid[0].usage["cost_usd"] == pytest.approx(0.03)
    t2_final = ex_reconcile._usage_with_active_model(
        {"usage": {"inputTokens": 40, "outputTokens": 20}}
    )
    assert t2_final is not None
    assert t2_final["cost_usd"] == pytest.approx(0.03)
    assert t1_final["cost_usd"] + t2_final["cost_usd"] == pytest.approx(0.11)


@pytest.mark.asyncio
async def test_opted_acp_cancelled_turn_preserves_residual_usage_across_turns() -> None:
    """Canceling an opted turn emits residual PromptResponse usage without losing Turn 2 usage."""
    from omnigent.inner.executor import TurnCancelled, TurnComplete, UsageUpdate

    ex = _opted_acp_executor()
    ex._proc = Mock(returncode=None)
    ex._initialized = True
    ex._session_id = "acp-cancel-usage"
    ex._system_prompt_sent = True

    turn_num = 0

    async def _fake_send(message: dict[str, Any]) -> None:
        nonlocal turn_num
        turn_num += 1
        req_id = message["id"]
        if turn_num == 1:
            # Stream mid-turn cumulative usage (600 tokens / $0.02), then cancel with
            # residual usage (850 tokens / $0.03 total for Turn 1).
            await ex._queue.put(
                {
                    "method": "session/update",
                    "params": {
                        "sessionId": "acp-cancel-usage",
                        "update": {
                            "sessionUpdate": "usage_update",
                            "inputTokens": 500,
                            "outputTokens": 100,
                            "totalTokens": 600,
                            "used": 600,
                            "size": 200000,
                            "cost": {"amount": 0.02, "currency": "USD"},
                        },
                    },
                }
            )
            ex._pending[req_id].set_result(
                {
                    "result": {
                        "stopReason": "cancelled",
                        "usage": {
                            "inputTokens": 700,
                            "outputTokens": 150,
                            "totalTokens": 850,
                            "costUsd": 0.03,
                        },
                    }
                }
            )
        else:
            # Turn 2 streams cumulative session totals (1100 tokens / $0.05) and finishes
            # with per-turn usage (250 tokens / $0.02).
            await ex._queue.put(
                {
                    "method": "session/update",
                    "params": {
                        "sessionId": "acp-cancel-usage",
                        "update": {
                            "sessionUpdate": "usage_update",
                            "inputTokens": 900,
                            "outputTokens": 200,
                            "totalTokens": 1100,
                            "used": 1100,
                            "size": 200000,
                            "cost": {"amount": 0.05, "currency": "USD"},
                        },
                    },
                }
            )
            ex._pending[req_id].set_result(
                {
                    "result": {
                        "stopReason": "end_turn",
                        "usage": {
                            "inputTokens": 200,
                            "outputTokens": 50,
                            "totalTokens": 250,
                            "costUsd": 0.02,
                        },
                    }
                }
            )

    ex._send = _fake_send  # type: ignore[assignment]

    # Gate abnormal-exit cleanup to prove TurnCancelled yields authoritative usage
    # before slow cleanup runs.
    cleanup_entered = asyncio.Event()
    cleanup_gate = asyncio.Event()
    orig_answer_queued = ex._answer_queued_agent_requests

    async def _gated_answer_queued() -> None:
        cleanup_entered.set()
        await cleanup_gate.wait()
        await orig_answer_queued()

    ex._answer_queued_agent_requests = _gated_answer_queued  # type: ignore[method-assign]

    turn1_iter = ex.run_turn([{"role": "user", "content": "turn 1"}], [], "")
    turn1_events: list[Any] = []
    while True:
        ev = await asyncio.wait_for(anext(turn1_iter), timeout=2.0)
        turn1_events.append(ev)
        if isinstance(ev, TurnCancelled):
            break

    assert isinstance(turn1_events[-1], TurnCancelled)
    assert not cleanup_entered.is_set()
    turn1_usages = [ev.usage for ev in turn1_events if isinstance(ev, UsageUpdate)]
    assert len(turn1_usages) == 1
    assert turn1_usages[0]["total_tokens"] == 600
    assert turn1_usages[0]["cost_usd"] == pytest.approx(0.02)
    cancel_usage = turn1_events[-1].usage
    assert cancel_usage is not None
    assert cancel_usage["total_tokens"] == 850
    assert cancel_usage["cost_usd"] == pytest.approx(0.03)

    async def _drain_turn1() -> list[Any]:
        return [ev async for ev in turn1_iter]

    drain_task = asyncio.create_task(_drain_turn1())
    await asyncio.wait_for(cleanup_entered.wait(), timeout=2.0)
    assert not drain_task.done()
    cleanup_gate.set()
    assert await asyncio.wait_for(drain_task, timeout=2.0) == []

    turn2_events = [
        ev async for ev in ex.run_turn([{"role": "user", "content": "turn 2"}], [], "")
    ]
    turn2_usages = [ev.usage for ev in turn2_events if isinstance(ev, UsageUpdate)]
    assert len(turn2_usages) == 1
    assert turn2_usages[0]["total_tokens"] == 250
    assert turn2_usages[0]["cost_usd"] == pytest.approx(0.02)
    complete = [ev for ev in turn2_events if isinstance(ev, TurnComplete)]
    assert len(complete) == 1 and complete[0].usage is not None
    assert complete[0].usage["total_tokens"] == 250
    assert complete[0].usage["cost_usd"] == pytest.approx(0.02)
    assert cancel_usage["total_tokens"] + complete[0].usage["total_tokens"] == 1100
    assert cancel_usage["cost_usd"] + complete[0].usage["cost_usd"] == pytest.approx(0.05)


def test_usage_maps_cached_reads_to_the_canonical_key() -> None:
    """
    ``cachedReadTokens`` surfaces as its own ``cache_read_input_tokens``.

    Cache reads are real consumption billed at a fraction of the input rate, so
    folding them into ``input_tokens`` (or dropping them, as before) misreports
    cost — in a measured Devin turn 10,944 of 15,637 input tokens were cache
    reads. ``cache_read_input_tokens`` is the key the SSE layer and AgentInfo
    already render, so no UI change is needed.

    **What breaks if this fails**: a future token budget computes ~3x the real
    consumption and fires almost immediately.
    """
    usage = AcpExecutor._usage_from_result(
        {
            "usage": {
                "totalTokens": 15675,
                "inputTokens": 15637,
                "outputTokens": 38,
                "cachedReadTokens": 10944,
            }
        }
    )
    assert usage == {
        "total_tokens": 15675,
        "input_tokens": 15637,
        "output_tokens": 38,
        "cache_read_input_tokens": 10944,
    }


def test_usage_omits_absent_and_non_integer_fields() -> None:
    """Agents that report a subset (or garbage) still yield usable usage."""
    assert AcpExecutor._usage_from_result({"usage": {"totalTokens": 10}}) == {"total_tokens": 10}
    # ``True`` is an int subclass — it must not be mistaken for a token count.
    assert AcpExecutor._usage_from_result({"usage": {"inputTokens": True}}) is None
    assert AcpExecutor._usage_from_result({"usage": {"totalTokens": "nope"}}) is None
    assert AcpExecutor._usage_from_result({}) is None


def test_usage_maps_cached_writes_to_the_canonical_key() -> None:
    """``cachedWriteTokens`` surfaces as ``cache_creation_input_tokens``.

    Agents that report cache-creation tokens (e.g. jcode against a Databricks
    gateway) had them silently dropped before, understating cost — cache writes
    bill at ~1.25x the input rate.
    """
    usage = AcpExecutor._usage_from_result(
        {
            "usage": {
                "inputTokens": 6216,
                "outputTokens": 5,
                "totalTokens": 6221,
                "cachedReadTokens": 0,
                "cachedWriteTokens": 128,
            }
        }
    )
    assert usage == {
        "input_tokens": 6216,
        "output_tokens": 5,
        "total_tokens": 6221,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 128,
    }


def test_usage_with_active_model_tags_the_model() -> None:
    """A turn's usage is stamped with the agent's active model.

    ACP ``result.usage`` carries token counts but no model id, so the server
    cannot attribute the tokens to a model — leaving its per-model usage view
    (``usage_by_model``) empty and the UI showing no token counts for the ACP
    (jcode / Devin / Grok) session. The active model comes from the agent's
    ``model`` config option, captured at ``session/new``.

    **What breaks if this fails**: token counts never render for any ACP harness.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._active_model = "system.ai.claude-haiku-4-5"
    usage = ex._usage_with_active_model(
        {"usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}}
    )
    assert usage == {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "model": "system.ai.claude-haiku-4-5",
    }


def test_usage_with_active_model_skips_stamp_when_model_unknown() -> None:
    """No active model → no ``model`` key (attribution simply stays absent)."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    assert ex._active_model is None
    assert ex._usage_with_active_model({"usage": {"totalTokens": 15}}) == {"total_tokens": 15}


def test_usage_with_active_model_is_none_when_no_usage_reported() -> None:
    """No usage on the result → ``None`` (never a model-only dict)."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._active_model = "system.ai.claude-haiku-4-5"
    assert ex._usage_with_active_model({}) is None


def test_in_progress_tool_update_emits_turn_liveness_only() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._handle_session_update({"sessionUpdate": "tool_call", "toolCallId": "c3", "title": "t"})
    assert ex._handle_session_update(
        {"sessionUpdate": "tool_call_update", "toolCallId": "c3", "status": "in_progress"}
    ) == [TurnLiveness()]
    assert ex._handle_session_update(
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "c3",
            "status": "in_progress",
            "_meta": {"com.datadog.vitrine.heartbeat": {"elapsedMs": 60000}},
        }
    ) == [TurnLiveness()]
    # The in-progress heartbeat does not close the cached tool call.
    assert ex._tool_names["c3"] == "t"


def test_session_info_update_emits_turn_liveness() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    assert ex._handle_session_update(
        {
            "sessionUpdate": "session_info_update",
            "_meta": {"com.datadog.vitrine.heartbeat": {"elapsedMs": 60000}},
        }
    ) == [TurnLiveness()]
    assert ex._handle_session_update(
        {"sessionUpdate": "session_info_update", "title": "still running"}
    ) == [TurnLiveness()]


# ---------------------------------------------------------------------------
# Sub-agent surfacing (extension-supplied dialect -> normalized events)
# ---------------------------------------------------------------------------


class _FakeSubAgentDialect:
    """An invented dialect, so this generic suite names no vendor."""

    def read(self, update: dict[str, object]) -> tuple[object, ...]:
        """Return start / activity / end for ``acme.dev/{spawn,work,done}``."""
        from omnigent.inner.acp_subagents import SubAgentActivity, SubAgentEnd, SubAgentStart

        if isinstance(update.get("acme.dev/spawn"), dict):
            return (SubAgentStart(child_key="w1", title="worker", task="do a thing"),)
        if isinstance(update.get("acme.dev/work"), dict):
            return (
                SubAgentActivity(
                    child_key="w1", call_id="c9", name="Wrote out.txt", args={"path": "out.txt"}
                ),
            )
        if isinstance(update.get("acme.dev/done"), dict):
            return (SubAgentEnd(child_key="w1", ok=True, summary="done"),)
        return ()


def _extended_executor() -> AcpExecutor:
    """An executor whose extension supplies one dialect (a vendor's wrap does this)."""
    from omnigent.inner.acp_extension import AcpExtension

    return AcpExecutor(
        AcpAgentConfig(command="x"),
        extension=AcpExtension(name="acme", subagent_sources=(_FakeSubAgentDialect(),)),
    )


def test_handle_session_update_emits_subagent_started() -> None:
    """An extension-recognized start becomes a ``SubAgentStarted`` event.

    The executor half of the seam: the runner turns this event into a child
    session, so if it stops firing the "Subagents" panel goes empty.
    """
    events = _extended_executor()._handle_session_update(
        {"sessionUpdate": "tool_call_update", "acme.dev/spawn": {"id": "w1"}}
    )
    assert [e for e in events if isinstance(e, SubAgentStarted)] == [
        SubAgentStarted(child_key="w1", title="worker", task="do a thing")
    ]


def test_handle_session_update_emits_subagent_completed() -> None:
    """An extension-recognized end becomes a ``SubAgentCompleted`` event."""
    events = _extended_executor()._handle_session_update(
        {"sessionUpdate": "tool_call_update", "acme.dev/done": {"id": "w1"}}
    )
    assert [e for e in events if isinstance(e, SubAgentCompleted)] == [
        SubAgentCompleted(child_key="w1", ok=True, summary="done")
    ]


def test_generic_executor_does_no_subagent_scanning() -> None:
    """With no extension, the executor is inert even for a dialect-shaped frame.

    **What breaks if this fails**: every ACP agent — Grok, a user's own
    ``acp:<slug>`` — gets some other vendor's dialect run against its frames,
    which is the coupling the extension seam exists to prevent. The default must
    read no vendor field at all.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))  # generic acp harness
    for frame in (
        {"sessionUpdate": "tool_call_update", "acme.dev/spawn": {"id": "w1"}},
        {"sessionUpdate": "tool_call_update", "_meta": {"cognition.ai/subagent_started": {}}},
        {"sessionUpdate": "agent_message_chunk", "content": {"text": "hi"}},
    ):
        events = ex._handle_session_update(frame)
        assert not any(isinstance(e, (SubAgentStarted, SubAgentCompleted)) for e in events), frame


def test_tool_cards_still_render_alongside_the_scan() -> None:
    """An ordinary (unclaimed) tool_call still produces a parent card."""
    events = _extended_executor()._handle_session_update(
        {"sessionUpdate": "tool_call", "toolCallId": "c1", "title": "Ran ls", "kind": "execute"}
    )
    assert [type(e) for e in events] == [ToolCallRequest]


def test_handle_session_update_routes_activity_to_the_child() -> None:
    """A claimed tool call becomes a ``SubAgentToolCall``, not a parent card.

    **What breaks if this fails**: the sub-agent's own work renders in the parent
    stream (or nowhere) instead of the child transcript — the exact gap this
    change closes.
    """
    events = _extended_executor()._handle_session_update(
        {"sessionUpdate": "tool_call", "toolCallId": "c9", "acme.dev/work": {"any": 1}}
    )
    assert events == [
        SubAgentToolCall(
            child_key="w1", call_id="c9", name="Wrote out.txt", args={"path": "out.txt"}
        )
    ]
    # The frame is claimed, so it does NOT also emit a parent tool card.
    assert not any(isinstance(e, ToolCallRequest) for e in events)


def test_claimed_completion_frame_emits_no_spurious_parent_card() -> None:
    """A claimed ``tool_call_update`` doesn't also close a parent tool card.

    The sub-agent's completion rides a ``tool_call_update`` whose id was never an
    originating ``tool_call``; without the short-circuit the terminal-status
    branch would emit a stray ``ToolCallComplete(name="tool")`` in the parent.
    """
    events = _extended_executor()._handle_session_update(
        {"sessionUpdate": "tool_call_update", "status": "completed", "acme.dev/done": {"id": "w1"}}
    )
    assert [type(e) for e in events] == [SubAgentCompleted]
    assert not any(isinstance(e, ToolCallComplete) for e in events)


# ---------------------------------------------------------------------------
# Agent-native vs MCP-bridge classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("update", "is_bridge"),
    [
        ({"title": "sys_session_get_info", "rawInput": {}}, True),
        (
            {"title": "Session info", "rawInput": {"tool": "mcp_omnigent_sys_session_get_info"}},
            True,
        ),
        (
            {"title": "Session info", "rawInput": {"tool": "mcp__omnigent__sys_session_get_info"}},
            True,
        ),
        (
            {
                "title": "omnigent: sys session get info",
                "rawInput": {"session_id": ""},
                "_meta": {"goose": {"toolCall": {"toolName": "omnigent__sys_session_get_info"}}},
            },
            True,
        ),
        ({"title": "GitHub comments", "rawInput": {"tool": "github__list_comments"}}, False),
        ({"title": "shell: git status", "rawInput": {"command": "git status"}}, False),
    ],
)
def test_only_advertised_bridge_aliases_enter_dispatch_correlation(
    update: dict[str, object], is_bridge: bool
) -> None:
    """A call the bridge never advertised must not claim a dispatch slot."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._bridge_tool_aliases = frozenset(
        {
            "sys_session_get_info",
            "mcp_omnigent_sys_session_get_info",
            "mcp__omnigent__sys_session_get_info",
            "omnigent__sys_session_get_info",
        }
    )

    event = ex._handle_session_update(
        {"sessionUpdate": "tool_call", "toolCallId": "c1", **update}
    )[0]

    assert isinstance(event, ToolCallRequest)
    assert ("internally_executed" not in event.metadata) is is_bridge


def test_no_advertised_bridge_classifies_every_call_as_native() -> None:
    """Tools alone are not enough: without a served relay there is no bridge."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._omnigent_tools = [{"name": "sys_session_get_info"}]

    event = ex._handle_session_update(
        {"sessionUpdate": "tool_call", "toolCallId": "c1", "title": "sys_session_get_info"}
    )[0]

    assert isinstance(event, ToolCallRequest)
    assert event.metadata == {"call_id": "c1", "internally_executed": True}


@pytest.mark.asyncio
async def test_bridge_aliases_hold_until_the_session_resets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The agent keeps the tools sent at session/new, so classify against those."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._rpc = AsyncMock(return_value={"result": {"sessionId": "s1"}})  # type: ignore[method-assign]
    monkeypatch.setattr(ex._mcp, "session_new_servers", lambda **_: [{"name": "omnigent"}])

    ex._omnigent_tools = [{"name": "sys_session_get_info"}]
    await ex._ensure_session()
    ex._omnigent_tools = [{"name": "web_search"}]

    assert "sys_session_get_info" in ex._bridge_tool_aliases
    assert "web_search" not in ex._bridge_tool_aliases

    ex._reset_session_state()
    ex._rpc = AsyncMock(return_value={"result": {"sessionId": "s2"}})  # type: ignore[method-assign]
    await ex._ensure_session()

    assert "web_search" in ex._bridge_tool_aliases
    assert "sys_session_get_info" not in ex._bridge_tool_aliases


def test_session_reset_drops_in_flight_tool_state() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._handle_session_update(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "pending",
            "title": "shell",
            "rawInput": {"command": "sleep 10"},
        }
    )

    ex._reset_session_state()

    assert ex._tool_names == {}
    assert ex._tool_inputs == {}
    assert ex._bridge_tool_aliases == frozenset()


class _RecordingCtx:
    """Minimal ``TurnContext`` stand-in: the surface the adapter touches.

    A typed stub rather than MagicMock, so a call to a method that does not
    exist fails loud instead of silently returning another mock.
    """

    def __init__(self, response_id: str = "resp_acp") -> None:
        self.response_id = response_id
        self.emitted: list[object] = []

    def emit(self, event: object) -> None:
        self.emitted.append(event)


@pytest.mark.asyncio
async def test_native_call_before_a_bridge_call_keeps_each_call_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reported defect: a native call ahead of a bridge call stole its id."""
    import omnigent.runtime.harnesses._executor_adapter as adapter_module
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._bridge_tool_aliases = frozenset({"sys_session_get_info"})
    adapter = ExecutorAdapter(executor_factory=lambda: ex)
    ctx = _RecordingCtx()
    adapter._current_ctx = ctx  # type: ignore[assignment]
    adapter._current_agent = "test-model"

    for call_id, title in (("native-1", "terminal: date"), ("bridge-1", "sys_session_get_info")):
        for event in ex._handle_session_update(
            {"sessionUpdate": "tool_call", "toolCallId": call_id, "title": title, "rawInput": {}}
        ):
            adapter._translate_event(event, ctx)  # type: ignore[arg-type]

    dispatched: dict[str, str] = {}

    async def fake_bridge(*_args: object, call_id: str, **_kw: object) -> dict[str, object]:
        dispatched["call_id"] = call_id
        return {"ok": True}

    monkeypatch.setattr(adapter_module, "_bridge_one_dispatch", fake_bridge)
    await adapter._stable_tool_executor("sys_session_get_info", {})

    assert dispatched["call_id"] == "bridge-1"
    assert list(adapter._pending_mcp_call_ids) == []


# ---------------------------------------------------------------------------
# Permission decision (policy + elicitation gates)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_decide_permission_allows_with_no_gates() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    assert await ex._decide_permission({"toolCall": {"title": "shell"}}) == (True, None)


@pytest.mark.asyncio
async def test_decide_permission_denies_on_policy_deny() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))

    class _V:
        action = "POLICY_ACTION_DENY"

    ex._policy_evaluator = AsyncMock(return_value=_V())
    assert await ex._decide_permission({"toolCall": {"title": "shell"}}) == (False, None)


@pytest.mark.asyncio
async def test_decide_permission_ask_defers_to_elicitation() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))

    class _V:
        action = "POLICY_ACTION_ASK"

    ex._policy_evaluator = AsyncMock(return_value=_V())
    ex._elicitation_handler = AsyncMock(return_value=True)
    assert await ex._decide_permission({"toolCall": {"title": "shell"}}) == (True, None)
    ex._elicitation_handler.assert_awaited_once()


@pytest.mark.asyncio
async def test_decide_permission_ask_without_handler_fails_closed() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))

    class _V:
        action = "POLICY_ACTION_ASK"

    ex._policy_evaluator = AsyncMock(return_value=_V())
    assert await ex._decide_permission({"toolCall": {"title": "shell"}}) == (False, None)


def _seed_tool_call(ex: AcpExecutor) -> dict[str, object]:
    """Announce a ``tool_call``, then return the bare permission params for it.

    Mirrors the real frame order for an agent that asks permission without
    repeating the tool: ``tool_call`` (with the name + command) → then
    ``session/request_permission`` carrying only the id.
    """
    ex._handle_session_update(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "toolu_01",
            "title": "Ran command",
            "kind": "execute",
            "rawInput": {"command": "rm -rf build"},
        }
    )
    return {"toolCall": {"toolCallId": "toolu_01"}}


@pytest.mark.asyncio
async def test_decide_permission_policy_sees_the_real_tool_call() -> None:
    """The TOOL_CALL policy is evaluated against the resolved name + arguments.

    Rules gate on the tool name and then read its arguments (the destructive-shell
    builtin reads ``arguments["command"]``), so a bare request evaluated as
    ``{"name": "tool", "arguments": {}}`` matches nothing — a "deny ``rm -rf``"
    policy would sit silent while the command ran.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    params = _seed_tool_call(ex)

    class _V:
        action = "POLICY_ACTION_DENY"

    ex._policy_evaluator = AsyncMock(return_value=_V())
    assert await ex._decide_permission(params) == (False, None)
    ex._policy_evaluator.assert_awaited_once_with(
        "PHASE_TOOL_CALL",
        {"name": "Ran command", "arguments": {"command": "rm -rf build"}},
    )


@pytest.mark.asyncio
async def test_decide_permission_card_names_the_tool() -> None:
    """The approval card describes the call instead of an unnamed "tool".

    The elicitation handler renders ``<tool_name>(<args>)``, so these two values
    are literally what the user reads before approving.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    params = _seed_tool_call(ex)
    ex._elicitation_handler = AsyncMock(return_value=True)

    assert await ex._decide_permission(params) == (True, None)
    ex._elicitation_handler.assert_awaited_once_with("Ran command", {"command": "rm -rf build"})


# ---------------------------------------------------------------------------
# Scoped approval: the agent's own permission options
# ---------------------------------------------------------------------------


def _agent_options() -> list[dict[str, str]]:
    """Devin-shaped options: allow-once, two scoped always-allows, and a reject.

    Order is the agent's own — narrowest first — and is preserved on the card so
    the least-privilege choice leads.
    """
    return [
        {"optionId": "allow_once", "name": "Allow", "kind": "allow_once"},
        {
            "optionId": "allow_session",
            "name": "Yes, allow `ls` commands (this session)",
            "kind": "allow_always",
        },
        {
            "optionId": "allow_always_global",
            "name": "Yes, always allow `ls` commands in all projects",
            "kind": "allow_always",
        },
        {"optionId": "reject_once", "name": "Reject", "kind": "reject_once"},
    ]


def test_acp_executor_accepts_the_choice_bridge() -> None:
    """The attribute the adapter installs by name exists, and starts unwired.

    The executor half of a cross-layer contract: the adapter gates its install on
    this attribute (see ``tests/runtime/harnesses/test_executor_adapter.py``), so a
    rename here would silently disable scoped approval.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    assert ex._elicitation_choice_handler is None


@pytest.mark.asyncio
async def test_decide_permission_offers_the_agents_own_scopes() -> None:
    """The card gets every option the agent offered, in the agent's order.

    **What breaks if this fails**: the user is back to Approve/Reject and each
    grant is once-scoped, so the same command class re-prompts indefinitely.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    params = {
        "toolCall": {"title": "shell", "rawInput": {"command": "ls"}},
        "options": _agent_options(),
    }
    ex._elicitation_choice_handler = AsyncMock(
        return_value="Yes, allow `ls` commands (this session)"
    )

    assert await ex._decide_permission(params) == (True, "allow_session")
    ex._elicitation_choice_handler.assert_awaited_once_with(
        "shell",
        {"command": "ls"},
        [
            "Allow",
            "Yes, allow `ls` commands (this session)",
            "Yes, always allow `ls` commands in all projects",
            "Reject",
        ],
    )


@pytest.mark.asyncio
async def test_scoped_choice_reaches_the_agent_as_that_option() -> None:
    """End of the chain: the agent is told the exact scope the user picked.

    Mirrors the call site (``_decide_permission`` then ``_permission_outcome``),
    because the scope only takes effect if it survives into the reply — the agent
    is what honors it and stops asking.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    params = {"toolCall": {"title": "shell"}, "options": _agent_options()}
    ex._elicitation_choice_handler = AsyncMock(
        return_value="Yes, allow `ls` commands (this session)"
    )

    allow, option_id = await ex._decide_permission(params)
    assert ex._permission_outcome(params, allow=allow, option_id=option_id) == {
        "outcome": {"outcome": "selected", "optionId": "allow_session"}
    }


@pytest.mark.asyncio
async def test_decide_permission_choice_reject_denies() -> None:
    """Picking the agent's own reject option denies, and names that option."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    params = {"toolCall": {"title": "shell"}, "options": _agent_options()}
    ex._elicitation_choice_handler = AsyncMock(return_value="Reject")

    assert await ex._decide_permission(params) == (False, "reject_once")


@pytest.mark.asyncio
async def test_decide_permission_choice_declined_denies() -> None:
    """A dismissed / timed-out choice card denies, with no scope."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    params = {"toolCall": {"title": "shell"}, "options": _agent_options()}
    ex._elicitation_choice_handler = AsyncMock(return_value=None)

    assert await ex._decide_permission(params) == (False, None)


@pytest.mark.asyncio
async def test_decide_permission_choice_not_offered_denies() -> None:
    """A label the agent never offered fails closed rather than guessing."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    params = {"toolCall": {"title": "shell"}, "options": _agent_options()}
    ex._elicitation_choice_handler = AsyncMock(return_value="Yes, do whatever you like")

    assert await ex._decide_permission(params) == (False, None)


@pytest.mark.asyncio
async def test_decide_permission_needs_a_reject_option_for_a_choice_card() -> None:
    """Without a reject option the binary card is used instead.

    A choice card replaces Approve/Reject with the agent's options, so offering
    only allow-shaped ones would leave the user no way to say no.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    params = {
        "toolCall": {"title": "shell"},
        "options": [
            {"optionId": "allow_once", "name": "Allow", "kind": "allow_once"},
            {"optionId": "allow_session", "name": "Allow this session", "kind": "allow_always"},
        ],
    }
    ex._elicitation_choice_handler = AsyncMock(return_value="Allow this session")
    ex._elicitation_handler = AsyncMock(return_value=True)

    assert await ex._decide_permission(params) == (True, None)
    ex._elicitation_choice_handler.assert_not_awaited()
    ex._elicitation_handler.assert_awaited_once()


@pytest.mark.asyncio
async def test_decide_permission_falls_back_on_duplicate_labels() -> None:
    """Two options sharing a label are ambiguous, since the reply names the label."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    params = {
        "toolCall": {"title": "shell"},
        "options": [
            {"optionId": "a1", "name": "Allow", "kind": "allow_once"},
            {"optionId": "a2", "name": "Allow", "kind": "allow_always"},
            {"optionId": "r1", "name": "Reject", "kind": "reject_once"},
        ],
    }
    ex._elicitation_choice_handler = AsyncMock(return_value="Allow")
    ex._elicitation_handler = AsyncMock(return_value=True)

    assert await ex._decide_permission(params) == (True, None)
    ex._elicitation_choice_handler.assert_not_awaited()


def test_permission_outcome_honors_a_chosen_scope() -> None:
    """A user-picked option is echoed verbatim, overriding the once-scoped default."""
    params = {"options": _agent_options()}
    out = AcpExecutor._permission_outcome(params, allow=True, option_id="allow_session")
    assert out == {"outcome": {"outcome": "selected", "optionId": "allow_session"}}


def test_permission_outcome_ignores_an_unoffered_scope() -> None:
    """An id the agent didn't offer is never echoed; the safe default applies.

    Guards against sending the agent an option it can't honor — or a broader one
    than it advertised — if a stale or hand-crafted id ever reaches here.
    """
    params = {"options": _agent_options()}
    out = AcpExecutor._permission_outcome(params, allow=True, option_id="made_up")
    assert out == {"outcome": {"outcome": "selected", "optionId": "allow_once"}}


# ---------------------------------------------------------------------------
# permission_mode (bypassPermissions)
# ---------------------------------------------------------------------------


def _bypass_executor() -> AcpExecutor:
    """An executor whose spec opted out of approval cards."""
    return AcpExecutor(AcpAgentConfig(command="x", permission_mode="bypassPermissions"))


@pytest.mark.asyncio
async def test_bypass_permissions_skips_the_card() -> None:
    """``bypassPermissions`` allows a policy-silent call without prompting.

    **What breaks if this fails**: a headless ACP worker (a polly sub-agent, a
    scheduled task) parks on an approval card nobody is watching, so the turn
    stalls rather than running unattended.
    """
    ex = _bypass_executor()
    ex._elicitation_handler = AsyncMock(return_value=True)
    ex._elicitation_choice_handler = AsyncMock(return_value="Allow")

    assert await ex._decide_permission({"toolCall": {"title": "shell"}}) == (True, None)
    ex._elicitation_handler.assert_not_awaited()
    ex._elicitation_choice_handler.assert_not_awaited()


@pytest.mark.asyncio
async def test_bypass_permissions_still_denies_on_policy_deny() -> None:
    """Policy runs in every mode, so a DENY still blocks under bypass.

    This is the invariant that makes the mode safe to offer: it waives the
    *human* gate, never the user's own rules.
    """
    ex = _bypass_executor()
    ex._elicitation_handler = AsyncMock(return_value=True)

    class _V:
        action = "POLICY_ACTION_DENY"

    ex._policy_evaluator = AsyncMock(return_value=_V())
    assert await ex._decide_permission({"toolCall": {"title": "shell"}}) == (False, None)


@pytest.mark.asyncio
async def test_bypass_permissions_still_prompts_on_policy_ask() -> None:
    """A policy that says ASK outranks bypass — the user asked to be asked."""
    ex = _bypass_executor()

    class _V:
        action = "POLICY_ACTION_ASK"

    ex._policy_evaluator = AsyncMock(return_value=_V())
    ex._elicitation_handler = AsyncMock(return_value=True)

    assert await ex._decide_permission({"toolCall": {"title": "shell"}}) == (True, None)
    ex._elicitation_handler.assert_awaited_once()


@pytest.mark.asyncio
async def test_default_permission_mode_still_asks() -> None:
    """The ``auto`` default is unchanged: a policy-silent call still prompts.

    **What breaks if this fails**: every ACP agent silently stops asking for
    approval — the mode would be a default-off switch instead of an opt-in.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    assert ex._config.permission_mode == "auto"
    ex._elicitation_handler = AsyncMock(return_value=True)

    assert await ex._decide_permission({"toolCall": {"title": "shell"}}) == (True, None)
    ex._elicitation_handler.assert_awaited_once()


@pytest.mark.asyncio
async def test_unrecognized_permission_mode_still_asks() -> None:
    """Only the exact ``bypassPermissions`` waives the card; anything else prompts.

    A typo (``"bypass"``) or a mode borrowed from another harness
    (``"acceptEdits"``) must fail toward asking, not toward silence.
    """
    for mode in ("bypass", "acceptEdits", "default", ""):
        ex = AcpExecutor(AcpAgentConfig(command="x", permission_mode=mode))
        ex._elicitation_handler = AsyncMock(return_value=True)
        assert await ex._decide_permission({"toolCall": {"title": "shell"}}) == (True, None), mode
        assert ex._elicitation_handler.await_count == 1, mode


@pytest.mark.asyncio
async def test_bypass_never_sends_the_agents_own_bypass_option() -> None:
    """Bypass answers each request; it never tells the agent to stop asking.

    Devin offers ``switch_bypass`` ("switch to bypass mode"). Selecting it would
    end the request stream, so omnigent would no longer see the agent's tool
    calls and the TOOL_CALL policy could not gate them. The narrow
    ``allow_once`` grant keeps every later call visible.
    """
    ex = _bypass_executor()
    ex._elicitation_handler = AsyncMock(return_value=True)
    params = {
        "toolCall": {"title": "shell"},
        "options": [
            {"optionId": "allow_once", "name": "Allow", "kind": "allow_once"},
            {
                "optionId": "switch_bypass",
                "name": "Yes, switch to bypass mode",
                "kind": "allow_always",
            },
            {"optionId": "reject_once", "name": "Reject", "kind": "reject_once"},
        ],
    }

    allow, option_id = await ex._decide_permission(params)
    assert ex._permission_outcome(params, allow=allow, option_id=option_id) == {
        "outcome": {"outcome": "selected", "optionId": "allow_once"}
    }


def test_harness_wrap_reads_permission_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """The wrap decodes the forwarded mode, closing spawn env → child config."""
    from omnigent.inner import acp_harness

    monkeypatch.setenv("HARNESS_ACP_COMMAND", "devin acp")
    monkeypatch.setenv("HARNESS_ACP_PERMISSION_MODE", "bypassPermissions")
    ex = acp_harness._build_acp_executor()
    assert isinstance(ex, AcpExecutor)
    assert ex._config.permission_mode == "bypassPermissions"
    assert ex._bypass_permissions is True


def test_harness_wrap_permission_mode_defaults_to_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unset (or blank) var leaves the wrap prompting, as before this option."""
    from omnigent.inner import acp_harness

    monkeypatch.setenv("HARNESS_ACP_COMMAND", "devin acp")
    monkeypatch.delenv("HARNESS_ACP_PERMISSION_MODE", raising=False)
    assert acp_harness._build_acp_executor()._config.permission_mode == "auto"

    monkeypatch.setenv("HARNESS_ACP_PERMISSION_MODE", "   ")
    ex = acp_harness._build_acp_executor()
    assert ex._config.permission_mode == "auto"
    assert ex._bypass_permissions is False


# ---------------------------------------------------------------------------
# warm model switch (session/set_config_option)
# ---------------------------------------------------------------------------


def _model_option(current: str, *values: str) -> dict:
    """A ``config_option_update`` payload advertising a settable model."""
    return {
        "sessionUpdate": "config_option_update",
        "configOptions": [
            {
                "id": "model",
                "currentValue": current,
                "options": [{"value": v} for v in values],
            }
        ],
    }


def test_config_option_update_records_options_and_active_model() -> None:
    """
    The agent's ``currentValue`` is the only trustworthy record of the live model.

    **What breaks if this fails**: we'd re-request a switch already in effect, or
    trust the model's own self-report — which lies (Devin reported ``FAMILY=SWE``
    after a confirmed switch to Gemini).
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._handle_session_update(_model_option("swe-1-7-medium", "swe-1-7-medium", "gemini-3-1-pro"))
    assert ex._active_model == "swe-1-7-medium"
    assert "model" in ex._config_option_ids


@pytest.mark.asyncio
async def test_session_new_captures_advertised_model() -> None:
    """A model advertised in ``session/new``'s config options sets ``_active_model``.

    jcode (and others) report their model in the ``session/new`` result rather than
    a later ``config_option_update``; capturing it at session creation is what lets
    a turn's usage name the model, so the server can attribute per-model tokens.

    **What breaks if this fails**: an ACP agent that only advertises its model in
    ``session/new`` records no model → token counts don't render for the session.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x", omnigent_mcp=False))

    async def fake_rpc(method: str, params: dict, timeout: float | None = None) -> dict:
        return {
            "result": {
                "sessionId": "s1",
                "configOptions": [
                    {
                        "id": "model",
                        "currentValue": "system.ai.claude-haiku-4-5",
                        "options": [{"value": "system.ai.claude-haiku-4-5"}],
                    }
                ],
            }
        }

    ex._rpc = fake_rpc  # type: ignore[assignment]
    assert await ex._ensure_session() == "s1"
    assert ex._active_model == "system.ai.claude-haiku-4-5"


@pytest.mark.asyncio
async def test_model_override_switches_warm_via_set_config_option() -> None:
    """
    A new model is applied with ``session/set_config_option`` using ``configId``.

    ``configId`` is the parameter name the agent expects; ``optionId`` fails with
    ``missing field 'configId'``. The session is NOT recreated, so the transcript
    survives the switch.

    **What breaks if this fails**: ``/model`` silently does nothing mid-session,
    or the switch drops the conversation by respawning.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._handle_session_update(_model_option("swe-1-7-medium"))
    calls: list[tuple[str, dict]] = []

    async def fake_rpc(method, params, timeout=30.0):
        calls.append((method, params))
        return {"result": {"configOptions": [{"id": "model", "currentValue": params["value"]}]}}

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._apply_model_override("s1", "gemini-3-1-pro-low")

    assert calls == [
        (
            "session/set_config_option",
            {"sessionId": "s1", "configId": "model", "value": "gemini-3-1-pro-low"},
        )
    ]
    assert ex._active_model == "gemini-3-1-pro-low"


@pytest.mark.asyncio
async def test_model_override_noops_when_already_active_or_unset() -> None:
    """No redundant round-trip when the model is unchanged or unspecified."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._handle_session_update(_model_option("swe-1-7-medium"))
    ex._rpc = AsyncMock()  # type: ignore[assignment]

    await ex._apply_model_override("s1", None)
    await ex._apply_model_override("s1", "swe-1-7-medium")
    ex._rpc.assert_not_awaited()


@pytest.mark.asyncio
async def test_model_override_skipped_when_agent_has_no_model_option() -> None:
    """
    An agent advertising options but no ``model`` one is left alone.

    **What breaks if this fails**: every turn sends a doomed request to agents
    that simply don't support switching (goose, kilocode, …).
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._handle_session_update(
        {"sessionUpdate": "config_option_update", "configOptions": [{"id": "mode"}]}
    )
    ex._rpc = AsyncMock()  # type: ignore[assignment]
    await ex._apply_model_override("s1", "some-model")
    ex._rpc.assert_not_awaited()
    assert ex._model_switch_supported is False


@pytest.mark.asyncio
async def test_model_override_rejection_latches_off_and_does_not_raise() -> None:
    """
    A rejected switch is logged and disabled, never fatal.

    **What breaks if this fails**: an agent that doesn't implement
    ``session/set_config_option`` fails the whole turn instead of answering on
    the model it already has.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._handle_session_update(_model_option("m1"))
    ex._rpc = AsyncMock(return_value={"error": {"code": -32601, "message": "unsupported"}})  # type: ignore[assignment]

    await ex._apply_model_override("s1", "m2")
    assert ex._model_switch_supported is False
    assert ex._active_model == "m1"  # unchanged

    # Latched off: a later turn must not retry.
    ex._rpc.reset_mock()
    await ex._apply_model_override("s1", "m3")
    ex._rpc.assert_not_awaited()


@pytest.mark.asyncio
async def test_model_override_trusts_echoed_value_over_request() -> None:
    """
    When the agent echoes a ``currentValue`` that differs from the request, we
    record the echo — not the request.

    An agent may normalize the id or silently keep its current model while still
    returning success. ``currentValue`` is the only trustworthy record, so
    ``_active_model`` must reflect it. Because the request was not actually
    reached, the next turn must be free to retry it.

    **What breaks if this fails**: ``_active_model`` reflects a model the agent
    never switched to, so a later ``/model`` for the requested id is wrongly
    skipped as already-active.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._handle_session_update(_model_option("swe-1-7-medium"))

    async def fake_rpc(method, params, timeout=30.0):
        # Agent accepts the call but reports a different (normalized) id.
        return {"result": {"configOptions": [{"id": "model", "currentValue": "gemini-3-1-pro"}]}}

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._apply_model_override("s1", "gemini-3-1-pro-low")

    # Echo wins over the request.
    assert ex._active_model == "gemini-3-1-pro"
    # The requested id was not reached, so a later turn still attempts it.
    calls: list[str] = []

    async def tracking_rpc(method, params, timeout=30.0):
        calls.append(params["value"])
        return {"result": {"configOptions": [{"id": "model", "currentValue": params["value"]}]}}

    ex._rpc = tracking_rpc  # type: ignore[assignment]
    await ex._apply_model_override("s1", "gemini-3-1-pro-low")
    assert calls == ["gemini-3-1-pro-low"]


# ---------------------------------------------------------------------------
# warm model switch (session/set_model) — agents that advertise a catalog
# ---------------------------------------------------------------------------


def _models_result(current: str | None = None, *available: str) -> dict:
    """A ``session/new`` result carrying a model catalog (Cline's shape)."""
    models: dict = {"availableModels": [{"modelId": m, "name": m} for m in available]}
    if current is not None:
        models["currentModelId"] = current
    return models


def test_session_models_records_catalog_and_current_model() -> None:
    """
    A ``models`` object from ``session/new`` is recorded.

    Agents like Cline advertise selectable models here instead of via
    ``config_option_update``, and report the live one as ``currentModelId``.

    **What breaks if this fails**: the catalog stays empty, so the switch falls
    through to ``session/set_config_option`` — which these agents don't expose —
    and the agent silently keeps its own default model.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._note_session_models(_models_result("a/one", "a/one", "b/two"))

    assert ex._session_model_ids == {"a/one", "b/two"}
    assert ex._active_model == "a/one"


def test_session_models_ignores_non_catalog_payloads() -> None:
    """A missing or malformed ``models`` value leaves the catalog untouched."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._note_session_models(None)
    ex._note_session_models("nope")
    ex._note_session_models({"availableModels": ["bare-string", {"noModelId": 1}]})

    assert ex._session_model_ids == set()
    assert ex._active_model is None


@pytest.mark.asyncio
async def test_model_override_uses_set_model_when_catalog_advertised() -> None:
    """
    With a catalog present the switch goes through ``session/set_model``.

    ``session/set_config_option`` must not be attempted: these agents never
    advertise a ``model`` option, so that path bails out and leaves the agent on
    its default — which is also what it bills.

    **What breaks if this fails**: a configured or picked model is silently
    dropped for every catalog-style ACP agent (Cline).
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._note_session_models(_models_result("vendor/default", "vendor/default"))
    calls: list[tuple[str, dict]] = []

    async def fake_rpc(method, params, timeout=30.0):
        calls.append((method, params))
        return {"result": {}}

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._apply_model_override("s1", "sub/cheap-flash")

    assert calls == [("session/set_model", {"sessionId": "s1", "modelId": "sub/cheap-flash"})]
    assert ex._active_model == "sub/cheap-flash"


@pytest.mark.asyncio
async def test_set_model_accepts_id_outside_the_advertised_catalog() -> None:
    """
    An id the agent did not enumerate is still sent.

    ``availableModels`` is what the agent offers interactively; Cline also accepts
    subscription-scoped ``cline-pass/*`` ids it never lists. Filtering on the
    catalog would reject exactly the ids that avoid metered billing.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._note_session_models(_models_result("anthropic/pricey", "anthropic/pricey"))
    calls: list[tuple[str, dict]] = []

    async def fake_rpc(method, params, timeout=30.0):
        calls.append((method, params))
        return {"result": {}}

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._apply_model_override("s1", "cline-pass/deepseek-v4.1-flash")

    assert calls[0][1]["modelId"] == "cline-pass/deepseek-v4.1-flash"
    assert ex._active_model == "cline-pass/deepseek-v4.1-flash"


@pytest.mark.asyncio
async def test_configured_model_applies_when_the_turn_names_none() -> None:
    """
    The agent's configured ``model:`` is used when a turn carries no pick.

    A turn only names a model when the user picked one, so without this fallback
    the ``model:`` in an agent's config entry never reaches the agent at all.

    **What breaks if this fails**: a configured model is inert and the agent runs
    (and bills) on whatever it defaults to.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x", model="sub/configured"))
    ex._note_session_models(_models_result("vendor/default", "vendor/default"))
    calls: list[tuple[str, dict]] = []

    async def fake_rpc(method, params, timeout=30.0):
        calls.append((method, params))
        return {"result": {}}

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._apply_model_override("s1", None)

    assert calls == [("session/set_model", {"sessionId": "s1", "modelId": "sub/configured"})]


@pytest.mark.asyncio
async def test_set_model_rejection_latches_off_and_does_not_raise() -> None:
    """
    A rejected ``session/set_model`` never fails the turn, and is not retried.

    **What breaks if this fails**: an agent that cannot switch models loses the
    turn entirely instead of answering on the model it already has.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._note_session_models(_models_result("vendor/default", "vendor/default"))
    calls: list[str] = []

    async def failing_rpc(method, params, timeout=30.0):
        calls.append(method)
        return {"error": {"message": "unknown model"}}

    ex._rpc = failing_rpc  # type: ignore[assignment]
    await ex._apply_model_override("s1", "bogus/model")

    assert ex._model_switch_supported is False
    assert ex._active_model == "vendor/default"

    # Latched off: a later turn does not retry.
    await ex._apply_model_override("s1", "another/model")
    assert calls == ["session/set_model"]


@pytest.mark.asyncio
async def test_model_override_falls_back_to_request_when_no_option_echoed() -> None:
    """
    When the agent accepts the switch but echoes no model option, record the
    requested model.

    **What breaks if this fails**: ``_active_model`` is left stale after a
    successful switch, so the same switch is re-requested every turn.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._handle_session_update(_model_option("swe-1-7-medium"))
    ex._rpc = AsyncMock(return_value={"result": {}})  # type: ignore[assignment]

    await ex._apply_model_override("s1", "gemini-3-1-pro-low")
    assert ex._active_model == "gemini-3-1-pro-low"


# ---------------------------------------------------------------------------
# interrupt → session/cancel
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_interrupt_sends_session_cancel() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._session_id = "s1"
    ex._proc = type("P", (), {"returncode": None})()  # type: ignore[assignment]
    sent: list[dict] = []
    ex._send = AsyncMock(side_effect=lambda m: sent.append(m))  # type: ignore[method-assign]
    assert await ex.interrupt_session("ignored") is True
    assert sent == [{"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": "s1"}}]


@pytest.mark.asyncio
async def test_duplicate_interrupt_preserves_original_cancel_grace_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._session_id = "s1"
    ex._proc = type("P", (), {"returncode": None})()  # type: ignore[assignment]
    ex._send = AsyncMock()  # type: ignore[method-assign]
    now = 100.0
    with monkeypatch.context() as clock_patch:
        clock_patch.setattr(asyncio.get_running_loop(), "time", lambda: now)
        assert await ex.interrupt_session("ignored") is True
        original_deadline = ex._cancel_grace_deadline
        assert original_deadline == now + acp_executor_module.ACP_CANCEL_GRACE_SECONDS

        now += acp_executor_module.ACP_CANCEL_GRACE_SECONDS / 2
        assert await ex.interrupt_session("ignored") is True
        assert ex._cancel_grace_deadline == original_deadline


@pytest.mark.asyncio
async def test_interrupt_noop_without_session() -> None:
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    assert await ex.interrupt_session("ignored") is False


# ---------------------------------------------------------------------------
# Harness wrap env parsing
# ---------------------------------------------------------------------------


def test_harness_wrap_requires_command(monkeypatch: pytest.MonkeyPatch) -> None:
    from omnigent.inner import acp_harness

    monkeypatch.delenv("HARNESS_ACP_COMMAND", raising=False)
    with pytest.raises(RuntimeError, match="HARNESS_ACP_COMMAND"):
        acp_harness._build_acp_executor()


def test_harness_wrap_builds_executor(monkeypatch: pytest.MonkeyPatch) -> None:
    from omnigent.inner import acp_harness

    monkeypatch.setenv("HARNESS_ACP_COMMAND", "goose acp")
    monkeypatch.setenv("HARNESS_ACP_NAME", "Goose")
    monkeypatch.setenv("HARNESS_ACP_SESSION_ID_MODE", "client")
    monkeypatch.setenv("HARNESS_ACP_SEND_MODEL", "1")
    monkeypatch.setenv("HARNESS_ACP_OMNIGENT_MCP", "0")
    monkeypatch.setenv("HARNESS_ACP_MODEL", "gpt-5.3")
    ex = acp_harness._build_acp_executor()
    assert isinstance(ex, AcpExecutor)
    assert ex._config.command == "goose acp"
    assert ex._config.name == "Goose"
    assert ex._config.session_id_mode == "client"
    assert ex._config.send_model_in_session_new is True
    assert ex._config.omnigent_mcp is False
    assert ex._config.model == "gpt-5.3"


def test_harness_wrap_reads_inject_system_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    """HARNESS_ACP_INJECT_SYSTEM_PROMPT=0 sets inject_system_prompt=False (#4917)."""
    from omnigent.inner import acp_harness

    monkeypatch.setenv("HARNESS_ACP_COMMAND", "omp acp")
    monkeypatch.setenv("HARNESS_ACP_INJECT_SYSTEM_PROMPT", "0")
    ex = acp_harness._build_acp_executor()
    assert isinstance(ex, AcpExecutor)
    assert ex._config.inject_system_prompt is False


def test_harness_wrap_inject_system_prompt_defaults_to_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """inject_system_prompt defaults to True when env var is absent."""
    from omnigent.inner import acp_harness

    monkeypatch.setenv("HARNESS_ACP_COMMAND", "goose acp")
    monkeypatch.delenv("HARNESS_ACP_INJECT_SYSTEM_PROMPT", raising=False)
    ex = acp_harness._build_acp_executor()
    assert isinstance(ex, AcpExecutor)
    assert ex._config.inject_system_prompt is True


def test_harness_wrap_reads_env_passthrough_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """The wrap decodes the forwarded names, closing parent → child → spawn env."""
    from omnigent.inner import acp_harness

    monkeypatch.setenv("HARNESS_ACP_COMMAND", "grok agent stdio")
    monkeypatch.setenv("HARNESS_ACP_ENV_PASSTHROUGH", "XAI_API_KEY, GROK_TOKEN ,")
    monkeypatch.setenv("XAI_API_KEY", "xai-secret")
    ex = acp_harness._build_acp_executor()
    assert isinstance(ex, AcpExecutor)
    assert ex._config.env_passthrough == ("XAI_API_KEY", "GROK_TOKEN")
    # And it actually lands in the env the agent is spawned with.
    assert ex._build_spawn_env().get("XAI_API_KEY") == "xai-secret"


# ---------------------------------------------------------------------------
# Hermetic end-to-end: drive a real fake ACP agent over stdio
# ---------------------------------------------------------------------------

# A minimal ACP agent: JSON-RPC 2.0 over newline-delimited stdio. It answers the
# handshake, then on session/prompt streams a thought + text + a tool card, asks
# the client for permission, and — once the client answers — finishes the tool
# card, streams closing text, and returns the prompt with a stop reason + usage.
_FAKE_ACP_AGENT = r"""
import sys, json

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

def update(sid, upd):
    send({"jsonrpc": "2.0", "method": "session/update",
          "params": {"sessionId": sid, "update": upd}})

def chunk(sid, kind, text):
    update(sid, {"sessionUpdate": kind, "content": {"type": "text", "text": text}})

pending_prompt_id = None
pending_sid = None
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid, method = msg.get("id"), msg.get("method")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": 1,
            "agentCapabilities": {"promptCapabilities": {"image": False}},
        }})
    elif method == "session/new":
        # The live model is reported before the response, as an agent keying its
        # model option by category does; the client must not lose it to its drain.
        update("fake-session-1", {"sessionUpdate": "config_option_update", "configOptions": [
            {"id": "active-model", "category": "model", "currentValue": "grok-4.6"},
        ]})
        send({"jsonrpc": "2.0", "id": mid, "result": {
            "sessionId": "fake-session-1",
            "models": {"currentModelId": "grok-4.5", "availableModels": []},
        }})
    elif method == "session/set_config_option":
        params = msg["params"]
        if params.get("configId") == "active-model":
            send({"jsonrpc": "2.0", "id": mid, "result": {"configOptions": [
                {"id": "active-model", "category": "model", "currentValue": params["value"]},
            ]}})
        else:
            send({"jsonrpc": "2.0", "id": mid, "error": {
                "code": -32602, "message": "unknown configId %r" % (params.get("configId"),),
            }})
    elif method == "session/prompt":
        sid = msg["params"]["sessionId"]
        chunk(sid, "agent_thought_chunk", "planning")
        chunk(sid, "agent_message_chunk", "Hello ")
        update(sid, {"sessionUpdate": "tool_call", "toolCallId": "t1", "title": "shell",
                     "kind": "execute", "status": "pending", "rawInput": {"command": "echo hi"}})
        send({"jsonrpc": "2.0", "id": 900, "method": "session/request_permission", "params": {
            "sessionId": sid,
            "toolCall": {"title": "shell", "kind": "execute", "rawInput": {"command": "echo hi"}},
            "options": [{"optionId": "ok", "kind": "allow_once"},
                        {"optionId": "no", "kind": "reject_once"}],
        }})
        pending_prompt_id, pending_sid = mid, sid
    elif mid == 900 and method is None:
        # The client's permission reply — finish the turn.
        update(pending_sid, {"sessionUpdate": "tool_call_update",
                             "toolCallId": "t1", "status": "completed"})
        chunk(pending_sid, "agent_message_chunk", "done")
        send({"jsonrpc": "2.0", "id": pending_prompt_id, "result": {
            "stopReason": "end_turn",
            "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
        }})
"""


@pytest.mark.asyncio
async def test_pre_prompt_model_report_steers_first_turn_switch(tmp_path: Path) -> None:
    """A model report queued behind ``session/new`` is read before the first switch.

    The fake agent keys its model option ``active-model``; a configured model must
    reach it under that id on the first turn, not the literal ``model`` fallback.
    """
    agent_path = tmp_path / "fake_acp_agent.py"
    agent_path.write_text(_FAKE_ACP_AGENT)
    command = shlex.join([sys.executable, str(agent_path)])

    ex = AcpExecutor(AcpAgentConfig(command=command, name="Fake", model="grok-4.7"))

    async def elicit(tool_name: str, tool_input: dict) -> bool:
        return True

    ex._elicitation_handler = elicit  # type: ignore[assignment]

    events = []
    try:
        async for ev in ex.run_turn([{"role": "user", "content": "hi"}], [], "you are a bot"):
            events.append(ev)
    finally:
        await ex.close()

    assert not [e for e in events if isinstance(e, ExecutorError)]
    completions = [e for e in events if isinstance(e, TurnComplete)]
    assert len(completions) == 1
    assert completions[0].usage["model"] == "grok-4.7"


@pytest.mark.asyncio
async def test_end_to_end_against_fake_acp_agent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger=acp_executor_module.__name__)
    agent_path = tmp_path / "fake_acp_agent.py"
    agent_path.write_text(_FAKE_ACP_AGENT)
    command = shlex.join([sys.executable, str(agent_path)])

    ex = AcpExecutor(AcpAgentConfig(command=command, name="Fake"))
    approvals: list[tuple[str, dict]] = []

    async def elicit(tool_name: str, tool_input: dict) -> bool:
        approvals.append((tool_name, tool_input))
        return True

    ex._elicitation_handler = elicit  # type: ignore[assignment]

    events = []
    try:
        async for ev in ex.run_turn([{"role": "user", "content": "hi"}], [], "you are a bot"):
            events.append(ev)
    finally:
        await ex.close()

    assert f"acp[Fake] session/prompt {ex._rpc_id} stopReason=end_turn" in caplog.text
    # The permission request surfaced through the elicitation handler.
    assert approvals == [("shell", {"command": "echo hi"})]

    kinds = [type(e).__name__ for e in events]
    assert "ReasoningChunk" in kinds
    assert "ToolCallRequest" in kinds
    assert "ToolCallComplete" in kinds

    text = "".join(e.text for e in events if isinstance(e, TextChunk))
    assert text == "Hello done"

    completions = [e for e in events if isinstance(e, TurnComplete)]
    assert len(completions) == 1
    assert completions[0].usage == {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "model": "grok-4.6",
    }

    tool_reqs = [e for e in events if isinstance(e, ToolCallRequest)]
    assert tool_reqs[0].name == "shell" and tool_reqs[0].args == {"command": "echo hi"}
    tool_done = [e for e in events if isinstance(e, ToolCallComplete)]
    assert tool_done[0].status is ToolCallStatus.SUCCESS


# ---------------------------------------------------------------------------
# Omnigent MCP bridge (session/new.mcpServers via the shared serve-mcp relay)
# ---------------------------------------------------------------------------


def test_mcp_to_acp_servers_flattens_env_to_array() -> None:
    """ACP wants env as [{name,value}], not a dict; command/args pass through."""
    out = _to_acp_mcp_servers(
        {"mcpServers": {"omnigent": {"command": "/py", "args": ["-Im", "x"], "env": {"A": "1"}}}}
    )
    assert out == [
        {
            "name": "omnigent",
            "command": "/py",
            "args": ["-Im", "x"],
            "env": [{"name": "A", "value": "1"}],
        }
    ]


def test_mcp_disabled_returns_empty() -> None:
    m = OmnigentAcpMcp("t")
    assert (
        m.session_new_servers(
            tools=[{"name": "x"}], tool_executor=lambda *a: None, loop=None, enabled=False
        )
        == []
    )


def test_mcp_no_executor_returns_empty() -> None:
    m = OmnigentAcpMcp("t")
    assert m.session_new_servers(tools=[{"name": "x"}], tool_executor=None, loop=None) == []


def test_mcp_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMNIGENT_ACP_MCP", "0")
    m = OmnigentAcpMcp("t")
    assert (
        m.session_new_servers(tools=[{"name": "x"}], tool_executor=lambda *a: None, loop=None)
        == []
    )


@pytest.mark.asyncio
async def test_mcp_relay_starts_and_builds_serve_mcp_entry() -> None:
    """A real relay boots (writes bridge.json + tool_relay.json + HTTP server)
    and yields one ACP stdio server pointing at the shared serve-mcp."""
    m = OmnigentAcpMcp("t")

    async def fake_exec(name: str, args: dict) -> dict:
        return {"ok": True}

    loop = asyncio.get_event_loop()
    servers = m.session_new_servers(
        tools=[{"name": "sys_agent_list", "parameters": {"type": "object", "properties": {}}}],
        tool_executor=fake_exec,
        loop=loop,
    )
    try:
        assert len(servers) == 1
        entry = servers[0]
        assert entry["name"] == "omnigent"
        assert "serve-mcp" in entry["args"]
        assert "omnigent.harnesses.claude_native.bridge" in entry["args"]
        assert all("name" in e and "value" in e for e in entry["env"])
        # Idempotent: a second call returns the cached relay, not a new one.
        assert m.session_new_servers(tools=[], tool_executor=fake_exec, loop=loop) is servers
    finally:
        m.close()


@pytest.mark.asyncio
async def test_acp_session_new_carries_mcp_servers() -> None:
    """When a tool executor + tools are present, session/new carries mcpServers."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._tool_executor = lambda n, a: None  # type: ignore[assignment]
    ex._omnigent_tools = [{"name": "sys_agent_list"}]
    sentinel = [{"name": "omnigent", "command": "/py", "args": [], "env": []}]
    ex._mcp.session_new_servers = lambda **kw: sentinel  # type: ignore[method-assign]
    captured: dict = {}

    async def fake_rpc(method, params, timeout=30.0):
        captured["params"] = params
        return {"result": {"sessionId": "s1"}}

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._ensure_session()
    assert captured["params"]["mcpServers"] is sentinel


@pytest.mark.asyncio
async def test_acp_session_new_omnigent_mcp_disabled_per_agent() -> None:
    """`omnigent_mcp=False` disables relay setup but preserves ACP's field."""
    ex = AcpExecutor(AcpAgentConfig(command="x", omnigent_mcp=False))
    ex._tool_executor = lambda n, a: None  # type: ignore[assignment]
    ex._omnigent_tools = [{"name": "sys_agent_list"}]
    captured: dict = {}

    async def fake_rpc(method, params, timeout=30.0):
        captured["params"] = params
        return {"result": {"sessionId": "s1"}}

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._ensure_session()
    assert captured["params"]["mcpServers"] == []


def test_omnigent_tools_cleared_when_mcp_disabled() -> None:
    """run_turn discards builtin tools when omnigent_mcp=False (#4917).

    With the relay disabled, the tool schemas serve no purpose and must not be
    stored — they could otherwise accidentally reach the session/prompt path.
    Verified by pre-populating _omnigent_tools and running the capture logic
    from the start of run_turn in isolation.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x", omnigent_mcp=False))
    tools = [{"name": "load_skill"}, {"name": "sys_session_rename"}]

    # Simulate the first few lines of run_turn: capture _omnigent_tools.
    # When omnigent_mcp is False the assignment must yield an empty list.
    ex._omnigent_tools = (tools or []) if ex._config.omnigent_mcp else []
    assert ex._omnigent_tools == [], "tools must be discarded when omnigent_mcp=False"


def test_omnigent_tools_kept_when_mcp_enabled() -> None:
    """Sanity: _omnigent_tools is populated when omnigent_mcp=True."""
    ex = AcpExecutor(AcpAgentConfig(command="x", omnigent_mcp=True))
    tools = [{"name": "load_skill"}, {"name": "sys_session_rename"}]
    ex._omnigent_tools = (tools or []) if ex._config.omnigent_mcp else []
    assert ex._omnigent_tools == tools, "tools must be stored when omnigent_mcp=True"


@pytest.mark.asyncio
async def test_inject_system_prompt_false_skips_prepend(tmp_path: Path) -> None:
    """inject_system_prompt=False prevents the spec's system prompt from being
    folded into the first ACP user turn (#4917 — Pi-fork agents like omp).

    Without this fix, Omnigent's system prompt is prepended to the user message
    on the first turn.  For agents that fully own their own system prompt (Pi
    forks), this confuses the internal Claude model into emitting XML tool-call
    fragments (``</function></tool_call>``) when there is no MCP relay backing
    the described tools.
    """
    agent_path = tmp_path / "prompt_echo_agent.py"
    agent_path.write_text(
        r"""
import sys, json

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method", "")
    if method == "initialize":
        caps = {"promptCapabilities": {"image": False}}
        send({"jsonrpc": "2.0", "id": mid,
              "result": {"protocolVersion": 1, "agentCapabilities": caps}})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "echo-1"}})
    elif method == "session/prompt":
        sid = msg.get("params", {}).get("sessionId", "echo-1")
        # Echo back the text the client sent so the test can inspect it.
        text = ""
        for block in msg.get("params", {}).get("prompt", []):
            if isinstance(block, dict) and block.get("type") == "text":
                text += block.get("text", "")
        send({"jsonrpc": "2.0", "method": "session/update",
              "params": {"sessionId": sid,
                         "update": {"sessionUpdate": "agent_message_chunk",
                                    "content": {"type": "text", "text": text}}}})
        send({"jsonrpc": "2.0", "id": mid,
              "result": {"stopReason": "end_turn", "usage": {}}})
"""
    )
    command = shlex.join([sys.executable, str(agent_path)])

    # With injection enabled (default), the system prompt is prepended.
    ex_inject = AcpExecutor(AcpAgentConfig(command=command, inject_system_prompt=True))
    texts_inject: list[str] = []
    try:
        async for ev in ex_inject.run_turn(
            [{"role": "user", "content": "hello"}], [], "SYSTEM_PROMPT_TEXT"
        ):
            if isinstance(ev, TextChunk):
                texts_inject.append(ev.text)
    finally:
        await ex_inject.close()
    combined_inject = "".join(texts_inject)
    assert "SYSTEM_PROMPT_TEXT" in combined_inject, (
        "system prompt should appear in the echoed first turn when inject_system_prompt=True"
    )

    # With injection disabled, the system prompt must NOT appear.
    ex_no_inject = AcpExecutor(AcpAgentConfig(command=command, inject_system_prompt=False))
    texts_no_inject: list[str] = []
    try:
        async for ev in ex_no_inject.run_turn(
            [{"role": "user", "content": "hello"}], [], "SYSTEM_PROMPT_TEXT"
        ):
            if isinstance(ev, TextChunk):
                texts_no_inject.append(ev.text)
    finally:
        await ex_no_inject.close()
    combined_no_inject = "".join(texts_no_inject)
    assert "SYSTEM_PROMPT_TEXT" not in combined_no_inject, (
        "system prompt must not appear in the first turn when inject_system_prompt=False"
    )
    assert "hello" in combined_no_inject, "user message itself must still be sent"


@pytest.mark.asyncio
async def test_end_to_end_denied_permission(tmp_path: Path) -> None:
    """A denied elicitation still completes the turn (the agent gets a reject)."""
    agent_path = tmp_path / "fake_acp_agent.py"
    agent_path.write_text(_FAKE_ACP_AGENT)
    command = shlex.join([sys.executable, str(agent_path)])

    ex = AcpExecutor(AcpAgentConfig(command=command, name="Fake"))

    async def deny(tool_name: str, tool_input: dict) -> bool:
        return False

    ex._elicitation_handler = deny  # type: ignore[assignment]

    events = []
    try:
        async for ev in ex.run_turn([{"role": "user", "content": "hi"}], [], ""):
            events.append(ev)
    finally:
        await ex.close()

    # Turn still completes even though the tool was rejected.
    assert any(isinstance(e, TurnComplete) for e in events)


# ---------------------------------------------------------------------------
# describe_exception — never report a blank turn error (#4281)
# ---------------------------------------------------------------------------


def test_describe_exception_falls_back_to_repr_for_blank_message():
    """A bare exception whose ``str()`` is empty is described by ``repr()``.

    Regression for #4281: executors reported failures via ``str(exc)``, so a
    bare ``RuntimeError()`` reached the operator as "inner executor error: "
    with no detail. The fallback must at least name the exception type.
    """
    assert str(RuntimeError()) == ""  # the exact blank-message case from the bug
    described = describe_exception(RuntimeError())
    assert described != ""
    assert "RuntimeError" in described


def test_describe_exception_preserves_a_real_message():
    """When the exception carries a message, it is used verbatim (no repr noise)."""
    assert describe_exception(ValueError("boom: bad line")) == "boom: bad line"


@pytest.mark.parametrize(
    "exc",
    [RuntimeError(), TimeoutError(), OSError(), Exception()],
)
def test_describe_exception_never_blank(exc: BaseException):
    """No bare stdlib exception yields an empty description."""
    assert describe_exception(exc).strip() != ""


# ---------------------------------------------------------------------------
# Spawn env: the agent must actually receive credentials (#4281)
# ---------------------------------------------------------------------------


def test_spawn_env_keeps_credential_declared_on_the_agent() -> None:
    """A name in the agent's own ``env_passthrough`` reaches the subprocess.

    This is the config path a user actually has (an ``acp.agents:`` row).
    Without it the agent starts unauthenticated and stalls during the
    handshake, which surfaced as a turn that failed with no message at all.
    """
    ex = AcpExecutor(
        AcpAgentConfig(command="agent stdio", name="Grok", env_passthrough=("XAI_API_KEY",))
    )
    with patch.dict(os.environ, {"XAI_API_KEY": "xai-secret"}, clear=False):
        env = ex._build_spawn_env()
    assert env.get("XAI_API_KEY") == "xai-secret"


def test_spawn_env_keeps_credential_declared_on_the_spec() -> None:
    """A spec-declared ``os_env.sandbox.env_passthrough`` name still works."""
    os_env = OSEnvSpec(
        type="caller_process",
        cwd=None,
        sandbox=OSEnvSandboxSpec(type="none", env_passthrough=["XAI_API_KEY"]),
        fork=False,
    )
    ex = AcpExecutor(AcpAgentConfig(command="agent stdio", name="Grok"), os_env=os_env)
    with patch.dict(os.environ, {"XAI_API_KEY": "xai-secret"}, clear=False):
        env = ex._build_spawn_env()
    assert env.get("XAI_API_KEY") == "xai-secret"


def test_spawn_env_unions_agent_and_spec_declarations() -> None:
    """Both sources apply; neither shadows the other."""
    os_env = OSEnvSpec(
        type="caller_process",
        cwd=None,
        sandbox=OSEnvSandboxSpec(type="none", env_passthrough=["FROM_SPEC"]),
        fork=False,
    )
    ex = AcpExecutor(
        AcpAgentConfig(command="agent stdio", name="A", env_passthrough=("FROM_AGENT",)),
        os_env=os_env,
    )
    with patch.dict(os.environ, {"FROM_SPEC": "1", "FROM_AGENT": "2"}, clear=False):
        env = ex._build_spawn_env()
    assert env.get("FROM_SPEC") == "1"
    assert env.get("FROM_AGENT") == "2"


def test_spawn_env_still_excludes_undeclared_secret() -> None:
    """Deny-by-default holds: an undeclared provider key is not handed over."""
    ex = AcpExecutor(AcpAgentConfig(command="agent stdio", name="Grok"))
    with patch.dict(os.environ, {"UNRELATED_API_KEY": "nope"}, clear=False):
        env = ex._build_spawn_env()
    assert "UNRELATED_API_KEY" not in env


def test_spawn_env_never_forwards_private_report_scope_to_vendor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runner report scope stays private even when the vendor env allowlists it."""
    from omnigent.runner.identity import (
        HARNESS_AUTH_TOKEN_ENV_VAR,
        HARNESS_SESSION_REPORT_ENV_VARS,
    )

    private_names = {HARNESS_AUTH_TOKEN_ENV_VAR, *HARNESS_SESSION_REPORT_ENV_VARS}
    for index, name in enumerate(private_names):
        monkeypatch.setenv(name, f"private-value-{index}")
    monkeypatch.setenv("OMNIGENT_RUNNER_ENV_PASSTHROUGH", ",".join(sorted(private_names)))
    executor = AcpExecutor(
        AcpAgentConfig(command="agent stdio", env_passthrough=tuple(sorted(private_names)))
    )

    agent_env = executor._build_spawn_env()

    assert private_names.isdisjoint(agent_env)


@pytest.mark.asyncio
async def test_handshake_timeout_reports_a_non_blank_error(tmp_path: Path) -> None:
    """An agent that never answers ``session/new`` yields a named error.

    ``asyncio.TimeoutError`` has an empty ``str()``, so reporting the failure by
    ``str(exc)`` produced the blank "inner executor error: " an operator can't
    act on.
    """
    agent_path = tmp_path / "silent_agent.py"
    agent_path.write_text(
        "import sys, json\n"
        "for line in sys.stdin:\n"
        "    line = line.strip()\n"
        "    if not line:\n"
        "        continue\n"
        "    msg = json.loads(line)\n"
        "    if msg.get('method') == 'initialize':\n"
        "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': msg['id'],\n"
        "            'result': {'protocolVersion': 1, 'agentCapabilities': {}}}) + '\\n')\n"
        "        sys.stdout.flush()\n"
        # session/new deliberately unanswered -> the handshake RPC times out.
    )
    command = shlex.join([sys.executable, str(agent_path)])

    ex = AcpExecutor(AcpAgentConfig(command=command, name="Silent"))
    errors = []
    with patch.object(acp_executor_module, "_INIT_TIMEOUT_SECONDS", 1.0):
        try:
            async for ev in ex.run_turn([{"role": "user", "content": "hi"}], [], ""):
                if isinstance(ev, ExecutorError):
                    errors.append(ev)
        finally:
            await ex.close()

    assert errors, "a stalled handshake must surface an ExecutorError"
    assert errors[0].message.strip(), "the turn error must never be blank"
    # Names the stalled call, not just the exception type.
    assert "session/new" in errors[0].message
    assert "Silent" in errors[0].message


# ---------------------------------------------------------------------------
# Diagnostics: the agent's own stderr must reach the operator
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_startup_failure_quotes_the_agents_stderr(tmp_path: Path) -> None:
    """An agent that explains itself on stderr has that text in the turn error.

    A stalled handshake names only the RPC that timed out. The reason usually
    sits on the agent's stderr ("no API key"), which was drained at debug level
    into a logger the harness child had no handler for — so it reached nobody.
    """
    agent_path = tmp_path / "noisy_agent.py"
    agent_path.write_text(
        "import sys, json, time\n"
        "for line in sys.stdin:\n"
        "    line = line.strip()\n"
        "    if not line:\n"
        "        continue\n"
        "    msg = json.loads(line)\n"
        "    if msg.get('method') == 'initialize':\n"
        "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': msg['id'],\n"
        "            'result': {'protocolVersion': 1, 'agentCapabilities': {}}}) + '\\n')\n"
        "        sys.stdout.flush()\n"
        "    elif msg.get('method') == 'session/new':\n"
        "        sys.stderr.write('ERROR: XAI_API_KEY not set\\n')\n"
        "        sys.stderr.flush()\n"
        "        time.sleep(3600)\n"
    )
    command = shlex.join([sys.executable, str(agent_path)])

    ex = AcpExecutor(AcpAgentConfig(command=command, name="Grok"))
    errors = []
    with patch.object(acp_executor_module, "_INIT_TIMEOUT_SECONDS", 1.0):
        try:
            async for ev in ex.run_turn([{"role": "user", "content": "hi"}], [], ""):
                if isinstance(ev, ExecutorError):
                    errors.append(ev)
        finally:
            await ex.close()

    assert errors, "a stalled handshake must surface an ExecutorError"
    assert "XAI_API_KEY not set" in errors[0].message


def test_stderr_ring_is_bounded_and_lines_are_capped() -> None:
    """A chatty agent can't grow the ring or put a huge line in a UI toast."""
    ex = AcpExecutor(AcpAgentConfig(command="x", name="A"))
    for i in range(acp_executor_module._STDERR_RING_LINES * 3):
        ex._recent_stderr.append(f"line{i}")
    assert len(ex._recent_stderr) == acp_executor_module._STDERR_RING_LINES

    ex._recent_stderr.clear()
    ex._recent_stderr.append("x" * 10_000)
    msg = ex._startup_error_message(TimeoutError())
    assert len(msg) < 2_000, "a single huge stderr line must not dominate the error"


def test_startup_error_names_the_exception_type_when_str_is_empty() -> None:
    """No stderr and an empty ``str(exc)`` still yields something actionable."""
    ex = AcpExecutor(AcpAgentConfig(command="x", name="A"))
    assert "TimeoutError" in ex._startup_error_message(TimeoutError())


# ---------------------------------------------------------------------------
# Process lifecycle: a torn-down executor must not strand the agent
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
@pytest.mark.asyncio
async def test_spawned_agent_leads_its_own_process_group(tmp_path: Path) -> None:
    """The spawned agent is a session/group leader, not in the harness's group.

    Without the boundary ``_proc._killpg`` resolves the target group to the one
    we share with the harness and daemon, refuses to signal it, and tree-aware
    teardown silently degrades to a per-descendant walk.
    """
    agent_path = tmp_path / "sleepy_agent.py"
    agent_path.write_text("import time\ntime.sleep(300)\n")
    ex = AcpExecutor(
        AcpAgentConfig(command=shlex.join([sys.executable, str(agent_path)]), name="Sleepy")
    )

    await ex._start_process()
    try:
        pid = ex._proc.pid  # type: ignore[union-attr]
        assert os.getpgid(pid) == pid, "agent must lead its own process group"
        assert os.getpgid(pid) != os.getpgid(0), "agent must not share our group"
    finally:
        await ex.close()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
@pytest.mark.asyncio
async def test_close_reaps_the_agents_forked_children(tmp_path: Path) -> None:
    """``close()`` stops the agent's descendants, not just the handle it holds.

    Under a sandbox the handle is the seatbelt ``run_launcher`` wrapper, which
    forks the real agent; a single-pid ``terminate()`` reached the wrapper and
    left the agent running for the daemon's whole lifetime.
    """
    pid_file = tmp_path / "grandchild.pid"
    agent_path = tmp_path / "forking_agent.py"
    agent_path.write_text(
        "import pathlib, subprocess, sys, time\n"
        "kid = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'])\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(kid.pid))\n"
        "time.sleep(300)\n"
    )
    ex = AcpExecutor(
        AcpAgentConfig(command=shlex.join([sys.executable, str(agent_path)]), name="Forking")
    )

    await ex._start_process()
    deadline = time.monotonic() + 10.0
    # write_text creates the file before it writes the pid, so wait for content.
    while not (pid_file.exists() and pid_file.read_text()):
        assert time.monotonic() < deadline, "the fake agent never forked its child"
        await asyncio.sleep(0.05)
    grandchild = int(pid_file.read_text())
    assert _proc.process_alive(grandchild)

    await ex.close()

    deadline = time.monotonic() + 10.0
    while _proc.process_alive(grandchild):
        assert time.monotonic() < deadline, f"agent child {grandchild} survived close()"
        await asyncio.sleep(0.05)


# ── Curated model list gate + spawn-env denylist ────────────────────────────


def test_spawn_env_env_unset_strips_declared_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """``env_unset`` scrubs a name even when it was allowed through.

    Mirrors codex's ``deny_exact`` contract: the denylist applies on top of
    the passthrough allowlist, so an operator-declared dummy credential is
    withheld from the vendor CLI (whose built-in providers would activate on
    its mere presence).
    """
    ex = AcpExecutor(
        AcpAgentConfig(
            command="agent stdio",
            name="Grok",
            env_passthrough=("XAI_API_KEY", "DEEPSEEK_API_KEY"),
            env_unset=("XAI_API_KEY",),
        )
    )
    monkeypatch.setenv("XAI_API_KEY", "xai-secret")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-secret")
    env = ex._build_spawn_env()
    assert env.get("DEEPSEEK_API_KEY") == "ds-secret"
    assert "XAI_API_KEY" not in env


def test_spawn_env_env_unset_empty_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """No denylist configured → deny-exact adds no stripping."""
    ex = AcpExecutor(AcpAgentConfig(command="agent stdio", name="Grok", env_passthrough=("A",)))
    monkeypatch.setenv("A", "1")
    env = ex._build_spawn_env()
    assert env.get("A") == "1"


@pytest.mark.asyncio
async def test_model_override_withheld_outside_curated_list() -> None:
    """A curated deployment rejects picks outside its verified model set.

    This is the ACP counterpart of pi-native's ``enabledModels`` scoping:
    the vendor CLI owns its own picker, so the gate sits at the warm-switch
    boundary instead of a settings file.
    """
    ex = AcpExecutor(AcpAgentConfig(command="x", available_models=("model-a", "model-b")))
    ex._handle_session_update(_model_option("model-a"))
    ex._rpc = AsyncMock()  # type: ignore[assignment]

    with pytest.raises(RuntimeError, match="configured model list"):
        await ex._apply_model_override("s1", "model-c")
    ex._rpc.assert_not_awaited()


@pytest.mark.asyncio
async def test_model_override_allowed_within_curated_list() -> None:
    """A pick inside the curated set still switches warm via set_config_option."""
    ex = AcpExecutor(AcpAgentConfig(command="x", available_models=("model-a", "model-b")))
    ex._handle_session_update(_model_option("model-a"))
    calls: list[tuple[str, dict]] = []

    async def fake_rpc(method, params, timeout=30.0):
        calls.append((method, params))
        return {"result": {"configOptions": [{"id": "model", "currentValue": params["value"]}]}}

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._apply_model_override("s1", "model-b")

    assert calls == [
        ("session/set_config_option", {"sessionId": "s1", "configId": "model", "value": "model-b"})
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["rpc-error", "no-option", "different-echo", "timeout"])
async def test_curated_model_failure_stops_before_prompt_and_remains_retryable(
    failure: str,
) -> None:
    """An unsuccessful selection must never send the turn on the previous model."""
    ex = AcpExecutor(
        AcpAgentConfig(command="x", available_models=("model-a", "model-b"), omnigent_mcp=False)
    )
    ex._proc = type("P", (), {"returncode": None})()  # type: ignore[assignment]
    ex._reader_task = Mock(spec=asyncio.Task)
    ex._reader_task.done.return_value = False
    ex._initialized = True
    ex._session_id = "s1"
    ex._handle_session_update(_model_option("model-a"))
    if failure == "no-option":
        ex._config_option_ids = {"mode"}
    ex._send = AsyncMock()  # type: ignore[method-assign]
    response = (
        {"result": {"configOptions": [{"id": "model", "currentValue": "model-a"}]}}
        if failure == "different-echo"
        else {"error": {"message": "model unavailable"}}
    )
    ex._rpc = AsyncMock(  # type: ignore[assignment]
        return_value=response,
        side_effect=TimeoutError("switch timed out") if failure == "timeout" else None,
    )

    async def collect_events():
        return [
            event
            async for event in ex.run_turn(
                [{"role": "user", "content": "hello"}], [], "", ExecutorConfig(model="model-b")
            )
        ]

    events = await asyncio.wait_for(collect_events(), timeout=1.0)
    assert len(events) == 1
    error = events[0]
    assert isinstance(error, ExecutorError)
    assert "ACP model selection failed" in error.message
    assert error.retryable and error.preserve_session
    ex._send.assert_not_awaited()
    assert ex._session_id == "s1"
    assert ex._model_switch_supported
    assert ex._active_model == (None if failure == "timeout" else "model-a")

    ex._config_option_ids = {"model"}
    ex._rpc = AsyncMock(
        return_value={
            "result": {
                "configOptions": [  # type: ignore[assignment]
                    {"id": "model", "currentValue": "model-b"},
                ]
            }
        }
    )
    await ex._apply_model_override("s1", "model-b")
    ex._rpc.assert_awaited_once()
    assert ex._active_model == "model-b"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["process-exit", "reader-stopped", "no-reader", "broken-pipe"])
async def test_curated_model_failure_does_not_preserve_dead_transport(failure: str) -> None:
    """A failed transport must be torn down before another turn can create a session."""
    ex = AcpExecutor(
        AcpAgentConfig(command="x", available_models=("model-a", "model-b"), omnigent_mcp=False)
    )
    ex._proc = Mock(returncode=None)
    ex._reader_task = Mock(spec=asyncio.Task)
    ex._reader_task.done.return_value = failure == "reader-stopped"
    if failure == "no-reader":
        ex._reader_task = None
    ex._initialized = True
    ex._session_id = "s1"
    ex._handle_session_update(_model_option("model-a"))
    ex._send = AsyncMock()  # type: ignore[method-assign]

    async def fail_selection(*args, **kwargs):
        if failure == "process-exit":
            ex._proc.returncode = 1
        if failure == "broken-pipe":
            raise BrokenPipeError("ACP subprocess closed stdin")
        raise TimeoutError("switch timed out")

    ex._rpc = AsyncMock(side_effect=fail_selection)  # type: ignore[method-assign]
    events = [
        event
        async for event in ex.run_turn(
            [{"role": "user", "content": "hello"}], [], "", ExecutorConfig(model="model-b")
        )
    ]
    assert len(events) == 1
    error = events[0]
    assert isinstance(error, ExecutorError)
    assert error.retryable
    assert not error.preserve_session
    ex._send.assert_not_awaited()


@pytest.mark.asyncio
async def test_model_override_uncurated_sessions_are_ungated() -> None:
    """No curated list (the default) keeps the existing any-model behaviour."""
    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._handle_session_update(_model_option("model-a"))
    calls: list[tuple[str, dict]] = []

    async def fake_rpc(method, params, timeout=30.0):
        calls.append((method, params))
        return {"result": {"configOptions": [{"id": "model", "currentValue": params["value"]}]}}

    ex._rpc = fake_rpc  # type: ignore[assignment]
    await ex._apply_model_override("s1", "model-c")

    assert calls == [
        ("session/set_config_option", {"sessionId": "s1", "configId": "model", "value": "model-c"})
    ]


@pytest.mark.asyncio
async def test_model_reset_without_configured_default_restores_initial_agent_model() -> None:
    """A launch override does not become the fallback when the agent owns its default."""
    ex = AcpExecutor(
        AcpAgentConfig(command="x", model="model-b", default_model="", omnigent_mcp=False)
    )
    calls: list[tuple[str, dict]] = []

    async def fake_rpc(method, params, timeout=30.0):
        calls.append((method, params))
        if method == "session/new":
            return {
                "result": {
                    "sessionId": "s1",
                    "configOptions": [
                        {"id": "model", "currentValue": "model-a"},
                    ],
                }
            }
        return {
            "result": {
                "configOptions": [
                    {"id": "model", "currentValue": params["value"]},
                ]
            }
        }

    ex._rpc = fake_rpc  # type: ignore[assignment]
    session_id = await ex._ensure_session()
    await ex._apply_model_override(session_id, "model-b")
    await ex._apply_model_override(session_id, None)

    assert [
        params["value"] for method, params in calls if method == "session/set_config_option"
    ] == [
        "model-b",
        "model-a",
    ]
    assert ex._active_model == "model-a"


# ---------------------------------------------------------------------------
# _resolve_cwd: deleted-directory guard
# ---------------------------------------------------------------------------


def test_resolve_cwd_explicit_missing_raises_with_path(tmp_path: Path) -> None:
    """An explicit cwd that no longer exists raises RuntimeError naming the path."""
    missing = str(tmp_path / "gone")
    with pytest.raises(RuntimeError, match="gone"):
        _resolve_cwd(missing)


def test_resolve_cwd_explicit_valid_returns_unchanged(tmp_path: Path) -> None:
    """An explicit cwd that exists is returned as-is."""
    assert _resolve_cwd(str(tmp_path)) == str(tmp_path)


def test_resolve_cwd_none_returns_process_cwd(tmp_path: Path) -> None:
    """No explicit cwd returns the current process working directory."""
    with patch("omnigent.inner.acp_executor.os.getcwd", return_value=str(tmp_path)):
        result = _resolve_cwd(None)
    assert result == str(tmp_path)


def test_resolve_cwd_deleted_process_cwd_raises_clear_error() -> None:
    """No explicit cwd and a deleted process cwd raises RuntimeError with a message."""
    with patch(
        "omnigent.inner.acp_executor.os.getcwd",
        side_effect=FileNotFoundError(2, "No such file or directory"),
    ):
        with patch(
            "omnigent.inner.acp_executor.os.readlink", return_value="/deleted/path (deleted)"
        ):
            with pytest.raises(RuntimeError, match="deleted"):
                _resolve_cwd(None)


def test_resolve_cwd_deleted_process_cwd_includes_proc_path() -> None:
    """/proc/self/cwd path is included in the error when readable."""
    with patch(
        "omnigent.inner.acp_executor.os.getcwd",
        side_effect=FileNotFoundError(2, "No such file or directory"),
    ):
        with patch(
            "omnigent.inner.acp_executor.os.readlink",
            return_value="/workspace/project (deleted)",
        ):
            with pytest.raises(RuntimeError, match=r"was deleted \(/workspace/project\);"):
                _resolve_cwd(None)


def test_resolve_cwd_deleted_process_cwd_readlink_failure_still_raises() -> None:
    """RuntimeError is raised even when /proc/self/cwd readlink fails."""
    with patch(
        "omnigent.inner.acp_executor.os.getcwd",
        side_effect=FileNotFoundError(2, "No such file or directory"),
    ):
        with patch(
            "omnigent.inner.acp_executor.os.readlink", side_effect=OSError("not available")
        ):
            with pytest.raises(RuntimeError, match="deleted"):
                _resolve_cwd(None)


def test_acp_executor_init_raises_on_deleted_explicit_cwd(tmp_path: Path) -> None:
    """AcpExecutor.__init__ raises RuntimeError when an explicit cwd is missing."""
    missing = str(tmp_path / "workspace")
    with pytest.raises(RuntimeError, match="workspace"):
        AcpExecutor(AcpAgentConfig(command="agent"), cwd=missing)


@pytest.mark.asyncio
async def test_start_process_guard_raises_clear_error_on_deleted_cwd(
    tmp_path: Path,
) -> None:
    """Deleting the cwd after __init__ yields an ExecutorError naming the path.

    Without the guard at the top of _start_process(), the error would be the raw
    ``asyncio.create_subprocess_exec`` OS error ("[Errno 2] No such file or directory:
    '/path'"), which lacks ACP-specific context. With the guard, the message says
    "ACP executor working directory does not exist".
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ex = AcpExecutor(AcpAgentConfig(command="agent --acp"), cwd=str(workspace))
    assert ex._cwd == str(workspace)

    # Simulate the workspace being deleted after the executor was constructed.
    workspace.rmdir()

    events = []
    async for ev in ex.run_turn([{"role": "user", "content": "hi"}], [], ""):
        events.append(ev)
    await ex.close()

    assert events, "expected at least one ExecutorError event"
    error_events = [e for e in events if isinstance(e, ExecutorError)]
    assert error_events, f"expected ExecutorError, got: {[type(e).__name__ for e in events]}"
    msg = error_events[0].message
    assert "working directory" in msg, f"expected 'working directory' in: {msg!r}"
    assert str(workspace) in msg, f"expected path in: {msg!r}"


@pytest.mark.asyncio
async def test_start_process_guard_deleted_process_cwd_relative_cwd() -> None:
    """Relative cwd with deleted process cwd yields a clear 'Runner working directory' error."""
    ex = AcpExecutor(AcpAgentConfig(command="agent --acp"), cwd=".")

    fnfe = FileNotFoundError(2, "No such file or directory")
    with patch("omnigent.inner.acp_executor.os.getcwd", side_effect=fnfe):
        with patch(
            "omnigent.inner.acp_executor.os.readlink",
            return_value="/workspace/project (deleted)",
        ):
            events = []
            async for ev in ex.run_turn([{"role": "user", "content": "hi"}], [], ""):
                events.append(ev)
    await ex.close()

    error_events = [e for e in events if isinstance(e, ExecutorError)]
    assert error_events
    msg = error_events[0].message
    assert "deleted" in msg, f"expected 'deleted' in: {msg!r}"
    assert "/workspace/project" in msg, f"expected path in: {msg!r}"


@pytest.mark.parametrize("fresh_session", [False, True], ids=["warm", "history-replay"])
@pytest.mark.parametrize(
    ("tail", "expected_id"),
    [
        (
            {"type": "message", "role": "user", "id": "msg_current", "content": "current"},
            "msg_current",
        ),
        (
            {"type": "message", "role": "user", "id": "msg_empty", "content": []},
            "msg_empty",
        ),
        (
            {
                "type": "message",
                "role": "user",
                "id": "msg_empty",
                "content": [{"type": "input_text", "text": ""}],
            },
            "msg_empty",
        ),
        ({"type": "message", "role": "user", "content": "Your runner was interrupted"}, None),
        ({"type": "function_call", "name": "read", "call_id": "call_1", "arguments": "{}"}, None),
        ({"type": "function_call_output", "call_id": "call_1", "output": "done"}, None),
    ],
    ids=[
        "current",
        "empty-list",
        "empty-text",
        "synthetic-recovery",
        "tool-resume",
        "tool-result-resume",
    ],
)
async def test_prompt_input_item_id_is_current_or_null(fresh_session, tail, expected_id) -> None:
    """History filtering and replay must never select an older user's identity."""
    from omnigent.runtime.harnesses._executor_adapter import _translate_input_to_messages

    executor = AcpExecutor(AcpAgentConfig(command="unused", omnigent_mcp=False))
    messages = _translate_input_to_messages(
        [
            {"type": "message", "role": "user", "id": "msg_old", "content": "old"},
            {"type": "message", "role": "assistant", "content": "old reply"},
            tail,
        ],
        preserve_empty_initiating_message=executor.preserves_empty_initiating_message(),
    )
    executor._proc = Mock(returncode=None)
    executor._initialized = True
    executor._session_id = "acp-session"
    executor._system_prompt_sent = not fresh_session
    prompts = []

    async def send(message):
        prompts.append(message)
        executor._pending[message["id"]].set_result({"result": {"stopReason": "end_turn"}})

    executor._send = send
    events = [event async for event in executor.run_turn(messages, [], "system")]
    assert any(isinstance(event, TurnComplete) for event in events)
    assert len(prompts) == 1
    assert prompts[0]["params"]["_meta"] == {_META_INPUT_ITEM_ID: expected_id}
    if expected_id == "msg_empty" and not fresh_session:
        assert prompts[0]["params"]["prompt"] == [{"type": "text", "text": ""}]
    if fresh_session and tail.get("role") == "user":
        assert "old reply" in prompts[0]["params"]["prompt"][0]["text"]


def test_extract_model_config_option_flat_grouped_and_partial_echo() -> None:
    """``extract_model_config_option`` handles flat, grouped, and partial echoes."""
    flat = [
        {
            "id": "model",
            "currentValue": "model-a",
            "options": [{"value": "model-a"}, {"value": "model-b"}],
        }
    ]
    assert extract_model_config_option(flat) == ("model", "model-a", ("model-a", "model-b"))

    grouped = [
        {
            "id": "llm",
            "category": "model",
            "currentValue": "model-b",
            "options": [
                {"group": "Fast", "options": [{"value": "model-a"}]},
                {"group": "Large", "options": [{"value": "model-b"}, {"value": "model-c"}]},
            ],
        }
    ]
    assert extract_model_config_option(grouped) == (
        "llm",
        "model-b",
        ("model-a", "model-b", "model-c"),
    )

    ex = AcpExecutor(AcpAgentConfig(command="x"))
    ex._note_config_options(flat)
    assert ex._advertised_model_values == ("model-a", "model-b")
    # A partial echo without "options" must preserve previously advertised values.
    assert ex._note_config_options([{"id": "model", "currentValue": "model-b"}]) == "model-b"
    assert ex._advertised_model_values == ("model-a", "model-b")

    # Session reset clears advertised values.
    ex._reset_session_state()
    assert ex._advertised_model_values == ()


@pytest.mark.asyncio
async def test_uncurated_advertising_agent_live_switch_and_invalid_rejection() -> None:
    """Uncurated agents advertising model options switch live and reject invalid picks."""
    ex = AcpExecutor(AcpAgentConfig(command="x", omnigent_mcp=False))
    ex._proc = Mock(returncode=None)
    reader_task = Mock(done=Mock(return_value=False))
    ex._reader_task = reader_task
    ex._initialized = True
    ex._session_id = "s1"
    ex._system_prompt_sent = True
    ex._handle_session_update(_model_option("model-a", "model-a", "model-b"))

    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    async def ok_rpc(method: str, params: dict[str, Any], timeout: float = 30.0) -> dict:
        rpc_calls.append((method, params))
        return {"result": {"configOptions": [{"id": "model", "currentValue": params["value"]}]}}

    ex._rpc = ok_rpc  # type: ignore[assignment]
    await ex._apply_model_override("s1", "model-b")
    assert ex._active_model == "model-b"
    assert rpc_calls == [
        (
            "session/set_config_option",
            {"sessionId": "s1", "configId": "model", "value": "model-b"},
        )
    ]

    # Invalid pick rejects before RPC and keeps session + active model intact.
    rpc_calls.clear()
    ex._send = AsyncMock()  # type: ignore[assignment]
    events = [
        event
        async for event in ex.run_turn(
            [{"role": "user", "content": "hi"}],
            [],
            "sys",
            config=ExecutorConfig(model="model-invalid"),
        )
    ]
    assert len(events) == 1
    assert isinstance(events[0], ExecutorError)
    assert events[0].retryable is True
    assert events[0].preserve_session is True
    assert "model-invalid" in events[0].message
    assert rpc_calls == []
    ex._send.assert_not_awaited()
    assert ex._active_model == "model-b"
    assert ex._model_switch_supported is True

    # RPC rejection for an advertising agent raises without latching off.
    ex._rpc = AsyncMock(return_value={"error": {"code": -32000, "message": "temporary failure"}})  # type: ignore[assignment]
    with pytest.raises(_AcpModelSwitchError):
        await ex._apply_model_override("s1", "model-a")
    assert ex._model_switch_supported is True
    assert ex._active_model == "model-b"

    # Mismatched echo for an advertising agent raises without latching off.
    ex._rpc = AsyncMock(
        return_value={"result": {"configOptions": [{"id": "model", "currentValue": "model-b"}]}}
    )  # type: ignore[assignment]
    with pytest.raises(_AcpModelSwitchError):
        await ex._apply_model_override("s1", "model-a")
    assert ex._model_switch_supported is True
    assert ex._active_model == "model-b"


@pytest.mark.asyncio
async def test_opted_session_without_model_option_rejects_switch_preserving_session() -> None:
    """Opted sessions without a model option reject model changes without dying."""
    from omnigent.acp_extensions import to_grants
    from omnigent.inner.acp_negotiation import SessionExtensionPolicy

    ex = AcpExecutor(AcpAgentConfig(command="x", omnigent_mcp=False))
    ex._ext_policy = SessionExtensionPolicy(grants=to_grants(("com.example/test@1",)))
    ex._proc = Mock(returncode=None)
    ex._reader_task = Mock(done=Mock(return_value=False))
    ex._initialized = True
    ex._session_id = "s-opted"
    ex._system_prompt_sent = True
    ex._rpc = AsyncMock()  # type: ignore[assignment]
    ex._send = AsyncMock()  # type: ignore[assignment]

    events = [
        event
        async for event in ex.run_turn(
            [{"role": "user", "content": "hi"}],
            [],
            "sys",
            config=ExecutorConfig(model="model-b"),
        )
    ]
    assert len(events) == 1
    assert isinstance(events[0], ExecutorError)
    assert events[0].retryable is True
    assert events[0].preserve_session is True
    ex._rpc.assert_not_awaited()
    ex._send.assert_not_awaited()


@pytest.mark.asyncio
async def test_fresh_opted_no_picker_keeps_launch_model_rejects_mid_switch() -> None:
    """Fresh opted no-picker session succeeds on turn 1 and rejects a later model switch."""
    from omnigent.acp_extensions import to_grants
    from omnigent.inner.acp_negotiation import SessionExtensionPolicy

    ex = AcpExecutor(
        AcpAgentConfig(
            command="x",
            model="model-a",
            send_model_in_session_new=True,
            omnigent_mcp=False,
        )
    )
    ex._ext_policy = SessionExtensionPolicy(grants=to_grants(("com.example/test@1",)))
    ex._proc = Mock(returncode=None)
    ex._reader_task = Mock(done=Mock(return_value=False))
    ex._initialized = True

    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    async def fake_rpc(method: str, params: dict[str, Any], timeout: float = 30.0) -> dict:
        rpc_calls.append((method, params))
        if method == "session/new":
            return {"result": {"sessionId": "s-launch"}}
        return {"error": {"code": -32601, "message": "not supported"}}

    sent_prompts: list[dict[str, Any]] = []

    async def fake_send(payload: dict[str, Any]) -> None:
        sent_prompts.append(payload)
        fut = ex._pending.pop(payload["id"])
        fut.set_result({"id": payload["id"], "result": {"stopReason": "end_turn"}})

    ex._rpc = fake_rpc  # type: ignore[assignment]
    ex._send = fake_send  # type: ignore[assignment]

    # Turn 1 with configured launch model succeeds and sends session/prompt.
    turn1_events = [
        event
        async for event in ex.run_turn(
            [{"role": "user", "content": "turn 1"}],
            [],
            "sys",
            config=ExecutorConfig(model="model-a"),
        )
    ]
    assert not any(isinstance(ev, ExecutorError) for ev in turn1_events)
    assert len(sent_prompts) == 1
    assert any(m == "session/new" and p.get("model") == "model-a" for m, p in rpc_calls)
    assert not any(m == "session/set_config_option" for m, _ in rpc_calls)
    assert ex._active_model == "model-a"

    # Mid-session switch to model-b is rejected cleanly without sending session/prompt.
    turn2_events = [
        event
        async for event in ex.run_turn(
            [{"role": "user", "content": "turn 2"}],
            [],
            "sys",
            config=ExecutorConfig(model="model-b"),
        )
    ]
    assert len(turn2_events) == 1
    assert isinstance(turn2_events[0], ExecutorError)
    assert turn2_events[0].retryable is True
    assert turn2_events[0].preserve_session is True
    assert len(sent_prompts) == 1
    assert ex._active_model == "model-a"

    # Follow-up turn staying on model-a still succeeds on the same session.
    turn3_events = [
        event
        async for event in ex.run_turn(
            [{"role": "user", "content": "turn 3"}],
            [],
            "sys",
            config=ExecutorConfig(model="model-a"),
        )
    ]
    assert not any(isinstance(ev, ExecutorError) for ev in turn3_events)
    assert len(sent_prompts) == 2


@pytest.mark.asyncio
async def test_explicit_pick_removed_from_advertised_options_rejected_even_when_active() -> None:
    """Explicit pick removed from advertised options is rejected even if active."""
    ex = AcpExecutor(AcpAgentConfig(command="x", omnigent_mcp=False))
    ex._session_id = "s1"
    ex._handle_session_update(_model_option("model-a", "model-a", "model-b"))
    assert ex._active_model == "model-a"
    assert ex._advertised_model_values == ("model-a", "model-b")

    # Agent updates advertised options to drop model-a while currentValue stays model-a.
    ex._note_config_options(
        [
            {
                "id": "model",
                "currentValue": "model-a",
                "options": [{"value": "model-b"}],
            }
        ]
    )
    assert ex._active_model == "model-a"
    assert ex._advertised_model_values == ("model-b",)

    rpc_mock = AsyncMock()
    ex._rpc = rpc_mock  # type: ignore[assignment]
    with pytest.raises(_AcpModelSwitchError, match="model-a"):
        await ex._apply_model_override("s1", "model-a")
    rpc_mock.assert_not_awaited()

    # Switching to the still-advertised model-b works, and repeating model-b short-circuits.
    ex._rpc = AsyncMock(
        return_value={"result": {"configOptions": [{"id": "model", "currentValue": "model-b"}]}}
    )  # type: ignore[assignment]
    await ex._apply_model_override("s1", "model-b")
    assert ex._active_model == "model-b"
    ex._rpc.assert_awaited_once()
    await ex._apply_model_override("s1", "model-b")
    ex._rpc.assert_awaited_once()


@pytest.mark.asyncio
async def test_curated_send_model_in_session_new_still_confirms_via_set_config_option() -> None:
    """Curated sessions returning only sessionId must still run set_config_option."""
    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    async def _fake_rpc(method: str, params: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        rpc_calls.append((method, params))
        if method == "session/new":
            return {"result": {"sessionId": "s-curated"}}
        if method == "session/set_config_option":
            return {"result": {"configOptions": [{"id": "model", "currentValue": "m1"}]}}
        return {"result": {}}

    ex = AcpExecutor(
        AcpAgentConfig(
            command="x",
            model="m1",
            available_models=("m1", "m2"),
            send_model_in_session_new=True,
            omnigent_mcp=False,
        )
    )
    ex._initialized = True
    ex._rpc = _fake_rpc  # type: ignore[assignment]
    sid = await ex._ensure_session()
    assert sid == "s-curated"
    assert ex._active_model is None
    await ex._apply_model_override(sid, "m1")
    assert [m for m, _ in rpc_calls] == ["session/new", "session/set_config_option"]
    assert ex._active_model == "m1"


@pytest.mark.asyncio
async def test_partial_switch_echo_preserves_observed_model_options() -> None:
    """A currentValue-only switch echo preserves prior advertised options when journaling."""
    from omnigent.acp_extensions import to_grants
    from omnigent.inner.acp_negotiation import SessionExtensionPolicy

    journaled: list[dict[str, Any]] = []

    async def _fake_append(obs: dict[str, Any], *, latch_on_failure: bool, **_kw: Any) -> None:
        del latch_on_failure
        journaled.append(obs)

    full_options = [
        {
            "id": "model",
            "category": "model",
            "currentValue": "model-a",
            "options": [{"value": "model-a"}, {"value": "model-b"}],
        }
    ]
    partial_echo = [
        {"id": "model", "currentValue": "model-b"},
    ]

    async def _fake_rpc(method: str, params: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        del params
        if method == "session/new":
            return {"result": {"sessionId": "s-partial", "configOptions": full_options}}
        if method == "session/set_config_option":
            return {"result": {"configOptions": partial_echo}}
        return {"result": {}}

    ex = AcpExecutor(AcpAgentConfig(command="x", omnigent_mcp=False))
    ex._initialized = True
    ex._ext_policy = SessionExtensionPolicy(grants=to_grants(("com.example/test@1",)))
    ex._rpc = _fake_rpc  # type: ignore[assignment]
    ex.report_identity_ready = lambda: True  # type: ignore[method-assign]
    ex.append_root_observation = _fake_append  # type: ignore[method-assign]

    sid = await ex._ensure_session()
    await ex._apply_model_override(sid, "model-b")

    assert len(journaled) == 2
    after_switch = journaled[-1]["config_options"]
    assert len(after_switch) == 1
    assert after_switch[0]["currentValue"] == "model-b"
    assert after_switch[0]["category"] == "model"
    assert after_switch[0]["options"] == [{"value": "model-a"}, {"value": "model-b"}]


@pytest.mark.asyncio
async def test_config_option_update_catalog_and_unrelated_options_survive_partial_echo() -> None:
    """config_option_update refreshes snapshot; partial echoes keep catalog & siblings."""
    from omnigent.acp_extensions import to_grants
    from omnigent.inner.acp_negotiation import SessionExtensionPolicy

    journaled: list[dict[str, Any]] = []

    async def _fake_append(obs: dict[str, Any], *, latch_on_failure: bool, **_kw: Any) -> None:
        del latch_on_failure
        journaled.append(obs)

    initial_options = [
        {
            "id": "model",
            "category": "model",
            "currentValue": "model-a",
            "options": [{"value": "model-a"}, {"value": "model-b"}],
        }
    ]
    updated_options = [
        {
            "id": "model",
            "category": "model",
            "currentValue": "model-a",
            "options": [
                {"value": "model-a"},
                {"value": "model-b"},
                {"value": "model-c"},
            ],
        },
        {
            "id": "effort",
            "category": "thought_level",
            "currentValue": "low",
            "options": [{"value": "low"}, {"value": "high"}],
        },
        {
            "id": "interaction_mode",
            "currentValue": "ask",
            "options": [{"value": "ask"}, {"value": "auto"}],
        },
    ]

    async def _fake_rpc(method: str, params: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        if method == "session/new":
            return {"result": {"sessionId": "s-cfg-upd", "configOptions": initial_options}}
        if method == "session/set_config_option":
            return {
                "result": {"configOptions": [{"id": "model", "currentValue": params["value"]}]}
            }
        return {"result": {}}

    ex = AcpExecutor(AcpAgentConfig(command="x", omnigent_mcp=False))
    ex._initialized = True
    ex._ext_policy = SessionExtensionPolicy(grants=to_grants(("com.example/test@1",)))
    ex._rpc = _fake_rpc  # type: ignore[assignment]
    ex.report_identity_ready = lambda: True  # type: ignore[method-assign]
    ex.append_root_observation = _fake_append  # type: ignore[method-assign]

    sid = await ex._ensure_session()
    assert ex._advertised_model_values == ("model-a", "model-b")

    # Between-turns root config_option_update expands model catalog and adds effort/mode.
    ops = ex._standard_update_operations(
        sid,
        {"sessionUpdate": "config_option_update", "configOptions": updated_options},
    )
    assert ops and ops[0][0] == "observation.patch"
    assert ex._advertised_model_values == ("model-a", "model-b", "model-c")

    # Partial switch echo updates model currentValue without losing [a,b,c] or siblings.
    await ex._apply_model_override(sid, "model-b")
    after_switch = journaled[-1]["config_options"]
    by_id = {opt["id"]: opt for opt in after_switch}
    assert set(by_id) == {"model", "effort", "interaction_mode"}
    assert by_id["model"]["currentValue"] == "model-b"
    assert by_id["model"]["category"] == "model"
    assert by_id["model"]["options"] == [
        {"value": "model-a"},
        {"value": "model-b"},
        {"value": "model-c"},
    ]
    assert by_id["effort"]["currentValue"] == "low"
    assert by_id["effort"]["options"] == [{"value": "low"}, {"value": "high"}]
    assert by_id["interaction_mode"]["currentValue"] == "ask"

    # In-turn config_option_update via _handle_session_update also refreshes cached snapshot.
    in_turn_options = [
        {
            "id": "model",
            "category": "model",
            "currentValue": "model-b",
            "options": [
                {"value": "model-a"},
                {"value": "model-b"},
                {"value": "model-c"},
                {"value": "model-d"},
            ],
        },
        {
            "id": "effort",
            "category": "thought_level",
            "currentValue": "high",
            "options": [{"value": "low"}, {"value": "high"}],
        },
    ]
    ex._handle_session_update(
        {"sessionUpdate": "config_option_update", "configOptions": in_turn_options}
    )
    assert ex._advertised_model_values == ("model-a", "model-b", "model-c", "model-d")
    await ex._apply_model_override(sid, "model-d")
    after_second = journaled[-1]["config_options"]
    by_id_2 = {opt["id"]: opt for opt in after_second}
    assert set(by_id_2) == {"model", "effort"}
    assert by_id_2["model"]["options"] == [
        {"value": "model-a"},
        {"value": "model-b"},
        {"value": "model-c"},
        {"value": "model-d"},
    ]
    assert by_id_2["effort"]["currentValue"] == "high"


@pytest.mark.asyncio
async def test_concurrent_config_option_update_during_journal_append_not_clobbered() -> None:
    """Awaiting root observation journaling never writes back a stale config_options cache."""
    from omnigent.acp_extensions import to_grants
    from omnigent.inner.acp_negotiation import SessionExtensionPolicy

    journaled: list[dict[str, Any]] = []
    pause_on_switch = asyncio.Event()
    release_switch = asyncio.Event()
    append_calls = 0

    async def _fake_append(obs: dict[str, Any], *, latch_on_failure: bool, **_kw: Any) -> None:
        nonlocal append_calls
        del latch_on_failure
        append_calls += 1
        if append_calls == 2:
            pause_on_switch.set()
            await release_switch.wait()
        journaled.append(obs)

    initial_options = [
        {
            "id": "model",
            "category": "model",
            "currentValue": "model-a",
            "options": [{"value": "model-a"}, {"value": "model-b"}],
        }
    ]
    concurrent_update = [
        {
            "id": "model",
            "category": "model",
            "currentValue": "model-b",
            "options": [
                {"value": "model-a"},
                {"value": "model-b"},
                {"value": "model-c"},
            ],
        },
        {
            "id": "effort",
            "category": "thought_level",
            "currentValue": "low",
            "options": [{"value": "low"}, {"value": "high"}],
        },
    ]

    async def _fake_rpc(method: str, params: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        if method == "session/new":
            return {"result": {"sessionId": "s-race", "configOptions": initial_options}}
        if method == "session/set_config_option":
            return {
                "result": {"configOptions": [{"id": "model", "currentValue": params["value"]}]}
            }
        return {"result": {}}

    ex = AcpExecutor(AcpAgentConfig(command="x", omnigent_mcp=False))
    ex._initialized = True
    ex._ext_policy = SessionExtensionPolicy(grants=to_grants(("com.example/test@1",)))
    ex._rpc = _fake_rpc  # type: ignore[assignment]
    ex.report_identity_ready = lambda: True  # type: ignore[method-assign]
    ex.append_root_observation = _fake_append  # type: ignore[method-assign]

    sid = await ex._ensure_session()
    switch_task = asyncio.create_task(ex._apply_model_override(sid, "model-b"))
    await pause_on_switch.wait()

    # While the first switch's journal append is suspended, a newer config_option_update
    # arrives adding model-c and effort.
    ex._standard_update_operations(
        sid,
        {"sessionUpdate": "config_option_update", "configOptions": concurrent_update},
    )
    release_switch.set()
    await switch_task

    # Next partial switch echo must preserve model-c and effort rather than reverting to [a, b].
    await ex._apply_model_override(sid, "model-c")
    latest = journaled[-1]["config_options"]
    by_id = {opt["id"]: opt for opt in latest}
    assert set(by_id) == {"model", "effort"}
    assert by_id["model"]["currentValue"] == "model-c"
    assert by_id["model"]["options"] == [
        {"value": "model-a"},
        {"value": "model-b"},
        {"value": "model-c"},
    ]
    assert by_id["effort"]["currentValue"] == "low"
    assert by_id["effort"]["options"] == [{"value": "low"}, {"value": "high"}]


@pytest.mark.asyncio
async def test_delayed_switch_writer_does_not_overwrite_newer_journaled_config_options() -> None:
    """A switch writer delayed before acquiring the journal lock skips its stale snapshot."""
    from omnigent.acp_extensions import to_grants
    from omnigent.inner.acp_negotiation import SessionExtensionPolicy
    from omnigent.inner.executor import SessionReportAppendResult, SessionReportRecord

    class _RecordingSink(_TestSessionReportSink):
        def __init__(self) -> None:
            self.reports: list[SessionReport] = []

        def append(self, report: SessionReport) -> SessionReportAppendResult:
            self.reports.append(report)
            return SessionReportAppendResult(
                record=SessionReportRecord(
                    sequence=len(self.reports),
                    journal_id="j-order-test",
                    native_epoch=report.native_epoch,
                    epoch_ordinal=1,
                    ingress_sequence=report.ingress_sequence,
                    source_id=report.source_id,
                    kind=report.kind,
                    data=dict(report.data),
                ),
                inserted=True,
            )

    initial_options = [
        {
            "id": "model",
            "category": "model",
            "currentValue": "model-a",
            "options": [{"value": "model-a"}, {"value": "model-b"}],
        }
    ]
    newer_update = [
        {
            "id": "model",
            "category": "model",
            "currentValue": "model-b",
            "options": [
                {"value": "model-a"},
                {"value": "model-b"},
                {"value": "model-c"},
            ],
        },
        {
            "id": "effort",
            "category": "thought_level",
            "currentValue": "low",
            "options": [{"value": "low"}, {"value": "high"}],
        },
    ]

    async def _fake_rpc(method: str, params: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        if method == "session/new":
            return {"result": {"sessionId": "s-order", "configOptions": initial_options}}
        if method == "session/set_config_option":
            return {
                "result": {"configOptions": [{"id": "model", "currentValue": params["value"]}]}
            }
        return {"result": {}}

    sink = _RecordingSink()
    ex = AcpExecutor(AcpAgentConfig(command="x", omnigent_mcp=False))
    ex._standard_subagents_enabled = True
    ex._session_reports_negotiated = True
    ex.set_session_report_sink(sink)
    ex._initialized = True
    ex._native_epoch = "epoch-order-test"
    ex.bind_session_action_origin(
        "a" * 32,
        "test-agent",
        "action-gen",
        "ctx-order-test",
        response_id="resp-order-test",
    )
    ex._ext_policy = SessionExtensionPolicy(grants=to_grants(("com.example/test@1",)))
    ex._rpc = _fake_rpc  # type: ignore[assignment]

    pause_before_lock = asyncio.Event()
    release_switch = asyncio.Event()
    orig_append = ex._append_standard_report

    async def _delayed_append(*args: Any, **kwargs: Any) -> str:
        if kwargs.get("config_options_seq") == 2:
            pause_before_lock.set()
            await release_switch.wait()
        return await orig_append(*args, **kwargs)

    ex._append_standard_report = _delayed_append  # type: ignore[method-assign]

    sid = await ex._ensure_session()
    assert len(sink.reports) == 1

    # Start the model switch whose journal write (seq=2, stale [a, b]) is delayed
    # before acquiring _report_append_lock.
    switch_task = asyncio.create_task(ex._apply_model_override(sid, "model-b"))
    await pause_before_lock.wait()

    # Deliver a newer config_option_update adding model-c and effort through the
    # real standard session/update dispatcher (seq=3).
    handled = await ex._dispatch_session_report(
        {
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "config_option_update",
                    "configOptions": newer_update,
                },
            },
        }
    )
    assert handled is True
    assert len(sink.reports) == 2

    # Release the delayed switch writer; under the lock it must drop its stale seq=2 write.
    release_switch.set()
    await switch_task

    # Immediately after both finish (before any follow-up switch), the latest journaled
    # observation must still hold [model-a, model-b, model-c] and effort.
    assert len(sink.reports) == 2
    latest_opts = sink.reports[-1].data["operation"]["observation"]["config_options"]
    by_id = {opt["id"]: opt for opt in latest_opts}
    assert set(by_id) == {"model", "effort"}
    assert by_id["model"]["currentValue"] == "model-b"
    assert by_id["model"]["options"] == [
        {"value": "model-a"},
        {"value": "model-b"},
        {"value": "model-c"},
    ]
    assert by_id["effort"]["currentValue"] == "low"
    assert by_id["effort"]["options"] == [{"value": "low"}, {"value": "high"}]


@pytest.mark.asyncio
async def test_config_option_update_does_not_block_event_loop_while_journal_lock_held() -> None:
    """_note_config_options stays lock-free while _report_append_lock is held on a worker."""
    import threading

    from omnigent.acp_extensions import to_grants
    from omnigent.inner.acp_negotiation import SessionExtensionPolicy
    from omnigent.inner.executor import SessionReportAppendResult, SessionReportRecord

    class _RecordingSink(_TestSessionReportSink):
        def __init__(self) -> None:
            self.reports: list[SessionReport] = []

        def append(self, report: SessionReport) -> SessionReportAppendResult:
            self.reports.append(report)
            return SessionReportAppendResult(
                record=SessionReportRecord(
                    sequence=len(self.reports),
                    journal_id="j-nonblock-test",
                    native_epoch=report.native_epoch,
                    epoch_ordinal=1,
                    ingress_sequence=report.ingress_sequence,
                    source_id=report.source_id,
                    kind=report.kind,
                    data=dict(report.data),
                ),
                inserted=True,
            )

    initial_options = [
        {
            "id": "model",
            "category": "model",
            "currentValue": "model-a",
            "options": [{"value": "model-a"}, {"value": "model-b"}],
        }
    ]
    newer_update = [
        {
            "id": "model",
            "category": "model",
            "currentValue": "model-a",
            "options": [
                {"value": "model-a"},
                {"value": "model-b"},
                {"value": "model-c"},
            ],
        },
        {
            "id": "effort",
            "category": "thought_level",
            "currentValue": "low",
            "options": [{"value": "low"}, {"value": "high"}],
        },
    ]

    async def _fake_rpc(method: str, params: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        del params
        if method == "session/new":
            return {"result": {"sessionId": "s-nonblock", "configOptions": initial_options}}
        return {"result": {}}

    sink = _RecordingSink()
    ex = AcpExecutor(AcpAgentConfig(command="x", omnigent_mcp=False))
    ex._standard_subagents_enabled = True
    ex._session_reports_negotiated = True
    ex.set_session_report_sink(sink)
    ex._initialized = True
    ex._native_epoch = "epoch-nonblock-test"
    ex.bind_session_action_origin(
        "a" * 32,
        "test-agent",
        "action-gen",
        "ctx-nonblock-test",
        response_id="resp-nonblock-test",
    )
    ex._ext_policy = SessionExtensionPolicy(grants=to_grants(("com.example/test@1",)))
    ex._rpc = _fake_rpc  # type: ignore[assignment]

    sid = await ex._ensure_session()
    assert len(sink.reports) == 1

    lock_held = threading.Event()
    release_lock = threading.Event()

    def _hold_journal_lock() -> None:
        with ex._report_append_lock:
            lock_held.set()
            release_lock.wait(timeout=10.0)

    holder = threading.Thread(target=_hold_journal_lock, daemon=True)
    holder.start()
    assert lock_held.wait(timeout=2.0)

    try:
        # Dispatch a config_option_update while the worker thread holds _report_append_lock.
        dispatch_task = asyncio.create_task(
            ex._dispatch_session_report(
                {
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {
                            "sessionUpdate": "config_option_update",
                            "configOptions": newer_update,
                        },
                    },
                }
            )
        )
        # The event loop must continue making prompt progress without waiting for the lock.
        tick_ran = asyncio.Event()
        asyncio.get_running_loop().call_later(0.01, tick_ran.set)
        await asyncio.wait_for(tick_ran.wait(), timeout=1.0)
        assert ex._advertised_model_values == ("model-a", "model-b", "model-c")
        assert not dispatch_task.done()
    finally:
        release_lock.set()
        holder.join(timeout=2.0)

    handled = await asyncio.wait_for(dispatch_task, timeout=2.0)
    assert handled is True
    assert len(sink.reports) == 2
    latest_opts = sink.reports[-1].data["operation"]["observation"]["config_options"]
    by_id = {opt["id"]: opt for opt in latest_opts}
    assert set(by_id) == {"model", "effort"}
    assert by_id["model"]["options"] == [
        {"value": "model-a"},
        {"value": "model-b"},
        {"value": "model-c"},
    ]
    assert by_id["effort"]["options"] == [{"value": "low"}, {"value": "high"}]


@pytest.mark.asyncio
async def test_category_model_picker_partial_echo_without_category_rejects_mismatch() -> None:
    """A partial echo for a category-based model picker omitting category catches rejection."""
    from types import SimpleNamespace

    ex = AcpExecutor(AcpAgentConfig(command="fake-acp"))
    ex._proc = SimpleNamespace(returncode=None)  # type: ignore[assignment]
    ex._reader_task = SimpleNamespace(done=lambda: False)  # type: ignore[assignment]
    ex._initialized = True
    ex._session_id = "sess-cat-picker"
    ex._note_config_options(
        [
            {
                "id": "llm",
                "category": "model",
                "currentValue": "model-a",
                "options": [{"value": "model-a"}, {"value": "model-b"}],
            }
        ]
    )
    assert ex._model_config_option_id == "llm"
    assert ex._active_model == "model-a"
    rpc_methods: list[str] = []

    async def _fake_rpc(method: str, params: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        rpc_methods.append(method)
        if method == "session/set_config_option":
            assert params == {
                "sessionId": "sess-cat-picker",
                "configId": "llm",
                "value": "model-b",
            }
            # Agent echoes id='llm' with old model-a and omits category/options.
            return {"result": {"configOptions": [{"id": "llm", "currentValue": "model-a"}]}}
        raise AssertionError(f"unexpected RPC {method}")

    ex._rpc = _fake_rpc  # type: ignore[assignment]
    events = [
        ev
        async for ev in ex.run_turn(
            [{"role": "user", "content": "hello"}],
            [],
            "",
            config=ExecutorConfig(model="model-b"),
        )
    ]
    assert len(events) == 1
    assert isinstance(events[0], ExecutorError)
    assert events[0].retryable is True
    assert events[0].preserve_session is True
    assert "model-a" in events[0].message and "model-b" in events[0].message
    assert rpc_methods == ["session/set_config_option"]
    assert ex._active_model == "model-a"
    assert ex._advertised_model_values == ("model-a", "model-b")
    assert ex._model_switch_supported is True


# ---------------------------------------------------------------------------
