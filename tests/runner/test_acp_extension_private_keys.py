"""Tests for runner/scaffold private ACP extension key transport, relay gating, and recovery."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from omnigent.acp_extensions import (
    ACP_SESSION_SETTINGS_HEADER,
    EXTENSION_RELAY_FEATURE,
)
from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
from omnigent.inner.acp_standard_subagents import REPORT_FEATURES
from omnigent.runner import create_runner_app
from omnigent.runner.session_init_protocol import (
    SESSION_INIT_PROTOCOL_VERSION,
    RunnerSessionInitEnvelope,
    RunnerSessionInitSnapshot,
)
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter, InnerExecutorError
from omnigent.runtime.harnesses._scaffold import MessageEvent, TurnContext
from omnigent.runtime.harnesses.session_reports import SessionReportJournal
from omnigent.server.acp_session_settings import attach_runner_body_acp_settings
from omnigent.spec.types import AgentSpec, ExecutorSpec
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore
from tests.runner.conftest import _FakeProcessManager, _runner_client, _ScriptedHarnessClient
from tests.runner.helpers import NullServerClient


class _RelayInfoServerClient(NullServerClient):
    """Fake server client exposing configurable /v1/info relay version and session history."""

    def __init__(self, *, relay_version: int, history_items: list[dict[str, Any]] | None = None):
        super().__init__()
        self.relay_version = relay_version
        self.history_items = list(history_items or [])

    async def get(self, url: str, **_kwargs: Any) -> httpx.Response:
        request = httpx.Request("GET", f"http://server{url}")
        if url == "/v1/info":
            return httpx.Response(
                200,
                json={
                    "background_work_reporting": True,
                    "acp_session_reporting_version": 3,
                    "acp_extension_relay_version": self.relay_version,
                },
                request=request,
            )
        if url.split("?", 1)[0].endswith("/items"):
            return httpx.Response(
                200,
                json={"data": self.history_items, "has_more": False},
                request=request,
            )
        if url.split("?", 1)[0].endswith("/child_sessions"):
            return httpx.Response(
                200, json={"data": [], "has_more": False, "last_id": None}, request=request
            )
        if url.split("?", 1)[0].endswith("/acp_session_associations"):
            return httpx.Response(
                200,
                json={"data": [], "first_id": None, "last_id": None, "has_more": False},
                request=request,
            )
        if url.split("?", 1)[0].endswith("/action-origins"):
            return httpx.Response(200, json={"origins": []}, request=request)
        return await super().get(url, **_kwargs)

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        request = httpx.Request("POST", f"http://server{url}")
        if url.endswith("/bind"):
            from tests.runner.test_acp_session_actions import _complete_action_origin_bind_result

            session_id = url.split("/v1/sessions/", 1)[1].split("/", 1)[0]
            return httpx.Response(
                200, json=_complete_action_origin_bind_result(session_id), request=request
            )
        if url.endswith(("/settle", "/discard")):
            return httpx.Response(200, json={"settled": True}, request=request)
        if "/acp_session_reports" in url or "/background_work" in url or url.endswith("/events"):
            return httpx.Response(200, json={"ok": True}, request=request)
        return await super().post(url, **kwargs)


class _ReportCapableProcessManager(_FakeProcessManager):
    """Fake process manager that tracks session-report opt-in generations."""

    def __init__(self, harness_client: Any) -> None:
        super().__init__(harness_client)
        self._report_generations: dict[str, str] = {}

    async def set_session_report_opt_in(self, session_id: str, enabled: bool) -> None:
        if enabled:
            self._report_generations[session_id] = "sub-gen-1"
        else:
            self._report_generations.pop(session_id, None)

    def get_session_report_subscriber_generation(self, session_id: str) -> str | None:
        return self._report_generations.get(session_id)

    def get_session_report_runtime_incarnation(self, session_id: str) -> int | None:
        return 1 if session_id in self._report_generations else None

    def note_activity(self, session_id: str) -> None:
        del session_id


class _ReportingHarnessClient(_ScriptedHarnessClient):
    """Scripted harness client serving /reports/capabilities with EXTENSION_RELAY_FEATURE."""

    def __init__(self, sse_frames: list[str], *, stream_finished: asyncio.Event | None = None):
        super().__init__(sse_frames, stream_finished=stream_finished)

    async def get(
        self, url: str, *, params: Mapping[str, Any] | None = None, timeout: Any = None
    ) -> httpx.Response:
        del timeout
        request = httpx.Request("GET", f"http://harness{url}")
        if url.endswith("/reports/capabilities"):
            return httpx.Response(
                200,
                json={
                    "protocol": "acp-session-reports",
                    "version": 3,
                    "features": sorted({*REPORT_FEATURES, EXTENSION_RELAY_FEATURE}),
                    "subscriber_generation": "sub-gen-1",
                    "journal_id": "a" * 32,
                    "native_epoch": None,
                    "epoch_ordinal": None,
                    "acknowledged_sequence": 0,
                    "highest_sequence": 0,
                    "source_status": {"state": "starting", "prompt_started": False},
                },
                request=request,
            )
        if url.endswith("/reports"):
            await asyncio.sleep(0.02)
            return httpx.Response(
                200,
                json={
                    "protocol": "acp-session-reports",
                    "version": 3,
                    "subscriber_generation": "sub-gen-1",
                    "features": sorted({*REPORT_FEATURES, EXTENSION_RELAY_FEATURE}),
                    "records": [],
                    "highest_sequence": 0,
                    "exposed_through": 0,
                    "more": False,
                    "source_status": {"state": "starting", "prompt_started": False},
                },
                request=request,
            )
        if url.endswith("/actions"):
            from omnigent.inner.acp_standard_subagents import (
                ACTION_FEATURES,
                ACTION_PROTOCOL,
                ACTION_PROTOCOL_VERSION,
            )

            if isinstance(params, Mapping) and params.get("wait_ms"):
                await asyncio.sleep(0.02)
            return httpx.Response(
                200,
                json={
                    "protocol": ACTION_PROTOCOL,
                    "version": ACTION_PROTOCOL_VERSION,
                    "generation": "sub-gen-1",
                    "features": sorted(ACTION_FEATURES),
                    "actions": [],
                },
                request=request,
            )
        return httpx.Response(200, json={}, request=request)


def _write_demo_acp_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AgentSpec:
    monkeypatch.setenv("OMNIGENT_CONFIG_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "acp": {
                    "agents": [
                        {
                            "name": "Demo",
                            "command": "demo acp",
                            "acp_extensions": ["com.example/demo@1"],
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    return AgentSpec(
        spec_version=1,
        name="demo",
        executor=ExecutorSpec(type="omnigent", config={"harness": "acp:demo"}),
    )


def test_message_event_pops_private_acp_keys_onto_request() -> None:
    event = MessageEvent(
        type="message",
        role="user",
        content="hello",
        model="demo",
        _omnigent_acp_extensions=["com.example/demo@1"],
        _omnigent_acp_initial_config_options={"mode": "supervised"},
    )
    req = event.to_create_request()
    assert req._acp_extensions == ("com.example/demo@1",)
    assert req._acp_initial_config_options == {"mode": "supervised"}
    assert "_omnigent_acp_extensions" not in (req.model_extra or {})
    assert "_omnigent_acp_initial_config_options" not in (req.model_extra or {})


def test_message_event_ignores_malformed_private_keys() -> None:
    event = MessageEvent(
        type="message",
        role="user",
        content="hello",
        model="demo",
        _omnigent_acp_extensions="not-a-list",
        _omnigent_acp_initial_config_options=["not-a-dict"],
    )
    req = event.to_create_request()
    assert req._acp_extensions is None
    assert req._acp_initial_config_options is None


@pytest.mark.asyncio
async def test_attach_runner_body_strips_client_spoof_and_sets_auth_header(db_uri: str) -> None:
    store = SqlAlchemyConversationStore(db_uri)
    plain_conv = store.create_conversation()
    body = {
        "_omnigent_acp_extensions": ["com.evil/spoof@1"],
        "_omnigent_acp_initial_config_options": {"k": "v"},
    }
    hdrs = await attach_runner_body_acp_settings(body, store, plain_conv.id)
    assert "_omnigent_acp_extensions" not in body
    assert "_omnigent_acp_initial_config_options" not in body
    assert hdrs is None

    opted_conv = store.create_conversation(
        acp_session_settings={"extensions": ["com.example/demo@1"], "config_desired": {}},
    )
    hdrs2 = await attach_runner_body_acp_settings(body, store, opted_conv.id)
    assert body["_omnigent_acp_extensions"] == ["com.example/demo@1"]
    assert body["_omnigent_acp_initial_config_options"] == {}
    assert hdrs2 == {ACP_SESSION_SETTINGS_HEADER: "1"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("relay_version", "env_kill", "expect_relay_feature"),
    [
        (0, None, False),
        (1, "0", False),
        (1, None, True),
    ],
)
async def test_runner_gates_relay_feature_from_info_and_kill_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    relay_version: int,
    env_kill: str | None,
    expect_relay_feature: bool,
) -> None:
    if env_kill is None:
        monkeypatch.delenv("OMNIGENT_ACP_EXTENSION_RELAY", raising=False)
    else:
        monkeypatch.setenv("OMNIGENT_ACP_EXTENSION_RELAY", env_kill)

    from omnigent.runner.native.orchestration import ResolvedSpec

    _write_demo_acp_config(tmp_path, monkeypatch)
    spec = AgentSpec(
        spec_version=1,
        name="test-agent",
        executor=ExecutorSpec(type="omnigent", config={"harness": "acp:gemini-test"}),
    )
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "acp": {
                    "agents": [
                        {
                            "name": "Gemini Test",
                            "command": "demo acp",
                            "acp_extensions": ["com.example/demo@1"],
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    async def resolve(_agent_id: str, _session_id: str | None = None) -> ResolvedSpec:
        return ResolvedSpec(
            spec=spec,
            workdir=None,
            bundle_location="captured-bundle.tar.gz",
            operator_authored=False,
            effective_spec_digest="captured-spec-digest",
            operator_environment_digest="captured-environment-digest",
            mcp_selection_snapshot={},
        )

    harness = _ReportingHarnessClient(
        [
            'event: response.completed\ndata: {"type":"response.completed",'
            '"response":{"id":"resp-1","status":"completed"}}\n\n'
        ]
    )
    manager = _ReportCapableProcessManager(harness)
    app = create_runner_app(
        process_manager=manager,
        spec_resolver=resolve,
        server_client=_RelayInfoServerClient(relay_version=relay_version),
    )
    envelope = RunnerSessionInitEnvelope(
        protocol_version=SESSION_INIT_PROTOCOL_VERSION,
        server_version="0.0.0.dev0",
        session_id="sess_relay_gate",
        agent_id="agent-1",
        sub_agent_name=None,
        snapshot=RunnerSessionInitSnapshot(created_at=0, updated_at=0),
        acp_report_connection_attempt_id="conn-1",
    )
    async with _runner_client(app) as client:
        init_resp = await client.post(
            "/v1/sessions",
            json={
                "session_id": "sess_relay_gate",
                "agent_id": "agent-1",
                "session_init": envelope.model_dump(mode="json"),
                "_omnigent_acp_extensions": ["com.example/demo@1"],
            },
        )
        assert init_resp.status_code == 201, init_resp.text

        # Send an unauthenticated event with spoofed private keys; runner strips them.
        # Include an action origin token so the unchanged report+action gate is satisfied.
        spoof_resp = await client.post(
            "/v1/sessions/sess_relay_gate/events?stream=true",
            json={
                "type": "message",
                "role": "user",
                "agent_id": "agent-1",
                "caller_user_id": "alice@example.com",
                "content": [{"type": "input_text", "text": "hello"}],
                "_omnigent_action_origin_token": "0" * 32,
                "_omnigent_acp_extensions": ["com.evil/spoof@1"],
                "_omnigent_acp_initial_config_options": {"spoof": "1"},
            },
        )
        assert spoof_resp.status_code == 200, spoof_resp.text
        assert harness.posted_bodies
        sent = harness.posted_bodies[-1]
        assert "_omnigent_acp_extensions" not in sent
        assert "_omnigent_acp_initial_config_options" not in sent
        features = sent.get("_omnigent_acp_report_features", [])
        assert (EXTENSION_RELAY_FEATURE in features) is expect_relay_feature

        # Without an action origin token (report+action gate unmet), relay feature is omitted.
        no_action_resp = await client.post(
            "/v1/sessions/sess_relay_gate/events?stream=true",
            json={
                "type": "message",
                "role": "user",
                "agent_id": "agent-1",
                "content": [{"type": "input_text", "text": "no-action"}],
            },
        )
        assert no_action_resp.status_code == 200, no_action_resp.text
        assert "_omnigent_acp_report_features" not in harness.posted_bodies[-1]
        await client.delete("/v1/sessions/sess_relay_gate")


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery_mode", ["history_resume", "recovery_prompt"])
async def test_runner_recovery_preserves_acp_extensions_and_triggers_continuity_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recovery_mode: str,
) -> None:
    monkeypatch.delenv("OMNIGENT_ACP_EXTENSION_RELAY", raising=False)
    spec = _write_demo_acp_config(tmp_path, monkeypatch)

    async def resolve(_agent_id: str, _session_id: str | None = None) -> AgentSpec:
        return spec

    stream_done = asyncio.Event()
    harness = _ReportingHarnessClient(
        [
            'event: response.completed\ndata: {"type":"response.completed",'
            '"response":{"id":"resp-rec","status":"completed"}}\n\n'
        ],
        stream_finished=stream_done,
    )
    manager = _FakeProcessManager(harness)
    history_items = (
        [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "prior turn"}],
            }
        ]
        if recovery_mode == "history_resume"
        else []
    )
    app = create_runner_app(
        process_manager=manager,
        spec_resolver=resolve,
        server_client=_RelayInfoServerClient(relay_version=1, history_items=history_items),
    )
    envelope = RunnerSessionInitEnvelope(
        protocol_version=SESSION_INIT_PROTOCOL_VERSION,
        server_version="0.0.0.dev0",
        session_id="sess_rec",
        agent_id="agent-1",
        sub_agent_name=None,
        snapshot=RunnerSessionInitSnapshot(created_at=0, updated_at=0),
        resume_interrupted_turn=(recovery_mode == "recovery_prompt"),
        recovery_id=("rec-1" if recovery_mode == "recovery_prompt" else None),
    )
    init_body: dict[str, Any] = {
        "session_id": "sess_rec",
        "agent_id": "agent-1",
        "session_init": envelope.model_dump(mode="json"),
        "_omnigent_acp_extensions": ["com.example/demo@1"],
        "_omnigent_acp_initial_config_options": {"mode": "supervised"},
    }

    async with _runner_client(app) as client:
        resp = await client.post("/v1/sessions", json=init_body)
        assert resp.status_code == 201, resp.text
        await asyncio.wait_for(stream_done.wait(), timeout=5.0)
        await client.delete("/v1/sessions/sess_rec")

    assert harness.posted_bodies
    recovery_event = harness.posted_bodies[-1]
    assert recovery_event.get("_omnigent_acp_extensions") == ["com.example/demo@1"]
    assert recovery_event.get("_omnigent_acp_initial_config_options") == {"mode": "supervised"}

    # Feed the exact runner-dispatched recovery event into an ExecutorAdapter whose
    # durable SessionReportJournal already has a bound epoch: continuity guard MUST
    # fail with acp_extension_session_lost before starting a fresh session/new.
    journal = SessionReportJournal(
        "sess_rec",
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / f"journal_{recovery_mode}",
    )
    journal.acquire_owner()
    journal.begin_native_epoch("ep-1")
    journal.bind_native_session("ep-1", "native-1")

    adapter = ExecutorAdapter(
        lambda: AcpExecutor(
            AcpAgentConfig(command="demo acp", acp_extensions=("com.example/demo@1",)),
            cwd=str(tmp_path),
        ),
        harness_label="ACP",
        session_report_protocol="acp-session-reports",
        session_report_server_identity="srv-1",
        session_report_subscriber_generation="sub-1",
        session_report_root=tmp_path / f"journal_{recovery_mode}",
    )
    adapter._session_report_journal = journal
    adapter._session_report_conversation_id = "sess_rec"

    req = MessageEvent.model_validate(recovery_event).to_create_request()
    ctx = TurnContext(
        response_id="resp_rec_2",
        session_id="sess_rec",
        event_queue=asyncio.Queue(),
        cancelled=asyncio.Event(),
    )
    with pytest.raises(InnerExecutorError) as exc_info:
        await adapter.run_turn(req, ctx)
    assert exc_info.value.code == "acp_extension_session_lost"


@pytest.mark.asyncio
async def test_rebind_init_and_reconnect_catch_up_preserve_acp_extensions_and_fail_closed(
    tmp_path: Path,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from omnigent.acp_extensions import (
        apply_runner_acp_settings,
        cache_runner_acp_settings,
    )
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
    from omnigent.runtime.harnesses.session_reports import SessionReportJournal
    from omnigent.server.acp_session_settings import post_runner_session_init

    store = SqlAlchemyConversationStore(db_uri)
    conv = store.create_conversation(
        acp_session_settings={
            "extensions": ["com.example/demo@1"],
            "config_desired": {"mode": "supervised"},
        }
    )

    captured: list[dict[str, Any]] = []

    class _FakeInitClient:
        async def post(self, path: str, *, json: dict[str, Any], timeout: float = 10.0) -> Any:
            captured.append(dict(json))
            return httpx.Response(201, json={"session_id": conv.id})

    # Rebind POST /v1/sessions attaches persisted ACP settings onto the init payload.
    init_payload: dict[str, Any] = {"session_id": conv.id, "agent_id": "agent-1"}
    resp = await post_runner_session_init(
        _FakeInitClient(), store, conv.id, "/v1/sessions", json=init_payload, timeout=10.0
    )
    assert resp.status_code == 201
    assert captured[0]["_omnigent_acp_extensions"] == ["com.example/demo@1"]
    assert captured[0]["_omnigent_acp_initial_config_options"] == {"mode": "supervised"}

    # Runner caches settings from rebind init and re-attaches them to a reconnect catch-up turn.
    cache: dict[str, dict[str, Any]] = {}
    cache_runner_acp_settings(cache, conv.id, captured[0])
    catch_up_body: dict[str, Any] = {
        "agent_id": "agent-1",
        "model": "agent-1",
        "browser_renderer_available": False,
    }
    apply_runner_acp_settings(catch_up_body, cache, conv.id)
    assert catch_up_body["_omnigent_acp_extensions"] == ["com.example/demo@1"]
    assert catch_up_body["_omnigent_acp_initial_config_options"] == {"mode": "supervised"}

    # Passing the recovered catch-up turn to ExecutorAdapter with an already-bound journal
    # fails closed with acp_extension_session_lost instead of silently spawning a plain session.
    from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
    from omnigent.runtime.harnesses._executor_adapter import InnerExecutorError
    from omnigent.runtime.harnesses._scaffold import TurnContext

    journal = SessionReportJournal(
        conv.id,
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / "journal_catchup",
    )
    journal.acquire_owner()
    journal.begin_native_epoch("ep-1")
    journal.bind_native_session(native_epoch="ep-1", native_session_id="native-1")
    adapter = ExecutorAdapter(
        lambda: AcpExecutor(
            AcpAgentConfig(command="demo acp", acp_extensions=("com.example/demo@1",)),
            cwd=str(tmp_path),
        ),
        harness_label="ACP",
        session_report_protocol="acp-session-reports",
        session_report_server_identity="srv-1",
        session_report_subscriber_generation="sub-1",
        session_report_root=tmp_path / "journal_catchup",
    )
    adapter._session_report_journal = journal
    adapter._session_report_conversation_id = conv.id
    req = MessageEvent(
        type="message",
        role="user",
        content="catch-up message",
        model="demo",
        _omnigent_acp_extensions=catch_up_body["_omnigent_acp_extensions"],
        _omnigent_acp_initial_config_options=catch_up_body["_omnigent_acp_initial_config_options"],
        _omnigent_acp_report_features=[*REPORT_FEATURES, EXTENSION_RELAY_FEATURE],
    ).to_create_request()
    ctx = TurnContext(
        response_id="resp_catchup",
        session_id=conv.id,
        event_queue=asyncio.Queue(),
        cancelled=asyncio.Event(),
    )
    with pytest.raises(InnerExecutorError) as exc_info:
        await adapter.run_turn(req, ctx)
    assert exc_info.value.code == "acp_extension_session_lost"
