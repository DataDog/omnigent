"""Tests for runner/scaffold private ACP extension key transport, relay gating, and recovery."""

from __future__ import annotations

import asyncio
import json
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
from omnigent.runner import app as runner_app_module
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


@pytest.fixture(autouse=True)
def _isolate_runner_session_histories() -> Any:
    """Prevent test sessions from leaking in module-level ``_session_histories_ref``."""
    before = set(runner_app_module._session_histories_ref)
    try:
        yield
    finally:
        for sid in set(runner_app_module._session_histories_ref) - before:
            runner_app_module._session_histories_ref.pop(sid, None)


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
        self.fail_next_get_client_oserrors = 0
        self.delay_next_get_client_s = 0.0
        self.injected_get_client_oserrors = 0
        self.get_client_cancelled = False
        self.stream_get_client_calls = 0
        self.track_stream_get_client = False

    async def get_client(
        self,
        session_id: str,
        harness: str,
        env: dict[str, str] | None = None,
    ) -> Any:
        if self.track_stream_get_client:
            self.stream_get_client_calls += 1
        if self.delay_next_get_client_s > 0:
            delay = self.delay_next_get_client_s
            self.delay_next_get_client_s = 0.0
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                self.get_client_cancelled = True
                raise
        if self.fail_next_get_client_oserrors > 0:
            self.fail_next_get_client_oserrors -= 1
            self.injected_get_client_oserrors += 1
            raise OSError("transient stream-phase harness spawn failure")
        return await super().get_client(session_id, harness, env=env)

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
    """Drive real PATCH rebind -> runner /v1/sessions -> catch_up_scan and continuity guard."""
    from unittest.mock import AsyncMock

    import omnigent.server.routes.sessions as sessions_module
    import omnigent.server.routes.sessions.routes_core as routes_core
    from omnigent.db.utils import generate_agent_id
    from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
    from omnigent.runner.app import _session_histories_ref
    from omnigent.runtime.agent_cache import AgentCache
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter, InnerExecutorError
    from omnigent.runtime.harnesses._scaffold import TurnContext
    from omnigent.runtime.harnesses.session_reports import SessionReportJournal
    from omnigent.server.app import create_app
    from omnigent.stores.agent_store.sqlalchemy_store import SqlAlchemyAgentStore
    from omnigent.stores.artifact_store.local import LocalArtifactStore
    from omnigent.stores.comment_store.sqlalchemy_store import SqlAlchemyCommentStore
    from omnigent.stores.file_store.sqlalchemy_store import SqlAlchemyFileStore

    _write_demo_acp_config(tmp_path, monkeypatch)
    artifact_store = LocalArtifactStore(str(tmp_path / "artifacts"))
    agent_store = SqlAlchemyAgentStore(db_uri)
    store = SqlAlchemyConversationStore(db_uri)
    server_app = create_app(
        agent_store=agent_store,
        file_store=SqlAlchemyFileStore(db_uri),
        conversation_store=store,
        artifact_store=artifact_store,
        agent_cache=AgentCache(artifact_store=artifact_store, cache_dir=tmp_path / "cache"),
        comment_store=SqlAlchemyCommentStore(db_uri),
    )
    agent_id = generate_agent_id()
    agent_store.create(agent_id, name="demo-rebind", bundle_location=f"{agent_id}/bundle.tar.gz")
    conv = store.create_conversation(
        agent_id=agent_id,
        runner_id="runner_old",
        acp_session_settings={
            "extensions": ["com.example/demo@1"],
            "config_desired": {"mode": "supervised"},
        },
    )

    spec = AgentSpec(
        spec_version=1,
        name="demo-rebind",
        executor=ExecutorSpec(type="omnigent", config={"harness": "acp:demo"}),
    )

    async def resolve(_agent_id: str, _session_id: str | None = None) -> AgentSpec:
        return spec

    class _CatchUpServerClient(_RelayInfoServerClient):
        class _Resp:
            def __init__(self, payload: dict[str, Any]) -> None:
                self.status_code = 200
                self._payload = payload
                self.text = json.dumps(payload)

            def json(self) -> dict[str, Any]:
                return self._payload

            def raise_for_status(self) -> None:
                return None

        async def get(self, url: str, **kwargs: Any) -> Any:
            if url.rstrip("/").endswith("/items"):
                return self._Resp(
                    {
                        "data": [
                            {
                                "id": "item_prev",
                                "type": "message",
                                "data": {
                                    "role": "user",
                                    "content": [{"type": "input_text", "text": "prev"}],
                                },
                            },
                            {
                                "id": "item_catchup",
                                "type": "message",
                                "data": {
                                    "role": "user",
                                    "content": [{"type": "input_text", "text": "catch-up"}],
                                },
                            },
                        ],
                        "has_more": False,
                    }
                )
            if url.rstrip("/").endswith(conv.id):
                return self._Resp(
                    {"agent_id": agent_id, "created_at": 0, "workspace": str(tmp_path)}
                )
            return await super().get(url, **kwargs)

    catchup_stream_done = asyncio.Event()
    harness = _ReportingHarnessClient(
        [
            'event: response.completed\ndata: {"type":"response.completed",'
            '"response":{"id":"resp-catchup","status":"completed"}}\n\n'
        ],
        stream_finished=catchup_stream_done,
    )
    manager = _ReportCapableProcessManager(harness)
    runner_app = create_runner_app(
        process_manager=manager,
        spec_resolver=resolve,
        server_client=_CatchUpServerClient(relay_version=1),
    )

    captured_rebind_init: list[dict[str, Any]] = []

    async with _runner_client(runner_app) as runner_http:

        class _RecordingForwardRunnerClient:
            async def post(
                self, path: str, *, json: dict[str, Any], timeout: float = 10.0
            ) -> httpx.Response:
                captured_rebind_init.append(dict(json))
                return await runner_http.post(path, json=json, timeout=timeout)

        monkeypatch.setattr(
            sessions_module,
            "_registered_runner_id",
            lambda _router, runner_id, **_kwargs: runner_id,
        )
        monkeypatch.setattr(
            routes_core,
            "_get_runner_client",
            AsyncMock(return_value=_RecordingForwardRunnerClient()),
        )
        monkeypatch.setattr(routes_core, "_ensure_runner_relay_ready", AsyncMock())
        monkeypatch.setattr(
            server_app.state.runner_session_initializer,
            "prepare_report_connection_attempt",
            AsyncMock(return_value="conn-1"),
        )

        # 1. Drive real PATCH /v1/sessions/{id} rebind route -> real runner POST /v1/sessions.
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server_app), base_url="http://server"
        ) as server_http:
            rebind_resp = await server_http.patch(
                f"/v1/sessions/{conv.id}",
                json={"runner_id": "runner_rebound"},
            )
        assert rebind_resp.status_code == 200, rebind_resp.text
        assert len(captured_rebind_init) == 1
        assert captured_rebind_init[0]["_omnigent_acp_extensions"] == ["com.example/demo@1"]
        assert captured_rebind_init[0]["_omnigent_acp_initial_config_options"] == {
            "mode": "supervised"
        }

        # 2. Drive real app.state.catch_up_scan() after reconnect with a trailing user item.
        _session_histories_ref[conv.id] = [
            {"role": "user", "content": [{"type": "input_text", "text": "prev"}]}
        ]
        try:
            await runner_app.state.catch_up_scan()
            await asyncio.wait_for(catchup_stream_done.wait(), timeout=5.0)
        finally:
            await runner_http.delete(f"/v1/sessions/{conv.id}")
            _session_histories_ref.pop(conv.id, None)

    assert harness.posted_bodies, "catch_up_scan did not dispatch a harness turn"
    sent = harness.posted_bodies[-1]
    assert sent["_omnigent_acp_extensions"] == ["com.example/demo@1"]
    assert sent["_omnigent_acp_initial_config_options"] == {"mode": "supervised"}

    # 3. Feed that exact catch-up harness payload into ExecutorAdapter with a bound journal:
    # must fail closed with acp_extension_session_lost without ever calling session/new.
    journal = SessionReportJournal(
        conv.id,
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / "journal_catchup",
    )
    journal.acquire_owner()
    journal.begin_native_epoch("ep-1")
    journal.bind_native_session(native_epoch="ep-1", native_session_id="native-1")
    session_new_called = False

    def _make_executor() -> AcpExecutor:
        executor = AcpExecutor(
            AcpAgentConfig(command="demo acp", acp_extensions=("com.example/demo@1",)),
            cwd=str(tmp_path),
        )

        async def _forbid_new_session(*_args: Any, **_kwargs: Any) -> Any:
            nonlocal session_new_called
            session_new_called = True
            raise AssertionError("session/new must not be called")

        executor._new_session_attempt = _forbid_new_session  # type: ignore[method-assign]
        return executor

    adapter = ExecutorAdapter(
        _make_executor,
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
        content="catch-up",
        model="demo",
        _omnigent_acp_extensions=sent["_omnigent_acp_extensions"],
        _omnigent_acp_initial_config_options=sent["_omnigent_acp_initial_config_options"],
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
    assert not session_new_called


@pytest.mark.asyncio
async def test_runner_returns_503_on_live_model_switch_probe_error_without_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LiveModelSwitchProbeError surfaces cleanly as HTTP 503 without forwarding a prompt."""
    from omnigent.runner.native.orchestration import ResolvedSpec
    from omnigent.runtime.harnesses.process_manager import LiveModelSwitchProbeError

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

    harness = _ReportingHarnessClient([])

    class _ProbeErrorManager(_ReportCapableProcessManager):
        def __init__(self, harness_client: Any) -> None:
            super().__init__(harness_client)
            self.fail_next_get_client = False

        async def get_client(self, conversation_id: str, harness: str, env: Any = None) -> Any:
            if self.fail_next_get_client:
                raise LiveModelSwitchProbeError(
                    "ACP model-switch probe failed for opted session; retry without respawning."
                )
            return await super().get_client(conversation_id, harness, env)

    manager = _ProbeErrorManager(harness)
    app = create_runner_app(
        process_manager=manager,
        spec_resolver=resolve,
        server_client=_RelayInfoServerClient(relay_version=1),
    )
    envelope = RunnerSessionInitEnvelope(
        protocol_version=SESSION_INIT_PROTOCOL_VERSION,
        server_version="0.0.0.dev0",
        session_id="sess_probe_err",
        agent_id="agent-1",
        sub_agent_name=None,
        snapshot=RunnerSessionInitSnapshot(created_at=0, updated_at=0),
        acp_report_connection_attempt_id="conn-1",
    )
    async with _runner_client(app) as client:
        init_resp = await client.post(
            "/v1/sessions",
            json={
                "session_id": "sess_probe_err",
                "agent_id": "agent-1",
                "session_init": envelope.model_dump(mode="json"),
                "_omnigent_acp_extensions": ["com.example/demo@1"],
            },
        )
        assert init_resp.status_code == 201, init_resp.text
        manager.fail_next_get_client = True

        turn_resp = await client.post(
            "/v1/sessions/sess_probe_err/events?stream=true",
            json={
                "type": "message",
                "role": "user",
                "agent_id": "agent-1",
                "caller_user_id": "alice@example.com",
                "content": [{"type": "input_text", "text": "hello"}],
                "_omnigent_action_origin_token": "0" * 32,
            },
        )
        assert turn_resp.status_code == 503, turn_resp.text
        payload = turn_resp.json()
        assert payload["error"] == "harness_spawn_failed"
        assert "detail" in payload
    assert getattr(manager, "acp_opted_sessions", {}).get("sess_probe_err") is True
    assert harness.posted_bodies == []


async def _drain_origin_cleanup_tasks(session_id: str) -> None:
    """Wait for post-turn background ACP action-origin cleanup tasks to finish."""
    target_name = f"acp-action-origin-cleanup:{session_id}"
    await asyncio.sleep(0)
    tasks = [t for t in asyncio.all_tasks() if t.get_name() == target_name and not t.done()]
    if tasks:
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5.0)


class _FlakyCapabilitiesHarnessClient(_ReportingHarnessClient):
    """Reporting harness client that can inject ReadErrors or delays on /reports/capabilities."""

    def __init__(self, sse_frames: list[str]) -> None:
        super().__init__(sse_frames)
        self.fail_next_capabilities = 0
        self.delay_next_capabilities_s = 0.0
        self.injected_read_errors = 0
        self.capabilities_cancelled = False
        self.poll_parked = asyncio.Event()
        self.release_poll = asyncio.Event()

    async def get(
        self, url: str, *, params: Mapping[str, Any] | None = None, timeout: Any = None
    ) -> httpx.Response:
        if url.endswith("/reports/capabilities"):
            if self.fail_next_capabilities > 0:
                self.fail_next_capabilities -= 1
                self.injected_read_errors += 1
                raise httpx.ReadError("stale keep-alive connection reset")
            if self.delay_next_capabilities_s > 0:
                delay_s = self.delay_next_capabilities_s
                self.delay_next_capabilities_s = 0.0
                try:
                    await asyncio.sleep(delay_s)
                except asyncio.CancelledError:
                    self.capabilities_cancelled = True
                    raise
        if url.endswith("/reports"):
            self.poll_parked.set()
            await self.release_poll.wait()
        return await super().get(url, params=params, timeout=timeout)


@pytest.mark.asyncio
async def test_report_subscriber_refresh_retries_transient_read_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient httpx.ReadError in refresh_delivery_owner retries instead of failing fatally."""
    from omnigent.runner.native.orchestration import ResolvedSpec

    _write_demo_acp_config(tmp_path, monkeypatch)
    spec = AgentSpec(
        spec_version=1,
        name="demo",
        executor=ExecutorSpec(type="omnigent", config={"harness": "acp:demo"}),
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

    harness = _FlakyCapabilitiesHarnessClient(
        [
            'event: response.completed\ndata: {"type":"response.completed",'
            '"response":{"id":"resp-1","status":"completed"}}\n\n'
        ]
    )
    manager = _ReportCapableProcessManager(harness)
    app = create_runner_app(
        process_manager=manager,
        spec_resolver=resolve,
        server_client=_RelayInfoServerClient(relay_version=1),
    )
    session_id = "sess_refresh_retry"
    envelope = RunnerSessionInitEnvelope(
        protocol_version=SESSION_INIT_PROTOCOL_VERSION,
        server_version="0.0.0.dev0",
        session_id=session_id,
        agent_id="agent-1",
        sub_agent_name=None,
        snapshot=RunnerSessionInitSnapshot(created_at=0, updated_at=0),
        acp_report_connection_attempt_id="conn-1",
    )
    turn_headers = {ACP_SESSION_SETTINGS_HEADER: "1"}
    turn_body = {
        "type": "message",
        "role": "user",
        "agent_id": "agent-1",
        "caller_user_id": "alice@example.com",
        "content": [{"type": "input_text", "text": "hello"}],
        "_omnigent_action_origin_token": "0" * 32,
        "_omnigent_acp_extensions": ["com.example/demo@1"],
    }

    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber

    refresh_calls = 0
    original_refresh = AcpSessionReportSubscriber.refresh_delivery_owner

    async def _counting_refresh(
        self: AcpSessionReportSubscriber,
        connection_admission_id: str,
        runtime_incarnation: int,
    ) -> None:
        nonlocal refresh_calls
        refresh_calls += 1
        await original_refresh(self, connection_admission_id, runtime_incarnation)

    monkeypatch.setattr(AcpSessionReportSubscriber, "refresh_delivery_owner", _counting_refresh)

    async with _runner_client(app) as client:
        try:
            init_resp = await client.post(
                "/v1/sessions",
                json={
                    "session_id": session_id,
                    "agent_id": "agent-1",
                    "session_init": envelope.model_dump(mode="json"),
                    "_omnigent_acp_extensions": ["com.example/demo@1"],
                },
            )
            assert init_resp.status_code == 201, init_resp.text

            turn1 = await client.post(
                f"/v1/sessions/{session_id}/events?stream=true",
                headers=turn_headers,
                json=turn_body,
            )
            assert turn1.status_code == 200, turn1.text
            assert len(harness.posted_bodies) == 1
            await asyncio.wait_for(harness.poll_parked.wait(), timeout=5.0)
            await _drain_origin_cleanup_tasks(session_id)
            refresh_calls = 0

            # Inject a transient httpx.ReadError on turn 2's refresh_delivery_owner call.
            harness.fail_next_capabilities = 1
            turn2 = await client.post(
                f"/v1/sessions/{session_id}/events?stream=true",
                headers=turn_headers,
                json={**turn_body, "content": [{"type": "input_text", "text": "turn 2"}]},
            )
            assert turn2.status_code == 200, turn2.text
            assert harness.injected_read_errors == 1
            assert refresh_calls >= 2
            assert len(harness.posted_bodies) == 2
        finally:
            harness.release_poll.set()
            await client.delete(f"/v1/sessions/{session_id}")


@pytest.mark.asyncio
async def test_report_subscriber_refresh_exhausted_read_error_returns_fatal_session_lost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exhausted transient retries on an opted session return acp_extension_session_lost."""
    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber
    from omnigent.runner.native.orchestration import ResolvedSpec

    _write_demo_acp_config(tmp_path, monkeypatch)
    spec = AgentSpec(
        spec_version=1,
        name="demo",
        executor=ExecutorSpec(type="omnigent", config={"harness": "acp:demo"}),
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

    harness = _FlakyCapabilitiesHarnessClient(
        [
            'event: response.completed\ndata: {"type":"response.completed",'
            '"response":{"id":"resp-1","status":"completed"}}\n\n'
        ]
    )
    manager = _ReportCapableProcessManager(harness)
    app = create_runner_app(
        process_manager=manager,
        spec_resolver=resolve,
        server_client=_RelayInfoServerClient(relay_version=1),
    )
    session_id = "sess_refresh_exhausted"
    envelope = RunnerSessionInitEnvelope(
        protocol_version=SESSION_INIT_PROTOCOL_VERSION,
        server_version="0.0.0.dev0",
        session_id=session_id,
        agent_id="agent-1",
        sub_agent_name=None,
        snapshot=RunnerSessionInitSnapshot(created_at=0, updated_at=0),
        acp_report_connection_attempt_id="conn-1",
    )
    turn_headers = {ACP_SESSION_SETTINGS_HEADER: "1"}
    turn_body = {
        "type": "message",
        "role": "user",
        "agent_id": "agent-1",
        "caller_user_id": "alice@example.com",
        "content": [{"type": "input_text", "text": "hello"}],
        "_omnigent_action_origin_token": "0" * 32,
        "_omnigent_acp_extensions": ["com.example/demo@1"],
    }

    refresh_calls = 0
    original_refresh = AcpSessionReportSubscriber.refresh_delivery_owner

    async def _counting_refresh(
        self: AcpSessionReportSubscriber,
        connection_admission_id: str,
        runtime_incarnation: int,
    ) -> None:
        nonlocal refresh_calls
        refresh_calls += 1
        await original_refresh(self, connection_admission_id, runtime_incarnation)

    monkeypatch.setattr(AcpSessionReportSubscriber, "refresh_delivery_owner", _counting_refresh)

    async with _runner_client(app) as client:
        try:
            init_resp = await client.post(
                "/v1/sessions",
                json={
                    "session_id": session_id,
                    "agent_id": "agent-1",
                    "session_init": envelope.model_dump(mode="json"),
                    "_omnigent_acp_extensions": ["com.example/demo@1"],
                },
            )
            assert init_resp.status_code == 201, init_resp.text

            turn1 = await client.post(
                f"/v1/sessions/{session_id}/events?stream=true",
                headers=turn_headers,
                json=turn_body,
            )
            assert turn1.status_code == 200, turn1.text
            assert len(harness.posted_bodies) == 1
            await asyncio.wait_for(harness.poll_parked.wait(), timeout=5.0)
            await _drain_origin_cleanup_tasks(session_id)
            refresh_calls = 0

            # Fail every attempt so the bounded retry budget (initial + 2 retries) exhausts.
            harness.fail_next_capabilities = 10
            turn2 = await client.post(
                f"/v1/sessions/{session_id}/events?stream=true",
                headers=turn_headers,
                json={**turn_body, "content": [{"type": "input_text", "text": "turn 2"}]},
            )
            assert turn2.status_code == 503, turn2.text
            payload = turn2.json()
            assert payload["error"] == "acp_extension_session_lost"
            assert "resume was attempted" in payload["detail"]
            assert refresh_calls == 3
            assert len(harness.posted_bodies) == 1
        finally:
            harness.release_poll.set()
            await client.delete(f"/v1/sessions/{session_id}")


@pytest.mark.asyncio
async def test_report_subscriber_refresh_retries_transient_get_client_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient OSError during get_client() reacquisition retries and recovers cleanly."""
    from omnigent.runner.native.orchestration import ResolvedSpec

    _write_demo_acp_config(tmp_path, monkeypatch)
    spec = AgentSpec(
        spec_version=1,
        name="demo",
        executor=ExecutorSpec(type="omnigent", config={"harness": "acp:demo"}),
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

    harness = _FlakyCapabilitiesHarnessClient(
        [
            'event: response.completed\ndata: {"type":"response.completed",'
            '"response":{"id":"resp-1","status":"completed"}}\n\n'
        ]
    )
    manager = _ReportCapableProcessManager(harness)
    app = create_runner_app(
        process_manager=manager,
        spec_resolver=resolve,
        server_client=_RelayInfoServerClient(relay_version=1),
    )
    session_id = "sess_get_client_retry"
    envelope = RunnerSessionInitEnvelope(
        protocol_version=SESSION_INIT_PROTOCOL_VERSION,
        server_version="0.0.0.dev0",
        session_id=session_id,
        agent_id="agent-1",
        sub_agent_name=None,
        snapshot=RunnerSessionInitSnapshot(created_at=0, updated_at=0),
        acp_report_connection_attempt_id="conn-1",
    )
    turn_headers = {ACP_SESSION_SETTINGS_HEADER: "1"}
    turn_body = {
        "type": "message",
        "role": "user",
        "agent_id": "agent-1",
        "caller_user_id": "alice@example.com",
        "content": [{"type": "input_text", "text": "hello"}],
        "_omnigent_action_origin_token": "0" * 32,
        "_omnigent_acp_extensions": ["com.example/demo@1"],
    }

    async with _runner_client(app) as client:
        try:
            init_resp = await client.post(
                "/v1/sessions",
                json={
                    "session_id": session_id,
                    "agent_id": "agent-1",
                    "session_init": envelope.model_dump(mode="json"),
                    "_omnigent_acp_extensions": ["com.example/demo@1"],
                },
            )
            assert init_resp.status_code == 201, init_resp.text

            turn1 = await client.post(
                f"/v1/sessions/{session_id}/events?stream=true",
                headers=turn_headers,
                json=turn_body,
            )
            assert turn1.status_code == 200, turn1.text
            assert len(harness.posted_bodies) == 1
            await asyncio.wait_for(harness.poll_parked.wait(), timeout=5.0)
            await _drain_origin_cleanup_tasks(session_id)

            # First turn-2 get_client() succeeds (initial subscriber check), then capabilities
            # fails, first retry get_client() raises OSError, and second retry recovers.
            harness.fail_next_capabilities = 1
            original_get_client = manager.get_client
            turn2_calls = 0
            injected_oserror = False

            async def _fail_once_on_reacquire(
                sid: str,
                harness_name: str,
                env: dict[str, str] | None = None,
            ) -> Any:
                nonlocal turn2_calls, injected_oserror
                turn2_calls += 1
                if turn2_calls == 2:
                    injected_oserror = True
                    raise OSError("transient socket busy")
                return await original_get_client(sid, harness_name, env=env)

            monkeypatch.setattr(manager, "get_client", _fail_once_on_reacquire)

            turn2 = await client.post(
                f"/v1/sessions/{session_id}/events?stream=true",
                headers=turn_headers,
                json={**turn_body, "content": [{"type": "input_text", "text": "turn 2"}]},
            )
            assert turn2.status_code == 200, turn2.text
            assert injected_oserror
            assert turn2_calls >= 3
            assert len(harness.posted_bodies) == 2
        finally:
            harness.release_poll.set()
            await client.delete(f"/v1/sessions/{session_id}")


@pytest.mark.asyncio
async def test_report_subscriber_refresh_exhausted_get_client_oserror_returns_fatal_session_lost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exhausted get_client() OSError/TimeoutError maps to 503 acp_extension_session_lost."""
    from omnigent.runner.native.orchestration import ResolvedSpec

    _write_demo_acp_config(tmp_path, monkeypatch)
    spec = AgentSpec(
        spec_version=1,
        name="demo",
        executor=ExecutorSpec(type="omnigent", config={"harness": "acp:demo"}),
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

    harness = _FlakyCapabilitiesHarnessClient(
        [
            'event: response.completed\ndata: {"type":"response.completed",'
            '"response":{"id":"resp-1","status":"completed"}}\n\n'
        ]
    )
    manager = _ReportCapableProcessManager(harness)
    app = create_runner_app(
        process_manager=manager,
        spec_resolver=resolve,
        server_client=_RelayInfoServerClient(relay_version=1),
    )
    session_id = "sess_get_client_exhausted"
    envelope = RunnerSessionInitEnvelope(
        protocol_version=SESSION_INIT_PROTOCOL_VERSION,
        server_version="0.0.0.dev0",
        session_id=session_id,
        agent_id="agent-1",
        sub_agent_name=None,
        snapshot=RunnerSessionInitSnapshot(created_at=0, updated_at=0),
        acp_report_connection_attempt_id="conn-1",
    )
    turn_headers = {ACP_SESSION_SETTINGS_HEADER: "1"}
    turn_body = {
        "type": "message",
        "role": "user",
        "agent_id": "agent-1",
        "caller_user_id": "alice@example.com",
        "content": [{"type": "input_text", "text": "hello"}],
        "_omnigent_action_origin_token": "0" * 32,
        "_omnigent_acp_extensions": ["com.example/demo@1"],
    }

    async with _runner_client(app) as client:
        try:
            init_resp = await client.post(
                "/v1/sessions",
                json={
                    "session_id": session_id,
                    "agent_id": "agent-1",
                    "session_init": envelope.model_dump(mode="json"),
                    "_omnigent_acp_extensions": ["com.example/demo@1"],
                },
            )
            assert init_resp.status_code == 201, init_resp.text

            turn1 = await client.post(
                f"/v1/sessions/{session_id}/events?stream=true",
                headers=turn_headers,
                json=turn_body,
            )
            assert turn1.status_code == 200, turn1.text
            assert len(harness.posted_bodies) == 1
            await asyncio.wait_for(harness.poll_parked.wait(), timeout=5.0)
            await _drain_origin_cleanup_tasks(session_id)

            # First turn-2 get_client() succeeds (initial subscriber check), then capabilities
            # fails and both reacquisition retries fail with OSError / TimeoutError.
            harness.fail_next_capabilities = 1
            original_get_client = manager.get_client
            turn2_calls = 0

            async def _fail_on_reacquire(
                sid: str,
                harness_name: str,
                env: dict[str, str] | None = None,
            ) -> Any:
                nonlocal turn2_calls
                turn2_calls += 1
                if turn2_calls == 1:
                    return await original_get_client(sid, harness_name, env=env)
                if turn2_calls == 2:
                    raise OSError("reacquire socket refused")
                raise TimeoutError("reacquire timed out")

            monkeypatch.setattr(manager, "get_client", _fail_on_reacquire)

            turn2 = await client.post(
                f"/v1/sessions/{session_id}/events?stream=true",
                headers=turn_headers,
                json={**turn_body, "content": [{"type": "input_text", "text": "turn 2"}]},
            )
            assert turn2.status_code == 503, turn2.text
            payload = turn2.json()
            assert payload["error"] == "acp_extension_session_lost"
            assert "resume was attempted" in payload["detail"]
            # 1 initial get_client + 2 bounded reacquisition retries = 3 calls total.
            assert turn2_calls == 3
            assert len(harness.posted_bodies) == 1
        finally:
            harness.release_poll.set()
            await client.delete(f"/v1/sessions/{session_id}")


@pytest.mark.asyncio
async def test_retry_report_subscriber_transport_caps_retries_across_generation_rotations() -> (
    None
):
    """Generation rotation still consumes retry budget so the 3-attempt cap always holds."""
    from omnigent.acp_extensions import retry_report_subscriber_transport

    loop = asyncio.get_running_loop()

    class _RotatingProcessManager:
        def __init__(self) -> None:
            self.generations = ["g2", "g3", "g4"]
            self.get_client_calls = 0

        def get_session_report_subscriber_generation(self, _session_id: str) -> str:
            return self.generations.pop(0)

        async def get_client(
            self,
            _session_id: str,
            _harness: str,
            *,
            env: dict[str, str],
        ) -> object:
            del env
            self.get_client_calls += 1
            return f"client-{self.get_client_calls}"

    pm = _RotatingProcessManager()
    deadline = loop.time() + 5.0
    delays = (0.01, 0.01)

    attempt, client = await retry_report_subscriber_transport(
        httpx.ReadError("rot-1"),
        attempt=0,
        deadline=deadline,
        loop=loop,
        session_id="sess_rot",
        harness_name="acp:demo",
        spawn_env={},
        process_manager=pm,
        generation_before="g1",
        expected_generation=None,
        harness_client="client-0",
        delays=delays,
    )
    assert attempt == 1
    assert client == "client-1"

    attempt, client = await retry_report_subscriber_transport(
        httpx.ReadError("rot-2"),
        attempt=attempt,
        deadline=deadline,
        loop=loop,
        session_id="sess_rot",
        harness_name="acp:demo",
        spawn_env={},
        process_manager=pm,
        generation_before="g2",
        expected_generation=None,
        harness_client=client,
        delays=delays,
    )
    assert attempt == 2
    assert client == "client-2"

    with pytest.raises(httpx.ReadError, match="rot-3"):
        await retry_report_subscriber_transport(
            httpx.ReadError("rot-3"),
            attempt=attempt,
            deadline=deadline,
            loop=loop,
            session_id="sess_rot",
            harness_name="acp:demo",
            spawn_env={},
            process_manager=pm,
            generation_before="g3",
            expected_generation=None,
            harness_client=client,
            delays=delays,
        )
    assert pm.get_client_calls == 2


@pytest.mark.asyncio
async def test_retry_report_subscriber_transport_bounds_get_client_by_deadline() -> None:
    """get_client() reacquisition is bounded by remaining deadline via asyncio.wait_for."""
    from omnigent.acp_extensions import retry_report_subscriber_transport

    loop = asyncio.get_running_loop()
    release_hang = asyncio.Event()

    class _HangingProcessManager:
        def __init__(self) -> None:
            self.get_client_calls = 0

        def get_session_report_subscriber_generation(self, _session_id: str) -> str:
            return "g1"

        async def get_client(
            self,
            _session_id: str,
            _harness: str,
            *,
            env: dict[str, str],
        ) -> object:
            del env
            self.get_client_calls += 1
            await release_hang.wait()
            return "never"

    pm = _HangingProcessManager()
    started = loop.time()
    with pytest.raises(RuntimeError, match="ACP report subscriber transport failed after retries"):
        await retry_report_subscriber_transport(
            httpx.ReadError("blip"),
            attempt=0,
            deadline=started + 0.08,
            loop=loop,
            session_id="sess_deadline",
            harness_name="acp:demo",
            spawn_env={},
            process_manager=pm,
            generation_before="g1",
            expected_generation=None,
            harness_client="client-0",
            delays=(0.01, 0.01),
        )
    elapsed = loop.time() - started
    assert pm.get_client_calls == 1
    assert elapsed < 0.5

    # When backoff sleep consumes the entire remaining deadline, get_client() is not called.
    pm_expired = _HangingProcessManager()
    with pytest.raises(
        RuntimeError, match="Timed out waiting for ACP report subscriber readiness"
    ):
        await retry_report_subscriber_transport(
            httpx.ReadError("blip"),
            attempt=0,
            deadline=loop.time() + 0.02,
            loop=loop,
            session_id="sess_expired",
            harness_name="acp:demo",
            spawn_env={},
            process_manager=pm_expired,
            generation_before="g1",
            expected_generation=None,
            harness_client="client-0",
            delays=(0.1, 0.1),
        )
    assert pm_expired.get_client_calls == 0


@pytest.mark.asyncio
async def test_report_subscriber_retry_exceeding_readiness_deadline_returns_fatal_session_lost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retry whose /reports/capabilities exceeds the readiness deadline returns 503 fatal."""
    from omnigent.runner.native.orchestration import ResolvedSpec

    _write_demo_acp_config(tmp_path, monkeypatch)
    spec = AgentSpec(
        spec_version=1,
        name="demo",
        executor=ExecutorSpec(type="omnigent", config={"harness": "acp:demo"}),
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

    harness = _FlakyCapabilitiesHarnessClient(
        [
            'event: response.completed\ndata: {"type":"response.completed",'
            '"response":{"id":"resp-1","status":"completed"}}\n\n'
        ]
    )
    manager = _ReportCapableProcessManager(harness)
    app = create_runner_app(
        process_manager=manager,
        spec_resolver=resolve,
        server_client=_RelayInfoServerClient(relay_version=1),
    )
    app.state.acp_report_recovery_wait_seconds = 0.2
    session_id = "sess_retry_deadline_exceeded"
    envelope = RunnerSessionInitEnvelope(
        protocol_version=SESSION_INIT_PROTOCOL_VERSION,
        server_version="0.0.0.dev0",
        session_id=session_id,
        agent_id="agent-1",
        sub_agent_name=None,
        snapshot=RunnerSessionInitSnapshot(created_at=0, updated_at=0),
        acp_report_connection_attempt_id="conn-1",
    )
    turn_headers = {ACP_SESSION_SETTINGS_HEADER: "1"}
    turn_body = {
        "type": "message",
        "role": "user",
        "agent_id": "agent-1",
        "caller_user_id": "alice@example.com",
        "content": [{"type": "input_text", "text": "hello"}],
        "_omnigent_action_origin_token": "0" * 32,
        "_omnigent_acp_extensions": ["com.example/demo@1"],
    }

    async with _runner_client(app) as client:
        try:
            init_resp = await client.post(
                "/v1/sessions",
                json={
                    "session_id": session_id,
                    "agent_id": "agent-1",
                    "session_init": envelope.model_dump(mode="json"),
                    "_omnigent_acp_extensions": ["com.example/demo@1"],
                },
            )
            assert init_resp.status_code == 201, init_resp.text

            turn1 = await client.post(
                f"/v1/sessions/{session_id}/events?stream=true",
                headers=turn_headers,
                json=turn_body,
            )
            assert turn1.status_code == 200, turn1.text
            assert len(harness.posted_bodies) == 1
            await asyncio.wait_for(harness.poll_parked.wait(), timeout=5.0)
            await _drain_origin_cleanup_tasks(session_id)

            # Attempt 1 fails with ReadError; retry's /reports/capabilities delays 500ms (> 200ms).
            harness.fail_next_capabilities = 1
            harness.delay_next_capabilities_s = 0.5
            turn2 = await client.post(
                f"/v1/sessions/{session_id}/events?stream=true",
                headers=turn_headers,
                json={**turn_body, "content": [{"type": "input_text", "text": "turn 2"}]},
            )
            assert turn2.status_code == 503, turn2.text
            payload = turn2.json()
            assert payload["error"] == "acp_extension_session_lost", payload
            assert "resume" in payload["detail"].lower(), payload
            assert harness.injected_read_errors == 1
            assert harness.capabilities_cancelled is True
            assert len(harness.posted_bodies) == 1
        finally:
            harness.release_poll.set()
            await client.delete(f"/v1/sessions/{session_id}")


@pytest.mark.asyncio
async def test_within_deadline_preserves_task_identity_and_rejects_late_success() -> None:
    """within_deadline keeps caller task identity, inner timeouts, and rejects late success."""
    from omnigent.acp_extensions import bounded_get_client, within_deadline

    caller_task = asyncio.current_task()
    loop = asyncio.get_running_loop()

    async def _check_task() -> asyncio.Task[Any] | None:
        return asyncio.current_task()

    seen_task = await within_deadline(loop.time() + 1.0, _check_task(), loop=loop)
    assert seen_task is caller_task

    # Inner TimeoutError before deadline propagates unchanged (cm.expired() is False).
    async def _inner_timeout() -> None:
        raise TimeoutError("inner connect timeout")

    with pytest.raises(TimeoutError, match="inner connect timeout"):
        await within_deadline(loop.time() + 1.0, _inner_timeout(), loop=loop)

    # Late success where clock passes deadline during await is rejected instead of accepted.
    future_deadline = loop.time() + 5.0

    class _AdvancingLoop:
        def __init__(self, target_deadline: float) -> None:
            self._deadline = target_deadline
            self.calls = 0

        def time(self) -> float:
            self.calls += 1
            return self._deadline - 1.0 if self.calls == 1 else self._deadline + 1.0

    async def _late_return() -> str:
        return "late-ok"

    advancing = _AdvancingLoop(future_deadline)
    with pytest.raises(
        TimeoutError, match="Timed out waiting for ACP report subscriber readiness"
    ):
        await within_deadline(
            future_deadline,
            _late_return(),
            loop=advancing,  # type: ignore[arg-type]
        )

    # bounded_get_client raises RuntimeError when deadline expired without calling get_client.
    class _CountingPM:
        def __init__(self) -> None:
            self.calls = 0

        async def get_client(self, _sid: str, _harness: str, *, env: dict[str, str]) -> object:
            del env
            self.calls += 1
            return "client"

    pm = _CountingPM()
    with pytest.raises(
        RuntimeError, match="Timed out waiting for ACP report subscriber readiness"
    ):
        await bounded_get_client(pm, "sess_1", "acp:demo", {}, loop.time() - 0.01)
    assert pm.calls == 0

    # Operation-boundary timing: a slow awaitable is cancelled promptly at the deadline.
    cancelled = False

    async def _slow_op() -> None:
        nonlocal cancelled
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            cancelled = True
            raise

    started = loop.time()
    with pytest.raises(
        TimeoutError, match="Timed out waiting for ACP report subscriber readiness"
    ):
        await within_deadline(started + 0.05, _slow_op(), loop=loop)
    elapsed = loop.time() - started
    assert cancelled is True
    assert elapsed < 1.0


@pytest.mark.asyncio
async def test_stream_phase_report_subscriber_failure_emits_response_failed_session_lost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the second subscriber check inside proxy_stream fails, emit response.failed."""
    from omnigent.runner.native.orchestration import ResolvedSpec

    _write_demo_acp_config(tmp_path, monkeypatch)
    spec = AgentSpec(
        spec_version=1,
        name="demo",
        executor=ExecutorSpec(type="omnigent", config={"harness": "acp:demo"}),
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

    harness = _FlakyCapabilitiesHarnessClient(
        [
            'event: response.completed\ndata: {"type":"response.completed",'
            '"response":{"id":"resp-1","status":"completed"}}\n\n'
        ]
    )
    manager = _ReportCapableProcessManager(harness)
    app = create_runner_app(
        process_manager=manager,
        spec_resolver=resolve,
        server_client=_RelayInfoServerClient(relay_version=1),
    )
    app.state.acp_report_recovery_wait_seconds = 0.05
    session_id = "sess_stream_phase_sub_fail"
    envelope = RunnerSessionInitEnvelope(
        protocol_version=SESSION_INIT_PROTOCOL_VERSION,
        server_version="0.0.0.dev0",
        session_id=session_id,
        agent_id="agent-1",
        sub_agent_name=None,
        snapshot=RunnerSessionInitSnapshot(created_at=0, updated_at=0),
        acp_report_connection_attempt_id="conn-1",
    )
    turn_headers = {ACP_SESSION_SETTINGS_HEADER: "1"}
    turn_body = {
        "type": "message",
        "role": "user",
        "agent_id": "agent-1",
        "caller_user_id": "alice@example.com",
        "content": [{"type": "input_text", "text": "hello"}],
        "_omnigent_action_origin_token": "0" * 32,
        "_omnigent_acp_extensions": ["com.example/demo@1"],
    }

    async with _runner_client(app) as client:
        try:
            init_resp = await client.post(
                "/v1/sessions",
                json={
                    "session_id": session_id,
                    "agent_id": "agent-1",
                    "session_init": envelope.model_dump(mode="json"),
                    "_omnigent_acp_extensions": ["com.example/demo@1"],
                },
            )
            assert init_resp.status_code == 201, init_resp.text

            turn1 = await client.post(
                f"/v1/sessions/{session_id}/events?stream=true",
                headers=turn_headers,
                json=turn_body,
            )
            assert turn1.status_code == 200, turn1.text
            assert len(harness.posted_bodies) == 1
            await asyncio.wait_for(harness.poll_parked.wait(), timeout=5.0)
            await _drain_origin_cleanup_tasks(session_id)

            # On turn 2, arm the capabilities delay right when proxy_stream enters
            # ensure_stream_report_subscriber (so pre-stream readiness succeeds and
            # the failure happens strictly inside proxy_stream).
            import omnigent.acp_extensions as acp_ext_mod

            orig_ensure_stream = acp_ext_mod.ensure_stream_report_subscriber
            stream_phase_entered = False

            async def _delay_on_stream_phase(*args: Any, **kwargs: Any) -> Any:
                nonlocal stream_phase_entered
                stream_phase_entered = True
                harness.delay_next_capabilities_s = 0.4
                return await orig_ensure_stream(*args, **kwargs)

            monkeypatch.setattr(
                acp_ext_mod, "ensure_stream_report_subscriber", _delay_on_stream_phase
            )

            turn2 = await client.post(
                f"/v1/sessions/{session_id}/events?stream=true",
                headers=turn_headers,
                json={**turn_body, "content": [{"type": "input_text", "text": "turn 2"}]},
            )
            assert stream_phase_entered is True
            assert turn2.status_code == 200, turn2.text
            assert "event: response.failed" in turn2.text, turn2.text
            data_lines = [
                line.removeprefix("data: ").strip()
                for line in turn2.text.splitlines()
                if line.startswith("data: ")
            ]
            assert len(data_lines) == 1, turn2.text
            event_payload = json.loads(data_lines[0])
            assert event_payload["type"] == "response.failed"
            assert event_payload["response"]["status"] == "failed"
            assert event_payload["response"]["error"]["code"] == "acp_extension_session_lost"
            assert event_payload["error"]["code"] == "acp_extension_session_lost"
            assert "resume" in event_payload["response"]["error"]["message"].lower()
            assert harness.capabilities_cancelled is True
            assert len(harness.posted_bodies) == 1
        finally:
            harness.release_poll.set()
            await client.delete(f"/v1/sessions/{session_id}")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["transient_retry", "exhausted_oserror", "slow_timeout"])
async def test_stream_phase_get_client_retry_exhaustion_and_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Stream-phase get_client() retries transient OSError and bounds exhaustion/timeout."""
    import omnigent.acp_extensions as acp_ext_mod
    from omnigent.runner.native.orchestration import ResolvedSpec

    _write_demo_acp_config(tmp_path, monkeypatch)
    monkeypatch.setattr(acp_ext_mod, "_REPORT_TRANSPORT_RETRY_DELAYS", (0.01, 0.01))
    spec = AgentSpec(
        spec_version=1,
        name="demo",
        executor=ExecutorSpec(type="omnigent", config={"harness": "acp:demo"}),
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

    harness = _FlakyCapabilitiesHarnessClient(
        [
            'event: response.completed\ndata: {"type":"response.completed",'
            '"response":{"id":"resp-1","status":"completed"}}\n\n'
        ]
    )
    manager = _ReportCapableProcessManager(harness)
    app = create_runner_app(
        process_manager=manager,
        spec_resolver=resolve,
        server_client=_RelayInfoServerClient(relay_version=1),
    )
    app.state.acp_report_recovery_wait_seconds = 0.05 if mode == "slow_timeout" else 1.0
    session_id = f"sess_stream_get_client_{mode}"
    envelope = RunnerSessionInitEnvelope(
        protocol_version=SESSION_INIT_PROTOCOL_VERSION,
        server_version="0.0.0.dev0",
        session_id=session_id,
        agent_id="agent-1",
        sub_agent_name=None,
        snapshot=RunnerSessionInitSnapshot(created_at=0, updated_at=0),
        acp_report_connection_attempt_id="conn-1",
    )
    turn_headers = {ACP_SESSION_SETTINGS_HEADER: "1"}
    turn_body = {
        "type": "message",
        "role": "user",
        "agent_id": "agent-1",
        "caller_user_id": "alice@example.com",
        "content": [{"type": "input_text", "text": "hello"}],
        "_omnigent_action_origin_token": "0" * 32,
        "_omnigent_acp_extensions": ["com.example/demo@1"],
    }

    async with _runner_client(app) as client:
        try:
            init_resp = await client.post(
                "/v1/sessions",
                json={
                    "session_id": session_id,
                    "agent_id": "agent-1",
                    "session_init": envelope.model_dump(mode="json"),
                    "_omnigent_acp_extensions": ["com.example/demo@1"],
                },
            )
            assert init_resp.status_code == 201, init_resp.text

            turn1 = await client.post(
                f"/v1/sessions/{session_id}/events?stream=true",
                headers=turn_headers,
                json=turn_body,
            )
            assert turn1.status_code == 200, turn1.text
            assert len(harness.posted_bodies) == 1
            await asyncio.wait_for(harness.poll_parked.wait(), timeout=5.0)

            orig_ensure_stream = acp_ext_mod.ensure_stream_report_subscriber
            stream_phase_entered = False

            async def _arm_stream_get_client(*args: Any, **kwargs: Any) -> Any:
                nonlocal stream_phase_entered
                stream_phase_entered = True
                manager.track_stream_get_client = True
                if mode == "transient_retry":
                    manager.fail_next_get_client_oserrors = 1
                elif mode == "exhausted_oserror":
                    manager.fail_next_get_client_oserrors = 5
                elif mode == "slow_timeout":
                    manager.delay_next_get_client_s = 0.4
                try:
                    return await orig_ensure_stream(*args, **kwargs)
                finally:
                    manager.track_stream_get_client = False

            monkeypatch.setattr(
                acp_ext_mod, "ensure_stream_report_subscriber", _arm_stream_get_client
            )

            turn2 = await client.post(
                f"/v1/sessions/{session_id}/events?stream=true",
                headers=turn_headers,
                json={**turn_body, "content": [{"type": "input_text", "text": "turn 2"}]},
            )
            assert stream_phase_entered is True
            assert turn2.status_code == 200, turn2.text

            if mode == "transient_retry":
                assert "event: response.completed" in turn2.text, turn2.text
                assert manager.injected_get_client_oserrors == 1
                # 2 client-acquisition attempts (1 OSError + retry) + 1 subscriber lock lookup.
                assert manager.stream_get_client_calls == 3
                assert len(harness.posted_bodies) == 2
            else:
                assert "event: response.failed" in turn2.text, turn2.text
                data_lines = [
                    line.removeprefix("data: ").strip()
                    for line in turn2.text.splitlines()
                    if line.startswith("data: ")
                ]
                assert len(data_lines) == 1, turn2.text
                event_payload = json.loads(data_lines[0])
                assert event_payload["type"] == "response.failed"
                assert event_payload["response"]["status"] == "failed"
                assert event_payload["response"]["error"]["code"] == "acp_extension_session_lost"
                assert event_payload["error"]["code"] == "acp_extension_session_lost"
                assert "resume" in event_payload["response"]["error"]["message"].lower()
                assert len(harness.posted_bodies) == 1
                if mode == "exhausted_oserror":
                    assert manager.injected_get_client_oserrors == 3
                    assert manager.stream_get_client_calls == 3
                else:
                    assert manager.get_client_cancelled is True
                    assert manager.stream_get_client_calls == 1
        finally:
            harness.release_poll.set()
            await client.delete(f"/v1/sessions/{session_id}")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["transient_retry", "exhausted_oserror", "slow_timeout"])
async def test_prestream_opted_get_client_retry_exhaustion_and_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Pre-stream opted get_client() retries transient OSError and maps exhaustion/timeout."""
    import omnigent.acp_extensions as acp_ext_mod
    from omnigent.runner.native.orchestration import ResolvedSpec

    _write_demo_acp_config(tmp_path, monkeypatch)
    monkeypatch.setattr(acp_ext_mod, "_REPORT_TRANSPORT_RETRY_DELAYS", (0.01, 0.01))
    spec = AgentSpec(
        spec_version=1,
        name="demo",
        executor=ExecutorSpec(type="omnigent", config={"harness": "acp:demo"}),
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

    harness = _FlakyCapabilitiesHarnessClient(
        [
            'event: response.completed\ndata: {"type":"response.completed",'
            '"response":{"id":"resp-1","status":"completed"}}\n\n'
        ]
    )
    manager = _ReportCapableProcessManager(harness)
    app = create_runner_app(
        process_manager=manager,
        spec_resolver=resolve,
        server_client=_RelayInfoServerClient(relay_version=1),
    )
    app.state.acp_report_recovery_wait_seconds = 0.05 if mode == "slow_timeout" else 1.0
    session_id = f"sess_prestream_get_client_{mode}"
    envelope = RunnerSessionInitEnvelope(
        protocol_version=SESSION_INIT_PROTOCOL_VERSION,
        server_version="0.0.0.dev0",
        session_id=session_id,
        agent_id="agent-1",
        sub_agent_name=None,
        snapshot=RunnerSessionInitSnapshot(created_at=0, updated_at=0),
        acp_report_connection_attempt_id="conn-1",
    )
    turn_headers = {ACP_SESSION_SETTINGS_HEADER: "1"}
    turn_body = {
        "type": "message",
        "role": "user",
        "agent_id": "agent-1",
        "caller_user_id": "alice@example.com",
        "content": [{"type": "input_text", "text": "hello"}],
        "_omnigent_action_origin_token": "0" * 32,
        "_omnigent_acp_extensions": ["com.example/demo@1"],
    }

    async with _runner_client(app) as client:
        try:
            init_resp = await client.post(
                "/v1/sessions",
                json={
                    "session_id": session_id,
                    "agent_id": "agent-1",
                    "session_init": envelope.model_dump(mode="json"),
                    "_omnigent_acp_extensions": ["com.example/demo@1"],
                },
            )
            assert init_resp.status_code == 201, init_resp.text

            turn1 = await client.post(
                f"/v1/sessions/{session_id}/events?stream=true",
                headers=turn_headers,
                json=turn_body,
            )
            assert turn1.status_code == 200, turn1.text
            assert len(harness.posted_bodies) == 1
            await asyncio.wait_for(harness.poll_parked.wait(), timeout=5.0)

            manager.track_stream_get_client = True
            if mode == "transient_retry":
                manager.fail_next_get_client_oserrors = 1
            elif mode == "exhausted_oserror":
                manager.fail_next_get_client_oserrors = 5
            elif mode == "slow_timeout":
                manager.delay_next_get_client_s = 0.4

            turn2 = await client.post(
                f"/v1/sessions/{session_id}/events?stream=true",
                headers=turn_headers,
                json={**turn_body, "content": [{"type": "input_text", "text": "turn 2"}]},
            )

            if mode == "transient_retry":
                assert turn2.status_code == 200, turn2.text
                assert "event: response.completed" in turn2.text, turn2.text
                assert manager.injected_get_client_oserrors == 1
                assert len(harness.posted_bodies) == 2
            else:
                assert turn2.status_code == 503, turn2.text
                payload = turn2.json()
                assert payload["error"] == "acp_extension_session_lost", payload
                assert "resume" in payload["detail"].lower(), payload
                assert len(harness.posted_bodies) == 1
                if mode == "exhausted_oserror":
                    assert manager.injected_get_client_oserrors == 3
                    assert manager.stream_get_client_calls == 3
                else:
                    assert manager.get_client_cancelled is True
                    assert manager.stream_get_client_calls == 1
        finally:
            harness.release_poll.set()
            await client.delete(f"/v1/sessions/{session_id}")


@pytest.mark.asyncio
async def test_ensure_stream_report_subscriber_explicit_timeout_survives_functools_wraps() -> None:
    """Explicit readiness_timeout governs even when ensure_subscriber is wrapped."""
    import functools

    from omnigent.acp_extensions import ensure_stream_report_subscriber

    _ACP_REPORT_RECOVERY_WAIT_SECONDS = 60.0
    cancelled = False

    async def _raw_ensure_subscriber(
        _sid: str, _client: Any, _env: Mapping[str, str], _harness: str
    ) -> Any:
        nonlocal cancelled
        _ = _ACP_REPORT_RECOVERY_WAIT_SECONDS
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            cancelled = True
            raise
        return _client

    @functools.wraps(_raw_ensure_subscriber)
    async def _wrapped_ensure_subscriber(
        sid: str, client: Any, env: Mapping[str, str], harness: str
    ) -> Any:
        return await _raw_ensure_subscriber(sid, client, env, harness)

    class _InstantManager:
        async def get_client(self, _sid: str, _harness: str, *, env: Any = None) -> object:
            del env
            return "client-ok"

    client, err = await ensure_stream_report_subscriber(
        _InstantManager(),
        _wrapped_ensure_subscriber,
        "sess_wrapped",
        "acp:demo",
        {},
        {"sess_wrapped": {"_omnigent_acp_extensions": ["com.example/demo@1"]}},
        {"_omnigent_acp_extensions": ["com.example/demo@1"]},
        lambda exc, *, context="": f"{context}: {exc}",
        readiness_timeout=0.05,
        delays=(0.01, 0.01),
    )
    assert client is None
    assert cancelled is True
    assert err is not None
    assert err["code"] == "acp_extension_session_lost"
    assert "resume" in err["message"].lower()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    ["recover_after_early_exit", "persistent_early_exit", "bind_timeout"],
)
async def test_real_process_manager_startup_error_retries_and_maps_to_session_lost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    """Real HarnessProcessManager early-exit / bind-timeout retries and maps exhaustion."""
    import sys

    import omnigent.acp_extensions as acp_ext_mod
    import omnigent.runtime.harnesses.process_manager as pm_mod
    from omnigent.runner.native.orchestration import ResolvedSpec
    from omnigent.runtime.harnesses.process_manager import HarnessProcessManager

    monkeypatch.setenv("RUNNER_SERVER_URL", "http://127.0.0.1:8000")
    monkeypatch.setattr(acp_ext_mod, "_REPORT_TRANSPORT_RETRY_DELAYS", (0.01, 0.01))
    if scenario == "bind_timeout":
        monkeypatch.setattr(pm_mod, "_SPAWN_READY_TIMEOUT_S", 0.06)
        monkeypatch.setattr(pm_mod, "_SPAWN_POLL_INTERVAL_S", 0.01)

    _write_demo_acp_config(tmp_path, monkeypatch)
    spec = AgentSpec(
        spec_version=1,
        name="demo",
        executor=ExecutorSpec(type="omnigent", config={"harness": "acp:demo"}),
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

    import shutil
    import tempfile

    sock_dir = Path(tempfile.mkdtemp(prefix="oa_", dir="/tmp"))
    manager = HarnessProcessManager(tmp_parent=sock_dir)
    await manager.start()
    spawn_calls = 0

    async def _fake_spawn(runner_argv: list[str], effective_env: dict[str, str]) -> Any:
        nonlocal spawn_calls
        del effective_env
        spawn_calls += 1
        if scenario == "bind_timeout":
            return await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                "import time; time.sleep(10)",
            )
        if scenario == "persistent_early_exit" or spawn_calls == 1:
            return await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                "import sys; sys.exit(42)",
            )
        # Attempt 2 on recover_after_early_exit: bind the real Unix socket path from --socket.
        sock_idx = runner_argv.index("--socket") + 1
        sock_path = runner_argv[sock_idx]
        script = "; ".join(
            [
                "import socket, sys, time",
                "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)",
                "s.bind(sys.argv[1])",
                "s.listen(5)",
                "time.sleep(10)",
            ]
        )
        return await asyncio.create_subprocess_exec(sys.executable, "-c", script, sock_path)

    monkeypatch.setattr(manager, "_spawn_harness_process", _fake_spawn)

    try:
        if scenario == "recover_after_early_exit":
            session_id = "sess_pm_recover"
            await manager.set_acp_opted_session(session_id, True)
            deadline, client, err = await acp_ext_mod.acquire_prestream_client(
                manager,
                session_id,
                "acp",
                {
                    "HARNESS_ACP_COMMAND": "demo acp",
                    "HARNESS_ACP_EXTENSIONS": "com.example/demo@1",
                },
                {session_id: {"_omnigent_acp_extensions": ["com.example/demo@1"]}},
                {"_omnigent_acp_extensions": ["com.example/demo@1"]},
                lambda exc, *, context="": f"{context}: {exc}",
                readiness_timeout=5.0,
            )
            assert deadline is not None
            assert err is None
            assert client is not None
            assert spawn_calls == 2
            return

        app = create_runner_app(
            process_manager=manager,
            spec_resolver=resolve,
            server_client=_RelayInfoServerClient(relay_version=1),
        )
        session_id = f"sess_pm_{scenario}"
        turn_headers = {ACP_SESSION_SETTINGS_HEADER: "1"}
        turn_body = {
            "type": "message",
            "role": "user",
            "agent_id": "agent-1",
            "caller_user_id": "alice@example.com",
            "content": [{"type": "input_text", "text": "hello"}],
            "_omnigent_action_origin_token": "0" * 32,
            "_omnigent_acp_extensions": ["com.example/demo@1"],
        }
        async with _runner_client(app) as client:
            resp = await client.post(
                f"/v1/sessions/{session_id}/events?stream=true",
                headers=turn_headers,
                json=turn_body,
            )
            assert resp.status_code == 503, resp.text
            payload = resp.json()
            assert payload["error"] == "acp_extension_session_lost", payload
            assert "resume" in payload["detail"].lower(), payload
            assert spawn_calls == 3
    finally:
        await manager.shutdown()
        shutil.rmtree(sock_dir, ignore_errors=True)


@pytest.mark.asyncio
async def test_live_model_switch_probe_error_not_retried_and_keeps_harness_spawn_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LiveModelSwitchProbeError on opted ACP is not retried and stays harness_spawn_failed."""
    from omnigent.runner.native.orchestration import ResolvedSpec
    from omnigent.runtime.harnesses.process_manager import LiveModelSwitchProbeError

    _write_demo_acp_config(tmp_path, monkeypatch)
    spec = AgentSpec(
        spec_version=1,
        name="demo",
        executor=ExecutorSpec(type="omnigent", config={"harness": "acp:demo"}),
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

    class _ProbeErrorManager(_ReportCapableProcessManager):
        def __init__(self) -> None:
            super().__init__(_ReportingHarnessClient([]))
            self.calls = 0

        async def get_client(
            self, session_id: str, harness: str, *, env: Mapping[str, str] | None = None
        ) -> Any:
            del session_id, harness, env
            self.calls += 1
            raise LiveModelSwitchProbeError("cannot probe live opted harness for model switch")

    manager = _ProbeErrorManager()
    app = create_runner_app(
        process_manager=manager,
        spec_resolver=resolve,
        server_client=_RelayInfoServerClient(relay_version=1),
    )
    session_id = "sess_live_model_probe_err"
    async with _runner_client(app) as client:
        resp = await client.post(
            f"/v1/sessions/{session_id}/events?stream=true",
            headers={ACP_SESSION_SETTINGS_HEADER: "1"},
            json={
                "type": "message",
                "role": "user",
                "agent_id": "agent-1",
                "caller_user_id": "alice@example.com",
                "content": [{"type": "input_text", "text": "hello"}],
                "_omnigent_acp_extensions": ["com.example/demo@1"],
            },
        )
        assert resp.status_code == 503, resp.text
        payload = resp.json()
        assert payload["error"] == "harness_spawn_failed", payload
        assert manager.calls == 1


@pytest.mark.asyncio
async def test_non_opted_acp_stream_with_action_origin_does_not_retry_get_client() -> None:
    """Non-opted ACP session with action origin does single direct get_client() without retry."""
    from omnigent.acp_extensions import ensure_stream_report_subscriber
    from omnigent.runner.acp_resume_support import RunnerAcpReportSupport

    class _FailingManager:
        def __init__(self) -> None:
            self.calls = 0

        async def get_client(
            self, _sid: str, _harness: str, *, env: Mapping[str, str] | None = None
        ) -> Any:
            del env
            self.calls += 1
            raise OSError("transient socket error")

    body: dict[str, Any] = {
        "type": "message",
        "role": "user",
        "_omnigent_action_origin_token": "0" * 32,
    }

    async def _never_called(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("ensure_subscriber must not be called when get_client fails")

    manager1 = _FailingManager()
    support = RunnerAcpReportSupport(
        (_never_called, RuntimeError, manager1),
        ({}, {}, lambda _sid, _ev: None),
        ({}, {}, lambda *_a, **_kw: None, set()),
        lambda: 5.0,
    )
    with pytest.raises(OSError, match="transient socket error"):
        await support.stream(manager1, "sess_non_opted", "acp:demo", {}, body)
    assert manager1.calls == 1

    manager2 = _FailingManager()
    with pytest.raises(OSError, match="transient socket error"):
        await ensure_stream_report_subscriber(
            manager2,
            _never_called,
            "sess_non_opted",
            "acp:demo",
            {},
            {},
            body,
            lambda exc, *, context="": f"{context}: {exc}",
            readiness_timeout=5.0,
            delays=(0.01, 0.01),
        )
    assert manager2.calls == 1


@pytest.mark.asyncio
async def test_non_opted_acp_stream_and_ensure_subscriber_does_not_retry_read_error() -> None:
    """Non-opted stream() + ensure_subscriber() propagates ReadError after 1 acquire & 1 read."""
    from omnigent.runner.acp_resume_support import RunnerAcpReportSupport

    class _SingleClientManager:
        def __init__(self) -> None:
            self.calls = 0

        async def get_client(
            self, _sid: str, _harness: str, *, env: Mapping[str, str] | None = None
        ) -> Any:
            del env
            self.calls += 1
            return object()

        def get_session_report_subscriber_generation(self, _sid: str) -> str | None:
            return "gen-1"

    ensure_calls = 0

    async def _failing_ensure_once(
        _sid: str,
        _client: Any,
        _env: Mapping[str, str],
        _harness: str,
        *,
        expected_generation: str | None = None,
    ) -> Any:
        nonlocal ensure_calls
        del expected_generation
        ensure_calls += 1
        raise httpx.ReadError("non-opted capability read failed")

    manager = _SingleClientManager()
    support = RunnerAcpReportSupport(
        (_failing_ensure_once, RuntimeError, manager),
        ({}, {}, lambda _sid, _ev: None),
        ({}, {}, lambda *_a, **_kw: None, set()),
        lambda: 5.0,
    )
    body: dict[str, Any] = {
        "type": "message",
        "role": "user",
        "_omnigent_action_origin_token": "0" * 32,
    }

    stream_client = await support.stream(manager, "sess_non_opted_read", "acp:demo", {}, body)
    assert not isinstance(stream_client, bytes)
    assert manager.calls == 1

    with pytest.raises(httpx.ReadError, match="non-opted capability read failed"):
        await support.ensure_subscriber("sess_non_opted_read", stream_client, {}, "acp:demo")
    assert manager.calls == 1
    assert ensure_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    ["recover_after_early_exit", "persistent_early_exit", "live_model_switch_probe_error"],
)
async def test_post_sessions_opted_real_process_manager_startup_retry_and_exhaustion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    """POST /v1/sessions retries opted pre-bind exits, maps exhaustion, and keeps probe 503."""
    import shutil
    import sys
    import tempfile

    import omnigent.acp_extensions as acp_ext_mod
    from omnigent.runner.native.orchestration import ResolvedSpec
    from omnigent.runtime.harnesses.process_manager import (
        HarnessProcessManager,
        LiveModelSwitchProbeError,
    )

    monkeypatch.setenv("RUNNER_SERVER_URL", "http://127.0.0.1:8000")
    monkeypatch.setattr(acp_ext_mod, "_REPORT_TRANSPORT_RETRY_DELAYS", (0.01, 0.01))
    _write_demo_acp_config(tmp_path, monkeypatch)

    spec = AgentSpec(
        spec_version=1,
        name="demo",
        executor=ExecutorSpec(type="omnigent", config={"harness": "acp:demo"}),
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

    sock_dir = Path(tempfile.mkdtemp(prefix="oa_", dir="/tmp"))
    manager = HarnessProcessManager(tmp_parent=sock_dir)
    await manager.start()
    spawn_calls = 0

    async def _fake_spawn(runner_argv: list[str], effective_env: dict[str, str]) -> Any:
        nonlocal spawn_calls
        spawn_calls += 1
        if scenario == "persistent_early_exit" or spawn_calls == 1:
            return await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                "import sys; sys.exit(42)",
            )
        sock_idx = runner_argv.index("--socket") + 1
        sock_path = runner_argv[sock_idx]
        del effective_env
        script = (
            "import json, socket, sys\n"
            "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
            "s.bind(sys.argv[1])\n"
            "s.listen(16)\n"
            "ok = json.dumps({'status': 'ok'}).encode()\n"
            "while True:\n"
            "    c, _ = s.accept()\n"
            "    try:\n"
            "        req = c.recv(4096).decode('utf-8', 'ignore')\n"
            "        if not req:\n"
            "            continue\n"
            "        hdr = (f'HTTP/1.1 200 OK\\r\\nContent-Type: application/json\\r\\n'"
            " f'Content-Length: {len(ok)}\\r\\nConnection: close\\r\\n\\r\\n').encode()\n"
            "        c.sendall(hdr + ok)\n"
            "    except OSError:\n"
            "        pass\n"
            "    finally:\n"
            "        c.close()\n"
        )
        return await asyncio.create_subprocess_exec(sys.executable, "-c", script, sock_path)

    get_client_calls = 0
    if scenario == "live_model_switch_probe_error":

        async def _probe_fail(*_args: Any, **_kwargs: Any) -> Any:
            nonlocal spawn_calls, get_client_calls
            spawn_calls += 1
            get_client_calls += 1
            raise LiveModelSwitchProbeError("probe failed during session init")

        monkeypatch.setattr(manager, "get_client", _probe_fail)
    else:
        monkeypatch.setattr(manager, "_spawn_harness_process", _fake_spawn)
        real_get_client = manager.get_client

        async def _counted_get_client(*args: Any, **kwargs: Any) -> Any:
            nonlocal get_client_calls
            get_client_calls += 1
            if scenario == "recover_after_early_exit" and get_client_calls > 2:
                raise OSError("unexpected extra get_client call after init recovery")
            return await real_get_client(*args, **kwargs)

        monkeypatch.setattr(manager, "get_client", _counted_get_client)

    app = create_runner_app(
        process_manager=manager,
        spec_resolver=resolve,
        server_client=NullServerClient(),
    )
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/sessions",
                json={
                    "session_id": f"sess_init_{scenario}",
                    "agent_id": "agent-1",
                    "_omnigent_acp_extensions": ["com.example/demo@1"],
                    "_omnigent_acp_resume_session_id": "orig-acp-sid",
                },
            )
        if scenario == "recover_after_early_exit":
            assert resp.status_code == 201, resp.text
            assert spawn_calls == 2
            assert get_client_calls == 2
        elif scenario == "persistent_early_exit":
            assert resp.status_code == 503, resp.text
            payload = resp.json()
            assert payload["error"] == "acp_extension_session_lost", payload
            assert spawn_calls == 3
        else:
            assert resp.status_code == 503, resp.text
            payload = resp.json()
            assert payload["error"] == "harness_spawn_failed", payload
            assert spawn_calls == 1
    finally:
        await manager.shutdown()
        shutil.rmtree(sock_dir, ignore_errors=True)


@pytest.mark.asyncio
async def test_post_sessions_opted_canceled_waiter_retrieves_init_session_lost_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Canceling the sole POST /v1/sessions waiter retrieves InitSessionLostError cleanly."""
    import gc
    import shutil
    import sys
    import tempfile

    import omnigent.acp_extensions as acp_ext_mod
    from omnigent.runner.native.orchestration import ResolvedSpec
    from omnigent.runtime.harnesses.process_manager import HarnessProcessManager

    monkeypatch.setenv("RUNNER_SERVER_URL", "http://127.0.0.1:8000")
    monkeypatch.setattr(acp_ext_mod, "_REPORT_TRANSPORT_RETRY_DELAYS", (0.01, 0.01))
    _write_demo_acp_config(tmp_path, monkeypatch)

    spec = AgentSpec(
        spec_version=1,
        name="demo",
        executor=ExecutorSpec(type="omnigent", config={"harness": "acp:demo"}),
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

    sock_dir = Path(tempfile.mkdtemp(prefix="oa_", dir="/tmp"))
    manager = HarnessProcessManager(tmp_parent=sock_dir)
    await manager.start()
    spawn_calls = 0
    first_spawn_started = asyncio.Event()
    release_spawns = asyncio.Event()

    async def _gated_early_exit_spawn(
        _runner_argv: list[str], _effective_env: dict[str, str]
    ) -> Any:
        nonlocal spawn_calls
        spawn_calls += 1
        if spawn_calls == 1:
            first_spawn_started.set()
            await release_spawns.wait()
        return await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import sys; sys.exit(42)",
        )

    monkeypatch.setattr(manager, "_spawn_harness_process", _gated_early_exit_spawn)

    app = create_runner_app(
        process_manager=manager,
        spec_resolver=resolve,
        server_client=NullServerClient(),
    )
    transport = httpx.ASGITransport(app=app)
    session_id = "sess_init_canceled_waiter"

    loop = asyncio.get_running_loop()
    prev_handler = loop.get_exception_handler()
    loop_errors: list[dict[str, Any]] = []

    def _capture_loop_exception(_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        loop_errors.append(dict(context))

    loop.set_exception_handler(_capture_loop_exception)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            req_task = asyncio.create_task(
                client.post(
                    "/v1/sessions",
                    json={
                        "session_id": session_id,
                        "agent_id": "agent-1",
                        "_omnigent_acp_extensions": ["com.example/demo@1"],
                        "_omnigent_acp_resume_session_id": "orig-acp-sid",
                    },
                )
            )
            await asyncio.wait_for(first_spawn_started.wait(), timeout=5.0)
            init_tasks = [
                t for t in asyncio.all_tasks() if t.get_name() == f"session-init-{session_id}"
            ]
            assert len(init_tasks) == 1
            init_task = init_tasks[0]

            req_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await req_task

            release_spawns.set()
            done, _ = await asyncio.wait({init_task}, timeout=10.0)
            assert init_task in done
            result_resp = init_task.result()
            assert result_resp.status_code == 503
            body = json.loads(bytes(result_resp.body))
            assert body["error"] == "acp_extension_session_lost"

            del result_resp
            del done
            del init_task
            del init_tasks
            caplog.clear()
            gc.collect()
            await asyncio.sleep(0)
            gc.collect()

        assert spawn_calls == 3
        unretrieved = [
            err
            for err in loop_errors
            if "never retrieved" in str(err.get("message", "")).lower()
            or isinstance(err.get("exception"), acp_ext_mod.InitSessionLostError)
        ]
        assert unretrieved == [], f"Unexpected unretrieved task exceptions: {unretrieved}"
    finally:
        loop.set_exception_handler(prev_handler)
        await manager.shutdown()
        shutil.rmtree(sock_dir, ignore_errors=True)


@pytest.mark.asyncio
async def test_post_sessions_non_opted_unexpected_oserror_preserves_diagnostics_and_propagates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Non-opted OSError keeps unretrieved diagnostics on cancel and propagates to live waiters."""
    import gc
    import shutil
    import tempfile

    from omnigent.runner.native.orchestration import ResolvedSpec
    from omnigent.runtime.harnesses.process_manager import HarnessProcessManager

    monkeypatch.setenv("RUNNER_SERVER_URL", "http://127.0.0.1:8000")
    _write_demo_acp_config(tmp_path, monkeypatch)

    spec = AgentSpec(
        spec_version=1,
        name="demo",
        executor=ExecutorSpec(type="omnigent", config={"harness": "acp:demo"}),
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

    sock_dir = Path(tempfile.mkdtemp(prefix="oa_", dir="/tmp"))
    manager = HarnessProcessManager(tmp_parent=sock_dir)
    await manager.start()

    started = asyncio.Event()
    release = asyncio.Event()
    gate_first_call = True

    async def _failing_get_client(
        _sid: str, _harness: str, *, env: Mapping[str, str] | None = None
    ) -> Any:
        nonlocal gate_first_call
        del env
        if gate_first_call:
            gate_first_call = False
            started.set()
            await release.wait()
            raise OSError("unexpected non-opted canceled boom")
        raise OSError("unexpected non-opted live boom")

    monkeypatch.setattr(manager, "get_client", _failing_get_client)

    app = create_runner_app(
        process_manager=manager,
        spec_resolver=resolve,
        server_client=NullServerClient(),
    )
    transport = httpx.ASGITransport(app=app)

    loop = asyncio.get_running_loop()
    prev_handler = loop.get_exception_handler()
    loop_errors: list[dict[str, Any]] = []

    def _capture_loop_exception(_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        loop_errors.append(dict(context))

    loop.set_exception_handler(_capture_loop_exception)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            canceled_sid = "sess_non_opted_canceled_oserror"
            req_task = asyncio.create_task(
                client.post(
                    "/v1/sessions",
                    json={"session_id": canceled_sid, "agent_id": "agent-1"},
                )
            )
            await asyncio.wait_for(started.wait(), timeout=5.0)
            init_tasks = [
                t for t in asyncio.all_tasks() if t.get_name() == f"session-init-{canceled_sid}"
            ]
            assert len(init_tasks) == 1
            init_task = init_tasks[0]

            req_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await req_task

            release.set()
            done, _ = await asyncio.wait({init_task}, timeout=10.0)
            assert init_task in done

            del done
            del init_task
            del init_tasks
            caplog.clear()
            gc.collect()
            await asyncio.sleep(0)
            gc.collect()

            unretrieved_oserrors = [
                err
                for err in loop_errors
                if "never retrieved" in str(err.get("message", "")).lower()
                and isinstance(err.get("exception"), OSError)
                and "unexpected non-opted canceled boom" in str(err.get("exception"))
            ]
            assert len(unretrieved_oserrors) == 1, loop_errors

            loop_errors.clear()
            with pytest.raises(OSError, match="unexpected non-opted live boom"):
                await client.post(
                    "/v1/sessions",
                    json={"session_id": "sess_non_opted_live_oserror", "agent_id": "agent-1"},
                )
            caplog.clear()
            gc.collect()
            await asyncio.sleep(0)
            gc.collect()
            assert loop_errors == [], f"Live waiter should retrieve OSError: {loop_errors}"
    finally:
        loop.set_exception_handler(prev_handler)
        await manager.shutdown()
        shutil.rmtree(sock_dir, ignore_errors=True)


@pytest.mark.asyncio
async def test_eager_reconnect_with_trailing_user_message_defers_to_authorized_session_resume(
    tmp_path: Path,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eager reconnect skips unbound history recovery so the next turn runs session/resume."""
    import contextlib
    import hashlib
    from types import SimpleNamespace

    from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE
    from omnigent.db.utils import generate_agent_id
    from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
    from omnigent.inner.acp_standard_subagents import (
        REPORT_FEATURES,
        acp_standard_report_source_id,
    )
    from omnigent.runner.app import ResolvedSpec
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
    from omnigent.runtime.harnesses._scaffold import MessageEvent, TurnContext
    from omnigent.runtime.harnesses.session_reports import SessionReportJournal
    from omnigent.server.runner_session_init import RunnerSessionInitializer
    from omnigent.stores.artifact_store.local import LocalArtifactStore
    from tests.acp_fakes.scripted_agent import build_scripted_acp_command

    monkeypatch.delenv("OMNIGENT_ACP_EXTENSION_RELAY", raising=False)
    spec = _write_demo_acp_config(tmp_path, monkeypatch)
    store = SqlAlchemyConversationStore(
        db_uri, artifact_store=LocalArtifactStore(str(tmp_path / "artifacts"))
    )
    agent_id = generate_agent_id()
    conv = store.create_conversation(
        agent_id=agent_id,
        runner_id="runner-reconnect",
        acp_session_settings={"extensions": ["com.example/demo@1"]},
    )
    conn_id = hashlib.sha256(f"conn:{conv.id}".encode()).hexdigest()[:32]
    attempt_id = store.prepare_acp_report_connection_attempt(
        conv.id, "runner-reconnect", "alice@example.com", conn_id
    )
    store.admit_acp_report_connection(
        attempt_id,
        SimpleNamespace(
            runner_id="runner-reconnect",
            owner="alice@example.com",
            server_connection_id=conn_id,
            superseded=False,
        ),
    )
    journal_id = hashlib.sha256(f"j:{conv.id}".encode()).hexdigest()[:32]
    store.admit_acp_report_owner(conv.id, attempt_id, 1, journal_id)
    store.activate_acp_report_epoch(conv.id, attempt_id, 1, journal_id, "ep-orig", 1)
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
        native_epoch="ep-orig",
        ingress_sequence=1,
        source_id=acp_standard_report_source_id("srv-1", conv.id, "ep-orig", 1),
        payload_hash=payload_hash,
        context_generation="ctx-orig",
        root_native_session_id="acp-orig-reconnect-1",
        target_session_id="acp-orig-reconnect-1",
        parent_session_id=None,
        conversation_id=conv.id,
        kind="observation.patch",
        operation=operation,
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

    history_items = [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "interrupted user prompt"}],
        }
    ]
    from omnigent.session_action_origin import (
        effective_policy_scope_digest,
        session_action_context_generation,
    )
    from tests.runner.test_acp_session_actions import _complete_action_origin_bind_result

    class _ReconnectServerClient(_RelayInfoServerClient):
        async def post(self, url: str, **kwargs: Any) -> httpx.Response:
            if url.endswith("/bind"):
                req = httpx.Request("POST", f"http://server{url}")
                snap = _complete_action_origin_bind_result(conv.id)
                policy_digest = effective_policy_scope_digest(spec)
                snap["agent_id"] = agent_id
                snap["policy_scope_digest"] = policy_digest
                snap["credential_identity_refs"] = {
                    **snap["credential_identity_refs"],
                    "agent_id": agent_id,
                }
                snap["context_generation"] = session_action_context_generation(
                    workspace_id=snap["workspace_id"],
                    root_conversation_id=conv.id,
                    runner_id=snap["runner_id"],
                    actor=snap["actor"],
                    credential_principal=snap["credential_principal"],
                    agent_id=agent_id,
                    bundle_location=snap["bundle_location"],
                    agent_provenance=snap["agent_provenance"],
                    operator_authored=snap["operator_authored"],
                    effective_spec_digest=snap["effective_spec_digest"],
                    operator_environment_digest=snap["operator_environment_digest"],
                    policy_scope_digest=policy_digest,
                    mcp_selection_snapshot=snap["mcp_selection_snapshot"],
                    access_scope=snap["access_scope"],
                    credential_identity_refs=snap["credential_identity_refs"],
                )
                return httpx.Response(200, json=snap, request=req)
            return await super().post(url, **kwargs)

    harness = _ReportingHarnessClient(
        [
            'event: response.completed\ndata: {"type":"response.completed",'
            '"response":{"id":"resp-resumed","status":"completed"}}\n\n'
        ]
    )
    manager = _ReportCapableProcessManager(harness)
    runner_app = create_runner_app(
        process_manager=manager,
        spec_resolver=resolve,
        server_client=_ReconnectServerClient(relay_version=1, history_items=history_items),
    )

    class _Conn:
        generation = 1
        owner = "alice@example.com"
        server_connection_id = "0" * 32
        superseded = False
        hello = SimpleNamespace(capabilities=[])

    conn_obj = _Conn()

    class _Registry:
        def get(self, runner_id: str) -> Any:
            return conn_obj if runner_id == "runner-reconnect" else None

    captured_inits: list[dict[str, Any]] = []
    async with _runner_client(runner_app) as runner_http:

        class _RecordingRunnerClient:
            async def post(
                self, path: str, *, json: dict[str, Any], timeout: float = 10.0, **_kwargs: Any
            ) -> httpx.Response:
                captured_inits.append(dict(json))
                return await runner_http.post(path, json=json, timeout=timeout)

        initializer = RunnerSessionInitializer(
            _Registry(),  # type: ignore[arg-type]
            server_version="0.0.0.dev0",
            conversation_store=store,
        )
        # Eager runner reconnect calls initialize() without suppress_recovery_turn.
        init_resp = await initializer.initialize(
            conv,
            _RecordingRunnerClient(),  # type: ignore[arg-type]
            timeout=10.0,
            generation=1,
            trigger="runner_connect",
        )
        assert init_resp.status_code == 201, init_resp.text
        assert conv.id not in runner_app.state.active_turns
        assert harness.posted_bodies == []
        assert len(captured_inits) == 1
        assert captured_inits[0]["session_init"]["suppress_recovery_turn"] is True
        assert captured_inits[0]["_omnigent_acp_resume_session_id"] == "acp-orig-reconnect-1"

        # Next authorized turn carries an action origin -> runner enables relay features.
        turn_resp = await runner_http.post(
            f"/v1/sessions/{conv.id}/events?stream=true",
            headers={ACP_SESSION_SETTINGS_HEADER: "1"},
            json={
                "type": "message",
                "role": "user",
                "agent_id": agent_id,
                "caller_user_id": "alice@example.com",
                "content": [{"type": "input_text", "text": "follow-up after reconnect"}],
                "_omnigent_action_origin_token": "1" * 32,
                "_omnigent_acp_extensions": ["com.example/demo@1"],
                "_omnigent_acp_resume_session_id": "acp-orig-reconnect-1",
            },
        )
        assert turn_resp.status_code == 200, turn_resp.text
        await runner_http.delete(f"/v1/sessions/{conv.id}")

    assert len(harness.posted_bodies) == 1
    forwarded = harness.posted_bodies[0]
    assert EXTENSION_RELAY_FEATURE in forwarded["_omnigent_acp_report_features"]
    assert forwarded["_omnigent_acp_resume_session_id"] == "acp-orig-reconnect-1"

    # Drive the exact forwarded event into a real ExecutorAdapter + scripted resumable agent.
    cmd, wire_log = build_scripted_acp_command(
        tmp_path,
        name="resumable_reconnect",
        session_id="acp-orig-reconnect-1",
        extension_ack={"com.example/demo": {"version": 1, "features": ["f1"]}},
        resume_capability={},
        turns=[[{"op": "chunk", "text": "resumed ok"}, {"op": "done"}]],
    )
    journal = SessionReportJournal(
        conv.id,
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / "journal_reconnect",
    )
    journal.acquire_owner()

    async def _ack_loop() -> None:
        while True:
            page = await asyncio.to_thread(journal.get_after, 0, subscriber_generation="sub-1")
            if page.highest_sequence > 0:
                await asyncio.to_thread(
                    journal.ack,
                    page.highest_sequence,
                    subscriber_generation="sub-1",
                )
            await asyncio.sleep(0.01)

    acker = asyncio.create_task(_ack_loop())
    adapter = ExecutorAdapter(
        lambda: AcpExecutor(
            AcpAgentConfig(command=cmd, acp_extensions=("com.example/demo@1",)),
            cwd=str(tmp_path),
        ),
        harness_label="ACP",
        session_report_protocol="acp-session-reports",
        session_report_server_identity="srv-1",
        session_report_subscriber_generation="sub-1",
        session_report_root=tmp_path / "journal_reconnect",
    )
    adapter._session_report_journal = journal
    adapter._session_report_conversation_id = conv.id
    try:
        forwarded_for_adapter = dict(forwarded)
        forwarded_for_adapter.setdefault("model", "demo")
        forwarded_for_adapter["_omnigent_acp_report_features"] = [
            *REPORT_FEATURES,
            EXTENSION_RELAY_FEATURE,
        ]
        req = MessageEvent.model_validate(forwarded_for_adapter).to_create_request()
        req.input = [
            *history_items,
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "follow-up after reconnect"}],
            },
        ]
        ctx = TurnContext(
            response_id="resp-after-reconnect",
            session_id=conv.id,
            event_queue=asyncio.Queue(),
            cancelled=asyncio.Event(),
        )
        ctx._session_action_origin_token = "1" * 32
        ctx._session_action_origin_generation = "gen-reconnect"
        ctx._session_action_context_generation = "ctx-reconnect"
        await adapter.run_turn(req, ctx)
    finally:
        acker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await acker
        await adapter.on_shutdown()

    frames = [
        json.loads(json.loads(line)["raw"])
        for line in wire_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    methods = [f.get("method") for f in frames if "method" in f]
    assert "session/resume" in methods
    assert "session/new" not in methods
    resume_req = next(f for f in frames if f.get("method") == "session/resume")
    assert resume_req["params"]["sessionId"] == "acp-orig-reconnect-1"
    prompt_req = next(f for f in frames if f.get("method") == "session/prompt")
    prompt_text = " ".join(blk.get("text", "") for blk in prompt_req["params"].get("prompt", []))
    assert "follow-up after reconnect" in prompt_text
    assert "interrupted user prompt" not in prompt_text


@pytest.mark.asyncio
async def test_opted_watchdog_reap_report_subscriber_does_not_hot_spin(tmp_path: Path) -> None:
    """After an opted executor is abandoned by a watchdog reap, /reports still honors wait_ms."""
    from types import SimpleNamespace
    from typing import cast

    from omnigent.inner.acp_standard_subagents import acp_standard_report_source_id
    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
    from omnigent.runtime.harnesses.session_reports import SessionReport

    session_id = "sess-opted-reap-no-spin"
    server_id = "srv-reap-no-spin"
    generation = "gen-reap-no-spin"
    epoch = "epoch-reap-1"
    root_native = "acp-root-reap-1"
    context_gen = "ctx-reap-1"

    class _OptedStubExecutor:
        def __init__(self) -> None:
            self._native_epoch = epoch
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants=("com.example/demo@1",))
            self._agent_request_router = None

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

        def close_timeout(self) -> float:
            return 1.0

        async def close(self) -> None:
            return None

    executor = _OptedStubExecutor()
    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, executor),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity=server_id,
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch(epoch)
    journal.bind_native_session(epoch, root_native)

    asgi = httpx.ASGITransport(app=harness_app)
    caps_hits = 0
    reports_hits = 0

    class _CountingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal caps_hits, reports_hits
            if request.url.path.endswith("/reports/capabilities"):
                caps_hits += 1
            elif request.url.path.endswith("/reports"):
                reports_hits += 1
            return await asgi.handle_async_request(request)

    delivered_events: list[dict[str, Any]] = []

    async def _server_ok(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if payload.get("type") in {
            "external_acp_report_owner_admit",
            "external_acp_report_epoch_activate",
        }:
            return httpx.Response(200, json={"accepted": True})
        delivered_events.append(payload)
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
            transport=_CountingTransport(),
            headers={"Authorization": "Bearer test-token"},
        ),
        server_client=httpx.AsyncClient(
            base_url="http://server",
            transport=httpx.MockTransport(_server_ok),
        ),
        generation=generation,
        connection_admission_id="adm-reap",
        runtime_incarnation=1,
        activity_callback=_noop_activity,
        lease_callback=_noop_lease,
        note_activity=lambda _sid: None,
        lookup_children=_noop_lookup,
        recover_open_child=_noop_recover,
    )
    try:
        await sub.start()
        # Simulate Part B watchdog reap abandoning the opted executor while awaiting resume.
        adapter._abandon_executor(cast(Any, executor))
        caps_before = caps_hits
        reports_before = reports_hits

        await asyncio.sleep(0.35)  # custom-lint: disable=sleep-then-assert -- rate window
        caps_delta = caps_hits - caps_before
        reports_delta = reports_hits - reports_before
        assert caps_delta <= 3, f"Hot spin on /reports/capabilities after reap: {caps_delta}"
        assert reports_delta <= 3, f"Hot spin on /reports after reap: {reports_delta}"

        # Appending a post-resume record still wakes the long-poll and delivers promptly.
        journal.append(
            SessionReport(
                native_epoch=epoch,
                ingress_sequence=1,
                source_id=acp_standard_report_source_id(server_id, session_id, epoch, 1),
                kind="observation.patch",
                data={
                    "server_identity": server_id,
                    "root_conversation_id": session_id,
                    "context_generation": context_gen,
                    "root_native_session_id": root_native,
                    "target_session_id": root_native,
                    "parent_session_id": None,
                    "operation": {
                        "observation": {
                            "extension_negotiation": {"com.example/demo": {"version": 1}},
                        }
                    },
                },
            )
        )
        deadline = asyncio.get_running_loop().time() + 2.0
        while not delivered_events and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.02)
        assert len(delivered_events) == 1
    finally:
        await sub.stop()
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_report_subscriber_backs_off_on_consecutive_fast_empty_polls() -> None:
    """Subscriber backs off when /reports repeatedly ignores wait_ms and returns empty 200s."""
    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber
    from omnigent.runtime.harnesses.session_reports import SESSION_REPORT_FEATURES

    session_id = "sess-fast-empty-backoff"
    generation = "gen-fast-empty"
    journal_id = "a" * 32
    epoch = "epoch-fast-empty"
    caps_hits = 0
    reports_hits = 0

    async def _fast_empty_harness(request: httpx.Request) -> httpx.Response:
        nonlocal caps_hits, reports_hits
        await asyncio.sleep(0)
        if request.url.path.endswith("/reports/capabilities"):
            caps_hits += 1
            return httpx.Response(
                200,
                json={
                    "protocol": "acp-session-reports",
                    "version": 3,
                    "features": list(SESSION_REPORT_FEATURES),
                    "subscriber_generation": generation,
                    "journal_id": journal_id,
                    "native_epoch": epoch,
                    "epoch_ordinal": 1,
                    "highest_sequence": 0,
                    "acknowledged_sequence": 0,
                    "source_status": {"state": "active", "error": None},
                },
            )
        if request.url.path.endswith("/reports"):
            reports_hits += 1
            return httpx.Response(
                200,
                json={
                    "protocol": "acp-session-reports",
                    "version": 3,
                    "features": list(SESSION_REPORT_FEATURES),
                    "subscriber_generation": generation,
                    "records": [],
                    "highest_sequence": 0,
                    "exposed_through": 0,
                    "more": False,
                    "source_status": {"state": "active", "error": None},
                },
            )
        return httpx.Response(404)

    async def _server_ok(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"accepted": True})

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
            transport=httpx.MockTransport(_fast_empty_harness),
        ),
        server_client=httpx.AsyncClient(
            base_url="http://server",
            transport=httpx.MockTransport(_server_ok),
        ),
        generation=generation,
        connection_admission_id="adm-fast-empty",
        runtime_incarnation=1,
        activity_callback=_noop_activity,
        lease_callback=_noop_lease,
        note_activity=lambda _sid: None,
        lookup_children=_noop_lookup,
        recover_open_child=_noop_recover,
    )
    try:
        await sub.start()
        caps_before = caps_hits
        reports_before = reports_hits
        await asyncio.sleep(0.35)  # custom-lint: disable=sleep-then-assert -- rate window
        assert caps_hits - caps_before <= 6, (
            f"Expected backoff on fast empty polls, got {caps_hits - caps_before}"
        )
        assert reports_hits - reports_before <= 6, (
            f"Expected backoff on fast empty polls, got {reports_hits - reports_before}"
        )
    finally:
        await sub.stop()


@pytest.mark.asyncio
async def test_same_epoch_resume_preserves_monotonic_relay_activity_count(tmp_path: Path) -> None:
    """Post-resume relay-only activity wakes long-polls past the pre-resume high-water mark."""
    import time
    from types import SimpleNamespace
    from typing import cast

    from omnigent.inner.acp_extension_relay import AgentRequestRouter
    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    session_id = "sess-monotonic-relay"
    server_id = "srv-monotonic-relay"
    generation = "gen-monotonic-relay"
    epoch = "epoch-monotonic-1"
    root_native = "acp-root-monotonic-1"

    class _FakeRelay:
        def __init__(self, initial: int = 0) -> None:
            self.activity_count = initial

    class _OptedExecutorStub:
        def __init__(self, initial_relay_count: int, native_epoch: str | None) -> None:
            self._native_epoch = native_epoch
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants=("com.example/demo@1",))
            self._relay = _FakeRelay(initial_relay_count)
            self._agent_request_router = AgentRequestRouter(relay=cast(Any, self._relay))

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

        def close_timeout(self) -> float:
            return 1.0

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    exec1 = _OptedExecutorStub(initial_relay_count=7, native_epoch=epoch)
    exec2 = _OptedExecutorStub(initial_relay_count=0, native_epoch=epoch)
    exec3 = _OptedExecutorStub(initial_relay_count=1, native_epoch="epoch-monotonic-2")
    created = iter([exec1, exec2, exec3])

    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, next(created)),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity=server_id,
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch(epoch)
    journal.bind_native_session(epoch, root_native)

    try:
        async with httpx.AsyncClient(
            base_url="http://harness",
            transport=httpx.ASGITransport(app=harness_app),
            headers={"Authorization": "Bearer test-token"},
        ) as client:
            # 1. Pre-resume subscriber observes relay_activity_count == 7 on epoch 1.
            caps_before = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps_before.status_code == 200
            assert caps_before.json()["relay_activity_count"] == 7

            # 2. Watchdog reap abandons exec1; capabilities preserve monotonic count == 7.
            adapter._abandon_executor(cast(Any, exec1))
            caps_abandoned = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps_abandoned.status_code == 200
            assert caps_abandoned.json()["relay_activity_count"] == 7

            # 3. Replacement exec2 resumes on the SAME report epoch with a fresh router (count 0).
            adapter._executor = cast(Any, exec2)
            caps_resumed = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps_resumed.status_code == 200
            assert caps_resumed.json()["relay_activity_count"] == 7

            # 4. A waiting GET /reports?wait_ms=1500&after_relay_activity=7 wakes immediately
            #    when a relay-only event increments exec2's router from 0 -> 1 (effective 8 > 7).
            async def _trigger_relay_only_event() -> None:
                await asyncio.sleep(0.05)
                exec2._relay.activity_count += 1

            t0 = time.monotonic()
            trigger_task = asyncio.create_task(_trigger_relay_only_event())
            reports_resp = await client.get(
                f"/v1/sessions/{session_id}/reports",
                params={
                    "after": 0,
                    "subscriber_generation": generation,
                    "limit": 100,
                    "wait_ms": 1500,
                    "after_relay_activity": 7,
                },
            )
            await trigger_task
            elapsed = time.monotonic() - t0
            assert reports_resp.status_code == 200
            body = reports_resp.json()
            assert body["records"] == []
            assert body["relay_activity_count"] == 8
            assert elapsed < 0.8, f"Expected immediate wakeup after resume, waited {elapsed:.2f}s"

            # 5. Binding a new report epoch E2 and abandoning its executor BEFORE any live poll
            #    must reset the tracker so E2's abandoned capabilities do not inherit E1's 8.
            journal.begin_native_epoch("epoch-monotonic-2")
            journal.bind_native_session("epoch-monotonic-2", root_native)
            exec_e2_abandoned = _OptedExecutorStub(
                initial_relay_count=0, native_epoch="epoch-monotonic-2"
            )
            adapter._executor = cast(Any, exec_e2_abandoned)
            adapter._abandon_executor(cast(Any, exec_e2_abandoned))
            caps_e2_abandoned = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps_e2_abandoned.status_code == 200
            assert caps_e2_abandoned.json()["native_epoch"] == "epoch-monotonic-2"
            assert caps_e2_abandoned.json().get("relay_activity_count", 0) == 0

            # 6. Installing a fresh E2 executor starts at 0 and wakes long-polls on 0 -> 1.
            exec_e2_resumed = _OptedExecutorStub(
                initial_relay_count=0, native_epoch="epoch-monotonic-2"
            )
            adapter._executor = cast(Any, exec_e2_resumed)

            async def _trigger_e2_relay_event() -> None:
                await asyncio.sleep(0.05)
                exec_e2_resumed._relay.activity_count += 1

            t_e2 = time.monotonic()
            e2_trigger_task = asyncio.create_task(_trigger_e2_relay_event())
            e2_reports_resp = await client.get(
                f"/v1/sessions/{session_id}/reports",
                params={
                    "after": 0,
                    "subscriber_generation": generation,
                    "limit": 100,
                    "wait_ms": 1500,
                    "after_relay_activity": 0,
                },
            )
            await e2_trigger_task
            e2_elapsed = time.monotonic() - t_e2
            assert e2_reports_resp.status_code == 200
            e2_body = e2_reports_resp.json()
            assert e2_body["records"] == []
            assert e2_body["relay_activity_count"] == 1
            assert e2_elapsed < 0.8, f"Expected immediate E2 wakeup, waited {e2_elapsed:.2f}s"

            # 7. Moving to a brand-new report epoch live also resets the offset cleanly.
            journal.begin_native_epoch("epoch-monotonic-3")
            journal.bind_native_session("epoch-monotonic-3", root_native)
            exec3._native_epoch = "epoch-monotonic-3"
            adapter._executor = cast(Any, exec3)
            caps_new_epoch = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps_new_epoch.status_code == 200
            assert caps_new_epoch.json()["relay_activity_count"] == 1
    finally:
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_abandoned_capabilities_honors_native_epoch_with_concurrent_unbound_executor(
    tmp_path: Path,
) -> None:
    """Concurrent replacement executor with native_epoch=None must not inherit E1's count."""
    import threading
    import time
    from types import SimpleNamespace
    from typing import cast

    from omnigent.inner.acp_extension_relay import AgentRequestRouter
    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    class _RelayStub:
        def __init__(self, count: int) -> None:
            self.activity_count = count

    class _OptedExecutorStub:
        def __init__(self, *, initial_relay_count: int, native_epoch: str | None) -> None:
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants=("com.example/demo@1",))
            self._relay = _RelayStub(initial_relay_count)
            self._agent_request_router = AgentRequestRouter(relay=cast(Any, self._relay))
            self._native_epoch = native_epoch
            self._session_id = "native-concurrent-1"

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

        def close_timeout(self) -> float:
            return 1.0

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    session_id = "conv-concurrent-unbound"
    generation = "gen-concurrent-unbound"
    root_native = "native-concurrent-1"
    exec1 = _OptedExecutorStub(initial_relay_count=8, native_epoch="epoch-c1")

    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, exec1),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-concurrent",
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    adapter._opted_epoch_seen = True
    adapter._opted_session_id = root_native
    adapter._relay_feature_supported = True
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch("epoch-c1")
    journal.bind_native_session("epoch-c1", root_native)

    try:
        async with httpx.AsyncClient(
            base_url="http://harness",
            transport=httpx.ASGITransport(app=harness_app),
            headers={"Authorization": "Bearer test-token"},
        ) as client:
            # 1. Record E1 at relay_activity_count = 8 and abandon exec1.
            caps1 = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps1.status_code == 200
            assert caps1.json()["relay_activity_count"] == 8
            adapter._abandon_executor(cast(Any, exec1))

            # 2. Bind E2 while abandoned, then pause inside identity_for_epoch so a concurrent
            #    replacement executor with native_epoch=None is installed mid-request.
            journal.begin_native_epoch("epoch-c2")
            journal.bind_native_session("epoch-c2", root_native)

            entered = threading.Event()
            release = threading.Event()
            orig_identity = journal.identity_for_epoch

            def _paused_identity(native_epoch: str | None) -> tuple[str, int | None]:
                entered.set()
                release.wait(timeout=5.0)
                return orig_identity(native_epoch)

            journal.identity_for_epoch = _paused_identity  # type: ignore[method-assign]
            try:
                caps_task = asyncio.create_task(
                    client.get(f"/v1/sessions/{session_id}/reports/capabilities")
                )
                assert await asyncio.to_thread(entered.wait, 5.0)
                exec_concurrent = _OptedExecutorStub(initial_relay_count=0, native_epoch=None)
                adapter._executor = cast(Any, exec_concurrent)
                release.set()
                caps2 = await caps_task
            finally:
                journal.identity_for_epoch = orig_identity  # type: ignore[method-assign]

            assert caps2.status_code == 200
            assert caps2.json()["native_epoch"] == "epoch-c2"
            assert caps2.json().get("relay_activity_count", 0) == 0

            # 3. Once the replacement executor binds E2, a 0 -> 1 relay event wakes /reports.
            exec_concurrent._native_epoch = "epoch-c2"

            async def _bump_relay() -> None:
                await asyncio.sleep(0.05)
                exec_concurrent._relay.activity_count += 1

            started = time.monotonic()
            bump_task = asyncio.create_task(_bump_relay())
            reports_resp = await client.get(
                f"/v1/sessions/{session_id}/reports",
                params={
                    "after": 0,
                    "subscriber_generation": generation,
                    "limit": 100,
                    "wait_ms": 1500,
                    "after_relay_activity": 0,
                },
            )
            await bump_task
            elapsed = time.monotonic() - started
            assert reports_resp.status_code == 200
            assert reports_resp.json()["relay_activity_count"] == 1
            assert elapsed < 0.8, f"Expected immediate E2 wakeup, waited {elapsed:.2f}s"
    finally:
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_abandoned_direct_reports_poll_never_blocks_event_loop_on_journal_lock(
    tmp_path: Path,
) -> None:
    """Direct /reports poll while abandoned must not block the event loop on journal FileLock."""
    import threading
    import time
    from types import SimpleNamespace
    from typing import cast

    from omnigent.inner.acp_extension_relay import AgentRequestRouter
    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    class _RelayStub:
        def __init__(self, count: int) -> None:
            self.activity_count = count

    class _OptedExecutorStub:
        def __init__(self, *, initial_relay_count: int, native_epoch: str) -> None:
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants=("com.example/demo@1",))
            self._relay = _RelayStub(initial_relay_count)
            self._agent_request_router = AgentRequestRouter(relay=cast(Any, self._relay))
            self._native_epoch = native_epoch
            self._session_id = "native-lock-1"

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

        def close_timeout(self) -> float:
            return 1.0

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    session_id = "conv-lock-nonblock"
    generation = "gen-lock-nonblock"
    root_native = "native-lock-1"
    exec1 = _OptedExecutorStub(initial_relay_count=5, native_epoch="epoch-lock-1")

    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, exec1),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-lock",
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    adapter._opted_epoch_seen = True
    adapter._opted_session_id = root_native
    adapter._relay_feature_supported = True
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch("epoch-lock-1")
    journal.bind_native_session("epoch-lock-1", root_native)

    try:
        async with httpx.AsyncClient(
            base_url="http://harness",
            transport=httpx.ASGITransport(app=harness_app),
            headers={"Authorization": "Bearer test-token"},
        ) as client:
            caps1 = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps1.status_code == 200
            adapter._abandon_executor(cast(Any, exec1))

            # Advance journal on disk so any mtime-based sync read would hit FileLock.
            journal.begin_native_epoch("epoch-lock-2")
            journal.bind_native_session("epoch-lock-2", root_native)

            lock_acquired = threading.Event()

            def _hold_journal_lock() -> None:
                with journal._locked():
                    lock_acquired.set()
                    time.sleep(0.25)

            holder = threading.Thread(target=_hold_journal_lock, daemon=True)
            holder.start()
            assert await asyncio.to_thread(lock_acquired.wait, 5.0)

            max_gap = 0.0
            stop_heartbeat = False
            heartbeat_started = asyncio.Event()

            async def _heartbeat() -> None:
                nonlocal max_gap
                prev = time.monotonic()
                heartbeat_started.set()
                while not stop_heartbeat:
                    await asyncio.sleep(0.01)
                    now = time.monotonic()
                    max_gap = max(max_gap, now - prev)
                    prev = now

            hb_task = asyncio.create_task(_heartbeat())
            await heartbeat_started.wait()
            try:
                resp = await client.get(
                    f"/v1/sessions/{session_id}/reports",
                    params={
                        "after": 0,
                        "subscriber_generation": generation,
                        "limit": 100,
                        "wait_ms": 0,
                    },
                )
                assert resp.status_code == 200
            finally:
                stop_heartbeat = True
                await hb_task
                holder.join(timeout=5.0)

            assert max_gap < 0.15, (
                f"Event loop stalled for {max_gap * 1000:.1f}ms while journal FileLock was held"
            )
    finally:
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_live_capabilities_abandoned_during_identity_await_resets_relay_count(
    tmp_path: Path,
) -> None:
    """Abandoning live E2 mid-capabilities await must pair E2 with 0, not E1's stale watermark."""
    import threading
    import time
    from types import SimpleNamespace
    from typing import cast

    from omnigent.inner.acp_extension_relay import AgentRequestRouter
    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    class _RelayStub:
        def __init__(self, count: int) -> None:
            self.activity_count = count

    class _OptedExecutorStub:
        def __init__(self, *, initial_relay_count: int, native_epoch: str | None) -> None:
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants=("com.example/demo@1",))
            self._relay = _RelayStub(initial_relay_count)
            self._agent_request_router = AgentRequestRouter(relay=cast(Any, self._relay))
            self._native_epoch = native_epoch
            self._session_id = "native-live-abandon-1"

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

        def close_timeout(self) -> float:
            return 1.0

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    session_id = "conv-live-abandon"
    generation = "gen-live-abandon"
    root_native = "native-live-abandon-1"
    exec1 = _OptedExecutorStub(initial_relay_count=8, native_epoch="epoch-la-1")

    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, exec1),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-live-abandon",
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    adapter._opted_epoch_seen = True
    adapter._opted_session_id = root_native
    adapter._relay_feature_supported = True
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch("epoch-la-1")
    journal.bind_native_session("epoch-la-1", root_native)

    try:
        async with httpx.AsyncClient(
            base_url="http://harness",
            transport=httpx.ASGITransport(app=harness_app),
            headers={"Authorization": "Bearer test-token"},
        ) as client:
            # 1. Prime E1 at relay_activity_count = 8 and abandon E1.
            caps1 = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps1.status_code == 200
            assert caps1.json()["relay_activity_count"] == 8
            adapter._abandon_executor(cast(Any, exec1))

            # 2. Install live E2, start first capabilities request, pause identity_for_epoch,
            #    and abandon E2 before releasing the worker thread.
            journal.begin_native_epoch("epoch-la-2")
            journal.bind_native_session("epoch-la-2", root_native)
            exec2 = _OptedExecutorStub(initial_relay_count=0, native_epoch="epoch-la-2")
            adapter._executor = cast(Any, exec2)

            entered = threading.Event()
            release = threading.Event()
            orig_caps = journal.capabilities_snapshot

            def _paused_caps(
                native_epoch: str | None,
                *,
                subscriber_generation: str | None = None,
            ) -> tuple[int, int, str, int | None]:
                entered.set()
                release.wait(timeout=5.0)
                return orig_caps(native_epoch, subscriber_generation=subscriber_generation)

            journal.capabilities_snapshot = _paused_caps  # type: ignore[method-assign]
            try:
                caps_task = asyncio.create_task(
                    client.get(f"/v1/sessions/{session_id}/reports/capabilities")
                )
                assert await asyncio.to_thread(entered.wait, 5.0)
                adapter._abandon_executor(cast(Any, exec2))
                release.set()
                caps2 = await caps_task
            finally:
                journal.capabilities_snapshot = orig_caps  # type: ignore[method-assign]

            assert caps2.status_code == 200
            assert caps2.json()["native_epoch"] == "epoch-la-2"
            assert caps2.json().get("relay_activity_count", 0) == 0

            # 3. Direct /reports poll while abandoned also sees 0 (never E1's 8).
            direct_resp = await client.get(
                f"/v1/sessions/{session_id}/reports",
                params={
                    "after": 0,
                    "subscriber_generation": generation,
                    "limit": 100,
                    "wait_ms": 0,
                },
            )
            assert direct_resp.status_code == 200
            assert direct_resp.json().get("relay_activity_count", 0) == 0

            # 4. Resuming E2 wakes a waiting /reports long-poll immediately on 0 -> 1.
            exec2_resumed = _OptedExecutorStub(initial_relay_count=0, native_epoch="epoch-la-2")
            adapter._executor = cast(Any, exec2_resumed)

            async def _bump_relay() -> None:
                await asyncio.sleep(0.05)
                exec2_resumed._relay.activity_count += 1

            started = time.monotonic()
            bump_task = asyncio.create_task(_bump_relay())
            reports_resp = await client.get(
                f"/v1/sessions/{session_id}/reports",
                params={
                    "after": 0,
                    "subscriber_generation": generation,
                    "limit": 100,
                    "wait_ms": 1500,
                    "after_relay_activity": 0,
                },
            )
            await bump_task
            elapsed = time.monotonic() - started
            assert reports_resp.status_code == 200
            assert reports_resp.json()["relay_activity_count"] == 1
            assert elapsed < 0.8, f"Expected immediate E2 wakeup, waited {elapsed:.2f}s"
    finally:
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_delayed_old_epoch_capabilities_never_clobbers_new_epoch_relay_count(
    tmp_path: Path,
) -> None:
    """A delayed E1 capabilities request must not overwrite E2's relay_activity_count."""
    import threading
    import time
    from types import SimpleNamespace
    from typing import cast

    from omnigent.inner.acp_extension_relay import AgentRequestRouter
    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    class _RelayStub:
        def __init__(self, count: int) -> None:
            self.activity_count = count

    class _OptedExecutorStub:
        def __init__(self, *, initial_relay_count: int, native_epoch: str | None) -> None:
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants=("com.example/demo@1",))
            self._relay = _RelayStub(initial_relay_count)
            self._agent_request_router = AgentRequestRouter(relay=cast(Any, self._relay))
            self._native_epoch = native_epoch
            self._session_id = "native-delayed-e1"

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

        def close_timeout(self) -> float:
            return 1.0

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    session_id = "conv-delayed-e1"
    generation = "gen-delayed-e1"
    root_native = "native-delayed-e1"
    exec1 = _OptedExecutorStub(initial_relay_count=2, native_epoch="epoch-d1")

    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, exec1),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-delayed-e1",
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    adapter._opted_epoch_seen = True
    adapter._opted_session_id = root_native
    adapter._relay_feature_supported = True
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch("epoch-d1")
    journal.bind_native_session("epoch-d1", root_native)

    try:
        async with httpx.AsyncClient(
            base_url="http://harness",
            transport=httpx.ASGITransport(app=harness_app),
            headers={"Authorization": "Bearer test-token"},
        ) as client:
            # 1. Start E1 capabilities and hold its capabilities_snapshot worker thread.
            e1_entered = threading.Event()
            e1_release = threading.Event()
            orig_caps = journal.capabilities_snapshot

            def _hold_e1_caps(
                native_epoch: str | None,
                *,
                subscriber_generation: str | None = None,
            ) -> tuple[int, int, str, int | None]:
                if native_epoch == "epoch-d1":
                    e1_entered.set()
                    e1_release.wait(timeout=5.0)
                return orig_caps(native_epoch, subscriber_generation=subscriber_generation)

            journal.capabilities_snapshot = _hold_e1_caps  # type: ignore[method-assign]
            try:
                delayed_e1_task = asyncio.create_task(
                    client.get(f"/v1/sessions/{session_id}/reports/capabilities")
                )
                assert await asyncio.to_thread(e1_entered.wait, 5.0)

                # 2. While E1 is paused, move to E2, observe relay count 3, and abandon E2.
                adapter._abandon_executor(cast(Any, exec1))
                journal.begin_native_epoch("epoch-d2")
                journal.bind_native_session("epoch-d2", root_native)
                exec2 = _OptedExecutorStub(initial_relay_count=3, native_epoch="epoch-d2")
                adapter._executor = cast(Any, exec2)

                caps_e2_live = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
                assert caps_e2_live.status_code == 200
                assert caps_e2_live.json()["native_epoch"] == "epoch-d2"
                assert caps_e2_live.json()["relay_activity_count"] == 3

                adapter._abandon_executor(cast(Any, exec2))

                # 3. Release the delayed E1 capabilities request after E2 is abandoned.
                e1_release.set()
                delayed_e1_resp = await delayed_e1_task
                assert delayed_e1_resp.status_code == 200
                assert delayed_e1_resp.json()["native_epoch"] == "epoch-d1"
            finally:
                e1_release.set()
                journal.capabilities_snapshot = orig_caps  # type: ignore[method-assign]

            # 4. E2 capabilities and direct /reports must still report 3 (not clobbered to 0).
            caps_e2_after = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps_e2_after.status_code == 200
            assert caps_e2_after.json()["native_epoch"] == "epoch-d2"
            assert caps_e2_after.json()["relay_activity_count"] == 3

            # 5. Resume E2 on a fresh router: next relay event reports 4 and wakes /reports.
            exec2_resumed = _OptedExecutorStub(initial_relay_count=0, native_epoch="epoch-d2")
            adapter._executor = cast(Any, exec2_resumed)

            async def _bump_relay() -> None:
                await asyncio.sleep(0.05)
                exec2_resumed._relay.activity_count += 1

            started = time.monotonic()
            bump_task = asyncio.create_task(_bump_relay())
            reports_resp = await client.get(
                f"/v1/sessions/{session_id}/reports",
                params={
                    "after": 0,
                    "subscriber_generation": generation,
                    "limit": 100,
                    "wait_ms": 1500,
                    "after_relay_activity": 3,
                },
            )
            await bump_task
            elapsed = time.monotonic() - started
            assert reports_resp.status_code == 200
            assert reports_resp.json()["relay_activity_count"] == 4
            assert elapsed < 0.8, f"Expected immediate E2 wakeup at 4, waited {elapsed:.2f}s"
    finally:
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_delayed_e2_capabilities_never_rewinds_e3_latest_relay_epoch(
    tmp_path: Path,
) -> None:
    """Delayed E2 capabilities (ordinal 2) must not rewind live/abandoned E3 on direct /reports."""
    import threading
    import time
    from types import SimpleNamespace
    from typing import cast

    from omnigent.inner.acp_extension_relay import AgentRequestRouter
    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    class _RelayStub:
        def __init__(self, count: int) -> None:
            self.activity_count = count

    class _OptedExecutorStub:
        def __init__(self, *, initial_relay_count: int, native_epoch: str | None) -> None:
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants=("com.example/demo@1",))
            self._relay = _RelayStub(initial_relay_count)
            self._agent_request_router = AgentRequestRouter(relay=cast(Any, self._relay))
            self._native_epoch = native_epoch
            self._session_id = "native-rewind-e3"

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

        def close_timeout(self) -> float:
            return 1.0

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    session_id = "conv-rewind-e3"
    generation = "gen-rewind-e3"
    root_native = "native-rewind-e3"
    exec1 = _OptedExecutorStub(initial_relay_count=1, native_epoch="epoch-r1")

    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, exec1),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-rewind-e3",
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    adapter._opted_epoch_seen = True
    adapter._opted_session_id = root_native
    adapter._relay_feature_supported = True
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch("epoch-r1")
    journal.bind_native_session("epoch-r1", root_native)

    try:
        async with httpx.AsyncClient(
            base_url="http://harness",
            transport=httpx.ASGITransport(app=harness_app),
            headers={"Authorization": "Bearer test-token"},
        ) as client:
            # 1. Record E1 (ordinal 1) via capabilities and abandon E1.
            caps_e1 = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps_e1.status_code == 200
            assert caps_e1.json()["epoch_ordinal"] == 1
            adapter._abandon_executor(cast(Any, exec1))

            # 2. Bind E2 (ordinal 2, count 8) and hold E2's first identity_for_epoch call.
            journal.begin_native_epoch("epoch-r2")
            journal.bind_native_session("epoch-r2", root_native)
            exec2 = _OptedExecutorStub(initial_relay_count=8, native_epoch="epoch-r2")
            adapter._executor = cast(Any, exec2)

            e2_entered = threading.Event()
            e2_release = threading.Event()
            orig_caps = journal.capabilities_snapshot

            def _hold_e2_caps(
                native_epoch: str | None,
                *,
                subscriber_generation: str | None = None,
            ) -> tuple[int, int, str, int | None]:
                if native_epoch == "epoch-r2":
                    e2_entered.set()
                    e2_release.wait(timeout=5.0)
                return orig_caps(native_epoch, subscriber_generation=subscriber_generation)

            journal.capabilities_snapshot = _hold_e2_caps  # type: ignore[method-assign]
            try:
                delayed_e2_task = asyncio.create_task(
                    client.get(f"/v1/sessions/{session_id}/reports/capabilities")
                )
                assert await asyncio.to_thread(e2_entered.wait, 5.0)

                # 3. Abandon E2 (recording count 8), then bind & abandon E3 (count 3)
                #    without ever issuing a capabilities query for E3.
                adapter._abandon_executor(cast(Any, exec2))
                journal.begin_native_epoch("epoch-r3")
                journal.bind_native_session("epoch-r3", root_native)
                exec3 = _OptedExecutorStub(initial_relay_count=3, native_epoch="epoch-r3")
                adapter._executor = cast(Any, exec3)
                adapter._abandon_executor(cast(Any, exec3))

                # 4. Start a 500ms direct /reports poll at E3's count 3 and release delayed E2
                #    at 60ms. The poll must NOT wake early with E2's stale count 8.
                async def _release_e2() -> None:
                    await asyncio.sleep(0.06)
                    e2_release.set()

                started = time.monotonic()
                release_task = asyncio.create_task(_release_e2())
                reports_resp = await client.get(
                    f"/v1/sessions/{session_id}/reports",
                    params={
                        "after": 0,
                        "subscriber_generation": generation,
                        "limit": 100,
                        "wait_ms": 500,
                        "after_relay_activity": 3,
                    },
                )
                await release_task
                delayed_e2_resp = await delayed_e2_task
                elapsed = time.monotonic() - started
                assert delayed_e2_resp.status_code == 200
                assert delayed_e2_resp.json()["native_epoch"] == "epoch-r2"
                assert delayed_e2_resp.json()["relay_activity_count"] == 8
                assert reports_resp.status_code == 200
                assert reports_resp.json()["relay_activity_count"] == 3
                assert elapsed >= 0.35, (
                    f"Direct /reports woke prematurely ({elapsed:.2f}s) from delayed E2 caps"
                )
            finally:
                e2_release.set()
                journal.capabilities_snapshot = orig_caps  # type: ignore[method-assign]
    finally:
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_subscriber_discards_stale_same_journal_capabilities_after_epoch_advance(
    tmp_path: Path,
) -> None:
    """Delayed E1 refresh_source_status must not clobber E2's ordinal or raise retired-epoch."""
    import threading
    from types import SimpleNamespace
    from typing import cast

    from omnigent.inner.acp_extension_relay import AgentRequestRouter
    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    class _RelayStub:
        def __init__(self, count: int) -> None:
            self.activity_count = count

    class _OptedExecutorStub:
        def __init__(self, *, native_epoch: str) -> None:
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants=("com.example/demo@1",))
            self._relay = _RelayStub(0)
            self._agent_request_router = AgentRequestRouter(relay=cast(Any, self._relay))
            self._native_epoch = native_epoch
            self._session_id = "native-sub-stale"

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

        def close_timeout(self) -> float:
            return 1.0

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    session_id = "conv-sub-stale"
    generation = "gen-sub-stale"
    root_native = "native-sub-stale"
    exec1 = _OptedExecutorStub(native_epoch="epoch-s1")

    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, exec1),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-sub-stale",
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    adapter._opted_epoch_seen = True
    adapter._opted_session_id = root_native
    adapter._relay_feature_supported = True
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch("epoch-s1")
    journal.bind_native_session("epoch-s1", root_native)

    async def _server_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True})

    async def _noop_activity(_parent_id: str, _active: bool) -> None:
        return None

    async def _noop_lease(_parent_id: str, _child_key: str, _active: bool) -> None:
        return None

    async def _noop_lookup_children(_parent_id: str) -> list[dict[str, Any]]:
        return []

    async def _noop_recover_open_child(_parent_id: str, _child_id: str, _reason: str) -> None:
        return None

    try:
        async with (
            httpx.AsyncClient(
                base_url="http://harness",
                transport=httpx.ASGITransport(app=harness_app),
                headers={"Authorization": "Bearer test-token"},
            ) as harness_client,
            httpx.AsyncClient(
                base_url="http://server",
                transport=httpx.MockTransport(_server_handler),
            ) as server_client,
        ):
            subscriber = AcpSessionReportSubscriber(
                parent_id=session_id,
                harness_client=harness_client,
                server_client=server_client,
                activity_callback=_noop_activity,
                lease_callback=_noop_lease,
                note_activity=lambda _parent_id: None,
                lookup_children=_noop_lookup_children,
                recover_open_child=_noop_recover_open_child,
                generation=generation,
                connection_admission_id="adm-sub-stale",
                runtime_incarnation=1,
            )

            # 1. Activate E1 via refresh_source_status.
            assert await subscriber.refresh_source_status() is False
            assert subscriber.active_native_epoch == "epoch-s1"
            assert subscriber._epoch_ordinal == 1

            # 2. Hold a second E1 refresh_source_status inside capabilities_snapshot.
            e1_entered = threading.Event()
            e1_release = threading.Event()
            orig_caps = journal.capabilities_snapshot

            def _hold_e1_caps(
                native_epoch: str | None,
                *,
                subscriber_generation: str | None = None,
            ) -> tuple[int, int, str, int | None]:
                if native_epoch == "epoch-s1":
                    e1_entered.set()
                    e1_release.wait(timeout=5.0)
                return orig_caps(native_epoch, subscriber_generation=subscriber_generation)

            journal.capabilities_snapshot = _hold_e1_caps  # type: ignore[method-assign]
            try:
                delayed_refresh = asyncio.create_task(subscriber.refresh_source_status())
                assert await asyncio.to_thread(e1_entered.wait, 5.0)

                # 3. Bind E2 and activate it via _read_available_reports(wait_ms=0).
                adapter._abandon_executor(cast(Any, exec1))
                journal.begin_native_epoch("epoch-s2")
                journal.bind_native_session("epoch-s2", root_native)
                exec2 = _OptedExecutorStub(native_epoch="epoch-s2")
                adapter._executor = cast(Any, exec2)

                await subscriber._read_available_reports(wait_ms=0)
                assert subscriber.active_native_epoch == "epoch-s2"
                assert subscriber._epoch_ordinal == 2

                # 4. Release delayed E1 refresh: must discard cleanly without raising
                #    or clobbering E2's active epoch or ordinal.
                e1_release.set()
                failed = await delayed_refresh
                assert failed is False
                assert subscriber.active_native_epoch == "epoch-s2"
                assert subscriber._epoch_ordinal == 2
            finally:
                e1_release.set()
                journal.capabilities_snapshot = orig_caps  # type: ignore[method-assign]
    finally:
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_cancelled_resume_after_bind_native_session_advances_direct_reports_to_e2(
    tmp_path: Path,
) -> None:
    """Canceling resume right after bind_native_session commits E2 must advance /reports to E2."""
    import threading
    import time
    from types import SimpleNamespace
    from typing import cast

    from omnigent.inner import acp_resume as _acp_resume
    from omnigent.inner.acp_extension_relay import AgentRequestRouter
    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    class _RelayStub:
        def __init__(self, count: int) -> None:
            self.activity_count = count

    class _OptedExecutorStub:
        def __init__(
            self,
            *,
            initial_relay_count: int,
            native_epoch: str | None,
            session_id: str | None,
            sink: Any,
        ) -> None:
            self._config = SimpleNamespace(name="fake-acp", acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants=("com.example/demo@1",))
            self._relay = _RelayStub(initial_relay_count)
            self._agent_request_router = AgentRequestRouter(relay=cast(Any, self._relay))
            self._native_epoch = native_epoch
            self._session_id = session_id
            self._session_report_sink = sink
            self._active_session_action_origin = ("act-1", "root", "conv", "ctx-gen-2")
            self._resume_target: Any = None
            self._expected_resume_session_id: str | None = None
            self._resume_supported = True
            self._cwd = str(tmp_path)
            self._proc = None
            self._standard_associations: dict[str, Any] = {}
            self._session_translation_contexts: dict[str, Any] = {}
            self._root_tool_call_scopes: dict[str, Any] = {}
            self._standard_subagents_enabled = False
            self._session_reports_enabled = True
            self._session_reports_negotiated = False
            self._extension_negotiation = None
            self._extension_negotiation_committed = False
            self._active_model = None
            self._initial_model = None
            self._authenticated = False
            self._initialized = False
            self._reader_task = None
            self._pending: dict[Any, Any] = {}
            self._queue: asyncio.Queue[Any] = asyncio.Queue()
            self._process_exit_error = None

        def supports_session_reports(self) -> bool:
            return True

        def session_report_status(self) -> SessionReportStatus:
            return SessionReportStatus(state="active", prompt_started=True)

        def enable_standard_subagents(self) -> None:
            return None

        def bind_session_action_origin(self, _token: str | None) -> None:
            return None

        def set_session_report_sink(self, sink: Any) -> None:
            self._session_report_sink = sink

        def close_timeout(self) -> float:
            return 1.0

        def _session_mcp_servers(self) -> list[Any]:
            return []

        async def _start_process(self) -> None:
            return None

        async def _ensure_initialized(self) -> None:
            self._resume_supported = True

        async def _rpc(
            self, _method: str, _params: dict[str, Any], *, timeout: float = 30.0
        ) -> dict[str, Any]:
            return {"result": {"sessionId": "native-cancel-bind"}}

        async def _call_report_sink(self, operation: Any, *args: Any) -> Any:
            done = getattr(self, "_last_sink_done", None)

            def _run() -> Any:
                try:
                    return operation(*args)
                finally:
                    if isinstance(done, threading.Event):
                        done.set()

            return await asyncio.to_thread(_run)

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    session_id = "conv-cancel-bind"
    generation = "gen-cancel-bind"
    root_native = "native-cancel-bind"
    exec_holder: list[_OptedExecutorStub] = []

    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, exec_holder.pop(0)),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-cancel-bind",
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id

    exec1 = _OptedExecutorStub(
        initial_relay_count=8, native_epoch="epoch-cb-1", session_id=root_native, sink=None
    )
    exec_holder.append(exec1)
    await adapter.on_startup(session_id)
    adapter._opted_epoch_seen = True
    adapter._opted_session_id = root_native
    adapter._relay_feature_supported = True
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch("epoch-cb-1")
    journal.bind_native_session("epoch-cb-1", root_native)

    try:
        async with httpx.AsyncClient(
            base_url="http://harness",
            transport=httpx.ASGITransport(app=harness_app),
            headers={"Authorization": "Bearer test-token"},
        ) as client:
            # 1. Prime E1 at relay_activity_count == 8, then abandon E1.
            caps1 = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps1.status_code == 200
            assert caps1.json()["relay_activity_count"] == 8
            adapter._abandon_executor(cast(Any, exec1))

            # 2. Prepare a replacement executor resuming on a new context_generation
            #    so resume_acp_session opens a new report epoch E2 via bind_native_session.
            exec2 = _OptedExecutorStub(
                initial_relay_count=0, native_epoch=None, session_id=None, sink=journal
            )
            exec_holder.append(exec2)
            from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE

            req = SimpleNamespace(
                _acp_extensions=("com.example/demo@1",),
                _acp_resume_session_id=root_native,
                _standard_acp_report_features=frozenset({EXTENSION_RELAY_FEATURE}),
            )
            prepared = await _acp_resume.prepare_adapter_executor(adapter, req)
            assert prepared is exec2
            target = exec2._resume_target
            assert target is not None
            # Force new context_generation mismatch so Phase 2 opens a new epoch E2.
            exec2._resume_target = _acp_resume.ResumeTarget(
                session_id=target.session_id,
                native_epoch="epoch-cb-1",
                context_generation="ctx-gen-1",
                next_ingress_sequence=target.next_ingress_sequence,
            )

            bind_committed = threading.Event()
            release_bind = threading.Event()
            orig_bind = journal.bind_native_session
            committed_epochs: list[str] = []

            def _pause_after_bind(native_epoch: str, native_session_id: str) -> None:
                orig_bind(native_epoch, native_session_id)
                committed_epochs.append(native_epoch)
                bind_committed.set()
                release_bind.wait(timeout=5.0)

            journal.bind_native_session = _pause_after_bind  # type: ignore[method-assign]
            bind_worker_done = threading.Event()
            try:
                resume_task = asyncio.create_task(
                    _acp_resume.start_and_resume_session(exec2, exec2._resume_target)
                )
                assert await asyncio.to_thread(bind_committed.wait, 5.0)
                exec2._last_sink_done = bind_worker_done  # type: ignore[attr-defined]
                # Cancel resume_task while to_thread is still paused right after bind commits,
                # then release the worker thread so it finishes recording E2 without resuming
                # the canceled coroutine.
                resume_task.cancel()
                release_bind.set()
                with pytest.raises(asyncio.CancelledError):
                    await resume_task
                # Wait briefly for the already-released worker thread to exit _bind_and_record.
                for _ in range(50):
                    if exec2._native_epoch is not None:
                        break
                    await asyncio.sleep(0.01)
            finally:
                release_bind.set()
                journal.bind_native_session = orig_bind  # type: ignore[method-assign]

            assert len(committed_epochs) == 1
            e2_epoch = committed_epochs[0]
            assert e2_epoch != "epoch-cb-1"
            adapter._abandon_executor(cast(Any, exec2))

            # 3. Both capabilities AND direct /reports must report E2 at count 0 (not E1's 8).
            caps2 = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps2.status_code == 200
            assert caps2.json()["native_epoch"] == e2_epoch
            assert caps2.json().get("relay_activity_count", 0) == 0

            started = time.monotonic()
            reports_resp = await client.get(
                f"/v1/sessions/{session_id}/reports",
                params={
                    "after": 0,
                    "subscriber_generation": generation,
                    "limit": 100,
                    "wait_ms": 500,
                    "after_relay_activity": 0,
                },
            )
            elapsed = time.monotonic() - started
            assert reports_resp.status_code == 200
            assert reports_resp.json().get("relay_activity_count", 0) == 0
            assert elapsed >= 0.35, (
                f"Direct /reports woke prematurely ({elapsed:.2f}s) with stale E1 count"
            )
    finally:
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_delayed_e1_activation_ack_never_overwrites_e2_grant_or_relay_cursor(
    tmp_path: Path,
) -> None:
    """Delayed E1 activation HTTP ack must not overwrite E2's grant or relay_activity_count."""
    import json
    import time
    from types import SimpleNamespace
    from typing import cast

    from omnigent.inner.acp_extension_relay import AgentRequestRouter
    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    class _RelayStub:
        def __init__(self, count: int) -> None:
            self.activity_count = count

    class _OptedExecutorStub:
        def __init__(self, *, initial_relay_count: int, native_epoch: str) -> None:
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants=("com.example/demo@1",))
            self._relay = _RelayStub(initial_relay_count)
            self._agent_request_router = AgentRequestRouter(relay=cast(Any, self._relay))
            self._native_epoch = native_epoch
            self._session_id = "native-act-ack"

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

        def close_timeout(self) -> float:
            return 1.0

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    session_id = "conv-act-ack"
    generation = "gen-act-ack"
    root_native = "native-act-ack"
    exec1 = _OptedExecutorStub(initial_relay_count=8, native_epoch="epoch-aa-1")

    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, exec1),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-act-ack",
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    adapter._opted_epoch_seen = True
    adapter._opted_session_id = root_native
    adapter._relay_feature_supported = True
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch("epoch-aa-1")
    journal.bind_native_session("epoch-aa-1", root_native)

    e1_act_entered = asyncio.Event()
    e1_act_release = asyncio.Event()

    async def _server_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if (
            body.get("type") == "external_acp_report_epoch_activate"
            and body.get("data", {}).get("native_epoch") == "epoch-aa-1"
        ):
            e1_act_entered.set()
            await e1_act_release.wait()
        return httpx.Response(200, json={"ok": True})

    async def _noop_activity(_parent_id: str, _active: bool) -> None:
        return None

    async def _noop_lease(_parent_id: str, _child_key: str, _active: bool) -> None:
        return None

    async def _noop_lookup_children(_parent_id: str) -> list[dict[str, Any]]:
        return []

    async def _noop_recover_open_child(_parent_id: str, _child_id: str, _reason: str) -> None:
        return None

    try:
        async with (
            httpx.AsyncClient(
                base_url="http://harness",
                transport=httpx.ASGITransport(app=harness_app),
                headers={"Authorization": "Bearer test-token"},
            ) as harness_client,
            httpx.AsyncClient(
                base_url="http://server",
                transport=httpx.MockTransport(_server_handler),
            ) as server_client,
        ):
            subscriber = AcpSessionReportSubscriber(
                parent_id=session_id,
                harness_client=harness_client,
                server_client=server_client,
                activity_callback=_noop_activity,
                lease_callback=_noop_lease,
                note_activity=lambda _parent_id: None,
                lookup_children=_noop_lookup_children,
                recover_open_child=_noop_recover_open_child,
                generation=generation,
                connection_admission_id="adm-act-ack",
                runtime_incarnation=1,
            )

            # 1. Start E1 capabilities (count 8) and pause inside E1's activation HTTP POST.
            e1_task = asyncio.create_task(subscriber.refresh_source_status())
            await asyncio.wait_for(e1_act_entered.wait(), timeout=5.0)

            # 2. Advance to E2 (count 3) and activate it cleanly.
            adapter._abandon_executor(cast(Any, exec1))
            journal.begin_native_epoch("epoch-aa-2")
            journal.bind_native_session("epoch-aa-2", root_native)
            exec2 = _OptedExecutorStub(initial_relay_count=3, native_epoch="epoch-aa-2")
            adapter._executor = cast(Any, exec2)

            await subscriber._read_available_reports(wait_ms=0)
            assert subscriber.active_native_epoch == "epoch-aa-2"
            assert subscriber._epoch_ordinal == 2
            assert subscriber._last_relay_activity_count == 3
            e2_grant = subscriber._active_epoch_grant
            assert e2_grant is not None and e2_grant[4] == "epoch-aa-2"

            # 3. Release delayed E1 activation HTTP ack.
            e1_act_release.set()
            assert await e1_task is False

            # E2 must keep its grant and relay cursor 3 (not overwritten to E1's grant / 8).
            assert subscriber.active_native_epoch == "epoch-aa-2"
            assert subscriber._epoch_ordinal == 2
            assert subscriber._active_epoch_grant == e2_grant
            assert subscriber._last_relay_activity_count == 3

            # 4. E2 count 3 -> 4 must wake a waiting 500ms /reports poll immediately.
            async def _bump_e2() -> None:
                await asyncio.sleep(0.05)
                exec2._relay.activity_count += 1

            started = time.monotonic()
            bump_task = asyncio.create_task(_bump_e2())
            had_activity = await subscriber._read_available_reports(wait_ms=500)
            await bump_task
            elapsed = time.monotonic() - started
            assert had_activity is True
            assert subscriber._last_relay_activity_count == 4
            assert elapsed < 0.35, f"Expected immediate E2 wakeup at 4, waited {elapsed:.2f}s"
    finally:
        e1_act_release.set()
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_delayed_e2_child_lease_release_never_overwrites_e3_ordinal_or_grant(
    tmp_path: Path,
) -> None:
    """Pausing E2 in child lease release until E3 is active must leave E3 ordinal/grant intact."""
    from types import SimpleNamespace
    from typing import cast

    from omnigent.inner.acp_extension_relay import AgentRequestRouter
    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    class _RelayStub:
        def __init__(self, count: int) -> None:
            self.activity_count = count

    class _OptedExecutorStub:
        def __init__(self, *, native_epoch: str) -> None:
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants=("com.example/demo@1",))
            self._relay = _RelayStub(0)
            self._agent_request_router = AgentRequestRouter(relay=cast(Any, self._relay))
            self._native_epoch = native_epoch
            self._session_id = "native-lease-pause"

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

        def close_timeout(self) -> float:
            return 1.0

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    session_id = "conv-lease-pause"
    generation = "gen-lease-pause"
    root_native = "native-lease-pause"
    exec1 = _OptedExecutorStub(native_epoch="epoch-lp-1")

    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, exec1),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-lease-pause",
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    adapter._opted_epoch_seen = True
    adapter._opted_session_id = root_native
    adapter._relay_feature_supported = True
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch("epoch-lp-1")
    journal.bind_native_session("epoch-lp-1", root_native)

    e2_lease_entered = asyncio.Event()
    e2_lease_release = asyncio.Event()
    paused_once = False

    async def _server_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True})

    async def _noop_activity(_parent_id: str, _active: bool) -> None:
        return None

    async def _lease_cb(_parent_id: str, child_key: str, active: bool) -> None:
        nonlocal paused_once
        if not active and child_key == "child-e1" and not paused_once:
            paused_once = True
            e2_lease_entered.set()
            await e2_lease_release.wait()

    async def _noop_lookup_children(_parent_id: str) -> list[dict[str, Any]]:
        return []

    async def _noop_recover_open_child(_parent_id: str, _child_id: str, _reason: str) -> None:
        return None

    try:
        async with (
            httpx.AsyncClient(
                base_url="http://harness",
                transport=httpx.ASGITransport(app=harness_app),
                headers={"Authorization": "Bearer test-token"},
            ) as harness_client,
            httpx.AsyncClient(
                base_url="http://server",
                transport=httpx.MockTransport(_server_handler),
            ) as server_client,
        ):
            subscriber = AcpSessionReportSubscriber(
                parent_id=session_id,
                harness_client=harness_client,
                server_client=server_client,
                activity_callback=_noop_activity,
                lease_callback=_lease_cb,
                note_activity=lambda _parent_id: None,
                lookup_children=_noop_lookup_children,
                recover_open_child=_noop_recover_open_child,
                generation=generation,
                connection_admission_id="adm-lease-pause",
                runtime_incarnation=1,
            )

            # 1. Activate E1 and attach an active E1 child lease.
            assert await subscriber.refresh_source_status() is False
            assert subscriber.active_native_epoch == "epoch-lp-1"
            subscriber._active_children.add("child-e1")
            subscriber._child_native_epochs["child-e1"] = "epoch-lp-1"

            # 2. Switch harness to E2 and pause E2 inside child lease release.
            adapter._abandon_executor(cast(Any, exec1))
            journal.begin_native_epoch("epoch-lp-2")
            journal.bind_native_session("epoch-lp-2", root_native)
            exec2 = _OptedExecutorStub(native_epoch="epoch-lp-2")
            adapter._executor = cast(Any, exec2)

            e2_task = asyncio.create_task(subscriber.refresh_source_status())
            await asyncio.wait_for(e2_lease_entered.wait(), timeout=5.0)

            # 3. While E2 is paused, advance harness to E3 and activate E3 cleanly.
            adapter._abandon_executor(cast(Any, exec2))
            journal.begin_native_epoch("epoch-lp-3")
            journal.bind_native_session("epoch-lp-3", root_native)
            exec3 = _OptedExecutorStub(native_epoch="epoch-lp-3")
            adapter._executor = cast(Any, exec3)

            e3_task = asyncio.create_task(subscriber._read_available_reports(wait_ms=0))
            for _ in range(100):
                if subscriber.active_native_epoch == "epoch-lp-3":
                    break
                await asyncio.sleep(0.01)
            assert subscriber.active_native_epoch == "epoch-lp-3"
            assert subscriber._epoch_ordinal == 3

            # 4. Release paused E2 lease callback: must stay at E3 with ordinal 3 and E3's grant.
            e2_lease_release.set()
            e2_result, _ = await asyncio.gather(e2_task, e3_task)
            assert e2_result is False
            assert subscriber.active_native_epoch == "epoch-lp-3"
            assert subscriber._epoch_ordinal == 3
            e3_grant = subscriber._active_epoch_grant
            assert e3_grant is not None and e3_grant[4] == "epoch-lp-3"
    finally:
        e2_lease_release.set()
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_monotonic_relay_epoch_blocks_e1_leak_and_delayed_e2_rewind(
    tmp_path: Path,
) -> None:
    """Capabilities advance direct /reports monotonically to committed E2 even before bind returns,
    and a delayed E2 bind worker returning after E3 never rewinds direct /reports back to E2."""
    import threading
    import time
    from types import SimpleNamespace
    from typing import cast

    from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE
    from omnigent.inner import acp_resume as _acp_resume
    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    class _FakeRouter:
        def __init__(self, count: int) -> None:
            self.relay = SimpleNamespace(activity_count=count)

    class _OptedExecutorStub:
        def __init__(
            self,
            *,
            native_epoch: str | None = None,
            relay_count: int = 0,
            sink: Any = None,
        ) -> None:
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants={"com.example/demo@1": object()})
            self._native_epoch = native_epoch
            self._agent_request_router = _FakeRouter(relay_count)
            self._session_report_sink = sink
            self._proc = SimpleNamespace(returncode=None, stdin=None)
            self._cwd = str(tmp_path)
            self._resume_supported = True
            self._resume_target: Any = None
            self._expected_resume_session_id: str | None = None
            self._session_id: str | None = None
            self._system_prompt_sent = False
            self._next_ingress_sequence = 1
            self._native_context_generation: str | None = None
            self._active_session_action_origin: Any = None
            self._standard_subagents_enabled = False
            self._standard_associations: dict[str, Any] = {}
            self._session_translation_contexts: dict[str, Any] = {}
            self._active_model = None
            self._initial_model = None
            self._authenticated = False
            self._initialized = False
            self._reader_task = None
            self._pending: dict[Any, Any] = {}
            self._queue: asyncio.Queue[Any] = asyncio.Queue()
            self._process_exit_error = None

        def supports_session_reports(self) -> bool:
            return True

        def session_report_status(self) -> SessionReportStatus:
            return SessionReportStatus(state="active", prompt_started=True)

        def enable_standard_subagents(self) -> None:
            return None

        def bind_session_action_origin(self, _token: str | None) -> None:
            return None

        def set_session_report_sink(self, sink: Any) -> None:
            self._session_report_sink = sink

        def close_timeout(self) -> float:
            return 1.0

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        def _session_mcp_servers(self) -> list[Any]:
            return []

        async def _start_process(self) -> None:
            return None

        async def _ensure_initialized(self) -> None:
            return None

        async def _rpc(
            self, _method: str, _params: dict[str, Any], *, timeout: float = 30.0
        ) -> dict[str, Any]:
            return {"result": {"sessionId": "native-mono-session"}}

        async def _call_report_sink(self, operation: Any, *args: Any) -> Any:
            return await asyncio.to_thread(operation, *args)

        async def _reset_agent_request_router(self) -> None:
            return None

        async def _terminate_process(self) -> None:
            return None

        async def close(self) -> None:
            return None

    session_id = "conv-mono-relay-epoch"
    generation = "gen-mono-1"
    root_native = "native-mono-session"
    exec1 = _OptedExecutorStub(native_epoch="epoch-mono-1", relay_count=8)
    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, exec1),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-mono-relay",
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    adapter._opted_epoch_seen = True
    adapter._opted_session_id = root_native
    adapter._relay_feature_supported = True
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch("epoch-mono-1")
    journal.bind_native_session("epoch-mono-1", root_native)

    bind_committed = threading.Event()
    release_e2_bind = threading.Event()
    e2_worker_finished = threading.Event()
    e2_epoch_box: list[str] = []

    try:
        async with httpx.AsyncClient(
            base_url="http://harness",
            transport=httpx.ASGITransport(app=harness_app),
            headers={"Authorization": "Bearer test-token"},
        ) as client:
            # 1. Observe E1 at relay count 8, then abandon E1.
            caps1 = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps1.status_code == 200
            assert caps1.json()["native_epoch"] == "epoch-mono-1"
            assert caps1.json()["relay_activity_count"] == 8
            adapter._abandon_executor(cast(Any, exec1))

            # 2. Start E2 resume; pause worker right after durable bind_native_session commit.
            exec2 = _OptedExecutorStub(native_epoch=None, relay_count=0, sink=journal)
            adapter._executor = cast(Any, exec2)
            req = SimpleNamespace(
                _acp_extensions=("com.example/demo@1",),
                _acp_resume_session_id=root_native,
                _standard_acp_report_features=frozenset({EXTENSION_RELAY_FEATURE}),
            )
            await _acp_resume.prepare_adapter_executor(adapter, req)
            exec2._resume_target = _acp_resume.ResumeTarget(
                session_id=root_native,
                native_epoch=None,
                context_generation=None,
                next_ingress_sequence=1,
            )

            orig_bind = journal.bind_native_session

            def _pause_e2_bind(epoch: str, sid: str) -> None:
                orig_bind(epoch, sid)
                e2_epoch_box.append(epoch)
                bind_committed.set()
                release_e2_bind.wait(timeout=5.0)

            journal.bind_native_session = _pause_e2_bind  # type: ignore[method-assign]
            orig_call_sink = exec2._call_report_sink

            async def _tracked_call_sink(operation: Any, *args: Any) -> Any:
                if getattr(operation, "__name__", "") == "_bind_and_record":

                    def _wrap(*inner_args: Any) -> Any:
                        try:
                            return operation(*inner_args)
                        finally:
                            e2_worker_finished.set()

                    return await orig_call_sink(_wrap, *args)
                return await orig_call_sink(operation, *args)

            exec2._call_report_sink = _tracked_call_sink  # type: ignore[method-assign]

            resume_task = asyncio.create_task(
                _acp_resume.start_and_resume_session(exec2, exec2._resume_target)
            )
            assert await asyncio.to_thread(bind_committed.wait, 5.0)
            journal.bind_native_session = orig_bind  # type: ignore[method-assign]

            # Cancel E2 while its worker is STILL paused, and abandon exec2.
            resume_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await resume_task
            adapter._abandon_executor(cast(Any, exec2))

            assert len(e2_epoch_box) == 1
            e2_epoch = e2_epoch_box[0]

            # Part A: BEFORE any /reports/capabilities fetch and BEFORE E2's bind worker returns,
            # direct /reports must immediately see committed E2 (count 0, NOT E1's stale 8) and
            # honor wait_ms instead of falsely waking on E1's count 8.
            t_direct = time.monotonic()
            direct_before_caps = await client.get(
                f"/v1/sessions/{session_id}/reports",
                params={
                    "after": 0,
                    "subscriber_generation": generation,
                    "limit": 100,
                    "wait_ms": 250,
                    "after_relay_activity": 0,
                },
            )
            elapsed_direct = time.monotonic() - t_direct
            assert direct_before_caps.status_code == 200
            assert direct_before_caps.json().get("relay_activity_count", 0) == 0
            assert elapsed_direct >= 0.15

            caps2 = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps2.status_code == 200
            assert caps2.json()["native_epoch"] == e2_epoch
            assert caps2.json().get("relay_activity_count", 0) == 0

            # Give E2 a known relay watermark of 8 (from activity recorded under E2),
            # then bind & observe E3 (ordinal 3, count 3) and abandon E3.
            exec2_active = _OptedExecutorStub(native_epoch=e2_epoch, relay_count=8, sink=journal)
            adapter._executor = cast(Any, exec2_active)
            caps2_active = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps2_active.status_code == 200
            assert caps2_active.json()["relay_activity_count"] == 8
            adapter._abandon_executor(cast(Any, exec2_active))

            journal.begin_native_epoch("epoch-mono-3")
            journal.bind_native_session("epoch-mono-3", root_native)
            exec3 = _OptedExecutorStub(native_epoch="epoch-mono-3", relay_count=3, sink=journal)
            adapter._executor = cast(Any, exec3)
            _acp_resume.note_adapter_report_source(adapter, exec3)
            caps3 = await client.get(f"/v1/sessions/{session_id}/reports/capabilities")
            assert caps3.status_code == 200
            assert caps3.json()["native_epoch"] == "epoch-mono-3"
            assert caps3.json()["relay_activity_count"] == 3
            adapter._abandon_executor(cast(Any, exec3))

            # Part B: Release delayed E2 bind worker now that E3 (ordinal 3) is active/abandoned.
            release_e2_bind.set()
            assert await asyncio.to_thread(e2_worker_finished.wait, 5.0)

            # Direct /reports?wait_ms=250&after_relay_activity=3 must stay on E3 (count 3)
            # and wait cleanly — NOT rewind to E2 (count 8) and return immediately!
            t0 = time.monotonic()
            direct_after_e2_release = await client.get(
                f"/v1/sessions/{session_id}/reports",
                params={
                    "after": 0,
                    "subscriber_generation": generation,
                    "limit": 100,
                    "wait_ms": 250,
                    "after_relay_activity": 3,
                },
            )
            elapsed = time.monotonic() - t0
            assert direct_after_e2_release.status_code == 200
            assert direct_after_e2_release.json().get("relay_activity_count", 0) == 3
            assert elapsed >= 0.12
    finally:
        release_e2_bind.set()
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_delayed_owner_a_activation_ack_never_overwrites_owner_b_grant(
    tmp_path: Path,
) -> None:
    """A delayed activation ack from admission A (incarnation 1) must not overwrite
    admission B (incarnation 2)'s active epoch grant on the same native_epoch."""
    import json
    from types import SimpleNamespace
    from typing import cast

    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    class _OptedExecutorStub:
        def __init__(self, *, native_epoch: str) -> None:
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants={"com.example/demo@1": object()})
            self._native_epoch = native_epoch
            self._agent_request_router = None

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

        def close_timeout(self) -> float:
            return 1.0

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    session_id = "conv-owner-ack-fence"
    generation = "gen-owner-1"
    root_native = "native-owner-ack"
    exec1 = _OptedExecutorStub(native_epoch="epoch-own-1")
    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, exec1),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-owner-ack",
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    adapter._opted_epoch_seen = True
    adapter._opted_session_id = root_native
    adapter._relay_feature_supported = True
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch("epoch-own-1")
    journal.bind_native_session("epoch-own-1", root_native)

    owner_a_act_entered = asyncio.Event()
    owner_a_act_release = asyncio.Event()

    async def _server_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        data = payload.get("data", {})
        if (
            payload.get("type") == "external_acp_report_epoch_activate"
            and data.get("connection_admission_id") == "adm-owner-a"
        ):
            owner_a_act_entered.set()
            await owner_a_act_release.wait()
        return httpx.Response(200, json={"ok": True})

    async def _noop_activity(_parent_id: str, _active: bool) -> None:
        return None

    async def _noop_lease(_parent_id: str, _child_key: str, _active: bool) -> None:
        return None

    async def _noop_lookup_children(_parent_id: str) -> list[dict[str, Any]]:
        return []

    async def _noop_recover_open_child(_parent_id: str, _child_id: str, _reason: str) -> None:
        return None

    try:
        async with (
            httpx.AsyncClient(
                base_url="http://harness",
                transport=httpx.ASGITransport(app=harness_app),
                headers={"Authorization": "Bearer test-token"},
            ) as harness_client,
            httpx.AsyncClient(
                base_url="http://server",
                transport=httpx.MockTransport(_server_handler),
            ) as server_client,
        ):
            subscriber = AcpSessionReportSubscriber(
                parent_id=session_id,
                harness_client=harness_client,
                server_client=server_client,
                activity_callback=_noop_activity,
                lease_callback=_noop_lease,
                note_activity=lambda _parent_id: None,
                lookup_children=_noop_lookup_children,
                recover_open_child=_noop_recover_open_child,
                generation=generation,
                connection_admission_id="adm-owner-a",
                runtime_incarnation=1,
            )

            # 1. Start owner A (incarnation 1) activation on E1 and pause at POST.
            owner_a_task = asyncio.create_task(subscriber.refresh_source_status())
            await asyncio.wait_for(owner_a_act_entered.wait(), timeout=5.0)

            # 2. Switch delivery owner to B (incarnation 2) on the same epoch E1.
            await subscriber.refresh_delivery_owner("adm-owner-b", 2)
            assert subscriber._active_epoch_grant == (
                "adm-owner-b",
                2,
                journal.journal_id,
                1,
                "epoch-own-1",
            )

            # 3. Release owner A's delayed 200 OK ack: must NOT overwrite B's grant!
            owner_a_act_release.set()
            assert await owner_a_task is False
            assert subscriber._active_epoch_grant == (
                "adm-owner-b",
                2,
                journal.journal_id,
                1,
                "epoch-own-1",
            )
    finally:
        owner_a_act_release.set()
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_delayed_e1_activation_409_superseded_by_e2_does_not_fail_refresh_source_status(
    tmp_path: Path,
) -> None:
    """A delayed HTTP 409 for retired E1 must be discarded without raising once E2 is active,
    while an HTTP 409 for the current active epoch still raises."""
    import json
    from types import SimpleNamespace
    from typing import cast

    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    class _OptedExecutorStub:
        def __init__(self, *, native_epoch: str) -> None:
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants={"com.example/demo@1": object()})
            self._native_epoch = native_epoch
            self._agent_request_router = None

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

        def close_timeout(self) -> float:
            return 1.0

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    session_id = "conv-409-ack-fence"
    generation = "gen-409-1"
    root_native = "native-409-ack"
    exec1 = _OptedExecutorStub(native_epoch="epoch-409-1")
    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, exec1),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-409-ack",
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    adapter._opted_epoch_seen = True
    adapter._opted_session_id = root_native
    adapter._relay_feature_supported = True
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch("epoch-409-1")
    journal.bind_native_session("epoch-409-1", root_native)

    e1_act_entered = asyncio.Event()
    e1_act_release = asyncio.Event()

    async def _server_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        data = payload.get("data", {})
        if payload.get("type") == "external_acp_report_epoch_activate":
            if data.get("native_epoch") == "epoch-409-1":
                e1_act_entered.set()
                await e1_act_release.wait()
                return httpx.Response(409, json={"detail": "superseded epoch"})
            if data.get("native_epoch") == "epoch-409-3":
                return httpx.Response(409, json={"detail": "active epoch conflict"})
        return httpx.Response(200, json={"ok": True})

    async def _noop_activity(_parent_id: str, _active: bool) -> None:
        return None

    async def _noop_lease(_parent_id: str, _child_key: str, _active: bool) -> None:
        return None

    async def _noop_lookup_children(_parent_id: str) -> list[dict[str, Any]]:
        return []

    async def _noop_recover_open_child(_parent_id: str, _child_id: str, _reason: str) -> None:
        return None

    try:
        async with (
            httpx.AsyncClient(
                base_url="http://harness",
                transport=httpx.ASGITransport(app=harness_app),
                headers={"Authorization": "Bearer test-token"},
            ) as harness_client,
            httpx.AsyncClient(
                base_url="http://server",
                transport=httpx.MockTransport(_server_handler),
            ) as server_client,
        ):
            subscriber = AcpSessionReportSubscriber(
                parent_id=session_id,
                harness_client=harness_client,
                server_client=server_client,
                activity_callback=_noop_activity,
                lease_callback=_noop_lease,
                note_activity=lambda _parent_id: None,
                lookup_children=_noop_lookup_children,
                recover_open_child=_noop_recover_open_child,
                generation=generation,
                connection_admission_id="adm-409-1",
                runtime_incarnation=1,
            )

            # 1. Start E1 refresh and pause at its activation POST.
            e1_task = asyncio.create_task(subscriber.refresh_source_status())
            await asyncio.wait_for(e1_act_entered.wait(), timeout=5.0)

            # 2. Advance harness to E2 and activate E2 cleanly.
            adapter._abandon_executor(cast(Any, exec1))
            journal.begin_native_epoch("epoch-409-2")
            journal.bind_native_session("epoch-409-2", root_native)
            exec2 = _OptedExecutorStub(native_epoch="epoch-409-2")
            adapter._executor = cast(Any, exec2)

            await subscriber._read_available_reports(wait_ms=0)
            assert subscriber.active_native_epoch == "epoch-409-2"
            e2_grant = subscriber._active_epoch_grant
            assert e2_grant is not None and e2_grant[4] == "epoch-409-2"

            # 3. Release E1 with HTTP 409: must NOT raise and must keep E2 active & healthy!
            e1_act_release.set()
            assert await e1_task is False
            assert subscriber.active_native_epoch == "epoch-409-2"
            assert subscriber._active_epoch_grant == e2_grant

            # 4. A 409 on the CURRENT active epoch (E3) must still raise normally.
            adapter._abandon_executor(cast(Any, exec2))
            journal.begin_native_epoch("epoch-409-3")
            journal.bind_native_session("epoch-409-3", root_native)
            exec3 = _OptedExecutorStub(native_epoch="epoch-409-3")
            adapter._executor = cast(Any, exec3)

            with pytest.raises(httpx.HTTPStatusError) as exc_info:
                await subscriber.refresh_source_status()
            assert exc_info.value.response.status_code == 409
    finally:
        e1_act_release.set()
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_refresh_delivery_owner_superseded_during_lease_cleanup_keeps_new_owner(
    tmp_path: Path,
) -> None:
    """When reconnect B/2 pauses inside child-lease release while reconnect C/3 installs its owner
    and grant, releasing B/2 must not overwrite owner back to B/2 or POST a stale admission."""
    import json
    from types import SimpleNamespace
    from typing import cast

    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    class _OptedExecutorStub:
        def __init__(self, *, native_epoch: str) -> None:
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants={"com.example/demo@1": object()})
            self._native_epoch = native_epoch
            self._agent_request_router = None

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

        def close_timeout(self) -> float:
            return 1.0

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    session_id = "conv-refresh-owner-fence"
    generation = "gen-ref-1"
    root_native = "native-ref-owner"
    exec1 = _OptedExecutorStub(native_epoch="epoch-ref-1")
    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, exec1),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-ref-owner",
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    adapter._opted_epoch_seen = True
    adapter._opted_session_id = root_native
    adapter._relay_feature_supported = True
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch("epoch-ref-1")
    journal.bind_native_session("epoch-ref-1", root_native)

    lease_b_entered = asyncio.Event()
    lease_b_release = asyncio.Event()
    paused_once = False
    stale_b_posts: list[dict[str, Any]] = []

    async def _server_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        data = payload.get("data", {})
        if data.get("connection_admission_id") == "adm-owner-b":
            stale_b_posts.append(payload)
            return httpx.Response(409, json={"detail": "superseded admission B"})
        return httpx.Response(200, json={"ok": True})

    async def _noop_activity(_parent_id: str, _active: bool) -> None:
        return None

    async def _pausing_lease(_parent_id: str, child_key: str, active: bool) -> None:
        nonlocal paused_once
        if not active and child_key == "child-stale" and not paused_once:
            paused_once = True
            lease_b_entered.set()
            await lease_b_release.wait()

    async def _noop_lookup_children(_parent_id: str) -> list[dict[str, Any]]:
        return []

    async def _noop_recover_open_child(_parent_id: str, _child_id: str, _reason: str) -> None:
        return None

    try:
        async with (
            httpx.AsyncClient(
                base_url="http://harness",
                transport=httpx.ASGITransport(app=harness_app),
                headers={"Authorization": "Bearer test-token"},
            ) as harness_client,
            httpx.AsyncClient(
                base_url="http://server",
                transport=httpx.MockTransport(_server_handler),
            ) as server_client,
        ):
            subscriber = AcpSessionReportSubscriber(
                parent_id=session_id,
                harness_client=harness_client,
                server_client=server_client,
                activity_callback=_noop_activity,
                lease_callback=_pausing_lease,
                note_activity=lambda _parent_id: None,
                lookup_children=_noop_lookup_children,
                recover_open_child=_noop_recover_open_child,
                generation=generation,
                connection_admission_id="adm-owner-a",
                runtime_incarnation=1,
            )

            # 1. Establish owner A/1 on E1 with an active child lease.
            assert await subscriber.refresh_source_status() is False
            assert subscriber._active_epoch_grant == (
                "adm-owner-a",
                1,
                journal.journal_id,
                1,
                "epoch-ref-1",
            )
            subscriber._active_children.add("child-stale")
            subscriber._child_native_epochs["child-stale"] = "epoch-ref-1"

            # 2. Start reconnect B/2 and pause it inside child-lease release.
            owner_b_task = asyncio.create_task(subscriber.refresh_delivery_owner("adm-owner-b", 2))
            await asyncio.wait_for(lease_b_entered.wait(), timeout=5.0)

            # 3. Reconnect C/3 arrives while B/2 is paused in serialized lease cleanup,
            # synchronously superseding the delivery owner before waiting on the lease lock.
            owner_c_task = asyncio.create_task(subscriber.refresh_delivery_owner("adm-owner-c", 3))
            for _ in range(50):
                if subscriber._connection_admission_id == "adm-owner-c":
                    break
                await asyncio.sleep(0.01)
            assert subscriber._connection_admission_id == "adm-owner-c"
            assert subscriber._runtime_incarnation == 3

            # 4. Release B/2: B/2 exits cleanly without overwriting C/3 or POSTing B/2 (409),
            # and C/3 finishes activating its delivery owner and epoch grant.
            lease_b_release.set()
            await asyncio.gather(owner_b_task, owner_c_task)
            assert stale_b_posts == []
            assert subscriber._connection_admission_id == "adm-owner-c"
            assert subscriber._runtime_incarnation == 3
            assert subscriber._active_epoch_grant == (
                "adm-owner-c",
                3,
                journal.journal_id,
                1,
                "epoch-ref-1",
            )
    finally:
        lease_b_release.set()
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_child_lease_cleanup_serialized_with_same_epoch_reactivation(
    tmp_path: Path,
) -> None:
    """When reconnect B's child-lease cleanup overlaps with a concurrent refresh_source_status()
    reactivating the same epoch E1, both the subscriber and the real HarnessProcessManager must
    keep the active child lease in sync."""
    import time
    from types import SimpleNamespace
    from typing import cast

    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
    from omnigent.runtime.harnesses.process_manager import HarnessProcessManager

    class _OptedExecutorStub:
        def __init__(self, *, native_epoch: str) -> None:
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants={"com.example/demo@1": object()})
            self._native_epoch = native_epoch
            self._agent_request_router = None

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

        def close_timeout(self) -> float:
            return 1.0

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    session_id = "conv-lease-sync"
    generation = "gen-lease-1"
    root_native = "native-lease-sync"
    child_key = "child-live"
    exec1 = _OptedExecutorStub(native_epoch="epoch-lease-1")
    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, exec1),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-lease-sync",
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    adapter._opted_epoch_seen = True
    adapter._opted_session_id = root_native
    adapter._relay_feature_supported = True
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch("epoch-lease-1")
    journal.bind_native_session("epoch-lease-1", root_native)

    process_manager = HarnessProcessManager(tmp_parent=tmp_path / "pm")
    process_manager._entries[session_id] = cast(
        Any,
        SimpleNamespace(
            process=SimpleNamespace(returncode=None),
            last_used_at=time.monotonic(),
        ),
    )

    clear_entered = asyncio.Event()
    clear_release = asyncio.Event()
    paused_once = False

    async def _server_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True})

    async def _noop_activity(_parent_id: str, _active: bool) -> None:
        return None

    from omnigent.runner.acp_resume_support import make_child_lease_callback

    base_pm_lease = make_child_lease_callback(process_manager)

    async def _real_pm_lease(
        sid: str,
        key: str,
        running: bool,
        *,
        can_clear: Any = None,
    ) -> bool:
        nonlocal paused_once
        if not running and key == child_key and not paused_once:
            paused_once = True
            clear_entered.set()
            await clear_release.wait()
        return await base_pm_lease(sid, key, running, can_clear=can_clear)

    async def _noop_lookup_children(_parent_id: str) -> list[dict[str, Any]]:
        return []

    async def _noop_recover_open_child(_parent_id: str, _child_id: str, _reason: str) -> None:
        return None

    try:
        async with (
            httpx.AsyncClient(
                base_url="http://harness",
                transport=httpx.ASGITransport(app=harness_app),
                headers={"Authorization": "Bearer test-token"},
            ) as harness_client,
            httpx.AsyncClient(
                base_url="http://server",
                transport=httpx.MockTransport(_server_handler),
            ) as server_client,
        ):
            subscriber = AcpSessionReportSubscriber(
                parent_id=session_id,
                harness_client=harness_client,
                server_client=server_client,
                activity_callback=_noop_activity,
                lease_callback=_real_pm_lease,
                note_activity=lambda _parent_id: None,
                lookup_children=_noop_lookup_children,
                recover_open_child=_noop_recover_open_child,
                generation=generation,
                connection_admission_id="adm-lease-a",
                runtime_incarnation=1,
            )

            # 1. Establish owner A/1 on E1 with a live child lease in subscriber & ProcessManager.
            assert await subscriber.refresh_source_status() is False
            assert (
                await process_manager.register_background_activity(session_id, child_key) is True
            )
            subscriber._active_children.add(child_key)
            subscriber._child_native_epochs[child_key] = "epoch-lease-1"
            assert child_key in process_manager._background_activities.get(session_id, set())

            # 2. Start reconnect B/2 and pause it right before clear_background_activity runs.
            owner_b_task = asyncio.create_task(subscriber.refresh_delivery_owner("adm-lease-b", 2))
            await asyncio.wait_for(clear_entered.wait(), timeout=5.0)

            # 3. Concurrent refresh_source_status() reactivates E1 while B's cleanup is paused.
            refresh_task = asyncio.create_task(subscriber.refresh_source_status())
            for _ in range(100):
                if subscriber._native_epoch == "epoch-lease-1":
                    break
                await asyncio.sleep(0.01)
            assert subscriber._native_epoch == "epoch-lease-1"

            # 4. Release B's cleanup and wait for both tasks to settle.
            clear_release.set()
            await asyncio.gather(owner_b_task, refresh_task)

            # Both subscriber and real HarnessProcessManager must agree on the active child lease!
            assert subscriber.is_busy is True
            assert child_key in subscriber._active_children
            assert child_key in process_manager._background_activities.get(session_id, set())

            # A subsequent refresh must also keep both in sync.
            assert await subscriber.refresh_source_status() is False
            assert subscriber.is_busy is True
            assert child_key in subscriber._active_children
            assert child_key in process_manager._background_activities.get(session_id, set())
    finally:
        clear_release.set()
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_child_lease_cleanup_cancellation_preserves_reactivated_lease(
    tmp_path: Path,
) -> None:
    """Canceling reconnect lease cleanup after reactivation must not drop the lease."""
    import contextlib
    import time
    from collections.abc import Callable
    from types import SimpleNamespace
    from typing import Any, cast

    from omnigent.inner.acp_extension_relay import AgentRequestRouter
    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
    from omnigent.runtime.harnesses.process_manager import HarnessProcessManager

    class _RelayStub:
        def __init__(self, count: int) -> None:
            self.activity_count = count

    class _OptedExecutorStub:
        def __init__(self, *, native_epoch: str) -> None:
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants=("com.example/demo@1",))
            self._relay = _RelayStub(0)
            self._agent_request_router = AgentRequestRouter(relay=cast(Any, self._relay))
            self._native_epoch = native_epoch
            self._session_id = "native-cancel-lease"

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

        def close_timeout(self) -> float:
            return 1.0

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    session_id = "conv-cancel-lease"
    generation = "gen-cancel-lease"
    root_native = "native-cancel-lease"
    child_key = "child-live"
    exec1 = _OptedExecutorStub(native_epoch="epoch-cancel-1")

    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, exec1),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-cancel-lease",
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    adapter._opted_epoch_seen = True
    adapter._opted_session_id = root_native
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch("epoch-cancel-1")
    journal.bind_native_session("epoch-cancel-1", root_native)

    process_manager = HarnessProcessManager()
    process_manager._entries[session_id] = cast(
        Any,
        SimpleNamespace(
            process=SimpleNamespace(returncode=None),
            last_used_at=time.monotonic(),
        ),
    )

    clear_entered = asyncio.Event()
    clear_release = asyncio.Event()
    restore_attempted = False
    paused_once = False

    async def _server_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True})

    async def _noop_activity(_parent_id: str, _active: bool) -> None:
        return None

    async def _atomic_pm_lease(
        sid: str,
        key: str,
        running: bool,
        *,
        can_clear: Callable[[], bool] | None = None,
    ) -> bool:
        nonlocal paused_once, restore_attempted
        if running:
            restore_attempted = True
            # Canceling a two-step restore window must not be relied on to keep leases intact.
            raise asyncio.CancelledError
        if key == child_key and not paused_once:
            paused_once = True
            clear_entered.set()
            await clear_release.wait()
        return await process_manager.clear_background_activity(sid, key, can_clear=can_clear)

    async def _noop_lookup_children(_parent_id: str) -> dict[str, dict[str, Any]]:
        return {}

    async def _noop_recover_open_child(_parent_id: str, _child_id: str, _reason: str) -> None:
        return None

    try:
        async with (
            httpx.AsyncClient(
                base_url="http://harness",
                transport=httpx.ASGITransport(app=harness_app),
                headers={"Authorization": "Bearer test-token"},
            ) as harness_client,
            httpx.AsyncClient(
                base_url="http://server",
                transport=httpx.MockTransport(_server_handler),
            ) as server_client,
        ):
            subscriber = AcpSessionReportSubscriber(
                parent_id=session_id,
                harness_client=harness_client,
                server_client=server_client,
                activity_callback=_noop_activity,
                lease_callback=_atomic_pm_lease,
                note_activity=lambda _parent_id: None,
                lookup_children=_noop_lookup_children,
                recover_open_child=_noop_recover_open_child,
                generation=generation,
                connection_admission_id="adm-cancel-a",
                runtime_incarnation=1,
            )

            assert await subscriber.refresh_source_status() is False
            assert (
                await process_manager.register_background_activity(session_id, child_key) is True
            )
            subscriber._active_children.add(child_key)
            subscriber._child_native_epochs[child_key] = "epoch-cancel-1"

            # Phase 1: Reconnect B pauses in cleanup, concurrent refresh reactivates E1, then B
            # resumes into clear_background_activity(..., can_clear=...) -> aborted atomically.
            owner_b_task = asyncio.create_task(
                subscriber.refresh_delivery_owner("adm-cancel-b", 2)
            )
            await asyncio.wait_for(clear_entered.wait(), timeout=5.0)
            assert await asyncio.wait_for(subscriber.refresh_source_status(), timeout=0.5) is False
            assert subscriber._native_epoch == "epoch-cancel-1"
            clear_release.set()
            with contextlib.suppress(asyncio.CancelledError):
                await owner_b_task

            assert restore_attempted is False
            assert subscriber.is_busy is True
            assert child_key in subscriber._active_children
            assert child_key in process_manager._background_activities.get(session_id, set())

            # Phase 2: Reconnect C pauses in cleanup, concurrent refresh reactivates E1, and C is
            # explicitly canceled mid-cleanup. Both subscriber and ProcessManager keep the lease.
            clear_entered.clear()
            clear_release.clear()
            paused_once = False
            owner_c_task = asyncio.create_task(
                subscriber.refresh_delivery_owner("adm-cancel-c", 3)
            )
            await asyncio.wait_for(clear_entered.wait(), timeout=5.0)
            assert await asyncio.wait_for(subscriber.refresh_source_status(), timeout=0.5) is False
            assert subscriber._native_epoch == "epoch-cancel-1"
            owner_c_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await owner_c_task

            assert subscriber.is_busy is True
            assert child_key in subscriber._active_children
            assert child_key in process_manager._background_activities.get(session_id, set())

            # Subsequent refresh also preserves both leases.
            assert await subscriber.refresh_source_status() is False
            assert subscriber.is_busy is True
            assert child_key in subscriber._active_children
            assert child_key in process_manager._background_activities.get(session_id, set())
    finally:
        clear_release.set()
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_slow_background_work_ack_does_not_block_refresh_source_status(
    tmp_path: Path,
) -> None:
    """A held BackgroundWorkReporter server POST ACK must not block refresh_source_status()."""
    import contextlib
    from types import SimpleNamespace
    from typing import Any, cast

    from omnigent.inner.acp_extension_relay import AgentRequestRouter
    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber
    from omnigent.runner.background_work_reports import EVENT_TYPE, BackgroundWorkReporter
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

    class _RelayStub:
        def __init__(self, count: int) -> None:
            self.activity_count = count

    class _OptedExecutorStub:
        def __init__(self, *, native_epoch: str) -> None:
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants=("com.example/demo@1",))
            self._relay = _RelayStub(0)
            self._agent_request_router = AgentRequestRouter(relay=cast(Any, self._relay))
            self._native_epoch = native_epoch
            self._session_id = "native-slow-ack"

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

        def close_timeout(self) -> float:
            return 1.0

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    session_id = "conv-slow-ack"
    generation = "gen-slow-ack"
    root_native = "native-slow-ack"
    child_key = "child-idle-ack"
    exec1 = _OptedExecutorStub(native_epoch="epoch-slow-1")

    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, exec1),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-slow-ack",
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    adapter._opted_epoch_seen = True
    adapter._opted_session_id = root_native
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch("epoch-slow-1")
    journal.bind_native_session("epoch-slow-1", root_native)

    post_entered = asyncio.Event()
    post_release = asyncio.Event()

    async def _server_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/events"):
            payload = json.loads(request.content) if request.content else {}
            if payload.get("type") == EVENT_TYPE:
                post_entered.set()
                await post_release.wait()
        return httpx.Response(200, json={"ok": True})

    async def _noop_lease(
        _sid: str,
        _key: str,
        _running: bool,
        *,
        can_clear: Any = None,
    ) -> bool:
        return True

    async def _noop_lookup_children(_parent_id: str) -> dict[str, dict[str, Any]]:
        return {}

    async def _noop_recover_open_child(_parent_id: str, _child_id: str, _reason: str) -> None:
        return None

    try:
        async with (
            httpx.AsyncClient(
                base_url="http://harness",
                transport=httpx.ASGITransport(app=harness_app),
                headers={"Authorization": "Bearer test-token"},
            ) as harness_client,
            httpx.AsyncClient(
                base_url="http://server",
                transport=httpx.MockTransport(_server_handler),
            ) as server_client,
        ):
            reporter = BackgroundWorkReporter(server_client.post)
            subscriber = AcpSessionReportSubscriber(
                parent_id=session_id,
                harness_client=harness_client,
                server_client=server_client,
                activity_callback=reporter.report_and_wait,
                lease_callback=_noop_lease,
                note_activity=lambda _parent_id: None,
                lookup_children=_noop_lookup_children,
                recover_open_child=_noop_recover_open_child,
                generation=generation,
                connection_admission_id="adm-slow-a",
                runtime_incarnation=1,
            )

            assert await subscriber.refresh_source_status() is False
            subscriber._active_children.add(child_key)
            subscriber._child_native_epochs[child_key] = "epoch-slow-1"

            idle_record = {
                "kind": "observation.patch",
                "native_epoch": "epoch-slow-1",
                "data": {
                    "operation": {
                        "observation": {
                            "state": {"present": True, "value": "idle"},
                        }
                    }
                },
            }
            observed_task = asyncio.create_task(
                subscriber._apply_observed_activity(idle_record, child_key)
            )
            try:
                await asyncio.wait_for(post_entered.wait(), timeout=5.0)
                assert not observed_task.done()

                # While BackgroundWorkReporter.report_and_wait() waits on the slow server ACK,
                # refresh_source_status() must complete promptly without blocking.
                assert (
                    await asyncio.wait_for(subscriber.refresh_source_status(), timeout=0.5)
                    is False
                )
                assert not observed_task.done()

                post_release.set()
                await asyncio.wait_for(observed_task, timeout=5.0)
                assert subscriber.is_busy is False
            finally:
                post_release.set()
                if not observed_task.done():
                    observed_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await observed_task
                if reporter._tasks:
                    await asyncio.gather(*reporter._tasks.values(), return_exceptions=True)
    finally:
        post_release.set()
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_source_failure_cleanup_cancellation_retries_and_notifies_once(
    tmp_path: Path,
) -> None:
    """Canceling _read_available_reports during source-failure lease cleanup must retry cleanly."""
    import contextlib
    import time
    from types import SimpleNamespace
    from typing import Any, cast

    from omnigent.inner.acp_extension_relay import AgentRequestRouter
    from omnigent.inner.executor import SessionReportStatus
    from omnigent.runner.acp_resume_support import make_child_lease_callback
    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber
    from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
    from omnigent.runtime.harnesses.process_manager import HarnessProcessManager

    class _RelayStub:
        def __init__(self) -> None:
            self.activity_count = 0

    class _OptedExecutorStub:
        def __init__(self, *, native_epoch: str) -> None:
            self._config = SimpleNamespace(acp_extensions=("com.example/demo@1",))
            self._ext_policy = SimpleNamespace(grants=("com.example/demo@1",))
            self._relay = _RelayStub()
            self._agent_request_router = AgentRequestRouter(relay=cast(Any, self._relay))
            self._native_epoch = native_epoch
            self._session_id = "native-fail-cancel"
            self.failed = False

        def supports_session_reports(self) -> bool:
            return True

        def session_report_status(self) -> SessionReportStatus:
            if self.failed:
                return SessionReportStatus(
                    state="failed",
                    error="agent process crashed",
                    prompt_started=True,
                )
            return SessionReportStatus(state="active", prompt_started=True)

        def enable_standard_subagents(self) -> None:
            return None

        def bind_session_action_origin(self, _token: str | None) -> None:
            return None

        def set_session_report_sink(self, _sink: Any) -> None:
            return None

        def close_timeout(self) -> float:
            return 1.0

        async def interrupt_session(self, _key: str | None = None) -> None:
            return None

        async def close_session(self, _key: str | None = None) -> None:
            return None

        async def close(self) -> None:
            return None

    session_id = "conv-fail-cancel"
    generation = "gen-fail-cancel"
    root_native = "native-fail-cancel"
    child_key = "child-fail-cancel"
    exec1 = _OptedExecutorStub(native_epoch="epoch-fail-1")

    adapter = ExecutorAdapter(
        executor_factory=lambda: cast(Any, exec1),
        session_report_protocol="acp-session-reports/3",
        session_report_server_identity="srv-fail-cancel",
        session_report_subscriber_generation=generation,
        session_report_root=tmp_path / "reports",
    )
    harness_app = adapter.build()
    harness_app.state.harness_auth_token = "test-token"
    harness_app.state.conversation_id = session_id
    await adapter.on_startup(session_id)
    adapter._opted_epoch_seen = True
    adapter._opted_session_id = root_native
    journal = adapter._session_report_journal
    assert journal is not None
    journal.begin_native_epoch("epoch-fail-1")
    journal.bind_native_session("epoch-fail-1", root_native)

    process_manager = HarnessProcessManager()
    process_manager._entries[session_id] = cast(
        Any,
        SimpleNamespace(
            process=SimpleNamespace(returncode=None),
            last_used_at=time.monotonic(),
        ),
    )

    notifications: list[tuple[str, str, str]] = []

    async def _on_source_failure(parent_id: str, gen: str, reason: str) -> None:
        notifications.append((parent_id, gen, reason))

    async def _server_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True})

    async def _noop_activity(_parent_id: str, _running: bool) -> None:
        return None

    async def _noop_lookup_children(_parent_id: str) -> dict[str, dict[str, Any]]:
        return {}

    async def _noop_recover_open_child(_parent_id: str, _child_id: str, _reason: str) -> None:
        return None

    try:
        async with (
            httpx.AsyncClient(
                base_url="http://harness",
                transport=httpx.ASGITransport(app=harness_app),
                headers={"Authorization": "Bearer test-token"},
            ) as harness_client,
            httpx.AsyncClient(
                base_url="http://server",
                transport=httpx.MockTransport(_server_handler),
            ) as server_client,
        ):
            subscriber = AcpSessionReportSubscriber(
                parent_id=session_id,
                harness_client=harness_client,
                server_client=server_client,
                activity_callback=_noop_activity,
                lease_callback=make_child_lease_callback(process_manager),
                note_activity=process_manager.note_activity,
                lookup_children=_noop_lookup_children,
                recover_open_child=_noop_recover_open_child,
                source_failure_callback=_on_source_failure,
                generation=generation,
                connection_admission_id="adm-fail-1",
                runtime_incarnation=1,
            )
            assert await subscriber.refresh_source_status() is False
            assert (
                await process_manager.register_background_activity(session_id, child_key) is True
            )
            subscriber._active_children.add(child_key)
            subscriber._child_native_epochs[child_key] = "epoch-fail-1"

            exec1.failed = True
            # Hold _registry_lock so _settle_source_failure queues while clearing child_key.
            async with process_manager._registry_lock:
                read_task = asyncio.create_task(subscriber._read_available_reports(wait_ms=0))
                deadline = asyncio.get_running_loop().time() + 5.0
                while not getattr(subscriber, "_source_failure_settling", False) and (
                    not subscriber._source_failure_settled
                ):
                    if asyncio.get_running_loop().time() >= deadline:
                        raise AssertionError("subscriber did not enter _settle_source_failure")
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.02)
                read_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await read_task

            assert notifications == []
            assert child_key in process_manager._background_activities.get(session_id, set())

            # Retry after releasing the lock must finish cleanup and notify exactly once.
            await subscriber._read_available_reports(wait_ms=0)
            assert len(notifications) == 1
            assert notifications[0][0] == session_id
            assert notifications[0][1] == generation
            assert child_key not in subscriber._active_children
            assert child_key not in process_manager._background_activities.get(session_id, set())

            # A subsequent poll must remain settled and not notify a second time.
            await subscriber._read_available_reports(wait_ms=0)
            assert len(notifications) == 1
    finally:
        await adapter.on_shutdown()


@pytest.mark.asyncio
async def test_runner_app_wires_atomic_child_lease_callback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_runner_app wires make_child_lease_callback(process_manager) into subscribers."""
    import time
    from types import SimpleNamespace
    from typing import Any, cast

    import omnigent.runner.app as runner_app_mod
    from omnigent.runner.acp_session_reports import AcpSessionReportSubscriber
    from omnigent.runner.app import create_runner_app
    from omnigent.runtime.harnesses.process_manager import HarnessProcessManager

    session_id = "conv-wire-lease"
    child_key = "child-wire-lease"
    harness = _ReportingHarnessClient([])
    captured_subscribers: list[AcpSessionReportSubscriber] = []
    real_cls = runner_app_mod.AcpSessionReportSubscriber

    class _CapturingSubscriber(real_cls):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            captured_subscribers.append(self)

    monkeypatch.setattr(runner_app_mod, "AcpSessionReportSubscriber", _CapturingSubscriber)

    class _WiredProcessManager(HarnessProcessManager):
        async def set_session_report_opt_in(self, _session_id: str, _opted_in: bool) -> None:
            return None

        async def get_client(
            self,
            _session_id: str,
            _harness_name: str,
            *,
            env: dict[str, str] | None = None,
        ) -> Any:
            del env
            return harness

        async def release(self, session_id: str) -> None:
            self._entries.pop(session_id, None)
            self._background_activities.pop(session_id, None)

    pm = _WiredProcessManager()
    spec = _write_demo_acp_config(tmp_path, monkeypatch)

    async def _resolve(_agent_name: str, _session_id: str | None = None) -> AgentSpec:
        return spec

    runner_app = create_runner_app(
        process_manager=pm,
        spec_resolver=_resolve,
        server_client=_RelayInfoServerClient(relay_version=1),
    )
    pm._entries[session_id] = cast(
        Any,
        SimpleNamespace(
            process=SimpleNamespace(returncode=None),
            last_used_at=time.monotonic(),
            session_report_subscriber_generation="sub-gen-1",
            session_report_runtime_incarnation=1,
        ),
    )

    envelope = RunnerSessionInitEnvelope(
        protocol_version=SESSION_INIT_PROTOCOL_VERSION,
        server_version="0.0.0.dev0",
        session_id=session_id,
        agent_id="demo",
        sub_agent_name=None,
        snapshot=RunnerSessionInitSnapshot(created_at=0, updated_at=0),
        suppress_recovery_turn=True,
        acp_report_connection_attempt_id="conn-wire-1",
    )
    async with _runner_client(runner_app) as runner_http:
        init_resp = await runner_http.post(
            "/v1/sessions",
            headers={ACP_SESSION_SETTINGS_HEADER: "1"},
            json={
                "session_id": session_id,
                "agent_id": "demo",
                "session_init": envelope.model_dump(mode="json"),
                "_omnigent_acp_extensions": ["com.example/demo@1"],
            },
        )
        assert init_resp.status_code == 201, init_resp.text

        assert len(captured_subscribers) == 1
        sub = captured_subscribers[0]
        assert sub._lease_callback_accepts_can_clear is True
        await sub._lease_callback(session_id, child_key, True)
        assert child_key in pm._background_activities.get(session_id, set())

        # Atomic can_clear=False must preserve the lease in ProcessManager.
        assert await sub._clear_child_lease(child_key, can_clear=lambda: False) is False
        assert child_key in pm._background_activities.get(session_id, set())

        # Atomic can_clear=True clears the lease.
        assert await sub._clear_child_lease(child_key, can_clear=lambda: True) is True
        assert child_key not in pm._background_activities.get(session_id, set())

        await runner_http.delete(f"/v1/sessions/{session_id}")
