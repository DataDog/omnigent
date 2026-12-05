"""End-to-end tests for ACP extension relay, config options, and failure paths.

Exercises a real ``omnigent server``, real ``omnigent host`` daemon, real
runner, real ACP harness, and :mod:`tests.acp_fakes.scripted_agent` with no
real LLM API key. Uses neutral namespaces (``com.example/demo@1``, ``acp:demo``)
and user-owned agent rows installed via ``POST /v1/agents`` so the server needs
no ``acp.agents`` configuration.
"""

from __future__ import annotations

import json
import os
import signal
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from tests._helpers.host import isolated_host
from tests._helpers.live_server import isolated_local_server
from tests._helpers.polling import poll_until
from tests._helpers.session import bundle_files, send_user_text
from tests.acp_fakes.scripted_agent import write_scripted_agent_spec

_NS = "com.example/demo"
_NS_V1 = f"{_NS}@1"
_RUN_STATE_KEY = f"{_NS}/run_state"
_RUN_STATE_METHOD = f"_{_NS}/run_state"

_CONFIG_OPTIONS = [
    {
        "id": "interaction_mode",
        "name": "Interaction mode",
        "category": "mode",
        "currentValue": "supervised",
        "options": [
            {"value": "supervised", "name": "Supervised"},
            {"value": "autonomous", "name": "Autonomous"},
            {"value": "locked", "name": "Locked"},
        ],
    }
]


@pytest.fixture(scope="module")
def acp_e2e_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """Start one real server subprocess with no server-side ``acp.agents`` config."""
    server_root = tmp_path_factory.mktemp("acp-ext-server")
    repo_root = Path(__file__).resolve().parents[2]
    with isolated_local_server(server_root, cwd=repo_root, poll_interval=0.2) as base_url:
        yield base_url


def _install_user_acp_agent(client: httpx.Client, *, name: str, harness: str) -> str:
    """Install a user-owned agent row via ``POST /v1/agents`` targeting *harness*."""
    bundle = bundle_files(
        {
            "config.yaml": yaml.safe_dump(
                {
                    "spec_version": 1,
                    "name": name,
                    "executor": {"type": "omnigent", "config": {"harness": harness}},
                }
            ).encode("utf-8"),
        }
    )
    resp = client.post(
        "/v1/agents",
        files={"bundle": ("agent.tar.gz", bundle, "application/gzip")},
        timeout=30.0,
    )
    assert resp.status_code == 200, resp.text
    agent_id = resp.json()["id"]
    assert isinstance(agent_id, str)
    return agent_id


def _create_host_session(
    client: httpx.Client,
    *,
    agent_id: str,
    host_id: str,
    workspace: Path,
    acp_extensions: list[str] | None = None,
    acp_config_options: dict[str, str] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "agent_id": agent_id,
        "host_id": host_id,
        "workspace": str(workspace),
    }
    if acp_extensions is not None:
        payload["acp_extensions"] = acp_extensions
    if acp_config_options is not None:
        payload["acp_config_options"] = acp_config_options
    resp = client.post("/v1/sessions", json=payload, timeout=30.0)
    assert resp.status_code == 201, resp.text
    body = resp.json()
    session_id = body.get("id") or body["session_id"]
    assert isinstance(session_id, str)
    return session_id


class _SseCollector:
    """Background SSE reader for ``GET /v1/sessions/{id}/stream``."""

    def __init__(self, base_url: str, session_id: str) -> None:
        self._base_url = base_url
        self._session_id = session_id
        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._client = httpx.Client(base_url=base_url, timeout=None, trust_env=False)
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        try:
            with self._client.stream("GET", f"/v1/sessions/{self._session_id}/stream") as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if self._stop.is_set():
                        return
                    if not line.startswith("data:"):
                        continue
                    raw = line[len("data:") :].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    try:
                        parsed = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed, dict):
                        if parsed.get("type") == "session.heartbeat":
                            self._ready.set()
                        with self._lock:
                            self._events.append(parsed)
        except BaseException as exc:
            if not self._stop.is_set():
                self._error = exc
            self._ready.set()

    def _raise_if_error(self) -> None:
        if self._error is not None:
            raise AssertionError(f"SSE reader failed: {self._error!r}") from self._error

    def start(self, *, timeout_s: float = 15.0) -> None:
        self._thread.start()
        assert self._ready.wait(timeout=timeout_s), "SSE stream did not receive session.heartbeat"
        self._raise_if_error()

    def events(self) -> list[dict[str, Any]]:
        self._raise_if_error()
        with self._lock:
            return list(self._events)

    def wait_for(
        self, predicate: Any, *, timeout_s: float = 30.0, desc: str = "SSE event"
    ) -> dict[str, Any]:
        found: list[dict[str, Any]] = []

        def _check() -> bool:
            self._raise_if_error()
            for ev in self.events():
                if predicate(ev):
                    found.append(ev)
                    return True
            return False

        poll_until(_check, timeout_s=timeout_s, interval_s=0.05)
        assert found, f"Missing expected {desc}"
        return found[0]

    def close(self) -> None:
        self._stop.set()
        self._client.close()
        self._thread.join(timeout=2.0)


@contextmanager
def _collect_sse(base_url: str, session_id: str) -> Iterator[_SseCollector]:
    collector = _SseCollector(base_url, session_id)
    collector.start()
    try:
        yield collector
    finally:
        collector.close()


def _wait_session_status(
    client: httpx.Client, session_id: str, statuses: set[str], *, timeout_s: float = 45.0
) -> dict[str, Any]:
    latest: dict[str, Any] = {}

    def _ready() -> bool:
        nonlocal latest
        resp = client.get(f"/v1/sessions/{session_id}", timeout=10.0)
        resp.raise_for_status()
        latest = resp.json()
        return latest.get("status") in statuses

    poll_until(_ready, timeout_s=timeout_s, interval_s=0.1)
    return latest


def _error_items(client: httpx.Client, session_id: str) -> list[dict[str, Any]]:
    resp = client.get(f"/v1/sessions/{session_id}/items", timeout=10.0)
    resp.raise_for_status()
    return [item for item in resp.json().get("data", []) if item.get("type") == "error"]


def _wait_for_error_code(
    client: httpx.Client,
    session_id: str,
    expected_code: str,
    *,
    baseline_count: int = 0,
    timeout_s: float = 45.0,
) -> list[dict[str, Any]]:
    """Wait for the first new error item to match *expected_code*, failing fast otherwise."""
    matched: list[dict[str, Any]] = []

    def _check() -> bool:
        errors = _error_items(client, session_id)
        new_errors = errors[baseline_count:]
        if not new_errors:
            return False
        if new_errors[0].get("code") == expected_code:
            matched.extend(new_errors)
            return True
        raise AssertionError(
            f"Expected first new error code {expected_code!r} for session {session_id}, "
            f"got unexpected error item(s): {new_errors!r}"
        )

    poll_until(_check, timeout_s=timeout_s, interval_s=0.1)
    return matched


def test_wait_for_error_code_checks_first_new_error() -> None:
    """_wait_for_error_code rejects an unexpected first error even if the expected one follows."""

    def _make_client(items: list[dict[str, Any]], counter: list[int]) -> httpx.Client:
        def _handler(request: httpx.Request) -> httpx.Response:
            counter[0] += 1
            return httpx.Response(200, json={"data": items}, request=request)

        return httpx.Client(
            base_url="http://example.test", transport=httpx.MockTransport(_handler)
        )

    calls_mixed = [0]
    with _make_client(
        [
            {"type": "error", "code": "runner_error"},
            {"type": "error", "code": "acp_extension_session_lost"},
        ],
        calls_mixed,
    ) as client:
        with pytest.raises(AssertionError, match="runner_error"):
            _wait_for_error_code(client, "sess_1", "acp_extension_session_lost", timeout_s=1.0)
    assert calls_mixed[0] == 1

    calls_single = [0]
    with _make_client([{"type": "error", "code": "runner_error"}], calls_single) as client:
        with pytest.raises(AssertionError, match="runner_error"):
            _wait_for_error_code(client, "sess_1", "acp_extension_session_lost", timeout_s=1.0)
    assert calls_single[0] == 1

    calls_ok = [0]
    with _make_client(
        [
            {"type": "error", "code": "prior_error"},
            {"type": "error", "code": "acp_extension_session_lost"},
        ],
        calls_ok,
    ) as client:
        matched = _wait_for_error_code(
            client,
            "sess_1",
            "acp_extension_session_lost",
            baseline_count=1,
            timeout_s=1.0,
        )
    assert calls_ok[0] == 1
    assert matched == [{"type": "error", "code": "acp_extension_session_lost"}]


def _assistant_texts(client: httpx.Client, session_id: str) -> list[str]:
    resp = client.get(f"/v1/sessions/{session_id}/items", timeout=10.0)
    resp.raise_for_status()
    texts: list[str] = []
    for item in resp.json().get("data", []):
        if item.get("role") != "assistant":
            continue
        for block in item.get("content", []):
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                texts.append(block["text"])
    return texts


def _wait_pid_exit(pid: int, *, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    raise AssertionError(f"PID {pid} did not exit within {timeout_s}s")


def test_host_acp_extensions_and_restart_refresh(acp_e2e_server: str, tmp_path: Path) -> None:
    """Host reports acp_extensions on GET /v1/hosts and enforces removal after restart."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    files = write_scripted_agent_spec(
        tmp_path / "agent",
        name="demo",
        spec={"initialize": {"auto_ack_extensions": True}, "prompt_steps": [{"op": "done"}]},
    )
    host_id = uuid.uuid4().hex
    host_name = f"ext-restart-{host_id[:10]}"

    with httpx.Client(base_url=acp_e2e_server, timeout=30.0, trust_env=False) as client:
        agent_id = _install_user_acp_agent(
            client, name=f"demo-restart-{host_id[:8]}", harness="acp:demo"
        )
        assert agent_id

        create_payload = {
            "agent_id": agent_id,
            "host_id": host_id,
            "workspace": str(workspace),
            "acp_extensions": [_NS_V1],
        }

        initial_config = {
            "acp": {
                "agents": [
                    {
                        "name": "Demo",
                        "command": files.command,
                        "acp_extensions": [_NS_V1],
                        "standard_subagents": False,
                        "omnigent_mcp": False,
                    }
                ]
            }
        }
        with isolated_host(
            tmp_path / "host-1",
            acp_e2e_server,
            config=initial_config,
            host_id=host_id,
            name=host_name,
        ) as host1:
            row1 = host1.wait_online(client, timeout=30.0, poll_interval=0.2)
            assert row1.get("acp_extensions") == {"acp:demo": [_NS_V1]}

            detail1 = client.get(f"/v1/hosts/{host_id}")
            assert detail1.status_code == 200, detail1.text
            assert detail1.json().get("acp_extensions") == {"acp:demo": [_NS_V1]}

            allowed = client.post("/v1/sessions", json=create_payload)
            assert allowed.status_code == 201, allowed.text

        revoked_config = {
            "acp": {
                "agents": [
                    {
                        "name": "Demo",
                        "command": files.command,
                        "standard_subagents": False,
                        "omnigent_mcp": False,
                    }
                ]
            }
        }
        with isolated_host(
            tmp_path / "host-2",
            acp_e2e_server,
            config=revoked_config,
            host_id=host_id,
            name=host_name,
        ) as host2:
            host2.wait_online(client, timeout=30.0, poll_interval=0.2)
            poll_until(
                lambda: not client.get(f"/v1/hosts/{host_id}").json().get("acp_extensions"),
                timeout_s=15.0,
                interval_s=0.1,
            )
            listed = client.get("/v1/hosts").json()["hosts"]
            by_id = {row["host_id"]: row for row in listed}
            assert not by_id[host_id].get("acp_extensions")

            denied = client.post("/v1/sessions", json=create_payload)
            assert denied.status_code == 400, denied.text
            assert denied.json()["error"]["code"] == "acp_extension_not_allowed"


def test_acp_extension_relay_in_turn_between_turn_and_config_options(
    acp_e2e_server: str, tmp_path: Path
) -> None:
    """In-turn CCR-4 barrier, between-turn 10-M1 relay, SSE, snapshot, and config options."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    trigger_file = tmp_path / "trigger_between_turn.flag"
    between_done_file = tmp_path / "between_turn_acked.flag"

    files = write_scripted_agent_spec(
        tmp_path / "agent",
        name="relay",
        spec={
            "session_id": "acp-relay-e2e-1",
            "initialize": {"auto_ack_extensions": True},
            "session_new": {"config_options": _CONFIG_OPTIONS},
            "config_options": {
                "reject_values": {"interaction_mode": ["locked"]},
                "error_code": -32602,
                "error_message": "locked mode is disabled",
            },
            "turns": [
                [
                    {
                        "op": "extension_request",
                        "id": 101,
                        "method": _RUN_STATE_METHOD,
                        "seq": 1,
                        "state": {"phase": "planning", "step": 1},
                    },
                    {"op": "wait_replies", "ids": [101]},
                    {"op": "echo_reply", "id": 101, "prefix": "relay-ack="},
                    {"op": "done", "stop_reason": "end_turn"},
                ]
            ],
            "between_turns": [
                {
                    "after_turn": 1,
                    "trigger_file": str(trigger_file),
                    "steps": [
                        {
                            "op": "extension_request",
                            "id": 102,
                            "method": _RUN_STATE_METHOD,
                            "seq": 2,
                            "state": {"phase": "idle_update", "step": 2},
                        },
                        {"op": "wait_replies", "ids": [102]},
                        {"op": "touch_file", "path": str(between_done_file), "content": "ok"},
                    ],
                }
            ],
        },
    )

    host_config = {
        "acp": {
            "agents": [
                {
                    "name": "Demo",
                    "command": files.command,
                    "acp_extensions": [_NS_V1],
                    "standard_subagents": False,
                    "omnigent_mcp": False,
                }
            ]
        }
    }

    with httpx.Client(base_url=acp_e2e_server, timeout=30.0, trust_env=False) as client:
        agent_id = _install_user_acp_agent(
            client, name=f"demo-relay-{uuid.uuid4().hex[:8]}", harness="acp:demo"
        )
        with isolated_host(tmp_path / "host", acp_e2e_server, config=host_config) as host:
            row = host.wait_online(client, timeout=30.0, poll_interval=0.2)
            assert row.get("acp_extensions") == {"acp:demo": [_NS_V1]}

            session_id = _create_host_session(
                client,
                agent_id=agent_id,
                host_id=host.host_id,
                workspace=workspace,
                acp_extensions=[_NS_V1],
            )
            with _collect_sse(acp_e2e_server, session_id) as sse:
                send_user_text(client, session_id=session_id, text="run turn 1")

                # 1. In-turn run_state (CCR-4 barrier): durable reply and SSE event
                # precede response.completed, and the snapshot has run_state immediately.
                sse.wait_for(
                    lambda ev: ev.get("type") == "response.completed",
                    timeout_s=45.0,
                    desc="turn 1 response.completed",
                )

                # Read snapshot immediately on response.completed with no polling.
                snap1_resp = client.get(f"/v1/sessions/{session_id}", timeout=10.0)
                snap1_resp.raise_for_status()
                snap1 = snap1_resp.json()
                obs1 = snap1.get("acp_session_observation") or {}
                assert obs1.get("extension_negotiation") == {
                    _NS: {"offered": [1], "acked": 1, "features": []}
                }
                assert obs1.get("extensions", {}).get(_RUN_STATE_KEY) == {
                    "seq": 1,
                    "value": {"phase": "planning", "step": 1},
                }

                events1 = sse.events()
                ext1_idx = next(
                    (
                        i
                        for i, ev in enumerate(events1)
                        if ev.get("type") == "session.acp_extension" and ev.get("seq") == 1
                    ),
                    None,
                )
                completed_idx = next(
                    (i for i, ev in enumerate(events1) if ev.get("type") == "response.completed"),
                    None,
                )
                assert ext1_idx is not None, f"Missing session.acp_extension seq=1: {events1!r}"
                assert completed_idx is not None
                assert ext1_idx < completed_idx, (
                    f"session.acp_extension ({ext1_idx}) did not precede "
                    f"response.completed ({completed_idx})"
                )
                ext1 = events1[ext1_idx]
                assert ext1["key"] == _RUN_STATE_KEY
                assert ext1["value"] == {"phase": "planning", "step": 1}

                # Verify initialize wire frame: relay offer present, subagents suppressed.
                init_reqs = files.wire_log.requests_by_method("initialize")
                assert len(init_reqs) == 1
                client_caps = init_reqs[0]["params"]["clientCapabilities"]
                assert client_caps["_meta"]["ai.omnigent/extensionRelay"] == {
                    "v": 1,
                    "namespaces": {_NS: [1]},
                }
                assert "subagents" not in client_caps

                cfg_init = sse.wait_for(
                    lambda ev: (
                        ev.get("type") == "session.acp_config_options"
                        and ev.get("source") == "session_new"
                    ),
                    timeout_s=30.0,
                    desc="session_new session.acp_config_options",
                )
                assert cfg_init["config_options"][0]["currentValue"] == "supervised"

                _wait_session_status(client, session_id, {"idle"}, timeout_s=45.0)
                assert any(
                    'relay-ack={"persistedSeq": 1}' in t
                    for t in _assistant_texts(client, session_id)
                )

                # 2. Between-turn run_state (10-M1): agent writes while session is idle.
                trigger_file.write_text("fire", encoding="utf-8")
                poll_until(between_done_file.exists, timeout_s=30.0, interval_s=0.05)

                by_id = files.wire_log.wait_for_response_ids_sync({101, 102}, timeout=10.0)
                assert by_id[101][0]["result"] == {"persistedSeq": 1}
                assert by_id[102][0]["result"] == {"persistedSeq": 2}

                ext2 = sse.wait_for(
                    lambda ev: ev.get("type") == "session.acp_extension" and ev.get("seq") == 2,
                    timeout_s=20.0,
                    desc="between-turn session.acp_extension seq=2",
                )
                assert ext2["key"] == _RUN_STATE_KEY
                assert ext2["value"] == {"phase": "idle_update", "step": 2}

                poll_until(
                    lambda: (
                        (
                            client.get(f"/v1/sessions/{session_id}")
                            .json()
                            .get("acp_session_observation")
                            or {}
                        )
                        .get("extensions", {})
                        .get(_RUN_STATE_KEY)
                        == {"seq": 2, "value": {"phase": "idle_update", "step": 2}}
                    ),
                    timeout_s=15.0,
                    interval_s=0.1,
                )

                # 3. Live config option update (apply + reject) via POST /acp/config_options.
                apply_resp = client.post(
                    f"/v1/sessions/{session_id}/acp/config_options",
                    json={"config_id": "interaction_mode", "value": "autonomous"},
                )
                assert apply_resp.status_code == 202, apply_resp.text
                assert apply_resp.json() == {"queued": True}

                cfg_applied = sse.wait_for(
                    lambda ev: (
                        ev.get("type") == "session.acp_config_options"
                        and ev.get("source") == "set_config_option"
                        and (ev.get("results") or {}).get("interaction_mode") == "applied"
                    ),
                    timeout_s=20.0,
                    desc="applied session.acp_config_options",
                )
                assert cfg_applied["config_options"][0]["currentValue"] == "autonomous"

                poll_until(
                    lambda: (
                        (
                            client.get(f"/v1/sessions/{session_id}")
                            .json()
                            .get("acp_session_observation")
                            or {}
                        )
                        .get("config_options", [{}])[0]
                        .get("currentValue")
                        == "autonomous"
                    ),
                    timeout_s=15.0,
                    interval_s=0.1,
                )

                reject_resp = client.post(
                    f"/v1/sessions/{session_id}/acp/config_options",
                    json={"config_id": "interaction_mode", "value": "locked"},
                )
                assert reject_resp.status_code == 202, reject_resp.text
                assert reject_resp.json() == {"queued": True}

                cfg_rejected = sse.wait_for(
                    lambda ev: (
                        ev.get("type") == "session.acp_config_options"
                        and ev.get("source") == "set_config_option"
                        and (ev.get("results") or {}).get("interaction_mode") == "rejected"
                    ),
                    timeout_s=20.0,
                    desc="rejected session.acp_config_options",
                )
                assert cfg_rejected["config_options"][0]["currentValue"] == "autonomous"


def test_acp_extension_missing_ack_fails_closed(acp_e2e_server: str, tmp_path: Path) -> None:
    """An agent omitting extension ack fails with ``acp_extension_not_acknowledged``."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    files = write_scripted_agent_spec(
        tmp_path / "agent",
        name="noack",
        spec={
            "initialize": {"omit_ack": True},
            "prompt_steps": [{"op": "chunk", "text": "should not run"}, {"op": "done"}],
        },
    )
    host_config = {
        "acp": {
            "agents": [
                {
                    "name": "NoAck",
                    "command": files.command,
                    "acp_extensions": [_NS_V1],
                    "standard_subagents": False,
                    "omnigent_mcp": False,
                }
            ]
        }
    }

    with httpx.Client(base_url=acp_e2e_server, timeout=30.0, trust_env=False) as client:
        agent_id = _install_user_acp_agent(
            client, name=f"noack-{uuid.uuid4().hex[:8]}", harness="acp:noack"
        )
        with isolated_host(tmp_path / "host", acp_e2e_server, config=host_config) as host:
            host.wait_online(client, timeout=30.0, poll_interval=0.2)
            session_id = _create_host_session(
                client,
                agent_id=agent_id,
                host_id=host.host_id,
                workspace=workspace,
                acp_extensions=[_NS_V1],
            )
            send_user_text(client, session_id=session_id, text="hello")
            _wait_session_status(client, session_id, {"failed", "error"}, timeout_s=45.0)
            errors = _error_items(client, session_id)
            assert any(err.get("code") == "acp_extension_not_acknowledged" for err in errors), (
                errors
            )
            assert files.wire_log.requests_by_method("session/new") == []


def test_acp_extension_killed_agent_fails_next_turn_with_session_lost(
    acp_e2e_server: str, tmp_path: Path
) -> None:
    """Killing an opted agent causes the next turn to fail with ``acp_extension_session_lost``."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    files = write_scripted_agent_spec(
        tmp_path / "agent",
        name="killable",
        spec={
            "session_id": "acp-kill-e2e-1",
            "initialize": {"auto_ack_extensions": True},
            "turns": [
                [
                    {
                        "op": "extension_request",
                        "id": 301,
                        "method": _RUN_STATE_METHOD,
                        "seq": 1,
                        "state": {"phase": "ready"},
                    },
                    {"op": "wait_replies", "ids": [301]},
                    {"op": "chunk", "text": "turn-1-ok"},
                    {"op": "done"},
                ],
                [{"op": "chunk", "text": "should-never-run"}, {"op": "done"}],
            ],
        },
    )
    host_config = {
        "acp": {
            "agents": [
                {
                    "name": "Killable",
                    "command": files.command,
                    "acp_extensions": [_NS_V1],
                    "standard_subagents": False,
                    "omnigent_mcp": False,
                }
            ]
        }
    }

    with httpx.Client(base_url=acp_e2e_server, timeout=30.0, trust_env=False) as client:
        agent_id = _install_user_acp_agent(
            client, name=f"killable-{uuid.uuid4().hex[:8]}", harness="acp:killable"
        )
        with isolated_host(tmp_path / "host", acp_e2e_server, config=host_config) as host:
            host.wait_online(client, timeout=30.0, poll_interval=0.2)
            session_id = _create_host_session(
                client,
                agent_id=agent_id,
                host_id=host.host_id,
                workspace=workspace,
                acp_extensions=[_NS_V1],
            )
            send_user_text(client, session_id=session_id, text="turn 1")
            _wait_session_status(client, session_id, {"idle"}, timeout_s=45.0)
            assert any("turn-1-ok" in t for t in _assistant_texts(client, session_id))

            agent_pid = files.read_pid()
            assert agent_pid is not None
            os.kill(agent_pid, signal.SIGKILL)
            _wait_pid_exit(agent_pid, timeout_s=10.0)

            baseline_errors = len(_error_items(client, session_id))
            send_user_text(client, session_id=session_id, text="turn 2 after kill")
            _wait_for_error_code(
                client,
                session_id,
                "acp_extension_session_lost",
                baseline_count=baseline_errors,
                timeout_s=45.0,
            )
            assert len(files.wire_log.requests_by_method("session/new")) == 1


def test_acp_extension_turn_interrupt_sends_session_cancel_and_recovers(
    acp_e2e_server: str, tmp_path: Path
) -> None:
    """Interrupting an in-flight opted ACP turn delivers session/cancel, runs on_cancel,
    terminates the turn as interrupted, and preserves the session epoch for the next turn."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    cancel_marker = tmp_path / "cancel_ran.flag"

    files = write_scripted_agent_spec(
        tmp_path / "agent",
        name="interruptible",
        spec={
            "session_id": "acp-interrupt-e2e-1",
            "initialize": {"auto_ack_extensions": True},
            "turns": [
                [
                    {"op": "chunk", "text": "started-turn-1"},
                    {"op": "wait_notification", "method": "session/cancel"},
                ],
                [
                    {"op": "chunk", "text": "recovered-turn-2"},
                    {"op": "done", "stop_reason": "end_turn"},
                ],
            ],
            "on_cancel": [
                {"op": "touch_file", "path": str(cancel_marker), "content": "cancelled"},
                {"op": "done", "stop_reason": "cancelled"},
            ],
        },
    )
    host_config = {
        "acp": {
            "agents": [
                {
                    "name": "Interruptible",
                    "command": files.command,
                    "acp_extensions": [_NS_V1],
                    "standard_subagents": False,
                    "omnigent_mcp": False,
                }
            ]
        }
    }

    with httpx.Client(base_url=acp_e2e_server, timeout=30.0, trust_env=False) as client:
        agent_id = _install_user_acp_agent(
            client, name=f"interruptible-{uuid.uuid4().hex[:8]}", harness="acp:interruptible"
        )
        with isolated_host(tmp_path / "host", acp_e2e_server, config=host_config) as host:
            host.wait_online(client, timeout=30.0, poll_interval=0.2)
            session_id = _create_host_session(
                client,
                agent_id=agent_id,
                host_id=host.host_id,
                workspace=workspace,
                acp_extensions=[_NS_V1],
            )
            with _collect_sse(acp_e2e_server, session_id) as sse:
                send_user_text(client, session_id=session_id, text="turn 1 interrupt me")
                sse.wait_for(
                    lambda ev: (
                        ev.get("type") == "response.output_text.delta"
                        and "started-turn-1" in str(ev.get("delta", ""))
                    ),
                    timeout_s=45.0,
                    desc="turn 1 initial delta before interrupt",
                )

                interrupt_resp = client.post(
                    f"/v1/sessions/{session_id}/events",
                    json={"type": "interrupt"},
                )
                assert interrupt_resp.status_code == 202, interrupt_resp.text

                poll_until(
                    lambda: (
                        cancel_marker.exists()
                        and cancel_marker.read_text(encoding="utf-8") == "cancelled"
                    ),
                    timeout_s=20.0,
                    interval_s=0.05,
                )

                sse.wait_for(
                    lambda ev: (
                        ev.get("type") == "session.interrupted"
                        or (
                            ev.get("type") == "response.incomplete"
                            and (
                                ((ev.get("response") or {}).get("incomplete_details") or {}).get(
                                    "reason"
                                )
                                == "user_interrupt"
                            )
                        )
                    ),
                    timeout_s=30.0,
                    desc="turn 1 user_interrupt SSE event",
                )
                _wait_session_status(client, session_id, {"idle"}, timeout_s=30.0)

                # Verify wire ordering: turn 1 prompt -> session/cancel -> cancelled reply.
                transcript = files.wire_log.transcript()
                prompt1_idx = next(
                    i
                    for i, row in enumerate(transcript)
                    if row.get("_dir") == "in" and row.get("method") == "session/prompt"
                )
                prompt1_id = transcript[prompt1_idx]["id"]
                cancel_idx = next(
                    i
                    for i, row in enumerate(transcript)
                    if row.get("_dir") == "in" and row.get("method") == "session/cancel"
                )
                prompt1_resp_idx = next(
                    i
                    for i, row in enumerate(transcript)
                    if row.get("_dir") == "out" and row.get("id") == prompt1_id
                )
                assert prompt1_idx < cancel_idx < prompt1_resp_idx
                assert transcript[prompt1_resp_idx]["result"] == {"stopReason": "cancelled"}

                # A subsequent turn succeeds on the same ACP session epoch.
                send_user_text(client, session_id=session_id, text="turn 2 after interrupt")
                sse.wait_for(
                    lambda ev: ev.get("type") == "response.completed",
                    timeout_s=45.0,
                    desc="turn 2 response.completed after interrupt",
                )
                _wait_session_status(client, session_id, {"idle"}, timeout_s=30.0)
                assert any("recovered-turn-2" in t for t in _assistant_texts(client, session_id))
                assert len(files.wire_log.requests_by_method("session/new")) == 1


def test_acp_extension_elicitation_card_resolve_and_duplicate_409(
    acp_e2e_server: str, tmp_path: Path
) -> None:
    """Form elicitation surfaces filtered _meta card, delivers answer on wire, and 409s repeats."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    prompt_meta_key = f"{_NS}/prompt"
    prompt_meta_val = {"v": 1, "promptId": "p_401", "gate": "plan"}
    schema = {
        "type": "object",
        "properties": {
            "decision": {
                "type": "string",
                "oneOf": [
                    {"const": "approve", "title": "Approve"},
                    {"const": "revise", "title": "Revise"},
                ],
            }
        },
        "required": ["decision"],
    }

    files = write_scripted_agent_spec(
        tmp_path / "agent",
        name="elicit",
        spec={
            "session_id": "acp-elicit-e2e-1",
            "initialize": {"auto_ack_extensions": True},
            "turns": [
                [
                    {
                        "op": "elicitation",
                        "id": 401,
                        "message": "Approve the proposed change?",
                        "requested_schema": schema,
                        "meta": {
                            prompt_meta_key: prompt_meta_val,
                            "com.other/foreign/key": {"drop": True},
                        },
                    },
                    {"op": "wait_replies", "ids": [401]},
                    {"op": "echo_reply", "id": 401, "prefix": "elicit-answer="},
                    {"op": "done", "stop_reason": "end_turn"},
                ]
            ],
        },
    )
    host_config = {
        "acp": {
            "agents": [
                {
                    "name": "Elicit",
                    "command": files.command,
                    "acp_extensions": [_NS_V1],
                    "standard_subagents": False,
                    "omnigent_mcp": False,
                }
            ]
        }
    }

    with httpx.Client(base_url=acp_e2e_server, timeout=30.0, trust_env=False) as client:
        agent_id = _install_user_acp_agent(
            client, name=f"elicit-{uuid.uuid4().hex[:8]}", harness="acp:elicit"
        )
        with isolated_host(tmp_path / "host", acp_e2e_server, config=host_config) as host:
            host.wait_online(client, timeout=30.0, poll_interval=0.2)
            session_id = _create_host_session(
                client,
                agent_id=agent_id,
                host_id=host.host_id,
                workspace=workspace,
                acp_extensions=[_NS_V1],
            )
            with _collect_sse(acp_e2e_server, session_id) as sse:
                send_user_text(client, session_id=session_id, text="ask me")

                req_ev = sse.wait_for(
                    lambda ev: ev.get("type") == "response.elicitation_request",
                    timeout_s=45.0,
                    desc="response.elicitation_request for id=401",
                )
                elicitation_id = req_ev["elicitation_id"]
                assert elicitation_id.startswith("elicit_acp_")
                params = req_ev["params"]
                assert params["mode"] == "form"
                assert params["message"] == "Approve the proposed change?"
                assert params["requestedSchema"] == schema
                assert params["acp"]["_meta"] == {prompt_meta_key: prompt_meta_val}
                assert params["acp"]["diag"]["requestId"] == 401

                snap_pending = client.get(f"/v1/sessions/{session_id}", timeout=10.0).json()
                pending_cards = snap_pending.get("pending_elicitations") or []
                assert len(pending_cards) == 1
                assert pending_cards[0]["elicitation_id"] == elicitation_id
                assert pending_cards[0]["params"]["acp"]["_meta"] == {
                    prompt_meta_key: prompt_meta_val
                }

                resolve_resp = client.post(
                    f"/v1/sessions/{session_id}/elicitations/{elicitation_id}/resolve",
                    json={"action": "accept", "content": {"decision": "approve"}},
                )
                assert resolve_resp.status_code == 202, resolve_resp.text

                sse.wait_for(
                    lambda ev: ev.get("type") == "response.completed",
                    timeout_s=45.0,
                    desc="turn response.completed after elicitation resolve",
                )
                _wait_session_status(client, session_id, {"idle"}, timeout_s=30.0)

                by_id = files.wire_log.wait_for_response_ids_sync({401}, timeout=10.0)
                assert by_id[401][0]["result"] == {
                    "action": "accept",
                    "content": {"decision": "approve"},
                }
                assert any(
                    'elicit-answer={"action": "accept", "content": {"decision": "approve"}}' in t
                    for t in _assistant_texts(client, session_id)
                )
                snap_after = client.get(f"/v1/sessions/{session_id}", timeout=10.0).json()
                assert snap_after.get("pending_elicitations") == []

                # Duplicate resolve hits the 409 tombstone.
                dup_resp = client.post(
                    f"/v1/sessions/{session_id}/elicitations/{elicitation_id}/resolve",
                    json={"action": "decline"},
                )
                assert dup_resp.status_code == 409, dup_resp.text
                assert dup_resp.json()["error"]["code"] == "elicitation_already_resolved"


def test_acp_extension_interrupt_c9_cancels_pending_elicitation_before_session_cancel(
    acp_e2e_server: str, tmp_path: Path
) -> None:
    """C9: interrupting a turn with a pending elicitation settles it as cancel with no
    leaked reason before session/cancel, ends as user_interrupt, and recovers on turn 2."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    cancel_marker = tmp_path / "c9_cancel_ran.flag"

    files = write_scripted_agent_spec(
        tmp_path / "agent",
        name="elicit-c9",
        spec={
            "session_id": "acp-c9-e2e-1",
            "initialize": {"auto_ack_extensions": True},
            "turns": [
                [
                    {
                        "op": "elicitation",
                        "id": 501,
                        "message": "Hold for C9 interrupt",
                        "requested_schema": {
                            "type": "object",
                            "properties": {"ok": {"type": "boolean"}},
                        },
                        "meta": {f"{_NS}/prompt": {"v": 1, "promptId": "p_501"}},
                    },
                    {"op": "wait_notification", "method": "session/cancel"},
                ],
                [
                    {"op": "chunk", "text": "c9-recovered-turn-2"},
                    {"op": "done", "stop_reason": "end_turn"},
                ],
            ],
            "on_cancel": [
                {"op": "touch_file", "path": str(cancel_marker), "content": "cancelled"},
                {"op": "done", "stop_reason": "cancelled"},
            ],
        },
    )
    host_config = {
        "acp": {
            "agents": [
                {
                    "name": "Elicit C9",
                    "command": files.command,
                    "acp_extensions": [_NS_V1],
                    "standard_subagents": False,
                    "omnigent_mcp": False,
                }
            ]
        }
    }

    with httpx.Client(base_url=acp_e2e_server, timeout=30.0, trust_env=False) as client:
        agent_id = _install_user_acp_agent(
            client, name=f"elicit-c9-{uuid.uuid4().hex[:8]}", harness="acp:elicit-c9"
        )
        with isolated_host(tmp_path / "host", acp_e2e_server, config=host_config) as host:
            host.wait_online(client, timeout=30.0, poll_interval=0.2)
            session_id = _create_host_session(
                client,
                agent_id=agent_id,
                host_id=host.host_id,
                workspace=workspace,
                acp_extensions=[_NS_V1],
            )
            with _collect_sse(acp_e2e_server, session_id) as sse:
                send_user_text(client, session_id=session_id, text="turn 1 hold on card")
                req_ev = sse.wait_for(
                    lambda ev: ev.get("type") == "response.elicitation_request",
                    timeout_s=45.0,
                    desc="response.elicitation_request for id=501",
                )
                elicitation_id = req_ev["elicitation_id"]
                assert elicitation_id.startswith("elicit_acp_")

                interrupt_resp = client.post(
                    f"/v1/sessions/{session_id}/events",
                    json={"type": "interrupt"},
                )
                assert interrupt_resp.status_code == 202, interrupt_resp.text

                poll_until(
                    lambda: (
                        cancel_marker.exists()
                        and cancel_marker.read_text(encoding="utf-8") == "cancelled"
                    ),
                    timeout_s=20.0,
                    interval_s=0.05,
                )

                resolved_ev = sse.wait_for(
                    lambda ev: (
                        ev.get("type") == "response.elicitation_resolved"
                        and ev.get("elicitation_id") == elicitation_id
                    ),
                    timeout_s=30.0,
                    desc="response.elicitation_resolved on interrupt",
                )
                assert resolved_ev.get("action") == "cancel"
                assert resolved_ev.get("reason") is None

                sse.wait_for(
                    lambda ev: (
                        ev.get("type") == "session.interrupted"
                        or (
                            ev.get("type") == "response.incomplete"
                            and (
                                ((ev.get("response") or {}).get("incomplete_details") or {}).get(
                                    "reason"
                                )
                                == "user_interrupt"
                            )
                        )
                    ),
                    timeout_s=30.0,
                    desc="turn 1 user_interrupt SSE event",
                )
                _wait_session_status(client, session_id, {"idle"}, timeout_s=30.0)
                snap_idle = client.get(f"/v1/sessions/{session_id}", timeout=10.0).json()
                assert snap_idle.get("pending_elicitations") == []

                # Verify C9 wire ordering: elicitation/create -> cancel reply ->
                # session/cancel -> cancelled prompt response.
                transcript = files.wire_log.transcript()
                prompt1_idx = next(
                    i
                    for i, row in enumerate(transcript)
                    if row.get("_dir") == "in" and row.get("method") == "session/prompt"
                )
                prompt1_id = transcript[prompt1_idx]["id"]
                elicit_req_idx = next(
                    i
                    for i, row in enumerate(transcript)
                    if row.get("_dir") == "out"
                    and row.get("method") == "elicitation/create"
                    and row.get("id") == 501
                )
                elicit_reply_idx = next(
                    i
                    for i, row in enumerate(transcript)
                    if row.get("_dir") == "in" and row.get("id") == 501
                )
                cancel_idx = next(
                    i
                    for i, row in enumerate(transcript)
                    if row.get("_dir") == "in" and row.get("method") == "session/cancel"
                )
                prompt1_resp_idx = next(
                    i
                    for i, row in enumerate(transcript)
                    if row.get("_dir") == "out" and row.get("id") == prompt1_id
                )
                assert (
                    prompt1_idx < elicit_req_idx < elicit_reply_idx < cancel_idx < prompt1_resp_idx
                )
                assert transcript[elicit_reply_idx]["result"] == {"action": "cancel"}
                assert transcript[prompt1_resp_idx]["result"] == {"stopReason": "cancelled"}

                # Session recovers cleanly on a subsequent turn in the same ACP epoch.
                send_user_text(client, session_id=session_id, text="turn 2 after c9 interrupt")
                sse.wait_for(
                    lambda ev: ev.get("type") == "response.completed",
                    timeout_s=45.0,
                    desc="turn 2 response.completed after C9 interrupt",
                )
                _wait_session_status(client, session_id, {"idle"}, timeout_s=30.0)
                assert any(
                    "c9-recovered-turn-2" in t for t in _assistant_texts(client, session_id)
                )
                assert len(files.wire_log.requests_by_method("session/new")) == 1
