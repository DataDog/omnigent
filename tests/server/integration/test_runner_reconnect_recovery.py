"""Reconnect recovery stays live when initialization or descendant work is slow."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from types import ModuleType
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from omnigent.db.utils import generate_agent_id
from omnigent.entities import Agent, Conversation
from omnigent.runtime import get_artifact_store
from omnigent.server.bundles import bundle_location
from omnigent.server.child_session_recovery import RECOVERY_STORE_CONCURRENCY
from omnigent.server.routes import runner_tunnel, sessions
from tests.budgets import budget
from tests.server.helpers import build_agent_bundle
from tests.server.integration.test_runner_tunnel_route import (
    _RUNNER_ID,
    _TUNNEL_PATH,
    _connect_route,
    _send_hello,
)

pytestmark = pytest.mark.asyncio


@pytest.fixture
def agent(app: FastAPI) -> Agent:
    agent_id = generate_agent_id()
    bundle = build_agent_bundle("test")
    location = bundle_location(agent_id, bundle)
    get_artifact_store().put(location, bundle)
    return app.state.agent_store.create(agent_id, "test", location)


class _AsyncioProxy:
    def __init__(self, to_thread: Callable[..., Awaitable[Any]]) -> None:
        self.to_thread = to_thread

    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)


def _patch_to_thread(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    to_thread: Callable[..., Awaitable[Any]],
) -> None:
    """Intercept one module's offloads without changing global asyncio behavior."""
    monkeypatch.setattr(module, "asyncio", _AsyncioProxy(to_thread))


def _create_session(app: FastAPI, agent_id: str, **kwargs: Any) -> Conversation:
    store = app.state.runner_router._conversation_store
    conv = store.create_conversation(agent_id=agent_id, runner_id=_RUNNER_ID, **kwargs)
    store.set_session_live_status(conv.id, "failed")
    store.set_labels(
        conv.id,
        {
            "omnigent.last_task_error_code": "runner_disconnected",
            "omnigent.last_task_error_message": "Runner disconnected",
        },
    )
    sessions._session_status_cache[conv.id] = "failed"
    return conv


@asynccontextmanager
async def _recover(
    app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    respond: Callable[[httpx.Request], Awaitable[httpx.Response]],
) -> AsyncIterator[tuple[list[str], asyncio.Event]]:
    relays: list[str] = []
    finished = asyncio.Event()
    start = asyncio.Event()
    real_hook = runner_tunnel._run_connect_hook

    async def record_completion(hook: Any, connection: Any) -> None:
        await start.wait()
        await real_hook(hook, connection)
        finished.set()

    monkeypatch.setattr(runner_tunnel, "_run_connect_hook", record_completion)
    monkeypatch.setattr(sessions, "_ensure_runner_relay", lambda sid, *_, **__: relays.append(sid))
    monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 0)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://runner"
    ) as client:
        app.state.runner_router._clients[_RUNNER_ID] = client
        communicator = await _connect_route(app, _TUNNEL_PATH)
        try:
            await _send_hello(communicator, app.state.tunnel_registry)
            asyncio.get_running_loop().call_soon(start.set)
            yield relays, finished
        finally:
            await communicator.send_input({"type": "websocket.disconnect", "code": 1000})
            await communicator.wait(timeout=budget(5))
            grace = [
                task
                for task in asyncio.all_tasks()
                if task.get_name() == f"runner-disconnect-grace-{_RUNNER_ID}"
            ]
            await asyncio.gather(*grace)
            for (
                conv
            ) in app.state.runner_router._conversation_store.list_conversations_by_runner_id(
                _RUNNER_ID
            ):
                sessions._session_status_cache.pop(conv.id, None)


async def test_multiple_slow_roots_recover_independently_with_descendants(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    hung, slow, healthy = [_create_session(app, agent.id) for _ in range(3)]
    blocked_child = _create_session(
        app, agent.id, kind="sub_agent", parent_conversation_id=hung.id
    )
    slow_child = _create_session(app, agent.id, kind="sub_agent", parent_conversation_id=slow.id)
    healthy_child = _create_session(
        app, agent.id, kind="sub_agent", parent_conversation_id=healthy.id
    )
    all_ids = {c.id for c in (hung, slow, healthy, blocked_child, slow_child, healthy_child)}
    entered = {c.id: asyncio.Event() for c in (hung, slow, slow_child, healthy_child)}
    release = asyncio.Event()
    hung_stopped = asyncio.Event()
    requests: dict[str, tuple[dict[str, Any], str | None, set[str]]] = {}

    async def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sid = body["session_id"]
        requests[sid] = (body, sessions._session_status_cache.get(sid), set(relays))
        if sid in entered:
            entered[sid].set()
        if sid in (hung.id, slow.id):
            try:
                await (asyncio.Event() if sid == hung.id else release).wait()
            finally:
                if sid == hung.id:
                    hung_stopped.set()
        return httpx.Response(201, json={})

    async with _recover(app, monkeypatch, respond) as (relays, finished):
        await asyncio.wait_for(
            asyncio.gather(*(entered[c.id].wait() for c in (hung, slow, healthy_child))), budget(5)
        )
        assert sessions._session_status_cache[hung.id] == "failed"
        assert sessions._session_status_cache[slow.id] == "failed"
        assert sessions._session_status_cache[healthy.id] == "idle"
        release.set()
        await asyncio.wait_for(entered[slow_child.id].wait(), budget(5))
        assert sessions._session_status_cache[slow.id] == "idle"
        assert sessions._session_status_cache[hung.id] == "failed"
        assert set(requests) == all_ids - {blocked_child.id}
        assert all(all_ids <= attached for _, _, attached in requests.values())
        for child in (slow_child, healthy_child):
            body, status, _ = requests[child.id]
            assert body["session_init"]["resume_interrupted_turn"] is True
            assert status == "failed"
        assert not finished.is_set()
    assert hung_stopped.is_set()
    assert not app.state.runner_session_initializer.invalidate_runner(_RUNNER_ID)


@pytest.mark.parametrize("cleanup_stage", ["route", "initializer"])
async def test_replaced_tunnel_cleanup_cannot_settle_a_newer_outage_as_idle(
    app: FastAPI,
    agent: Agent,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    cleanup_stage: str,
) -> None:
    """A retired connection's delayed teardown cannot attest a newer turn was idle."""
    from omnigent.runner.transports.ws_tunnel.frames import RUNNER_IDLE_SHUTDOWN_CLOSE_REASON

    registry = app.state.tunnel_registry
    store = app.state.runner_router._conversation_store
    first_ready, second_ready = asyncio.Event(), asyncio.Event()
    cleanup_started, release_cleanup = asyncio.Event(), asyncio.Event()
    real_hook = runner_tunnel._run_connect_hook

    async def delayed_cleanup(hook: Any, connection: Any) -> None:
        await real_hook(hook, connection)
        if not first_ready.is_set():
            first_ready.set()
            if cleanup_stage == "route":
                try:
                    await asyncio.Event().wait()
                finally:
                    cleanup_started.set()
                    await release_cleanup.wait()
        else:
            second_ready.set()

    monkeypatch.setattr(runner_tunnel, "_run_connect_hook", delayed_cleanup)
    monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 0.5)
    first = await _connect_route(app, _TUNNEL_PATH)
    second = None
    conv = None
    init_task = None
    init_client = None
    try:
        await _send_hello(first, registry, connection_id="old-idle-tunnel")
        await asyncio.wait_for(first_ready.wait(), budget(2))
        if cleanup_stage == "initializer":
            init_started = asyncio.Event()

            async def delayed_runner_request(_: httpx.Request) -> httpx.Response:
                init_started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cleanup_started.set()
                    await release_cleanup.wait()
                return httpx.Response(201)

            init_client = httpx.AsyncClient(
                transport=httpx.MockTransport(delayed_runner_request), base_url="http://runner"
            )
            init_conv = store.create_conversation(agent_id=agent.id, runner_id=_RUNNER_ID)
            init_task = asyncio.create_task(
                app.state.runner_session_initializer.initialize(
                    init_conv, init_client, timeout=budget(5)
                )
            )
            await asyncio.wait_for(init_started.wait(), budget(2))
        await first.send_input(
            {
                "type": "websocket.disconnect",
                "code": 1000,
                "reason": RUNNER_IDLE_SHUTDOWN_CLOSE_REASON,
            }
        )
        await asyncio.wait_for(cleanup_started.wait(), budget(2))
        if cleanup_stage == "initializer":
            assert registry.get(_RUNNER_ID) is None
            # Remove the old session so the replacement only owns the new turn below.
            await store.delete_conversation(init_conv.id)
        second = await _connect_route(app, _TUNNEL_PATH)
        await _send_hello(second, registry, connection_id="new-active-tunnel")
        await asyncio.wait_for(second_ready.wait(), budget(2))
        conv = store.create_conversation(agent_id=agent.id, runner_id=_RUNNER_ID)
        store.set_session_live_status(conv.id, "running")
        sessions._session_status_cache[conv.id] = "running"
        await second.send_input({"type": "websocket.disconnect", "code": 1006})
        await asyncio.wait_for(second.future, budget(2))
        grace_tasks = {
            task
            for task in asyncio.all_tasks()
            if task.get_name() == f"runner-disconnect-grace-{_RUNNER_ID}"
        }
        assert len(grace_tasks) == 1
        release_cleanup.set()
        await asyncio.wait_for(first.future, budget(2))
        if init_task is not None:
            with pytest.raises(ConnectionError, match="initialization was cancelled"):
                await init_task
        assert grace_tasks == {
            task
            for task in asyncio.all_tasks()
            if task.get_name() == f"runner-disconnect-grace-{_RUNNER_ID}"
        }
        await asyncio.wait_for(asyncio.gather(*grace_tasks), budget(3))
        assert all(not task.cancelled() for task in grace_tasks)
        assert sessions._session_status_cache[conv.id] == "failed"
        final = store.get_conversation(conv.id)
        assert final is not None
        assert final.labels["omnigent.last_task_error_code"] == "runner_disconnected"
        failures = [
            record
            for record in caplog.records
            if getattr(record, "event_name", None) == "session_turn_failed"
            and getattr(record, "session_id", None) == conv.id
        ]
        assert len(failures) == 1
        assert failures[0].attributes["drop_close_code"] == "1006"
        assert failures[0].attributes["drop_close_reason_category"] == "abnormal"
    finally:
        release_cleanup.set()
        for communicator in (first, second):
            if communicator is not None and not communicator.future.done():
                await communicator.send_input({"type": "websocket.disconnect", "code": 1000})
                await communicator.wait(timeout=budget(2))
        if init_task is not None:
            init_task.cancel()
            await asyncio.gather(init_task, return_exceptions=True)
        if init_client is not None:
            await init_client.aclose()
        pending_grace = [
            task
            for task in asyncio.all_tasks()
            if task.get_name() == f"runner-disconnect-grace-{_RUNNER_ID}"
        ]
        for task in pending_grace:
            task.cancel()
        await asyncio.gather(*pending_grace, return_exceptions=True)
        if conv is not None:
            sessions._session_status_cache.pop(conv.id, None)
            sessions._intentional_stop_sessions.pop(conv.id, None)


@pytest.mark.parametrize("superseded", [False, True])
async def test_large_mirror_tree_attaches_without_blocking_or_per_child_reads(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch, superseded: bool
) -> None:
    import omnigent.server.app as server_app

    parent = _create_session(app, agent.id)
    store = app.state.runner_router._conversation_store
    mirrors = []
    batch_size = server_app._RECONNECT_BINDING_BATCH_SIZE
    for _ in range(2 * batch_size + 1):
        child = _create_session(app, agent.id, kind="sub_agent", parent_conversation_id=parent.id)
        store.set_labels(child.id, {"omnigent.wrapper": "claude-code-native-ui-subagent"})
        mirrors.append(child.id)
    loop_thread = threading.get_ident()
    real_get = store.get_conversation
    real_get_many = store.get_conversations
    reads: list[tuple[str, int]] = []
    batches: list[set[str]] = []
    attachment_batches: list[set[str]] = []
    registry = app.state.tunnel_registry
    registry_get = registry.get

    def get_conversation(sid: str, *args: Any, **kwargs: Any) -> Any:
        reads.append((sid, threading.get_ident()))
        return real_get(sid, *args, **kwargs)

    def get_conversations(sids: list[str]) -> dict[str, Conversation]:
        batches.append(set(sids))
        return real_get_many(sids)

    monkeypatch.setattr(store, "get_conversation", get_conversation)
    monkeypatch.setattr(store, "get_conversations", get_conversations)
    heartbeats: list[int] = []
    stop = asyncio.Event()
    requests: list[str] = []

    async def read_then_replace(call: Any, *args: Any, **kwargs: Any) -> Any:
        result = await asyncio.to_thread(call, *args, **kwargs)
        if call == store.get_conversations and parent.id not in args[0] and not requests:
            attachment_batches.append(set(args[0]))
            if superseded and len(attachment_batches) == 2:
                current = registry_get(_RUNNER_ID)
                if current is not None:
                    newer = replace(current, generation=current.generation + 1)
                    # Exercise the generation check before route cancellation can stop recovery.
                    monkeypatch.setattr(registry, "get", lambda _: newer)
        return result

    _patch_to_thread(monkeypatch, server_app, read_then_replace)

    async def heartbeat() -> None:
        while not stop.is_set():
            heartbeats.append(len(relays))
            await asyncio.sleep(0)

    async def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content)["session_id"])
        return httpx.Response(201, json={})

    async with _recover(app, monkeypatch, respond) as (relays, finished):
        ticker = asyncio.create_task(heartbeat())
        try:
            await asyncio.wait_for(finished.wait(), budget(5))
        finally:
            stop.set()
            await ticker
            monkeypatch.setattr(registry, "get", registry_get)
        assert relays[0] == parent.id
        assert not set(mirrors).intersection(sid for sid, _ in reads)
        assert all(thread != loop_thread for _, thread in reads)
        assert all(0 < len(ids) <= batch_size for ids in attachment_batches)
        assert any(1 < count <= batch_size + 1 for count in heartbeats)
        if superseded:
            assert len(attachment_batches) == 2
            assert set(relays) == {parent.id, *attachment_batches[0]}
            assert requests == []
            assert sessions._session_status_cache[parent.id] == "failed"
        else:
            assert len(attachment_batches) == 3
            assert set().union(*attachment_batches) == set(mirrors)
            assert set(mirrors) <= set(relays)
            revalidated = [ids for ids in batches if parent.id in ids and set(mirrors) & ids]
            assert revalidated == [{parent.id, *mirrors}]
            assert requests == [parent.id]
            assert sessions._session_status_cache[parent.id] == "idle"


async def test_failed_root_init_keeps_failure_but_does_not_block_other_tree(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    failed, healthy = [_create_session(app, agent.id) for _ in range(2)]
    blocked_child = _create_session(
        app, agent.id, kind="sub_agent", parent_conversation_id=failed.id
    )
    requested = []

    async def respond(request: httpx.Request) -> httpx.Response:
        sid = json.loads(request.content)["session_id"]
        requested.append(sid)
        return httpx.Response(503 if sid == failed.id else 201, json={})

    async with _recover(app, monkeypatch, respond) as (relays, finished):
        await asyncio.wait_for(finished.wait(), budget(5))
        assert {failed.id, healthy.id, blocked_child.id} <= set(relays)
        assert sessions._session_status_cache[failed.id] == "failed"
        assert sessions._session_status_cache[healthy.id] == "idle"
        assert set(requested) == {failed.id, healthy.id}


async def test_failed_binding_batch_does_not_strand_later_roots(
    app: FastAPI,
    agent: Agent,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from sqlalchemy.exc import OperationalError

    import omnigent.server.app as server_app

    monkeypatch.setattr(server_app, "_RECONNECT_BINDING_BATCH_SIZE", 1)
    failed, healthy = [_create_session(app, agent.id) for _ in range(2)]
    store = app.state.runner_router._conversation_store
    get_many = store.get_conversations
    list_bound = store.list_conversations_by_runner_id
    failure = OperationalError("binding lookup", {}, RuntimeError("database unavailable"))

    def failed_batch_first(runner_id: str) -> list[Conversation]:
        return sorted(list_bound(runner_id), key=lambda row: row.id != failed.id)

    def read_bindings(ids: list[str]) -> dict[str, Conversation]:
        if failed.id in ids:
            raise failure
        return get_many(ids)

    monkeypatch.setattr(store, "get_conversations", read_bindings)
    monkeypatch.setattr(store, "list_conversations_by_runner_id", failed_batch_first)
    requested: list[str] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        requested.append(json.loads(request.content)["session_id"])
        return httpx.Response(201)

    async with _recover(app, monkeypatch, respond) as (relays, finished):
        await asyncio.wait_for(finished.wait(), budget(5))
        assert relays == requested == [healthy.id]
        assert sessions._session_status_cache[healthy.id] == "idle"
        assert sessions._session_status_cache[failed.id] == "failed"
        assert any(
            record.levelno == logging.ERROR
            and "Failed to refresh session bindings" in record.getMessage()
            and record.exc_info is not None
            and record.exc_info[1] is failure
            for record in caplog.records
        )


@pytest.mark.parametrize("phase", ["listing", "attachment"])
@pytest.mark.parametrize("dependent_kind", [None, "child", "mirror"])
async def test_reconnect_skips_root_rebound_before_initialization(
    app: FastAPI,
    agent: Agent,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    dependent_kind: str | None,
) -> None:
    import omnigent.server.app as server_app

    moved, healthy = [_create_session(app, agent.id) for _ in range(2)]
    store = app.state.runner_router._conversation_store
    dependent = None
    if dependent_kind is not None:
        dependent = _create_session(
            app, agent.id, kind="sub_agent", parent_conversation_id=moved.id
        )
        if dependent_kind == "mirror":
            store.set_labels(dependent.id, {"omnigent.wrapper": "codex-native-ui-subagent"})
    moved_ids = [moved.id, *([dependent.id] if dependent is not None else [])]
    relay_bindings: dict[str, str] = {}
    requested: list[str] = []

    def rebind_subtree() -> None:
        for sid in moved_ids:
            store.replace_runner_id(sid, "destination-runner")
            relay_bindings[sid] = "destination-runner"

    async def rebind_after_listing(call: Any, *args: Any, **kwargs: Any) -> Any:
        result = await asyncio.to_thread(call, *args, **kwargs)
        if (
            phase == "listing"
            and call == store.list_conversations_by_runner_id
            and any(row.id == moved.id for row in result)
        ):
            await asyncio.to_thread(rebind_subtree)
        return result

    _patch_to_thread(monkeypatch, server_app, rebind_after_listing)

    async def respond(request: httpx.Request) -> httpx.Response:
        requested.append(json.loads(request.content)["session_id"])
        return httpx.Response(201)

    try:
        async with _recover(app, monkeypatch, respond) as (relays, finished):
            original_relay = sessions._ensure_runner_relay

            def attach_then_rebind(sid: str, rid: str, *args: Any, **kwargs: Any) -> None:
                original_relay(sid, rid, *args, **kwargs)
                relay_bindings[sid] = rid
                if phase == "attachment" and sid == moved.id:
                    rebind_subtree()

            monkeypatch.setattr(sessions, "_ensure_runner_relay", attach_then_rebind)
            await asyncio.wait_for(finished.wait(), budget(5))
            assert requested == [healthy.id]
            assert (moved.id in relays) == (phase == "attachment")
            if dependent is not None:
                assert dependent.id not in relays
            assert all(relay_bindings[sid] == "destination-runner" for sid in moved_ids)
            assert sessions._session_status_cache[moved.id] == "failed"
            current = store.get_conversation(moved.id)
            assert current is not None
            assert current.runner_id == "destination-runner"
            assert current.labels["omnigent.last_task_error_code"] == "runner_disconnected"
    finally:
        for sid in moved_ids:
            sessions._session_status_cache.pop(sid, None)


async def test_reconnecting_trees_share_store_budget_without_waiting_for_initialization(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    import omnigent.server.app as server_app
    from omnigent.server import child_session_recovery, runner_session_init
    from omnigent.server.routes._sessions import helpers, orchestration

    roots = [_create_session(app, agent.id) for _ in range(12)]
    children = [
        _create_session(app, agent.id, kind="sub_agent", parent_conversation_id=root.id)
        for root in roots
    ]
    hung_ids = {child.id for child in children[:-1]}
    expected = {row.id for row in roots + children}
    requested: set[str] = set()
    attachment_sessions: set[str] = set()
    all_requested = asyncio.Event()
    pending_reads = peak_reads = 0

    async def tracked_store_call(call: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal pending_reads, peak_reads
        pending_reads += 1
        peak_reads = max(peak_reads, pending_reads)
        if call.__name__ == "_filesystem_attachment_in_history":
            attachment_sessions.add(args[0])
        try:
            return await asyncio.to_thread(call, *args, **kwargs)
        finally:
            pending_reads -= 1

    for module in (
        server_app,
        child_session_recovery,
        runner_session_init,
        helpers,
        orchestration,
    ):
        _patch_to_thread(monkeypatch, module, tracked_store_call)

    async def respond(request: httpx.Request) -> httpx.Response:
        sid = json.loads(request.content)["session_id"]
        requested.add(sid)
        if requested == expected:
            all_requested.set()
        if sid in hung_ids:
            await asyncio.Event().wait()
        return httpx.Response(201)

    async with _recover(app, monkeypatch, respond) as (relays, finished):
        await asyncio.wait_for(all_requested.wait(), budget(5))
        assert requested == expected
        assert attachment_sessions == expected
        assert expected <= set(relays)
        assert 1 < peak_reads <= RECOVERY_STORE_CONCURRENCY
        assert not finished.is_set()


async def test_hosted_child_recovers_independently_while_parent_is_stalled(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = _create_session(app, agent.id)
    hostless, hosted = [
        _create_session(app, agent.id, kind="sub_agent", parent_conversation_id=parent.id)
        for _ in range(2)
    ]
    store = app.state.runner_router._conversation_store
    store.set_host_id(hosted.id, "a" * 32, workspace="/tmp")
    requested: set[str] = set()
    parent_entered = asyncio.Event()

    async def respond(request: httpx.Request) -> httpx.Response:
        sid = json.loads(request.content)["session_id"]
        requested.add(sid)
        if sid == parent.id:
            parent_entered.set()
            await asyncio.Event().wait()
        return httpx.Response(201)

    async def hosted_recovers() -> None:
        while sessions._session_status_cache.get(hosted.id) != "idle":
            await asyncio.sleep(0)

    async with _recover(app, monkeypatch, respond) as (relays, finished):
        await asyncio.wait_for(asyncio.gather(parent_entered.wait(), hosted_recovers()), budget(5))
        assert requested == {parent.id, hosted.id}
        assert {parent.id, hostless.id, hosted.id} <= set(relays)
        assert sessions._session_status_cache[parent.id] == "failed"
        assert sessions._session_status_cache[hostless.id] == "failed"
        assert not finished.is_set()


@pytest.mark.parametrize("superseded", [False, True])
@pytest.mark.parametrize("error_type", [httpx.ConnectError, RuntimeError])
async def test_root_recovery_failure_is_quiet_only_after_tunnel_replacement(
    app: FastAPI,
    agent: Agent,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    superseded: bool,
    error_type: type[Exception],
) -> None:
    root = _create_session(app, agent.id)
    caplog.set_level(logging.INFO, logger="omnigent.server.app")

    async def respond(_: httpx.Request) -> httpx.Response:
        if superseded:
            monkeypatch.setattr(app.state.tunnel_registry, "get", lambda _: None)
        raise error_type("runner recovery failed during initialization")

    async with _recover(app, monkeypatch, respond) as (_, finished):
        await asyncio.wait_for(finished.wait(), budget(5))
        assert sessions._session_status_cache[root.id] == "failed"
        errors = [
            record
            for record in caplog.records
            if record.name == "omnigent.server.app" and record.levelno >= logging.ERROR
        ]
        transport_warnings = [
            record
            for record in caplog.records
            if record.name == "omnigent.server.app"
            and record.levelno == logging.WARNING
            and "Lost runner tunnel" in record.getMessage()
        ]
        if superseded:
            assert not errors
            assert any(
                "Stopped recovering session" in record.getMessage() for record in caplog.records
            )
        elif error_type is httpx.ConnectError:
            # A transport loss on the live tunnel is retried by the next reconnect.
            assert not errors
            assert transport_warnings
        else:
            assert errors


async def test_quick_reconnect_settles_running_opted_acp_session_when_init_returns_idle(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Quick reconnect settles orphaned running opted-ACP turns when init returns idle."""
    from omnigent.runtime import session_stream
    from omnigent.server.acp_session_settings import AcpSessionSettings
    from omnigent.server.routes._sessions.common import _session_active_response_cache

    registry = app.state.tunnel_registry
    store = app.state.runner_router._conversation_store
    first_ready, second_ready = asyncio.Event(), asyncio.Event()
    real_hook = runner_tunnel._run_connect_hook

    async def track_connect(hook: Any, connection: Any) -> None:
        await real_hook(hook, connection)
        if not first_ready.is_set():
            first_ready.set()
        else:
            second_ready.set()

    monkeypatch.setattr(runner_tunnel, "_run_connect_hook", track_connect)
    monkeypatch.setattr(sessions, "_ensure_runner_relay", lambda *_, **__: None)
    monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 5.0)

    opted_idle = store.create_conversation(
        agent_id=agent.id,
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )
    store.set_session_live_status(opted_idle.id, "running")
    sessions._session_status_cache[opted_idle.id] = "running"
    _session_active_response_cache[opted_idle.id] = "resp_opted_interrupted"

    opted_running = store.create_conversation(
        agent_id=agent.id,
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )
    store.set_session_live_status(opted_running.id, "running")
    sessions._session_status_cache[opted_running.id] = "running"
    _session_active_response_cache[opted_running.id] = "resp_opted_still_running"

    control = store.create_conversation(agent_id=agent.id, runner_id=_RUNNER_ID)
    store.set_session_live_status(control.id, "running")
    sessions._session_status_cache[control.id] = "running"
    _session_active_response_cache[control.id] = "resp_control_running"

    init_bodies: dict[str, dict[str, Any]] = {}

    async def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sessions":
            body = json.loads(request.content)
            sid = body["session_id"]
            init_bodies[sid] = body
            status = "running" if sid == opted_running.id else "idle"
            return httpx.Response(201, json={"id": sid, "status": status})
        return httpx.Response(200, json={})

    published: list[dict[str, Any]] = []
    real_publish = session_stream.publish

    def record_publish(sid: str, event: dict[str, Any]) -> None:
        if sid == opted_idle.id:
            published.append(event)
        real_publish(sid, event)

    monkeypatch.setattr(session_stream, "publish", record_publish)
    first = None
    second = None
    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://runner"
        ) as client:
            app.state.runner_router._clients[_RUNNER_ID] = client
            first = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(first, registry, connection_id="first-conn")
            await asyncio.wait_for(first_ready.wait(), budget(5))

            # Simulate an active mid-turn state right before disconnect.
            init_bodies.clear()
            published.clear()
            store.set_session_live_status(opted_idle.id, "running")
            sessions._session_status_cache[opted_idle.id] = "running"
            _session_active_response_cache[opted_idle.id] = "resp_opted_interrupted"

            # Disconnect and immediately reconnect within the 5s grace window.
            await first.send_input({"type": "websocket.disconnect", "code": 1006})
            await first.wait(timeout=budget(5))
            first = None

            second = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(second, registry, connection_id="second-conn")
            await asyncio.wait_for(second_ready.wait(), budget(5))

        # Opted sessions suppress automatic recovery turns on runner_connect.
        assert init_bodies[opted_idle.id]["session_init"]["suppress_recovery_turn"] is True
        assert init_bodies[opted_idle.id]["_omnigent_acp_extensions"] == ["com.example/ext@1"]
        assert init_bodies[control.id]["session_init"].get("suppress_recovery_turn") is False

        # Opted session returning 201 idle settles out of running in cache & storage.
        assert sessions._session_status_cache[opted_idle.id] == "failed"
        assert _session_active_response_cache.get(opted_idle.id) is None
        persisted = store.get_conversation(opted_idle.id)
        assert persisted is not None
        assert persisted.live_status == "failed"
        assert persisted.labels.get("omnigent.last_task_error_code") == "runner_interrupted"

        assert any(
            ev.get("type") == "session.status"
            and ev.get("status") == "failed"
            and (ev.get("error") or {}).get("code") == "runner_interrupted"
            for ev in published
        )

        # Opted session that actually reports running is not clobbered.
        assert sessions._session_status_cache[opted_running.id] == "running"
        assert _session_active_response_cache.get(opted_running.id) == "resp_opted_still_running"

        # Non-opted control session is unaffected.
        assert sessions._session_status_cache[control.id] == "running"
        assert _session_active_response_cache.get(control.id) == "resp_control_running"
    finally:
        for comm in (first, second):
            if comm is not None:
                await comm.send_input({"type": "websocket.disconnect", "code": 1000})
                await comm.wait(timeout=budget(5))
        monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 0)
        grace = [
            task
            for task in asyncio.all_tasks()
            if task.get_name() == f"runner-disconnect-grace-{_RUNNER_ID}"
        ]
        for task in grace:
            task.cancel()
        if grace:
            await asyncio.gather(*grace, return_exceptions=True)
        for sid in (opted_idle.id, opted_running.id, control.id):
            sessions._session_status_cache.pop(sid, None)
            _session_active_response_cache.pop(sid, None)


@pytest.mark.parametrize(
    "race_mode",
    ["cached_before_reconnect", "replaced_during_init", "cached_no_forward"],
)
async def test_opted_reconnect_cached_idle_matches_exact_interrupted_response(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch, race_mode: str
) -> None:
    """Cached or joined 201 idle settles only the exact disconnected interrupted response."""
    from omnigent.runtime import session_stream
    from omnigent.server.acp_session_settings import AcpSessionSettings
    from omnigent.server.routes._sessions.common import _session_active_response_cache

    registry = app.state.tunnel_registry
    store = app.state.runner_router._conversation_store
    initializer = app.state.runner_session_initializer
    opted = store.create_conversation(
        agent_id=agent.id,
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )

    published: list[dict[str, Any]] = []
    real_publish = session_stream.publish

    def record_publish(sid: str, event: dict[str, Any]) -> None:
        if sid == opted.id:
            published.append(event)
        real_publish(sid, event)

    monkeypatch.setattr(session_stream, "publish", record_publish)
    monkeypatch.setattr(sessions, "_ensure_runner_relay", lambda *_, **__: None)
    monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 5.0)

    first_ready, second_ready = asyncio.Event(), asyncio.Event()
    init_calls = 0
    reconnecting = False

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal init_calls
        if request.method == "POST" and request.url.path == "/v1/sessions":
            sid = json.loads(request.content)["session_id"]
            if reconnecting:
                init_calls += 1
                if race_mode == "replaced_during_init" and sid == opted.id:
                    # Newer authorized turn replaces active response while init is in flight.
                    _session_active_response_cache[opted.id] = "resp_new_authorized"
                    sessions._session_status_cache[opted.id] = "running"
                    store.set_session_live_status(opted.id, "running")
            return httpx.Response(201, json={"id": sid, "status": "idle"})
        return httpx.Response(200, json={})

    real_hook = runner_tunnel._run_connect_hook
    client_holder: list[httpx.AsyncClient] = []

    async def track_connect(hook: Any, connection: Any) -> None:
        if first_ready.is_set() and race_mode in ("cached_before_reconnect", "cached_no_forward"):
            # Simulate first-send winning before eager reconnect runs and caching 201 idle.
            resp = await initializer.initialize(
                opted,
                client_holder[0],
                timeout=5.0,
                generation=connection.generation,
                trigger="web_message",
            )
            assert resp.status_code == 201
            if race_mode == "cached_before_reconnect":
                # First-send forwarded a newer authorized turn.
                sessions._session_status_cache[opted.id] = "running"
                _session_active_response_cache[opted.id] = "resp_new_authorized"
                store.set_session_live_status(opted.id, "running")
        await real_hook(hook, connection)
        if not first_ready.is_set():
            first_ready.set()
        else:
            second_ready.set()

    monkeypatch.setattr(runner_tunnel, "_run_connect_hook", track_connect)
    first = None
    second = None
    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://runner"
        ) as client:
            client_holder.append(client)
            app.state.runner_router._clients[_RUNNER_ID] = client
            first = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(first, registry, connection_id="first-race-conn")
            await asyncio.wait_for(first_ready.wait(), budget(5))

            # Simulate an active mid-turn response interrupted by runner disconnect.
            published.clear()
            store.set_session_live_status(opted.id, "running")
            sessions._session_status_cache[opted.id] = "running"
            _session_active_response_cache[opted.id] = "resp_interrupted"
            reconnecting = True

            await first.send_input({"type": "websocket.disconnect", "code": 1006})
            await first.wait(timeout=budget(5))
            first = None

            second = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(second, registry, connection_id="second-race-conn")
            await asyncio.wait_for(second_ready.wait(), budget(5))

        assert init_calls == 1
        persisted = store.get_conversation(opted.id)
        assert persisted is not None
        if race_mode == "cached_no_forward":
            assert sessions._session_status_cache[opted.id] == "failed"
            assert _session_active_response_cache.get(opted.id) is None
            assert persisted.live_status == "failed"
            assert persisted.labels.get("omnigent.last_task_error_code") == "runner_interrupted"
            assert any(
                ev.get("type") == "session.status"
                and ev.get("status") == "failed"
                and (ev.get("error") or {}).get("code") == "runner_interrupted"
                for ev in published
            )
        else:
            assert sessions._session_status_cache[opted.id] == "running"
            assert _session_active_response_cache.get(opted.id) == "resp_new_authorized"
            assert persisted.live_status == "running"
            assert persisted.labels.get("omnigent.last_task_error_code") is None
            assert not any(
                ev.get("type") == "session.status" and ev.get("status") == "failed"
                for ev in published
            )
    finally:
        for comm in (first, second):
            if comm is not None:
                await comm.send_input({"type": "websocket.disconnect", "code": 1000})
                await comm.wait(timeout=budget(5))
        monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 0)
        grace = [
            task
            for task in asyncio.all_tasks()
            if task.get_name() == f"runner-disconnect-grace-{_RUNNER_ID}"
        ]
        for task in grace:
            task.cancel()
        if grace:
            await asyncio.gather(*grace, return_exceptions=True)
        sessions._session_status_cache.pop(opted.id, None)
        _session_active_response_cache.pop(opted.id, None)


@pytest.mark.parametrize("mode", ["settles_interrupted", "preserves_newer_turn"])
async def test_opted_reconnect_superseded_tunnel_settles_only_interrupted_response(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Tunnel replacement captures interrupted opted turns before the old tunnel closes."""
    from omnigent.runtime import session_stream
    from omnigent.server.acp_session_settings import (
        AcpSessionSettings,
        _disconnected_opted_turns,
    )
    from omnigent.server.routes._sessions.common import _session_active_response_cache

    registry = app.state.tunnel_registry
    store = app.state.runner_router._conversation_store
    initializer = app.state.runner_session_initializer
    opted = store.create_conversation(
        agent_id=agent.id,
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )

    published: list[dict[str, Any]] = []
    real_publish = session_stream.publish

    def record_publish(sid: str, event: dict[str, Any]) -> None:
        if sid == opted.id:
            published.append(event)
        real_publish(sid, event)

    monkeypatch.setattr(session_stream, "publish", record_publish)
    monkeypatch.setattr(sessions, "_ensure_runner_relay", lambda *_, **__: None)
    monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 5.0)

    first_ready, second_ready = asyncio.Event(), asyncio.Event()
    reconnecting = False
    client_holder: list[httpx.AsyncClient] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sessions":
            sid = json.loads(request.content)["session_id"]
            return httpx.Response(201, json={"id": sid, "status": "idle"})
        return httpx.Response(200, json={})

    real_hook = runner_tunnel._run_connect_hook

    async def track_connect(hook: Any, connection: Any) -> None:
        if reconnecting and mode == "preserves_newer_turn":
            resp = await initializer.initialize(
                opted,
                client_holder[0],
                timeout=5.0,
                generation=connection.generation,
                trigger="web_message",
            )
            assert resp.status_code == 201
            sessions._session_status_cache[opted.id] = "running"
            _session_active_response_cache[opted.id] = "resp_new_authorized"
            store.set_session_live_status(opted.id, "running")
        await real_hook(hook, connection)
        if not first_ready.is_set():
            first_ready.set()
        else:
            second_ready.set()

    monkeypatch.setattr(runner_tunnel, "_run_connect_hook", track_connect)
    first = None
    second = None
    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://runner"
        ) as client:
            client_holder.append(client)
            app.state.runner_router._clients[_RUNNER_ID] = client
            first = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(first, registry, connection_id="first-superseded")
            await asyncio.wait_for(first_ready.wait(), budget(5))
            first_session = registry.get(_RUNNER_ID)
            assert first_session is not None

            published.clear()
            store.set_session_live_status(opted.id, "running")
            sessions._session_status_cache[opted.id] = "running"
            _session_active_response_cache[opted.id] = "resp_interrupted"
            reconnecting = True

            # Register replacement tunnel BEFORE disconnecting the old one (supersession).
            second = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(second, registry, connection_id="second-superseding")
            await asyncio.wait_for(second_ready.wait(), budget(5))
            assert first_session.superseded is True
            assert first_session.close_code == 4000

            # Close the superseded tunnel as the peer observes 4000.
            await first.send_input({"type": "websocket.disconnect", "code": 4000})
            await first.wait(timeout=budget(5))
            first = None

        persisted = store.get_conversation(opted.id)
        assert persisted is not None
        if mode == "settles_interrupted":
            assert sessions._session_status_cache[opted.id] == "failed"
            assert _session_active_response_cache.get(opted.id) is None
            assert persisted.live_status == "failed"
            assert persisted.labels.get("omnigent.last_task_error_code") == "runner_interrupted"
            assert any(
                ev.get("type") == "session.status"
                and ev.get("status") == "failed"
                and (ev.get("error") or {}).get("code") == "runner_interrupted"
                for ev in published
            )
        else:
            assert sessions._session_status_cache[opted.id] == "running"
            assert _session_active_response_cache.get(opted.id) == "resp_new_authorized"
            assert persisted.live_status == "running"
            assert persisted.labels.get("omnigent.last_task_error_code") is None
            assert not any(
                ev.get("type") == "session.status" and ev.get("status") == "failed"
                for ev in published
            )
        assert _disconnected_opted_turns.get(_RUNNER_ID) is None
    finally:
        for comm in (first, second):
            if comm is not None:
                await comm.send_input({"type": "websocket.disconnect", "code": 1000})
                await comm.wait(timeout=budget(5))
        monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 0)
        sessions._session_status_cache.pop(opted.id, None)
        _session_active_response_cache.pop(opted.id, None)


async def test_opted_reconnect_obsolete_tunnel_cannot_fail_newer_running_turn(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An obsolete tunnel B paused at settings read cannot fail a turn tunnel C reports running."""
    from omnigent.runtime import session_stream
    from omnigent.server import acp_session_settings
    from omnigent.server.acp_session_settings import AcpSessionSettings
    from omnigent.server.routes._sessions.common import _session_active_response_cache

    registry = app.state.tunnel_registry
    store = app.state.runner_router._conversation_store
    opted = store.create_conversation(
        agent_id=agent.id,
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )

    published: list[dict[str, Any]] = []
    real_publish = session_stream.publish

    def record_publish(sid: str, event: dict[str, Any]) -> None:
        if sid == opted.id:
            published.append(event)
        real_publish(sid, event)

    monkeypatch.setattr(session_stream, "publish", record_publish)
    monkeypatch.setattr(sessions, "_ensure_runner_relay", lambda *_, **__: None)
    monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 5.0)

    a_ready, b_done, c_done = asyncio.Event(), asyncio.Event(), asyncio.Event()
    b_settings_paused, release_b = asyncio.Event(), asyncio.Event()
    init_count = 0

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal init_count
        if request.method == "POST" and request.url.path == "/v1/sessions":
            sid = json.loads(request.content)["session_id"]
            init_count += 1
            # Tunnel A=1 (idle), Tunnel B=2 (idle -> triggers settle), Tunnel C=3 (running).
            status = "running" if init_count >= 3 else "idle"
            return httpx.Response(201, json={"id": sid, "status": status})
        return httpx.Response(200, json={})

    real_load = acp_session_settings._load_acp_session_settings
    paused_once = False

    async def gating_load(conversation_store: Any, session_id: str) -> Any:
        nonlocal paused_once
        result = await real_load(conversation_store, session_id)
        if session_id == opted.id and not paused_once and init_count == 2:
            paused_once = True
            b_settings_paused.set()
            await release_b.wait()
        return result

    monkeypatch.setattr(acp_session_settings, "_load_acp_session_settings", gating_load)
    real_settle = acp_session_settings.settle_opted_reconnect
    detached_b_settle: list[asyncio.Task[bool]] = []

    async def spy_settle(*args: Any, **kwargs: Any) -> bool:
        # Run tunnel B's settle in a shielded task so it is not cancelled when
        # tunnel C supersedes B, exercising the post-await current-tunnel guard.
        if init_count == 2 and not detached_b_settle:
            task = asyncio.create_task(real_settle(*args, **kwargs))
            detached_b_settle.append(task)
            return await asyncio.shield(task)
        return await real_settle(*args, **kwargs)

    monkeypatch.setattr(acp_session_settings, "settle_opted_reconnect", spy_settle)
    real_hook = runner_tunnel._run_connect_hook

    async def track_connect(hook: Any, connection: Any) -> None:
        cid = connection.hello.connection_id
        try:
            await real_hook(hook, connection)
        finally:
            if cid == "tunnel-a":
                a_ready.set()
            elif cid == "tunnel-b":
                b_done.set()
            elif cid == "tunnel-c":
                c_done.set()

    monkeypatch.setattr(runner_tunnel, "_run_connect_hook", track_connect)
    tunnel_a = tunnel_b = tunnel_c = None
    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://runner"
        ) as client:
            app.state.runner_router._clients[_RUNNER_ID] = client
            tunnel_a = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_a, registry, connection_id="tunnel-a")
            await asyncio.wait_for(a_ready.wait(), budget(5))

            published.clear()
            store.set_session_live_status(opted.id, "running")
            sessions._session_status_cache[opted.id] = "running"
            _session_active_response_cache[opted.id] = "resp_active"

            # Tunnel B supersedes A, gets 201 idle, and pauses inside settings read.
            tunnel_b = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_b, registry, connection_id="tunnel-b")
            await asyncio.wait_for(b_settings_paused.wait(), budget(5))

            # Tunnel C supersedes B while B is paused, and reports the session running.
            tunnel_c = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_c, registry, connection_id="tunnel-c")
            await asyncio.wait_for(c_done.wait(), budget(5))

            # Release obsolete tunnel B and confirm its uncancelled settle returns False.
            release_b.set()
            assert len(detached_b_settle) == 1
            assert await asyncio.wait_for(detached_b_settle[0], budget(5)) is False
            await asyncio.wait_for(b_done.wait(), budget(5))

        persisted = store.get_conversation(opted.id)
        assert persisted is not None
        assert sessions._session_status_cache[opted.id] == "running"
        assert _session_active_response_cache.get(opted.id) == "resp_active"
        assert persisted.live_status == "running"
        assert persisted.labels.get("omnigent.last_task_error_code") is None
        assert not any(
            ev.get("type") == "session.status" and ev.get("status") == "failed" for ev in published
        )
    finally:
        release_b.set()
        for comm in (tunnel_a, tunnel_b, tunnel_c):
            if comm is not None:
                await comm.send_input({"type": "websocket.disconnect", "code": 1000})
                await comm.wait(timeout=budget(5))
        monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 0)
        sessions._session_status_cache.pop(opted.id, None)
        _session_active_response_cache.pop(opted.id, None)


async def test_disconnected_turns_avoid_event_loop_sql_and_clean_up_after_grace(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tunnel register/deregister perform zero event-loop SQL; grace and reconnect clean up."""
    from omnigent.server.acp_session_settings import (
        AcpSessionSettings,
        _disconnected_opted_turns,
    )
    from omnigent.server.routes._sessions.common import _session_active_response_cache

    registry = app.state.tunnel_registry
    store = app.state.runner_router._conversation_store
    opted_this = store.create_conversation(
        agent_id=agent.id,
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )
    non_opted_this = store.create_conversation(agent_id=agent.id, runner_id=_RUNNER_ID)
    opted_other = store.create_conversation(
        agent_id=agent.id,
        runner_id="runner-other-scope",
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )

    monkeypatch.setattr(sessions, "_ensure_runner_relay", lambda *_, **__: None)

    loop_tid = threading.get_ident()
    sync_sql_calls: list[str] = []
    real_get_convs = store.get_conversations
    real_get_settings = store.get_acp_session_settings

    def spy_get_convs(*args: Any, **kwargs: Any) -> Any:
        if threading.get_ident() == loop_tid:
            sync_sql_calls.append("get_conversations")
        return real_get_convs(*args, **kwargs)

    def spy_get_settings(*args: Any, **kwargs: Any) -> Any:
        if threading.get_ident() == loop_tid:
            sync_sql_calls.append("get_acp_session_settings")
        return real_get_settings(*args, **kwargs)

    monkeypatch.setattr(store, "get_conversations", spy_get_convs)
    monkeypatch.setattr(store, "get_acp_session_settings", spy_get_settings)

    second_ready = asyncio.Event()
    real_hook = runner_tunnel._run_connect_hook

    async def track_connect(hook: Any, connection: Any) -> None:
        await real_hook(hook, connection)
        if connection.hello.connection_id == "nosql-conn-2":
            second_ready.set()

    monkeypatch.setattr(runner_tunnel, "_run_connect_hook", track_connect)

    async def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(201, json={"id": "x", "status": "idle"})

    first = None
    second = None
    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://runner"
        ) as client:
            app.state.runner_router._clients[_RUNNER_ID] = client
            monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 0.05)
            sessions._session_status_cache[non_opted_this.id] = "running"
            _session_active_response_cache[non_opted_this.id] = "resp_non_opted"
            sessions._session_status_cache[opted_other.id] = "running"
            _session_active_response_cache[opted_other.id] = "resp_other_opted"
            sessions._session_status_cache[opted_this.id] = "running"
            _session_active_response_cache[opted_this.id] = "resp_this_opted"

            # Supersession register() must perform zero synchronous SQL on the event loop.
            first = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(first, registry, connection_id="nosql-conn-1")
            second = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(second, registry, connection_id="nosql-conn-2")
            await asyncio.wait_for(second_ready.wait(), budget(5))
            assert sync_sql_calls == []
            # Reconnect settled only opted_this; non-opted & other-runner turns stayed intact.
            assert sessions._session_status_cache[opted_this.id] == "failed"
            assert sessions._session_status_cache[non_opted_this.id] == "running"
            assert sessions._session_status_cache[opted_other.id] == "running"
            assert _disconnected_opted_turns.get(_RUNNER_ID) is None

            # Deregister active tunnel: bucket captures ONLY this runner's opted turn
            # (neither non_opted_this nor opted_other) with zero event-loop SQL.
            monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 0.25)
            sessions._session_status_cache[opted_this.id] = "running"
            _session_active_response_cache[opted_this.id] = "resp_this_opted_2"
            await first.send_input({"type": "websocket.disconnect", "code": 4000})
            await first.wait(timeout=budget(5))
            first = None
            await second.send_input({"type": "websocket.disconnect", "code": 1006})
            await second.wait(timeout=budget(5))
            second = None
            assert sync_sql_calls == []
            bucket = _disconnected_opted_turns.get(_RUNNER_ID)
            assert bucket is not None
            assert list(bucket.entries) == [opted_this.id]
            assert bucket.entries[opted_this.id].active_response_id == "resp_this_opted_2"

            grace = [
                task
                for task in asyncio.all_tasks()
                if task.get_name() == f"runner-disconnect-grace-{_RUNNER_ID}"
            ]
            assert grace
            await asyncio.wait_for(asyncio.gather(*grace), budget(5))
            await asyncio.sleep(0)
            assert _disconnected_opted_turns.get(_RUNNER_ID) is None
    finally:
        for comm in (first, second):
            if comm is not None:
                await comm.send_input({"type": "websocket.disconnect", "code": 1000})
                await comm.wait(timeout=budget(5))
        monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 0)
        for sid in (opted_this.id, non_opted_this.id, opted_other.id):
            sessions._session_status_cache.pop(sid, None)
            _session_active_response_cache.pop(sid, None)


async def test_opted_reconnect_rebound_session_cannot_be_failed_by_old_runner(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Old runner's active tunnel B cannot fail a session rebound to another runner."""
    from omnigent.runtime import session_stream
    from omnigent.server import acp_session_settings
    from omnigent.server.acp_session_settings import AcpSessionSettings
    from omnigent.server.routes._sessions.common import _session_active_response_cache

    registry = app.state.tunnel_registry
    store = app.state.runner_router._conversation_store
    opted = store.create_conversation(
        agent_id=agent.id,
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )

    published: list[dict[str, Any]] = []
    real_publish = session_stream.publish

    def record_publish(sid: str, event: dict[str, Any]) -> None:
        if sid == opted.id:
            published.append(event)
        real_publish(sid, event)

    monkeypatch.setattr(session_stream, "publish", record_publish)
    monkeypatch.setattr(sessions, "_ensure_runner_relay", lambda *_, **__: None)
    monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 5.0)

    a_ready, b_done = asyncio.Event(), asyncio.Event()
    b_settings_paused, release_b = asyncio.Event(), asyncio.Event()
    init_count = 0

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal init_count
        if request.method == "POST" and request.url.path == "/v1/sessions":
            sid = json.loads(request.content)["session_id"]
            init_count += 1
            return httpx.Response(201, json={"id": sid, "status": "idle"})
        return httpx.Response(200, json={})

    real_load = acp_session_settings._load_acp_session_settings
    paused_once = False

    async def gating_load(conversation_store: Any, session_id: str) -> Any:
        nonlocal paused_once
        result = await real_load(conversation_store, session_id)
        if session_id == opted.id and not paused_once and init_count == 2:
            paused_once = True
            b_settings_paused.set()
            await release_b.wait()
        return result

    monkeypatch.setattr(acp_session_settings, "_load_acp_session_settings", gating_load)
    settle_b_results: list[bool] = []
    real_settle = acp_session_settings.settle_opted_reconnect

    async def spy_settle(*args: Any, **kwargs: Any) -> bool:
        res = await real_settle(*args, **kwargs)
        if init_count == 2:
            settle_b_results.append(res)
        return res

    monkeypatch.setattr(acp_session_settings, "settle_opted_reconnect", spy_settle)
    real_hook = runner_tunnel._run_connect_hook

    async def track_connect(hook: Any, connection: Any) -> None:
        cid = connection.hello.connection_id
        try:
            await real_hook(hook, connection)
        finally:
            if cid == "rebind-a":
                a_ready.set()
            elif cid == "rebind-b":
                b_done.set()

    monkeypatch.setattr(runner_tunnel, "_run_connect_hook", track_connect)
    tunnel_a = tunnel_b = None
    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://runner"
        ) as client:
            app.state.runner_router._clients[_RUNNER_ID] = client
            tunnel_a = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_a, registry, connection_id="rebind-a")
            await asyncio.wait_for(a_ready.wait(), budget(5))

            published.clear()
            store.set_session_live_status(opted.id, "running")
            sessions._session_status_cache[opted.id] = "running"
            _session_active_response_cache[opted.id] = "resp_active"

            # Tunnel B supersedes A, gets 201 idle, and pauses right after settings read.
            tunnel_b = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_b, registry, connection_id="rebind-b")
            await asyncio.wait_for(b_settings_paused.wait(), budget(5))

            # Rebind the session to another runner while B remains old runner's current tunnel.
            store.replace_runner_id(opted.id, "new-runner")
            assert registry.get(_RUNNER_ID) is not None

            release_b.set()
            await asyncio.wait_for(b_done.wait(), budget(5))

        assert settle_b_results == [False]
        persisted = store.get_conversation(opted.id)
        assert persisted is not None
        assert persisted.runner_id == "new-runner"
        assert sessions._session_status_cache[opted.id] == "running"
        assert _session_active_response_cache.get(opted.id) == "resp_active"
        assert persisted.live_status == "running"
        assert persisted.labels.get("omnigent.last_task_error_code") is None
        assert not any(
            ev.get("type") == "session.status" and ev.get("status") == "failed" for ev in published
        )
    finally:
        release_b.set()
        for comm in (tunnel_a, tunnel_b):
            if comm is not None:
                await comm.send_input({"type": "websocket.disconnect", "code": 1000})
                await comm.wait(timeout=budget(5))
        monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 0)
        sessions._session_status_cache.pop(opted.id, None)
        _session_active_response_cache.pop(opted.id, None)


async def test_opted_reconnect_rebound_after_get_conversation_cannot_fail_session(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Conditional DB settlement blocks TOCTOU rebind racing right after get_conversation."""
    from omnigent.runtime import session_stream
    from omnigent.server import acp_session_settings
    from omnigent.server.acp_session_settings import AcpSessionSettings
    from omnigent.server.routes._sessions.common import _session_active_response_cache

    registry = app.state.tunnel_registry
    store = app.state.runner_router._conversation_store
    opted = store.create_conversation(
        agent_id=agent.id,
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )

    published: list[dict[str, Any]] = []
    real_publish = session_stream.publish

    def record_publish(sid: str, event: dict[str, Any]) -> None:
        if sid == opted.id:
            published.append(event)
        real_publish(sid, event)

    monkeypatch.setattr(session_stream, "publish", record_publish)
    monkeypatch.setattr(sessions, "_ensure_runner_relay", lambda *_, **__: None)
    monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 5.0)

    a_ready, b_done = asyncio.Event(), asyncio.Event()
    init_count = 0

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal init_count
        if request.method == "POST" and request.url.path == "/v1/sessions":
            sid = json.loads(request.content)["session_id"]
            init_count += 1
            return httpx.Response(201, json={"id": sid, "status": "idle"})
        return httpx.Response(200, json={})

    real_get_conv = store.get_conversation
    raced_once = False

    def racing_get_conv(conversation_id: str) -> Any:
        nonlocal raced_once
        row = real_get_conv(conversation_id)
        if conversation_id == opted.id and init_count == 2 and not raced_once:
            raced_once = True
            # Rebind in DB right after reading the old row, before returning to the loop.
            store.replace_runner_id(opted.id, "new-runner")
        return row

    monkeypatch.setattr(store, "get_conversation", racing_get_conv)
    settle_b_results: list[bool] = []
    real_settle = acp_session_settings.settle_opted_reconnect

    async def spy_settle(*args: Any, **kwargs: Any) -> bool:
        res = await real_settle(*args, **kwargs)
        if init_count == 2:
            settle_b_results.append(res)
        return res

    monkeypatch.setattr(acp_session_settings, "settle_opted_reconnect", spy_settle)
    real_hook = runner_tunnel._run_connect_hook

    async def track_connect(hook: Any, connection: Any) -> None:
        cid = connection.hello.connection_id
        try:
            await real_hook(hook, connection)
        finally:
            if cid == "toctou-a":
                a_ready.set()
            elif cid == "toctou-b":
                b_done.set()

    monkeypatch.setattr(runner_tunnel, "_run_connect_hook", track_connect)
    tunnel_a = tunnel_b = None
    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://runner"
        ) as client:
            app.state.runner_router._clients[_RUNNER_ID] = client
            tunnel_a = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_a, registry, connection_id="toctou-a")
            await asyncio.wait_for(a_ready.wait(), budget(5))

            published.clear()
            store.set_session_live_status(opted.id, "running")
            sessions._session_status_cache[opted.id] = "running"
            _session_active_response_cache[opted.id] = "resp_active"

            tunnel_b = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_b, registry, connection_id="toctou-b")
            await asyncio.wait_for(b_done.wait(), budget(5))

        assert raced_once is True
        assert settle_b_results == [False]
        persisted = real_get_conv(opted.id)
        assert persisted is not None
        assert persisted.runner_id == "new-runner"
        assert sessions._session_status_cache[opted.id] == "running"
        assert _session_active_response_cache.get(opted.id) == "resp_active"
        assert persisted.live_status == "running"
        assert persisted.labels.get("omnigent.last_task_error_code") is None
        assert not any(
            ev.get("type") == "session.status" and ev.get("status") == "failed" for ev in published
        )
    finally:
        for comm in (tunnel_a, tunnel_b):
            if comm is not None:
                await comm.send_input({"type": "websocket.disconnect", "code": 1000})
                await comm.wait(timeout=budget(5))
        monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 0)
        sessions._session_status_cache.pop(opted.id, None)
        _session_active_response_cache.pop(opted.id, None)


async def test_opted_reconnect_profiled_host_binding_captures_and_settles(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unbound opted session bound via bind_profiled_host is captured and settled on reconnect."""
    from uuid import uuid4

    from omnigent.server.acp_session_settings import AcpSessionSettings
    from omnigent.server.routes._sessions.common import _session_active_response_cache

    registry = app.state.tunnel_registry
    store = app.state.runner_router._conversation_store
    opted = store.create_conversation(
        agent_id=agent.id,
        runner_id=None,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )
    from omnigent.db.db_models import current_workspace_id

    profile = {
        "id": "profile-default",
        "revision": "rev-1",
        "name": "Default",
        "description": "Default sandbox profile",
        "provider": "local",
        "user_id": "user-1",
        "workspace_id": current_workspace_id(),
    }
    store.bind_profiled_host(opted.id, uuid4().hex, "/workspace", profile, runner_id=_RUNNER_ID)

    monkeypatch.setattr(sessions, "_ensure_runner_relay", lambda *_, **__: None)
    monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 5.0)

    loop_tid = threading.get_ident()
    sync_sql_calls: list[str] = []
    real_get_convs = store.get_conversations
    real_get_settings = store.get_acp_session_settings

    def spy_get_convs(*args: Any, **kwargs: Any) -> Any:
        if threading.get_ident() == loop_tid:
            sync_sql_calls.append("get_conversations")
        return real_get_convs(*args, **kwargs)

    def spy_get_settings(*args: Any, **kwargs: Any) -> Any:
        if threading.get_ident() == loop_tid:
            sync_sql_calls.append("get_acp_session_settings")
        return real_get_settings(*args, **kwargs)

    monkeypatch.setattr(store, "get_conversations", spy_get_convs)
    monkeypatch.setattr(store, "get_acp_session_settings", spy_get_settings)

    first_ready, second_ready = asyncio.Event(), asyncio.Event()
    real_hook = runner_tunnel._run_connect_hook

    async def track_connect(hook: Any, connection: Any) -> None:
        await real_hook(hook, connection)
        cid = connection.hello.connection_id
        if cid == "profile-conn-1":
            first_ready.set()
        elif cid == "profile-conn-2":
            second_ready.set()

    monkeypatch.setattr(runner_tunnel, "_run_connect_hook", track_connect)

    async def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sessions":
            sid = json.loads(request.content)["session_id"]
            return httpx.Response(201, json={"id": sid, "status": "idle"})
        return httpx.Response(200, json={})

    first = second = None
    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://runner"
        ) as client:
            app.state.runner_router._clients[_RUNNER_ID] = client
            first = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(first, registry, connection_id="profile-conn-1")
            await asyncio.wait_for(first_ready.wait(), budget(5))

            store.set_session_live_status(opted.id, "running")
            sessions._session_status_cache[opted.id] = "running"
            _session_active_response_cache[opted.id] = "resp_opted_interrupted"

            await first.send_input({"type": "websocket.disconnect", "code": 1006})
            await first.wait(timeout=budget(5))
            first = None
            assert sync_sql_calls == []

            second = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(second, registry, connection_id="profile-conn-2")
            await asyncio.wait_for(second_ready.wait(), budget(5))
            assert sync_sql_calls == []

        persisted = store.get_conversation(opted.id)
        assert persisted is not None
        assert sessions._session_status_cache[opted.id] == "failed"
        assert _session_active_response_cache.get(opted.id) is None
        assert persisted.live_status == "failed"
        assert persisted.labels.get("omnigent.last_task_error_code") == "runner_interrupted"
    finally:
        for comm in (first, second):
            if comm is not None:
                await comm.send_input({"type": "websocket.disconnect", "code": 1000})
                await comm.wait(timeout=budget(5))
        monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 0)
        sessions._session_status_cache.pop(opted.id, None)
        _session_active_response_cache.pop(opted.id, None)


async def test_opted_reconnect_same_runner_superseded_while_writer_paused_preserves_db_status(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Superseded tunnel B cannot overwrite tunnel C's DB live_status for the same runner_id."""
    from omnigent.runtime import session_stream
    from omnigent.server import acp_session_settings, session_live_state
    from omnigent.server.acp_session_settings import AcpSessionSettings
    from omnigent.server.routes._sessions.common import _session_active_response_cache

    registry = app.state.tunnel_registry
    store = app.state.runner_router._conversation_store
    opted = store.create_conversation(
        agent_id=agent.id,
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )

    published: list[dict[str, Any]] = []
    real_publish = session_stream.publish

    def record_publish(sid: str, event: dict[str, Any]) -> None:
        if sid == opted.id:
            published.append(event)
        real_publish(sid, event)

    monkeypatch.setattr(session_stream, "publish", record_publish)
    monkeypatch.setattr(sessions, "_ensure_runner_relay", lambda *_, **__: None)
    monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 5.0)

    a_ready, b_done, c_done = asyncio.Event(), asyncio.Event(), asyncio.Event()
    writer_entered = threading.Event()
    release_writer = threading.Event()
    init_count = 0

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal init_count
        if request.method == "POST" and request.url.path == "/v1/sessions":
            sid = json.loads(request.content)["session_id"]
            init_count += 1
            # Tunnel C observes running so its init does not queue on the paused writer.
            status = "running" if init_count == 3 else "idle"
            return httpx.Response(201, json={"id": sid, "status": status})
        return httpx.Response(200, json={})

    real_settle_db = acp_session_settings._settle_opted_live_status_if_owned
    paused_b = False
    b_db_results: list[bool] = []
    b_db_finished = threading.Event()

    def pausing_settle_db(*args: Any, **kwargs: Any) -> bool:
        nonlocal paused_b
        is_target = not paused_b and len(args) >= 2 and args[1] == opted.id
        if is_target:
            paused_b = True
            # Pause on the worker thread AFTER this job starts running so tunnel
            # cancellation cannot cancel the future before the DB transaction runs.
            writer_entered.set()
            release_writer.wait(timeout=10.0)
        res = real_settle_db(*args, **kwargs)
        if is_target:
            b_db_results.append(res)
            b_db_finished.set()
        return res

    monkeypatch.setattr(
        acp_session_settings, "_settle_opted_live_status_if_owned", pausing_settle_db
    )
    real_hook = runner_tunnel._run_connect_hook

    async def track_connect(hook: Any, connection: Any) -> None:
        cid = connection.hello.connection_id
        try:
            await real_hook(hook, connection)
        finally:
            if cid == "fence-a":
                a_ready.set()
            elif cid == "fence-b":
                b_done.set()
            elif cid == "fence-c":
                c_done.set()

    monkeypatch.setattr(runner_tunnel, "_run_connect_hook", track_connect)
    tunnel_a = tunnel_b = tunnel_c = None
    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://runner"
        ) as client:
            app.state.runner_router._clients[_RUNNER_ID] = client
            tunnel_a = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_a, registry, connection_id="fence-a")
            await asyncio.wait_for(a_ready.wait(), budget(5))

            published.clear()
            store.set_session_live_status(opted.id, "running")
            sessions._session_status_cache[opted.id] = "running"
            _session_active_response_cache[opted.id] = "resp_turn_1"
            session_live_state._last_status[opted.id] = "running"

            # Tunnel B supersedes A on the same runner_id and enters its DB
            # settlement job on the session_live_state worker thread.
            tunnel_b = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_b, registry, connection_id="fence-b")
            assert await asyncio.to_thread(writer_entered.wait, 5.0)

            # While B's DB writer job is mid-flight, Tunnel C registers on the SAME
            # runner_id (superseding B) while live_status and response cache remain active.
            tunnel_c = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_c, registry, connection_id="fence-c")
            await asyncio.wait_for(c_done.wait(), budget(5))

            # Release B's running DB job; the in-transaction fence must reject the UPDATE.
            release_writer.set()
            await asyncio.wait_for(b_done.wait(), budget(5))
            assert await asyncio.to_thread(b_db_finished.wait, 5.0)

        assert paused_b is True
        assert b_db_results == [False]
        persisted = store.get_conversation(opted.id)
        assert persisted is not None
        assert persisted.runner_id == _RUNNER_ID
        assert persisted.live_status == "running"
        assert sessions._session_status_cache[opted.id] == "running"
        assert _session_active_response_cache.get(opted.id) == "resp_turn_1"
        assert session_live_state._last_status.get(opted.id) == "running"
        assert persisted.labels.get("omnigent.last_task_error_code") is None
        assert not any(
            ev.get("type") == "session.status" and ev.get("status") == "failed" for ev in published
        )
    finally:
        release_writer.set()
        for comm in (tunnel_a, tunnel_b, tunnel_c):
            if comm is not None:
                await comm.send_input({"type": "websocket.disconnect", "code": 1000})
                await comm.wait(timeout=budget(5))
        monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 0)
        sessions._session_status_cache.pop(opted.id, None)
        _session_active_response_cache.pop(opted.id, None)


async def test_opted_reconnect_slow_sql_update_does_not_stall_event_loop_or_clobber_tunnel_c(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slow conditional SQL UPDATE neither stalls the event loop nor overwrites tunnel C."""
    import contextlib
    import time

    from sqlalchemy import event as sa_event

    from omnigent.runtime import session_stream
    from omnigent.server import session_live_state
    from omnigent.server.acp_session_settings import AcpSessionSettings
    from omnigent.server.routes._sessions.common import _session_active_response_cache

    registry = app.state.tunnel_registry
    store = app.state.runner_router._conversation_store
    opted = store.create_conversation(
        agent_id=agent.id,
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )

    published: list[dict[str, Any]] = []
    real_publish = session_stream.publish

    def record_publish(sid: str, event: dict[str, Any]) -> None:
        if sid == opted.id:
            published.append(event)
        real_publish(sid, event)

    monkeypatch.setattr(session_stream, "publish", record_publish)
    monkeypatch.setattr(sessions, "_ensure_runner_relay", lambda *_, **__: None)
    monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 5.0)

    a_ready, b_done, c_registered, c_done = (asyncio.Event() for _ in range(4))
    sql_entered = threading.Event()
    sql_exited = threading.Event()
    sql_delay_s = 0.25
    armed = False
    delayed = False
    init_count = 0

    def slow_settlement_update(
        conn: Any, cursor: Any, statement: str, parameters: Any, context: Any, executemany: bool
    ) -> None:
        nonlocal delayed
        if (
            armed
            and not delayed
            and "UPDATE omnigent_conversation_metadata" in statement
            and "live_status" in statement
        ):
            delayed = True
            sql_entered.set()
            time.sleep(sql_delay_s)
            sql_exited.set()

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal init_count
        if request.method == "POST" and request.url.path == "/v1/sessions":
            sid = json.loads(request.content)["session_id"]
            init_count += 1
            status = "running" if init_count == 3 else "idle"
            return httpx.Response(201, json={"id": sid, "status": status})
        return httpx.Response(200, json={})

    real_hook = runner_tunnel._run_connect_hook

    async def track_connect(hook: Any, connection: Any) -> None:
        cid = connection.hello.connection_id
        if cid == "sql-c":
            c_registered.set()
        try:
            await real_hook(hook, connection)
        finally:
            if cid == "sql-a":
                a_ready.set()
            elif cid == "sql-b":
                b_done.set()
            elif cid == "sql-c":
                c_done.set()

    monkeypatch.setattr(runner_tunnel, "_run_connect_hook", track_connect)
    engine = store._engine
    sa_event.listen(engine, "before_cursor_execute", slow_settlement_update)
    tunnel_a = tunnel_b = tunnel_c = None
    heartbeat_task: asyncio.Task[float] | None = None
    stop_heartbeat = asyncio.Event()
    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://runner"
        ) as client:
            app.state.runner_router._clients[_RUNNER_ID] = client
            tunnel_a = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_a, registry, connection_id="sql-a")
            await asyncio.wait_for(a_ready.wait(), budget(5))

            published.clear()
            store.set_session_live_status(opted.id, "running")
            sessions._session_status_cache[opted.id] = "running"
            _session_active_response_cache[opted.id] = "resp_active"
            session_live_state._last_status[opted.id] = "running"

            async def _heartbeat() -> float:
                max_gap = 0.0
                last = time.monotonic()
                while not stop_heartbeat.is_set():
                    await asyncio.sleep(0.01)
                    now = time.monotonic()
                    max_gap = max(max_gap, now - last)
                    last = now
                return max_gap

            heartbeat_task = asyncio.create_task(_heartbeat())
            armed = True

            tunnel_b = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_b, registry, connection_id="sql-b")
            assert await asyncio.to_thread(sql_entered.wait, 5.0)

            # Tunnel C registers and becomes active on the event loop while B is paused inside SQL.
            c_start = time.monotonic()
            tunnel_c = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_c, registry, connection_id="sql-c")
            await asyncio.wait_for(c_registered.wait(), budget(5))
            c_registered_elapsed = time.monotonic() - c_start
            c_registered_before_sql_exited = not sql_exited.is_set()
            c_session = registry.get(_RUNNER_ID)
            assert c_session is not None and c_session.hello.connection_id == "sql-c"

            await asyncio.wait_for(c_done.wait(), budget(5))
            await asyncio.wait_for(b_done.wait(), budget(5))
            assert await asyncio.to_thread(sql_exited.wait, 5.0)
            stop_heartbeat.set()
            max_heartbeat_gap = await heartbeat_task
            heartbeat_task = None

        assert delayed is True
        assert max_heartbeat_gap < 0.15, f"event loop stalled for {max_heartbeat_gap:.3f}s"
        assert c_registered_before_sql_exited and c_registered_elapsed < 0.15, (
            f"tunnel C registration waited {c_registered_elapsed:.3f}s behind slow SQL"
        )
        persisted = store.get_conversation(opted.id)
        assert persisted is not None
        assert persisted.runner_id == _RUNNER_ID
        assert persisted.live_status == "running"
        assert sessions._session_status_cache[opted.id] == "running"
        assert _session_active_response_cache.get(opted.id) == "resp_active"
        assert session_live_state._last_status.get(opted.id) == "running"
        assert persisted.labels.get("omnigent.last_task_error_code") is None
        assert not any(
            ev.get("type") == "session.status" and ev.get("status") == "failed" for ev in published
        )
    finally:
        armed = False
        stop_heartbeat.set()
        if heartbeat_task is not None:
            heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await heartbeat_task
        sa_event.remove(engine, "before_cursor_execute", slow_settlement_update)
        for comm in (tunnel_a, tunnel_b, tunnel_c):
            if comm is not None:
                await comm.send_input({"type": "websocket.disconnect", "code": 1000})
                await comm.wait(timeout=budget(5))
        monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 0)
        sessions._session_status_cache.pop(opted.id, None)
        _session_active_response_cache.pop(opted.id, None)


async def test_opted_reconnect_commit_phase_supersession_repairs_on_worker_after_cancel(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Superseding B during session.commit() repairs DB on the worker even after B is cancelled."""
    import time

    from sqlalchemy import event as sa_event

    from omnigent.runtime import session_stream
    from omnigent.server import acp_session_settings, session_live_state
    from omnigent.server.acp_session_settings import AcpSessionSettings
    from omnigent.server.routes._sessions.common import _session_active_response_cache

    registry = app.state.tunnel_registry
    store = app.state.runner_router._conversation_store
    opted = store.create_conversation(
        agent_id=agent.id,
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )

    published: list[dict[str, Any]] = []
    real_publish = session_stream.publish

    def record_publish(sid: str, event: dict[str, Any]) -> None:
        if sid == opted.id:
            published.append(event)
        real_publish(sid, event)

    monkeypatch.setattr(session_stream, "publish", record_publish)
    monkeypatch.setattr(sessions, "_ensure_runner_relay", lambda *_, **__: None)
    monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 5.0)

    worker_results: list[bool] = []
    worker_done = threading.Event()
    real_settle_worker = acp_session_settings._settle_opted_live_status_if_owned

    def spy_settle_worker(*args: Any, **kwargs: Any) -> bool:
        try:
            result = real_settle_worker(*args, **kwargs)
            worker_results.append(result)
            return result
        finally:
            worker_done.set()

    monkeypatch.setattr(
        acp_session_settings, "_settle_opted_live_status_if_owned", spy_settle_worker
    )

    a_ready, b_done, c_registered, c_done = (asyncio.Event() for _ in range(4))
    commit_entered = threading.Event()
    release_commit = threading.Event()
    armed = False
    target_conn_id: int | None = None
    paused_commit = False
    init_count = 0

    def mark_settlement_conn(
        conn: Any, cursor: Any, statement: str, parameters: Any, context: Any, executemany: bool
    ) -> None:
        nonlocal target_conn_id
        if (
            armed
            and not paused_commit
            and "UPDATE omnigent_conversation_metadata" in statement
            and "live_status" in statement
        ):
            target_conn_id = id(conn)

    def pause_settlement_commit(conn: Any) -> None:
        nonlocal paused_commit
        if armed and not paused_commit and id(conn) == target_conn_id:
            paused_commit = True
            commit_entered.set()
            release_commit.wait(5.0)

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal init_count
        if request.method == "POST" and request.url.path == "/v1/sessions":
            sid = json.loads(request.content)["session_id"]
            init_count += 1
            status = "running" if init_count == 3 else "idle"
            return httpx.Response(201, json={"id": sid, "status": status})
        return httpx.Response(200, json={})

    real_hook = runner_tunnel._run_connect_hook

    async def track_connect(hook: Any, connection: Any) -> None:
        cid = connection.hello.connection_id
        if cid == "commit-c":
            c_registered.set()
        try:
            await real_hook(hook, connection)
        finally:
            if cid == "commit-a":
                a_ready.set()
            elif cid == "commit-b":
                b_done.set()
            elif cid == "commit-c":
                c_done.set()

    monkeypatch.setattr(runner_tunnel, "_run_connect_hook", track_connect)
    engine = store._engine
    sa_event.listen(engine, "before_cursor_execute", mark_settlement_conn)
    sa_event.listen(engine, "commit", pause_settlement_commit)
    tunnel_a = tunnel_b = tunnel_c = None
    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://runner"
        ) as client:
            app.state.runner_router._clients[_RUNNER_ID] = client
            tunnel_a = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_a, registry, connection_id="commit-a")
            await asyncio.wait_for(a_ready.wait(), budget(5))

            published.clear()
            store.set_session_live_status(opted.id, "running")
            sessions._session_status_cache[opted.id] = "running"
            _session_active_response_cache[opted.id] = "resp_active"
            session_live_state._last_status[opted.id] = "running"
            armed = True

            tunnel_b = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_b, registry, connection_id="commit-b")
            assert await asyncio.to_thread(commit_entered.wait, 5.0)

            # Supersede B with C while B's worker is paused inside SQLAlchemy commit.
            c_start = time.monotonic()
            tunnel_c = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_c, registry, connection_id="commit-c")
            await asyncio.wait_for(c_registered.wait(), budget(5))
            assert time.monotonic() - c_start < 0.15

            # B's async recovery task is cancelled and exits BEFORE commit even finishes.
            await asyncio.wait_for(b_done.wait(), budget(5))

            # Now release B's commit; the worker thread itself must run the undo repair.
            release_commit.set()
            assert await asyncio.to_thread(worker_done.wait, 5.0)
            await asyncio.wait_for(c_done.wait(), budget(5))

        assert paused_commit is True
        assert worker_results == [False]
        persisted = store.get_conversation(opted.id)
        assert persisted is not None
        assert persisted.runner_id == _RUNNER_ID
        assert persisted.live_status == "running"
        assert sessions._session_status_cache[opted.id] == "running"
        assert _session_active_response_cache.get(opted.id) == "resp_active"
        assert session_live_state._last_status.get(opted.id) == "running"
        assert persisted.labels.get("omnigent.last_task_error_code") is None
        assert not any(
            ev.get("type") == "session.status" and ev.get("status") == "failed" for ev in published
        )
    finally:
        armed = False
        release_commit.set()
        if paused_commit:
            await asyncio.to_thread(worker_done.wait, 5.0)
        sa_event.remove(engine, "commit", pause_settlement_commit)
        sa_event.remove(engine, "before_cursor_execute", mark_settlement_conn)
        for comm in (tunnel_a, tunnel_b, tunnel_c):
            if comm is not None:
                await comm.send_input({"type": "websocket.disconnect", "code": 1000})
                await comm.wait(timeout=budget(5))
        monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 0)
        sessions._session_status_cache.pop(opted.id, None)
        _session_active_response_cache.pop(opted.id, None)


async def test_opted_reconnect_compensating_restore_preserves_subsequent_failure(
    app: FastAPI, agent: Agent
) -> None:
    """Compensating undo must never clobber a newer failure (label updated_at or cache)."""
    from sqlalchemy import update

    from omnigent.db.db_models import SqlConversationLabel
    from omnigent.server import acp_session_settings
    from omnigent.server.acp_session_settings import AcpSessionSettings
    from omnigent.stores.conversation_store.sqlalchemy_store import (
        current_workspace_id,
        run_write_transaction,
    )

    store = app.state.runner_router._conversation_store
    opted = store.create_conversation(
        agent_id=agent.id,
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )
    store.set_labels(opted.id, {"omnigent.last_task_error_code": "older_error"})
    store.set_session_live_status(opted.id, "failed")
    prior_fingerprint = acp_session_settings._read_error_label_fingerprint(store, opted.id)
    assert prior_fingerprint is not None and prior_fingerprint[0] == "older_error"

    # Case 1: newer failure refreshes the error label's updated_at (even with same error code).
    def bump_label_timestamp(session: Any) -> None:
        session.execute(
            update(SqlConversationLabel)
            .where(
                SqlConversationLabel.workspace_id == current_workspace_id(),
                SqlConversationLabel.conversation_id == opted.id,
                SqlConversationLabel.key == "omnigent.last_task_error_code",
            )
            .values(updated_at=(prior_fingerprint[1] or 0) + 60)
        )

    run_write_transaction(
        store._conv_session_immediate, "bump_test_label_ts", bump_label_timestamp
    )
    assert (
        acp_session_settings._compensate_superseded_opted_settlement(
            store,
            opted.id,
            _RUNNER_ID,
            prior_fingerprint,
            "running",
            lambda: "running",
        )
        is False
    )
    persisted = store.get_conversation(opted.id)
    assert persisted is not None and persisted.live_status == "failed"

    # Case 2: authoritative in-memory status is already "failed" even before label writes.
    refreshed_fingerprint = acp_session_settings._read_error_label_fingerprint(store, opted.id)
    assert (
        acp_session_settings._compensate_superseded_opted_settlement(
            store,
            opted.id,
            _RUNNER_ID,
            refreshed_fingerprint,
            "running",
            lambda: "failed",
        )
        is False
    )
    persisted = store.get_conversation(opted.id)
    assert persisted is not None and persisted.live_status == "failed"


async def test_opted_reconnect_cold_cache_waits_for_in_flight_compensation_and_settles(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cold-cache C waits for B's in-flight worker compensation before reading DB status."""
    import time

    from sqlalchemy import event as sa_event

    from omnigent.runtime import session_stream
    from omnigent.server import acp_session_settings, session_live_state
    from omnigent.server.acp_session_settings import AcpSessionSettings
    from omnigent.server.routes._sessions.common import _session_active_response_cache

    store = app.state.runner_router._conversation_store
    registry = app.state.tunnel_registry
    monkeypatch.setattr(sessions, "_ensure_runner_relay", lambda *_, **__: None)
    monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 60.0)

    opted = store.create_conversation(
        agent_id=agent.id,
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )
    published: list[dict[str, Any]] = []
    real_publish = session_stream.publish

    def record_publish(sid: str, payload: dict[str, Any]) -> None:
        if sid == opted.id:
            published.append(dict(payload))
        real_publish(sid, payload)

    monkeypatch.setattr(session_stream, "publish", record_publish)

    real_compensate = acp_session_settings._compensate_superseded_opted_settlement
    comp_entered = threading.Event()
    release_comp = threading.Event()
    comp_results: list[bool] = []

    def paused_compensate(*args: Any, **kwargs: Any) -> bool:
        comp_entered.set()
        release_comp.wait(5.0)
        res = real_compensate(*args, **kwargs)
        comp_results.append(res)
        return res

    monkeypatch.setattr(
        acp_session_settings, "_compensate_superseded_opted_settlement", paused_compensate
    )

    real_settle = acp_session_settings.settle_opted_reconnect
    c_entered_settle = asyncio.Event()

    async def spy_settle(*args: Any, **kwargs: Any) -> bool:
        conn = args[4] if len(args) > 4 else kwargs.get("connection")
        if getattr(getattr(conn, "hello", None), "connection_id", None) == "cold-c":
            c_entered_settle.set()
        return await real_settle(*args, **kwargs)

    monkeypatch.setattr(acp_session_settings, "settle_opted_reconnect", spy_settle)

    b_done, c_registered, c_done = (asyncio.Event() for _ in range(3))
    commit_entered = threading.Event()
    release_commit = threading.Event()
    armed = False
    target_conn_id: int | None = None
    paused_commit = False

    def mark_settlement_conn(
        conn: Any, cursor: Any, statement: str, parameters: Any, context: Any, executemany: bool
    ) -> None:
        nonlocal target_conn_id
        if (
            armed
            and not paused_commit
            and "UPDATE omnigent_conversation_metadata" in statement
            and "live_status" in statement
        ):
            target_conn_id = id(conn)

    def pause_settlement_commit(conn: Any) -> None:
        nonlocal paused_commit
        if armed and not paused_commit and id(conn) == target_conn_id:
            paused_commit = True
            commit_entered.set()
            release_commit.wait(5.0)

    async def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sessions":
            sid = json.loads(request.content)["session_id"]
            return httpx.Response(201, json={"id": sid, "status": "idle"})
        return httpx.Response(200, json={})

    real_hook = runner_tunnel._run_connect_hook

    async def track_connect(hook: Any, connection: Any) -> None:
        cid = connection.hello.connection_id
        if cid == "cold-c":
            c_registered.set()
        try:
            await real_hook(hook, connection)
        finally:
            if cid == "cold-b":
                b_done.set()
            elif cid == "cold-c":
                c_done.set()

    monkeypatch.setattr(runner_tunnel, "_run_connect_hook", track_connect)
    engine = store._engine
    sa_event.listen(engine, "before_cursor_execute", mark_settlement_conn)
    sa_event.listen(engine, "commit", pause_settlement_commit)
    tunnel_b = tunnel_c = None
    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://runner"
        ) as client:
            app.state.runner_router._clients[_RUNNER_ID] = client
            # Persist running with BOTH caches empty (cold-cache server restart / replica).
            store.set_session_live_status(opted.id, "running")
            sessions._session_status_cache.pop(opted.id, None)
            _session_active_response_cache.pop(opted.id, None)
            session_live_state._last_status.pop(opted.id, None)
            published.clear()
            armed = True

            tunnel_b = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_b, registry, connection_id="cold-b")
            assert await asyncio.to_thread(commit_entered.wait, 5.0)

            # Admit C quickly while B is mid-commit; C must supersede B without blocking.
            c_start = time.monotonic()
            tunnel_c = await _connect_route(app, _TUNNEL_PATH)
            await _send_hello(tunnel_c, registry, connection_id="cold-c")
            await asyncio.wait_for(c_registered.wait(), budget(5))
            assert time.monotonic() - c_start < 0.15

            # B is cancelled before commit completes; release commit so B pauses in compensation.
            await asyncio.wait_for(b_done.wait(), budget(5))
            release_commit.set()
            assert await asyncio.to_thread(comp_entered.wait, 5.0)

            # C reaches settle_opted_reconnect while B's transient "failed" is still in DB.
            await asyncio.wait_for(c_entered_settle.wait(), budget(5))
            await asyncio.sleep(0.05)
            assert not c_done.is_set()

            # Release B's compensation; B restores "running" and C then settles to "failed".
            release_comp.set()
            await asyncio.wait_for(c_done.wait(), budget(5))

        assert comp_results == [True]
        persisted = store.get_conversation(opted.id)
        assert persisted is not None
        assert persisted.live_status == "failed"
        assert persisted.labels.get("omnigent.last_task_error_code") == "runner_interrupted"
        assert sessions._session_status_cache.get(opted.id) == "failed"
        assert any(
            ev.get("type") == "session.status"
            and ev.get("status") == "failed"
            and (ev.get("error") or {}).get("code") == "runner_interrupted"
            for ev in published
        )
    finally:
        armed = False
        release_commit.set()
        release_comp.set()
        sa_event.remove(engine, "commit", pause_settlement_commit)
        sa_event.remove(engine, "before_cursor_execute", mark_settlement_conn)
        for comm in (tunnel_b, tunnel_c):
            if comm is not None:
                await comm.send_input({"type": "websocket.disconnect", "code": 1000})
                await comm.wait(timeout=budget(5))
        monkeypatch.setattr(sessions, "RUNNER_DISCONNECT_GRACE_S", 0)
        sessions._session_status_cache.pop(opted.id, None)
        _session_active_response_cache.pop(opted.id, None)


async def test_opted_reconnect_split_db_compensation_preserves_subsequent_failure(
    tmp_path: Any,
) -> None:
    """Split-DB compensation matches metadata-row token and AP label fingerprint."""
    from sqlalchemy import event as sa_event

    from omnigent.acp_extensions import OPTED_SETTLEMENT_TOKEN_KEY
    from omnigent.server import acp_session_settings
    from omnigent.server.acp_session_settings import AcpSessionSettings
    from omnigent.stores.conversation_store.sqlalchemy_store import (
        SqlAlchemyConversationStore,
    )

    meta_uri = f"sqlite:///{tmp_path / 'meta.db'}"
    conv_uri = f"sqlite:///{tmp_path / 'conv.db'}"
    store = SqlAlchemyConversationStore(meta_uri, conversation_storage_location=conv_uri)
    assert store._engine is not store._conv_engine

    # Case 1: newer set_session_live_status("failed") clears metadata-row token (even
    # before/without any label write), so compensation leaves the newer failure intact.
    opted_a = store.create_conversation(
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )
    store.set_session_live_status(opted_a.id, "running")
    snap_a: dict[str, Any] = {}
    assert acp_session_settings._settle_opted_live_status_if_owned(
        store,
        opted_a.id,
        _RUNNER_ID,
        True,
        snapshot_out=snap_a,
    )
    assert isinstance(snap_a.get("settlement_token"), str)
    # Internal token must never leak via get_acp_session_settings.
    public_settings = store.get_acp_session_settings(opted_a.id)
    assert public_settings is not None
    assert OPTED_SETTLEMENT_TOKEN_KEY not in public_settings

    # Newer durable failure commits on metadata DB alone (no label yet) while cache says running.
    store.set_session_live_status(opted_a.id, "failed")
    assert (
        acp_session_settings._compensate_superseded_opted_settlement(
            store,
            opted_a.id,
            _RUNNER_ID,
            snap_a.get("prior_error_label"),
            snap_a.get("prior_db_status"),
            lambda: "running",
            settlement_token=snap_a.get("settlement_token"),
        )
        is False
    )
    store.set_labels(opted_a.id, {"omnigent.last_task_error_code": "newer_failure"})
    assert (
        acp_session_settings._compensate_superseded_opted_settlement(
            store,
            opted_a.id,
            _RUNNER_ID,
            snap_a.get("prior_error_label"),
            snap_a.get("prior_db_status"),
            lambda: "running",
            settlement_token=snap_a.get("settlement_token"),
        )
        is False
    )
    persisted_a = store.get_conversation(opted_a.id)
    assert persisted_a is not None and persisted_a.live_status == "failed"

    # Case 2: label written on separate AP engine right inside metadata before_cursor_execute
    # during compensation also rolls back the metadata UPDATE cleanly.
    opted_b = store.create_conversation(
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )
    store.set_session_live_status(opted_b.id, "running")
    snap_b: dict[str, Any] = {}
    assert acp_session_settings._settle_opted_live_status_if_owned(
        store,
        opted_b.id,
        _RUNNER_ID,
        True,
        snapshot_out=snap_b,
    )
    injected = False

    def inject_ap_label(
        conn: Any, cursor: Any, statement: str, parameters: Any, context: Any, executemany: bool
    ) -> None:
        nonlocal injected
        if (
            not injected
            and "UPDATE omnigent_conversation_metadata" in statement
            and "live_status" in statement
        ):
            injected = True
            store.set_labels(opted_b.id, {"omnigent.last_task_error_code": "mid_tx_failure"})

    sa_event.listen(store._engine, "before_cursor_execute", inject_ap_label)
    try:
        assert (
            acp_session_settings._compensate_superseded_opted_settlement(
                store,
                opted_b.id,
                _RUNNER_ID,
                snap_b.get("prior_error_label"),
                snap_b.get("prior_db_status"),
                lambda: "running",
                settlement_token=snap_b.get("settlement_token"),
            )
            is False
        )
    finally:
        sa_event.remove(store._engine, "before_cursor_execute", inject_ap_label)
    assert injected is True
    persisted_b = store.get_conversation(opted_b.id)
    assert persisted_b is not None and persisted_b.live_status == "failed"


async def test_opted_reconnect_post_fence_cancel_preserves_queued_repair(
    app: FastAPI, agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling retired tunnel B while restore_fut is queued must not cancel the repair."""
    import concurrent.futures
    import contextlib
    from types import SimpleNamespace

    from omnigent.runtime import session_stream
    from omnigent.server import acp_session_settings, session_live_state
    from omnigent.server.acp_session_settings import AcpSessionSettings
    from omnigent.server.routes._sessions.common import _session_active_response_cache

    store = app.state.runner_router._conversation_store
    registry = app.state.tunnel_registry
    opted = store.create_conversation(
        agent_id=agent.id,
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )
    store.set_session_live_status(opted.id, "running")
    sessions._session_status_cache.pop(opted.id, None)
    _session_active_response_cache.pop(opted.id, None)
    session_live_state._last_status.pop(opted.id, None)

    published: list[dict[str, Any]] = []
    real_publish = session_stream.publish

    def record_publish(sid: str, payload: dict[str, Any]) -> None:
        if sid == opted.id:
            published.append(dict(payload))
        real_publish(sid, payload)

    monkeypatch.setattr(session_stream, "publish", record_publish)

    conn_b = registry.register(
        _RUNNER_ID,
        SimpleNamespace(),
        SimpleNamespace(runner_id=_RUNNER_ID, connection_id="queued-b"),
    )
    conn_c: Any = None

    writer_occupied = threading.Event()
    release_writer = threading.Event()
    restore_queued = asyncio.Event()
    restore_futures: list[concurrent.futures.Future[Any]] = []
    b_worker_succeeded = False
    main_thread_id = threading.get_ident()
    superseded_on_main = False

    real_submit = session_live_state.submit
    loop = asyncio.get_running_loop()

    def spy_submit(op: str, fn: Any, *args: Any, **kwargs: Any) -> concurrent.futures.Future[Any]:
        fut = real_submit(op, fn, *args, **kwargs)
        if op == "restore_superseded_opted_live_status":
            restore_futures.append(fut)
            loop.call_soon_threadsafe(restore_queued.set)
        return fut

    monkeypatch.setattr(session_live_state, "submit", spy_submit)

    real_settle_worker = acp_session_settings._settle_opted_live_status_if_owned

    def spy_settle_worker(*args: Any, **kwargs: Any) -> bool:
        nonlocal b_worker_succeeded
        res = real_settle_worker(*args, **kwargs)
        if res and not b_worker_succeeded:
            b_worker_succeeded = True

            # Occupy the ordered writer immediately behind B's committed write.
            def hold_writer() -> None:
                writer_occupied.set()
                release_writer.wait(5.0)

            real_submit("test_occupy_writer", hold_writer)
        return res

    monkeypatch.setattr(
        acp_session_settings, "_settle_opted_live_status_if_owned", spy_settle_worker
    )

    real_check_fence = acp_session_settings._check_fence

    def spy_check_fence(fence: Any) -> bool:
        nonlocal conn_c, superseded_on_main
        if (
            b_worker_succeeded
            and not superseded_on_main
            and threading.get_ident() == main_thread_id
        ):
            superseded_on_main = True
            # Supersede B with C right before B's post-worker fence check.
            conn_c = registry.register(
                _RUNNER_ID,
                SimpleNamespace(),
                SimpleNamespace(runner_id=_RUNNER_ID, connection_id="queued-c"),
            )
        return real_check_fence(fence)

    monkeypatch.setattr(acp_session_settings, "_check_fence", spy_check_fence)

    idle_resp = httpx.Response(201, json={"id": opted.id, "status": "idle"})
    b_task = asyncio.create_task(
        acp_session_settings.settle_opted_reconnect(
            opted, idle_resp, store, connection=conn_b, tunnel_registry=registry
        )
    )
    try:
        assert await asyncio.to_thread(writer_occupied.wait, 5.0)
        await asyncio.wait_for(restore_queued.wait(), budget(5))
        assert len(restore_futures) == 1
        restore_fut = restore_futures[0]
        assert not restore_fut.done()

        # Cancel retired tunnel B while restore_fut is still queued behind the busy writer.
        b_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await b_task
        assert not restore_fut.cancelled()

        # Tunnel C arrives cold-cache with 201 idle and must wait for B's queued repair.
        c_task = asyncio.create_task(
            acp_session_settings.settle_opted_reconnect(
                opted, idle_resp, store, connection=conn_c, tunnel_registry=registry
            )
        )
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(c_task), timeout=0.05)
        assert not c_task.done()

        # Release the writer so B's repair restores "running" and C settles with label + SSE.
        release_writer.set()
        assert await asyncio.wait_for(c_task, budget(5)) is True
        assert restore_fut.done() and not restore_fut.cancelled()

        persisted = store.get_conversation(opted.id)
        assert persisted is not None
        assert persisted.live_status == "failed"
        assert persisted.labels.get("omnigent.last_task_error_code") == "runner_interrupted"
        assert sessions._session_status_cache.get(opted.id) == "failed"
        assert any(
            ev.get("type") == "session.status"
            and ev.get("status") == "failed"
            and (ev.get("error") or {}).get("code") == "runner_interrupted"
            for ev in published
        )
    finally:
        release_writer.set()
        if not b_task.done():
            b_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await b_task
        if conn_c is not None:
            registry.deregister(_RUNNER_ID, conn_c)
        registry.deregister(_RUNNER_ID, conn_b)
        sessions._session_status_cache.pop(opted.id, None)
        _session_active_response_cache.pop(opted.id, None)


async def test_set_session_live_status_non_opted_single_update_and_opted_clears_token(
    tmp_path: Any,
) -> None:
    """Non-opted live-status writes stay a single UPDATE; opted writes clear the token."""
    from sqlalchemy import event as sa_event
    from sqlalchemy import select

    from omnigent.acp_extensions import OPTED_SETTLEMENT_TOKEN_KEY
    from omnigent.server import acp_session_settings
    from omnigent.server.acp_session_settings import AcpSessionSettings
    from omnigent.stores.conversation_store.sqlalchemy_store import (
        SqlAlchemyConversationStore,
        SqlConversationMetadata,
    )

    store = SqlAlchemyConversationStore(f"sqlite:///{tmp_path / 'single_update.db'}")
    non_opted = store.create_conversation(runner_id=_RUNNER_ID)

    statements: list[str] = []

    def record_sql(
        conn: Any, cursor: Any, statement: str, parameters: Any, context: Any, executemany: bool
    ) -> None:
        sql = statement.strip().upper()
        if sql.startswith(("SELECT", "UPDATE", "INSERT", "DELETE")):
            statements.append(sql)

    sa_event.listen(store._engine, "before_cursor_execute", record_sql)
    try:
        for status in ("running", "idle", "failed"):
            statements.clear()
            store.set_session_live_status(non_opted.id, status)
            assert len(statements) == 1
            assert statements[0].startswith("UPDATE")
            assert not any(stmt.startswith("SELECT") for stmt in statements)
    finally:
        sa_event.remove(store._engine, "before_cursor_execute", record_sql)

    persisted_non_opted = store.get_conversation(non_opted.id)
    assert persisted_non_opted is not None and persisted_non_opted.live_status == "failed"

    # Non-opted session with saved policy state also stays a single UPDATE across
    # None -> running -> idle -> failed while preserving session_state untouched.
    stateful_non_opted = store.create_conversation(runner_id=_RUNNER_ID)
    store.set_session_state(stateful_non_opted.id, {"policy_phase": "draft"})
    sa_event.listen(store._engine, "before_cursor_execute", record_sql)
    try:
        for status in ("running", "idle", "failed"):
            statements.clear()
            store.set_session_live_status(stateful_non_opted.id, status)
            assert len(statements) == 1
            assert statements[0].startswith("UPDATE")
            assert not any(stmt.startswith("SELECT") for stmt in statements)
    finally:
        sa_event.remove(store._engine, "before_cursor_execute", record_sql)

    persisted_stateful = store.get_conversation(stateful_non_opted.id)
    assert persisted_stateful is not None
    assert persisted_stateful.live_status == "failed"
    assert persisted_stateful.session_state == {"policy_phase": "draft"}

    # Opted session with active settlement token clears token atomically on live-status write.
    opted = store.create_conversation(
        runner_id=_RUNNER_ID,
        acp_session_settings=AcpSessionSettings(extensions=("com.example/ext@1",)).to_dict(),
    )
    store.set_session_live_status(opted.id, "running")
    snap: dict[str, Any] = {}
    assert acp_session_settings._settle_opted_live_status_if_owned(
        store, opted.id, _RUNNER_ID, True, snapshot_out=snap
    )
    with store._session("test_check_token_before") as sess:
        raw_before = sess.execute(
            select(SqlConversationMetadata.session_state).where(
                SqlConversationMetadata.id == opted.id
            )
        ).scalar_one()
    assert raw_before is not None and OPTED_SETTLEMENT_TOKEN_KEY in raw_before

    store.set_session_live_status(opted.id, "failed")
    with store._session("test_check_token_after") as sess:
        raw_after = sess.execute(
            select(SqlConversationMetadata.session_state).where(
                SqlConversationMetadata.id == opted.id
            )
        ).scalar_one()
    assert raw_after is not None and OPTED_SETTLEMENT_TOKEN_KEY not in raw_after
    assert store.get_acp_session_settings(opted.id) == {"extensions": ["com.example/ext@1"]}
