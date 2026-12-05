"""
Integration tests for git worktree creation on ``POST /v1/sessions``.

Drives the JSON create path with a `git` block through the full app and
a fake host that auto-replies to the worktree control frames. Verifies
that the request's branch_name + base_branch reach the host's
``host.create_worktree`` frame, and that the created worktree path and
branch are persisted on the session. See designs/SESSION_GIT_WORKTREE.md.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

from omnigent.host.frames import (
    HOST_CAPABILITIES,
    HostCreateWorktreeFrame,
    HostHelloFrame,
    HostLaunchRunnerFrame,
    HostRemoveWorktreeFrame,
    HostStatFrame,
    decode_host_frame,
)
from omnigent.server.auth import RESERVED_USER_LOCAL
from omnigent.server.host_registry import HostConnection
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore
from omnigent.stores.host_store import HostStore
from tests.server.helpers import build_agent_bundle, create_test_agent

pytestmark = pytest.mark.asyncio

_HOST_ID = "2b8753b34a61b09af35a01136d40fadf"
_SOURCE_REPO = "/Users/alice/myrepo"


class _FakeWebSocket:
    """Minimal WebSocket stand-in (the registry only enqueues)."""

    async def send_text(self, data: str) -> None:
        """No-op send — frames flow through the outbound queue.

        :param data: JSON-encoded frame text (ignored).
        """


@dataclass
class _HostCapture:
    """
    Frames a fake host received during one ``POST /v1/sessions`` create.

    :param create: ``host.create_worktree`` frames received.
    :param remove: ``host.remove_worktree`` frames received (a non-empty
        list proves the create-rollback path fired).
    """

    stats: list[HostStatFrame] = field(default_factory=list)
    create: list[HostCreateWorktreeFrame] = field(default_factory=list)
    remove: list[HostRemoveWorktreeFrame] = field(default_factory=list)
    launches: list[HostLaunchRunnerFrame] = field(default_factory=list)


# Factory yielded by the ``register_worktree_host`` fixture:
# register(*, create_status=, create_error=) -> _HostCapture.
RegisterHost = Callable[..., _HostCapture]


@pytest_asyncio.fixture()
async def register_worktree_host(
    app: FastAPI,
    db_uri: str,
) -> AsyncIterator[RegisterHost]:
    """Yield a factory that registers a fake host with a replying drain.

    The drain answers ``host.stat`` (so workspace validation passes) and
    ``host.create_worktree`` (capturing each frame). Every drain started
    during the test is poisoned and awaited at teardown, so no background
    task leaks into the next test's event loop (mirrors the cleanup in
    ``test_host_worktree.py``).

    :param app: App whose ``host_registry`` to register into.
    :param db_uri: DB URI so the ``host_id`` FK target row exists.
    :returns: Async iterator yielding a ``register`` factory. Its
        kwargs: ``create_status`` (``"ok"`` returns a worktree path,
        ``"failed"`` simulates a host git failure such as a bad base
        ref) and ``create_error`` (the failure message). Returns a
        ``_HostCapture`` whose ``.create`` / ``.remove`` lists accumulate
        the create- and remove-worktree frames the host received.
    """
    conns: list[HostConnection] = []

    def _register(
        *,
        create_status: str = "ok",
        create_error: str | None = None,
        workspace: str | None = None,
        capabilities: list[str] | None = None,
    ) -> _HostCapture:
        HostStore(db_uri).upsert_on_connect(_HOST_ID, "wt-host", RESERVED_USER_LOCAL)
        conn = app.state.host_registry.register(
            host_id=_HOST_ID,
            ws=_FakeWebSocket(),  # type: ignore[arg-type] — duck-typed
            hello=HostHelloFrame(
                version="0.1.0-test",
                frame_protocol_version=1,
                name="wt-host",
                capabilities=HOST_CAPABILITIES if capabilities is None else capabilities,
            ),
            owner=RESERVED_USER_LOCAL,
        )
        cap = _HostCapture()

        async def _drain() -> None:
            """Answer stat + create/remove-worktree frames; capture them."""
            while True:
                frame_text = await conn.outbound_queue.get()
                if frame_text is None:
                    return
                frame = decode_host_frame(frame_text.data)
                if isinstance(frame, HostStatFrame):
                    cap.stats.append(frame)
                    fut = conn.pending_stats.pop(frame.request_id, None)
                    if fut is not None and not fut.done():
                        fut.set_result(
                            {
                                "status": "ok",
                                "exists": True,
                                "type": "directory",
                                "canonical_path": frame.path,
                                "error": None,
                            }
                        )
                elif isinstance(frame, HostCreateWorktreeFrame):
                    cap.create.append(frame)
                    fut = conn.pending_create_worktrees.pop(frame.request_id, None)
                    if fut is not None and not fut.done():
                        if create_status == "ok":
                            dirname = frame.branch_name.replace("/", "-")
                            fut.set_result(
                                {
                                    "status": "ok",
                                    "worktree_path": f"{_SOURCE_REPO}-worktrees/{dirname}",
                                    "workspace": workspace,
                                    "branch": frame.branch_name,
                                    "error": None,
                                }
                            )
                        else:
                            fut.set_result(
                                {
                                    "status": "failed",
                                    "worktree_path": None,
                                    "branch": None,
                                    "error": create_error,
                                }
                            )
                elif isinstance(frame, HostRemoveWorktreeFrame):
                    cap.remove.append(frame)
                    fut = conn.pending_remove_worktrees.pop(frame.request_id, None)
                    if fut is not None and not fut.done():
                        fut.set_result({"status": "ok", "error": None})
                elif isinstance(frame, HostLaunchRunnerFrame):
                    cap.launches.append(frame)
                    fut = conn.pending_launches.pop(frame.request_id, None)
                    if fut is not None and not fut.done():
                        fut.set_result({"status": "launched", "error": None})

        conn._drain_task_for_test = asyncio.create_task(_drain())  # type: ignore[attr-defined]
        conns.append(conn)
        return cap

    yield _register

    # Poison each queue so the drain returns, then await/cancel it.
    for conn in conns:
        conn.outbound_queue.put_nowait(None)
        task = conn._drain_task_for_test  # type: ignore[attr-defined]
        with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError, Exception):
            await asyncio.wait_for(asyncio.shield(task), timeout=1.0)
        if not task.done():
            task.cancel()


async def _create_git_session(
    client: httpx.AsyncClient,
    agent_id: str,
    git: dict[str, Any],
    *,
    bundled: bool = False,
) -> httpx.Response:
    """POST a JSON or bundled session-create with a ``git`` block.

    :param client: The test HTTP client.
    :param agent_id: Agent to bind.
    :param git: The ``git`` block, e.g.
        ``{"branch_name": "feature/x", "base_branch": "main"}``.
    :returns: The raw create response.
    """
    metadata = {"host_id": _HOST_ID, "workspace": _SOURCE_REPO, "git": git}
    if bundled:
        response = await client.post(
            "/v1/sessions",
            data={"metadata": json.dumps(metadata)},
            files={
                "bundle": (
                    "agent.tar.gz",
                    build_agent_bundle("worktree-worker"),
                    "application/gzip",
                )
            },
        )
        assert response.status_code == 201, response.text
        return response
    return await client.post("/v1/sessions", json={"agent_id": agent_id, **metadata})


async def test_create_passes_branch_and_base_branch_to_host(
    register_worktree_host: RegisterHost,
    client: httpx.AsyncClient,
) -> None:
    """The request's branch_name + base_branch reach host.create_worktree,
    and the resulting worktree path + branch are persisted on the session.

    Proves the server route threads ``git.base_branch`` through
    ``_create_session_worktree`` → ``create_worktree_on_host`` → the
    frame. If base_branch were dropped on the route, the captured
    frame's base_branch would be ``None`` and this fails.
    """
    cap = register_worktree_host()
    agent = await create_test_agent(client, name="wt-create-agent")

    resp = await _create_git_session(
        client, agent["id"], {"branch_name": "feature/login", "base_branch": "main"}
    )
    assert resp.status_code == 201, resp.text

    # The host received exactly one create-worktree frame carrying both
    # the new branch and the requested base ref.
    assert len(cap.create) == 1, f"expected one create_worktree frame, got {len(cap.create)}"
    frame = cap.create[0]
    assert frame.repo_path == _SOURCE_REPO
    assert frame.branch_name == "feature/login"
    assert frame.base_branch == "main"

    # The returned worktree path becomes the session workspace, and the
    # branch is persisted (drives sidebar display + delete cleanup).
    body = resp.json()
    assert body["git_branch"] == "feature/login"
    assert body["workspace"] == f"{_SOURCE_REPO}-worktrees/feature-login"


async def test_bundled_create_persists_server_created_worktree(
    register_worktree_host: RegisterHost,
    client: httpx.AsyncClient,
    db_uri: str,
) -> None:
    cap = register_worktree_host()
    response = await client.post(
        "/v1/sessions",
        data={
            "metadata": json.dumps(
                {
                    "host_id": _HOST_ID,
                    "workspace": _SOURCE_REPO,
                    "git": {"branch_name": "feature/bundled", "base_branch": "main"},
                }
            )
        },
        files={
            "bundle": (
                "agent.tar.gz",
                build_agent_bundle("bundled-worktree-agent"),
                "application/gzip",
            )
        },
    )

    assert response.status_code == 201, response.text
    assert len(cap.create) == 1
    assert cap.create[0].branch_name == "feature/bundled"
    session = SqlAlchemyConversationStore(db_uri).get_conversation(response.json()["session_id"])
    assert session is not None
    assert session.workspace == f"{_SOURCE_REPO}-worktrees/feature-bundled"
    assert session.git_branch == "feature/bundled"


async def test_create_without_base_branch_sends_none(
    register_worktree_host: RegisterHost,
    client: httpx.AsyncClient,
) -> None:
    """Omitting base_branch sends ``None`` to the host (branch from HEAD).

    Pairs with the test above to pin both directions: a provided base
    threads through, an omitted one stays ``None`` so the host branches
    from the source repo's current HEAD.
    """
    cap = register_worktree_host()
    agent = await create_test_agent(client, name="wt-create-agent-2")

    resp = await _create_git_session(client, agent["id"], {"branch_name": "wip"})
    assert resp.status_code == 201, resp.text

    assert len(cap.create) == 1
    assert cap.create[0].branch_name == "wip"
    assert cap.create[0].base_branch is None


async def test_create_with_invalid_base_branch_fails_400(
    register_worktree_host: RegisterHost,
    client: httpx.AsyncClient,
) -> None:
    """An invalid base branch fails the create with 400 INVALID_INPUT.

    The host rejects the bad base ref (``host.create_worktree`` →
    ``status: failed``); the server maps that to INVALID_INPUT (400),
    NOT 500 — it's user-correctable input — and surfaces the host's
    reason. Worktree creation fails before ``create_conversation``, so
    no session row is created (the response carries no session id).
    """
    register_worktree_host(
        create_status="failed",
        create_error="base branch does not exist: nope-not-a-branch",
    )
    agent = await create_test_agent(client, name="wt-bad-base-agent")

    resp = await _create_git_session(
        client,
        agent["id"],
        {"branch_name": "feature/x", "base_branch": "nope-not-a-branch"},
    )

    # 400 (not 500): a bad base ref is user input, not a server fault.
    assert resp.status_code == 400, resp.text
    body = resp.json()
    assert body["error"]["code"] == "invalid_input"
    # The host's reason is surfaced verbatim so the UI can show it.
    assert "base branch does not exist" in body["error"]["message"]


@pytest.mark.parametrize("select_registry", [False, True])
async def test_create_with_existing_worktree_persists_without_creating(
    register_worktree_host: RegisterHost,
    client: httpx.AsyncClient,
    app: FastAPI,
    select_registry: bool,
) -> None:
    """Starting in an existing worktree persists its branch, creates nothing.

    ``git.existing_worktree`` binds the session straight to a
    pre-existing worktree directory: no create-worktree frame is sent
    to the host, and ``branch_name`` is persisted as ``git_branch`` so
    the sidebar shows it and the opt-in delete flow can offer to remove it.
    """
    cap = register_worktree_host()
    agent = await create_test_agent(client, name="wt-existing-agent")
    if select_registry:
        from omnigent.server.mcp_registry import McpRegistry, McpRegistryConfig, McpService

        app.state.mcp_registry = McpRegistry(
            McpRegistryConfig(
                services=[
                    McpService(
                        id="tracker",
                        title="Tracker",
                        url="https://example.test/mcp",
                        auth="none",
                        tools=["read_ticket"],
                    )
                ]
            ),
            None,
        )

    resp = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent["id"],
            "host_id": _HOST_ID,
            "workspace": _SOURCE_REPO,
            "git": {"branch_name": "feature/existing", "existing_worktree": True},
            **({"mcp_registry_services": ["tracker"]} if select_registry else {}),
        },
    )
    assert resp.status_code == 201, resp.text

    # No worktree was created — the host received no create frame.
    assert len(cap.create) == 0, f"expected no create_worktree frame, got {len(cap.create)}"

    # The existing worktree's branch is persisted; the workspace is the
    # supplied directory verbatim (no worktree-path rewrite).
    body = resp.json()
    assert body["agent_id"] == agent["id"]
    assert body["git_branch"] == "feature/existing"
    assert body["workspace"] == _SOURCE_REPO
    if select_registry:
        assert body["labels"]["omnigent.mcp_service.tracker"] == "1"
        selected = await client.get(f"/v1/sessions/{body['id']}/agent")
        assert selected.status_code == 200, selected.text
        assert selected.json()["mcp_servers"][0]["name"] == "tracker"
        assert selected.json()["mcp_servers"][0]["url"] is None


async def test_create_with_invalid_existing_worktree_branch_fails_400(
    register_worktree_host: RegisterHost,
    client: httpx.AsyncClient,
) -> None:
    """An invalid bind-mode ``branch_name`` fails the create with 400.

    The host never runs git for this path, so the server is the only
    gate on the name; a malformed branch is user-correctable input and
    maps to INVALID_INPUT (400), not 500.
    """
    register_worktree_host()
    agent = await create_test_agent(client, name="wt-existing-bad-agent")

    resp = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent["id"],
            "host_id": _HOST_ID,
            "workspace": _SOURCE_REPO,
            "git": {"branch_name": "bad..branch", "existing_worktree": True},
        },
    )

    assert resp.status_code == 400, resp.text
    body = resp.json()
    assert body["error"]["code"] == "invalid_input"
    # The failed create returned an error, not a session.
    assert "id" not in body


@pytest.mark.parametrize("bundled", [False, True])
async def test_create_failure_never_removes_existing_worktree(
    register_worktree_host: RegisterHost,
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    bundled: bool,
) -> None:
    """A create_conversation failure must NOT destroy the user's worktree.

    Regression: the ``existing_worktree`` bind path sets ``git_branch``
    for a *pre-existing* worktree without Omnigent creating one. The
    create-rollback (``git worktree remove --force`` + ``git branch -D``)
    is gated on Omnigent having created a worktree, NOT on ``git_branch``
    being set — otherwise a persistence failure would force-remove the
    user's own worktree and delete their branch. Assert no remove frame
    is sent when ``create_conversation`` raises on this path.
    """
    from omnigent.stores.conversation_store.sqlalchemy_store import (
        SqlAlchemyConversationStore,
    )

    cap = register_worktree_host()
    agent = await create_test_agent(client, name="wt-no-destroy-agent")

    # Force the persistence step to fail after the bind path has already
    # set git_branch — the exact window the rollback guards. Patch the class
    # method (the store is a thin, stateless db_uri wrapper, and the route
    # uses its own instance) so the failure hits regardless of which
    # instance the router closed over.
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("simulated create_conversation failure")

    monkeypatch.setattr(
        SqlAlchemyConversationStore,
        "create_conversation",
        _boom,
    )

    # The in-process ASGI transport re-raises unhandled server errors, so
    # the simulated failure surfaces here rather than as a 500 response.
    # Either way the create failed; what matters is the side effect below.
    with pytest.raises(RuntimeError, match="simulated create_conversation failure"):
        await _create_git_session(
            client,
            agent["id"],
            {"branch_name": "feature/existing", "existing_worktree": True},
            bundled=bundled,
        )

    # Critically, the user's worktree is left untouched: the create-rollback
    # did NOT fire, so no remove_worktree frame reached the host.
    assert cap.remove == [], (
        f"create-rollback force-removed the user's existing worktree: {cap.remove}"
    )


@pytest.mark.parametrize(
    "bundled,failure_stage", [(False, "persistence"), (True, "persistence"), (True, "profile")]
)
async def test_create_failure_rolls_back_omnigent_created_worktree(
    register_worktree_host: RegisterHost,
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    bundled: bool,
    failure_stage: str,
) -> None:
    """A create_conversation failure DOES clean up an Omnigent-made worktree.

    The counterpart to the data-loss guard: when Omnigent creates the
    worktree (the ``git`` path) and persistence then fails, the orphan
    worktree it just made must be force-removed. Proves the narrowed
    rollback guard (gated on Omnigent having created a worktree) still
    fires for the case it is meant to clean up.
    """
    from omnigent.stores.conversation_store.sqlalchemy_store import (
        SqlAlchemyConversationStore,
    )

    cap = register_worktree_host()
    agent = await create_test_agent(client, name="wt-rollback-agent")

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("simulated create_conversation failure")

    if failure_stage == "profile":
        from unittest.mock import AsyncMock

        from omnigent.server.routes.sessions import routes_core

        monkeypatch.setattr(routes_core, "record_profile", AsyncMock(side_effect=_boom))
    else:
        monkeypatch.setattr(SqlAlchemyConversationStore, "create_conversation", _boom)

    with pytest.raises(RuntimeError, match="simulated create_conversation failure"):
        await _create_git_session(
            client, agent["id"], {"branch_name": "feature/orphan"}, bundled=bundled
        )

    # Omnigent created the worktree, so the rollback force-removed it: one
    # remove frame for the worktree it just made, deleting the branch too.
    assert len(cap.create) == 1, cap.create
    assert len(cap.remove) == 1, f"expected a create-rollback remove frame, got {cap.remove}"
    assert cap.remove[0].branch == "feature/orphan"
    assert cap.remove[0].delete_branch is True


@pytest.mark.parametrize("bundled", [False, True])
async def test_create_failure_rollback_preserves_existing_branch(
    register_worktree_host: RegisterHost,
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    bundled: bool,
) -> None:
    """Create-rollback of an ``existing_branch`` recreate keeps the branch.

    The deleted-worktree recreate path checks out a branch that predates
    the request (it may carry unpushed commits). When persistence fails
    after the worktree was recreated, rollback still removes the
    directory but must NOT ``git branch -D`` the user's branch.
    """
    from omnigent.stores.conversation_store.sqlalchemy_store import (
        SqlAlchemyConversationStore,
    )

    cap = register_worktree_host()
    agent = await create_test_agent(client, name="wt-existing-branch-rollback-agent")

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("simulated create_conversation failure")

    monkeypatch.setattr(
        SqlAlchemyConversationStore,
        "create_conversation",
        _boom,
    )

    with pytest.raises(RuntimeError, match="simulated create_conversation failure"):
        await _create_git_session(
            client,
            agent["id"],
            {"branch_name": "feature/kept", "existing_branch": True},
            bundled=bundled,
        )

    assert len(cap.create) == 1, cap.create
    assert cap.create[0].existing_branch is True
    assert len(cap.remove) == 1, f"expected a create-rollback remove frame, got {cap.remove}"
    assert cap.remove[0].branch == "feature/kept"
    assert cap.remove[0].delete_branch is False, (
        "rollback of an existing-branch recreate must preserve the user's "
        "pre-existing branch (unpushed commits would be lost)"
    )


async def test_create_preserves_selected_subdirectory(
    register_worktree_host: RegisterHost,
    client: httpx.AsyncClient,
) -> None:
    """Persist the relocated subdirectory returned by the host as the session workspace."""
    workspace = f"{_SOURCE_REPO}-worktrees/worktree-1234abcd/packages/app"
    cap = register_worktree_host(workspace=workspace)
    agent = await create_test_agent(client, name="subdirectory-agent")
    response = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent["id"],
            "host_id": _HOST_ID,
            "workspace": f"{_SOURCE_REPO}/packages/app",
            "git": {"branch_name": "worktree-1234abcd"},
        },
    )
    assert response.status_code == 201, response.text
    assert cap.create[0].repo_path == f"{_SOURCE_REPO}/packages/app"
    assert response.json()["workspace"] == workspace
    detail = await client.get(f"/v1/sessions/{response.json()['id']}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["workspace"] == workspace
    from omnigent.server.routes._host_worktree import (
        WORKTREE_ROOT_LABEL_KEY,
        worktree_root_fingerprint,
    )

    assert detail.json()["labels"][WORKTREE_ROOT_LABEL_KEY] == worktree_root_fingerprint(
        f"{_SOURCE_REPO}-worktrees/worktree-1234abcd"
    )


@pytest.mark.parametrize(
    "label_key",
    ["omnigent.git.worktree_root_sha256", "omnigent.scheduled_task_worktree_source_sha256"],
)
async def test_create_rejects_forged_worktree_identity(
    client: httpx.AsyncClient,
    label_key: str,
) -> None:
    """Clients cannot redirect the server-owned cleanup identity."""

    agent = await create_test_agent(client, name="forged-root-agent")
    response = await client.post(
        "/v1/sessions",
        json={"agent_id": agent["id"], "labels": {label_key: "forged"}},
    )
    assert response.status_code == 400, response.text


async def test_registry_create_persists_overrides_and_worktree_atomically(
    register_worktree_host, client, app, monkeypatch
):
    from omnigent.server.mcp_registry import McpRegistry, McpRegistryConfig, McpService
    from omnigent.server.routes._host_worktree import (
        WORKTREE_ROOT_LABEL_KEY,
        worktree_root_fingerprint,
    )
    from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore

    app.state.mcp_registry = McpRegistry(
        McpRegistryConfig(
            services=[
                McpService(
                    id="tracker",
                    title="Tracker",
                    url="https://example.test/mcp",
                    auth="none",
                    tools=["read_ticket"],
                )
            ]
        ),
        None,
    )
    cap = register_worktree_host()
    agent = await create_test_agent(client, name="registry-worktree-atomic")
    persisted = []
    original_create = SqlAlchemyConversationStore.create_conversation

    def capture(self, **kwargs):
        result = original_create(self, **kwargs)
        persisted.append((kwargs, self.get_conversation(result.id)))
        return result

    monkeypatch.setattr(SqlAlchemyConversationStore, "create_conversation", capture)
    overrides = {
        "cost_control_mode_override": "off",
        "subagent_routing_override": "off",
        "harness_override": "openai-agents",
    }
    response = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent["id"],
            "host_id": _HOST_ID,
            "workspace": _SOURCE_REPO,
            "git": {"branch_name": "feature/registry"},
            "mcp_registry_services": ["tracker"],
            **overrides,
        },
    )
    assert response.status_code == 201, response.text
    assert len(cap.create) == len(persisted) == 1
    assert not cap.remove
    initial, stored = persisted[0]
    assert stored.id == response.json()["id"]
    workspace = f"{_SOURCE_REPO}-worktrees/feature-registry"
    for key, value in {
        "agent_id": agent["id"],
        "host_id": _HOST_ID,
        "workspace": workspace,
        "git_branch": "feature/registry",
        **overrides,
    }.items():
        assert initial[key] == value
        assert getattr(stored, key) == value
    assert initial["labels"] == stored.labels
    assert stored.labels["omnigent.mcp_service.tracker"] == "1"
    assert stored.labels[WORKTREE_ROOT_LABEL_KEY] == worktree_root_fingerprint(workspace)


@pytest.mark.parametrize("bundled", [False, True])
async def test_create_session_threads_creation_env_to_host(
    register_worktree_host: RegisterHost,
    client: httpx.AsyncClient,
    bundled: bool,
) -> None:
    """POST /v1/sessions (JSON and multipart) threads allowlisted git.creation_env to the host."""
    cap = register_worktree_host()
    agent = await create_test_agent(client, name="wt-creation-env-agent")
    response = await _create_git_session(
        client,
        agent["id"],
        {"branch_name": "feature/husky", "creation_env": {"HUSKY": "0"}},
        bundled=bundled,
    )
    assert response.status_code == 201, response.text
    assert len(cap.create) == 1
    assert cap.create[0].creation_env == {"HUSKY": "0"}


@pytest.mark.parametrize(
    ("bad_git", "must_not_echo"),
    [
        (
            {
                "branch_name": "feature/bad",
                "creation_env": {"AWS_SECRET_ACCESS_KEY": "SUPER_SECRET_DO_NOT_ECHO"},
            },
            "SUPER_SECRET_DO_NOT_ECHO",
        ),
        (
            {"branch_name": "feature/bad", "creation_env": {"husky": "0"}},
            None,
        ),
        (
            {"branch_name": "feature/bad", "creation_env": {"HUSKY": "SECRET_VAL"}},
            "SECRET_VAL",
        ),
        (
            {"branch_name": "feature/bad", "creation_env": {"HUSKY": "x" * 10000}},
            "x" * 100,
        ),
        (
            {
                "branch_name": "feature/bad",
                "existing_worktree": True,
                "creation_env": {"AWS_SECRET_ACCESS_KEY": "SUPER_SECRET_DO_NOT_ECHO"},
            },
            "SUPER_SECRET_DO_NOT_ECHO",
        ),
        (
            {
                "branch_name": "feature/bad",
                "existing_worktree": True,
                "creation_env": {},
            },
            None,
        ),
    ],
    ids=[
        "disallowed-key-secret",
        "case-variant-key",
        "disallowed-value-secret",
        "oversized-value",
        "existing-worktree-secret",
        "existing-worktree-empty",
    ],
)
async def test_create_session_rejects_invalid_creation_env_json_and_multipart(
    register_worktree_host: RegisterHost,
    client: httpx.AsyncClient,
    bad_git: dict[str, Any],
    must_not_echo: str | None,
) -> None:
    """Disallowed creation_env returns 400 invalid_input without echoing rejected values."""
    cap = register_worktree_host()
    agent = await create_test_agent(client, name="wt-bad-env-agent")

    json_resp = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent["id"],
            "host_id": _HOST_ID,
            "workspace": _SOURCE_REPO,
            "git": bad_git,
        },
    )
    assert json_resp.status_code == 400, json_resp.text
    assert json_resp.json()["error"]["code"] == "invalid_input"
    if must_not_echo is not None:
        assert must_not_echo not in json_resp.text

    multipart_resp = await client.post(
        "/v1/sessions",
        data={
            "metadata": json.dumps(
                {"host_id": _HOST_ID, "workspace": _SOURCE_REPO, "git": bad_git}
            )
        },
        files={
            "bundle": (
                "agent.tar.gz",
                build_agent_bundle("wt-bad-env-worker"),
                "application/gzip",
            )
        },
    )
    assert multipart_resp.status_code == 400, multipart_resp.text
    assert multipart_resp.json()["error"]["code"] == "invalid_input"
    if must_not_echo is not None:
        assert must_not_echo not in multipart_resp.text
    assert cap.create == []


@pytest.mark.parametrize(
    "bad_env",
    [{"HUSKY": 0}, {"HUSKY": True}],
    ids=["int-value", "bool-value"],
)
async def test_create_session_rejects_non_string_creation_env_types(
    register_worktree_host: RegisterHost,
    client: httpx.AsyncClient,
    bad_env: dict[str, Any],
) -> None:
    """Non-string creation_env values fail schema validation (422 JSON / 400 multipart)."""
    cap = register_worktree_host()
    agent = await create_test_agent(client, name="wt-non-str-env-agent")
    bad_git = {"branch_name": "feature/bad-type", "creation_env": bad_env}

    json_resp = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent["id"],
            "host_id": _HOST_ID,
            "workspace": _SOURCE_REPO,
            "git": bad_git,
        },
    )
    assert json_resp.status_code == 422, json_resp.text

    multipart_resp = await client.post(
        "/v1/sessions",
        data={
            "metadata": json.dumps(
                {"host_id": _HOST_ID, "workspace": _SOURCE_REPO, "git": bad_git}
            )
        },
        files={
            "bundle": (
                "agent.tar.gz",
                build_agent_bundle("wt-non-str-env-worker"),
                "application/gzip",
            )
        },
    )
    assert multipart_resp.status_code == 400, multipart_resp.text
    assert multipart_resp.json()["error"]["code"] == "invalid_input"
    assert cap.create == []


async def test_create_session_rejects_creation_env_on_host_without_capability(
    register_worktree_host: RegisterHost,
    client: httpx.AsyncClient,
    db_uri: str,
) -> None:
    """Older host without creation_env capability returns 409 conflict and persists no session."""
    from omnigent.host.frames import CAP_WORKTREE_CREATION_ENV

    older_caps = [c for c in HOST_CAPABILITIES if c != CAP_WORKTREE_CREATION_ENV]
    cap = register_worktree_host(capabilities=older_caps)
    agent = await create_test_agent(client, name="wt-old-host-agent")
    store = SqlAlchemyConversationStore(db_uri)
    before_ids = {conv.id for conv in store.list_conversations(agent_id=agent["id"]).data}

    response = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent["id"],
            "host_id": _HOST_ID,
            "workspace": _SOURCE_REPO,
            "git": {"branch_name": "feature/husky", "creation_env": {"HUSKY": "0"}},
        },
    )
    assert response.status_code == 409, response.text
    body = response.json()
    assert body["error"]["code"] == "conflict"
    assert CAP_WORKTREE_CREATION_ENV in body["error"]["message"]
    assert cap.stats == []
    assert cap.create == []
    after_ids = {conv.id for conv in store.list_conversations(agent_id=agent["id"]).data}
    assert after_ids == before_ids

    # Multipart create also fails with 409 before sending host.stat or create_worktree.
    multipart_resp = await client.post(
        "/v1/sessions",
        data={
            "metadata": json.dumps(
                {
                    "host_id": _HOST_ID,
                    "workspace": _SOURCE_REPO,
                    "git": {"branch_name": "feature/husky-mp", "creation_env": {"HUSKY": "0"}},
                }
            )
        },
        files={
            "bundle": (
                "agent.tar.gz",
                build_agent_bundle("wt-old-host-mp-worker"),
                "application/gzip",
            )
        },
    )
    assert multipart_resp.status_code == 409, multipart_resp.text
    assert multipart_resp.json()["error"]["code"] == "conflict"
    assert cap.stats == []
    assert cap.create == []

    # Empty creation_env={} is treated as unset and still succeeds on older hosts.
    empty_resp = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent["id"],
            "host_id": _HOST_ID,
            "workspace": _SOURCE_REPO,
            "git": {"branch_name": "feature/empty-env", "creation_env": {}},
        },
    )
    assert empty_resp.status_code == 201, empty_resp.text
    assert len(cap.create) == 1
    assert cap.create[0].creation_env is None


@pytest.mark.parametrize(
    "bad_git",
    [
        {
            "branch_name": "feature/bad-dict",
            "creation_env": {"HUSKY": {"nested": "synthetic-redaction-marker"}},
        },
        {
            "branch_name": "feature/bad-list",
            "creation_env": {"HUSKY": ["synthetic-redaction-marker"]},
        },
        {
            "branch_name": "feature/bad-combo",
            "existing_worktree": True,
            "base_branch": "main",
            "creation_env": {"AWS_SECRET_ACCESS_KEY": "synthetic-redaction-marker"},
        },
    ],
    ids=["nested-dict", "list-value", "contradictory-existing-worktree-base-branch"],
)
async def test_create_session_redacts_creation_env_in_schema_validation_errors(
    register_worktree_host: RegisterHost,
    client: httpx.AsyncClient,
    bad_git: dict[str, Any],
) -> None:
    """Schema validation errors never echo creation_env values on JSON (422) or multipart (400)."""
    cap = register_worktree_host()
    agent = await create_test_agent(client, name="wt-redact-agent")

    json_resp = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent["id"],
            "host_id": _HOST_ID,
            "workspace": _SOURCE_REPO,
            "git": bad_git,
        },
    )
    assert json_resp.status_code == 422, json_resp.text
    assert "synthetic-redaction-marker" not in json_resp.text

    multipart_resp = await client.post(
        "/v1/sessions",
        data={
            "metadata": json.dumps(
                {"host_id": _HOST_ID, "workspace": _SOURCE_REPO, "git": bad_git}
            )
        },
        files={
            "bundle": (
                "agent.tar.gz",
                build_agent_bundle("wt-redact-mp-worker"),
                "application/gzip",
            )
        },
    )
    assert multipart_resp.status_code == 400, multipart_resp.text
    assert multipart_resp.json()["error"]["code"] == "invalid_input"
    assert "synthetic-redaction-marker" not in multipart_resp.text
    assert cap.stats == []
    assert cap.create == []


async def test_create_session_redacts_truncated_multipart_metadata_json(
    register_worktree_host: RegisterHost,
    client: httpx.AsyncClient,
) -> None:
    """Truncated multipart JSON never echoes raw input even with unicode-escaped keys."""
    cap = register_worktree_host()
    resp = await client.post(
        "/v1/sessions",
        data={"metadata": '{"git":{"creatio\\u006e_env":"MARKER!"},'},
        files={
            "bundle": (
                "agent.tar.gz",
                build_agent_bundle("wt-truncated-mp-worker"),
                "application/gzip",
            )
        },
    )
    assert resp.status_code == 400, resp.text
    assert resp.json()["error"]["code"] == "invalid_input"
    assert "MARKER!" not in resp.text
    assert cap.stats == []
    assert cap.create == []


async def test_create_session_rejects_creation_env_when_host_downgrades_during_spec_load(
    register_worktree_host: RegisterHost,
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the host reconnects to an older daemon during agent_cache.load, no host.stat is sent."""
    import threading

    from omnigent.host.frames import CAP_WORKTREE_CREATION_ENV
    from omnigent.runtime.agent_cache import AgentCache
    from omnigent.server.routes import _host_worktree, _workspace_validation

    register_worktree_host(capabilities=HOST_CAPABILITIES)
    agent = await create_test_agent(client, name="wt-downgrade-race-agent")
    older_caps = [c for c in HOST_CAPABILITIES if c != CAP_WORKTREE_CREATION_ENV]
    old_cap_box: list[_HostCapture] = []
    precheck_done = False
    validate_workspace_called = False
    loop = asyncio.get_running_loop()
    original_precheck = _host_worktree.validate_worktree_request_for_host
    original_load = AgentCache.load
    original_validate_workspace = _workspace_validation.validate_workspace

    def _track_precheck(*args: Any, **kwargs: Any) -> Any:
        nonlocal precheck_done
        result = original_precheck(*args, **kwargs)
        precheck_done = True
        return result

    def _swap_to_older_host_during_workspace_load(
        self: AgentCache, *args: Any, **kwargs: Any
    ) -> Any:
        if precheck_done and not old_cap_box:
            swapped = threading.Event()

            def _register_older() -> None:
                old_cap_box.append(register_worktree_host(capabilities=older_caps))
                swapped.set()

            loop.call_soon_threadsafe(_register_older)
            assert swapped.wait(timeout=5.0)
        return original_load(self, *args, **kwargs)

    async def _track_validate_workspace(*args: Any, **kwargs: Any) -> str:
        nonlocal validate_workspace_called
        validate_workspace_called = True
        return await original_validate_workspace(*args, **kwargs)

    monkeypatch.setattr(_host_worktree, "validate_worktree_request_for_host", _track_precheck)
    monkeypatch.setattr(AgentCache, "load", _swap_to_older_host_during_workspace_load)
    monkeypatch.setattr(_workspace_validation, "validate_workspace", _track_validate_workspace)

    resp = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent["id"],
            "host_id": _HOST_ID,
            "workspace": _SOURCE_REPO,
            "git": {"branch_name": "feature/downgrade-race", "creation_env": {"HUSKY": "0"}},
        },
    )
    assert resp.status_code == 409, resp.text
    assert resp.json()["error"]["code"] == "conflict"
    assert CAP_WORKTREE_CREATION_ENV in resp.json()["error"]["message"]
    assert precheck_done
    assert validate_workspace_called
    assert len(old_cap_box) == 1
    assert old_cap_box[0].stats == []
    assert old_cap_box[0].create == []


async def test_create_session_real_host_handler_with_failing_post_checkout_hook(
    app: FastAPI,
    client: httpx.AsyncClient,
    db_uri: str,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full server -> tunnel frame -> HostProcess._handle_create_worktree -> real git hook."""
    import os

    monkeypatch.delenv("HUSKY", raising=False)
    import stat
    import subprocess
    from pathlib import Path

    from omnigent.host.connect import HostProcess
    from omnigent.host.frames import encode_host_frame
    from omnigent.host.identity import HostIdentity

    repo = Path(tmp_path) / "real-repo"
    repo.mkdir()
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, env=git_env, check=True)
    (repo / "README.md").write_text("hello\n")
    subprocess.run(["git", "add", "README.md"], cwd=repo, env=git_env, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, env=git_env, check=True)

    hooks_dir = Path(tmp_path) / "hooks"
    hooks_dir.mkdir()
    hook = hooks_dir / "post-checkout"
    hook.write_text(
        '#!/bin/sh\nif [ "$HUSKY" != "0" ]; then echo "hook blocked" >&2; exit 1; fi\n'
    )
    hook.chmod(hook.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    subprocess.run(
        ["git", "config", "core.hooksPath", str(hooks_dir)],
        cwd=repo,
        env=git_env,
        check=True,
    )

    real_host = HostProcess(
        identity=HostIdentity(host_id=_HOST_ID, name="real-wt-host"),
        server_url="http://localhost:8000",
    )
    HostStore(db_uri).upsert_on_connect(_HOST_ID, "real-wt-host", RESERVED_USER_LOCAL)
    conn = app.state.host_registry.register(
        host_id=_HOST_ID,
        ws=_FakeWebSocket(),  # type: ignore[arg-type] — duck-typed
        hello=HostHelloFrame(
            version="0.1.0-test",
            frame_protocol_version=1,
            name="real-wt-host",
            capabilities=HOST_CAPABILITIES,
        ),
        owner=RESERVED_USER_LOCAL,
    )

    async def _real_drain() -> None:
        while True:
            frame_text = await conn.outbound_queue.get()
            if frame_text is None:
                return
            frame = decode_host_frame(frame_text.data)
            if isinstance(frame, HostStatFrame):
                fut = conn.pending_stats.pop(frame.request_id, None)
                if fut is not None and not fut.done():
                    fut.set_result(
                        {
                            "status": "ok",
                            "exists": True,
                            "type": "directory",
                            "canonical_path": str(Path(frame.path).resolve()),
                            "error": None,
                        }
                    )
            elif isinstance(frame, HostCreateWorktreeFrame):
                res_frame = await real_host._handle_create_worktree(frame)
                wire_payload = json.loads(encode_host_frame(res_frame))
                fut = conn.pending_create_worktrees.pop(frame.request_id, None)
                if fut is not None and not fut.done():
                    fut.set_result(wire_payload)

    drain_task = asyncio.create_task(_real_drain())
    try:
        agent = await create_test_agent(client, name="wt-real-handler-agent")

        # Without creation_env: failing post-checkout hook aborts worktree creation.
        fail_resp = await client.post(
            "/v1/sessions",
            json={
                "agent_id": agent["id"],
                "host_id": _HOST_ID,
                "workspace": str(repo),
                "git": {"branch_name": "feature/real-hook-fail"},
            },
        )
        assert fail_resp.status_code == 400, fail_resp.text
        assert fail_resp.json()["error"]["code"] == "invalid_input"
        assert "hook blocked" in fail_resp.json()["error"]["message"]

        # With creation_env={"HUSKY": "0"}: hook sees HUSKY=0 and worktree succeeds.
        ok_resp = await client.post(
            "/v1/sessions",
            json={
                "agent_id": agent["id"],
                "host_id": _HOST_ID,
                "workspace": str(repo),
                "git": {
                    "branch_name": "feature/real-hook-ok",
                    "creation_env": {"HUSKY": "0"},
                },
            },
        )
        assert ok_resp.status_code == 201, ok_resp.text
        created_ws = Path(ok_resp.json()["workspace"])
        assert created_ws.is_dir()
        assert (created_ws / "README.md").read_text() == "hello\n"
    finally:
        await conn.outbound_queue.put(None)
        with contextlib.suppress(asyncio.CancelledError):
            await drain_task
        app.state.host_registry.deregister(_HOST_ID, conn=conn)
