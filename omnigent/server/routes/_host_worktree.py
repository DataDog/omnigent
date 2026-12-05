"""
Server-side proxies for the host git-worktree tunnel frames.

Like ``_workspace_validation._ask_host_stat``: enqueue a
``host.create_worktree`` / ``host.remove_worktree`` frame, register a
future on the host connection, and await the result with a timeout. The
host (not the server) runs git. See designs/SESSION_GIT_WORKTREE.md.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

from pydantic import ValidationError

from omnigent.host.frames import (
    CAP_WORKTREE_CREATE_BUDGET,
    CAP_WORKTREE_CREATION_ENV,
    HostCreateWorktreeFrame,
    HostListWorktreesFrame,
    HostRemoveWorktreeFrame,
    encode_host_frame,
)
from omnigent.host.git_worktree import (
    WORKTREE_CREATE_BUDGET_S,
    WorktreeError,
    validate_creation_env,
)
from omnigent.server.host_registry import HostConnection, HostRegistry

_logger = logging.getLogger(__name__)

# Above the host's own git timeout (120 s) so the host's specific error
# surfaces instead of a generic server-side timeout.
_WORKTREE_TIMEOUT_S: float = 150.0

# A successful create ends within the host's budget plus at most one trailing
# metadata command; outwait that rather than strand a late success.
_WORKTREE_CREATE_TIMEOUT_S: float = WORKTREE_CREATE_BUDGET_S + _WORKTREE_TIMEOUT_S


WORKTREE_ROOT_LABEL_KEY = "omnigent.git.worktree_root_sha256"
_REDACTED_CREATION_ENV = "[redacted]"


def _redact_creation_env_value(value: Any) -> Any:
    """Recursively redact any creation_env field inside validation inputs."""
    if isinstance(value, Mapping):
        return {
            key: _REDACTED_CREATION_ENV
            if key == "creation_env"
            else _redact_creation_env_value(val)
            for key, val in value.items()
        }
    if isinstance(value, list):
        return [_redact_creation_env_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_creation_env_value(item) for item in value)
    if isinstance(value, str) and '"creation_env"' in value:
        return _REDACTED_CREATION_ENV
    return value


def _contains_creation_env(value: Any) -> bool:
    """Return True when value recursively contains a creation_env entry."""
    if isinstance(value, Mapping):
        return "creation_env" in value or any(_contains_creation_env(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_creation_env(item) for item in value)
    return isinstance(value, str) and '"creation_env"' in value


def redact_creation_env_in_validation_errors(
    errors: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return validation error dicts with creation_env inputs redacted."""
    redacted: list[dict[str, Any]] = []
    for err in errors:
        item = dict(err)
        loc = item.get("loc", ())
        loc_has_env = isinstance(loc, (list, tuple)) and "creation_env" in loc
        if "input" in item:
            item["input"] = (
                _REDACTED_CREATION_ENV
                if loc_has_env
                else _redact_creation_env_value(item["input"])
            )
        if "ctx" in item:
            item["ctx"] = _redact_creation_env_value(item["ctx"])
        redacted.append(item)
    return redacted


def redacted_validation_errors(exc: ValidationError) -> list[dict[str, Any]]:
    """Return JSON-safe Pydantic validation errors with creation_env redacted."""
    return redact_creation_env_in_validation_errors(exc.errors(include_context=False))


def redacted_request_validation_response(_request: Any, exc: Any) -> Any:
    """Return FastAPI's 422 JSONResponse with creation_env values redacted."""
    from fastapi.encoders import jsonable_encoder
    from fastapi.responses import JSONResponse

    return JSONResponse(
        status_code=422,
        content={
            "detail": jsonable_encoder(redact_creation_env_in_validation_errors(exc.errors()))
        },
    )


def format_redacted_validation_error(exc: Exception) -> str:
    """Format a validation error string without echoing creation_env values."""
    if isinstance(exc, ValidationError):
        raw_errors = exc.errors(include_context=False)
        mentions_env = any(
            (isinstance(e.get("loc", ()), (list, tuple)) and "creation_env" in e.get("loc", ()))
            or _contains_creation_env(e.get("input"))
            for e in raw_errors
        )
        if mentions_env:
            parts = []
            for err in raw_errors:
                loc = ".".join(str(part) for part in err.get("loc", ()))
                msg = str(err.get("msg", "invalid value"))
                parts.append(f"{loc}: {msg}" if loc else msg)
            return "; ".join(parts)
    return str(exc)


def require_worktree_creation_env_support(
    host_conn: HostConnection,
    creation_env: Mapping[str, str] | None,
) -> dict[str, str] | None:
    """Validate creation_env and verify the host advertises capability support."""
    try:
        normalized_env = validate_creation_env(creation_env)
    except WorktreeError as exc:
        raise WorktreeProxyError(exc.message) from exc
    if normalized_env and CAP_WORKTREE_CREATION_ENV not in host_conn.hello.capabilities:
        raise WorktreeHostUnavailableError(
            f"host '{host_conn.host_id}' does not support worktree creation_env "
            f"(missing capability '{CAP_WORKTREE_CREATION_ENV}'); upgrade the host daemon"
        )
    return normalized_env


def validate_worktree_request_for_host(
    *,
    host_registry: HostRegistry | None,
    host_id: str,
    git: Any,
) -> None:
    """Validate git worktree options and host capability before host.stat."""
    from omnigent.errors import ErrorCode, OmnigentError
    from omnigent.host.git_worktree import validate_worktree_options

    try:
        normalized_env = validate_worktree_options(
            git.branch_name, git.existing_worktree, git.creation_env
        )
    except WorktreeError as exc:
        raise OmnigentError(exc.message, code=ErrorCode.INVALID_INPUT) from exc
    if not git.existing_worktree and normalized_env and host_registry is not None:
        host_conn = host_registry.get(host_id)
        if host_conn is not None:
            try:
                require_worktree_creation_env_support(host_conn, normalized_env)
            except WorktreeHostUnavailableError as exc:
                raise OmnigentError(exc.message, code=ErrorCode.CONFLICT) from exc


def validate_runner_git_options(git: Any, host_conn: HostConnection) -> None:
    """Validate runner-launch git options and capability before host.stat."""
    from fastapi import HTTPException

    from omnigent.host.git_worktree import validate_worktree_options

    try:
        normalized_env = validate_worktree_options(
            git.branch_name, git.existing_worktree, git.creation_env
        )
    except WorktreeError as exc:
        raise HTTPException(status_code=400, detail=exc.message) from exc
    if not git.existing_worktree and normalized_env:
        try:
            require_worktree_creation_env_support(host_conn, normalized_env)
        except WorktreeHostUnavailableError as exc:
            raise HTTPException(status_code=409, detail=exc.message) from exc


def worktree_root_fingerprint(path: str) -> str:
    """Identify a canonical host root within the 256-character label limit.

    :param path: Canonical absolute worktree root returned by the host.
    :returns: Stable digest, normalizing Windows casing and separators.
    """
    if PureWindowsPath(path).is_absolute():
        path = path.replace("\\", "/").lower()
    return hashlib.sha256(path.rstrip("/").encode()).hexdigest()


def recorded_worktree_root(workspace: str, fingerprint: str | None) -> str | None:
    """Recover the recorded root from canonical workspace ancestors.

    :param workspace: Stored canonical session directory on the host.
    :param fingerprint: Recorded root digest, absent for legacy root sessions.
    :returns: Matching root, or None when the directory belongs to another worktree.
    """
    if fingerprint is None:
        return workspace
    path = (
        PureWindowsPath(workspace)
        if PureWindowsPath(workspace).is_absolute()
        else PurePosixPath(workspace)
    )
    return next(
        (
            str(parent)
            for parent in (path, *path.parents)
            if worktree_root_fingerprint(str(parent)) == fingerprint
        ),
        None,
    )


class WorktreeProxyError(Exception):
    """
    Raised when the host reports a worktree operation failure.

    These are typically user-correctable input problems (branch
    already exists, not a git repo, bad base ref), so the route layer
    maps this to ``INVALID_INPUT`` (400).

    :param message: Human-readable error suitable for the API
        response body, e.g.
        ``"worktree creation failed: branch already exists"``.
    """

    def __init__(self, message: str) -> None:
        """
        Initialize with the user-facing error message.

        :param message: Error string surfaced to the API caller.
        """
        super().__init__(message)
        self.message = message


class WorktreeHostUnavailableError(WorktreeProxyError):
    """
    Raised when the host can't be reached for a worktree operation.

    Connection loss or no reply within the timeout — an infrastructure
    condition, not user input. The route layer maps this to
    ``CONFLICT`` (409). Subclasses :class:`WorktreeProxyError` so
    best-effort callers that catch the base type still catch it.
    """


@dataclass
class CreatedWorktree:
    """
    Result of a successful host worktree creation.

    :param worktree_path: Absolute path of the created worktree
        directory on the host, e.g.
        ``"/Users/alice/myrepo-worktrees/feature-login"``. Used for rollback.
    :param branch: The branch checked out in the worktree, e.g.
        ``"feature/login"``.
    :param workspace: Selected directory relocated into the new worktree.
        ``None`` for results from older hosts.
    """

    worktree_path: str
    branch: str
    workspace: str | None = None


async def _await_host_worktree_result(
    *,
    host_registry: HostRegistry,
    host_conn: HostConnection,
    pending: dict[str, asyncio.Future[dict[str, object]]],
    request_id: str,
    frame: str,
    op: str,
    timeout: float,
    older_host_hint: bool = True,
) -> dict[str, object]:
    """
    Send a worktree frame and await its matching result over the tunnel.

    Shared plumbing for the create/remove proxies: register a future on
    ``pending`` keyed by ``request_id``, enqueue ``frame``, await the
    reply, and clean up on every path.

    :param host_registry: Registry used to enqueue the outbound frame.
    :param host_conn: Live host connection.
    :param pending: The connection's pending-future map for this op
        (``pending_create_worktrees`` or ``pending_remove_worktrees``).
    :param request_id: Correlation id already embedded in ``frame``.
    :param frame: Encoded host frame to send.
    :param op: Short label for error messages, e.g.
        ``"worktree creation"``.
    :param timeout: Seconds to wait for the host's reply.
    :param older_host_hint: Suggest an outdated host on timeout. ``False``
        when the host already advertised support for this request.
    :returns: The host's result dict (``status`` plus op-specific
        fields).
    :raises WorktreeHostUnavailableError: On connection loss or no
        reply within ``timeout``.
    """
    future: asyncio.Future[dict[str, object]] = asyncio.get_running_loop().create_future()
    pending[request_id] = future
    try:
        try:
            host_registry.send_text(host_conn, frame)
            # The registry fails the future when the tunnel drops, so a dead
            # host surfaces at once instead of waiting out the bound.
            return await asyncio.wait_for(future, timeout=timeout)
        except ConnectionError as exc:
            raise WorktreeHostUnavailableError(
                f"host '{host_conn.host_id}' connection lost during {op}"
            ) from exc
        except TimeoutError as exc:
            hint = (
                " (it may be running an older version that does not support worktrees)"
                if older_host_hint
                else ""
            )
            raise WorktreeHostUnavailableError(
                f"host '{host_conn.host_id}' did not respond to {op} within {timeout:.0f}s{hint}"
            ) from exc
    finally:
        pending.pop(request_id, None)


async def create_worktree_on_host(
    *,
    host_registry: HostRegistry,
    host_conn: HostConnection,
    repo_path: str,
    branch_name: str,
    base_branch: str | None,
    existing_branch: bool = False,
    creation_env: Mapping[str, str] | None = None,
) -> CreatedWorktree:
    """
    Send a ``host.create_worktree`` frame and await the result.

    :param host_registry: Server-side registry; used to enqueue the
        outbound frame on the host's send queue.
    :param host_conn: Live host connection to create the worktree on.
    :param repo_path: Absolute path inside the source repo on the
        host — the canonical picked directory, e.g.
        ``"/Users/alice/myrepo"``.
    :param branch_name: New branch to create, e.g. ``"feature/login"``.
    :param base_branch: Optional base ref, e.g. ``"main"``. ``None``
        branches from the repo's current ``HEAD``.
    :param existing_branch: When ``True``, the host checks out the
        pre-existing ``branch_name`` into a fresh worktree (the
        deleted-worktree recreate path) instead of creating a branch.
    :param creation_env: Optional allowlisted environment overrides applied
        only to ``git worktree add`` (and its pinned checkout).
    :returns: The created worktree's path and branch.
    :raises WorktreeHostUnavailableError: If the host lacks
        ``CAP_WORKTREE_CREATION_ENV`` while ``creation_env`` is requested,
        or if the host connection drops or doesn't respond within
        :data:`_WORKTREE_CREATE_TIMEOUT_S` (:data:`_WORKTREE_TIMEOUT_S` for
        a host that does not advertise ``CAP_WORKTREE_CREATE_BUDGET``).
    :raises WorktreeProxyError: If ``creation_env`` is invalid or the host
        reports a worktree failure.
    """
    normalized_env = require_worktree_creation_env_support(host_conn, creation_env)
    request_id = secrets.token_hex(8)
    frame = encode_host_frame(
        HostCreateWorktreeFrame(
            request_id=request_id,
            repo_path=repo_path,
            branch_name=branch_name,
            base_branch=base_branch,
            existing_branch=existing_branch,
            timeout_s=WORKTREE_CREATE_BUDGET_S,
            creation_env=normalized_env,
        )
    )
    # Older hosts ignore timeout_s, and some never answer a create at all.
    budgeted_host = CAP_WORKTREE_CREATE_BUDGET in host_conn.hello.capabilities
    result = await _await_host_worktree_result(
        host_registry=host_registry,
        host_conn=host_conn,
        pending=host_conn.pending_create_worktrees,
        request_id=request_id,
        frame=frame,
        op="worktree creation",
        timeout=_WORKTREE_CREATE_TIMEOUT_S if budgeted_host else _WORKTREE_TIMEOUT_S,
        older_host_hint=not budgeted_host,
    )
    if result.get("status") != "ok":
        raise WorktreeProxyError(
            f"worktree creation failed: {result.get('error') or 'host reported no detail'}"
        )
    worktree_path = result.get("worktree_path")
    branch = result.get("branch")
    if not isinstance(worktree_path, str) or not isinstance(branch, str):
        raise WorktreeProxyError("host returned an incomplete worktree result")
    workspace = result.get("workspace")
    return CreatedWorktree(
        worktree_path=worktree_path,
        branch=branch,
        workspace=workspace if isinstance(workspace, str) else None,
    )


async def remove_worktree_on_host(
    *,
    host_registry: HostRegistry,
    host_conn: HostConnection,
    worktree_path: str,
    branch: str | None,
    delete_branch: bool,
) -> None:
    """
    Send a ``host.remove_worktree`` frame and await the result.

    :param host_registry: Server-side registry; used to enqueue the
        outbound frame on the host's send queue.
    :param host_conn: Live host connection that owns the worktree.
    :param worktree_path: Absolute path of the worktree to remove on
        the host, e.g. ``"/Users/alice/myrepo-worktrees/feature-login"``.
    :param branch: Branch to delete when ``delete_branch`` is
        ``True``, e.g. ``"feature/login"``. ``None`` skips branch
        deletion.
    :param delete_branch: When ``True``, delete ``branch`` after
        removing the worktree directory.
    :raises WorktreeHostUnavailableError: If the host connection drops
        or doesn't respond within :data:`_WORKTREE_TIMEOUT_S`.
    :raises WorktreeProxyError: If the host reports a removal failure.
    """
    request_id = secrets.token_hex(8)
    frame = encode_host_frame(
        HostRemoveWorktreeFrame(
            request_id=request_id,
            worktree_path=worktree_path,
            branch=branch,
            delete_branch=delete_branch,
        )
    )
    result = await _await_host_worktree_result(
        host_registry=host_registry,
        host_conn=host_conn,
        pending=host_conn.pending_remove_worktrees,
        request_id=request_id,
        frame=frame,
        op="worktree removal",
        timeout=_WORKTREE_TIMEOUT_S,
    )
    if result.get("status") != "ok":
        raise WorktreeProxyError(
            f"worktree removal failed: {result.get('error') or 'host reported no detail'}"
        )


async def list_worktrees_on_host(
    *,
    host_registry: HostRegistry,
    host_conn: HostConnection,
    repo_path: str,
    for_cleanup: bool = False,
) -> list[dict[str, object]]:
    """
    Send a ``host.list_worktrees`` frame and await the result.

    :param host_registry: Server-side registry; used to enqueue the
        outbound frame on the host's send queue.
    :param host_conn: Live host connection to list worktrees on.
    :param repo_path: Absolute path inside the source repo on the
        host — the canonical picked directory, e.g.
        ``"/Users/alice/myrepo"``.
    :param for_cleanup: Recover a canonical workspace without following replacement symlinks.
    :returns: One dict per worktree with keys ``path``, ``branch``,
        ``is_main``, ``detached``, and optional ``updated_at``
        (main first).
    :raises WorktreeHostUnavailableError: If the host connection drops
        or doesn't respond within :data:`_WORKTREE_TIMEOUT_S`.
    :raises WorktreeProxyError: If the host reports a listing failure.
    """
    request_id = secrets.token_hex(8)
    frame = encode_host_frame(
        HostListWorktreesFrame(
            request_id=request_id,
            repo_path=repo_path,
            for_cleanup=for_cleanup,
        )
    )
    result = await _await_host_worktree_result(
        host_registry=host_registry,
        host_conn=host_conn,
        pending=host_conn.pending_list_worktrees,
        request_id=request_id,
        frame=frame,
        op="worktree listing",
        timeout=_WORKTREE_TIMEOUT_S,
    )
    if result.get("status") != "ok":
        raise WorktreeProxyError(
            f"worktree listing failed: {result.get('error') or 'host reported no detail'}"
        )
    worktrees = result.get("worktrees")
    if not isinstance(worktrees, list):
        raise WorktreeProxyError("host returned an incomplete worktree list")
    return worktrees
