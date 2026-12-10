"""Small helpers shared by the runner app and the modules split out of it."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, overload

import httpx

from omnigent.debug_logging import runner_primary_session_id
from omnigent.entities.scheduled_task import ScheduledRunLogContext
from omnigent.inner.native_attachments import (
    framework_notice_block,
    has_unresolved_file_id,
    resolve_file_id_block,
)
from omnigent.process_logging import process_log_reference
from omnigent.runner.native import ResolvedSpec
from omnigent.spec.types import AgentSpec
from omnigent.util.json_types import JsonObject as _JsonObject

if TYPE_CHECKING:
    from omnigent.harnesses.claude_native.bridge import ClaudeNativeToolRelay

_logger = logging.getLogger("omnigent.runner.app")


class _TurnMessage(dict[str, Any]):
    """Keep input attribution through buffering/requeueing, outside the wire payload."""

    def __init__(self, body: _JsonObject, scheduled_run: ScheduledRunLogContext | None) -> None:
        super().__init__(body)
        self.scheduled_run = scheduled_run


def _message_scheduled_run(body: Mapping[str, Any] | None) -> ScheduledRunLogContext | None:
    """Internal wakes and ordinary dictionaries have no automation attribution."""
    return body.scheduled_run if isinstance(body, _TurnMessage) else None


def _shared_scheduled_run(
    bodies: Sequence[Mapping[str, Any]],
) -> ScheduledRunLogContext | None:
    """Return the shared occurrence, or None when input contexts differ."""
    if not bodies:
        return None
    run = _message_scheduled_run(bodies[0])
    return run if all(_message_scheduled_run(body) == run for body in bodies) else None


def _client_safe_error_detail(exc: BaseException, *, context: str) -> str:
    """
    Log *exc* in full and return a generic detail string safe for clients.

    Raw exception text (``str(exc)``) can embed absolute paths, internal
    hostnames, PIDs, and other server-side state. The runner is reached via
    the AP server proxy and its error bodies are relayed to the caller, so
    the cause is logged here for operators while the HTTP response carries
    only this fixed string. The structured ``error`` code that accompanies
    the detail already names the failure category for the caller.

    The runner's own log path is named so the reader can go read the cause
    instead of hunting for it; it is home-relative (``~/…``) so it points
    somewhere without leaking the account name.

    :param exc: The caught exception, e.g. a ``RuntimeError`` from a harness
        spawn or an ``InvalidPath`` from path validation.
    :param context: Short operator-facing label for the failing operation,
        e.g. ``"harness spawn"``. Appears only in the server log.
    :returns: A non-sensitive string safe to return to clients, e.g.
        ``"Request failed on the runner; see the runner log for details:
        ~/.omnigent/logs/runner/runner-conv_ab12.log"``.
    """
    _logger.warning(
        "%s failed: %s",
        context,
        exc,
        exc_info=exc,
        extra={"session_id": runner_primary_session_id()},
    )
    log_reference = process_log_reference("runner")
    return f"Request failed on the runner; see the runner log for details: {log_reference}"


_SpecEntry: TypeAlias = AgentSpec | ResolvedSpec
SpecResolver: TypeAlias = Callable[[str, str | None], Awaitable[_SpecEntry | None]]
_ResourceType: TypeAlias = Literal["environment", "terminal", "file"]


@overload
def _unwrap_spec_entry(entry: None) -> None: ...


@overload
def _unwrap_spec_entry(entry: _SpecEntry) -> AgentSpec: ...


def _unwrap_spec_entry(entry: _SpecEntry | None) -> AgentSpec | None:
    """Return the agent spec from a runner app cache entry."""
    return entry.spec if isinstance(entry, ResolvedSpec) else entry


class _BodyRequest:
    """Minimal stand-in for a Starlette ``Request`` exposing only ``json()``.

    Lets internal callers reuse a route handler that consumes the request
    solely for its JSON body (e.g. ``create_session_terminal``) without
    constructing a real ASGI ``Request``. Not a general Request substitute.
    """

    def __init__(self, body: _JsonObject) -> None:
        self._body = body

    async def json(self) -> _JsonObject:
        return self._body


@dataclasses.dataclass(frozen=True)
class _CommentRelayBinding:
    """A running comment relay plus the agent and bridge it was built for.

    A relay advertises the tool surface of one agent spec and writes it into
    one bridge directory. Recording both lets
    ``_ensure_comment_relay_started`` notice that the session moved to a
    different agent and replace the relay, instead of leaving the previous
    agent's surface advertised to the new harness.

    :param relay: The relay currently serving the session.
    :param spec_entry: Resolved spec the advertised surface was built from,
        compared by identity: the session spec cache hands back the same
        object until an agent switch or an agent update evicts it, so a
        changed object means the surface has to be rebuilt. ``None`` when
        the spec could not be resolved and the fallback surface was used.
    :param bridge_dir: Directory the relay wrote ``tool_relay.json`` into,
        e.g. ``Path("/tmp/omnigent-bridge/conv_abc123")``.
    """

    relay: ClaudeNativeToolRelay
    spec_entry: _SpecEntry | None
    bridge_dir: Path


def _require_full_native_lock_coverage(
    dispatch: dict[str, dict[str, asyncio.Lock]],
) -> dict[str, dict[str, asyncio.Lock]]:
    """Fail fast if the native terminal lock dispatch is missing a harness.

    The launch and ensure paths index this map by ``agent.key``; a native
    harness absent from it raises ``KeyError`` mid terminal-ensure and surfaces
    to the user as a "malformed runner response (HTTP 500)". Asserting coverage
    at app construction catches a newly-added native harness that was not wired
    here immediately, rather than only when someone starts that harness.

    Scoped to the BUILT-IN native providers, not the merged registry: a
    community-contributed native harness wires its own launcher and must not be
    forced into this built-in dispatch (that would turn a localized per-launch
    failure into the whole runner failing to construct).
    """
    from omnigent.harness_plugins import _BUILTIN_NATIVE_PROVIDERS

    missing = {provider.key for provider in _BUILTIN_NATIVE_PROVIDERS} - set(dispatch)
    if missing:
        raise RuntimeError(
            f"native terminal lock dispatch is missing built-in harness(es): {sorted(missing)}"
        )
    return dispatch


async def _resolve_forwarded_message_content(
    content: list[_JsonObject],
    *,
    session_id: str,
    server_client: httpx.AsyncClient,
    preserve_acp_metadata: bool = False,
    acp_context: tuple[Mapping[str, Any], Any] | None = None,
) -> list[_JsonObject]:
    """Resolve server-uploaded ``file_id`` blocks inside the runner.

    Remote Omnigent servers can forward session messages with raw file IDs
    because their file store is not available to the out-of-process
    runner. The runner can still fetch bytes through the session-scoped
    file resource endpoint and inline them before handing content to a
    harness. Blocks already resolved by the server pass through.
    """
    if not any(isinstance(block, dict) and has_unresolved_file_id(block) for block in content):
        return content

    if not preserve_acp_metadata and acp_context is not None:
        import omnigent.acp_extensions as _acp

        message_body, acp_cfg = acp_context
        preserve_acp_metadata = bool(
            message_body.get("_omnigent_acp_extensions")
            or _acp.is_opted_runner_session(acp_cfg, session_id)
        )

    resolved: list[_JsonObject] = []
    changed = False
    for block in content:
        result = None
        if isinstance(block, dict) and has_unresolved_file_id(block):
            result = await resolve_file_id_block(
                block,
                session_id=session_id,
                client=server_client,
                preserve_acp_metadata=preserve_acp_metadata,
            )
        if result is None:
            resolved.append(block)
        else:
            new_block, notice = result
            resolved.append(new_block)
            if notice is not None:
                resolved.append(framework_notice_block(notice))
            changed = True

    return resolved if changed else content


def drop_undelivered_history_message(
    error: Mapping[str, object] | None,
    history: list[_JsonObject] | None,
    body: Mapping[str, Any] | None,
) -> bool:
    """Remove an undelivered user message from runner history so later turns do not replay it."""
    if not error or error.get("undelivered") is not True or not history or body is None:
        return False
    persisted_item_id = body.get("persisted_item_id")
    if isinstance(persisted_item_id, str) and persisted_item_id:
        for index in range(len(history) - 1, -1, -1):
            item = history[index]
            if (
                item.get("type") == "message"
                and item.get("role") == "user"
                and item.get("id") == persisted_item_id
            ):
                history.pop(index)
                return True
        return False
    last = history[-1]
    if (
        last.get("type") == "message"
        and last.get("role") == "user"
        and last.get("content") == body.get("content", [])
    ):
        history.pop()
        return True
    return False


def finalize_failed_turn(
    conv_id: str,
    error: Mapping[str, object],
    normalize: Callable[[Mapping[str, object]], dict[str, str]],
    histories: Mapping[str, list[_JsonObject]],
    bodies: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Drop undelivered user input from history and preserve ``undelivered`` on the error."""
    drop_undelivered_history_message(error, histories.get(conv_id), bodies.get(conv_id))
    result: dict[str, Any] = dict(normalize(error))
    if error.get("undelivered") is True:
        result["undelivered"] = True
    raw_diagnostics = error.get("diagnostics")
    if isinstance(raw_diagnostics, Mapping):
        from omnigent.inner.acp_diagnostics import sanitize_acp_diagnostics_dict

        sanitized = sanitize_acp_diagnostics_dict(raw_diagnostics)
        if sanitized is not None:
            result["diagnostics"] = sanitized
    return result


def stamp_failed_persisted_item_id(
    event: dict[str, Any],
    body: Mapping[str, Any] | None,
    raw_sse_bytes: bytes,
) -> bytes:
    """Attach the persisted user item id to undelivered failed responses."""
    if body is None or event.get("type") != "response.failed" or "persisted_item_id" in event:
        return raw_sse_bytes
    raw_response = event.get("response")
    raw_error = raw_response.get("error") if isinstance(raw_response, dict) else None
    if not isinstance(raw_error, dict):
        raw_error = event.get("error")
    if not (isinstance(raw_error, dict) and raw_error.get("undelivered") is True):
        return raw_sse_bytes
    persisted_item_id = body.get("persisted_item_id")
    if not isinstance(persisted_item_id, str) or not persisted_item_id:
        return raw_sse_bytes
    event["persisted_item_id"] = persisted_item_id
    return f"event: response.failed\ndata: {json.dumps(event)}\n\n".encode()
