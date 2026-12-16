"""Private, authenticated resolution of detached ACP child-action origins."""

from __future__ import annotations

import copy
import hashlib
import logging
import os
import re
import threading
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

from fastapi import Request
from starlette.datastructures import Headers

from omnigent.db.db_models import current_workspace_id
from omnigent.entities import Conversation
from omnigent.errors import ErrorCode, OmnigentError
from omnigent.inner.acp_standard_subagents import acp_standard_child_key
from omnigent.mcp_selection import MCP_SELECTION_PREFIX, selected_mcp_spec
from omnigent.runner.identity import RUNNER_TUNNEL_TOKEN_HEADER
from omnigent.runtime.agent_cache import AgentCache
from omnigent.server.runner_tunnel_auth import (
    is_loopback_peer_host,
    validate_runner_token_for_declared_runner,
)
from omnigent.session_action_origin import (
    effective_spec_digest,
    operator_environment_digest,
    session_action_spec_cache_id,
)
from omnigent.spec.types import AgentSpec

_logger = logging.getLogger(__name__)
ACTION_ORIGIN_TOKEN_FIELD = "_omnigent_action_context_token"
ACTION_ORIGIN_GENERATION_FIELD = "_omnigent_action_context_generation"
ACTION_CHILD_KEY_FIELD = "_omnigent_action_child_key"
ACTION_CHILD_SESSION_ID_FIELD = "_omnigent_action_child_session_id"
_ACTION_ORIGIN_CACHE_SIZE = 128
_pinned_specs: OrderedDict[str, AgentSpec] = OrderedDict()
_pinned_specs_lock = threading.Lock()


def _forbidden(
    reason: str = "unspecified",
    *,
    session_id: str | None = None,
    runner_id: str | None = None,
) -> OmnigentError:
    _logger.warning(
        "Rejecting ACP action origin request (403 %s) for session=%s runner_id=%s",
        reason,
        session_id,
        runner_id,
        extra={"session_id": session_id} if session_id else None,
    )
    return OmnigentError(
        "Detached child origin context is unavailable.",
        code=ErrorCode.FORBIDDEN,
        diagnostics={"reason": reason},
    )


def action_context_fields(payload: object) -> tuple[str | None, str | None]:
    """Read the optional action token and generation from a request object."""
    if not isinstance(payload, dict):
        return None, None
    token = payload.get(ACTION_ORIGIN_TOKEN_FIELD)
    generation = payload.get(ACTION_ORIGIN_GENERATION_FIELD)
    if token is None and generation is None:
        return None, None
    if (
        not isinstance(token, str)
        or not token
        or len(token) > 256
        or not isinstance(generation, str)
        or not generation
        or len(generation) > 256
    ):
        raise OmnigentError("Invalid detached child origin context.", code=ErrorCode.INVALID_INPUT)
    return token, generation


def action_child_target_fields(payload: object) -> tuple[str | None, str | None]:
    """Read a detached child's private approval target pair, if supplied."""
    if not isinstance(payload, dict):
        return None, None
    child_key = payload.get(ACTION_CHILD_KEY_FIELD)
    child_id = payload.get(ACTION_CHILD_SESSION_ID_FIELD)
    if child_key is None and child_id is None:
        return None, None
    if (
        not isinstance(child_key, str)
        or not child_key
        or len(child_key) > 512
        or not isinstance(child_id, str)
        or not child_id
        or len(child_id) > 256
    ):
        raise OmnigentError(
            "Invalid detached child approval target.", code=ErrorCode.INVALID_INPUT
        )
    return child_key, child_id


def validate_action_origin_child_target(
    origin: dict[str, Any],
    *,
    child_key: str,
    child_id: str,
    parent_id: str,
    child: Conversation | None,
    child_association: dict[str, Any] | None = None,
    parent_association: dict[str, Any] | None = None,
) -> str:
    """Require the child target to match its persisted private binding and row."""
    children = origin.get("children")
    if (
        not isinstance(children, dict)
        or children.get(child_key) != child_id
        or child is None
        or child.id != child_id
        or child.labels.get("omnigent.acp.subagent_id") != child_key
    ):
        raise _forbidden("child_target_binding_mismatch", session_id=parent_id)
    if child_association is None:
        if child.parent_conversation_id != parent_id:
            raise _forbidden("child_target_parent_mismatch", session_id=parent_id)
        return child_id

    contexts = origin.get("child_context_generations")
    expected_context_generation = contexts.get(child_key) if isinstance(contexts, dict) else None
    native_epoch = child_association.get("native_epoch")
    native_session_id = child_association.get("native_session_id")
    parent_native_session_id = child_association.get("parent_native_session_id")
    if (
        expected_context_generation != origin.get("bound_context_generation")
        or not isinstance(expected_context_generation, str)
        or child_association.get("root_conversation_id") != parent_id
        or child_association.get("conversation_id") != child_id
        or child_association.get("context_generation") != expected_context_generation
        or not isinstance(native_epoch, str)
        or not isinstance(native_session_id, str)
        or not isinstance(parent_native_session_id, str)
        or child_key != acp_standard_child_key(parent_id, native_epoch, native_session_id)
        or parent_association is None
        or parent_association.get("root_conversation_id") != parent_id
        or parent_association.get("native_epoch") != native_epoch
        or parent_association.get("context_generation") != expected_context_generation
        or parent_association.get("native_session_id") != parent_native_session_id
        or parent_association.get("conversation_id") != child.parent_conversation_id
    ):
        raise _forbidden("child_target_association_mismatch", session_id=parent_id)
    return child_id


def _runner_for_request(request: object, conversation: Conversation) -> str:
    """Bind the HTTP caller to the conversation's authenticated runner."""
    session_id = conversation.id
    declared_runner_id = conversation.runner_id
    raw_headers = getattr(request, "headers", None)
    if isinstance(raw_headers, Headers):
        headers = raw_headers
    elif isinstance(raw_headers, Mapping):
        normalized_headers: list[tuple[bytes, bytes]] = []
        for name, value in raw_headers.items():
            if not isinstance(name, str) or not isinstance(value, str):
                raise _forbidden("invalid_headers", session_id=session_id)
            try:
                normalized_headers.append(
                    (name.lower().encode("latin-1"), value.encode("latin-1"))
                )
            except UnicodeEncodeError as exc:
                raise _forbidden("invalid_headers", session_id=session_id) from exc
        headers = Headers(raw=normalized_headers)
    else:
        raise _forbidden("invalid_headers", session_id=session_id)
    token = (headers.get(RUNNER_TUNNEL_TOKEN_HEADER) or "").strip()
    app = getattr(request, "app", None)
    allowed = getattr(getattr(app, "state", None), "runner_tunnel_tokens", None)
    client = getattr(request, "client", None)
    is_loopback = is_loopback_peer_host(getattr(client, "host", None))
    if not isinstance(declared_runner_id, str) or not declared_runner_id:
        raise _forbidden("missing_declared_runner", session_id=session_id)
    context_runner_id = getattr(request, "runner_id", None)
    if isinstance(context_runner_id, str):
        if context_runner_id != declared_runner_id:
            raise _forbidden(
                "context_runner_mismatch", session_id=session_id, runner_id=declared_runner_id
            )
        if token:
            try:
                validate_runner_token_for_declared_runner(
                    headers,
                    declared_runner_id=context_runner_id,
                    allowed_tunnel_tokens=allowed,
                    is_loopback=is_loopback,
                )
            except ValueError as exc:
                raise _forbidden(
                    "invalid_tunnel_token", session_id=session_id, runner_id=declared_runner_id
                ) from exc
        return context_runner_id
    try:
        runner_id = validate_runner_token_for_declared_runner(
            headers,
            declared_runner_id=declared_runner_id,
            allowed_tunnel_tokens=allowed,
            is_loopback=is_loopback,
        )
    except ValueError as exc:
        raise _forbidden(
            "invalid_tunnel_token", session_id=session_id, runner_id=declared_runner_id
        ) from exc
    if runner_id != conversation.runner_id:
        raise _forbidden("runner_id_mismatch", session_id=session_id, runner_id=declared_runner_id)
    return runner_id


def bound_runner_for_request(request: object, *, conversation: Conversation) -> str:
    """Return the authenticated runner bound to *conversation* or reject the caller."""
    runner_id = _runner_for_request(request, conversation)
    if not runner_id:
        raise _forbidden("missing_declared_runner", session_id=conversation.id)
    return runner_id


def validate_action_origin_request(
    request: object,
    *,
    conversation: Conversation,
    origin: dict[str, Any] | None,
    token: str,
    generation: str,
    credential_principal: str | None,
) -> dict[str, Any]:
    """Verify the runner tunnel, principal, conversation, and bound generation."""
    session_id = conversation.id
    if origin is None:
        raise _forbidden("missing_origin", session_id=session_id, runner_id=conversation.runner_id)
    if credential_principal is None:
        raise _forbidden(
            "missing_principal", session_id=session_id, runner_id=conversation.runner_id
        )
    if re.fullmatch(r"[0-9a-f]{32}", token) is None:
        raise _forbidden(
            "invalid_token_format", session_id=session_id, runner_id=conversation.runner_id
        )
    runner_id = _runner_for_request(request, conversation)
    if origin.get("session_id") != conversation.id:
        raise _forbidden("origin_session_mismatch", session_id=session_id, runner_id=runner_id)
    if origin.get("workspace_id") != current_workspace_id():
        raise _forbidden("origin_workspace_mismatch", session_id=session_id, runner_id=runner_id)
    if origin.get("runner_id") != runner_id:
        raise _forbidden("origin_runner_mismatch", session_id=session_id, runner_id=runner_id)
    if origin.get("bound_runner_id") != runner_id:
        raise _forbidden(
            "origin_bound_runner_mismatch", session_id=session_id, runner_id=runner_id
        )
    if origin.get("bound_harness_generation") != generation:
        raise _forbidden(
            "origin_harness_generation_mismatch", session_id=session_id, runner_id=runner_id
        )
    if origin.get("bound_credential_principal") != credential_principal:
        raise _forbidden("origin_principal_mismatch", session_id=session_id, runner_id=runner_id)
    if not isinstance(origin.get("agent_id"), str):
        raise _forbidden("origin_missing_agent_id", session_id=session_id, runner_id=runner_id)
    return origin


_JOURNAL_BOUND_ASSOCIATION_REPLAY_REASONS = frozenset(
    {"missing_origin", "origin_runner_mismatch", "origin_bound_runner_mismatch"}
)


def _is_rebind_replay_epoch_allowed(
    conversation_store: Any,
    *,
    root_id: str,
    journal_id: str,
    epoch_ordinal: int,
    native_epoch: str,
    root_native_session_id: str,
    context_generation: str,
    origin_runner_id: str,
    current_runner_id: str,
    credential_principal: str,
) -> bool:
    """Verify a prior runner's origin only replays on an epoch admitted prior to rebind."""
    session_maker: Any = getattr(conversation_store, "_conv_session", None)
    if not callable(session_maker):
        return False
    from sqlalchemy import func, select

    from omnigent.db.db_models import (
        SqlAcpReportConnectionAttempt,
        SqlAcpReportEpoch,
        SqlAcpReportOwner,
        SqlAcpReportRootState,
    )

    workspace_id = current_workspace_id()
    with session_maker("check_acp_rebind_association_epoch") as session:
        state = session.get(SqlAcpReportRootState, (workspace_id, root_id))
        if state is None:
            return False
        epoch_row = session.scalar(
            select(SqlAcpReportEpoch).where(
                SqlAcpReportEpoch.workspace_id == workspace_id,
                SqlAcpReportEpoch.root_conversation_id == root_id,
                SqlAcpReportEpoch.journal_id == journal_id,
                SqlAcpReportEpoch.epoch_ordinal == epoch_ordinal,
                SqlAcpReportEpoch.native_epoch == native_epoch,
            )
        )
        if epoch_row is None:
            return False
        is_current_epoch = state.current_native_epoch == native_epoch
        if not is_current_epoch and (
            state.current_journal_id == journal_id
            and state.current_epoch_ordinal is not None
            and epoch_ordinal >= state.current_epoch_ordinal
        ):
            return False
        origin_runner_owned_journal = (
            session.scalar(
                select(SqlAcpReportOwner.runtime_incarnation)
                .join(
                    SqlAcpReportConnectionAttempt,
                    (SqlAcpReportConnectionAttempt.workspace_id == SqlAcpReportOwner.workspace_id)
                    & (
                        SqlAcpReportConnectionAttempt.attempt_id
                        == SqlAcpReportOwner.connection_admission_id
                    ),
                )
                .where(
                    SqlAcpReportOwner.workspace_id == workspace_id,
                    SqlAcpReportOwner.root_conversation_id == root_id,
                    SqlAcpReportOwner.journal_id == journal_id,
                    SqlAcpReportConnectionAttempt.authenticated_runner_id == origin_runner_id,
                    SqlAcpReportConnectionAttempt.state == "admitted",
                )
                .limit(1)
            )
            is not None
        )
        total_epochs = session.scalar(
            select(func.count())
            .select_from(SqlAcpReportEpoch)
            .where(
                SqlAcpReportEpoch.workspace_id == workspace_id,
                SqlAcpReportEpoch.root_conversation_id == root_id,
            )
        )

    admission_getter = getattr(conversation_store, "get_acp_report_epoch_admission", None)
    admission = admission_getter(root_id, native_epoch) if callable(admission_getter) else None
    if isinstance(admission, Mapping):
        if (
            admission.get("journal_id") != journal_id
            or admission.get("epoch_ordinal") != epoch_ordinal
        ):
            return False
        admitted_by_origin_runner = admission.get("runner_id") == origin_runner_id
        if not is_current_epoch:
            return admitted_by_origin_runner or (
                admission.get("historical_only") is True and origin_runner_owned_journal
            )
        if not admitted_by_origin_runner or admission.get("historical_only") is True:
            return False
        assoc_getter = getattr(conversation_store, "get_acp_session_association", None)
        existing_root = (
            assoc_getter(root_id, native_epoch, root_native_session_id)
            if callable(assoc_getter)
            else None
        )
        if isinstance(existing_root, Mapping):
            return (
                existing_root.get("parent_native_session_id") is None
                and existing_root.get("context_generation") == context_generation
            )
        return True

    # Legacy pre-upgrade epoch rows without persisted per-epoch admission lineage.
    if not origin_runner_owned_journal:
        return False
    if not is_current_epoch:
        return True
    assoc_getter = getattr(conversation_store, "get_acp_session_association", None)
    existing_root = (
        assoc_getter(root_id, native_epoch, root_native_session_id)
        if callable(assoc_getter)
        else None
    )
    if isinstance(existing_root, Mapping):
        return (
            existing_root.get("parent_native_session_id") is None
            and existing_root.get("context_generation") == context_generation
        )
    if epoch_ordinal != 1 or total_epochs != 1:
        return False
    list_origins = getattr(conversation_store, "list_session_action_origins", None)
    active_origins = list_origins(root_id) if callable(list_origins) else {}
    if isinstance(active_origins, Mapping):
        for active_record in active_origins.values():
            if not isinstance(active_record, Mapping):
                continue
            if (
                active_record.get("bound_runner_id") == current_runner_id
                and active_record.get("bound_credential_principal") == credential_principal
                and isinstance(active_record.get("bound_context_generation"), str)
                and active_record.get("bound_context_generation") != context_generation
            ):
                return False
    return True


def verify_journal_bound_association_origin(
    request: object,
    *,
    conversation: Conversation,
    conversation_store: Any,
    origin: dict[str, Any] | None,
    token: str,
    generation: str,
    context_generation: str,
    credential_principal: str | None,
    journal_id: str,
    epoch_ordinal: int,
    native_epoch: str,
    root_native_session_id: str,
    failure_reason: str | None,
) -> bool:
    """Verify a released or prior-runner origin for degraded association.patch replay.

    Returns True only when every immutable journal-time binding invariant matches.
    Callers apply verified associations with origin_bound=False (zero detached privileges).
    """
    if failure_reason not in _JOURNAL_BOUND_ASSOCIATION_REPLAY_REASONS:
        return False
    if not isinstance(credential_principal, str) or not credential_principal:
        return False
    if re.fullmatch(r"[0-9a-f]{32}", token) is None:
        return False
    try:
        current_runner_id = bound_runner_for_request(request, conversation=conversation)
    except OmnigentError:
        return False

    candidate: Mapping[str, Any] | None = None
    if failure_reason in {"origin_runner_mismatch", "origin_bound_runner_mismatch"}:
        if (
            isinstance(origin, Mapping)
            and isinstance(origin.get("bound_runner_id"), str)
            and origin["bound_runner_id"]
            and origin["bound_runner_id"] != current_runner_id
        ):
            candidate = origin
    elif failure_reason == "missing_origin":
        released_getter = getattr(conversation_store, "get_released_session_action_origin", None)
        if callable(released_getter):
            fetched = released_getter(conversation.id, token)
            if isinstance(fetched, Mapping):
                candidate = fetched

    if candidate is None:
        return False
    record_runner_id = candidate.get("bound_runner_id")
    if (
        candidate.get("session_id") != conversation.id
        or candidate.get("workspace_id") != current_workspace_id()
        or candidate.get("bound_credential_principal") != credential_principal
        or candidate.get("bound_harness_generation") != generation
        or candidate.get("bound_context_generation") != context_generation
        or not isinstance(record_runner_id, str)
        or not record_runner_id
    ):
        return False
    if record_runner_id != current_runner_id:
        return _is_rebind_replay_epoch_allowed(
            conversation_store,
            root_id=conversation.id,
            journal_id=journal_id,
            epoch_ordinal=epoch_ordinal,
            native_epoch=native_epoch,
            root_native_session_id=root_native_session_id,
            context_generation=context_generation,
            origin_runner_id=candidate["bound_runner_id"],
            current_runner_id=current_runner_id,
            credential_principal=credential_principal,
        )
    return True


def bind_action_origin_request(
    request: object,
    *,
    conversation: Conversation,
    credential_principal: str | None,
) -> str:
    """Validate a first bind request and return the conversation's runner ID."""
    if credential_principal is None:
        raise _forbidden(
            "missing_principal", session_id=conversation.id, runner_id=conversation.runner_id
        )
    runner_id = _runner_for_request(request, conversation)
    if not runner_id:
        raise _forbidden("missing_declared_runner", session_id=conversation.id)
    return runner_id


def mcp_selection_snapshot(labels: dict[str, str]) -> dict[str, str]:
    """Copy only the session-scoped MCP selection labels into an origin."""
    return dict(
        sorted(
            (key, value) for key, value in labels.items() if key.startswith(MCP_SELECTION_PREFIX)
        )
    )


def action_origin_eligible_from_spec(spec: Any) -> bool:
    """Whether a bundle explicitly selects the generic ACP harness family."""
    executor = getattr(spec, "executor", None)
    config = getattr(executor, "config", None)
    harness = config.get("harness") if isinstance(config, dict) else None
    return isinstance(harness, str) and harness.startswith("acp")


def load_pinned_action_spec(
    origin: dict[str, Any],
    *,
    conversation: Conversation,
    agent_cache: AgentCache,
) -> AgentSpec:
    """Load the captured bundle by immutable cache identity; fail closed on drift."""
    agent_id = origin.get("agent_id")
    bundle_location = origin.get("bundle_location")
    operator_authored = origin.get("operator_authored")
    provenance = origin.get("agent_provenance")
    expected_spec_digest = origin.get("effective_spec_digest")
    expected_environment_digest = origin.get("operator_environment_digest")
    selection = origin.get("mcp_selection_snapshot")
    workspace_id = origin.get("workspace_id")
    if (
        not isinstance(agent_id, str)
        or not isinstance(bundle_location, str)
        or not isinstance(operator_authored, bool)
        or provenance != ("operator" if operator_authored else "tenant")
        or not isinstance(expected_spec_digest, str)
        or not isinstance(expected_environment_digest, str)
        or not isinstance(selection, dict)
        or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in selection.items()
        )
        or workspace_id != current_workspace_id()
    ):
        raise _forbidden("pinned_spec_metadata_invalid", session_id=conversation.id)
    cache_id = session_action_spec_cache_id(
        agent_id=agent_id,
        bundle_location=bundle_location,
        operator_authored=operator_authored,
        environment_digest=expected_environment_digest,
        spec_digest=expected_spec_digest,
    )
    if operator_authored:
        # AgentCache stores the parsed spec by its first argument. Include a
        # hash of the live environment in that actual cache key so a changed
        # operator environment is reparsed and then rejected by the digest.
        live_environment = hashlib.sha256(
            repr(sorted(os.environ.items())).encode("utf-8")
        ).hexdigest()
    else:
        live_environment = "tenant"
    cache_id = hashlib.sha256(f"{workspace_id}:{cache_id}:{live_environment}".encode()).hexdigest()
    with _pinned_specs_lock:
        cached = _pinned_specs.get(cache_id)
        if cached is not None:
            _pinned_specs.move_to_end(cache_id)
            base_spec = copy.deepcopy(cached)
        else:
            base_spec = None
    if base_spec is None:
        try:
            loaded = agent_cache.load(
                f"action-origin-{cache_id}",
                bundle_location,
                expand_env=operator_authored,
            )
            actual_spec_digest = effective_spec_digest(loaded.spec)
            actual_environment_digest = operator_environment_digest(
                loaded.spec, operator_authored=operator_authored
            )
        except Exception as exc:
            _logger.warning(
                "Pinned ACP action spec could not be loaded",
                extra={"session_id": conversation.id, "exception_type": type(exc).__name__},
            )
            raise _forbidden("pinned_spec_load_failed", session_id=conversation.id) from exc
        if (
            actual_spec_digest != expected_spec_digest
            or actual_environment_digest != expected_environment_digest
        ):
            raise _forbidden("pinned_spec_digest_mismatch", session_id=conversation.id)
        base_spec = copy.deepcopy(loaded.spec)
        with _pinned_specs_lock:
            _pinned_specs[cache_id] = copy.deepcopy(base_spec)
            _pinned_specs.move_to_end(cache_id)
            while len(_pinned_specs) > _ACTION_ORIGIN_CACHE_SIZE:
                _pinned_specs.popitem(last=False)
    try:
        return selected_mcp_spec(base_spec, selection)
    except OmnigentError as exc:
        raise _forbidden("pinned_spec_mcp_selection_invalid", session_id=conversation.id) from exc


def resolve_action_origin_context(
    request: Request,
    *,
    conversation: Conversation,
    conversation_store: Any,
    token: str,
    generation: str,
    credential_principal: str | None,
    agent_cache: AgentCache,
) -> tuple[dict[str, Any], AgentSpec, dict[str, str]]:
    """Authenticate an action origin and return its pinned spec and actor."""
    origin = conversation_store.get_session_action_origin(conversation.id, token)
    validated = validate_action_origin_request(
        request,
        conversation=conversation,
        origin=origin,
        token=token,
        generation=generation,
        credential_principal=credential_principal,
    )
    actor = validated.get("actor")
    if not isinstance(actor, str) or not actor:
        raise _forbidden("origin_missing_actor", session_id=conversation.id)
    spec = load_pinned_action_spec(
        validated,
        conversation=conversation,
        agent_cache=agent_cache,
    )
    return validated, spec, {"run_as": actor}
