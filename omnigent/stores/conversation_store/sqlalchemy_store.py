"""SQLAlchemy-backed conversation store."""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from itertools import batched
from pathlib import PureWindowsPath
from typing import Any, Protocol, cast

from sqlalchemy import (
    ColumnElement,
    LargeBinary,
    Select,
    and_,
    asc,
    case,
    delete,
    desc,
    func,
    insert,
    literal,
    literal_column,
    or_,
    select,
    text,
    tuple_,
    update,
)
from sqlalchemy.exc import MultipleResultsFound
from sqlalchemy.orm import QueryableAttribute, Session, load_only
from sqlalchemy.orm.attributes import flag_modified
from sqlalchemy.sql.selectable import Subquery

from omnigent import acp_extensions as _acp_ext  # acp-ext: session-settings
from omnigent._wrapper_labels import (
    ACP_SUBAGENT_ID_LABEL_KEY,
    UI_MODE_LABEL_KEY,
    WRAPPER_LABEL_KEY,
)
from omnigent.db.account_authority import AccountAuthority, require_active_account
from omnigent.db.compression import encode as compress_text
from omnigent.db.converters import sql_agent_to_entity
from omnigent.db.db_models import (
    LABEL_VALUE_MAX_LEN,
    SqlAcpReportConnectionAttempt,
    SqlAcpReportEpoch,
    SqlAcpReportJournal,
    SqlAcpReportOwner,
    SqlAcpReportRootState,
    SqlAcpSessionAssociation,
    SqlAcpSessionEntity,
    SqlAcpSessionReportReceipt,
    SqlAcpToolCallItemBinding,
    SqlAgent,
    SqlComment,
    SqlConversation,
    SqlConversationItem,
    SqlConversationLabel,
    SqlConversationMetadata,
    SqlHost,
    SqlPolicy,
    SqlPreference,
    SqlProject,
    SqlSessionPermission,
    SqlUser,
    SqlUserDailyCost,
    current_workspace_id,
    uuid_to_bytes,
)
from omnigent.db.enum_codecs import (
    decode_item_status,
    decode_item_type,
    decode_session_live_status,
    encode_agent_kind,
    encode_conversation_kind,
    encode_item_status,
    encode_item_type,
    encode_session_live_status,
)
from omnigent.db.query_context import query_name_scope
from omnigent.db.utils import (
    _supports_fts5,
    build_search_snippet,
    delete_fts_by_conversation_ids,
    delete_fts_by_item_id,
    ensure_fts_table,
    extract_search_text,
    generate_conversation_id,
    generate_item_id,
    get_or_create_conversation_engine,
    get_or_create_engine,
    insert_fts,
    insert_fts_bulk,
    is_postgresql_family,
    make_named_managed_session_maker,
    now_epoch,
    run_write_transaction,
    shared_read_scope,
    strip_nul_bytes,
)
from omnigent.entities import (
    Conversation,
    ConversationItem,
    NewConversationItem,
    PagedList,
    parse_item_data,
)
from omnigent.entities.conversation import (
    AcpToolSessionReference,
    FunctionCallData,
    FunctionCallOutputData,
)
from omnigent.errors import (
    ErrorCode,
    OmnigentError,
    SessionActionOriginCapacityError,
    StaleCursorError,
)
from omnigent.inner.acp_standard_subagents import (
    acp_standard_canonical_tool_item_id,
    acp_standard_tool_entity_id,
    acp_standard_tool_output_entity_id,
    validate_acp_association_patch,
    validate_acp_native_identity,
)
from omnigent.native.native_coding_agents import native_coding_agent_for_wrapper_label
from omnigent.native.session_todos import validate_session_todos
from omnigent.session_import.models import IMPORT_SOURCE_LABEL_KEY
from omnigent.stores.artifact_store import ArtifactStore
from omnigent.stores.conversation_store import (
    _FORK_ONLY_DROPPED_LABEL_KEYS,
    _INSTANCE_SCOPED_LABEL_KEYS,
    _SANDBOX_REPO_LABEL_KEY,
    ARCHIVED_AT_LABEL_KEY,
    FAMILY_PIN_LABEL_PREFIX,
    FORK_CARRY_HISTORY_LABEL_KEY,
    FORK_SOURCE_EXTERNAL_SESSION_LABEL_KEY,
    FORK_SOURCE_LABEL_KEY,
    MAX_PENDING_INPUTS,
    MAX_SESSION_FAMILY_MEMBERS,
    PENDING_INPUT_RESPONSE_ID,
    PINNED_LABEL_KEY,
    PROJECT_LABEL_KEY,
    SCHEDULED_TASK_ORIGIN_LABEL_KEY,
    SIDE_CHAT_COPY_ID_PREFIX_LEN,
    AcpToolCallAppendScope,
    ConversationAlreadyExistsError,
    ConversationNotFoundError,
    ConversationStore,
    ConversationUpdateResult,
    CreatedSession,
    DailyCostState,
    ProfileHostBinding,
    SessionActivity,
    SessionConnectivity,
    family_pinned_label_key,
    pinned_label_key,
    runner_seen_is_fresh,
)
from omnigent.stores.conversation_store.overrides import (
    decode_session_overrides as _decode_session_overrides,
)
from omnigent.stores.conversation_store.overrides import (
    encode_session_overrides as _encode_session_overrides,
)
from omnigent.stores.host_store import delete_unused_host_in_session, lock_host_for_binding
from omnigent.stores.sandbox_profile_store import (
    PROFILE_LABEL_KEYS,
    PROFILE_LABEL_PREFIX,
    encode_snapshot,
    has_profile_reference,
    profile_from_labels,
    profile_labels,
    reject_profile_labels,
    same_profile_identity,
)
from omnigent.util.session_lifecycle import title_without_closed_marker

_logger = logging.getLogger(__name__)

_ACP_ASSOCIATION_PAGE_SIZE = 128
_ACP_OBSERVATION_BATCH_SIZE = 64
_ACP_OBSERVATION_MAX_IDS = 10_000
_ACP_REPORT_PAYLOAD_MAX_BYTES = 512 * 1024
_ACP_REPORT_REF_MAX_BYTES = 1_024
_ACP_REPORT_BLOB_MAGIC = b"OMNIACP\x01"
_ACP_REPORT_BLOB_MAX_OBJECTS = 6
_ACP_REPORT_BLOB_MAX_BYTES = 2 * 1024 * 1024
_ACP_TOOL_CALL_BINDING_MAX_ROWS = 10_000
_ACP_PAYLOAD_WRITE_BUDGET: contextvars.ContextVar[list[int] | None] = contextvars.ContextVar(
    "acp_payload_write_budget", default=None
)


@contextmanager
def _acp_payload_write_attempt() -> Iterator[None]:
    """Bound immutable blob writes made by one database transaction attempt."""
    token = _ACP_PAYLOAD_WRITE_BUDGET.set([0, 0])
    try:
        yield
    finally:
        _ACP_PAYLOAD_WRITE_BUDGET.reset(token)


def _validate_acp_report_owner_identity(
    connection_admission_id: str, runtime_incarnation: int, journal_id: str
) -> None:
    """Validate the bounded opaque identities used by report control events."""
    if (
        not isinstance(connection_admission_id, str)
        or len(connection_admission_id) != 32
        or any(character not in "0123456789abcdef" for character in connection_admission_id)
    ):
        raise ValueError("ACP report connection admission id is invalid")
    if (
        isinstance(runtime_incarnation, bool)
        or not isinstance(runtime_incarnation, int)
        or not 1 <= runtime_incarnation <= 2**63 - 1
    ):
        raise ValueError("ACP report runtime incarnation is invalid")
    if (
        not isinstance(journal_id, str)
        or len(journal_id) != 32
        or any(character not in "0123456789abcdef" for character in journal_id)
    ):
        raise ValueError("ACP report journal id is invalid")


_DELETE_METADATA_BATCH_SIZE = 100
_DELETE_LABEL_BATCH_SIZE = 100
_FAMILY_READ_BATCH_SIZE = 10

_SESSION_TODOS_STATE_KEY = "_omnigent_native_plan_snapshot_v1"
_SESSION_ACTION_ORIGINS_KEY = "_omnigent_private_session_action_origins_v1"
_SESSION_ACTION_ORIGINS_MAX_COUNT = 128
_SESSION_ACTION_RELEASED_ORIGINS_MAX_COUNT = 64
_SESSION_ACTION_ORIGIN_MAX_BYTES = 8_192
_SESSION_ACTION_ORIGINS_MAX_BYTES = 65_536
_SESSION_ACTION_ORIGIN_UNBOUND_TTL_SECONDS = 1_800
_SESSION_ACTION_ORIGIN_RETIRED_GENERATION_TTL_SECONDS = 300
_RUNNER_BINDING_LIMIT = 200
_RUNNER_HOST_LOOKUP_LIMIT = 10_000


def _require_string_keyed_object(value: object, message: str) -> dict[str, Any]:
    """Validate a JSON object before using it as an ACP message patch."""
    if not isinstance(value, dict):
        raise ValueError(message)
    result: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError(message)
        result[key] = item
    return result


def _decode_session_state_private(
    value: str | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Split policy state from the reserved Plan and private-origin snapshots."""
    state = json.loads(value) if value else {}
    if not isinstance(state, dict):
        raise TypeError("session_state must decode to an object")
    raw_todos = state.pop(_SESSION_TODOS_STATE_KEY, None)
    raw_origins = state.pop(_SESSION_ACTION_ORIGINS_KEY, None)
    todos: list[dict[str, Any]] = []
    if raw_todos is not None:
        with suppress(TypeError, ValueError):
            todos = validate_session_todos(raw_todos)
    origins: dict[str, dict[str, Any]] = {}
    if raw_origins is not None:
        if not isinstance(raw_origins, dict):
            raise TypeError("session action origins must decode to an object")
        for token, origin in raw_origins.items():
            if not isinstance(token, str) or not isinstance(origin, dict):
                raise TypeError("session action origin records must be objects keyed by tokens")
            origins[token] = dict(origin)
        _validate_session_action_origins_structure(origins)
    return state, todos, origins


def _decode_session_state(
    value: str | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Split policy state from the reserved native Plan snapshot."""
    state = json.loads(value) if value else {}
    if not isinstance(state, dict):
        raise TypeError("session_state must decode to an object")
    raw_todos = state.pop(_SESSION_TODOS_STATE_KEY, None)
    # The private records must never escape through public Conversation fields.
    # They are decoded strictly only by their dedicated storage operations.
    state.pop(_SESSION_ACTION_ORIGINS_KEY, None)
    state.pop(_acp_ext.ACP_SESSION_SETTINGS_STATE_KEY, None)  # acp-ext: session-settings
    state.pop(_acp_ext.ACP_SKIPPED_TARGETS_STATE_KEY, None)
    state.pop(_acp_ext.ACP_PENDING_CHILDREN_STATE_KEY, None)
    state.pop(_acp_ext.ACP_RELEASED_ORIGINS_STATE_KEY, None)
    state.pop(_acp_ext.ACP_EPOCH_ADMISSIONS_STATE_KEY, None)
    todos: list[dict[str, Any]] = []
    if raw_todos is not None:
        with suppress(TypeError, ValueError):
            todos = validate_session_todos(raw_todos)
    return state, todos


def _encode_session_state(
    state: dict[str, Any],
    todos: list[dict[str, Any]] | None,
    origins: dict[str, dict[str, Any]] | None = None,
    *,
    validate_origin_limits: bool = True,
) -> str:
    """Serialize policy state while preserving private operational snapshots."""
    if validate_origin_limits:
        _validate_session_action_origins(origins or {})
    else:
        _validate_session_action_origins_structure(origins or {})
    payload = dict(state)
    payload.pop(_SESSION_TODOS_STATE_KEY, None)
    payload.pop(_SESSION_ACTION_ORIGINS_KEY, None)
    if todos:
        payload[_SESSION_TODOS_STATE_KEY] = todos
    if origins:
        payload[_SESSION_ACTION_ORIGINS_KEY] = origins
    return json.dumps(payload, separators=(",", ":"))


def _validate_session_action_origins_structure(origins: dict[str, dict[str, Any]]) -> None:
    """Validate private action-origin map shape without rejecting oversized rows on read."""
    for token, origin in origins.items():
        if not isinstance(token, str) or not isinstance(origin, dict):
            raise TypeError("session action origin records must be objects keyed by tokens")
        if not token or len(token) > 256:
            raise ValueError("session action origin token is malformed")


def _validate_session_action_origins(origins: dict[str, dict[str, Any]]) -> None:
    """Reject unbounded private action-origin snapshots before persisting them."""
    _validate_session_action_origins_structure(origins)
    if len(origins) > _SESSION_ACTION_ORIGINS_MAX_COUNT:
        raise SessionActionOriginCapacityError("session action origin capacity reached")
    encoded_origins = json.dumps(origins, separators=(",", ":"))
    if len(encoded_origins.encode("utf-8")) > _SESSION_ACTION_ORIGINS_MAX_BYTES:
        raise SessionActionOriginCapacityError("session action origin storage limit reached")
    for origin in origins.values():
        if len(json.dumps(origin, separators=(",", ":")).encode("utf-8")) > (
            _SESSION_ACTION_ORIGIN_MAX_BYTES
        ):
            raise SessionActionOriginCapacityError("session action origin record is too large")


def _valid_origin_timestamp(value: Any) -> int | None:
    """Return a non-negative integer Unix timestamp or None."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _is_unbound_session_action_origin(origin: dict[str, Any]) -> bool:
    """Return True when an action-origin record has not been bound to a generation."""
    return (
        origin.get("bound_runner_id") is None
        and origin.get("bound_harness_generation") is None
        and origin.get("bound_credential_principal") is None
    )


def _record_released_session_action_origin(
    state: dict[str, Any],
    conversation_id: str,
    token: str,
    origin: dict[str, Any],
) -> None:
    """Archive a compact FIFO-bounded receipt for a bound origin being released or pruned."""
    bound_runner = origin.get("bound_runner_id")
    bound_generation = origin.get("bound_harness_generation")
    bound_principal = origin.get("bound_credential_principal")
    bound_context_generation = origin.get("bound_context_generation")
    if not all(
        isinstance(value, str) and value
        for value in (
            bound_runner,
            bound_generation,
            bound_principal,
            bound_context_generation,
        )
    ):
        return
    origin_session_id = origin.get("session_id")
    origin_workspace_id = origin.get("workspace_id")
    receipt = {
        "session_id": (
            origin_session_id
            if isinstance(origin_session_id, str) and origin_session_id
            else conversation_id
        ),
        "workspace_id": (
            origin_workspace_id
            if isinstance(origin_workspace_id, int) and not isinstance(origin_workspace_id, bool)
            else current_workspace_id()
        ),
        "bound_runner_id": bound_runner,
        "bound_harness_generation": bound_generation,
        "bound_credential_principal": bound_principal,
        "bound_context_generation": bound_context_generation,
    }
    raw_released = state.get(_acp_ext.ACP_RELEASED_ORIGINS_STATE_KEY)
    released: dict[str, dict[str, Any]] = {}
    if isinstance(raw_released, dict):
        for rel_token, rel_record in raw_released.items():
            if isinstance(rel_token, str) and isinstance(rel_record, dict):
                released[rel_token] = dict(rel_record)
    released.pop(token, None)
    released[token] = receipt
    while len(released) > _SESSION_ACTION_RELEASED_ORIGINS_MAX_COUNT:
        oldest_token = next(iter(released))
        released.pop(oldest_token, None)
    state[_acp_ext.ACP_RELEASED_ORIGINS_STATE_KEY] = released


def _prune_stale_session_action_origins(
    state: dict[str, Any],
    origins: dict[str, dict[str, Any]],
    *,
    conversation_id: str,
    active_runner_id: str | None,
    now: int,
    live_generation: str | None = None,
    under_pressure: bool = False,
    allow_legacy_unbound_eviction: bool = False,
    protected_tokens: set[str] | None = None,
) -> int:
    """Prune superseded or expired origins without evicting live current-generation records."""
    protected = protected_tokens or set()
    pruned = 0
    has_active_runner = isinstance(active_runner_id, str) and bool(active_runner_id)

    # 1. Always prune origins belonging to a superseded runner, archiving bound receipts.
    if has_active_runner:
        for token, origin in list(origins.items()):
            if token in protected:
                continue
            origin_runner = origin.get("runner_id")
            bound_runner = origin.get("bound_runner_id")
            if (
                isinstance(origin_runner, str)
                and origin_runner
                and origin_runner != active_runner_id
            ) or (
                isinstance(bound_runner, str) and bound_runner and bound_runner != active_runner_id
            ):
                _record_released_session_action_origin(state, conversation_id, token, origin)
                del origins[token]
                pruned += 1

    # 2. Always prune timestamped unbound origins past the unbound TTL.
    for token, origin in list(origins.items()):
        if token in protected:
            continue
        if _is_unbound_session_action_origin(origin):
            registered_at = _valid_origin_timestamp(origin.get("registered_at"))
            if (
                registered_at is not None
                and (now - registered_at) > _SESSION_ACTION_ORIGIN_UNBOUND_TTL_SECONDS
            ):
                del origins[token]
                pruned += 1

    # 3 & 4. Prune retired-generation bound origins for the active runner.
    if has_active_runner:
        has_live_generation = isinstance(live_generation, str) and bool(live_generation)
        gen_max_ts: dict[tuple[str, str], dict[str, int]] = {}
        grouped_entries: list[tuple[str, dict[str, Any], tuple[str, str], str]] = []
        for token, origin in origins.items():
            bound_runner = origin.get("bound_runner_id")
            bound_generation = origin.get("bound_harness_generation")
            bound_principal = origin.get("bound_credential_principal")
            if (
                not isinstance(bound_runner, str)
                or bound_runner != active_runner_id
                or not isinstance(bound_generation, str)
                or not bound_generation
                or not isinstance(bound_principal, str)
                or not bound_principal
            ):
                continue
            group_key = (bound_runner, bound_principal)
            entry_ts = _valid_origin_timestamp(origin.get("bound_at"))
            if entry_ts is None:
                entry_ts = _valid_origin_timestamp(origin.get("registered_at"))
            ts_val = entry_ts if entry_ts is not None else -1
            max_by_gen = gen_max_ts.setdefault(group_key, {})
            max_by_gen[bound_generation] = max(max_by_gen.get(bound_generation, -1), ts_val)
            grouped_entries.append((token, origin, group_key, bound_generation))

        # Without an explicit live_generation, skip generation-retirement pruning for
        # any group whose top timestamps tie (same-second binds or legacy -1 records).
        unique_top_by_group: dict[tuple[str, str], tuple[str, int]] = {}
        if not has_live_generation:
            for group_key, max_by_gen in gen_max_ts.items():
                if len(max_by_gen) <= 1:
                    continue
                top_ts = max(max_by_gen.values())
                if top_ts < 0:
                    continue
                top_gens = [gen for gen, ts in max_by_gen.items() if ts == top_ts]
                if len(top_gens) == 1:
                    unique_top_by_group[group_key] = (top_gens[0], top_ts)

        for token, origin, group_key, bound_generation in grouped_entries:
            if token in protected or token not in origins:
                continue
            if has_live_generation:
                if bound_generation == live_generation:
                    continue
            else:
                top_info = unique_top_by_group.get(group_key)
                if top_info is None:
                    continue
                newest_gen, top_ts = top_info
                if (
                    bound_generation == newest_gen
                    or gen_max_ts[group_key][bound_generation] >= top_ts
                ):
                    continue
            entry_ts = _valid_origin_timestamp(origin.get("bound_at"))
            if entry_ts is None:
                entry_ts = _valid_origin_timestamp(origin.get("registered_at"))
            age_expired = (
                entry_ts is not None
                and (now - entry_ts) > _SESSION_ACTION_ORIGIN_RETIRED_GENERATION_TTL_SECONDS
            )
            if under_pressure or age_expired:
                _record_released_session_action_origin(state, conversation_id, token, origin)
                del origins[token]
                pruned += 1

    # 5. Under capacity pressure, prune legacy pre-timestamp unbound records.
    if under_pressure and allow_legacy_unbound_eviction and has_active_runner:
        for token, origin in list(origins.items()):
            if token in protected:
                continue
            if (
                _is_unbound_session_action_origin(origin)
                and _valid_origin_timestamp(origin.get("registered_at")) is None
            ):
                del origins[token]
                pruned += 1

    return pruned


# Server-side deadline (ms) for the content-search query in
# ``list_conversations``. Session search matches ``LOWER(search_text) LIKE
# '%q%'`` across ``conversation_items``; that is index-backed by the pg_trgm
# GIN index (migration ``d5e9f1a2b3c4``), but if the index is ever missing the
# scan can run unbounded and — since the query runs in a worker thread — a
# client disconnect does not stop it. ``SET LOCAL statement_timeout`` caps it so
# a degraded deployment fails the search fast instead of pinning a DB
# connection. Postgres-only; ``SET LOCAL`` reverts on commit so it never leaks
# to the connection's next pooled use. Longer than the client's own
# ``SEARCH_FETCH_TIMEOUT_MS`` so the browser gives up first on the happy path.
_SEARCH_STATEMENT_TIMEOUT_MS = 15_000

# ``list_conversations(search_scope=...)`` values; see its docstring.
_SEARCH_SCOPES = frozenset({"all", "title", "content"})

# Escapes LIKE wildcards in a search query. ``/``, as SQLAlchemy's own
# ``autoescape`` uses, sidesteps MySQL's backslash handling in string literals.
_LIKE_ESCAPE = "/"


def _like_contains_pattern(query: str) -> str:
    """
    Return a lowercase ``LIKE`` pattern matching ``query`` as a literal substring.

    :param query: The user's search string, e.g. ``"50%_off"``.
    :returns: The pattern with ``%``, ``_`` and the escape character escaped,
        e.g. ``"%50/%/_off%"``; pass ``escape=_LIKE_ESCAPE`` alongside it.
    """
    escaped = (
        query.lower()
        .replace(_LIKE_ESCAPE, _LIKE_ESCAPE * 2)
        .replace("%", f"{_LIKE_ESCAPE}%")
        .replace("_", f"{_LIKE_ESCAPE}_")
    )
    return f"%{escaped}%"


# Upper bound on rows fetched per SQL statement when listing conversation
# items. A deployed managed-Postgres backend failed one oversized read of a
# large conversation (multi-megabyte pages 500'd at limit>=500 while limit<=400
# served fine), so ``list_items`` assembles bigger pages from bounded reads
# stitched on ``position``. 200 keeps 2x headroom under the last known-good
# read size (row payloads vary) while the default 100-row page stays the
# single statement it always was.
_LIST_ITEMS_MAX_ROWS_PER_STATEMENT = 200

# Max stable ids bound per idempotency-probe statement; each can match a full row.
_APPEND_STABLE_ID_PROBE_BATCH = _LIST_ITEMS_MAX_ROWS_PER_STATEMENT

# How many co-located sessions ``has_other_live_session_in_workspace`` will
# name before it stops looking. Real directories hold one or two sessions; the
# bound keeps the archived-filter query's ``IN`` list small and caps the work a
# pathological directory can impose on a delete. Hitting it answers "in use".
_WORKSPACE_SHARER_SCAN_LIMIT = 32


class _RowCountResult(Protocol):
    rowcount: int


def _bind_runner(meta: SqlConversationMetadata, runner_id: str | None) -> None:
    """
    Set a session's runner, resetting its background flag when the runner changes.

    Only the bound runner reports the flag, so the old runner's value would stay
    on a moved or unbound session, and report times from two runners' clocks
    would be compared. The reset is written even when the row was read with no
    flag, since the old runner may have stored one after that read.

    :param meta: The session's metadata row, inside the write transaction.
    :param runner_id: The runner to bind, e.g. ``"runner_abc123"``, or ``None``.
    """
    if meta.runner_id != runner_id:
        meta.background_work_running = None
        meta.background_work_reported_at = None
        flag_modified(meta, "background_work_running")
        flag_modified(meta, "background_work_reported_at")
    meta.runner_id = runner_id


def _to_conversation(
    row: SqlConversation,
    meta: SqlConversationMetadata | None = None,
    labels: dict[str, str] | None = None,
) -> Conversation:
    """
    Convert a :class:`SqlConversation` ORM row (plus optional metadata) to a
    :class:`Conversation` entity.

    The agent binding (``agent_id``) and per-session overrides live on the
    conversation row itself — the latter packed in the ``session_overrides``
    JSON blob, unpacked here via :func:`_decode_session_overrides`.

    :param row: The SQLAlchemy ORM row to convert.
    :param meta: Optional metadata row from
        ``omnigent_conversation_metadata``. When ``None``, all
        Omnigent-operational fields default (``kind="default"``,
        everything else ``None`` / ``False``).
    :param labels: Pre-fetched guardrails labels for this
        conversation. ``None`` means "no label fetch was
        performed" (callers that don't need labels pass
        ``None`` rather than forcing a second query); this
        maps to an empty dict on the entity. Populated
        callers pass the JOINed ``{key: value}`` map.
    :returns: A :class:`Conversation` dataclass instance.
    """
    session_state, session_todos = _decode_session_state(meta.session_state if meta else None)
    session_usage: dict[str, Any] = {}
    if meta and meta.session_usage:
        session_usage = json.loads(meta.session_usage)
    overrides = _decode_session_overrides(row.session_overrides)
    return Conversation(
        id=row.id,
        created_at=row.created_at,
        updated_at=row.updated_at,
        title=row.title or None,  # empty string → None at entity layer
        # kind is derived from parent-nullness, not the stored metadata column:
        # a conversation is a sub-agent iff it has a parent. This is the single
        # source of truth (every writer couples them) and stays correct even for
        # an orphaned row whose metadata write crashed (``meta is None``).
        kind="sub_agent" if row.parent_conversation_id is not None else "default",
        parent_conversation_id=row.parent_conversation_id,
        root_conversation_id=row.root_conversation_id,
        agent_id=row.agent_id,
        runner_id=meta.runner_id if meta else None,
        host_id=meta.host_id if meta else None,
        labels=labels if labels is not None else {},
        session_state=session_state,
        session_usage=session_usage,
        session_todos=session_todos,
        reasoning_effort=overrides["reasoning_effort"],
        model_override=overrides["model_override"],
        inference_snapshot=(
            json.loads(meta.inference_snapshot)
            if meta and meta.inference_snapshot is not None
            else None
        ),
        reported_model=overrides["reported_model"],
        cost_control_mode_override=overrides["cost_control_mode_override"],
        subagent_routing_override=overrides["subagent_routing_override"],
        harness_override=overrides["harness_override"],
        # Stored as ``"on"`` / absent; surfaced as a plain bool on the entity.
        share_workspace_files=overrides["share_workspace_files"] == "on",
        sub_agent_name=meta.sub_agent_name if meta else None,
        task_summary=meta.task_summary if meta else None,
        external_session_id=meta.external_session_id if meta else None,
        # NULL → None; a stored JSON array (e.g. ``"[]"`` or
        # ``'["--foo"]'``) decodes back to a list. ``"[]"`` is a
        # non-empty, truthy string, so an explicitly-empty arg list
        # round-trips as ``[]`` and stays distinct from NULL/None.
        terminal_launch_args=(
            json.loads(meta.terminal_launch_args)
            if meta and meta.terminal_launch_args is not None
            else None
        ),
        workspace=meta.workspace if meta else None,
        git_branch=meta.git_branch if meta else None,
        archived=row.archived,
        live_status=(
            decode_session_live_status(meta.live_status)
            if meta and meta.live_status is not None
            else None
        ),
        pending_elicitation_count=meta.pending_elicitation_count if meta else None,
        runner_last_seen=meta.runner_last_seen if meta else None,
        background_work_running=meta.background_work_running if meta else None,
        blocked_on=meta.blocked_on if meta else None,
        project_id=meta.project_id if meta else None,
        side_chat_parent_id=meta.side_chat_parent_id if meta else None,
        family_id=meta.family_id if meta else None,
    )


def _new_session_conversation_row(
    conversation_id: str,
    now: int,
    title: str | None,
    parent_conversation_id: str | None = None,
    root_conversation_id: str | None = None,
    agent_id: str | None = None,
    session_overrides: str | None = None,
) -> SqlConversation:
    """
    Build the AP conversation row for atomic session creation.

    The agent binding (``agent_id``) and the per-session override blob
    (``session_overrides``) live on this row; Omnigent operational fields
    (runner_id, host_id, workspace, terminal_launch_args, kind, etc.)
    live on the paired metadata row.

    :param conversation_id: New conversation id, e.g.
        ``"conv_abc123"``.
    :param now: Unix epoch seconds used for created/updated fields.
    :param title: Optional session title.
    :param parent_conversation_id: Optional parent conversation id,
        e.g. ``"conv_parent1"``. ``None`` creates a top-level row.
    :param root_conversation_id: Root of the spawn tree. Required
        when ``parent_conversation_id`` is set; ``None`` for
        top-level rows where the root mirrors the primary key.
    :param agent_id: Optional agent binding. ``None`` leaves it NULL.
    :param session_overrides: Optional pre-encoded per-session override
        JSON blob (see :func:`_encode_session_overrides`). ``None`` leaves
        it NULL.
    :returns: Unsaved :class:`SqlConversation` row.
    """
    # Sub-agent children must have a unique title per parent.
    # Fall back to the conversation id to guarantee uniqueness.
    if parent_conversation_id and not title:
        title = f"untitled:{conversation_id}"
    return SqlConversation(
        id=conversation_id,
        created_at=now,
        updated_at=now,
        title=title or "",  # None → '' for top-level conversations
        parent_conversation_id=parent_conversation_id,
        # Top-level row: ``root_conversation_id`` mirrors the
        # primary key so tree-scoped lookups treat it as its own
        # root. Child rows inherit their parent's root.
        root_conversation_id=root_conversation_id or conversation_id,
        agent_id=agent_id,
        session_overrides=session_overrides,
    )


def _validate_inference_snapshot(value: str | None) -> None:
    """Reject snapshots that cannot fit a MySQL BLOB before writing either database."""
    stored = compress_text(value)
    if stored is not None and len(stored) > 65_535:
        raise OmnigentError(
            "Inference snapshot exceeds the 65,535-byte compressed storage limit. "
            "Reduce the configured model catalog or allowlist.",
            code=ErrorCode.INVALID_INPUT,
        )


def _new_session_metadata_row(
    conversation_id: str,
    parent_conversation_id: str | None = None,
    runner_id: str | None = None,
    workspace: str | None = None,
    git_branch: str | None = None,
    terminal_launch_args: list[str] | None = None,
    project_id: str | None = None,
    host_id: str | None = None,
    inference_snapshot: str | None = None,
    session_state: str | None = None,  # acp-ext: session-settings
) -> SqlConversationMetadata:
    """
    Build the Omnigent metadata row paired with a new session conversation.

    :param conversation_id: New conversation id, e.g. ``"conv_abc123"``.
    :param parent_conversation_id: When set, the row is created as a
        sub-agent child (``kind="sub_agent"``); ``None`` → ``"default"``.
    :param runner_id: Optional runner binding inherited from the
        parent session. ``None`` leaves the column NULL.
    :param workspace: Optional starting cwd. ``None`` leaves it NULL.
    :param terminal_launch_args: Optional pass-through CLI args for a
        native terminal wrapper. ``None`` leaves it NULL; a list
        (including ``[]``) is JSON-encoded.
    :param host_id: Optional external host the session binds to. Callers
        must supply ``workspace`` alongside it (the
        ``workspace_required_for_host`` check constraint enforces the
        pairing). ``None`` leaves the column NULL.
    :param inference_snapshot: Pre-encoded JSON configuration saved for this session.
    :returns: Unsaved :class:`SqlConversationMetadata` row.
    """
    return SqlConversationMetadata(
        id=conversation_id,
        kind=encode_conversation_kind("sub_agent" if parent_conversation_id else "default"),
        runner_id=runner_id,
        project_id=project_id,
        host_id=host_id,
        inference_snapshot=inference_snapshot,
        workspace=workspace,
        git_branch=git_branch,
        terminal_launch_args=(
            json.dumps(terminal_launch_args) if terminal_launch_args is not None else None
        ),
        session_state=session_state,  # acp-ext: session-settings
    )


def _new_session_agent_row(
    *,
    agent_id: str,
    agent_name: str,
    agent_bundle_location: str,
    agent_description: str | None,
    now: int,
    created_by: str | None = None,
) -> SqlAgent:
    """
    Build the session-scoped agent row for atomic creation.

    :param agent_id: New agent id, e.g. ``"ag_abc123"``.
    :param agent_name: Agent name loaded from the uploaded spec.
    :param agent_bundle_location: Artifact-store key for the bundle.
    :param agent_description: Optional description from the spec.
    :param now: Unix epoch seconds used for the created field.
    :param created_by: Identity of the creating user, recorded so
        agent-code mutation can be restricted to the owner. ``None`` in
        single-user mode.
    :returns: Unsaved :class:`SqlAgent` row.
    """
    return SqlAgent(
        id=agent_id,
        created_at=now,
        name=agent_name,
        bundle_location=agent_bundle_location,
        version=1,
        kind=encode_agent_kind("user"),
        description=agent_description,
        created_by=created_by,
    )


def _created_session_from_rows(
    conversation_row: SqlConversation,
    meta_row: SqlConversationMetadata | None,
    agent_row: SqlAgent,
    labels: dict[str, str] | None,
) -> CreatedSession:
    """
    Convert committed session creation rows to store entities.

    :param conversation_row: Inserted conversation row (carries the agent
        binding + per-session override blob).
    :param meta_row: Inserted metadata row, or ``None`` when not yet
        persisted (entity defaults apply).
    :param agent_row: Inserted session-scoped agent row.
    :param labels: Labels written during creation, or ``None``.
    :returns: :class:`CreatedSession` with entity objects.
    """
    return CreatedSession(
        conversation=_to_conversation(
            conversation_row,
            meta_row,
            labels if labels is not None else {},
        ),
        agent=sql_agent_to_entity(agent_row, session_id=conversation_row.id),
    )


def _prepare_label_updates(updates: dict[str, str]) -> dict[str, str]:
    """Return the exact label values accepted by the persistence schema."""
    reject_profile_labels(updates)
    if any(key.startswith(FAMILY_PIN_LABEL_PREFIX) for key in updates):
        raise OmnigentError("Session family labels are server-owned", code=ErrorCode.INVALID_INPUT)
    # Clamp by characters, matching PostgreSQL ``VARCHAR(n)`` semantics.
    return {key: value[:LABEL_VALUE_MAX_LEN] for key, value in updates.items()}


def _upsert_labels(
    session: Session,
    conversation_id: str,
    updates: dict[str, str],
    updated_at: int,
) -> None:
    """
    Atomically UPSERT multiple labels on one conversation.

    Dialect-aware: SQLite and PostgreSQL-family databases support
    ``INSERT ... ON CONFLICT ... DO UPDATE``, so we use
    their dedicated INSERT builders. Other dialects fall
    back to a SELECT-then-INSERT/UPDATE path, which is
    race-safe inside one transaction under SERIALIZABLE or
    (for SQLite) its default single-writer semantics.

    :param session: Active SQLAlchemy session (the atomic
        unit of work).
    :param conversation_id: Owning conversation ID.
    :param updates: Non-empty dict of label key → value.
    :param updated_at: Timestamp to write on every row
        touched by this call.
    """
    # Defense-in-depth: clamp every value to the column width so no label
    # writer can overflow ``String(256)`` and raise ``DataError`` on
    # PostgreSQL. Creation paths prepare once before both persistence and
    # response construction; all other writers normalize at this boundary.
    _upsert_prepared_labels(
        session,
        conversation_id,
        _prepare_label_updates(updates),
        updated_at,
    )


def _upsert_prepared_labels(
    session: Session,
    conversation_id: str,
    updates: dict[str, str],
    updated_at: int,
) -> None:
    """UPSERT label values already normalized for the persistence schema."""
    dialect = session.bind.dialect.name if session.bind is not None else ""
    rows = [
        {
            "conversation_id": conversation_id,
            "key": key,
            "value": value,
            "updated_at": updated_at,
        }
        for key, value in updates.items()
    ]
    if dialect == "sqlite" or is_postgresql_family(dialect):
        _dialect_upsert_labels(session, dialect, rows)
        return
    # Generic dialect fallback — SELECT-then-INSERT/UPDATE in
    # one transaction. Safe for the v1 "one active workflow
    # per conversation" invariant (POLICIES.md §10); the
    # SQLite / Postgres dialect-specific paths above give
    # true atomic UPSERT for the supported production dbs.
    for row in rows:
        existing = session.get(
            SqlConversationLabel,
            (current_workspace_id(), row["conversation_id"], row["key"]),
        )
        if existing is None:
            session.add(SqlConversationLabel(**row))
        else:
            # mypy sees existing.{value,updated_at} as the
            # Mapped[...] descriptor types; at runtime these
            # are plain attributes that accept the target
            # Python type directly. SQLAlchemy's ORM handles
            # the coercion.
            existing.value = row["value"]  # type: ignore[assignment]
            existing.updated_at = row["updated_at"]  # type: ignore[assignment]


def _dialect_upsert_labels(
    session: Session,
    dialect: str,
    rows: list[dict[str, Any]],
) -> None:
    """
    Dialect-specific UPSERT path for SQLite / PostgreSQL-family databases.

    Extracted from ``_upsert_labels`` so the two branches
    (which use different ``insert`` builders producing
    incompatible type variances at the mypy level) each live
    in their own narrow scope. The outer function selects the
    branch; this one executes it.

    :param session: Active SQLAlchemy session.
    :param dialect: ``"sqlite"``, ``"postgresql"``, or ``"cockroachdb"`` (the
        outer function gates all other dialects onto the
        generic fallback path).
    :param rows: Pre-built row dicts to upsert.
    """
    # Typed as Any to sidestep the mypy variance issue between
    # the two dialect-specific ``Insert`` classes; the runtime
    # shape of both classes is identical for our use.
    stmt: Any
    if dialect == "sqlite":
        from sqlalchemy.dialects.sqlite import insert as sqlite_insert

        stmt = sqlite_insert(SqlConversationLabel).values(rows)
    else:
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        stmt = pg_insert(SqlConversationLabel).values(rows)
    stmt = stmt.on_conflict_do_update(
        index_elements=["workspace_id", "conversation_id", "key"],
        set_={
            "value": stmt.excluded.value,
            "updated_at": stmt.excluded.updated_at,
        },
    )
    session.execute(stmt)


def _fetch_labels(
    session: Session,
    conversation_id: str,
    *,
    keys: tuple[str, ...] | None = None,
) -> dict[str, str]:
    """
    Load guardrails labels for a conversation, optionally restricted to exact keys.

    Returns an empty dict when no labels have been written
    yet — a conversation that was created before its spec
    declared guardrails, or before any policy wrote a label.

    :param session: The active SQLAlchemy session.
    :param conversation_id: Unique conversation identifier,
        e.g. ``"conv_abc123"``.
    :returns: Mapping from label key to value (string-typed).
        Empty dict when no rows match.
    """
    with query_name_scope("omnigent.conversation_store.select_conversation_labels"):
        statement = select(SqlConversationLabel.key, SqlConversationLabel.value).where(
            SqlConversationLabel.workspace_id == current_workspace_id(),
            SqlConversationLabel.conversation_id == conversation_id,
        )
        if keys is not None:
            statement = statement.where(SqlConversationLabel.key.in_(keys))
        rows = session.execute(statement).tuples().all()
    return dict(rows)


def _fetch_labels_bulk(
    session: Session,
    conversation_ids: list[str],
) -> dict[str, dict[str, str]]:
    """
    Load labels for many conversations in a single query.

    Used by ``list_conversations`` to avoid an N+1 fan-out.
    Empty input returns an empty map without touching the
    database.

    :param session: The active SQLAlchemy session.
    :param conversation_ids: Conversation IDs to fetch labels
        for, e.g. ``["conv_a", "conv_b"]``. Duplicates are
        tolerated but yield the same map entries.
    :returns: Mapping ``{conversation_id: {key: value}}``.
        Conversations with no label rows are absent from the
        outer map (callers should default to ``{}``).
    """
    if not conversation_ids:
        return {}
    rows = session.execute(
        select(
            SqlConversationLabel.conversation_id,
            SqlConversationLabel.key,
            SqlConversationLabel.value,
        ).where(
            SqlConversationLabel.workspace_id == current_workspace_id(),
            SqlConversationLabel.conversation_id.in_(conversation_ids),
        )
    ).all()
    out: dict[str, dict[str, str]] = {}
    for conv_id, key, value in rows:
        out.setdefault(conv_id, {})[key] = value
    return out


def _fetch_search_snippets(
    session: Session,
    conversation_ids: list[str],
    query: str,
) -> dict[str, str]:
    """
    Build a per-conversation preview excerpt of matching chat content.

    For each conversation whose body matched ``query`` (case-insensitive
    substring on ``search_text``), returns a short snippet centered on the
    match so the search UI can show *where* the session matched. The
    earliest matching item per conversation wins.

    Bulk (no N+1) *and* bounded to one row per conversation: a grouped
    subquery finds the min matching ``position`` per conversation, then the
    outer query materializes only those rows. Without the ``MIN(position)``
    join, the plain ``LIKE`` would stream every matching item's full
    ``search_text`` body — potentially thousands per long conversation —
    just to keep the first.

    :param session: The active SQLAlchemy session.
    :param conversation_ids: Conversation IDs to build snippets for,
        e.g. ``["conv_a", "conv_b"]``.
    :param query: The user's search string.
    :returns: Mapping ``{conversation_id: snippet}``. Conversations whose
        only match was the title (no item body match) are absent — the
        caller leaves their ``search_snippet`` as ``None``.
    """
    if not conversation_ids or not query:
        return {}
    pattern = _like_contains_pattern(query)
    workspace_id = current_workspace_id()
    # workspace_id leads the (workspace_id, conversation_id, position) index.
    # Both the aggregate and the join-back below must include it or Postgres
    # can't use that index and falls back to a full table scan of every item.
    # ILIKE on the raw column rather than ``lower(search_text) LIKE`` for the
    # same reason as the content match in ``list_conversations``: the lower()
    # form matches the pg_trgm index expression, and the planner then scans the
    # whole workspace even though this is already scoped to one page of ids.
    match_pred = and_(
        SqlConversationItem.workspace_id == workspace_id,
        SqlConversationItem.conversation_id.in_(conversation_ids),
        SqlConversationItem.search_text.ilike(pattern, escape=_LIKE_ESCAPE),
    )
    # Earliest matching position per conversation — a small (conv_id, position)
    # aggregate, no bodies materialized.
    earliest = (
        select(
            SqlConversationItem.conversation_id.label("cid"),
            func.min(SqlConversationItem.position).label("pos"),
        )
        .where(match_pred)
        .group_by(SqlConversationItem.conversation_id)
        .subquery()
    )
    # Join back to pull exactly one search_text body per conversation. The
    # workspace_id predicate keeps this on the composite index.
    rows = session.execute(
        select(
            SqlConversationItem.conversation_id,
            SqlConversationItem.search_text,
        ).join(
            earliest,
            and_(
                SqlConversationItem.workspace_id == workspace_id,
                SqlConversationItem.conversation_id == earliest.c.cid,
                SqlConversationItem.position == earliest.c.pos,
            ),
        )
    ).all()
    out: dict[str, str] = {}
    for conv_id, search_text in rows:
        if not search_text:
            continue
        snippet = build_search_snippet(search_text, query)
        if snippet is not None:
            out[conv_id] = snippet
    return out


def _to_item(row: SqlConversationItem, data_json: str) -> ConversationItem:
    """
    Convert a :class:`SqlConversationItem` ORM row to a
    :class:`ConversationItem` entity.

    Parses *data_json* into the appropriate typed data model.

    :param row: The SQLAlchemy ORM row to convert.
    :param data_json: The row's already-decoded ``data`` JSON. Callers decode a
        page of rows up front via
        :meth:`SqlAlchemyConversationStore._decode_item_data_batch` (identity by
        default), so this builds the entity from plaintext and never reads
        ``row.data`` directly — letting a subclass decode a whole page in one
        pass (e.g. a single batched decrypt) rather than once per row.
    :returns: A :class:`ConversationItem` Pydantic model.
    """
    item_type = decode_item_type(row.type)
    return ConversationItem(
        id=row.id,
        type=item_type,
        status=decode_item_status(row.status),
        response_id=row.response_id,
        created_at=row.created_at,
        data=parse_item_data(item_type, json.loads(data_json)),
        created_by=row.created_by,
    )


def _remap_item_file_references(
    item_data: dict[str, Any],
    file_id_map: Mapping[str, str],
    fork_conversation_id: str,
) -> bool:
    """
    Rewrite a copied item's file references to the fork's own file copies.

    Handles the two payload shapes that reference session-scoped files:
    message content blocks carrying a raw ``file_id`` (pre-resolution
    attachments) and file ``resource_event`` payloads (``resource_id``
    plus the embedded resource object).

    :param item_data: Decoded item ``data`` JSON, mutated in place.
    :param file_id_map: Source file id → fork-owned file id.
    :param fork_conversation_id: The fork's conversation id, stamped into
        a remapped resource object's ``session_id``.
    :returns: Whether anything was rewritten.
    """
    changed = False
    content = item_data.get("content")
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            block_file_id = block.get("file_id")
            if isinstance(block_file_id, str) and block_file_id in file_id_map:
                block["file_id"] = file_id_map[block_file_id]
                changed = True
    if item_data.get("resource_type") == "file":
        resource_id = item_data.get("resource_id")
        if isinstance(resource_id, str) and resource_id in file_id_map:
            item_data["resource_id"] = file_id_map[resource_id]
            resource = item_data.get("resource")
            if isinstance(resource, dict):
                resource["id"] = file_id_map[resource_id]
                resource["session_id"] = fork_conversation_id
            changed = True
    return changed


def _ranked_latest_message_items(conversation_ids: list[str]) -> Subquery:
    """
    Build a ranked latest-message subquery for multiple conversations.

    Selects only the columns :func:`_to_item` needs (plus ``conversation_id``
    and ``position`` for grouping/ordering) and a per-conversation ``row_num``
    so the caller can filter to the top-N rows without a join back to the base
    table. Avoiding the join is critical: the primary key is
    ``(workspace_id, conversation_id, id)``, so a join on ``id`` alone forces a
    full table scan. The heavy ``search_text`` column is deliberately omitted —
    the message-preview caller never reads it, and it roughly doubles the bytes
    pulled per row on a chatty conversation.

    :param conversation_ids: Conversation ids to fetch messages for,
        e.g. ``["conv_child1", "conv_child2"]``.
    :returns: SQLAlchemy subquery with the projected item columns plus
        per-conversation ``row_num``, newest message first.
    """
    return (
        select(
            SqlConversationItem.conversation_id,
            SqlConversationItem.id,
            SqlConversationItem.response_id,
            SqlConversationItem.created_at,
            SqlConversationItem.status,
            SqlConversationItem.position,
            SqlConversationItem.type,
            SqlConversationItem.data,
            SqlConversationItem.created_by,
            func.row_number()
            .over(
                partition_by=SqlConversationItem.conversation_id,
                order_by=desc(SqlConversationItem.position),
            )
            .label("row_num"),
        )
        .where(
            SqlConversationItem.workspace_id == current_workspace_id(),
            SqlConversationItem.conversation_id.in_(conversation_ids),
            SqlConversationItem.type == encode_item_type("message"),
        )
        .subquery()
    )


class SqlAlchemyConversationStore(ConversationStore):
    """
    SQLAlchemy-backed implementation of :class:`ConversationStore`.

    Persists conversations and their items in a relational database
    via SQLAlchemy ORM. Also manages a full-text search (FTS) table
    for item content.
    """

    def __init__(
        self,
        storage_location: str,
        conversation_storage_location: str | None = None,
        *,
        artifact_store: ArtifactStore | None = None,
    ) -> None:
        """
        Initialize the SQLAlchemy conversation store.

        Creates or reuses a SQLAlchemy engine and session factory,
        and ensures the FTS virtual table exists.

        :param storage_location: SQLAlchemy database URI for the Omnigent DB,
            e.g. ``"sqlite:///omnigent.db"`` or
            ``"postgresql://<user>:<password>@host/db"``.
        :param conversation_storage_location: SQLAlchemy database URI for the Agent
            Platform DB (conversations, items, labels). Defaults to
            ``storage_location`` when ``None`` (single-DB mode).
        :param artifact_store: Optional shared artifact backend for durable ACP
            report payloads. ACP reporting remains unavailable until configured.
        """
        super().__init__(storage_location, conversation_storage_location)
        self._artifact_store = artifact_store
        # Omnigent DB: agents, hosts, policies, files, user_daily_costs,
        # session_permissions, comments, omnigent_conversation_metadata.
        self._engine = get_or_create_engine(storage_location)
        self._session = make_named_managed_session_maker(
            self._engine,
            query_name_prefix="omnigent.conversation_store",
        )
        # Immediate session: used for read-modify-write operations that must be
        # atomic. On SQLite, ``BEGIN IMMEDIATE`` acquires the write lock before
        # the first read, preventing ``SQLITE_BUSY_SNAPSHOT`` under concurrent
        # writers. On other dialects ``immediate=True`` is a no-op — those paths
        # use ``SELECT … FOR UPDATE`` via ``_supports_for_update`` instead.
        self._session_immediate = make_named_managed_session_maker(
            self._engine,
            query_name_prefix="omnigent.conversation_store",
            immediate=True,
        )

        # Agent Platform DB: conversations, conversation_items, conversation_labels.
        # Defaults to the Omnigent DB when not separately configured. Always creates
        # a separate session factory so AP and Omnigent writes run in independent
        # transactions, even when both point at the same underlying engine.
        conv_uri = conversation_storage_location or storage_location
        self._conv_engine = (
            self._engine
            if conv_uri == storage_location
            else get_or_create_conversation_engine(conv_uri)
        )
        self._conv_session = make_named_managed_session_maker(
            self._conv_engine,
            query_name_prefix="omnigent.conversation_store",
        )
        self._conv_session_immediate = make_named_managed_session_maker(
            self._conv_engine,
            query_name_prefix="omnigent.conversation_store",
            immediate=True,
        )

        # Dialect-appropriate row-locking flags. Each flag is derived from its
        # own engine so a mixed-dialect split-DB (e.g. Postgres AP + SQLite
        # Omnigent) gets the correct lock strategy for each table group.
        self._supports_for_update = self._conv_engine.dialect.name != "sqlite"
        self._meta_supports_for_update = self._engine.dialect.name != "sqlite"
        # SQLite rowid is monotonically increasing absent deletions; it serves
        # as an insertion-ordered tiebreaker for timestamp ties. Note: without
        # the AUTOINCREMENT keyword, SQLite may reuse a rowid if the max-rowid
        # row is deleted — acceptable here since deletions won't cause
        # same-timestamp collisions in practice. Other dialects fall back to
        # the string id column (non-deterministic for ties; proper fix: add a
        # BIGSERIAL seq col).
        self._tiebreaker_col: ColumnElement[Any] = (
            literal_column("conversations.rowid")
            if self._conv_engine.dialect.name == "sqlite"
            else cast(ColumnElement[Any], SqlConversation.id)
        )
        ensure_fts_table(self._conv_engine)

    @property
    def acp_session_reporting_ready(self) -> bool:
        """Whether an artifact backend is explicitly bound for ACP reports."""
        return self._artifact_store is not None

    def bind_artifact_store(self, artifact_store: ArtifactStore) -> None:
        """Bind the configured artifact backend without allowing live rebinds."""
        if artifact_store is None:
            raise ValueError("ACP report ArtifactStore cannot be None")
        current = self._artifact_store
        if current is None:
            self._artifact_store = artifact_store
        elif current is not artifact_store:
            raise RuntimeError(
                "conversation store is already bound to a different ArtifactStore instance"
            )

    def _require_acp_reporting_ready(self) -> ArtifactStore:
        artifact_store = self._artifact_store
        if artifact_store is None:
            raise RuntimeError(
                "ACP session reporting requires an explicitly configured ArtifactStore"
            )
        return artifact_store

    @staticmethod
    def _acp_payload_scope_hash(value: object) -> str:
        encoded = json.dumps(
            value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _acp_payload_key(
        self,
        *,
        workspace_id: int,
        root_conversation_id: str,
        row_identity: object,
        field_name: str,
        content_digest: str,
    ) -> str:
        if field_name not in {
            "association",
            "observation",
            "action_origin",
            "entity_data",
            "entity_pending",
            "entity_references",
        }:
            raise ValueError("ACP report payload field is invalid")
        root_hash = hashlib.sha256(root_conversation_id.encode("utf-8")).hexdigest()
        row_hash = self._acp_payload_scope_hash(row_identity)
        return (
            f"acp-session-report/v1/{workspace_id}/{root_hash}/{row_hash}/"
            f"{field_name}/{content_digest}"
        )

    def _store_acp_payload_json(
        self,
        *,
        workspace_id: int,
        root_conversation_id: str,
        row_identity: object,
        field_name: str,
        serialized_json: str,
    ) -> str:
        """Store and verify one immutable canonical ACP JSON blob."""
        artifact_store = self._require_acp_reporting_ready()
        value = json.loads(serialized_json)
        payload = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        _acp_ext.check_payload(field_name, value, len(payload))  # acp-ext: relay
        digest_bytes = hashlib.sha256(payload).digest()
        digest = digest_bytes.hex()
        key = self._acp_payload_key(
            workspace_id=workspace_id,
            root_conversation_id=root_conversation_id,
            row_identity=row_identity,
            field_name=field_name,
            content_digest=digest,
        )
        reference = json.dumps(
            {"v": 1, "key": key, "length": len(payload), "sha256": digest},
            separators=(",", ":"),
            sort_keys=True,
        )
        if len(reference.encode("utf-8")) > _ACP_REPORT_REF_MAX_BYTES:
            raise ValueError("ACP report artifact reference exceeds its storage limit")
        envelope = (
            _ACP_REPORT_BLOB_MAGIC + len(payload).to_bytes(8, "big") + digest_bytes + payload
        )
        # Read before writing so an existing corrupt content-addressed object
        # fails closed and cannot be silently replaced as an implicit repair.
        try:
            stored = artifact_store.get(key)
        except KeyError:
            budget = _ACP_PAYLOAD_WRITE_BUDGET.get()
            if budget is not None:
                budget[0] += 1
                budget[1] += len(envelope)
                if budget[0] > _ACP_REPORT_BLOB_MAX_OBJECTS:
                    raise ValueError("ACP report blob object limit exceeded") from None
                if budget[1] > _acp_ext.blob_budget(field_name, value):  # acp-ext: relay
                    raise ValueError("ACP report blob byte limit exceeded") from None
            artifact_store.put(key, envelope)
            stored = artifact_store.get(key)
        if stored != envelope:
            raise ValueError("ACP report artifact content-addressed object is corrupt")
        self._verify_acp_payload_envelope(
            stored, expected_length=len(payload), digest=digest_bytes
        )
        return reference

    @staticmethod
    def _verify_acp_payload_envelope(
        envelope: bytes, *, expected_length: int, digest: bytes
    ) -> bytes:
        header_size = len(_ACP_REPORT_BLOB_MAGIC) + 8 + 32
        if len(envelope) < header_size or not envelope.startswith(_ACP_REPORT_BLOB_MAGIC):
            raise ValueError("ACP report artifact envelope version is invalid")
        length_start = len(_ACP_REPORT_BLOB_MAGIC)
        actual_length = int.from_bytes(envelope[length_start : length_start + 8], "big")
        actual_digest = envelope[length_start + 8 : header_size]
        payload = envelope[header_size:]
        if (
            actual_length != expected_length
            or len(payload) != expected_length
            or actual_digest != digest
            or hashlib.sha256(payload).digest() != digest
        ):
            raise ValueError("ACP report artifact checksum or length is invalid")
        return payload

    def _load_acp_payload_json(
        self,
        reference: str,
        *,
        workspace_id: int,
        root_conversation_id: str,
        row_identity: object,
        field_name: str,
    ) -> str:
        """Validate the private reference scope and hydrate its JSON payload."""
        artifact_store = self._require_acp_reporting_ready()
        if not isinstance(reference, str):
            raise ValueError("ACP report artifact reference is malformed")
        try:
            reference_bytes = reference.encode("utf-8", "strict")
        except UnicodeEncodeError as exc:
            raise ValueError("ACP report artifact reference is malformed") from exc
        if len(reference_bytes) > _ACP_REPORT_REF_MAX_BYTES:
            raise ValueError("ACP report artifact reference exceeds its storage limit")
        try:
            value = json.loads(reference)
        except (TypeError, ValueError) as exc:
            raise ValueError("ACP report artifact reference is malformed") from exc
        if (
            not isinstance(value, dict)
            or set(value) != {"v", "key", "length", "sha256"}
            or value.get("v") != 1
            or not isinstance(value.get("key"), str)
            or isinstance(value.get("length"), bool)
            or not isinstance(value.get("length"), int)
            or not 0 <= value["length"] <= _acp_ext.max_blob_bytes(field_name)  # acp-ext: relay
            or not isinstance(value.get("sha256"), str)
            or len(value["sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in value["sha256"])
        ):
            raise ValueError("ACP report artifact reference is invalid")
        expected_key = self._acp_payload_key(
            workspace_id=workspace_id,
            root_conversation_id=root_conversation_id,
            row_identity=row_identity,
            field_name=field_name,
            content_digest=value["sha256"],
        )
        if value["key"] != expected_key:
            raise ValueError("ACP report artifact reference has an invalid scope")
        envelope = artifact_store.get(expected_key)
        payload = self._verify_acp_payload_envelope(
            envelope,
            expected_length=value["length"],
            digest=bytes.fromhex(value["sha256"]),
        )
        try:
            decoded = json.loads(payload)
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError("ACP report artifact payload is invalid JSON") from exc
        return json.dumps(
            decoded,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    def _store_acp_payload_value(
        self,
        *,
        workspace_id: int,
        root_conversation_id: str,
        row_identity: object,
        field_name: str,
        value: Any,
    ) -> str:
        """Serialize and store one canonical ACP payload value."""
        serialized = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return self._store_acp_payload_json(
            workspace_id=workspace_id,
            root_conversation_id=root_conversation_id,
            row_identity=row_identity,
            field_name=field_name,
            serialized_json=serialized,
        )

    def _load_acp_payload_value(
        self,
        reference: str,
        *,
        workspace_id: int,
        root_conversation_id: str,
        row_identity: object,
        field_name: str,
    ) -> Any:
        """Load one verified ACP payload value from its private reference."""
        return json.loads(
            self._load_acp_payload_json(
                reference,
                workspace_id=workspace_id,
                root_conversation_id=root_conversation_id,
                row_identity=row_identity,
                field_name=field_name,
            )
        )

    def _get_meta(self, conversation_id: str) -> SqlConversationMetadata | None:
        """
        Fetch the metadata row for a conversation from the Omnigent DB.

        Always goes through the Omnigent-DB session maker: in split-DB mode
        ``omnigent_conversation_metadata`` lives on a different engine than the
        caller's AP session, so the caller's session cannot serve it. A caller
        inside :func:`shared_read_scope` pays no second pool checkout for it
        when both logical databases share one engine.
        """
        with self._session("select_conversation_metadata_by_id") as meta_sess:
            return meta_sess.get(
                SqlConversationMetadata, (current_workspace_id(), conversation_id)
            )

    def _lock_conversation(self, session: Session, conversation_id: str) -> None:
        """
        Acquire a row-level lock on the conversation to serialize
        position writes.

        On PostgreSQL, issues ``SELECT ... FOR UPDATE`` on the
        conversation row.

        On SQLite, issues a no-op ``UPDATE`` on the conversation
        row to escalate the transaction to ``RESERVED``. SQLite
        starts transactions as ``DEFERRED`` (read-only) by
        default — concurrent ``append()`` calls would otherwise
        both read the same ``next_position`` counter (or, for a
        pre-counter conversation, the same ``max(position)``) without
        holding any write lock, both allocate the same position, and
        both try to INSERT it → UNIQUE
        constraint failure on
        ``ix_conversation_items_conversation_id_position``.
        Reproduced 2026-04-30 in the user's 20-shell scenario:
        the agent loop's incremental tool-call persist raced the
        steering inbox's auto-injection of idle-notification user
        messages, both grabbed positions 34 + 35, the loser
        crashed with ``IntegrityError``. Issuing an UPDATE here
        escalates this transaction to ``RESERVED`` immediately,
        so a second concurrent transaction blocks on
        ``busy_timeout`` (20s, set in :func:`make_managed_session_maker`)
        rather than racing the read, and re-reads the up-to-date
        ``next_position`` counter (or, for a pre-counter conversation,
        ``max(position)``) once the holder commits.

        :param session: The active SQLAlchemy session.
        :param conversation_id: The conversation to lock,
            e.g. ``"conv_abc123"``.
        """
        if self._supports_for_update:
            stmt = (
                select(SqlConversation.id)
                .where(
                    SqlConversation.workspace_id == current_workspace_id(),
                    SqlConversation.id == conversation_id,
                )
                .with_for_update()
            )
            session.execute(stmt)
        else:
            # SQLite: any UPDATE escalates the transaction to
            # RESERVED. Setting ``updated_at`` to itself is the
            # cheapest no-op write that achieves this — SQLite
            # actually executes it (no statement-level
            # short-circuit on equal values), which is what we
            # want here.
            session.execute(
                text("UPDATE conversations SET updated_at = updated_at WHERE id = :id"),
                # Raw SQL bypasses the Uuid16 decorator; bind the 16-byte form
                # so the WHERE matches the binary id column.
                {"id": uuid_to_bytes(conversation_id)},
            )

    def create_conversation(
        self,
        kind: str = "default",
        title: str | None = None,
        parent_conversation_id: str | None = None,
        agent_id: str | None = None,
        runner_id: str | None = None,
        sub_agent_name: str | None = None,
        host_id: str | None = None,
        workspace: str | None = None,
        git_branch: str | None = None,
        terminal_launch_args: list[str] | None = None,
        conversation_id: str | None = None,
        project_id: str | None = None,
        inference_snapshot: dict[str, Any] | None = None,
        labels: dict[str, str] | None = None,
        reasoning_effort: str | None = None,
        model_override: str | None = None,
        cost_control_mode_override: str | None = None,
        subagent_routing_override: str | None = None,
        harness_override: str | None = None,
        side_chat_parent_id: str | None = None,
        acp_session_settings: dict[str, Any] | None = None,  # acp-ext: session-settings
    ) -> Conversation:
        """
        Create a new conversation in the database.

        :param kind: Conversation type. ``"default"`` for
            user-initiated, ``"sub_agent"`` for sub-agent
            execution conversations.
        :param title: Optional title. Phase 4 named sub-agents
            store ``"<type>:<name>"`` so the partial unique
            index enforces ``(parent_conversation_id, title)``
            uniqueness within a parent.
        :param parent_conversation_id: Phase 4 — id of the
            owning parent conversation. ``None`` for top-level.
        :param agent_id: Agent to bind at creation time, e.g.
            ``"ag_abc123"``. ``None`` only for legacy rows or
            callers that cannot bind a conversation.
        :param runner_id: Optional runner binding to persist at
            creation time, e.g. ``"runner_abc123"``. Child
            sub-agent conversations inherit the parent's binding
            through this field so runner dispatch remains explicit
            in store state.
        :param sub_agent_name: For sub-agent sessions, the
            sub-agent type name within the parent's spec tree,
            e.g. ``"summarizer"``. ``None`` for top-level.
        :param host_id: Host that should launch the runner for
            this session, e.g. ``"host_a1b2c3d4..."``. ``None``
            for CLI-initiated sessions.
        :param workspace: Absolute path on disk where the runner
            should start, e.g. ``"/Users/corey/universe/src/foo"``.
            Required when ``host_id`` is set (DB check constraint
            ``ck_conversations_workspace_required_for_host``);
            optional for CLI-launched sessions that record their
            starting cwd for display. The caller passes the
            already-canonicalized realpath from
            ``host.stat`` — this method does no expansion. When a git
            worktree was created, this is the worktree directory path.
        :param git_branch: Git branch checked out in the session's
            worktree, e.g. ``"feature/login"``. Set only when the
            session was created with a server-created worktree;
            ``None`` otherwise. See designs/SESSION_GIT_WORKTREE.md.
        :param terminal_launch_args: Optional pass-through CLI args
            for a native terminal wrapper (claude / codex), e.g.
            ``["--dangerously-skip-permissions"]``. ``None`` leaves
            the column NULL; a list (including ``[]``) is JSON-encoded
            so the runner applies it when it auto-launches the
            terminal.
        :param conversation_id: Optional caller-supplied identifier.
            ``None`` generates a new random id.
        :returns: The newly created :class:`Conversation`.
        :raises NameAlreadyExistsError: If
            ``parent_conversation_id`` is set and a sibling row
            with the same ``title`` already exists.
        :raises IntegrityError: If ``host_id`` is set without
            ``workspace`` (the check constraint catches it).
        :raises ConversationAlreadyExistsError: If a caller-supplied
            ``conversation_id`` is already in use.
        """
        from sqlalchemy.exc import IntegrityError

        from omnigent.stores.conversation_store import (
            ConversationNotFoundError,
            NameAlreadyExistsError,
        )

        now = now_epoch()
        new_id = conversation_id if conversation_id is not None else generate_conversation_id()
        encoded_kind = encode_conversation_kind(kind)
        encoded_terminal_launch_args = (
            json.dumps(terminal_launch_args) if terminal_launch_args is not None else None
        )
        encoded_inference_snapshot = (
            json.dumps(inference_snapshot) if inference_snapshot is not None else None
        )
        encoded_overrides = _encode_session_overrides(
            {
                "reasoning_effort": reasoning_effort,
                "model_override": model_override,
                "cost_control_mode_override": cost_control_mode_override,
                "subagent_routing_override": subagent_routing_override,
                "harness_override": harness_override,
            }
        )
        prepared_labels = _prepare_label_updates(labels) if labels else {}
        try:
            # Get parent's root from AP, then write AP row and Omnigent meta separately.
            root_id = new_id
            if parent_conversation_id is not None:
                with self._conv_session("select_parent_conversation") as ap_sess:
                    parent_row = ap_sess.get(
                        SqlConversation,
                        (current_workspace_id(), parent_conversation_id),
                    )
                    if parent_row is None:
                        raise ConversationNotFoundError(
                            f"parent conversation {parent_conversation_id!r} does not exist"
                        )
                    root_id = parent_row.root_conversation_id
                if inference_snapshot is None:
                    parent_meta = self._get_meta(parent_conversation_id)
                    encoded_inference_snapshot = (
                        parent_meta.inference_snapshot if parent_meta else None
                    )
            _validate_inference_snapshot(encoded_inference_snapshot)
            if parent_conversation_id is not None and not title:
                title = f"untitled:{new_id}"

            def insert_conversation(ap_sess: Session) -> SqlConversation:
                # Application-level (parent, title) uniqueness — there is no DB
                # unique constraint. Only children are scoped; top-level sessions
                # (NULL parent) may reuse titles freely. The SELECT seeks this
                # parent's children via idx_conversations_parent and filters
                # title as a residual. Best-effort: a concurrent same-name create
                # can still race past this check, yielding a duplicate child
                # rather than an error (the common repeat-send path is served by
                # the runner's find-or-create pre-check, so this fires only on a
                # genuine collision).
                if parent_conversation_id is not None:
                    with query_name_scope(
                        "omnigent.conversation_store.select_duplicate_child_title"
                    ):
                        duplicate = ap_sess.execute(
                            select(SqlConversation.id)
                            .where(
                                SqlConversation.workspace_id == current_workspace_id(),
                                SqlConversation.parent_conversation_id == parent_conversation_id,
                                SqlConversation.title == (title or ""),
                            )
                            .limit(1)
                        ).first()
                    if duplicate is not None:
                        raise NameAlreadyExistsError(
                            f"sub-agent name already exists under parent "
                            f"{parent_conversation_id!r}: title={title!r}"
                        )
                row = SqlConversation(
                    id=new_id,
                    created_at=now,
                    updated_at=now,
                    title=title or "",
                    parent_conversation_id=parent_conversation_id,
                    root_conversation_id=root_id,
                    agent_id=agent_id,
                    session_overrides=encoded_overrides,
                )
                ap_sess.add(row)
                if prepared_labels:
                    _upsert_prepared_labels(ap_sess, new_id, prepared_labels, now)
                return row

            _tx = _acp_ext.create_tx(self, acp_session_settings)  # acp-ext: session-settings
            row = _tx.conv(
                self._conv_session_immediate,
                "insert_conversation",
                insert_conversation,
            )

            def insert_metadata(meta_sess: Session) -> SqlConversationMetadata:
                lock_host_for_binding(meta_sess, host_id)
                previous = (
                    meta_sess.get(SqlConversationMetadata, (current_workspace_id(), new_id))
                    if conversation_id is not None
                    else None
                )
                if previous is not None:
                    # ponytail: keep the binding so replacement can resume after a crash.
                    if previous.host_id != host_id:
                        raise OmnigentError(
                            "Incomplete conversation replacement must reuse its host",
                            code=ErrorCode.CONFLICT,
                        )
                    meta_sess.delete(previous)
                    meta_sess.flush()
                meta = SqlConversationMetadata(
                    id=new_id,
                    kind=encoded_kind,
                    runner_id=runner_id,
                    host_id=host_id,
                    sub_agent_name=sub_agent_name,
                    workspace=workspace,
                    git_branch=git_branch,
                    terminal_launch_args=encoded_terminal_launch_args,
                    inference_snapshot=encoded_inference_snapshot,
                    project_id=project_id,
                    side_chat_parent_id=side_chat_parent_id,
                    session_state=_acp_ext.encode_acp_state(acp_session_settings),
                )
                meta_sess.add(meta)
                return meta

            try:
                row, meta = _tx.meta(
                    self._session_immediate,
                    "insert_conversation_metadata",
                    insert_metadata,
                )
            except OmnigentError:
                self._discard_unbound_conversation(new_id)
                raise
            return _to_conversation(row, meta, prepared_labels)
        except IntegrityError as exc:
            # Translate a caller-supplied-id PK collision into a clean exception
            # type. Per-parent title uniqueness is enforced by the SELECT above,
            # not a DB constraint, so only the id PK violation is handled here;
            # other integrity violations (FK, check constraints) re-raise.
            #
            # Detection prefers the PK constraint name (Postgres/MySQL surface it
            # directly), and falls back on SQLite's failed-column signature:
            #   Postgres → "pk_conversations" (repo naming convention; the stock
            #     "conversations_pkey" is kept as a defensive fallback)
            #   MySQL    → duplicate entry ... for key '...PRIMARY'
            #   SQLite   → "conversations.id" (dotted) in the failed-UNIQUE clause.
            msg = str(exc).lower()
            is_id_unique_violation = conversation_id is not None and (
                "pk_conversations" in msg
                or "conversations_pkey" in msg
                or (
                    "duplicate entry" in msg
                    and ("for key 'primary'" in msg or "for key 'conversations.primary'" in msg)
                )
                or ("unique" in msg and "conversations.id" in msg)
            )
            if is_id_unique_violation:
                raise ConversationAlreadyExistsError(
                    f"conversation id {conversation_id!r} already exists"
                ) from exc
            raise

    def _discard_unbound_conversation(self, conversation_id: str) -> None:
        """Undo an unpublished conversation when metadata admission was rejected."""

        def write(session: Session) -> bool:
            keys = list(
                session.scalars(
                    select(SqlConversationLabel.key)
                    .where(
                        SqlConversationLabel.workspace_id == current_workspace_id(),
                        SqlConversationLabel.conversation_id == conversation_id,
                    )
                    .order_by(SqlConversationLabel.key)
                    .limit(_DELETE_LABEL_BATCH_SIZE)
                )
            )
            if keys:
                session.execute(
                    delete(SqlConversationLabel).where(
                        SqlConversationLabel.workspace_id == current_workspace_id(),
                        SqlConversationLabel.conversation_id == conversation_id,
                        SqlConversationLabel.key.in_(keys),
                    )
                )
            else:
                session.execute(
                    delete(SqlConversation).where(
                        SqlConversation.workspace_id == current_workspace_id(),
                        SqlConversation.id == conversation_id,
                    )
                )
            return bool(keys)

        while run_write_transaction(
            self._conv_session_immediate, "discard_unbound_conversation", write
        ):
            pass

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        """
        Fetch a conversation by its unique ID.

        Issues three queries: the conversation row (which carries the agent
        binding + per-session override blob), the Omnigent-DB metadata row, and
        a label fetch on ``conversation_labels``. They run inside a
        :func:`shared_read_scope` so the whole read costs one pool checkout per
        engine — one in single-DB mode, where the metadata table would otherwise
        force a second checkout (and, with ``pool_pre_ping``, a second network
        round trip) for every session read in the product.

        :param conversation_id: Unique conversation identifier,
            e.g. ``"conv_abc123"``.
        :returns: The :class:`Conversation` if found, otherwise
            ``None``.
        """
        with shared_read_scope(), self._conv_session("select_conversation_by_id") as session:
            row = session.get(SqlConversation, (current_workspace_id(), conversation_id))
            if row is None:
                return None
            meta = self._get_meta(conversation_id)
            return _to_conversation(row, meta, _fetch_labels(session, conversation_id))

    def find_conversation_by_external_session_id(
        self,
        external_session_id: str,
    ) -> Conversation | None:
        """Find an existing conversation wrapping one external (harness) session id.

        Matches the ``external_session_id`` column, which both an imported
        transcript and a natively-run session populate, so an import dedupes
        against a prior import and against a native run of the same underlying
        session alike. Returns the earliest-created match when more than one row
        carries the id (the historical duplicate a fixed dedup should collapse).
        """
        with self._session("select_conversation_by_external_session_id") as session:
            ids = list(
                session.execute(
                    select(SqlConversationMetadata.id).where(
                        SqlConversationMetadata.workspace_id == current_workspace_id(),
                        SqlConversationMetadata.external_session_id == external_session_id,
                    )
                ).scalars()
            )
        matches = sorted(
            (c for c in (self.get_conversation(cid) for cid in ids) if c is not None),
            key=lambda c: (c.created_at, c.id),
        )
        return matches[0] if matches else None

    def get_runner_ids(self, conversation_ids: list[str]) -> dict[str, str | None]:
        """
        Single ``SELECT id, runner_id WHERE id IN (...)`` — bulk
        variant of :meth:`get_conversation` for the runner-dot path.
        Missing ids are omitted; ids without a bound runner map to
        ``None``.
        """
        if not conversation_ids:
            return {}
        unique_ids = list(set(conversation_ids))
        with self._session("select_runner_ids") as session:
            rows = session.execute(
                select(SqlConversationMetadata.id, SqlConversationMetadata.runner_id).where(
                    SqlConversationMetadata.workspace_id == current_workspace_id(),
                    SqlConversationMetadata.id.in_(unique_ids),
                )
            ).all()
        return {row.id: row.runner_id for row in rows}

    def get_runner_liveness(self, conversation_id: str) -> tuple[str | None, int | None] | None:
        """Read one session's bound runner and heartbeat from the metadata DB only."""
        with self._session("get_runner_liveness") as session:
            row = session.execute(
                select(
                    SqlConversationMetadata.runner_id,
                    SqlConversationMetadata.runner_last_seen,
                ).where(
                    SqlConversationMetadata.workspace_id == current_workspace_id(),
                    SqlConversationMetadata.id == conversation_id,
                )
            ).one_or_none()
        return (row.runner_id, row.runner_last_seen) if row is not None else None

    def get_session_connectivity(
        self, conversation_ids: list[str]
    ) -> dict[str, SessionConnectivity]:
        """
        Return connectivity fields for a batch of sessions in one query.

        Two bulk ``SELECT`` s — one over ``conversations`` for the
        runner/host binding, one over ``conversation_labels`` for the
        fork-source connectivity marker — instead of the per-id
        ``get_conversation`` + labels fan-out the sidebar online-dot used
        to drive. See the abstract method for the contract.

        :param conversation_ids: Session/conversation IDs to look up,
            e.g. ``["conv_abc123", "conv_def456"]``.
        :returns: Mapping ``conversation_id -> SessionConnectivity``;
            ids without a conversation row are omitted.
        """
        if not conversation_ids:
            return {}
        unique_ids = list(set(conversation_ids))
        # runner_id and host_id are in the Omnigent DB (metadata).
        with self._session("get_session_connectivity") as session:
            meta_rows = session.execute(
                select(
                    SqlConversationMetadata.id,
                    SqlConversationMetadata.runner_id,
                    SqlConversationMetadata.host_id,
                    SqlConversationMetadata.runner_last_seen,
                ).where(
                    SqlConversationMetadata.workspace_id == current_workspace_id(),
                    SqlConversationMetadata.id.in_(unique_ids),
                )
            ).all()
        # Connectivity markers are in the AP DB. Both signal on presence:
        # the fork-source label forces an unbound clone to pick a workspace;
        # the import-source label marks a transcript with no live executor.
        with self._conv_session("get_session_connectivity") as ap_sess:
            label_rows = ap_sess.execute(
                select(
                    SqlConversationLabel.conversation_id,
                    SqlConversationLabel.key,
                    SqlConversationLabel.value,
                ).where(
                    SqlConversationLabel.workspace_id == current_workspace_id(),
                    SqlConversationLabel.conversation_id.in_(unique_ids),
                    SqlConversationLabel.key.in_([FORK_SOURCE_LABEL_KEY, IMPORT_SOURCE_LABEL_KEY]),
                )
            ).all()
        needs_workspace_ids = {
            row.conversation_id for row in label_rows if row.key == FORK_SOURCE_LABEL_KEY
        }
        imported_ids = {
            row.conversation_id for row in label_rows if row.key == IMPORT_SOURCE_LABEL_KEY
        }
        return {
            row.id: SessionConnectivity(
                runner_id=row.runner_id,
                host_id=row.host_id,
                needs_workspace=row.id in needs_workspace_ids,
                imported=row.id in imported_ids,
                runner_last_seen=row.runner_last_seen,
            )
            for row in meta_rows
        }

    def get_session_activity(self, conversation_ids: list[str]) -> dict[str, SessionActivity]:
        """One ``SELECT`` per database for the ids' activity and usage."""
        if not conversation_ids:
            return {}
        unique_ids = list(set(conversation_ids))
        with self._conv_session("get_session_activity") as session:
            updated = session.execute(
                select(SqlConversation.id, SqlConversation.updated_at).where(
                    SqlConversation.workspace_id == current_workspace_id(),
                    SqlConversation.id.in_(unique_ids),
                )
            ).all()
        if not updated:
            return {}
        with self._session("get_session_activity") as session:
            meta_rows = session.execute(
                select(
                    SqlConversationMetadata.id,
                    SqlConversationMetadata.live_status,
                    SqlConversationMetadata.session_usage,
                    SqlConversationMetadata.pending_elicitation_count,
                    SqlConversationMetadata.runner_id,
                ).where(
                    SqlConversationMetadata.workspace_id == current_workspace_id(),
                    SqlConversationMetadata.id.in_([row.id for row in updated]),
                )
            ).all()
        statuses = {row.id: row.live_status for row in meta_rows}
        pending_counts = {row.id: row.pending_elicitation_count for row in meta_rows}
        runner_ids = {row.id: row.runner_id for row in meta_rows}
        costs = {
            row.id: json.loads(row.session_usage).get("total_cost_usd")
            for row in meta_rows
            if row.session_usage
        }
        activity: dict[str, SessionActivity] = {}
        for row in updated:
            status = statuses.get(row.id)
            try:
                live_status = decode_session_live_status(status) if status is not None else None
            except ValueError:
                # A newer replica's status must not drop the rest of the batch.
                live_status = None
            activity[row.id] = SessionActivity(
                updated_at=row.updated_at,
                live_status=live_status,
                total_cost_usd=costs.get(row.id),
                pending_elicitation_count=pending_counts.get(row.id),
                runner_id=runner_ids.get(row.id),
            )
        return activity

    def get_conversations(self, conversation_ids: list[str]) -> dict[str, Conversation]:
        """
        Bulk variant of :meth:`get_conversation` — one ``SELECT ... WHERE
        id IN (...)`` for the rows plus one batched label query, so the
        watch-set rescan costs a constant number of round-trips instead
        of one per id. Missing ids are omitted from the result.

        :param conversation_ids: Conversation ids to fetch,
            e.g. ``["conv_abc123", "conv_def456"]``. Duplicates are
            tolerated; empty input returns ``{}`` without a query.
        :returns: Mapping ``{conversation_id: Conversation}`` for the
            ids that resolved to a row.
        """
        if not conversation_ids:
            return {}
        unique_ids = list(set(conversation_ids))
        with self._conv_session("get_conversations") as session:
            rows = list(
                session.execute(
                    select(SqlConversation).where(
                        SqlConversation.workspace_id == current_workspace_id(),
                        SqlConversation.id.in_(unique_ids),
                    )
                )
                .scalars()
                .all()
            )
            # Batch the labels in the same session so the bulk fetch sees a
            # consistent snapshot and avoids the per-row label fan-out that
            # get_conversation incurs. Build the entities inside the session
            # too — _to_conversation reads ORM columns, which would raise
            # DetachedInstanceError once the session closes.
            labels_by_conv = _fetch_labels_bulk(session, [row.id for row in rows])
        meta_rows: list[SqlConversationMetadata] = []
        if rows:
            row_ids = [r.id for r in rows]
            with self._session("get_conversations") as meta_sess:
                meta_rows = list(
                    meta_sess.execute(
                        select(SqlConversationMetadata).where(
                            SqlConversationMetadata.workspace_id == current_workspace_id(),
                            SqlConversationMetadata.id.in_(row_ids),
                        )
                    )
                    .scalars()
                    .all()
                )
        meta_by_id = {m.id: m for m in meta_rows}
        return {
            row.id: _to_conversation(
                row,
                meta_by_id.get(row.id),
                labels_by_conv.get(row.id, {}),
            )
            for row in rows
        }

    def list_child_conversation_ids_by_parent(
        self,
        parent_conversation_ids: list[str],
    ) -> dict[str, list[str]]:
        """
        Return direct sub-agent child ids grouped by parent conversation.

        A conversation has a parent iff it is a sub-agent (``kind`` is fully
        determined by parent nullness), so filtering on
        ``parent_conversation_id IN (...)`` alone already yields exactly the
        sub-agent children — no metadata ``kind`` lookup needed. This resolves
        as one batched query on the AP ``idx_conversations_parent`` index,
        giving sidebar session-list status roll-up one identity query instead
        of one full child listing per visible parent row.

        :param parent_conversation_ids: Parent conversation ids to
            inspect, e.g. ``["conv_parent1", "conv_parent2"]``.
            Duplicates are tolerated.
        :returns: Mapping from every unique input parent id to direct
            child ids. Parents with no direct sub-agent children, or ids
            that do not exist, map to an empty list.
        """
        unique_ids = list(dict.fromkeys(parent_conversation_ids))
        result: dict[str, list[str]] = {parent_id: [] for parent_id in unique_ids}
        if not unique_ids:
            return result

        with self._conv_session("list_child_conversation_ids_by_parent") as ap_sess:
            rows = ap_sess.execute(
                select(SqlConversation.parent_conversation_id, SqlConversation.id)
                .where(SqlConversation.workspace_id == current_workspace_id())
                .where(SqlConversation.parent_conversation_id.in_(unique_ids))
                .order_by(
                    SqlConversation.parent_conversation_id,
                    desc(SqlConversation.created_at),
                    desc(self._tiebreaker_col),
                )
            ).all()
        for parent_id, child_id in rows:
            if parent_id is not None:
                result[parent_id].append(child_id)
        return result

    def list_child_conversation_ids_page(
        self,
        parent_conversation_id: str,
        *,
        after: tuple[int, str] | None = None,
        limit: int = 128,
    ) -> list[tuple[str, int]]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        stmt = select(SqlConversation.id, SqlConversation.created_at).where(
            SqlConversation.workspace_id == current_workspace_id(),
            SqlConversation.parent_conversation_id == parent_conversation_id,
        )
        if after is not None:
            stmt = stmt.where(tuple_(SqlConversation.created_at, SqlConversation.id) < after)
        with self._conv_session("list_child_conversation_ids_page") as ap_sess:
            return [
                (child_id, created_at)
                for child_id, created_at in ap_sess.execute(
                    stmt.order_by(
                        desc(SqlConversation.created_at), desc(SqlConversation.id)
                    ).limit(limit)
                ).all()
            ]

    def list_side_chat_ids(
        self,
        parent_id: str,
        *,
        after: str | None = None,
        limit: int = 100,
    ) -> list[str]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        meta = SqlConversationMetadata
        stmt = select(meta.id).where(
            meta.workspace_id == current_workspace_id(),
            meta.side_chat_parent_id == parent_id,
        )
        if after is not None:
            stmt = stmt.where(meta.id > after)
        with self._session("list_side_chat_ids") as session:
            return list(session.scalars(stmt.order_by(meta.id).limit(limit)))

    def set_labels(
        self,
        conversation_id: str,
        updates: dict[str, str],
        updated_at: int | None = None,
    ) -> None:
        """
        Upsert guardrails labels on a conversation.

        Single-transaction batched UPSERT — either every key
        lands or none do (POLICIES.md §6.3). The dialect-aware
        path dispatches to ``INSERT ... ON CONFLICT`` on
        SQLite / PostgreSQL; other dialects fall back to
        SELECT-then-INSERT/UPDATE inside the same transaction.
        Empty updates is a no-op.

        :param conversation_id: The conversation to update,
            e.g. ``"conv_abc123"``.
        :param updates: Mapping from label key to new value.
            Example: ``{"integrity": "0"}``. Empty dict
            returns immediately without opening a transaction.
        :param updated_at: Caller-supplied timestamp
            (``None`` → current wall-clock). See the abstract
            method docstring for why callers may want to
            pass their own.
        """
        if not updates:
            return
        stamp = updated_at if updated_at is not None else now_epoch()
        stable_updates = dict(updates)

        def write(session: Session) -> None:
            _upsert_labels(session, conversation_id, stable_updates, stamp)

        run_write_transaction(self._conv_session_immediate, "set_labels", write)

    def set_session_state(
        self,
        conversation_id: str,
        state: dict[str, Any],
    ) -> None:
        """
        Persist policy session state while preserving the reserved Plan key.

        Writes the encoded object to conversation metadata. The internal Plan
        snapshot is retained but never exposed through the caller's *state*.

        :param conversation_id: The conversation to update,
            e.g. ``"conv_abc123"``.
        :param state: The complete session-state dict to persist.
        """

        def write(session: Session) -> None:
            q = select(SqlConversationMetadata).where(
                SqlConversationMetadata.workspace_id == current_workspace_id(),
                SqlConversationMetadata.id == conversation_id,
            )
            if self._meta_supports_for_update:
                q = q.with_for_update()
            meta = session.scalars(q).first()
            if meta is not None:
                meta.session_state = _acp_ext.merge_encoded_state(
                    meta.session_state, state, _decode_session_state_private, _encode_session_state
                )

        run_write_transaction(self._session_immediate, "set_session_state", write)

    def get_acp_session_settings(self, conversation_id: str) -> dict[str, Any] | None:
        meta = self._get_meta(conversation_id)  # acp-ext: session-settings
        return _acp_ext.decode_acp_settings(meta.session_state) if meta else None

    def register_session_action_origin(
        self,
        conversation_id: str,
        token: str,
        origin: dict[str, Any],
    ) -> None:
        """Store a bounded server-captured origin privately before forwarding."""
        if not token or len(token) > 256:
            raise ValueError("session action origin token is malformed")
        if not isinstance(origin, dict):
            raise TypeError("session action origin must be an object")
        stable_origin = dict(origin)
        if any(
            key in stable_origin
            for key in (
                "bound_at",
                "bound_credential_principal",
                "bound_context_generation",
                "bound_runner_id",
                "bound_harness_generation",
                "children",
            )
        ):
            raise ValueError("session action origin contains reserved binding fields")
        _validate_session_action_origins({token: stable_origin})

        def write(session: Session) -> None:
            q = select(SqlConversationMetadata).where(
                SqlConversationMetadata.workspace_id == current_workspace_id(),
                SqlConversationMetadata.id == conversation_id,
            )
            if self._meta_supports_for_update:
                q = q.with_for_update()
            meta = session.scalars(q).first()
            if meta is None:
                raise ConversationNotFoundError(conversation_id)
            state, todos, origins = _decode_session_state_private(meta.session_state)
            existing = origins.get(token)
            if existing is not None:
                if existing != stable_origin:
                    raise ValueError("session action origin token was rebound")
                return
            origin_runner = stable_origin.get("runner_id")
            active_runner_id = (
                meta.runner_id
                if isinstance(meta.runner_id, str) and meta.runner_id
                else (origin_runner if isinstance(origin_runner, str) and origin_runner else None)
            )
            now = int(time.time())
            _prune_stale_session_action_origins(
                state,
                origins,
                conversation_id=conversation_id,
                active_runner_id=active_runner_id,
                now=now,
                under_pressure=False,
                protected_tokens={token},
            )
            origins[token] = stable_origin
            try:
                meta.session_state = _encode_session_state(state, todos, origins)
            except SessionActionOriginCapacityError:
                pruned = _prune_stale_session_action_origins(
                    state,
                    origins,
                    conversation_id=conversation_id,
                    active_runner_id=active_runner_id,
                    now=now,
                    under_pressure=True,
                    allow_legacy_unbound_eviction=(
                        bool(active_runner_id)
                        and _valid_origin_timestamp(stable_origin.get("registered_at")) is not None
                    ),
                    protected_tokens={token},
                )
                if not pruned:
                    raise
                meta.session_state = _encode_session_state(state, todos, origins)

        run_write_transaction(self._session_immediate, "register_session_action_origin", write)

    def bind_session_action_origin(
        self,
        conversation_id: str,
        token: str,
        runner_id: str,
        runner_generation: str,
        credential_principal: str,
        *,
        context_generation: str | None = None,
    ) -> dict[str, Any] | None:
        """Bind an origin to its live generation and authenticated credential principal."""
        if (
            not token
            or len(token) > 256
            or not runner_id
            or not runner_generation
            or not credential_principal
            or (
                context_generation is not None
                and (not context_generation or len(context_generation) > 256)
            )
        ):
            return None

        def write(session: Session) -> dict[str, Any] | None:
            q = select(SqlConversationMetadata).where(
                SqlConversationMetadata.workspace_id == current_workspace_id(),
                SqlConversationMetadata.id == conversation_id,
            )
            if self._meta_supports_for_update:
                q = q.with_for_update()
            meta = session.scalars(q).first()
            if meta is None:
                return None
            state, todos, origins = _decode_session_state_private(meta.session_state)
            origin = origins.get(token)
            if origin is None or origin.get("runner_id") != runner_id:
                return None
            bound_runner = origin.get("bound_runner_id")
            bound_generation = origin.get("bound_harness_generation")
            bound_principal = origin.get("bound_credential_principal")
            if (
                bound_runner is not None
                or bound_generation is not None
                or bound_principal is not None
            ):
                if (
                    bound_runner != runner_id
                    or bound_generation != runner_generation
                    or bound_principal != credential_principal
                ):
                    return None
                previous_context_generation = origin.get("bound_context_generation")
                if (
                    context_generation is not None
                    and previous_context_generation is not None
                    and previous_context_generation != context_generation
                ):
                    return None
                if context_generation is not None and previous_context_generation is None:
                    origin["bound_context_generation"] = context_generation
                    origins[token] = origin
                    try:
                        meta.session_state = _encode_session_state(state, todos, origins)
                    except SessionActionOriginCapacityError:
                        pruned = _prune_stale_session_action_origins(
                            state,
                            origins,
                            conversation_id=conversation_id,
                            active_runner_id=runner_id,
                            now=int(time.time()),
                            live_generation=runner_generation,
                            under_pressure=True,
                            allow_legacy_unbound_eviction=(
                                _valid_origin_timestamp(origin.get("registered_at")) is not None
                            ),
                            protected_tokens={token},
                        )
                        if not pruned:
                            raise
                        meta.session_state = _encode_session_state(state, todos, origins)
                return dict(origin)
            now = int(time.time())
            origin["bound_runner_id"] = runner_id
            origin["bound_harness_generation"] = runner_generation
            origin["bound_credential_principal"] = credential_principal
            origin["bound_at"] = now
            if context_generation is not None:
                origin["bound_context_generation"] = context_generation
            origins[token] = origin
            try:
                meta.session_state = _encode_session_state(state, todos, origins)
            except SessionActionOriginCapacityError:
                pruned = _prune_stale_session_action_origins(
                    state,
                    origins,
                    conversation_id=conversation_id,
                    active_runner_id=runner_id,
                    now=now,
                    live_generation=runner_generation,
                    under_pressure=True,
                    allow_legacy_unbound_eviction=(
                        _valid_origin_timestamp(origin.get("registered_at")) is not None
                    ),
                    protected_tokens={token},
                )
                if not pruned:
                    raise
                meta.session_state = _encode_session_state(state, todos, origins)
            return dict(origin)

        return run_write_transaction(self._session_immediate, "bind_session_action_origin", write)

    def get_session_action_origin(self, conversation_id: str, token: str) -> dict[str, Any] | None:
        """Read one private origin record; public conversation reads omit it."""
        with self._session("get_session_action_origin") as session:
            meta = session.get(SqlConversationMetadata, (current_workspace_id(), conversation_id))
            if meta is None:
                return None
            _state, _todos, origins = _decode_session_state_private(meta.session_state)
            origin = origins.get(token)
            return dict(origin) if origin is not None else None

    def bind_session_action_origin_child(
        self,
        conversation_id: str,
        token: str,
        runner_id: str,
        runner_generation: str,
        credential_principal: str,
        child_key: str,
        child_id: str,
        *,
        native_epoch: str | None = None,
        native_session_id: str | None = None,
        parent_native_session_id: str | None = None,
        context_generation: str | None = None,
    ) -> bool:
        """Bind an exact ACP child to an authenticated parent origin."""
        if (
            not token
            or len(token) > 256
            or not runner_id
            or not runner_generation
            or not credential_principal
            or not child_key
            or len(child_key) > 512
            or not child_id
            or len(child_id) > 256
        ):
            return False
        association_scope = (
            native_epoch,
            native_session_id,
            parent_native_session_id,
            context_generation,
        )
        if any(value is not None for value in association_scope) and not all(
            isinstance(value, str) and value for value in association_scope
        ):
            return False

        def write(session: Session) -> bool:
            workspace_id = current_workspace_id()
            child = session.get(SqlConversation, (workspace_id, child_id))
            if child is None or child.root_conversation_id != conversation_id:
                return False
            if native_epoch is None:
                if child.parent_conversation_id != conversation_id:
                    return False
            else:
                target_association = session.get(
                    SqlAcpSessionAssociation,
                    (
                        workspace_id,
                        conversation_id,
                        native_epoch,
                        native_session_id,
                    ),
                )
                parent_association = session.get(
                    SqlAcpSessionAssociation,
                    (
                        workspace_id,
                        conversation_id,
                        native_epoch,
                        parent_native_session_id,
                    ),
                )
                if (
                    target_association is None
                    or parent_association is None
                    or target_association.conversation_id != child_id
                    or target_association.parent_native_session_id != parent_native_session_id
                    or target_association.context_generation != context_generation
                    or parent_association.context_generation != context_generation
                    or parent_association.conversation_id != child.parent_conversation_id
                    or parent_association.root_conversation_id != conversation_id
                ):
                    return False
            label = session.get(
                SqlConversationLabel,
                (workspace_id, child_id, ACP_SUBAGENT_ID_LABEL_KEY),
            )
            if label is None or label.value != child_key:
                return False

            q = select(SqlConversationMetadata).where(
                SqlConversationMetadata.workspace_id == workspace_id,
                SqlConversationMetadata.id == conversation_id,
            )
            if self._meta_supports_for_update:
                q = q.with_for_update()
            meta = session.scalars(q).first()
            if meta is None:
                return False
            state, todos, origins = _decode_session_state_private(meta.session_state)
            origin = origins.get(token)
            if (
                origin is None
                or origin.get("runner_id") != runner_id
                or origin.get("bound_runner_id") != runner_id
                or origin.get("bound_harness_generation") != runner_generation
                or origin.get("bound_credential_principal") != credential_principal
                or origin.get("session_id") != conversation_id
                or origin.get("workspace_id") != workspace_id
            ):
                return False
            children = origin.setdefault("children", {})
            if not isinstance(children, dict):
                return False
            existing = children.get(child_key)
            if existing is not None:
                if existing != child_id:
                    return False
                if context_generation is None:
                    return True
                contexts = origin.get("child_context_generations")
                return isinstance(contexts, dict) and contexts.get(child_key) == context_generation
            children[child_key] = child_id
            if context_generation is not None:
                contexts = origin.setdefault("child_context_generations", {})
                if not isinstance(contexts, dict):
                    return False
                contexts[child_key] = context_generation
            origins[token] = origin
            meta.session_state = _encode_session_state(state, todos, origins)
            return True

        return run_write_transaction(
            self._session_immediate, "bind_session_action_origin_child", write
        )

    def list_session_action_origins(self, conversation_id: str) -> dict[str, dict[str, Any]]:
        """Return detached copies of all private origins for one parent session."""
        with self._session("list_session_action_origins") as session:
            meta = session.get(SqlConversationMetadata, (current_workspace_id(), conversation_id))
            if meta is None:
                return {}
            _state, _todos, origins = _decode_session_state_private(meta.session_state)
            return json.loads(json.dumps(origins))

    def release_session_action_origin(
        self,
        conversation_id: str,
        token: str,
        runner_id: str,
        runner_generation: str | None,
        credential_principal: str,
    ) -> bool:
        """Release only the exact settled runner generation and credential principal."""

        def write(session: Session) -> bool:
            q = select(SqlConversationMetadata).where(
                SqlConversationMetadata.workspace_id == current_workspace_id(),
                SqlConversationMetadata.id == conversation_id,
            )
            if self._meta_supports_for_update:
                q = q.with_for_update()
            meta = session.scalars(q).first()
            if meta is None:
                return False
            state, todos, origins = _decode_session_state_private(meta.session_state)
            origin = origins.get(token)
            if origin is None or origin.get("runner_id") != runner_id:
                return False
            bound_runner = origin.get("bound_runner_id")
            bound_generation = origin.get("bound_harness_generation")
            bound_principal = origin.get("bound_credential_principal")
            if runner_generation is None:
                if (
                    bound_runner is not None
                    or bound_generation is not None
                    or bound_principal is not None
                ):
                    return False
            elif (
                bound_runner != runner_id
                or bound_generation != runner_generation
                or bound_principal != credential_principal
            ):
                return False
            if runner_generation is not None:
                _record_released_session_action_origin(state, conversation_id, token, origin)
            del origins[token]
            meta.session_state = _encode_session_state(
                state, todos, origins, validate_origin_limits=False
            )
            return True

        return run_write_transaction(
            self._session_immediate, "release_session_action_origin", write
        )

    def get_released_session_action_origin(
        self, conversation_id: str, token: str
    ) -> dict[str, Any] | None:
        """Read one bounded released-origin verification receipt."""
        with self._session("get_released_session_action_origin") as session:
            meta = session.get(SqlConversationMetadata, (current_workspace_id(), conversation_id))
            if meta is None or not meta.session_state:
                return None
            state, _todos, _origins = _decode_session_state_private(meta.session_state)
            raw_released = state.get(_acp_ext.ACP_RELEASED_ORIGINS_STATE_KEY)
            if not isinstance(raw_released, dict):
                return None
            record = raw_released.get(token)
            return dict(record) if isinstance(record, dict) else None

    def list_released_session_action_origins(
        self, conversation_id: str
    ) -> dict[str, dict[str, Any]]:
        """Return detached copies of all bounded released-origin receipts for one session."""
        with self._session("list_released_session_action_origins") as session:
            meta = session.get(SqlConversationMetadata, (current_workspace_id(), conversation_id))
            if meta is None or not meta.session_state:
                return {}
            state, _todos, _origins = _decode_session_state_private(meta.session_state)
            raw_released = state.get(_acp_ext.ACP_RELEASED_ORIGINS_STATE_KEY)
            if not isinstance(raw_released, dict):
                return {}
            return {
                rel_token: dict(rel_record)
                for rel_token, rel_record in raw_released.items()
                if isinstance(rel_token, str) and isinstance(rel_record, dict)
            }

    def set_session_usage(
        self,
        conversation_id: str,
        usage: dict[str, Any],
    ) -> None:
        """
        Persist the cumulative LLM token usage for a conversation.

        Serializes *usage* as JSON and writes it to the
        ``session_usage`` column on the ``conversations`` table.

        :param conversation_id: The conversation to update,
            e.g. ``"conv_abc123"``.
        :param usage: The complete usage dict to persist, e.g.
            ``{"input_tokens": 1500, "output_tokens": 350,
            "total_tokens": 1850}``. May carry a nested ``"by_model"``
            sub-dict (per-model token/cost buckets), hence ``Any``.
        """
        import json

        encoded_usage = json.dumps(usage)

        def write(session: Session) -> None:
            session.execute(
                update(SqlConversationMetadata)
                .where(
                    SqlConversationMetadata.workspace_id == current_workspace_id(),
                    SqlConversationMetadata.id == conversation_id,
                )
                .values(session_usage=encoded_usage)
            )

        run_write_transaction(self._session_immediate, "set_session_usage", write)

    def set_session_todos(
        self,
        conversation_id: str,
        todos: list[dict[str, Any]],
    ) -> bool:
        """Store a validated Plan snapshot in metadata; empty clears it.

        :returns: ``False`` when the metadata row no longer exists, else ``True``.
        """
        validated = validate_session_todos(todos)

        def write(session: Session) -> bool:
            q = select(SqlConversationMetadata).where(
                SqlConversationMetadata.workspace_id == current_workspace_id(),
                SqlConversationMetadata.id == conversation_id,
            )
            if self._meta_supports_for_update:
                q = q.with_for_update()
            meta = session.scalars(q).first()
            if meta is None:
                return False
            state, _previous, origins = _decode_session_state_private(meta.session_state)
            meta.session_state = _encode_session_state(state, validated, origins)
            return True

        return run_write_transaction(self._session_immediate, "set_session_todos", write)

    def _lock_session_family(self, session: Session, family_id: str) -> SqlPreference:
        """Keep the family lock after its original session is deleted."""
        # ponytail: one retained lock per family; reclaim only with
        # coordinated deletion and admission across split databases.
        from sqlalchemy.dialects.mysql import insert as mysql_insert
        from sqlalchemy.dialects.postgresql import insert as pg_insert
        from sqlalchemy.dialects.sqlite import insert as sqlite_insert

        values = {
            "workspace_id": current_workspace_id(),
            "user_id": "__session_families__",
            "key": family_id,
            "value": "{}",
        }
        dialect = self._engine.dialect.name
        if dialect == "mysql":
            statement = (
                mysql_insert(SqlPreference).values(**values).on_duplicate_key_update(key=family_id)
            )
        elif dialect == "sqlite":
            statement = sqlite_insert(SqlPreference).values(**values).on_conflict_do_nothing()
        else:
            statement = pg_insert(SqlPreference).values(**values).on_conflict_do_nothing()
        session.execute(statement)
        return session.execute(
            select(SqlPreference)
            .where(
                SqlPreference.workspace_id == current_workspace_id(),
                SqlPreference.user_id == "__session_families__",
                SqlPreference.key == family_id,
            )
            .with_for_update()
        ).scalar_one()

    def _family_member_ids(self, session: Session, family_id: str) -> list[str]:
        ids = list(
            session.scalars(
                select(SqlConversationMetadata.id)
                .where(
                    SqlConversationMetadata.workspace_id == current_workspace_id(),
                    SqlConversationMetadata.family_id == family_id,
                )
                .order_by(SqlConversationMetadata.id)
                .limit(MAX_SESSION_FAMILY_MEMBERS + 1)
            )
        )
        if len(ids) > MAX_SESSION_FAMILY_MEMBERS:
            raise OmnigentError("Session family is too large", code=ErrorCode.CONFLICT)
        return ids

    def get_session_family(self, session_id: str) -> list[Conversation]:
        source = self.get_conversation(session_id)
        if source is None:
            return []
        family_id = source.family_id
        if family_id is None:
            return [source]
        return self.get_session_families([family_id])[family_id]

    def get_session_families(self, family_ids: list[str]) -> dict[str, list[Conversation]]:
        families: dict[str, list[Conversation]] = {family_id: [] for family_id in family_ids}
        if not families:
            return families
        for family_batch in batched(families, _FAMILY_READ_BATCH_SIZE):
            with self._session("read_session_families") as session:
                rows = session.execute(
                    select(SqlConversationMetadata.id, SqlConversationMetadata.family_id)
                    .where(
                        SqlConversationMetadata.workspace_id == current_workspace_id(),
                        SqlConversationMetadata.family_id.in_(family_batch),
                    )
                    .order_by(SqlConversationMetadata.family_id, SqlConversationMetadata.id)
                    .limit(len(family_batch) * MAX_SESSION_FAMILY_MEMBERS + 1)
                ).all()
            members = self.get_conversations([row.id for row in rows])
            for row in rows:
                if row.id in members:
                    families[row.family_id].append(members[row.id])
        for family_id, family in families.items():
            if len(family) > MAX_SESSION_FAMILY_MEMBERS:
                raise OmnigentError("Session family is too large", code=ErrorCode.CONFLICT)
            family.sort(key=lambda member: (member.created_at, member.id != family_id, member.id))
        return families

    def add_new_sibling(self, source_id: str, session_id: str, *, user_id: str | None) -> None:
        source = self.get_conversation(source_id)
        if source is None:
            raise ConversationNotFoundError(source_id)
        family_id = source.family_id or source.id
        pin_key = pinned_label_key(user_id)
        family_pin_key = family_pinned_label_key(user_id)

        def copy_labels(
            labels_session: Session,
            member_ids: list[str],
            *,
            label_source_id: str,
            promote_pin: bool,
            project_id: str | None,
        ) -> None:
            source_labels = _fetch_labels(
                labels_session, label_source_id, keys=(PROJECT_LABEL_KEY, pin_key, family_pin_key)
            )
            updates: dict[str, str] = {}
            if project_id is None and PROJECT_LABEL_KEY in source_labels:
                updates[PROJECT_LABEL_KEY] = source_labels[PROJECT_LABEL_KEY]
            else:
                labels_session.execute(
                    delete(SqlConversationLabel).where(
                        SqlConversationLabel.workspace_id == current_workspace_id(),
                        SqlConversationLabel.conversation_id.in_(member_ids),
                        SqlConversationLabel.key == PROJECT_LABEL_KEY,
                    )
                )
            if promote_pin and pin_key in source_labels:
                updates[family_pin_key] = source_labels[pin_key]
                labels_session.execute(
                    delete(SqlConversationLabel).where(
                        SqlConversationLabel.workspace_id == current_workspace_id(),
                        SqlConversationLabel.conversation_id == label_source_id,
                        SqlConversationLabel.key == pin_key,
                    )
                )
            elif family_pin_key in source_labels:
                updates[family_pin_key] = source_labels[family_pin_key]
            if updates:
                for member_id in member_ids:
                    _upsert_prepared_labels(labels_session, member_id, updates, now_epoch())

        def write(session: Session) -> None:
            family_lock = self._lock_session_family(session, family_id)
            source_meta = session.get(
                SqlConversationMetadata, (current_workspace_id(), source_id), with_for_update=True
            )
            target_meta = session.get(
                SqlConversationMetadata, (current_workspace_id(), session_id)
            )
            if source_meta is None or target_meta is None:
                raise ConversationNotFoundError(source_id if source_meta is None else session_id)
            with self._profile_label_session(session) as labels_session:
                source_row = labels_session.get(
                    SqlConversation, (current_workspace_id(), source_id), with_for_update=True
                )
                target_row = labels_session.get(
                    SqlConversation, (current_workspace_id(), session_id), with_for_update=True
                )
                if (
                    source_row is None
                    or target_row is None
                    or source_row.archived
                    or source_row.parent_conversation_id is not None
                    or target_row.parent_conversation_id is not None
                    or target_meta.family_id is not None
                    or (source_meta.family_id or source_id) != family_id
                ):
                    raise OmnigentError(
                        "Sibling source is no longer available", code=ErrorCode.CONFLICT
                    )
                members = self._family_member_ids(session, family_id)
                if source_meta.family_id is None and members:
                    raise OmnigentError(
                        "This session ID is still used by another family",
                        code=ErrorCode.CONFLICT,
                    )
                if len(set(members) | {source_id, session_id}) > MAX_SESSION_FAMILY_MEMBERS:
                    raise OmnigentError(
                        f"A family supports up to {MAX_SESSION_FAMILY_MEMBERS} sessions",
                        code=ErrorCode.INVALID_INPUT,
                    )
                if self._conv_engine is self._engine:
                    copy_labels(
                        labels_session,
                        [source_id, session_id],
                        label_source_id=source_id,
                        promote_pin=source_meta.family_id is None,
                        project_id=source_meta.project_id,
                    )
            if self._conv_engine is not self._engine and source_meta.family_id is None:
                family_lock.value = "pending_initial_labels"
            target_meta.project_id = source_meta.project_id
            source_meta.family_id = family_id
            target_meta.family_id = family_id

        run_write_transaction(self._session_immediate, "create_sibling_membership", write)
        if self._conv_engine is not self._engine:
            # Commit membership before moving pins in a separate database.
            def finish_labels(session: Session) -> None:
                family_lock = self._lock_session_family(session, family_id)
                source_meta = session.get(
                    SqlConversationMetadata, (current_workspace_id(), source_id)
                )
                members = self._family_member_ids(session, family_id)
                if source_meta is None or source_id not in members or session_id not in members:
                    raise OmnigentError(
                        "Sibling source is no longer available", code=ErrorCode.CONFLICT
                    )
                initialize_labels = family_lock.value == "pending_initial_labels"
                with self._profile_label_session(session) as labels_session:
                    copy_labels(
                        labels_session,
                        members if initialize_labels else [session_id],
                        label_source_id=family_id if initialize_labels else source_id,
                        promote_pin=initialize_labels,
                        project_id=source_meta.project_id,
                    )
                # Clear only after the separate label transaction commits.
                family_lock.value = "{}"

            run_write_transaction(self._session_immediate, "copy_sibling_labels", finish_labels)

    def set_family_pin(self, session_id: str, value: str, *, user_id: str | None) -> None:
        value = _prepare_label_updates({PINNED_LABEL_KEY: value})[PINNED_LABEL_KEY]
        source = self.get_conversation(session_id)
        if source is None or source.family_id is None:
            raise OmnigentError("Session has no family", code=ErrorCode.INVALID_INPUT)
        family_id = source.family_id
        key = family_pinned_label_key(user_id)

        def write(session: Session) -> None:
            self._lock_session_family(session, family_id)
            ids = self._family_member_ids(session, family_id)
            with self._profile_label_session(session) as labels_session:
                self._require_family_representative(labels_session, ids, session_id, family_id)
                if value:
                    for member_id in ids:
                        _upsert_prepared_labels(
                            labels_session, member_id, {key: value}, now_epoch()
                        )
                else:
                    labels_session.execute(
                        delete(SqlConversationLabel).where(
                            SqlConversationLabel.workspace_id == current_workspace_id(),
                            SqlConversationLabel.conversation_id.in_(ids),
                            SqlConversationLabel.key == key,
                        )
                    )

        run_write_transaction(self._session_immediate, "pin_session_family", write)

    def _require_family_representative(
        self, session: Session, ids: list[str], source_id: str, family_id: str
    ) -> None:
        representative = session.scalar(
            select(SqlConversation.id)
            .where(
                SqlConversation.workspace_id == current_workspace_id(),
                SqlConversation.id.in_(ids),
            )
            .order_by(
                SqlConversation.archived,
                SqlConversation.created_at,
                case((SqlConversation.id == family_id, 0), else_=1),
                SqlConversation.id,
            )
            .limit(1)
            .with_for_update()
        )
        if representative != source_id:
            raise OmnigentError(
                "Only the family representative can move or pin the family",
                code=ErrorCode.CONFLICT,
            )

    def set_conversation_project(
        self,
        conversation_id: str,
        project_id: str | None,
    ) -> bool:
        """
        File a conversation into a first-class project (or unfile it).

        Sets ``omnigent_conversation_metadata.project_id``. ``None`` unfiles the
        session. The first-class counterpart to moving a session between
        ``omni_project`` labels.

        :param conversation_id: The conversation to update, e.g. ``"conv_abc"``.
        :param project_id: The project id to file under, or ``None`` to unfile.
        :returns: ``True`` if a metadata row was updated; ``False`` if the
            conversation has no metadata row.
        """

        source = self.get_conversation(conversation_id)
        if source is None:
            return False
        if source.family_id is None:

            def move_standalone(session: Session) -> bool:
                result = session.execute(
                    update(SqlConversationMetadata)
                    .where(
                        SqlConversationMetadata.workspace_id == current_workspace_id(),
                        SqlConversationMetadata.id == conversation_id,
                        SqlConversationMetadata.family_id.is_(None),
                    )
                    .values(project_id=project_id)
                )
                if not cast(_RowCountResult, result).rowcount:
                    if (
                        session.get(
                            SqlConversationMetadata, (current_workspace_id(), conversation_id)
                        )
                        is None
                    ):
                        return False
                    raise OmnigentError("Session family changed", code=ErrorCode.CONFLICT)
                return True

            return run_write_transaction(self._session_immediate, "move_session", move_standalone)
        family_id = source.family_id

        def family_members(session: Session) -> list[str]:
            meta = session.get(SqlConversationMetadata, (current_workspace_id(), conversation_id))
            if meta is None or meta.family_id is None:
                return []
            if meta.family_id != family_id:
                raise OmnigentError("Session family changed", code=ErrorCode.CONFLICT)
            return self._family_member_ids(session, family_id)

        def clear_legacy_labels(labels_session: Session, ids: list[str]) -> None:
            labels_session.execute(
                delete(SqlConversationLabel).where(
                    SqlConversationLabel.workspace_id == current_workspace_id(),
                    SqlConversationLabel.conversation_id.in_(ids),
                    SqlConversationLabel.key == PROJECT_LABEL_KEY,
                )
            )

        def write(session: Session) -> bool:
            self._lock_session_family(session, family_id)
            ids = family_members(session)
            with self._profile_label_session(session) as labels_session:
                if ids:
                    self._require_family_representative(
                        labels_session, ids, conversation_id, family_id
                    )
                    if self._conv_engine is self._engine:
                        clear_legacy_labels(labels_session, ids)
                else:
                    ids = [conversation_id]
            result = session.execute(
                update(SqlConversationMetadata)
                .where(
                    SqlConversationMetadata.workspace_id == current_workspace_id(),
                    SqlConversationMetadata.id.in_(ids),
                )
                .values(project_id=project_id)
            )
            return cast(_RowCountResult, result).rowcount > 0

        changed = run_write_transaction(self._session_immediate, "move_session_family", write)
        if changed and self._conv_engine is not self._engine:
            # Commit filing before deleting the only legacy copy in another database.
            def clear_labels(session: Session) -> None:
                self._lock_session_family(session, family_id)
                ids = family_members(session)
                if ids:
                    with self._profile_label_session(session) as labels_session:
                        clear_legacy_labels(labels_session, ids)

            run_write_transaction(
                self._session_immediate, "clear_family_project_labels", clear_labels
            )
        return changed

    def increment_session_usage(
        self,
        conversation_id: str,
        delta: dict[str, Any],
        *,
        allow_cost_reconciliation: bool = False,
    ) -> dict[str, Any]:
        """
        Atomically increment the session usage for one conversation.

        Runs the read-modify-write in a single database transaction, serialising
        concurrent writers via two complementary mechanisms:

        - **PostgreSQL / MySQL / MariaDB**: ``SELECT … FOR UPDATE`` acquires an
          exclusive row lock for the duration of the transaction; a concurrent
          second writer blocks until this one commits.
        - **SQLite**: the session is opened with ``BEGIN IMMEDIATE``
          (``self._session_immediate``), which acquires SQLite's write lock
          *before* the first read. A plain ``SELECT``-then-``UPDATE`` in a
          deferred transaction would expose concurrent writers to
          ``SQLITE_BUSY_SNAPSHOT`` because each writer takes a read snapshot
          first; ``BEGIN IMMEDIATE`` prevents that by serialising at lock
          acquisition time.

        :param conversation_id: The conversation to update.
        :param delta: Usage increments (see
            :meth:`ConversationStore.increment_session_usage`).
        :returns: The updated ``session_usage`` dict.
        """
        import json

        from omnigent.stores.conversation_store import apply_session_usage_delta

        def write(session: Session) -> dict[str, Any]:
            q = select(SqlConversationMetadata).where(
                SqlConversationMetadata.workspace_id == current_workspace_id(),
                SqlConversationMetadata.id == conversation_id,
            )
            if self._meta_supports_for_update:
                q = q.with_for_update()
            meta = session.scalars(q).first()
            current: dict[str, Any] = (
                dict(json.loads(meta.session_usage)) if meta and meta.session_usage else {}
            )
            apply_session_usage_delta(
                current, delta, allow_cost_reconciliation=allow_cost_reconciliation
            )
            session.execute(
                update(SqlConversationMetadata)
                .where(
                    SqlConversationMetadata.workspace_id == current_workspace_id(),
                    SqlConversationMetadata.id == conversation_id,
                )
                .values(session_usage=json.dumps(current))
            )
            return current

        return run_write_transaction(
            self._session_immediate,
            "increment_session_usage",
            write,
        )

    def add_daily_cost(
        self,
        user_id: str,
        day_utc: str,
        delta_usd: float,
        *,
        allow_reconciliation: bool = False,
    ) -> None:
        """
        Atomically add *delta_usd* to a user's spend for one UTC day.

        Dialect-aware: SQLite and PostgreSQL both support
        ``INSERT ... ON CONFLICT ... DO UPDATE``, used here for a true
        atomic increment (``cost_usd = cost_usd + :delta``) so
        concurrent turns never lose updates. Other dialects fall back
        to a SELECT-then-INSERT/UPDATE inside the same transaction.
        ``delta_usd <= 0`` is a no-op unless *allow_reconciliation* is
        ``True`` (server-side reconciliation of a lower authoritative
        turn-end cost against an existing daily row, clamped at ``0.0``).

        :param user_id: The user the cost is attributed to (session
            creator), e.g. ``"alice@example.com"``.
        :param day_utc: UTC day as ``"YYYY-MM-DD"``, e.g.
            ``"2026-06-05"``.
        :param delta_usd: USD amount to add; ``<= 0`` is a no-op unless
            *allow_reconciliation* is ``True``.
        :param allow_reconciliation: Allow a finite negative adjustment
            on an existing daily cost row when reconciling turn-end cost.
        """
        import math

        if not math.isfinite(delta_usd) or delta_usd == 0:
            return
        if delta_usd < 0 and not allow_reconciliation:
            return
        now = now_epoch()

        def write(session: Session) -> None:
            require_active_account(session, user_id)
            if delta_usd < 0:
                q = select(SqlUserDailyCost).where(
                    SqlUserDailyCost.workspace_id == current_workspace_id(),
                    SqlUserDailyCost.user_id == user_id,
                    SqlUserDailyCost.day_utc == day_utc,
                )
                if self._meta_supports_for_update:
                    q = q.with_for_update()
                existing = session.scalars(q).first()
                if existing is not None:
                    existing.cost_usd = max(0.0, existing.cost_usd + delta_usd)
                    existing.updated_at = now
                return
            dialect = session.bind.dialect.name if session.bind is not None else ""
            if dialect == "sqlite" or is_postgresql_family(dialect):
                self._upsert_daily_cost_dialect(session, dialect, user_id, day_utc, delta_usd, now)
                return
            # Generic dialect fallback — SELECT-then-INSERT/UPDATE in one
            # transaction (race-safe under SERIALIZABLE / SQLite's
            # single-writer semantics).
            existing = session.get(
                SqlUserDailyCost,
                (current_workspace_id(), user_id, day_utc),
            )
            if existing is None:
                session.add(
                    SqlUserDailyCost(
                        user_id=user_id,
                        day_utc=day_utc,
                        cost_usd=delta_usd,
                        updated_at=now,
                    )
                )
            else:
                existing.cost_usd = existing.cost_usd + delta_usd
                existing.updated_at = now

        run_write_transaction(
            self._session_immediate,
            "add_daily_cost",
            write,
        )

    def _upsert_daily_cost_dialect(
        self,
        session: Session,
        dialect: str,
        user_id: str,
        day_utc: str,
        delta_usd: float,
        now: int,
    ) -> None:
        """
        Atomic ``INSERT ... ON CONFLICT DO UPDATE`` increment for
        SQLite / PostgreSQL.

        Extracted from :meth:`add_daily_cost` so each method stays
        small; the outer method selects the dialect branch and this
        one executes the dedicated INSERT builder. The conflict target
        is the ``(user_id, day_utc)`` primary key; on conflict the
        existing ``cost_usd`` is incremented by the new row's value.

        :param session: Active SQLAlchemy session.
        :param dialect: ``"sqlite"`` or ``"postgresql"`` (the caller
            gates all other dialects onto the generic fallback).
        :param user_id: The user the cost is attributed to, e.g.
            ``"alice@example.com"``.
        :param day_utc: UTC day as ``"YYYY-MM-DD"``, e.g.
            ``"2026-06-05"``.
        :param delta_usd: USD amount to add (already validated ``> 0``).
        :param now: Unix epoch seconds to stamp on ``updated_at``.
        """
        # Typed as Any to sidestep the mypy variance between the two
        # dialect-specific ``Insert`` classes; their runtime shape is
        # identical for this UPSERT.
        stmt: Any
        if dialect == "sqlite":
            from sqlalchemy.dialects.sqlite import insert as sqlite_insert

            stmt = sqlite_insert(SqlUserDailyCost)
        else:
            from sqlalchemy.dialects.postgresql import insert as pg_insert

            stmt = pg_insert(SqlUserDailyCost)
        stmt = stmt.values(
            user_id=user_id,
            day_utc=day_utc,
            cost_usd=delta_usd,
            updated_at=now,
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=["workspace_id", "user_id", "day_utc"],
            set_={
                "cost_usd": SqlUserDailyCost.cost_usd + stmt.excluded.cost_usd,
                "updated_at": stmt.excluded.updated_at,
            },
        )
        session.execute(stmt)

    def get_daily_cost(self, user_id: str, day_utc: str) -> float:
        """
        Return a user's accumulated LLM spend for one UTC day.

        :param user_id: The user to read, e.g. ``"alice@example.com"``.
        :param day_utc: UTC day as ``"YYYY-MM-DD"``, e.g.
            ``"2026-06-05"``.
        :returns: The accumulated ``cost_usd``, or ``0.0`` when no row
            exists for ``(user_id, day_utc)``.
        """
        with self._session("get_daily_cost") as session:
            row = session.get(
                SqlUserDailyCost,
                (current_workspace_id(), user_id, day_utc),
            )
            return float(row.cost_usd) if row is not None else 0.0

    def sum_daily_cost(self, user_id: str, since_day_utc: str) -> float:
        """
        Sum a user's LLM spend over all UTC days ``>= since_day_utc``.

        See :meth:`ConversationStore.sum_daily_cost`. Day strings compare
        lexicographically (zero-padded ``"YYYY-MM-DD"``), so the range is
        a plain ``>=`` on the string column; ``SUM`` returns ``NULL`` for
        an empty range, coalesced to ``0.0``.
        """
        with self._session("sum_daily_cost") as session:
            total = session.execute(
                select(func.coalesce(func.sum(SqlUserDailyCost.cost_usd), 0.0))
                .where(SqlUserDailyCost.workspace_id == current_workspace_id())
                .where(SqlUserDailyCost.user_id == user_id)
                .where(SqlUserDailyCost.day_utc >= since_day_utc)
                .where(func.length(SqlUserDailyCost.day_utc) == 10)
            ).scalar_one()
            return float(total or 0.0)

    def list_daily_costs(self, user_id: str, since_day_utc: str) -> list[tuple[str, float]]:
        """
        List a user's per-day LLM spend for all days ``>= since_day_utc``.

        Filters to daily rows only (``LENGTH(day_utc) = 10``) to exclude
        period rollup rows (week/month/quarter/year) stored in the same table.
        """
        with self._session("list_daily_costs") as session:
            rows = session.execute(
                select(SqlUserDailyCost.day_utc, SqlUserDailyCost.cost_usd)
                .where(SqlUserDailyCost.workspace_id == current_workspace_id())
                .where(SqlUserDailyCost.user_id == user_id)
                .where(SqlUserDailyCost.day_utc >= since_day_utc)
                .where(func.length(SqlUserDailyCost.day_utc) == 10)
                .order_by(SqlUserDailyCost.day_utc.asc())
            ).all()
            return [(row.day_utc, float(row.cost_usd)) for row in rows]

    def get_daily_cost_state(self, user_id: str, day_utc: str) -> dict[str, float]:
        """
        Return a user's daily cost rollup state for one UTC day.

        Reads both fields the per-user daily cost-budget policy needs in
        a single point lookup: the accumulated spend and the highest
        soft checkpoint already approved that day.

        :param user_id: The user to read, e.g. ``"alice@example.com"``.
        :param day_utc: UTC day as ``"YYYY-MM-DD"``, e.g.
            ``"2026-06-05"``.
        :returns: ``{"cost_usd": <float>, "ask_approved_usd": <float>}``;
            both ``0.0`` when no row exists for ``(user_id, day_utc)``.
        """
        with self._session("get_daily_cost_state") as session:
            row = session.get(
                SqlUserDailyCost,
                (current_workspace_id(), user_id, day_utc),
            )
            if row is None:
                return {"cost_usd": 0.0, "ask_approved_usd": 0.0}
            return {
                "cost_usd": float(row.cost_usd),
                "ask_approved_usd": float(row.ask_approved_usd or 0.0),
            }

    def set_daily_ask_approved(self, user_id: str, day_utc: str, ask_approved_usd: float) -> None:
        """
        Record the highest approved soft checkpoint for a user+day.

        UPSERT that sets ``ask_approved_usd`` **without touching
        ``cost_usd``** (inserts a ``cost_usd = 0`` row when none exists
        yet, otherwise updates only the approval field). Called when a
        per-user daily cost-budget ASK is approved, so the same
        checkpoint won't re-prompt for that user again that day — even
        from a different session.

        :param user_id: The user the approval is for, e.g.
            ``"alice@example.com"``.
        :param day_utc: UTC day as ``"YYYY-MM-DD"``, e.g.
            ``"2026-06-05"``.
        :param ask_approved_usd: The crossed checkpoint value (USD) the
            user approved continuing past, e.g. ``0.05``.
        """
        now = now_epoch()

        def write(session: Session) -> None:
            require_active_account(session, user_id)
            dialect = session.bind.dialect.name if session.bind is not None else ""
            if dialect == "sqlite" or is_postgresql_family(dialect):
                # Typed as Any to sidestep the mypy variance between the
                # two dialect-specific ``Insert`` classes.
                stmt: Any
                if dialect == "sqlite":
                    from sqlalchemy.dialects.sqlite import insert as sqlite_insert

                    stmt = sqlite_insert(SqlUserDailyCost)
                else:
                    from sqlalchemy.dialects.postgresql import insert as pg_insert

                    stmt = pg_insert(SqlUserDailyCost)
                stmt = stmt.values(
                    user_id=user_id,
                    day_utc=day_utc,
                    cost_usd=0.0,
                    ask_approved_usd=ask_approved_usd,
                    updated_at=now,
                )
                # On conflict touch only the approval (+ stamp) — never
                # the accumulated cost.
                stmt = stmt.on_conflict_do_update(
                    index_elements=["workspace_id", "user_id", "day_utc"],
                    set_={
                        "ask_approved_usd": stmt.excluded.ask_approved_usd,
                        "updated_at": stmt.excluded.updated_at,
                    },
                )
                session.execute(stmt)
                return
            # Generic dialect fallback — SELECT-then-INSERT/UPDATE.
            existing = session.get(
                SqlUserDailyCost,
                (current_workspace_id(), user_id, day_utc),
            )
            if existing is None:
                session.add(
                    SqlUserDailyCost(
                        user_id=user_id,
                        day_utc=day_utc,
                        cost_usd=0.0,
                        ask_approved_usd=ask_approved_usd,
                        updated_at=now,
                    )
                )
            else:
                existing.ask_approved_usd = ask_approved_usd
                existing.updated_at = now

        run_write_transaction(
            self._session_immediate,
            "set_daily_ask_approved",
            write,
        )

    def list_daily_cost_states(
        self,
        user_id: str,
        since_day_utc: str,
    ) -> list[DailyCostState]:
        """
        Return daily cost states for a user from since_day_utc onward.

        Reads cost_usd, ask_approved_usd, and day_utc for each day
        >= since_day_utc. Used by period cost policies to aggregate
        daily records at read time.
        """
        with self._session("list_daily_cost_states") as session:
            rows = session.execute(
                select(SqlUserDailyCost)
                .where(SqlUserDailyCost.workspace_id == current_workspace_id())
                .where(SqlUserDailyCost.user_id == user_id)
                .where(SqlUserDailyCost.day_utc >= since_day_utc)
                .order_by(SqlUserDailyCost.day_utc.asc())
            ).scalars()
            return [
                {
                    "cost_usd": float(row.cost_usd),
                    "ask_approved_usd": float(row.ask_approved_usd or 0.0),
                    "day_utc": row.day_utc,
                    "user_id": row.user_id,
                }
                for row in rows
            ]

    def get_session_owner(self, conversation_id: str, *, owner_only: bool = False) -> str | None:
        """
        Return the highest-privilege non-public grantee of a session.

        By default, lower-level grants are a fallback when no owner grant exists,
        preserving cost attribution for shared sessions. Use ``owner_only=True``
        for ownership checks; sharing alone does not establish ownership.

        :param conversation_id: The session to look up, e.g. ``"conv_abc123"``.
        :param owner_only: Require an explicit owner-level grant.
        :returns: The grantee's user id, or ``None`` if no qualifying grant exists.
        """
        owner = self.get_session_owner_authority(conversation_id, owner_only=owner_only)
        return owner.user_id if owner is not None else None

    def get_session_owner_authority(
        self, conversation_id: str, *, owner_only: bool = False
    ) -> AccountAuthority | None:
        """Read the owner grant and registration together, including external identities."""
        from omnigent.server.auth import LEVEL_OWNER, RESERVED_USER_PUBLIC

        query = (
            select(SqlSessionPermission.user_id, SqlUser.account_generation)
            .outerjoin(
                SqlUser,
                and_(
                    SqlUser.workspace_id == SqlSessionPermission.workspace_id,
                    SqlUser.id == SqlSessionPermission.user_id,
                ),
            )
            .where(SqlSessionPermission.workspace_id == current_workspace_id())
            .where(SqlSessionPermission.conversation_id == conversation_id)
            .where(SqlSessionPermission.user_id != RESERVED_USER_PUBLIC)
            .where(SqlUser.deleted_at.is_(None))
            .order_by(SqlSessionPermission.level.desc())
            .limit(1)
        )
        if owner_only:
            query = query.where(SqlSessionPermission.level >= LEVEL_OWNER)
        with self._session("select_session_owner") as session:
            row = session.execute(query).one_or_none()
            if row is None:
                return None
            return AccountAuthority(row.user_id, row.account_generation, current_workspace_id())

    def search(
        self,
        query: str,
        conversation_id: str | None = None,
        limit: int = 20,
    ) -> list[ConversationItem]:
        """
        Full-text search over conversation items.

        Uses the FTS virtual table to match items by
        ``search_text``, ranked by relevance.

        :param query: The FTS search query string,
            e.g. ``"deployment error"``.
        :param conversation_id: Optional conversation to scope
            the search to, e.g. ``"conv_abc123"``.
        :param limit: Maximum number of results to return.
        :returns: A list of matching :class:`ConversationItem`
            objects in relevance order.
        """
        with self._conv_session("search_conversations") as session:
            # Dialect-specific search: the SQLite family (SQLite + D1) has
            # FTS5 virtual tables (MATCH + rank); PostgreSQL doesn't. ILIKE on
            # the JSON data column is a functional fallback there. Proper
            # tsvector indexing is a future optimization (tracked in GAPS.md).
            use_fts = _supports_fts5(self._conv_engine.dialect.name)
            if use_fts:
                if conversation_id is not None:
                    stmt = text(
                        "SELECT item_id FROM conversation_items_fts "
                        "WHERE conversation_id = :cid "
                        "AND search_text MATCH :query "
                        "ORDER BY rank LIMIT :limit"
                    )
                else:
                    stmt = text(
                        "SELECT item_id FROM conversation_items_fts "
                        "WHERE search_text MATCH :query "
                        "ORDER BY rank LIMIT :limit"
                    )
            else:
                # Non-SQLite fallback: LIKE/ILIKE on the data column.
                # PostgreSQL: cast MEDIUMBLOB/JSONB to text and use ILIKE.
                # MySQL: CONVERT(data USING utf8mb4) + LIKE (case-insensitive
                #        by default with utf8mb4_unicode_ci collation).
                like_pattern = f"%{query}%"
                is_mysql = self._conv_engine.dialect.name == "mysql"
                if is_mysql:
                    data_expr = "CONVERT(ci.data USING utf8mb4)"
                    like_op = "LIKE"
                else:
                    data_expr = "ci.data::text"
                    like_op = "ILIKE"
                if conversation_id is not None:
                    stmt = text(
                        f"SELECT ci.id FROM conversation_items ci "
                        f"WHERE ci.workspace_id = :ws "
                        f"AND ci.conversation_id = :cid "
                        f"AND {data_expr} {like_op} :query "
                        f"ORDER BY ci.created_at DESC LIMIT :limit"
                    )
                else:
                    stmt = text(
                        f"SELECT ci.id FROM conversation_items ci "
                        f"WHERE ci.workspace_id = :ws "
                        f"AND {data_expr} {like_op} :query "
                        f"ORDER BY ci.created_at DESC LIMIT :limit"
                    )
                query = like_pattern
            params: dict[str, str | int | bytes] = {
                "query": query,
                "limit": limit,
                "ws": current_workspace_id(),
            }
            if conversation_id is not None:
                # Raw SQL bypasses Uuid16: the FTS mirror stores hex text, but
                # conversation_items.conversation_id is 16 raw bytes — bind the
                # form each branch actually compares against.
                params["cid"] = conversation_id if use_fts else uuid_to_bytes(conversation_id)
            item_ids = [
                item_id.hex() if isinstance(item_id, (bytes, memoryview)) else item_id
                for item_id in (row[0] for row in session.execute(stmt, params).fetchall())
            ]
            if not item_ids:
                return []
            rows = (
                session.execute(
                    select(SqlConversationItem).where(
                        SqlConversationItem.workspace_id == current_workspace_id(),
                        SqlConversationItem.id.in_(item_ids),
                    )
                )
                .scalars()
                .all()
            )
            # Preserve FTS rank order
            order = {iid: i for i, iid in enumerate(item_ids)}
            ordered = sorted(rows, key=lambda r: order[r.id])
            decoded = self._decode_item_data_batch([r.data for r in ordered])
            return [_to_item(r, d) for r, d in zip(ordered, decoded, strict=True)]

    def list_host_conversation_ids(
        self,
        host_id: str,
        *,
        after: str | None = None,
        limit: int = 32,
    ) -> list[str]:
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        query = select(SqlConversationMetadata.id).where(
            SqlConversationMetadata.workspace_id == current_workspace_id(),
            SqlConversationMetadata.host_id == host_id,
        )
        if after is not None:
            query = query.where(SqlConversationMetadata.id > after)
        with self._session("list_host_conversations") as session:
            return list(session.scalars(query.order_by(SqlConversationMetadata.id).limit(limit)))

    def list_pending_inputs_page(
        self,
        conversation_id: str,
        *,
        after: int | None = None,
        limit: int = MAX_PENDING_INPUTS,
    ) -> tuple[list[ConversationItem], int | None]:
        # The cursor is the last returned position. The response-id index bounds
        # the read to the conversation's pending rows (append caps them at
        # MAX_PENDING_INPUTS), so ordering them by position stays small.
        query = select(SqlConversationItem).where(
            SqlConversationItem.workspace_id == current_workspace_id(),
            SqlConversationItem.conversation_id == conversation_id,
            SqlConversationItem.response_id == PENDING_INPUT_RESPONSE_ID,
        )
        if after is not None:
            query = query.where(SqlConversationItem.position > after)
        with self._conv_session("list_pending_inputs") as session:
            rows = list(
                session.scalars(
                    query.order_by(SqlConversationItem.position, SqlConversationItem.id).limit(
                        limit + 1
                    )
                )
            )
        more = len(rows) > limit
        rows = rows[:limit]
        decoded = self._decode_item_data_batch([row.data for row in rows])
        items = [_to_item(row, data) for row, data in zip(rows, decoded, strict=True)]
        return items, rows[-1].position if more else None

    def transition_pending_input(
        self,
        conversation_id: str,
        item_id: str,
        *,
        expected: str,
        status: str | None,
    ) -> bool:
        item = self.get_item(conversation_id, item_id)
        if item is None or item.response_id != PENDING_INPUT_RESPONSE_ID:
            return False

        def write(session: Session) -> bool:
            self._lock_conversation(session, conversation_id)
            row = session.get(
                SqlConversationItem,
                (
                    current_workspace_id(),
                    conversation_id,
                    item_id,
                    item.created_at,
                ),
            )
            if (
                row is None
                or row.response_id != PENDING_INPUT_RESPONSE_ID
                or row.status != encode_item_status(expected)
            ):
                return False
            if status is None:
                session.delete(row)
            else:
                row.status = encode_item_status(status)
            return True

        return run_write_transaction(
            self._conv_session_immediate, "transition_pending_input", write
        )

    def mark_item_failed(self, conversation_id: str, item_id: str) -> bool:
        item = self.get_item(conversation_id, item_id)
        if item is None or item.type != "message" or getattr(item.data, "role", None) != "user":
            return False

        def write(session: Session) -> bool:
            self._lock_conversation(session, conversation_id)
            row = session.get(
                SqlConversationItem,
                (current_workspace_id(), conversation_id, item_id, item.created_at),
            )
            if row is None:
                return False
            row.status = encode_item_status("failed")
            return True

        return run_write_transaction(self._conv_session_immediate, "mark_item_failed", write)

    def delete_item(self, conversation_id: str, item_id: str) -> bool:
        """Delete a persisted item and its FTS entry by id.

        :param conversation_id: Conversation identifier, e.g. ``"conv_abc123"``.
        :param item_id: Item identifier to delete.
        :returns: ``True`` when the row existed and was deleted, ``False`` otherwise.
        """
        workspace_id = current_workspace_id()

        def write(session: Session) -> bool:
            self._lock_conversation(session, conversation_id)
            row = session.execute(
                select(SqlConversationItem).where(
                    SqlConversationItem.workspace_id == workspace_id,
                    SqlConversationItem.conversation_id == conversation_id,
                    SqlConversationItem.id == item_id,
                )
            ).scalar_one_or_none()
            if row is None:
                return False
            session.execute(
                delete(SqlConversationItem).where(
                    SqlConversationItem.workspace_id == workspace_id,
                    SqlConversationItem.conversation_id == conversation_id,
                    SqlConversationItem.id == row.id,
                    SqlConversationItem.created_at == row.created_at,
                )
            )
            delete_fts_by_item_id(session, item_id)
            return True

        return run_write_transaction(
            self._conv_session_immediate, "delete_conversation_item", write
        )

    def get_item(self, conversation_id: str, item_id: str) -> ConversationItem | None:
        """
        Fetch one persisted item by id, or ``None`` when absent.

        A point lookup on the ``(workspace_id, conversation_id, id)`` primary key.

        :param conversation_id: The conversation to look in, e.g. ``"conv_abc123"``.
        :param item_id: The item id, e.g. a source-derived ``stable_id``.
        :returns: The item, or ``None``.
        """
        with self._conv_session("get_item") as session:
            row = session.execute(
                select(SqlConversationItem).where(
                    SqlConversationItem.workspace_id == current_workspace_id(),
                    SqlConversationItem.conversation_id == conversation_id,
                    SqlConversationItem.id == item_id,
                )
            ).scalar_one_or_none()
            if row is None:
                return None
            [data] = self._decode_item_data_batch([row.data])
            return _to_item(row, data)

    def list_items(
        self,
        conversation_id: str,
        limit: int = 100,
        after: str | None = None,
        before: str | None = None,
        order: str = "asc",
        type: str | None = None,
    ) -> PagedList[ConversationItem]:
        """
        List items in a conversation with cursor-based pagination.

        :param conversation_id: Unique conversation identifier,
            e.g. ``"conv_abc123"``.
        :param limit: Maximum number of items to return.
        :param after: Cursor item ID; return items appearing
            after this item in sort order,
            e.g. ``"msg_xyz789"``.
        :param before: Cursor item ID; return items appearing
            before this item in sort order.
        :param order: Sort direction on position,
            ``"asc"`` or ``"desc"``.
        :param type: Optional item type filter. When provided, only items
            with this type are returned, e.g. ``"compaction"``. ``None``
            means return all types.
        :returns: A :class:`PagedList` of
            :class:`ConversationItem` objects.
        """
        with self._conv_session("list_items") as session:
            is_asc = order == "asc"
            sort_fn = asc if is_asc else desc
            # Load only the columns _to_item reads. search_text is a wide Text
            # column (roughly mirrors the message body) that this read path never
            # touches; on Postgres it is TOAST-ed, so omitting it skips a detoast
            # and roughly halves the bytes pulled per row on a chatty conversation.
            stmt = (
                select(SqlConversationItem)
                .options(
                    load_only(
                        SqlConversationItem.id,
                        SqlConversationItem.type,
                        SqlConversationItem.status,
                        SqlConversationItem.response_id,
                        SqlConversationItem.created_at,
                        SqlConversationItem.data,
                        SqlConversationItem.created_by,
                        # position stitches chunked reads below; loading it here
                        # avoids a per-chunk lazy refresh that would pull the
                        # wide search_text column back in.
                        SqlConversationItem.position,
                    )
                )
                .where(
                    SqlConversationItem.workspace_id == current_workspace_id(),
                    SqlConversationItem.conversation_id == conversation_id,
                    SqlConversationItem.response_id != PENDING_INPUT_RESPONSE_ID,
                )
            )
            if type is not None:
                stmt = stmt.where(SqlConversationItem.type == encode_item_type(type))
            if after:
                after_pos = self._resolve_item_cursor_position(session, conversation_id, after)
                # "after" = further in sort direction
                stmt = stmt.where(
                    SqlConversationItem.position > after_pos
                    if is_asc
                    else SqlConversationItem.position < after_pos
                )
            if before:
                before_pos = self._resolve_item_cursor_position(session, conversation_id, before)
                # "before" = opposite of sort direction
                stmt = stmt.where(
                    SqlConversationItem.position < before_pos
                    if is_asc
                    else SqlConversationItem.position > before_pos
                )
            # Never ask the backend for more than the per-statement row cap:
            # deployed managed Postgres failed one oversized read of a large
            # conversation while serving the same rows fine in smaller
            # statements. Chunks stitch on position (unique per conversation
            # via the append counter); pages at or under the cap remain the
            # single statement they always were.
            stmt = stmt.order_by(sort_fn(SqlConversationItem.position))
            target = limit + 1  # one sentinel row decides has_more
            rows: list[SqlConversationItem] = []
            last_position: int | None = None
            while len(rows) < target:
                chunk_stmt = stmt
                if last_position is not None:
                    chunk_stmt = chunk_stmt.where(
                        SqlConversationItem.position > last_position
                        if is_asc
                        else SqlConversationItem.position < last_position
                    )
                chunk_size = min(target - len(rows), _LIST_ITEMS_MAX_ROWS_PER_STATEMENT)
                chunk = list(session.execute(chunk_stmt.limit(chunk_size)).scalars().all())
                rows.extend(chunk)
                if len(chunk) < chunk_size:
                    break
                last_position = chunk[-1].position
            has_more = len(rows) > limit
            if has_more:
                rows = rows[:limit]
            decoded = self._decode_item_data_batch([r.data for r in rows])
            items = [_to_item(r, d) for r, d in zip(rows, decoded, strict=True)]
            return PagedList(
                data=items,
                first_id=items[0].id if items else None,
                last_id=items[-1].id if items else None,
                has_more=has_more,
            )

    @staticmethod
    def _resolve_item_cursor_position(
        session: Session,
        conversation_id: str,
        cursor_id: str,
    ) -> int:
        """
        Resolve an item cursor id to its ``position`` at read time.

        Scoped to ``conversation_id`` so the lookup lands on the
        ``(workspace_id, conversation_id, id)`` primary key as a point
        lookup, and so another conversation's cursor id can never supply a
        cutoff position. Resolving eagerly (instead of a correlated scalar
        subquery, which yields NULL for a missing row) makes an
        unresolvable cursor distinguishable from a completed enumeration
        rather than silently truncating it.

        :param session: Open conversation-DB session.
        :param conversation_id: The conversation being listed.
        :param cursor_id: The ``after``/``before`` item id.
        :returns: The cursor item's position.
        :raises StaleCursorError: If no such item exists in this
            conversation — deleted between two page fetches, or a cursor
            id from another conversation.
        """
        position = session.execute(
            select(SqlConversationItem.position).where(
                SqlConversationItem.workspace_id == current_workspace_id(),
                SqlConversationItem.conversation_id == conversation_id,
                SqlConversationItem.id == cursor_id,
            )
        ).scalar_one_or_none()
        if position is None:
            raise StaleCursorError(cursor_id)
        return position

    def list_latest_message_items_for_conversations(
        self,
        conversation_ids: list[str],
        per_conversation_limit: int = 10,
    ) -> dict[str, list[ConversationItem]]:
        """
        Return newest message items for multiple conversations.

        Uses ``row_number() over (partition by conversation_id order by
        position desc)`` so the database returns at most
        ``per_conversation_limit`` message rows per conversation. This keeps
        child-session summary rendering to one query instead of an N+1
        ``list_items`` fan-out.

        :param conversation_ids: Conversation ids to fetch messages for,
            e.g. ``["conv_child1", "conv_child2"]``.
        :param per_conversation_limit: Maximum number of message items per
            conversation, e.g. ``10``.
        :returns: Mapping from every unique input id to its newest message
            items in descending position order.
        """
        unique_ids = list(dict.fromkeys(conversation_ids))
        result: dict[str, list[ConversationItem]] = {cid: [] for cid in unique_ids}
        if not unique_ids or per_conversation_limit <= 0:
            return result

        with self._conv_session("list_latest_message_items_for_conversations") as session:
            ranked = _ranked_latest_message_items(unique_ids)
            rows = session.execute(
                select(ranked)
                .where(ranked.c.row_num <= per_conversation_limit)
                .order_by(ranked.c.conversation_id, ranked.c.position.desc())
            ).all()
            decoded = self._decode_item_data_batch([row.data for row in rows])
            for row, data_json in zip(rows, decoded, strict=True):
                result[row.conversation_id].append(_to_item(row, data_json))  # type: ignore[arg-type]
        return result

    def _encode_item_data(self, data_json: str) -> str:
        """
        Transform an item's serialized ``data`` JSON on its way into the
        ``conversation_items.data`` column. Inverse of
        :meth:`_decode_item_data_batch`.

        The default is identity — the column stays plaintext ``Text`` and the
        JSON is returned unchanged. A subclass may override to compress or
        encrypt the payload, provided it applies the matching inverse in
        :meth:`_decode_item_data_batch` (and maps the column to a binary type if
        the transform yields non-text bytes).
        """
        return data_json

    def _encode_item_data_batch(self, data_jsons: list[str]) -> list[str]:
        """
        Encode a whole page of item ``data`` JSONs on write, the write-side
        mirror of :meth:`_decode_item_data_batch`. Returns one encoded value per
        input, in order.

        The default fans out to per-item :meth:`_encode_item_data`, so a store
        that overrides only the per-item hook is unaffected. A subclass whose
        encode carries a per-call cost (e.g. one encrypt RPC) should override
        *this* method to transform every item in a single call instead of one
        per item — :meth:`append` invokes it once for the whole batch.
        """
        return [self._encode_item_data(data_json) for data_json in data_jsons]

    def _decode_item_data_batch(self, stored: list[str]) -> list[str]:
        """
        Inverse of :meth:`_encode_item_data` for a whole page of rows, applied
        when reading. Returns one decoded ``data`` JSON per input, in order.

        The default returns the values unchanged (the column is plaintext). A
        subclass that encoded the column on write reverses it here; overriding
        the *batch* — rather than a per-row hook — lets it decode the page in a
        single pass (e.g. one bulk decrypt call) instead of once per row.
        """
        return stored

    def _item_search_text(self, item: NewConversationItem) -> str | None:
        """
        Plain-text extraction of *item* persisted in ``search_text`` and indexed
        for full-text search by :meth:`append`.

        The default extracts the searchable text as before. A subclass whose
        schema omits ``search_text`` (e.g. because ``data`` is stored opaquely
        and cannot be searched in SQL) returns ``None`` to skip persisting the
        column and its FTS row entirely.
        """
        return strip_nul_bytes(extract_search_text(item))

    def _validate_acp_scoped_append_item(
        self,
        session: Session,
        *,
        conversation_id: str,
        canonical_item_id: str,
        item_type: str,
        response_id: str,
        call_id: str,
        stored_item_row: SqlConversationItem | None = None,
    ) -> SqlConversationItem:
        """Validate the actual selected row before accepting scoped append proof."""
        item_row = (
            stored_item_row
            if stored_item_row is not None
            else self._get_unique_conversation_item_row(
                session,
                conversation_id=conversation_id,
                item_id=canonical_item_id,
            )
        )
        if item_row is None:
            raise ValueError("ACP canonical tool append has no persisted item")
        if (
            decode_item_type(item_row.type) != item_type
            or item_row.response_id != response_id
            or decode_item_status(item_row.status) != "completed"
        ):
            raise ValueError("persisted ACP canonical tool item conflicts with its append scope")
        try:
            decoded = self._decode_item_data_batch([item_row.data])[0]
            stored_data = parse_item_data(item_type, json.loads(decoded))
        except (TypeError, ValueError) as exc:
            raise ValueError("persisted ACP canonical tool item data is malformed") from exc
        if (
            item_type == "function_call"
            and (not isinstance(stored_data, FunctionCallData) or stored_data.call_id != call_id)
        ) or (
            item_type == "function_call_output"
            and (
                not isinstance(stored_data, FunctionCallOutputData)
                or stored_data.call_id != call_id
            )
        ):
            raise ValueError("persisted ACP canonical tool item has another native call id")
        return item_row

    @staticmethod
    def _get_unique_conversation_item_row(
        session: Session,
        *,
        conversation_id: str,
        item_id: str,
    ) -> SqlConversationItem | None:
        """Resolve one logical item prefix to its full physical primary key."""
        try:
            item_row = session.execute(
                select(SqlConversationItem).where(
                    SqlConversationItem.workspace_id == current_workspace_id(),
                    SqlConversationItem.conversation_id == conversation_id,
                    SqlConversationItem.id == item_id,
                )
            ).scalar_one_or_none()
        except MultipleResultsFound as exc:
            raise ValueError("conversation item id prefix is ambiguous") from exc
        return item_row

    def _bind_acp_tool_call_item(
        self,
        session: Session,
        *,
        conversation_id: str,
        canonical_item_id: str,
        item_type: str,
        scope: AcpToolCallAppendScope,
        now: int,
    ) -> ConversationItem | None:
        """Persist one append-side half of the exact report/item anchor."""
        expected_item_id = acp_standard_canonical_tool_item_id(
            conversation_id, scope.source_id, item_type
        )
        if canonical_item_id != expected_item_id:
            raise ValueError("ACP canonical tool item id does not match its anchor")
        self._lock_conversation(session, conversation_id)
        self._validate_acp_scoped_append_item(
            session,
            conversation_id=conversation_id,
            canonical_item_id=canonical_item_id,
            item_type=item_type,
            response_id=scope.response_id,
            call_id=scope.native_call_id,
        )
        key = (current_workspace_id(), conversation_id, scope.source_id)
        binding = session.get(SqlAcpToolCallItemBinding, key)
        if binding is None:
            self._reserve_acp_tool_call_binding_capacity(
                session, root_conversation_id=conversation_id
            )
            binding = SqlAcpToolCallItemBinding(
                workspace_id=current_workspace_id(),
                root_conversation_id=conversation_id,
                source_id=scope.source_id,
                native_epoch=None,
                journal_id=None,
                epoch_ordinal=None,
                context_generation=None,
                native_call_id=scope.native_call_id,
                action_origin_token=scope.action_origin_token,
                action_origin_generation=scope.action_origin_generation,
                conversation_id=conversation_id,
                canonical_item_id=(canonical_item_id if item_type == "function_call" else None),
                response_id=scope.response_id,
            )
            session.add(binding)
            return None
        if (
            binding.native_call_id != scope.native_call_id
            or binding.action_origin_token != scope.action_origin_token
            or binding.action_origin_generation != scope.action_origin_generation
            or binding.conversation_id != conversation_id
            or (
                binding.canonical_item_id is not None
                and binding.canonical_item_id
                != acp_standard_canonical_tool_item_id(
                    conversation_id, scope.source_id, "function_call"
                )
            )
            or (binding.response_id is not None and binding.response_id != scope.response_id)
        ):
            raise ValueError("ACP canonical tool-call append scope was rebound")
        if item_type == "function_call":
            binding.canonical_item_id = canonical_item_id
        binding.response_id = scope.response_id
        if binding.native_epoch is None:
            return None
        root_row = session.scalar(
            select(SqlAcpSessionAssociation)
            .where(
                SqlAcpSessionAssociation.workspace_id == current_workspace_id(),
                SqlAcpSessionAssociation.root_conversation_id == conversation_id,
                SqlAcpSessionAssociation.native_epoch == binding.native_epoch,
                SqlAcpSessionAssociation.conversation_id == conversation_id,
                SqlAcpSessionAssociation.parent_native_session_id.is_(None),
            )
            .limit(1)
        )
        if root_row is None:
            raise ValueError("ACP canonical tool-call anchor has no root association")
        native_entity_id = (
            acp_standard_tool_entity_id(scope.native_call_id)
            if item_type == "function_call"
            else acp_standard_tool_output_entity_id(scope.native_call_id)
        )
        entity = session.get(
            SqlAcpSessionEntity,
            (
                current_workspace_id(),
                conversation_id,
                binding.native_epoch,
                root_row.native_session_id,
                "item",
                native_entity_id,
            ),
        )
        patched = (
            self._join_acp_tool_call_item_baseline(
                session,
                entity=entity,
                conversation_id=conversation_id,
                canonical_item_id=canonical_item_id,
                item_type=item_type,
                response_id=scope.response_id,
                call_id=scope.native_call_id,
                now=now,
            )
            if entity is not None
            else None
        )
        if item_type != "function_call" or entity is None or entity.references_json is None:
            return patched
        native_ids = self._load_acp_payload_value(
            entity.references_json,
            workspace_id=entity.workspace_id,
            root_conversation_id=conversation_id,
            row_identity=(
                entity.native_epoch,
                entity.native_session_id,
                entity.entity_type,
                entity.entity_id,
            ),
            field_name="entity_references",
        )
        if not isinstance(native_ids, list):
            raise ValueError("ACP canonical tool-call references are malformed")
        references = self._resolve_acp_tool_references(
            session,
            conversation_id=conversation_id,
            native_epoch=binding.native_epoch,
            native_session_ids=native_ids,
        )
        return self._patch_root_tool_call_references(
            session,
            root_conversation_id=conversation_id,
            native_epoch=binding.native_epoch,
            call_id=scope.native_call_id,
            references=references,
            now=now,
        )

    def _join_acp_tool_call_item_baseline(
        self,
        session: Session,
        *,
        entity: SqlAcpSessionEntity,
        conversation_id: str,
        canonical_item_id: str,
        item_type: str,
        response_id: str,
        call_id: str,
        now: int,
    ) -> ConversationItem:
        """Join a generic baseline without overwriting ordered report fields."""
        if entity.stable_item_id != canonical_item_id:
            raise ValueError("ACP canonical tool entity points at another item")
        if entity.item_type not in {None, item_type} or entity.response_id not in {
            None,
            response_id,
        }:
            raise ValueError("ACP canonical tool entity identity changed")
        item_row = session.execute(
            select(SqlConversationItem).where(
                SqlConversationItem.workspace_id == current_workspace_id(),
                SqlConversationItem.conversation_id == conversation_id,
                SqlConversationItem.id == canonical_item_id,
            )
        ).scalar_one_or_none()
        if item_row is None:
            raise ValueError("ACP canonical tool entity has no materialized item")
        if item_row.response_id != response_id or decode_item_type(item_row.type) != item_type:
            raise ValueError("ACP canonical tool item identity changed")
        baseline_json = self._decode_item_data_batch([item_row.data])[0]
        baseline_data = _require_string_keyed_object(
            json.loads(baseline_json), "ACP canonical tool item data is malformed"
        )
        baseline_item = parse_item_data(item_type, baseline_data)
        if (
            item_type == "function_call"
            and (
                not isinstance(baseline_item, FunctionCallData) or baseline_item.call_id != call_id
            )
        ) or (
            item_type == "function_call_output"
            and (
                not isinstance(baseline_item, FunctionCallOutputData)
                or baseline_item.call_id != call_id
            )
        ):
            raise ValueError("ACP canonical tool item does not match its native call")
        baseline_data = baseline_item.model_dump(exclude_none=True)
        row_identity = (
            entity.native_epoch,
            entity.native_session_id,
            entity.entity_type,
            entity.entity_id,
        )
        item_data = (
            _require_string_keyed_object(
                self._load_acp_payload_value(
                    entity.item_data_json,
                    workspace_id=entity.workspace_id,
                    root_conversation_id=conversation_id,
                    row_identity=row_identity,
                    field_name="entity_data",
                ),
                "ACP stored entity data is malformed",
            )
            if entity.item_data_json
            else {}
        )
        pending = (
            _require_string_keyed_object(
                self._load_acp_payload_value(
                    entity.pending_json,
                    workspace_id=entity.workspace_id,
                    root_conversation_id=conversation_id,
                    row_identity=row_identity,
                    field_name="entity_pending",
                ),
                "ACP stored pending entity data is malformed",
            )
            if entity.pending_json
            else {"patch": {}, "content": []}
        )
        if entity.item_type is None:
            item_data = baseline_data | item_data
            patch = pending.get("patch", {})
            if not isinstance(patch, dict):
                raise ValueError("ACP pending tool entity patch is malformed")
            item_data.update(patch)
            pending_content = pending.get("content", [])
            if pending_content:
                existing_content = item_data.get("content", [])
                if not isinstance(existing_content, list) or not isinstance(pending_content, list):
                    raise ValueError("ACP pending tool entity content is malformed")
                item_data["content"] = [*pending_content, *existing_content]
            pending = {"patch": {}, "content": []}
        else:
            if entity.item_type != item_type:
                raise ValueError("ACP canonical tool entity type changed")
            for field_name, value in baseline_data.items():
                item_data.setdefault(field_name, value)
        if item_data.get("call_id") != call_id:
            raise ValueError("ACP canonical tool entity does not match its native call")
        parsed_data = parse_item_data(item_type, item_data)
        serialized = strip_nul_bytes(
            json.dumps(parsed_data.model_dump(exclude_none=True), ensure_ascii=False)
        )
        encoded_data = self._encode_item_data(serialized)
        search_text = (
            self._item_search_text(
                NewConversationItem(
                    type=item_type,
                    response_id=response_id,
                    status="completed",
                    data=parsed_data,
                    stable_id=canonical_item_id,
                )
            )
            or ""
        )
        entity.item_type = item_type
        entity.response_id = response_id
        entity.item_data_json = self._store_acp_payload_value(
            workspace_id=entity.workspace_id,
            root_conversation_id=conversation_id,
            row_identity=row_identity,
            field_name="entity_data",
            value=item_data,
        )
        entity.pending_json = self._store_acp_payload_value(
            workspace_id=entity.workspace_id,
            root_conversation_id=conversation_id,
            row_identity=row_identity,
            field_name="entity_pending",
            value=pending,
        )
        item_row.data = encoded_data
        item_row.search_text = search_text
        delete_fts_by_item_id(session, canonical_item_id)
        if search_text:
            insert_fts(session, canonical_item_id, conversation_id, search_text)
        conv_row = session.get(SqlConversation, (current_workspace_id(), conversation_id))
        if conv_row is not None:
            conv_row.updated_at = now
        return ConversationItem(
            id=canonical_item_id,
            type=item_type,
            status=decode_item_status(item_row.status),
            response_id=response_id,
            created_at=item_row.created_at,
            data=parsed_data,
            created_by=item_row.created_by,
        )

    def append(
        self,
        conversation_id: str,
        items: list[NewConversationItem],
        *,
        acp_tool_call_scope: AcpToolCallAppendScope | None = None,
    ) -> list[ConversationItem]:
        """
        Append items to a conversation.

        Assigns a globally unique ID, timestamp, and incrementing
        position to each item. Also inserts FTS records for
        searchability.

        :param conversation_id: Unique conversation identifier,
            e.g. ``"conv_abc123"``.
        :param items: List of :class:`NewConversationItem` objects
            to persist.
        :param acp_tool_call_scope: Private proof for one canonical ACP
            function_call or function_call_output item; it is persisted
            atomically and never exposed.
        :returns: The persisted :class:`ConversationItem` list
            with store-assigned IDs and timestamps.
        """
        scoped_item_index: int | None = None
        if acp_tool_call_scope is not None:
            self._require_acp_reporting_ready()
            if not isinstance(acp_tool_call_scope, AcpToolCallAppendScope):
                raise TypeError("ACP tool-call append scope has an invalid type")
            scope = acp_tool_call_scope
            if (
                not isinstance(scope.source_id, str)
                or len(scope.source_id) != 69
                or not scope.source_id.startswith("acp2:")
                or any(char not in "0123456789abcdef" for char in scope.source_id[5:])
                or not isinstance(scope.native_call_id, str)
                or not scope.native_call_id
                or len(scope.native_call_id) > 512
                or len(scope.native_call_id.encode("utf-8")) > 512
                or not isinstance(scope.action_origin_token, str)
                or len(scope.action_origin_token) != 32
                or any(char not in "0123456789abcdef" for char in scope.action_origin_token)
                or not isinstance(scope.action_origin_generation, str)
                or not scope.action_origin_generation
                or len(scope.action_origin_generation) > 256
                or not isinstance(scope.response_id, str)
                or not scope.response_id
                or len(scope.response_id) > 64
            ):
                raise ValueError("ACP tool-call append scope is malformed")
            items = list(items)
            matches = [
                index
                for index, item in enumerate(items)
                if (
                    item.type == "function_call"
                    and isinstance(item.data, FunctionCallData)
                    and item.data.call_id == scope.native_call_id
                )
                or (
                    item.type == "function_call_output"
                    and isinstance(item.data, FunctionCallOutputData)
                    and item.data.call_id == scope.native_call_id
                )
            ]
            if len(matches) != 1:
                raise ValueError("ACP tool-call append scope has no unique canonical item")
            scoped_item_index = matches[0]
            scoped_item = items[scoped_item_index]
            expected_item_id = acp_standard_canonical_tool_item_id(
                conversation_id, scope.source_id, scoped_item.type
            )
            if scoped_item.status != "completed" or scoped_item.response_id != scope.response_id:
                raise ValueError("ACP tool-call append scope does not match its canonical item")
            if scoped_item.stable_id is not None and scoped_item.stable_id != expected_item_id:
                raise ValueError("ACP canonical tool item has a conflicting stable id")
            items[scoped_item_index] = scoped_item.model_copy(
                update={"stable_id": expected_item_id}
            )
        now = now_epoch()

        # Encode every item payload up front, in one batch, BEFORE opening the
        # write transaction. The transform depends only on item data, not on any
        # row we lock, so a subclass whose encode is a per-call RPC (encrypt)
        # issues one call for the page and never holds the conversation's
        # FOR UPDATE lock while it round-trips. strip_nul_bytes runs here so a
        # Postgres text column never sees a NUL (tool output can embed one, e.g.
        # reading a binary file), which would abort the whole INSERT.
        raw_jsons = [
            strip_nul_bytes(json.dumps(item.data.model_dump(exclude_none=True))) for item in items
        ]
        encoded_data = self._encode_item_data_batch(raw_jsons)
        workspace_id = current_workspace_id()
        # Precompute per-item row values (sans position) BEFORE the write
        # transaction so a CockroachDB 40001 replay reuses the same generated
        # ids: a retry must be indistinguishable from the first attempt. A
        # stable id doubles as the row id so an idempotent re-post targets the
        # same primary key (see the dedup probe inside ``write``).
        prepared_rows: list[tuple[NewConversationItem, dict[str, object], str | None]] = []
        for item, data in zip(items, encoded_data, strict=True):
            search = self._item_search_text(item)
            if item.response_id == PENDING_INPUT_RESPONSE_ID and search is not None:
                search = ""
            item_id = item.stable_id or generate_item_id(item.type)
            values: dict[str, object] = {
                "workspace_id": workspace_id,
                "id": item_id,
                "conversation_id": conversation_id,
                "response_id": item.response_id,
                "created_at": now,
                "status": encode_item_status(item.status),
                "type": encode_item_type(item.type),
                "data": data,
                "created_by": item.created_by,
            }
            # A backend may omit search_text (see _item_search_text): when it
            # returns None we drop the column so a schema without it still
            # works, and skip its FTS row. The hook is all-or-nothing per
            # store, so the key set stays uniform across the executemany.
            if search is not None:
                values["search_text"] = search
            prepared_rows.append((item, values, search))

        def write(session: Session) -> list[ConversationItem]:
            # Built fresh on every attempt: a CockroachDB 40001 replay must
            # re-run the dedup probe against a fresh snapshot and rebuild the
            # result list rather than appending to a previous attempt's.
            persisted: list[ConversationItem] = []
            # Lock the conversation row to serialize position writes.
            # On PostgreSQL this is a row-level FOR UPDATE lock; on
            # SQLite the database-level lock already serializes.
            self._lock_conversation(session, conversation_id)

            # Idempotent-append probe: rows already stored under a stable id are
            # those items' result. Each id is a bind parameter, so probe in bounded
            # batches; the lock just taken serializes concurrent retries.
            stable_ids = list(
                dict.fromkeys(item.stable_id for item in items if item.stable_id is not None)
            )
            existing_by_id: dict[str, SqlConversationItem] = {}
            deduped_by_id: dict[str, ConversationItem] = {}
            if stable_ids:
                existing_rows: list[SqlConversationItem] = []
                for start in range(0, len(stable_ids), _APPEND_STABLE_ID_PROBE_BATCH):
                    batch = stable_ids[start : start + _APPEND_STABLE_ID_PROBE_BATCH]
                    existing_rows.extend(
                        session.execute(
                            select(SqlConversationItem).where(
                                SqlConversationItem.workspace_id == current_workspace_id(),
                                SqlConversationItem.conversation_id == conversation_id,
                                SqlConversationItem.id.in_(batch),
                            )
                        )
                        .scalars()
                        .all()
                    )
                replaced_ids = {item.replaces_pending_id for item in items}
                existing_rows = [
                    row
                    for row in existing_rows
                    if not (
                        row.id in replaced_ids and row.response_id == PENDING_INPUT_RESPONSE_ID
                    )
                ]
                existing_by_id = {row.id: row for row in existing_rows}
                decoded = self._decode_item_data_batch([row.data for row in existing_rows])
                deduped_by_id.update(
                    {
                        row.id: _to_item(row, data).model_copy(update={"deduplicated": True})
                        for row, data in zip(existing_rows, decoded, strict=True)
                    }
                )
                if all(item.stable_id in existing_by_id for item in items):
                    # Pure duplicate re-post: nothing inserts, so leave
                    # ``updated_at`` and the position counter untouched — a
                    # retry must not make an old conversation look active.
                    # Membership (not a length compare) so a batch repeating
                    # one persisted stable id still counts as pure.
                    duplicates = [
                        deduped_by_id[item.stable_id]
                        for item in items
                        if item.stable_id is not None
                    ]
                    if acp_tool_call_scope is not None and scoped_item_index is not None:
                        patched = self._bind_acp_tool_call_item(
                            session,
                            conversation_id=conversation_id,
                            canonical_item_id=duplicates[scoped_item_index].id,
                            item_type=items[scoped_item_index].type,
                            scope=acp_tool_call_scope,
                            now=now,
                        )
                        if patched is not None:
                            duplicates[scoped_item_index] = patched.model_copy(
                                update={"deduplicated": True}
                            )
                    return duplicates

            replacements: dict[str, tuple[int, int]] = {}
            for item, prepared, _ in prepared_rows:
                if item.replaces_pending_id is None or item.stable_id in existing_by_id:
                    continue
                row = session.scalar(
                    select(SqlConversationItem)
                    .where(
                        SqlConversationItem.workspace_id == workspace_id,
                        SqlConversationItem.conversation_id == conversation_id,
                        SqlConversationItem.id == item.replaces_pending_id,
                        SqlConversationItem.response_id == PENDING_INPUT_RESPONSE_ID,
                    )
                    .limit(1)
                )
                if row is not None:
                    replacements[cast(str, prepared["id"])] = (row.position, row.created_at)
                    session.execute(
                        delete(SqlConversationItem).where(
                            SqlConversationItem.workspace_id == workspace_id,
                            SqlConversationItem.conversation_id == conversation_id,
                            SqlConversationItem.id == row.id,
                            SqlConversationItem.created_at == row.created_at,
                        )
                    )

            new_pending = {
                cast(str, values["id"])
                for item, values, _ in prepared_rows
                if item.response_id == PENDING_INPUT_RESPONSE_ID
                and item.stable_id not in existing_by_id
            }
            if new_pending:
                queued = list(
                    session.scalars(
                        select(SqlConversationItem.id)
                        .where(
                            SqlConversationItem.workspace_id == workspace_id,
                            SqlConversationItem.conversation_id == conversation_id,
                            SqlConversationItem.response_id == PENDING_INPUT_RESPONSE_ID,
                        )
                        .limit(MAX_PENDING_INPUTS)
                    )
                )
                if len(queued) + len(new_pending) > MAX_PENDING_INPUTS:
                    raise OmnigentError(
                        "Too many messages waiting for startup", code=ErrorCode.CONFLICT
                    )

            conv_row = session.get(SqlConversation, (current_workspace_id(), conversation_id))
            has_new_conversation_activity = any(
                item.type != "resource_event"
                and (item.stable_id is None or item.stable_id not in existing_by_id)
                for item in items
            )
            if conv_row is not None and has_new_conversation_activity:
                conv_row.updated_at = now

            # Allocate item positions from the conversation's maintained
            # next_position counter instead of running a MAX(position) aggregate
            # on every append. Reading + advancing the counter under
            # _lock_conversation keeps allocation O(1), drops a query per write,
            # and stays collision-free. The aggregate is an index lookup on this
            # schema (ix_conversation_items_conversation_id_position), but a
            # maintained counter avoids the per-append round-trip regardless and
            # scales to backends where that same allocation is a full scan.
            #
            # Backwards compatibility: conversations created before this counter
            # existed have next_position = NULL; fall back to a one-time
            # MAX(position) scan (coalesce to -1 so the first item gets 0), then
            # persist the counter below so every later append is scan-free.
            if conv_row is not None and conv_row.next_position is not None:
                next_pos = conv_row.next_position
            else:
                next_pos = (
                    session.execute(
                        select(func.coalesce(func.max(SqlConversationItem.position), -1)).where(
                            SqlConversationItem.workspace_id == current_workspace_id(),
                            SqlConversationItem.conversation_id == conversation_id,
                        )
                    ).scalar_one()
                    + 1
                )

            fts_rows: list[tuple[str, str, str]] = []
            row_values: list[dict[str, object]] = []
            batch_stable: dict[str, ConversationItem] = {}
            for item, prepared, search in prepared_rows:
                if item.stable_id is not None:
                    if item.stable_id in existing_by_id:
                        persisted.append(deduped_by_id[item.stable_id])
                        continue
                    if item.stable_id in batch_stable:
                        # Same stable id twice in one batch: the first
                        # occurrence is this one's result too (inserting both
                        # would collide on the primary key).
                        persisted.append(
                            batch_stable[item.stable_id].model_copy(update={"deduplicated": True})
                        )
                        continue
                position = next_pos
                values = dict(prepared)
                replacement = replacements.get(cast(str, values["id"]))
                if replacement is not None:
                    position, values["created_at"] = replacement
                else:
                    next_pos += 1
                values["position"] = position
                item_id = cast(str, values["id"])
                if search:
                    fts_rows.append((item_id, conversation_id, search))
                row_values.append(values)
                persisted.append(
                    ConversationItem(
                        id=item_id,
                        type=item.type,
                        status=item.status,
                        response_id=item.response_id,
                        created_at=cast(int, values["created_at"]),
                        data=item.data,
                        created_by=item.created_by,
                    )
                )
                if item.stable_id is not None:
                    batch_stable[item.stable_id] = persisted[-1]
            # One executemany for the batch: positions are pre-allocated above so
            # the rows carry no inter-row dependency, and a single round-trip
            # persists all N. A per-row ORM add round-trips per item, which
            # dominates append latency against a remote managed Postgres.
            if row_values:
                session.execute(insert(SqlConversationItem), row_values)
            insert_fts_bulk(session, fts_rows)

            # Persist the advanced counter so the next append reads it instead
            # of scanning; this also lazily backfills a pre-counter conversation.
            if conv_row is not None:
                conv_row.next_position = next_pos

            if acp_tool_call_scope is not None and scoped_item_index is not None:
                patched = self._bind_acp_tool_call_item(
                    session,
                    conversation_id=conversation_id,
                    canonical_item_id=persisted[scoped_item_index].id,
                    item_type=items[scoped_item_index].type,
                    scope=acp_tool_call_scope,
                    now=now,
                )
                if patched is not None:
                    persisted[scoped_item_index] = patched

            return persisted

        return run_write_transaction(
            self._conv_session_immediate,
            "append_conversation_items",
            write,
        )

    def _patch_root_tool_call_references(
        self,
        session: Session,
        *,
        root_conversation_id: str,
        native_epoch: str,
        call_id: str,
        references: list[AcpToolSessionReference],
        now: int,
    ) -> ConversationItem | None:
        """Patch only the canonical root item bound to this exact epoch/call."""
        binding = session.scalar(
            select(SqlAcpToolCallItemBinding).where(
                SqlAcpToolCallItemBinding.workspace_id == current_workspace_id(),
                SqlAcpToolCallItemBinding.root_conversation_id == root_conversation_id,
                SqlAcpToolCallItemBinding.native_epoch == native_epoch,
                SqlAcpToolCallItemBinding.native_call_id == call_id,
            )
        )
        if (
            binding is None
            or binding.conversation_id != root_conversation_id
            or binding.canonical_item_id is None
            or binding.response_id is None
        ):
            return None
        row = session.execute(
            select(SqlConversationItem).where(
                SqlConversationItem.workspace_id == current_workspace_id(),
                SqlConversationItem.conversation_id == binding.conversation_id,
                SqlConversationItem.id == binding.canonical_item_id,
            )
        ).scalar_one_or_none()
        if (
            row is None
            or decode_item_type(row.type) != "function_call"
            or row.response_id != binding.response_id
        ):
            raise ValueError("ACP canonical tool-call binding points to a missing item")
        decoded = self._decode_item_data_batch([row.data])[0]
        data = parse_item_data("function_call", json.loads(decoded))
        if not isinstance(data, FunctionCallData) or data.call_id != call_id:
            raise ValueError("ACP canonical tool-call binding does not match its item")
        updated_data = data.model_copy(update={"acp_session_references": references})
        data_json = strip_nul_bytes(
            json.dumps(updated_data.model_dump(exclude_none=True), ensure_ascii=False)
        )
        row.data = self._encode_item_data(data_json)
        conv_row = session.get(SqlConversation, (current_workspace_id(), root_conversation_id))
        if conv_row is not None:
            conv_row.updated_at = now
        return ConversationItem(
            id=row.id,
            type="function_call",
            status=decode_item_status(row.status),
            response_id=row.response_id,
            created_at=row.created_at,
            data=updated_data,
            created_by=row.created_by,
        )

    @staticmethod
    def _resolve_acp_tool_references(
        session: Session,
        *,
        conversation_id: str,
        native_epoch: str,
        native_session_ids: list[Any],
    ) -> list[AcpToolSessionReference]:
        """Resolve reported native targets through this root epoch's associations."""
        if len(native_session_ids) > 128:
            raise ValueError("ACP tool references exceed their count limit")
        resolved: list[AcpToolSessionReference] = []
        for native_session_id in native_session_ids:
            if (
                not isinstance(native_session_id, str)
                or not native_session_id
                or len(native_session_id) > 512
            ):
                raise ValueError("ACP tool reference contains an invalid native session id")
            association = session.get(
                SqlAcpSessionAssociation,
                (
                    current_workspace_id(),
                    conversation_id,
                    native_epoch,
                    native_session_id,
                ),
            )
            resolved.append(
                AcpToolSessionReference(
                    native_session_id=native_session_id,
                    conversation_id=(
                        association.conversation_id
                        if association is not None and association.conversation_id
                        else None
                    ),
                )
            )
        return resolved

    def _bind_acp_tool_call_report_anchor(
        self,
        session: Session,
        *,
        root_conversation_id: str,
        journal_id: str,
        epoch_ordinal: int,
        native_epoch: str,
        source_id: str,
        context_generation: str,
        root_native_session_id: str,
        target_session_id: str,
        parent_session_id: str | None,
        conversation_id: str,
        operation: dict[str, Any],
        action_origin: dict[str, Any] | None,
        allow_create: bool,
        allow_source_alias: bool,
    ) -> SqlAcpToolCallItemBinding:
        """Establish or verify one root tool-call anchor against trusted origin."""
        if (
            target_session_id != root_native_session_id
            or parent_session_id is not None
            or conversation_id != root_conversation_id
        ):
            raise ValueError("ACP canonical tool-call anchor must target its root session")
        call_id = operation.get("call_id")
        if (
            not isinstance(call_id, str)
            or not call_id
            or len(call_id) > 512
            or len(call_id.encode("utf-8")) > 512
            or operation.get("entity_type", "item") != "item"
            or operation.get("entity_id") != acp_standard_tool_entity_id(call_id)
        ):
            raise ValueError("ACP canonical tool-call anchor identity is malformed")
        anchor_response_id = None
        if "references" not in operation:
            anchor_response_id = operation.get("response_id")
            if (
                not isinstance(anchor_response_id, str)
                or not anchor_response_id
                or len(anchor_response_id) > 64
            ):
                raise ValueError("ACP canonical tool-call anchor response identity is malformed")
        if (
            not isinstance(action_origin, dict)
            or not isinstance(action_origin.get("token"), str)
            or len(action_origin["token"]) != 32
            or any(char not in "0123456789abcdef" for char in action_origin["token"])
            or not isinstance(action_origin.get("generation"), str)
            or not action_origin["generation"]
            or len(action_origin["generation"]) > 256
        ):
            raise ValueError("ACP canonical tool-call anchor has no trusted action origin")
        token = action_origin["token"]
        generation = action_origin["generation"]
        source_key = (current_workspace_id(), root_conversation_id, source_id)
        binding = session.get(SqlAcpToolCallItemBinding, source_key)
        call_binding = session.scalar(
            select(SqlAcpToolCallItemBinding).where(
                SqlAcpToolCallItemBinding.workspace_id == current_workspace_id(),
                SqlAcpToolCallItemBinding.root_conversation_id == root_conversation_id,
                SqlAcpToolCallItemBinding.native_epoch == native_epoch,
                SqlAcpToolCallItemBinding.native_call_id == call_id,
            )
        )
        if binding is not None and call_binding is not None and binding is not call_binding:
            raise ValueError("ACP canonical tool-call source does not match its epoch anchor")
        if binding is None and call_binding is not None:
            binding = call_binding
        if binding is None:
            if not allow_create:
                raise ValueError("ACP canonical tool-call anchor has no established proof")
            self._reserve_acp_tool_call_binding_capacity(
                session, root_conversation_id=root_conversation_id
            )
            binding = SqlAcpToolCallItemBinding(
                workspace_id=current_workspace_id(),
                root_conversation_id=root_conversation_id,
                source_id=source_id,
                native_epoch=native_epoch,
                journal_id=journal_id,
                epoch_ordinal=epoch_ordinal,
                context_generation=context_generation,
                native_call_id=call_id,
                action_origin_token=token,
                action_origin_generation=generation,
                conversation_id=root_conversation_id,
                canonical_item_id=None,
                response_id=anchor_response_id,
            )
            session.add(binding)
            return binding
        if not allow_source_alias and binding.source_id != source_id:
            raise ValueError("ACP canonical tool-call source does not match its anchor")
        if (
            binding.native_call_id != call_id
            or binding.action_origin_token != token
            or binding.action_origin_generation != generation
            or binding.conversation_id != root_conversation_id
            or (
                binding.canonical_item_id is not None
                and binding.canonical_item_id
                != acp_standard_canonical_tool_item_id(
                    root_conversation_id, binding.source_id, "function_call"
                )
            )
            or (binding.native_epoch is not None and binding.native_epoch != native_epoch)
            or (binding.journal_id is not None and binding.journal_id != journal_id)
            or (binding.epoch_ordinal is not None and binding.epoch_ordinal != epoch_ordinal)
            or (
                binding.context_generation is not None
                and binding.context_generation != context_generation
            )
            or (
                anchor_response_id is not None
                and binding.response_id is not None
                and binding.response_id != anchor_response_id
            )
            or (
                not allow_create
                and (
                    binding.native_epoch is None
                    or binding.journal_id is None
                    or binding.epoch_ordinal is None
                    or binding.context_generation is None
                )
            )
        ):
            raise ValueError("ACP canonical tool-call report anchor was rebound")
        if binding.native_epoch is None:
            binding.native_epoch = native_epoch
            binding.journal_id = journal_id
            binding.epoch_ordinal = epoch_ordinal
            binding.context_generation = context_generation
        if anchor_response_id is not None and binding.response_id is None:
            binding.response_id = anchor_response_id
        return binding

    def _reserve_acp_tool_call_binding_capacity(
        self, session: Session, *, root_conversation_id: str
    ) -> None:
        """Reserve one binding slot on the serialized owning conversation row."""
        self._lock_conversation(session, root_conversation_id)
        stored_count = SqlConversation.acp_tool_call_binding_count
        binding_count = func.coalesce(stored_count, 0)
        result = session.execute(
            update(SqlConversation)
            .where(
                SqlConversation.workspace_id == current_workspace_id(),
                SqlConversation.id == root_conversation_id,
                binding_count >= 0,
                binding_count < _ACP_TOOL_CALL_BINDING_MAX_ROWS,
            )
            .values(acp_tool_call_binding_count=binding_count + 1)
            .execution_options(synchronize_session=False)
        )
        if cast(_RowCountResult, result).rowcount != 1:
            raise ValueError("ACP canonical tool-call binding capacity reached")

    def _validate_acp_tool_call_report_binding(
        self,
        session: Session,
        *,
        root_conversation_id: str,
        journal_id: str,
        epoch_ordinal: int,
        native_epoch: str,
        context_generation: str,
        root_native_session_id: str,
        target_session_id: str,
        parent_session_id: str | None,
        conversation_id: str,
        operation: dict[str, Any],
    ) -> SqlAcpToolCallItemBinding | None:
        """Resolve an established anchor for a genuine references update."""
        call_id = operation.get("call_id")
        if (
            target_session_id != root_native_session_id
            or parent_session_id is not None
            or conversation_id != root_conversation_id
            or not isinstance(call_id, str)
            or not call_id
            or len(call_id) > 512
            or len(call_id.encode("utf-8")) > 512
            or operation.get("entity_type", "item") != "item"
            or operation.get("entity_id") != acp_standard_tool_entity_id(call_id)
        ):
            raise ValueError("ACP canonical tool-call reference identity is malformed")
        binding = session.scalar(
            select(SqlAcpToolCallItemBinding).where(
                SqlAcpToolCallItemBinding.workspace_id == current_workspace_id(),
                SqlAcpToolCallItemBinding.root_conversation_id == root_conversation_id,
                SqlAcpToolCallItemBinding.native_epoch == native_epoch,
                SqlAcpToolCallItemBinding.native_call_id == call_id,
            )
        )
        if binding is not None and (
            binding.native_epoch != native_epoch
            or binding.journal_id != journal_id
            or binding.epoch_ordinal != epoch_ordinal
            or binding.context_generation != context_generation
            or binding.conversation_id != root_conversation_id
        ):
            raise ValueError("ACP canonical tool-call reference has a different anchor scope")
        return binding

    def _resolve_acp_root_tool_item_binding(
        self,
        session: Session,
        *,
        root_conversation_id: str,
        journal_id: str,
        epoch_ordinal: int,
        native_epoch: str,
        context_generation: str,
        root_native_session_id: str,
        target_session_id: str,
        parent_session_id: str | None,
        conversation_id: str,
        kind: str,
        operation: dict[str, Any],
        action_origin: dict[str, Any] | None,
    ) -> tuple[SqlAcpToolCallItemBinding | None, str | None]:
        """Resolve an exact accepted root call/output identity without scanning."""
        entity_type = operation.get("entity_type", "item")
        entity_id = operation.get("entity_id")
        call_id = operation.get("call_id")
        reserved_tool_item = (
            isinstance(entity_id, str)
            and entity_type == "item"
            and entity_id.startswith(("acp2t_", "acp2o_"))
        )
        if call_id is None:
            if reserved_tool_item:
                raise ValueError("ACP root tool entity operation has no native call id")
            return None, None
        if (
            target_session_id != root_native_session_id
            or parent_session_id is not None
            or conversation_id != root_conversation_id
            or not isinstance(call_id, str)
            or not call_id
            or len(call_id) > 512
            or len(call_id.encode("utf-8")) > 512
            or entity_type != "item"
        ):
            raise ValueError("ACP root tool entity operation identity is malformed")
        call_entity_id = acp_standard_tool_entity_id(call_id)
        output_entity_id = acp_standard_tool_output_entity_id(call_id)
        if entity_id == call_entity_id:
            item_type = "function_call"
        elif entity_id == output_entity_id:
            item_type = "function_call_output"
        else:
            raise ValueError("ACP root tool entity id does not match its native call id")
        binding = session.scalar(
            select(SqlAcpToolCallItemBinding).where(
                SqlAcpToolCallItemBinding.workspace_id == current_workspace_id(),
                SqlAcpToolCallItemBinding.root_conversation_id == root_conversation_id,
                SqlAcpToolCallItemBinding.native_epoch == native_epoch,
                SqlAcpToolCallItemBinding.native_call_id == call_id,
            )
        )
        if binding is None:
            return None, item_type
        if (
            binding.native_epoch != native_epoch
            or binding.journal_id != journal_id
            or binding.epoch_ordinal != epoch_ordinal
            or binding.context_generation != context_generation
            or binding.conversation_id != root_conversation_id
            or not isinstance(binding.source_id, str)
            or not isinstance(binding.response_id, str)
            or not binding.response_id
            or (
                action_origin is not None
                and (
                    action_origin.get("token") != binding.action_origin_token
                    or action_origin.get("generation") != binding.action_origin_generation
                )
            )
        ):
            raise ValueError("ACP root tool entity operation has a different anchor scope")
        canonical_call_id = acp_standard_canonical_tool_item_id(
            root_conversation_id, binding.source_id, "function_call"
        )
        if binding.canonical_item_id not in {None, canonical_call_id}:
            raise ValueError("ACP root tool entity binding points at another call item")
        if kind == "entity.upsert":
            value = operation.get("value")
            if (
                not isinstance(value, dict)
                or value.get("item_type") != item_type
                or value.get("response_id") != binding.response_id
                or not isinstance(value.get("item_data"), dict)
                or value["item_data"].get("call_id") != call_id
            ):
                raise ValueError("ACP root tool entity upsert conflicts with its anchor")
        elif kind == "entity.patch":
            patch = operation.get("patch")
            if not isinstance(patch, dict) or ("call_id" in patch and patch["call_id"] != call_id):
                raise ValueError("ACP root tool entity patch conflicts with its anchor")
        elif kind != "tool.references":
            raise ValueError("ACP canonical tool entity operation kind is invalid")
        return binding, item_type

    def get_latest_root_acp_session_id(  # acp-ext: session-settings
        self, root_conversation_id: str
    ) -> str | None:
        with self._conv_session("get_latest_root_acp_session_id") as session:
            return _acp_ext.latest_root_acp_session_id(
                session, SqlAcpSessionAssociation, current_workspace_id(), root_conversation_id
            )

    def get_acp_session_association(
        self, root_conversation_id: str, native_epoch: str, native_session_id: str
    ) -> dict[str, Any] | None:
        """Return one durable ACP-native session mapping, if it was announced."""
        self._require_acp_reporting_ready()
        with self._conv_session("get_acp_session_association") as session:
            row = session.get(
                SqlAcpSessionAssociation,
                (
                    current_workspace_id(),
                    root_conversation_id,
                    native_epoch,
                    native_session_id,
                ),
            )
            return self._acp_association_dict(row) if row is not None else None

    def get_acp_session_association_for_conversation(
        self, root_conversation_id: str, conversation_id: str
    ) -> dict[str, Any] | None:
        """Return one unambiguous ACP-native mapping for a child conversation."""
        self._require_acp_reporting_ready()
        with self._conv_session("get_acp_association_for_conversation") as session:
            rows = session.scalars(
                select(SqlAcpSessionAssociation)
                .where(
                    SqlAcpSessionAssociation.workspace_id == current_workspace_id(),
                    SqlAcpSessionAssociation.root_conversation_id == root_conversation_id,
                    SqlAcpSessionAssociation.conversation_id == conversation_id,
                )
                .limit(2)
            ).all()
            if len(rows) != 1:
                return None
            return self._acp_association_dict(rows[0])

    def list_acp_session_associations(
        self,
        root_conversation_id: str,
        *,
        after: str | None = None,
        limit: int = _ACP_ASSOCIATION_PAGE_SIZE,
    ) -> PagedList[dict[str, Any]]:
        """Return one keyset page of durable native-session bindings."""
        self._require_acp_reporting_ready()
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= _ACP_ASSOCIATION_PAGE_SIZE
        ):
            raise ValueError(
                f"ACP association page limit must be between 1 and {_ACP_ASSOCIATION_PAGE_SIZE}"
            )
        cursor_epoch: str | None = None
        cursor_session: str | None = None
        if after is not None:
            try:
                cursor_value = json.loads(after)
            except (TypeError, ValueError) as exc:
                raise ValueError("ACP association cursor is malformed") from exc
            if (
                not isinstance(cursor_value, list)
                or len(cursor_value) != 2
                or not all(isinstance(value, str) and value for value in cursor_value)
            ):
                raise ValueError("ACP association cursor is malformed")
            try:
                cursor_identity_bytes = tuple(
                    len(value.encode("utf-8", "strict")) for value in cursor_value
                )
            except UnicodeEncodeError as exc:
                raise ValueError("ACP association cursor is malformed") from exc
            if (
                len(cursor_value[0]) > 128
                or len(cursor_value[1]) > 512
                or cursor_identity_bytes[0] > 512
                or cursor_identity_bytes[1] > 512
                or json.dumps(cursor_value, separators=(",", ":")) != after
            ):
                raise ValueError("ACP association cursor is malformed")
            cursor_epoch, cursor_session = cursor_value
        statement = select(SqlAcpSessionAssociation).where(
            SqlAcpSessionAssociation.workspace_id == current_workspace_id(),
            SqlAcpSessionAssociation.root_conversation_id == root_conversation_id,
        )
        if cursor_epoch is not None and cursor_session is not None:
            statement = statement.where(
                tuple_(
                    SqlAcpSessionAssociation.native_epoch,
                    SqlAcpSessionAssociation.native_session_id,
                )
                > tuple_(
                    literal(
                        cursor_epoch,
                        type_=SqlAcpSessionAssociation.native_epoch.type,
                    ),
                    literal(
                        cursor_session,
                        type_=SqlAcpSessionAssociation.native_session_id.type,
                    ),
                )
            )
        statement = statement.order_by(
            SqlAcpSessionAssociation.native_epoch,
            SqlAcpSessionAssociation.native_session_id,
        ).limit(limit + 1)
        with self._conv_session("list_acp_session_associations") as session:
            if cursor_epoch is not None and session.get_bind().dialect.name == "mysql":
                same_epoch_statement = (
                    select(SqlAcpSessionAssociation)
                    .where(
                        SqlAcpSessionAssociation.workspace_id == current_workspace_id(),
                        SqlAcpSessionAssociation.root_conversation_id == root_conversation_id,
                        SqlAcpSessionAssociation.native_epoch
                        == literal(
                            cursor_epoch,
                            type_=SqlAcpSessionAssociation.native_epoch.type,
                        ),
                        SqlAcpSessionAssociation.native_session_id
                        > literal(
                            cursor_session,
                            type_=SqlAcpSessionAssociation.native_session_id.type,
                        ),
                    )
                    .order_by(
                        SqlAcpSessionAssociation.native_epoch,
                        SqlAcpSessionAssociation.native_session_id,
                    )
                    .limit(limit + 1)
                )
                rows = list(session.scalars(same_epoch_statement).all())
                remaining = limit + 1 - len(rows)
                if remaining > 0:
                    later_epochs_statement = (
                        select(SqlAcpSessionAssociation)
                        .where(
                            SqlAcpSessionAssociation.workspace_id == current_workspace_id(),
                            SqlAcpSessionAssociation.root_conversation_id == root_conversation_id,
                            SqlAcpSessionAssociation.native_epoch
                            > literal(
                                cursor_epoch,
                                type_=SqlAcpSessionAssociation.native_epoch.type,
                            ),
                        )
                        .order_by(
                            SqlAcpSessionAssociation.native_epoch,
                            SqlAcpSessionAssociation.native_session_id,
                        )
                        .limit(remaining)
                    )
                    rows.extend(session.scalars(later_epochs_statement).all())
            else:
                rows = list(session.scalars(statement).all())
            has_more = len(rows) > limit
            rows = rows[:limit]
            return PagedList(
                data=[self._acp_inventory_association_dict(row) for row in rows],
                first_id=(
                    json.dumps(
                        [rows[0].native_epoch, rows[0].native_session_id], separators=(",", ":")
                    )
                    if rows
                    else None
                ),
                last_id=(
                    json.dumps(
                        [rows[-1].native_epoch, rows[-1].native_session_id], separators=(",", ":")
                    )
                    if rows
                    else None
                ),
                has_more=has_more,
            )

    def _acp_inventory_association_dict(self, row: SqlAcpSessionAssociation) -> dict[str, Any]:
        """Project only fields required for private runner recovery."""
        row_identity = (row.native_epoch, row.native_session_id)
        return {
            "root_conversation_id": row.root_conversation_id,
            "native_epoch": row.native_epoch,
            "native_session_id": row.native_session_id,
            "context_generation": row.context_generation,
            "parent_native_session_id": row.parent_native_session_id,
            "conversation_id": row.conversation_id,
            "association_source_id": row.association_source_id,
            "action_origin": (
                self._load_acp_payload_value(
                    row.action_origin_json,
                    workspace_id=row.workspace_id,
                    root_conversation_id=row.root_conversation_id,
                    row_identity=row_identity,
                    field_name="action_origin",
                )
                if row.action_origin_json
                else None
            ),
        }

    def prepare_acp_report_connection_attempt(
        self,
        root_id: str,
        authenticated_runner_id: str,
        authenticated_principal: str | None,
        server_connection_id: str,
    ) -> str:
        """Capture a durable predecessor before dispatching session initialization."""
        self._require_acp_reporting_ready()
        if not root_id or not authenticated_runner_id or not server_connection_id:
            raise ValueError("ACP report connection attempt identity is incomplete")
        if len(authenticated_runner_id) > 256 or len(server_connection_id) > 64:
            raise ValueError("ACP report connection attempt identity exceeds its size limit")
        if authenticated_principal is not None and (
            not isinstance(authenticated_principal, str) or len(authenticated_principal) > 256
        ):
            raise ValueError("ACP report authenticated principal is invalid")
        bound_runner_id = self.get_runner_ids([root_id]).get(root_id)
        if bound_runner_id != authenticated_runner_id:
            raise ValueError("ACP report runner is not bound to the root conversation")

        def prepare(session: Session) -> str:
            self._lock_conversation(session, root_id)
            conversation = session.get(SqlConversation, (current_workspace_id(), root_id))
            if conversation is None:
                raise ValueError("ACP report root conversation does not exist")
            state_key = (current_workspace_id(), root_id)
            root_state = session.get(SqlAcpReportRootState, state_key)
            if root_state is None:
                root_state = SqlAcpReportRootState(
                    workspace_id=current_workspace_id(),
                    root_conversation_id=root_id,
                    runner_id=authenticated_runner_id,
                    authenticated_principal=authenticated_principal,
                    principal_bound=True,
                    source_revision=0,
                )
                session.add(root_state)
                session.flush()
            elif root_state.runner_id == authenticated_runner_id and root_state.principal_bound:
                if root_state.authenticated_principal != authenticated_principal:
                    raise ValueError("ACP report root principal binding changed")

            existing = session.scalar(
                select(SqlAcpReportConnectionAttempt).where(
                    SqlAcpReportConnectionAttempt.workspace_id == current_workspace_id(),
                    SqlAcpReportConnectionAttempt.root_conversation_id == root_id,
                    SqlAcpReportConnectionAttempt.server_connection_id == server_connection_id,
                )
            )
            if existing is not None:
                if (
                    existing.authenticated_runner_id != authenticated_runner_id
                    or existing.authenticated_principal != authenticated_principal
                ):
                    raise ValueError("ACP report connection attempt identity was reused")
                return existing.attempt_id

            attempt_id = uuid.uuid4().hex
            session.add(
                SqlAcpReportConnectionAttempt(
                    workspace_id=current_workspace_id(),
                    attempt_id=attempt_id,
                    root_conversation_id=root_id,
                    server_connection_id=server_connection_id,
                    authenticated_runner_id=authenticated_runner_id,
                    authenticated_principal=authenticated_principal,
                    expected_source_revision=root_state.source_revision,
                    state="prepared",
                    admission_revision=None,
                )
            )
            return attempt_id

        return run_write_transaction(
            self._conv_session_immediate,
            "prepare_acp_report_connection_attempt",
            prepare,
        )

    def admit_acp_report_connection(
        self,
        attempt_id: str,
        connection_context: Any,
        *,
        expected_root_id: str | None = None,
    ) -> dict[str, Any]:
        """Compare the prepared predecessor and atomically hand source authority over."""
        self._require_acp_reporting_ready()
        runner_id = getattr(connection_context, "runner_id", None)
        principal = getattr(connection_context, "owner", None)
        server_connection_id = getattr(connection_context, "server_connection_id", None)
        if (
            not isinstance(attempt_id, str)
            or not attempt_id
            or not isinstance(runner_id, str)
            or not isinstance(server_connection_id, str)
        ):
            raise ValueError("ACP report connection context is incomplete")
        if getattr(connection_context, "superseded", False):
            raise ValueError("ACP report connection has been superseded")

        if expected_root_id is not None:
            root_id = expected_root_id
        else:
            with self._conv_session("select_acp_report_connection_attempt_root") as lookup_session:
                attempt_scope = lookup_session.get(
                    SqlAcpReportConnectionAttempt,
                    (current_workspace_id(), attempt_id),
                )
            if attempt_scope is None:
                raise ValueError("ACP report connection attempt is unknown")
            root_id = attempt_scope.root_conversation_id
        bound_runner_id = self.get_runner_ids([root_id]).get(root_id)

        def admit(session: Session) -> dict[str, Any]:
            attempt = session.get(
                SqlAcpReportConnectionAttempt,
                (current_workspace_id(), attempt_id),
            )
            if attempt is None:
                raise ValueError("ACP report connection attempt is unknown")
            if expected_root_id is not None and attempt.root_conversation_id != expected_root_id:
                raise ValueError("ACP report connection attempt belongs to another root")
            if attempt.root_conversation_id != root_id:
                raise ValueError("ACP report connection attempt root changed during admission")
            self._lock_conversation(session, attempt.root_conversation_id)
            root_state = session.get(
                SqlAcpReportRootState,
                (current_workspace_id(), attempt.root_conversation_id),
            )
            if root_state is None:
                raise ValueError("ACP report root source state is missing")
            if (
                attempt.authenticated_runner_id != runner_id
                or attempt.authenticated_principal != principal
                or attempt.server_connection_id != server_connection_id
            ):
                raise ValueError("ACP report connection context does not match its attempt")
            if attempt.state == "rejected":
                raise ValueError("ACP report connection attempt was permanently rejected")
            if attempt.state == "admitted":
                current = root_state.current_connection_admission_id == attempt.attempt_id
                if current and (
                    root_state.runner_id != runner_id
                    or not root_state.principal_bound
                    or root_state.authenticated_principal != principal
                ):
                    raise ValueError("current ACP report connection binding is inconsistent")
                return {
                    "connection_admission_id": attempt.attempt_id,
                    "current": current,
                    "selector_changed": False,
                }
            if bound_runner_id != runner_id:
                attempt.state = "rejected"
                return {"rejected": True}
            if (
                root_state.runner_id == runner_id
                and root_state.principal_bound
                and root_state.authenticated_principal != principal
            ):
                attempt.state = "rejected"
                return {"rejected": True}
            if attempt.expected_source_revision != root_state.source_revision:
                attempt.state = "rejected"
                return {"rejected": True}
            if root_state.source_revision >= 2**63 - 1:
                raise ValueError("ACP report source revision limit reached")
            selector_changed = any(
                value is not None
                for value in (
                    root_state.current_journal_id,
                    root_state.current_epoch_ordinal,
                    root_state.current_native_epoch,
                )
            )
            root_state.runner_id = runner_id
            root_state.authenticated_principal = principal
            root_state.principal_bound = True
            root_state.source_revision += 1
            root_state.current_connection_admission_id = attempt.attempt_id
            root_state.current_runtime_incarnation = None
            root_state.current_journal_id = None
            root_state.current_epoch_ordinal = None
            root_state.current_native_epoch = None
            attempt.state = "admitted"
            attempt.admission_revision = root_state.source_revision
            return {
                "connection_admission_id": attempt.attempt_id,
                "current": True,
                "selector_changed": selector_changed,
            }

        result = run_write_transaction(
            self._conv_session_immediate,
            "admit_acp_report_connection",
            admit,
        )
        if result.get("rejected") is True:
            raise ValueError("ACP report connection predecessor revision changed")
        return result

    def admit_acp_report_owner(
        self,
        root_id: str,
        connection_admission_id: str,
        runtime_incarnation: int,
        journal_id: str,
    ) -> dict[str, Any]:
        """Authorize one journal delivery owner and unbind a replaced runtime epoch."""
        self._require_acp_reporting_ready()
        _validate_acp_report_owner_identity(
            connection_admission_id, runtime_incarnation, journal_id
        )

        def admit(session: Session) -> dict[str, Any]:
            self._lock_conversation(session, root_id)
            state = session.get(SqlAcpReportRootState, (current_workspace_id(), root_id))
            if state is None or state.current_connection_admission_id != connection_admission_id:
                raise ValueError("ACP report owner requires the current connection admission")
            attempt = session.get(
                SqlAcpReportConnectionAttempt,
                (current_workspace_id(), connection_admission_id),
            )
            if attempt is None or attempt.state != "admitted":
                raise ValueError("ACP report owner connection was never admitted")
            owner_key = (
                current_workspace_id(),
                root_id,
                connection_admission_id,
                runtime_incarnation,
            )
            existing_owner = session.get(SqlAcpReportOwner, owner_key)
            if existing_owner is not None:
                if existing_owner.journal_id != journal_id:
                    raise ValueError("ACP report runtime incarnation changed its journal")
                return {
                    "current": (
                        state.current_runtime_incarnation == runtime_incarnation
                        and state.current_journal_id == journal_id
                    ),
                    "selector_changed": False,
                }
            journal = session.scalar(
                select(SqlAcpReportJournal).where(
                    SqlAcpReportJournal.workspace_id == current_workspace_id(),
                    SqlAcpReportJournal.journal_id == journal_id,
                )
            )
            if journal is not None and journal.root_conversation_id != root_id:
                raise ValueError("ACP report journal lineage belongs to another root")
            if journal is None:
                journal = SqlAcpReportJournal(
                    workspace_id=current_workspace_id(),
                    root_conversation_id=root_id,
                    journal_id=journal_id,
                    highest_epoch_ordinal=0,
                )
                session.add(journal)

            current_incarnation = state.current_runtime_incarnation
            if current_incarnation is not None:
                if runtime_incarnation < current_incarnation:
                    raise ValueError("ACP report runtime incarnation is stale")
                if runtime_incarnation == current_incarnation:
                    if state.current_journal_id != journal_id:
                        raise ValueError(
                            "ACP report owner reused an incarnation with another journal"
                        )
                    # There is no durable owner tuple for an equal incarnation here;
                    # the current one must have been inserted atomically with state.
                    raise ValueError("ACP report owner identity is inconsistent")
            selector_changed = any(
                value is not None
                for value in (
                    state.current_journal_id,
                    state.current_epoch_ordinal,
                    state.current_native_epoch,
                )
            )
            state.current_runtime_incarnation = runtime_incarnation
            state.current_journal_id = journal_id
            state.current_epoch_ordinal = None
            state.current_native_epoch = None
            session.add(
                SqlAcpReportOwner(
                    workspace_id=current_workspace_id(),
                    root_conversation_id=root_id,
                    connection_admission_id=connection_admission_id,
                    runtime_incarnation=runtime_incarnation,
                    journal_id=journal_id,
                )
            )
            return {"current": True, "selector_changed": selector_changed}

        return run_write_transaction(self._conv_session_immediate, "admit_acp_report_owner", admit)

    def activate_acp_report_epoch(
        self,
        root_id: str,
        connection_admission_id: str,
        runtime_incarnation: int,
        journal_id: str,
        native_epoch: str,
        epoch_ordinal: int,
        *,
        historical_only: bool = False,
    ) -> dict[str, Any]:
        """Bind an epoch, selecting it only for live capability activation.

        Historical-only binding retains replay identity while leaving the root
        selector and journal high-water untouched.
        """
        self._require_acp_reporting_ready()
        _validate_acp_report_owner_identity(
            connection_admission_id, runtime_incarnation, journal_id
        )
        validate_acp_native_identity(native_epoch)
        if (
            isinstance(epoch_ordinal, bool)
            or not isinstance(epoch_ordinal, int)
            or not 1 <= epoch_ordinal <= 2**63 - 1
        ):
            raise ValueError("ACP report epoch ordinal is invalid")
        if not isinstance(historical_only, bool):
            raise ValueError("ACP report historical binding mode is invalid")

        def activate(session: Session) -> tuple[dict[str, Any], str | None]:
            self._lock_conversation(session, root_id)
            state = session.get(SqlAcpReportRootState, (current_workspace_id(), root_id))
            if state is None or (
                state.current_connection_admission_id != connection_admission_id
                or state.current_runtime_incarnation != runtime_incarnation
                or state.current_journal_id != journal_id
            ):
                raise ValueError("ACP report epoch requires the exact current owner")
            owner = session.get(
                SqlAcpReportOwner,
                (
                    current_workspace_id(),
                    root_id,
                    connection_admission_id,
                    runtime_incarnation,
                ),
            )
            journal = session.get(
                SqlAcpReportJournal,
                (current_workspace_id(), root_id, journal_id),
            )
            if owner is None or owner.journal_id != journal_id or journal is None:
                raise ValueError("ACP report epoch lineage was never admitted")

            root_native_epoch = session.scalar(
                select(SqlAcpReportEpoch).where(
                    SqlAcpReportEpoch.workspace_id == current_workspace_id(),
                    SqlAcpReportEpoch.root_conversation_id == root_id,
                    SqlAcpReportEpoch.native_epoch == native_epoch,
                )
            )
            if root_native_epoch is not None and root_native_epoch.journal_id != journal_id:
                raise ValueError("ACP report native epoch was already bound to another journal")

            epoch = session.get(
                SqlAcpReportEpoch,
                (current_workspace_id(), root_id, journal_id, epoch_ordinal),
            )
            by_native = session.scalar(
                select(SqlAcpReportEpoch).where(
                    SqlAcpReportEpoch.workspace_id == current_workspace_id(),
                    SqlAcpReportEpoch.root_conversation_id == root_id,
                    SqlAcpReportEpoch.journal_id == journal_id,
                    SqlAcpReportEpoch.native_epoch == native_epoch,
                )
            )
            if epoch is not None and epoch.native_epoch != native_epoch:
                raise ValueError("ACP report epoch ordinal was reused")
            if by_native is not None and by_native.epoch_ordinal != epoch_ordinal:
                raise ValueError("ACP report native epoch was rebound to another ordinal")
            attempt = session.get(
                SqlAcpReportConnectionAttempt,
                (current_workspace_id(), connection_admission_id),
            )
            attempt_runner_id = attempt.authenticated_runner_id if attempt is not None else None
            if historical_only:
                created_runner_id: str | None = None
                if epoch is None:
                    session.add(
                        SqlAcpReportEpoch(
                            workspace_id=current_workspace_id(),
                            root_conversation_id=root_id,
                            journal_id=journal_id,
                            epoch_ordinal=epoch_ordinal,
                            native_epoch=native_epoch,
                        )
                    )
                    if isinstance(attempt_runner_id, str) and attempt_runner_id:
                        if self._conv_engine is self._engine:
                            self._write_acp_report_epoch_admission_in_session(
                                session,
                                root_id,
                                native_epoch,
                                runner_id=attempt_runner_id,
                                connection_admission_id=connection_admission_id,
                                journal_id=journal_id,
                                epoch_ordinal=epoch_ordinal,
                                historical_only=True,
                            )
                        else:
                            created_runner_id = attempt_runner_id
                return (
                    {"bound": True, "selected": False, "selector_changed": False},
                    created_runner_id,
                )
            if epoch is not None and by_native is not None:
                if (
                    state.current_epoch_ordinal == epoch_ordinal
                    and state.current_native_epoch == native_epoch
                ):
                    return ({"active": True, "selector_changed": False}, None)
                if epoch_ordinal < journal.highest_epoch_ordinal:
                    return (
                        {"active": False, "selected": False, "selector_changed": False},
                        None,
                    )
            elif epoch_ordinal <= journal.highest_epoch_ordinal:
                raise ValueError("ACP report epoch ordinal is below the journal high-water")

            created_runner_id = None
            if epoch is None:
                session.add(
                    SqlAcpReportEpoch(
                        workspace_id=current_workspace_id(),
                        root_conversation_id=root_id,
                        journal_id=journal_id,
                        epoch_ordinal=epoch_ordinal,
                        native_epoch=native_epoch,
                    )
                )
                if isinstance(attempt_runner_id, str) and attempt_runner_id:
                    if self._conv_engine is self._engine:
                        self._write_acp_report_epoch_admission_in_session(
                            session,
                            root_id,
                            native_epoch,
                            runner_id=attempt_runner_id,
                            connection_admission_id=connection_admission_id,
                            journal_id=journal_id,
                            epoch_ordinal=epoch_ordinal,
                            historical_only=False,
                        )
                    else:
                        created_runner_id = attempt_runner_id
            journal.highest_epoch_ordinal = max(journal.highest_epoch_ordinal, epoch_ordinal)
            selector_changed = (
                state.current_journal_id != journal_id
                or state.current_epoch_ordinal != epoch_ordinal
                or state.current_native_epoch != native_epoch
            )
            state.current_epoch_ordinal = epoch_ordinal
            state.current_native_epoch = native_epoch
            return ({"active": True, "selector_changed": selector_changed}, created_runner_id)

        result, created_runner_id = run_write_transaction(
            self._conv_session_immediate,
            "activate_acp_report_epoch",
            activate,
        )
        # In split-DB mode, ONLY the unique SqlAcpReportEpoch insert winner writes
        # immutable lineage after commit; losing or retrying callers never touch
        # metadata, and missing lineage fails closed on current-epoch replays.
        if isinstance(created_runner_id, str) and created_runner_id:
            self._record_acp_report_epoch_admission(
                root_id,
                native_epoch,
                runner_id=created_runner_id,
                connection_admission_id=connection_admission_id,
                journal_id=journal_id,
                epoch_ordinal=epoch_ordinal,
                historical_only=historical_only,
            )
        return result

    def _write_acp_report_epoch_admission_in_session(
        self,
        meta_sess: Session,
        root_conversation_id: str,
        native_epoch: str,
        *,
        runner_id: str,
        connection_admission_id: str,
        journal_id: str,
        epoch_ordinal: int,
        historical_only: bool,
    ) -> None:
        """Write immutable activating runner lineage into an open metadata session."""
        max_entries = 128
        q = select(SqlConversationMetadata).where(
            SqlConversationMetadata.workspace_id == current_workspace_id(),
            SqlConversationMetadata.id == root_conversation_id,
        )
        if self._meta_supports_for_update:
            q = q.with_for_update()
        meta = meta_sess.scalars(q).first()
        if meta is None:
            return
        state, todos, origins = _decode_session_state_private(meta.session_state)
        raw_admissions = state.get(_acp_ext.ACP_EPOCH_ADMISSIONS_STATE_KEY)
        admissions: dict[str, dict[str, Any]] = {}
        if isinstance(raw_admissions, dict):
            for epoch_key, entry in raw_admissions.items():
                if isinstance(epoch_key, str) and isinstance(entry, dict):
                    admissions[epoch_key] = dict(entry)
        if native_epoch in admissions:
            return
        admissions[native_epoch] = {
            "runner_id": runner_id,
            "connection_admission_id": connection_admission_id,
            "journal_id": journal_id,
            "epoch_ordinal": epoch_ordinal,
            "historical_only": historical_only,
        }
        while len(admissions) > max_entries:
            oldest_epoch = next(iter(admissions))
            admissions.pop(oldest_epoch, None)
        state[_acp_ext.ACP_EPOCH_ADMISSIONS_STATE_KEY] = admissions
        meta.session_state = _encode_session_state(state, todos, origins)

    def _record_acp_report_epoch_admission(
        self,
        root_conversation_id: str,
        native_epoch: str,
        *,
        runner_id: str,
        connection_admission_id: str,
        journal_id: str,
        epoch_ordinal: int,
        historical_only: bool,
    ) -> None:
        """Persist immutable activating runner lineage for one admitted native epoch."""

        def write(meta_sess: Session) -> None:
            self._write_acp_report_epoch_admission_in_session(
                meta_sess,
                root_conversation_id,
                native_epoch,
                runner_id=runner_id,
                connection_admission_id=connection_admission_id,
                journal_id=journal_id,
                epoch_ordinal=epoch_ordinal,
                historical_only=historical_only,
            )

        run_write_transaction(self._session_immediate, "record_acp_report_epoch_admission", write)

    def get_acp_report_epoch_admission(
        self, root_conversation_id: str, native_epoch: str
    ) -> dict[str, Any] | None:
        """Read persisted activation lineage for one admitted ACP native epoch."""
        with self._session("get_acp_report_epoch_admission") as meta_sess:
            meta = meta_sess.get(
                SqlConversationMetadata, (current_workspace_id(), root_conversation_id)
            )
            if meta is None or not meta.session_state:
                return None
            state, _todos, _origins = _decode_session_state_private(meta.session_state)
            raw_admissions = state.get(_acp_ext.ACP_EPOCH_ADMISSIONS_STATE_KEY)
            if not isinstance(raw_admissions, dict):
                return None
            entry = raw_admissions.get(native_epoch)
            return dict(entry) if isinstance(entry, dict) else None

    def get_acp_session_observation(self, conversation_id: str) -> dict[str, Any] | None:
        """Read one observation through the shared bounded projection."""
        return self.get_acp_session_observations([conversation_id]).get(conversation_id)

    def get_acp_session_observations(
        self, conversation_ids: list[str]
    ) -> dict[str, dict[str, Any]]:
        """Hydrate a bounded batch of observations with selected-source status.

        Current rows are resolved through the root selector and immutable
        journal/ordinal/native-epoch binding. For an ID without a selected row,
        a single unambiguous historical association is still returned with
        ``source_current=False``; ambiguous mappings are omitted.
        """
        if len(conversation_ids) > _ACP_OBSERVATION_MAX_IDS:
            raise ValueError("ACP observation request exceeds its input limit")
        if any(
            not isinstance(conversation_id, str)
            or not conversation_id
            or len(conversation_id) > 128
            for conversation_id in conversation_ids
        ):
            raise ValueError("ACP observation request contains an invalid conversation id")
        ordered_ids = list(dict.fromkeys(conversation_ids))
        # No up-front ArtifactStore check: sessions without ACP rows read cleanly,
        # and payload hydration still fails loudly on an unconfigured store.
        if not ordered_ids:
            return {}

        result: dict[str, dict[str, Any]] = {}
        with self._conv_session("get_acp_session_observations") as session:
            for batch in batched(ordered_ids, _ACP_OBSERVATION_BATCH_SIZE):
                batch_ids = list(batch)
                requested_root_states = session.scalars(
                    select(SqlAcpReportRootState).where(
                        SqlAcpReportRootState.workspace_id == current_workspace_id(),
                        SqlAcpReportRootState.root_conversation_id.in_(batch_ids),
                    )
                ).all()
                requested_root_ids = {
                    state.root_conversation_id for state in requested_root_states
                }
                child_ids = [
                    conversation_id
                    for conversation_id in batch_ids
                    if conversation_id not in requested_root_ids
                ]
                child_rows = (
                    session.scalars(
                        select(SqlAcpSessionAssociation)
                        .where(
                            SqlAcpSessionAssociation.workspace_id == current_workspace_id(),
                            SqlAcpSessionAssociation.conversation_id.in_(child_ids),
                            SqlAcpSessionAssociation.parent_native_session_id.is_not(None),
                        )
                        .order_by(
                            SqlAcpSessionAssociation.conversation_id,
                            SqlAcpSessionAssociation.root_conversation_id,
                            SqlAcpSessionAssociation.native_epoch,
                            SqlAcpSessionAssociation.native_session_id,
                        )
                        .limit(2 * len(child_ids) + 1)
                    ).all()
                    if child_ids
                    else []
                )
                if len(child_rows) > 2 * len(child_ids):
                    raise ValueError("ACP child observation row capacity exceeded")

                candidate_root_ids = requested_root_ids | {
                    row.root_conversation_id for row in child_rows
                }
                root_states = (
                    session.scalars(
                        select(SqlAcpReportRootState).where(
                            SqlAcpReportRootState.workspace_id == current_workspace_id(),
                            SqlAcpReportRootState.root_conversation_id.in_(candidate_root_ids),
                        )
                    ).all()
                    if candidate_root_ids
                    else []
                )
                selected_epoch_keys = [
                    (
                        state.root_conversation_id,
                        state.current_journal_id,
                        state.current_epoch_ordinal,
                    )
                    for state in root_states
                    if state.current_journal_id is not None
                    and state.current_epoch_ordinal is not None
                    and state.current_native_epoch is not None
                ]
                selected_epochs = (
                    session.scalars(
                        select(SqlAcpReportEpoch).where(
                            SqlAcpReportEpoch.workspace_id == current_workspace_id(),
                            tuple_(
                                SqlAcpReportEpoch.root_conversation_id,
                                SqlAcpReportEpoch.journal_id,
                                SqlAcpReportEpoch.epoch_ordinal,
                            ).in_(selected_epoch_keys),
                        )
                    ).all()
                    if selected_epoch_keys
                    else []
                )
                epoch_by_key = {
                    (epoch.root_conversation_id, epoch.journal_id, epoch.epoch_ordinal): epoch
                    for epoch in selected_epochs
                }
                active_epoch_by_root: dict[str, str] = {}
                for state in root_states:
                    if (
                        state.current_journal_id is None
                        or state.current_epoch_ordinal is None
                        or state.current_native_epoch is None
                    ):
                        continue
                    selected_epoch = epoch_by_key.get(
                        (
                            state.root_conversation_id,
                            state.current_journal_id,
                            state.current_epoch_ordinal,
                        )
                    )
                    if (
                        selected_epoch is not None
                        and selected_epoch.native_epoch == state.current_native_epoch
                    ):
                        active_epoch_by_root[state.root_conversation_id] = (
                            state.current_native_epoch
                        )

                root_keys = [
                    (root_id, active_epoch_by_root[root_id])
                    for root_id in requested_root_ids
                    if root_id in active_epoch_by_root
                ]
                root_rows = (
                    session.scalars(
                        select(SqlAcpSessionAssociation)
                        .where(
                            SqlAcpSessionAssociation.workspace_id == current_workspace_id(),
                            tuple_(
                                SqlAcpSessionAssociation.root_conversation_id,
                                SqlAcpSessionAssociation.native_epoch,
                            ).in_(root_keys),
                            SqlAcpSessionAssociation.conversation_id
                            == SqlAcpSessionAssociation.root_conversation_id,
                            SqlAcpSessionAssociation.parent_native_session_id.is_(None),
                        )
                        .limit(len(root_keys) + 1)
                    ).all()
                    if root_keys
                    else []
                )
                if len(root_rows) > len(root_keys):
                    raise ValueError("ACP root observation row capacity exceeded")
                for row in root_rows:
                    result[row.root_conversation_id] = self._acp_observation_dict(
                        row, source_current=True
                    )

                child_rows_by_id: dict[str, list[SqlAcpSessionAssociation]] = {}
                for row in child_rows:
                    child_rows_by_id.setdefault(row.conversation_id, []).append(row)
                for conversation_id, rows in child_rows_by_id.items():
                    current_rows = [
                        row
                        for row in rows
                        if active_epoch_by_root.get(row.root_conversation_id) == row.native_epoch
                    ]
                    if len(current_rows) == 1:
                        result[conversation_id] = self._acp_observation_dict(
                            current_rows[0], source_current=True
                        )
                    elif not current_rows and len(rows) == 1:
                        result[conversation_id] = self._acp_observation_dict(
                            rows[0], source_current=False
                        )
        return result

    def _acp_observation_dict(
        self, row: SqlAcpSessionAssociation, *, source_current: bool
    ) -> dict[str, Any]:
        """Build the public observation projection from one immutable row."""
        observation = self._load_acp_payload_value(
            row.observation_json,
            workspace_id=row.workspace_id,
            root_conversation_id=row.root_conversation_id,
            row_identity=(row.native_epoch, row.native_session_id),
            field_name="observation",
        )
        if not isinstance(observation, dict):
            raise ValueError("ACP stored observation is malformed")
        state = observation.get("state")
        if not isinstance(state, dict) or not isinstance(state.get("present"), bool):
            state = None
        return {
            "state": state,
            "source_current": source_current,
            "state_ingress_sequence": row.state_ingress_sequence,
            "state_observed_at": row.state_observed_at,
            "last_ingress_sequence": row.last_ingress_sequence,
            "last_reported_at": row.last_reported_at,
            **{
                field_name: observation[field_name]
                for field_name in (
                    "session_info",
                    "usage",
                    "config_options",
                    "mode",
                    "plan",
                    "transport",
                    *_acp_ext.OBS_KEYS,  # acp-ext: observation-projection
                )
                if field_name in observation
            },
            # ACP v1 session updates carry no heartbeat or terminal receipt.
            "transport_unconfirmed": True,
        }

    def validate_acp_session_report_order(
        self,
        *,
        root_conversation_id: str,
        connection_admission_id: str,
        runtime_incarnation: int,
        journal_id: str,
        journal_sequence: int,
        epoch_ordinal: int,
        native_epoch: str,
        ingress_sequence: int,
        source_id: str,
        payload_hash: str,
        root_native_session_id: str,
    ) -> None:
        """Check v3 delivery authority and report position before child creation."""

        def check(session: Session) -> None:
            self._lock_conversation(session, root_conversation_id)
            receipt, _origin_is_active = self._validate_acp_report_delivery_origin(
                session,
                root_conversation_id=root_conversation_id,
                connection_admission_id=connection_admission_id,
                runtime_incarnation=runtime_incarnation,
                journal_id=journal_id,
                journal_sequence=journal_sequence,
                epoch_ordinal=epoch_ordinal,
                native_epoch=native_epoch,
                ingress_sequence=ingress_sequence,
                source_id=source_id,
                payload_hash=payload_hash,
            )
            epoch_roots = session.scalars(
                select(SqlAcpSessionAssociation).where(
                    SqlAcpSessionAssociation.workspace_id == current_workspace_id(),
                    SqlAcpSessionAssociation.root_conversation_id == root_conversation_id,
                    SqlAcpSessionAssociation.native_epoch == native_epoch,
                    SqlAcpSessionAssociation.parent_native_session_id.is_(None),
                )
            ).all()
            if any(row.native_session_id != root_native_session_id for row in epoch_roots):
                raise ValueError("ACP root native session identity changed within its epoch")
            if receipt is not None:
                return

        run_write_transaction(
            self._conv_session_immediate, "check_acp_session_report_order", check
        )

    def _validate_acp_report_delivery_origin(
        self,
        session: Session,
        *,
        root_conversation_id: str,
        connection_admission_id: str,
        runtime_incarnation: int,
        journal_id: str,
        journal_sequence: int,
        epoch_ordinal: int,
        native_epoch: str,
        ingress_sequence: int,
        source_id: str,
        payload_hash: str,
        allow_pending_payload_hash_mismatch: bool = False,
    ) -> tuple[SqlAcpSessionReportReceipt | None, bool]:
        """Validate owner, epoch, and the immutable position/source receipt tuple."""
        _validate_acp_report_owner_identity(
            connection_admission_id, runtime_incarnation, journal_id
        )
        validate_acp_native_identity(native_epoch)
        for value, name in (
            (journal_sequence, "journal sequence"),
            (epoch_ordinal, "epoch ordinal"),
            (ingress_sequence, "ingress sequence"),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 1 <= value <= 2**63 - 1
            ):
                raise ValueError(f"ACP report {name} is invalid")
        if (
            not isinstance(source_id, str)
            or len(source_id) != 69
            or not source_id.startswith("acp2:")
            or not isinstance(payload_hash, str)
            or len(payload_hash) != 64
            or any(character not in "0123456789abcdef" for character in payload_hash)
        ):
            raise ValueError("ACP report source or payload identity is invalid")

        owner = session.get(
            SqlAcpReportOwner,
            (
                current_workspace_id(),
                root_conversation_id,
                connection_admission_id,
                runtime_incarnation,
            ),
        )
        journal = session.get(
            SqlAcpReportJournal,
            (current_workspace_id(), root_conversation_id, journal_id),
        )
        epoch = session.get(
            SqlAcpReportEpoch,
            (current_workspace_id(), root_conversation_id, journal_id, epoch_ordinal),
        )
        if owner is None or owner.journal_id != journal_id or journal is None:
            raise ValueError("ACP report delivery owner was never admitted")
        if epoch is None or epoch.native_epoch != native_epoch:
            raise ValueError("ACP report native epoch was never activated for this journal")

        position = session.get(
            SqlAcpSessionReportReceipt,
            (
                current_workspace_id(),
                root_conversation_id,
                journal_id,
                journal_sequence,
            ),
        )
        source_receipt = session.scalar(
            select(SqlAcpSessionReportReceipt).where(
                SqlAcpSessionReportReceipt.workspace_id == current_workspace_id(),
                SqlAcpSessionReportReceipt.root_conversation_id == root_conversation_id,
                SqlAcpSessionReportReceipt.source_id == source_id,
            )
        )
        ingress_receipt = session.scalar(
            select(SqlAcpSessionReportReceipt).where(
                SqlAcpSessionReportReceipt.workspace_id == current_workspace_id(),
                SqlAcpSessionReportReceipt.root_conversation_id == root_conversation_id,
                SqlAcpSessionReportReceipt.journal_id == journal_id,
                SqlAcpSessionReportReceipt.native_epoch == native_epoch,
                SqlAcpSessionReportReceipt.ingress_sequence == ingress_sequence,
            )
        )

        def matches(receipt: SqlAcpSessionReportReceipt) -> bool:
            return (
                receipt.journal_id == journal_id
                and receipt.journal_sequence == journal_sequence
                and receipt.epoch_ordinal == epoch_ordinal
                and receipt.native_epoch == native_epoch
                and receipt.ingress_sequence == ingress_sequence
                and receipt.source_id == source_id
                and (
                    receipt.payload_hash == payload_hash
                    or (allow_pending_payload_hash_mismatch and not receipt.applied)
                )
            )

        for receipt in (position, source_receipt, ingress_receipt):
            if receipt is not None and not matches(receipt):
                raise ValueError("ACP report source, position, or origin was reused")
        if position is not None:
            if source_receipt is not position or ingress_receipt is not position:
                raise ValueError("ACP report immutable origin mapping is inconsistent")
            return position, self._acp_report_origin_is_active(
                session,
                root_conversation_id,
                connection_admission_id,
                runtime_incarnation,
                journal_id,
                epoch_ordinal,
                native_epoch,
            )
        if source_receipt is not None or ingress_receipt is not None:
            raise ValueError(
                "ACP report source or ingress identity was reused at another position"
            )

        # Root serialization plus the exact +1 checks allow only one pending
        # tail per journal/epoch, so the applied filter skips at most that row.
        applied_journal_sequence = (
            session.scalar(
                select(SqlAcpSessionReportReceipt.journal_sequence)
                .where(
                    SqlAcpSessionReportReceipt.workspace_id == current_workspace_id(),
                    SqlAcpSessionReportReceipt.root_conversation_id == root_conversation_id,
                    SqlAcpSessionReportReceipt.journal_id == journal_id,
                    SqlAcpSessionReportReceipt.applied.is_(True),
                )
                .order_by(SqlAcpSessionReportReceipt.journal_sequence.desc())
                .limit(1)
            )
            or 0
        )
        applied_ingress_sequence = (
            session.scalar(
                select(SqlAcpSessionReportReceipt.ingress_sequence)
                .where(
                    SqlAcpSessionReportReceipt.workspace_id == current_workspace_id(),
                    SqlAcpSessionReportReceipt.root_conversation_id == root_conversation_id,
                    SqlAcpSessionReportReceipt.journal_id == journal_id,
                    SqlAcpSessionReportReceipt.native_epoch == native_epoch,
                    SqlAcpSessionReportReceipt.applied.is_(True),
                )
                .order_by(SqlAcpSessionReportReceipt.ingress_sequence.desc())
                .limit(1)
            )
            or 0
        )
        if journal_sequence != applied_journal_sequence + 1:
            raise ValueError("ACP report journal sequence is not contiguous")
        if ingress_sequence != applied_ingress_sequence + 1:
            raise ValueError("ACP report ingress sequence is not contiguous")
        return None, self._acp_report_origin_is_active(
            session,
            root_conversation_id,
            connection_admission_id,
            runtime_incarnation,
            journal_id,
            epoch_ordinal,
            native_epoch,
        )

    @staticmethod
    def _acp_report_origin_is_active(
        session: Session,
        root_conversation_id: str,
        connection_admission_id: str,
        runtime_incarnation: int,
        journal_id: str,
        epoch_ordinal: int,
        native_epoch: str,
    ) -> bool:
        state = session.get(SqlAcpReportRootState, (current_workspace_id(), root_conversation_id))
        return bool(
            state is not None
            and state.current_connection_admission_id == connection_admission_id
            and state.current_runtime_incarnation == runtime_incarnation
            and state.current_journal_id == journal_id
            and state.current_epoch_ordinal == epoch_ordinal
            and state.current_native_epoch == native_epoch
        )

    def reserve_acp_session_report(
        self,
        *,
        root_conversation_id: str,
        connection_admission_id: str,
        runtime_incarnation: int,
        journal_id: str,
        journal_sequence: int,
        epoch_ordinal: int,
        native_epoch: str,
        ingress_sequence: int,
        source_id: str,
        payload_hash: str,
        context_generation: str,
        root_native_session_id: str,
        target_session_id: str,
        parent_session_id: str,
        action_origin: dict[str, Any] | None = None,
    ) -> None:
        """Durably admit an association report before creating its child row.

        A pending receipt is recoverable by replaying the same source/hash.
        The root row lock serializes contenders across server processes, while
        only applied receipts advance the sequence expected by later reports.
        """
        self._require_acp_reporting_ready()
        validate_acp_native_identity(
            native_epoch, root_native_session_id, target_session_id, parent_session_id
        )
        if ingress_sequence < 1:
            raise ValueError("ACP ingress sequence must be positive")

        def reserve(session: Session) -> None:
            self._lock_conversation(session, root_conversation_id)
            existing_receipt, _is_active = self._validate_acp_report_delivery_origin(
                session,
                root_conversation_id=root_conversation_id,
                connection_admission_id=connection_admission_id,
                runtime_incarnation=runtime_incarnation,
                journal_id=journal_id,
                journal_sequence=journal_sequence,
                epoch_ordinal=epoch_ordinal,
                native_epoch=native_epoch,
                ingress_sequence=ingress_sequence,
                source_id=source_id,
                payload_hash=payload_hash,
            )
            if existing_receipt is not None and existing_receipt.applied:
                return

            epoch_roots = session.scalars(
                select(SqlAcpSessionAssociation).where(
                    SqlAcpSessionAssociation.workspace_id == current_workspace_id(),
                    SqlAcpSessionAssociation.root_conversation_id == root_conversation_id,
                    SqlAcpSessionAssociation.native_epoch == native_epoch,
                    SqlAcpSessionAssociation.parent_native_session_id.is_(None),
                )
            ).all()
            if any(row.native_session_id != root_native_session_id for row in epoch_roots):
                raise ValueError("ACP root native session identity changed within its epoch")

            root_key = (
                current_workspace_id(),
                root_conversation_id,
                native_epoch,
                root_native_session_id,
            )
            root_row = session.get(SqlAcpSessionAssociation, root_key)
            if root_row is not None and (
                root_row.context_generation != context_generation
                or root_row.conversation_id != root_conversation_id
                or root_row.parent_native_session_id is not None
            ):
                raise ValueError("ACP root session identity changed within its native epoch")

            parent_key = (
                current_workspace_id(),
                root_conversation_id,
                native_epoch,
                parent_session_id,
            )
            parent_row = (
                root_row
                if parent_session_id == root_native_session_id
                else session.get(SqlAcpSessionAssociation, parent_key)
            )
            if parent_session_id == root_native_session_id and root_row is None:
                parent_context_generation = context_generation
            else:
                parent_context_generation = (
                    parent_row.context_generation if parent_row is not None else None
                )
            if parent_context_generation != context_generation:
                raise ValueError("ACP child association has no validated parent")

            target_key = (
                current_workspace_id(),
                root_conversation_id,
                native_epoch,
                target_session_id,
            )
            target_row = session.get(SqlAcpSessionAssociation, target_key)
            if target_row is not None and (
                target_row.context_generation != context_generation
                or target_row.parent_native_session_id != parent_session_id
            ):
                raise ValueError("ACP child association attempted to change its owner")
            if target_row is not None and action_origin is not None:
                stored_origin = (
                    self._load_acp_payload_value(
                        target_row.action_origin_json,
                        workspace_id=target_row.workspace_id,
                        root_conversation_id=target_row.root_conversation_id,
                        row_identity=(target_row.native_epoch, target_row.native_session_id),
                        field_name="action_origin",
                    )
                    if target_row.action_origin_json
                    else None
                )
                if stored_origin != action_origin:
                    raise ValueError("ACP child action origin cannot be retargeted")

            if root_row is None:
                root_identity = (native_epoch, root_native_session_id)
                root_row = SqlAcpSessionAssociation(
                    workspace_id=current_workspace_id(),
                    root_conversation_id=root_conversation_id,
                    native_epoch=native_epoch,
                    native_session_id=root_native_session_id,
                    context_generation=context_generation,
                    parent_native_session_id=None,
                    conversation_id=root_conversation_id,
                    association_source_id=None,
                    association_json=self._store_acp_payload_value(
                        workspace_id=current_workspace_id(),
                        root_conversation_id=root_conversation_id,
                        row_identity=root_identity,
                        field_name="association",
                        value={},
                    ),
                    observation_json=self._store_acp_payload_value(
                        workspace_id=current_workspace_id(),
                        root_conversation_id=root_conversation_id,
                        row_identity=root_identity,
                        field_name="observation",
                        value={},
                    ),
                    state_ingress_sequence=None,
                    state_observed_at=None,
                    last_reported_at=None,
                    action_origin_json=None,
                    last_ingress_sequence=0,
                )
                session.add(root_row)

            if existing_receipt is None:
                session.add(
                    SqlAcpSessionReportReceipt(
                        workspace_id=current_workspace_id(),
                        root_conversation_id=root_conversation_id,
                        journal_id=journal_id,
                        journal_sequence=journal_sequence,
                        epoch_ordinal=epoch_ordinal,
                        native_epoch=native_epoch,
                        ingress_sequence=ingress_sequence,
                        connection_admission_id=connection_admission_id,
                        runtime_incarnation=runtime_incarnation,
                        source_id=source_id,
                        payload_hash=payload_hash,
                        applied=False,
                    )
                )

        with _acp_payload_write_attempt():
            run_write_transaction(
                self._conv_session_immediate, "reserve_acp_session_report", reserve
            )

    def _delete_conversation_metadata_rows(self, conversation_ids: list[str]) -> None:
        """Delete orphaned metadata rows for conversations removed during rollback."""
        if not conversation_ids:
            return

        def write(meta_sess: Session) -> None:
            meta_sess.execute(
                delete(SqlConversationMetadata).where(
                    SqlConversationMetadata.workspace_id == current_workspace_id(),
                    SqlConversationMetadata.id.in_(conversation_ids),
                )
            )

        run_write_transaction(self._session_immediate, "delete_orphan_acp_child_metadata", write)

    def is_applied_acp_session_report_replay(
        self,
        *,
        root_conversation_id: str,
        connection_admission_id: str,
        runtime_incarnation: int,
        journal_id: str,
        journal_sequence: int,
        epoch_ordinal: int,
        native_epoch: str,
        ingress_sequence: int,
        source_id: str,
        payload_hash: str,
    ) -> bool:
        """Return whether this exact report tuple already has an applied receipt."""
        self._require_acp_reporting_ready()
        if (
            isinstance(journal_sequence, bool)
            or not isinstance(journal_sequence, int)
            or not 1 <= journal_sequence <= 2**63 - 1
            or not isinstance(journal_id, str)
            or not journal_id
        ):
            return False
        with self._conv_session("check_applied_acp_session_report_replay") as session:
            try:
                existing = session.get(
                    SqlAcpSessionReportReceipt,
                    (current_workspace_id(), root_conversation_id, journal_id, journal_sequence),
                )
            except (TypeError, ValueError):
                return False
            if existing is None or not existing.applied:
                return False
            try:
                receipt, _origin_is_active = self._validate_acp_report_delivery_origin(
                    session,
                    root_conversation_id=root_conversation_id,
                    connection_admission_id=connection_admission_id,
                    runtime_incarnation=runtime_incarnation,
                    journal_id=journal_id,
                    journal_sequence=journal_sequence,
                    epoch_ordinal=epoch_ordinal,
                    native_epoch=native_epoch,
                    ingress_sequence=ingress_sequence,
                    source_id=source_id,
                    payload_hash=payload_hash,
                )
            except (TypeError, ValueError):
                return False
            return receipt is not None and bool(receipt.applied)

    @staticmethod
    def _normalize_pending_acp_children(raw_pending: Any) -> dict[str, list[str]]:
        if not isinstance(raw_pending, dict):
            return {}
        normalized: dict[str, list[str]] = {}
        for key, value in raw_pending.items():
            if not isinstance(key, str) or not key:
                continue
            if isinstance(value, str) and value:
                normalized[key] = [value]
            elif isinstance(value, list):
                ids = list(dict.fromkeys(item for item in value if isinstance(item, str) and item))
                if ids:
                    normalized[key] = ids
        return normalized

    def _record_pending_acp_child(
        self, root_conversation_id: str, source_id: str, child_id: str
    ) -> None:
        """Record a pre-generated child ID before inserting its conversation row."""

        def write(meta_sess: Session) -> None:
            q = select(SqlConversationMetadata).where(
                SqlConversationMetadata.workspace_id == current_workspace_id(),
                SqlConversationMetadata.id == root_conversation_id,
            )
            if self._meta_supports_for_update:
                q = q.with_for_update()
            root_meta = meta_sess.scalars(q).first()
            if root_meta is None:
                return
            state, todos, origins = _decode_session_state_private(root_meta.session_state)
            pending = self._normalize_pending_acp_children(
                state.get(_acp_ext.ACP_PENDING_CHILDREN_STATE_KEY)
            )
            entries = pending.setdefault(source_id, [])
            if child_id not in entries:
                entries.append(child_id)
            state[_acp_ext.ACP_PENDING_CHILDREN_STATE_KEY] = pending
            root_meta.session_state = _encode_session_state(state, todos, origins)

        run_write_transaction(self._session_immediate, "record_pending_acp_child", write)

    def _get_pending_acp_children(self, root_conversation_id: str, source_id: str) -> list[str]:
        """Read pending-reservation child IDs recorded for one report source."""
        with self._session("get_pending_acp_child") as meta_sess:
            meta = meta_sess.get(
                SqlConversationMetadata,
                (current_workspace_id(), root_conversation_id),
            )
            if meta is None or not meta.session_state:
                return []
            state, _todos, _origins = _decode_session_state_private(meta.session_state)
            pending = self._normalize_pending_acp_children(
                state.get(_acp_ext.ACP_PENDING_CHILDREN_STATE_KEY)
            )
            return list(pending.get(source_id, ()))

    def _clear_pending_acp_child(
        self,
        root_conversation_id: str,
        source_id: str,
        *,
        expected_child_id: str | None = None,
    ) -> list[str]:
        """Clear a pending-reservation child marker and return removed child IDs."""

        def write(meta_sess: Session) -> list[str]:
            q = select(SqlConversationMetadata).where(
                SqlConversationMetadata.workspace_id == current_workspace_id(),
                SqlConversationMetadata.id == root_conversation_id,
            )
            if self._meta_supports_for_update:
                q = q.with_for_update()
            meta = meta_sess.scalars(q).first()
            if meta is None or not meta.session_state:
                return []
            state, todos, origins = _decode_session_state_private(meta.session_state)
            pending = self._normalize_pending_acp_children(
                state.get(_acp_ext.ACP_PENDING_CHILDREN_STATE_KEY)
            )
            entries = pending.get(source_id)
            if not entries:
                return []
            if expected_child_id is None:
                removed = list(pending.pop(source_id, []))
            else:
                if expected_child_id not in entries:
                    return []
                removed = [expected_child_id]
                remaining = [cid for cid in entries if cid != expected_child_id]
                if remaining:
                    pending[source_id] = remaining
                else:
                    pending.pop(source_id, None)
            if pending:
                state[_acp_ext.ACP_PENDING_CHILDREN_STATE_KEY] = pending
            else:
                state.pop(_acp_ext.ACP_PENDING_CHILDREN_STATE_KEY, None)
            meta.session_state = _encode_session_state(state, todos, origins)
            return removed

        return run_write_transaction(self._session_immediate, "clear_pending_acp_child", write)

    @staticmethod
    def _delete_unreferenced_acp_child_under_lock(
        session: Session,
        *,
        root_conversation_id: str,
        child_id: str,
    ) -> bool:
        """Delete an orphan child row under the root lock if no association references it."""
        if not child_id or child_id == root_conversation_id:
            return False
        workspace_id = current_workspace_id()
        referenced = session.scalar(
            select(SqlAcpSessionAssociation.conversation_id)
            .where(
                SqlAcpSessionAssociation.workspace_id == workspace_id,
                SqlAcpSessionAssociation.root_conversation_id == root_conversation_id,
                SqlAcpSessionAssociation.conversation_id == child_id,
            )
            .limit(1)
        )
        if referenced is not None:
            return False
        child = session.get(SqlConversation, (workspace_id, child_id))
        if child is None:
            return True
        owner = session.get(SqlConversation, (workspace_id, root_conversation_id))
        expected_tree_root_id = (
            (owner.root_conversation_id or owner.id) if owner is not None else root_conversation_id
        )
        if child.root_conversation_id != expected_tree_root_id:
            return False
        ancestor_id = child.parent_conversation_id
        visited: set[str] = {child_id}
        while ancestor_id is not None and ancestor_id != root_conversation_id:
            if ancestor_id in visited:
                return False
            visited.add(ancestor_id)
            ancestor = session.get(SqlConversation, (workspace_id, ancestor_id))
            if ancestor is None:
                return False
            ancestor_id = ancestor.parent_conversation_id
        if ancestor_id != root_conversation_id:
            return False
        session.execute(
            delete(SqlConversationLabel).where(
                SqlConversationLabel.workspace_id == workspace_id,
                SqlConversationLabel.conversation_id == child_id,
            )
        )
        session.execute(
            delete(SqlConversation).where(
                SqlConversation.workspace_id == workspace_id,
                SqlConversation.id == child_id,
            )
        )
        return True

    def _record_skipped_acp_association_target(
        self,
        root_conversation_id: str,
        native_epoch: str,
        target_session_id: str,
        *,
        active_native_epoch: str | None = None,
    ) -> None:
        """Persist a tombstoned association target for the active native epoch."""
        max_superseded_epochs = 2

        def write(meta_sess: Session) -> None:
            q = select(SqlConversationMetadata).where(
                SqlConversationMetadata.workspace_id == current_workspace_id(),
                SqlConversationMetadata.id == root_conversation_id,
            )
            if self._meta_supports_for_update:
                q = q.with_for_update()
            meta = meta_sess.scalars(q).first()
            if meta is None:
                return
            state, todos, origins = _decode_session_state_private(meta.session_state)
            raw_targets = state.get(_acp_ext.ACP_SKIPPED_TARGETS_STATE_KEY)
            targets_by_epoch: dict[str, list[str]] = {}
            if isinstance(raw_targets, dict):
                for epoch_key, epoch_targets in raw_targets.items():
                    if isinstance(epoch_key, str) and isinstance(epoch_targets, list):
                        targets_by_epoch[epoch_key] = [
                            entry for entry in epoch_targets if isinstance(entry, str)
                        ]
            elif isinstance(raw_targets, list):
                for entry in raw_targets:
                    if (
                        isinstance(entry, list)
                        and len(entry) == 2
                        and isinstance(entry[0], str)
                        and isinstance(entry[1], str)
                    ):
                        bucket = targets_by_epoch.setdefault(entry[0], [])
                        if entry[1] not in bucket:
                            bucket.append(entry[1])

            bucket = targets_by_epoch.setdefault(native_epoch, [])
            if target_session_id not in bucket:
                bucket.append(target_session_id)

            # Never evict entries from the active epoch; prune only superseded epochs.
            keep_epochs = {native_epoch}
            if isinstance(active_native_epoch, str) and active_native_epoch:
                keep_epochs.add(active_native_epoch)
            superseded_epochs = [
                epoch_key for epoch_key in targets_by_epoch if epoch_key not in keep_epochs
            ]
            if len(superseded_epochs) > max_superseded_epochs:
                for old_epoch in superseded_epochs[:-max_superseded_epochs]:
                    targets_by_epoch.pop(old_epoch, None)

            state[_acp_ext.ACP_SKIPPED_TARGETS_STATE_KEY] = targets_by_epoch
            meta.session_state = _encode_session_state(state, todos, origins)

        run_write_transaction(
            self._session_immediate, "record_skipped_acp_association_target", write
        )

    def is_skipped_acp_association_target(
        self,
        root_conversation_id: str,
        native_epoch: str,
        target_session_id: str,
    ) -> bool:
        """Return whether an association target was durably tombstoned."""
        with self._session("is_skipped_acp_association_target") as meta_sess:
            meta = meta_sess.get(
                SqlConversationMetadata, (current_workspace_id(), root_conversation_id)
            )
            if meta is None or not meta.session_state:
                return False
            state, _todos, _origins = _decode_session_state_private(meta.session_state)
            raw_targets = state.get(_acp_ext.ACP_SKIPPED_TARGETS_STATE_KEY)
            if isinstance(raw_targets, dict):
                epoch_targets = raw_targets.get(native_epoch)
                return isinstance(epoch_targets, list) and target_session_id in epoch_targets
            if isinstance(raw_targets, list):
                return [native_epoch, target_session_id] in raw_targets
            return False

    def clear_acp_session_association_origin(
        self,
        root_conversation_id: str,
        native_epoch: str,
        native_session_id: str,
        *,
        expected_origin_token: str | None = None,
    ) -> bool:
        """Clear stored action-origin metadata on an ACP session association."""
        self._require_acp_reporting_ready()

        def write(session: Session) -> bool:
            self._lock_conversation(session, root_conversation_id)
            row = session.get(
                SqlAcpSessionAssociation,
                (
                    current_workspace_id(),
                    root_conversation_id,
                    native_epoch,
                    native_session_id,
                ),
            )
            if row is None:
                return False
            if expected_origin_token is not None:
                if not row.action_origin_json:
                    return False
                stored_origin = self._load_acp_payload_value(
                    row.action_origin_json,
                    workspace_id=row.workspace_id,
                    root_conversation_id=root_conversation_id,
                    row_identity=(row.native_epoch, row.native_session_id),
                    field_name="action_origin",
                )
                if (
                    not isinstance(stored_origin, Mapping)
                    or stored_origin.get("token") != expected_origin_token
                ):
                    return False
            row.action_origin_json = None
            return True

        return run_write_transaction(
            self._conv_session_immediate, "clear_acp_session_association_origin", write
        )

    def create_acp_subagent_conversation_if_reserved(
        self,
        *,
        root_conversation_id: str,
        parent_conversation_id: str,
        journal_id: str,
        journal_sequence: int,
        source_id: str,
        payload_hash: str,
        subagent_id: str,
        title_raw: str,
        description: str,
        agent_id: str,
        runner_id: str | None = None,
    ) -> tuple[str, bool]:
        """Create or adopt a child conversation while its report reservation is pending."""
        self._require_acp_reporting_ready()
        now = now_epoch()
        new_id = generate_conversation_id()
        title = f"{title_raw}:{subagent_id}"
        prepared_labels = _prepare_label_updates(
            {
                ACP_SUBAGENT_ID_LABEL_KEY: subagent_id,
                "omnigent.acp.subagent_description": description,
            }
        )
        encoded_overrides = _encode_session_overrides({})

        def write(ap_sess: Session) -> tuple[str, bool]:
            workspace_id = current_workspace_id()
            self._lock_conversation(ap_sess, root_conversation_id)
            receipt = ap_sess.get(
                SqlAcpSessionReportReceipt,
                (workspace_id, root_conversation_id, journal_id, journal_sequence),
            )
            if (
                receipt is None
                or receipt.payload_hash != payload_hash
                or receipt.source_id != source_id
            ):
                raise ValueError("ACP report reservation is no longer pending")
            if receipt.applied:
                existing_applied_id = ap_sess.scalars(
                    select(SqlConversation.id)
                    .join(
                        SqlConversationLabel,
                        and_(
                            SqlConversationLabel.workspace_id == SqlConversation.workspace_id,
                            SqlConversationLabel.conversation_id == SqlConversation.id,
                        ),
                    )
                    .where(
                        SqlConversation.workspace_id == workspace_id,
                        SqlConversation.parent_conversation_id == parent_conversation_id,
                        SqlConversationLabel.key == ACP_SUBAGENT_ID_LABEL_KEY,
                        SqlConversationLabel.value == subagent_id,
                    )
                    .limit(1)
                ).first()
                if existing_applied_id is not None:
                    return existing_applied_id, False
                raise ValueError("ACP report reservation is no longer pending")
            existing_id = ap_sess.scalars(
                select(SqlConversation.id)
                .join(
                    SqlConversationLabel,
                    and_(
                        SqlConversationLabel.workspace_id == SqlConversation.workspace_id,
                        SqlConversationLabel.conversation_id == SqlConversation.id,
                    ),
                )
                .where(
                    SqlConversation.workspace_id == workspace_id,
                    SqlConversation.parent_conversation_id == parent_conversation_id,
                    SqlConversationLabel.key == ACP_SUBAGENT_ID_LABEL_KEY,
                    SqlConversationLabel.value == subagent_id,
                )
                .limit(1)
            ).first()
            if existing_id is not None:
                return existing_id, False
            duplicate_id = ap_sess.scalars(
                select(SqlConversation.id)
                .where(
                    SqlConversation.workspace_id == workspace_id,
                    SqlConversation.parent_conversation_id == parent_conversation_id,
                    SqlConversation.title == title,
                )
                .limit(1)
            ).first()
            if duplicate_id is not None:
                _upsert_prepared_labels(ap_sess, duplicate_id, prepared_labels, now)
                return duplicate_id, False
            parent_row = ap_sess.get(SqlConversation, (workspace_id, parent_conversation_id))
            if parent_row is None:
                raise ConversationNotFoundError(
                    f"parent conversation {parent_conversation_id!r} does not exist"
                )
            row = SqlConversation(
                id=new_id,
                created_at=now,
                updated_at=now,
                title=title,
                parent_conversation_id=parent_conversation_id,
                root_conversation_id=parent_row.root_conversation_id or parent_row.id,
                agent_id=agent_id,
                session_overrides=encoded_overrides,
            )
            ap_sess.add(row)
            _upsert_prepared_labels(ap_sess, new_id, prepared_labels, now)
            return new_id, True

        # Record the pre-generated child ID before creating its row so an
        # interruption immediately after child insertion is still discoverable
        # by skip cleanup, while pre-existing adopted children are never marked.
        self._record_pending_acp_child(root_conversation_id, source_id, new_id)
        try:
            child_id, created_new = run_write_transaction(
                self._conv_session_immediate,
                "create_acp_subagent_conversation_if_reserved",
                write,
            )
        except (ValueError, ConversationNotFoundError):
            # Reservation validation failed before inserting any child row; keep
            # the marker on any other exception whose commit outcome is unknown.
            self._clear_pending_acp_child(
                root_conversation_id, source_id, expected_child_id=new_id
            )
            raise
        if not created_new:
            self._clear_pending_acp_child(
                root_conversation_id, source_id, expected_child_id=new_id
            )
            # Only complete metadata/runner initialization when the matched row
            # belongs to this pending reservation; genuinely pre-existing adopted
            # children are never marked pending and return unchanged.
            if child_id not in self._get_pending_acp_children(root_conversation_id, source_id):
                return child_id, False

        parent_meta = self._get_meta(parent_conversation_id)
        encoded_inference_snapshot = parent_meta.inference_snapshot if parent_meta else None
        encoded_kind = encode_conversation_kind("sub_agent")

        def insert_metadata(meta_sess: Session) -> bool:
            workspace_id = current_workspace_id()
            q = select(SqlConversationMetadata).where(
                SqlConversationMetadata.workspace_id == workspace_id,
                SqlConversationMetadata.id == root_conversation_id,
            )
            if self._meta_supports_for_update:
                q = q.with_for_update()
            meta_sess.scalars(q).first()
            if meta_sess.get(SqlConversationMetadata, (workspace_id, child_id)) is not None:
                return False
            meta_sess.add(
                SqlConversationMetadata(
                    id=child_id,
                    kind=encoded_kind,
                    runner_id=runner_id,
                    sub_agent_name=title_raw,
                    inference_snapshot=encoded_inference_snapshot,
                )
            )
            return True

        try:
            inserted_metadata = run_write_transaction(
                self._session_immediate,
                "insert_acp_subagent_metadata",
                insert_metadata,
            )
        except OmnigentError:

            def discard_if_unreferenced(ap_sess: Session) -> bool:
                self._lock_conversation(ap_sess, root_conversation_id)
                return self._delete_unreferenced_acp_child_under_lock(
                    ap_sess,
                    root_conversation_id=root_conversation_id,
                    child_id=child_id,
                )

            if run_write_transaction(
                self._conv_session_immediate,
                "discard_unreferenced_acp_subagent",
                discard_if_unreferenced,
            ):
                self._clear_pending_acp_child(
                    root_conversation_id, source_id, expected_child_id=child_id
                )
            raise

        def verify_or_cleanup(ap_sess: Session) -> str:
            workspace_id = current_workspace_id()
            self._lock_conversation(ap_sess, root_conversation_id)
            receipt = ap_sess.get(
                SqlAcpSessionReportReceipt,
                (workspace_id, root_conversation_id, journal_id, journal_sequence),
            )
            still_exists = ap_sess.get(SqlConversation, (workspace_id, child_id)) is not None
            if (
                receipt is not None
                and receipt.payload_hash == payload_hash
                and receipt.source_id == source_id
                and still_exists
            ):
                if not receipt.applied:
                    return "pending"
                # A concurrent exact replay adopted and committed this child.
                return "applied"
            deleted_or_absent = self._delete_unreferenced_acp_child_under_lock(
                ap_sess,
                root_conversation_id=root_conversation_id,
                child_id=child_id,
            )
            return "aborted" if deleted_or_absent else "referenced"

        outcome = run_write_transaction(
            self._conv_session_immediate,
            "verify_or_cleanup_reserved_acp_subagent",
            verify_or_cleanup,
        )
        if outcome in {"pending", "applied"}:
            return child_id, inserted_metadata
        if outcome == "aborted":
            self._delete_conversation_metadata_rows([child_id])
            self._clear_pending_acp_child(
                root_conversation_id, source_id, expected_child_id=child_id
            )
        raise ValueError("ACP report reservation is no longer pending")

    def skip_acp_session_report(
        self,
        *,
        root_conversation_id: str,
        connection_admission_id: str,
        runtime_incarnation: int,
        journal_id: str,
        journal_sequence: int,
        epoch_ordinal: int,
        native_epoch: str,
        ingress_sequence: int,
        source_id: str,
        kind: str | None = None,
        target_session_id: str | None = None,
    ) -> dict[str, Any]:
        """Record an applied tombstone receipt so contiguity advances past a dead-lettered seq."""
        self._require_acp_reporting_ready()
        skip_payload_hash = hashlib.sha256(
            json.dumps(
                {
                    "skipped": True,
                    "journal_id": journal_id,
                    "journal_sequence": journal_sequence,
                    "epoch_ordinal": epoch_ordinal,
                    "native_epoch": native_epoch,
                    "ingress_sequence": ingress_sequence,
                    "source_id": source_id,
                },
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        active_native_epoch: str | None = None

        def write(session: Session) -> dict[str, Any]:
            nonlocal active_native_epoch
            workspace_id = current_workspace_id()
            self._lock_conversation(session, root_conversation_id)
            state = session.get(SqlAcpReportRootState, (workspace_id, root_conversation_id))
            if state is None or (
                state.current_connection_admission_id != connection_admission_id
                or state.current_runtime_incarnation != runtime_incarnation
                or state.current_journal_id != journal_id
            ):
                raise ValueError("ACP report skip requires the exact current owner")
            active_native_epoch = state.current_native_epoch
            receipt, _origin_is_active = self._validate_acp_report_delivery_origin(
                session,
                root_conversation_id=root_conversation_id,
                connection_admission_id=connection_admission_id,
                runtime_incarnation=runtime_incarnation,
                journal_id=journal_id,
                journal_sequence=journal_sequence,
                epoch_ordinal=epoch_ordinal,
                native_epoch=native_epoch,
                ingress_sequence=ingress_sequence,
                source_id=source_id,
                payload_hash=skip_payload_hash,
                allow_pending_payload_hash_mismatch=True,
            )
            if receipt is not None:
                if receipt.applied:
                    return {"duplicate": True, "skipped": True}
                receipt.payload_hash = skip_payload_hash
                receipt.connection_admission_id = connection_admission_id
                receipt.runtime_incarnation = runtime_incarnation
                receipt.applied = True
                return {"duplicate": False, "skipped": True}
            session.add(
                SqlAcpSessionReportReceipt(
                    workspace_id=workspace_id,
                    root_conversation_id=root_conversation_id,
                    journal_id=journal_id,
                    journal_sequence=journal_sequence,
                    epoch_ordinal=epoch_ordinal,
                    native_epoch=native_epoch,
                    ingress_sequence=ingress_sequence,
                    connection_admission_id=connection_admission_id,
                    runtime_incarnation=runtime_incarnation,
                    source_id=source_id,
                    payload_hash=skip_payload_hash,
                    applied=True,
                )
            )
            return {"duplicate": False, "skipped": True}

        result = run_write_transaction(
            self._conv_session_immediate, "skip_acp_session_report", write
        )
        # Keep pending-child markers until orphan deletion finishes so a crash
        # after child commit or receipt promotion is recovered by skip retry.
        for orphan_child_id in self._get_pending_acp_children(root_conversation_id, source_id):
            if orphan_child_id == root_conversation_id:
                continue

            def delete_orphan_child(
                session: Session, target_child_id: str = orphan_child_id
            ) -> bool:
                workspace_id = current_workspace_id()
                self._lock_conversation(session, root_conversation_id)
                receipt = session.get(
                    SqlAcpSessionReportReceipt,
                    (workspace_id, root_conversation_id, journal_id, journal_sequence),
                )
                if (
                    receipt is None
                    or not receipt.applied
                    or receipt.payload_hash != skip_payload_hash
                    or receipt.source_id != source_id
                ):
                    return False
                return self._delete_unreferenced_acp_child_under_lock(
                    session,
                    root_conversation_id=root_conversation_id,
                    child_id=target_child_id,
                )

            cleaned = run_write_transaction(
                self._conv_session_immediate,
                "delete_orphan_pending_acp_child",
                delete_orphan_child,
            )
            if cleaned:
                self._delete_conversation_metadata_rows([orphan_child_id])
                self._clear_pending_acp_child(
                    root_conversation_id, source_id, expected_child_id=orphan_child_id
                )
        if (
            kind == "association.patch"
            and isinstance(target_session_id, str)
            and target_session_id
        ):
            self._record_skipped_acp_association_target(
                root_conversation_id,
                native_epoch,
                target_session_id,
                active_native_epoch=active_native_epoch,
            )
        return result

    def apply_acp_session_report(
        self,
        *,
        root_conversation_id: str,
        connection_admission_id: str,
        runtime_incarnation: int,
        journal_id: str,
        journal_sequence: int,
        epoch_ordinal: int,
        native_epoch: str,
        ingress_sequence: int,
        source_id: str,
        payload_hash: str,
        context_generation: str,
        root_native_session_id: str,
        target_session_id: str,
        parent_session_id: str | None,
        conversation_id: str,
        kind: str,
        operation: dict[str, Any],
        action_origin: dict[str, Any] | None = None,
        clear_action_origin_token: str | None = None,
    ) -> dict[str, Any]:
        """Apply one normalized ACP mutation and its replay fence in one AP transaction."""
        self._require_acp_reporting_ready()
        if kind not in {
            "association.patch",
            "observation.patch",
            "entity.upsert",
            "entity.patch",
            "entity.append",
            "tool.references",
        }:
            raise ValueError("unsupported ACP session report kind")
        native_ids = [root_native_session_id, target_session_id]
        if parent_session_id is not None:
            native_ids.append(parent_session_id)
        entity_id = operation.get("entity_id")
        if entity_id is not None:
            native_ids.append(entity_id)
        call_id = operation.get("call_id")
        if call_id is not None:
            native_ids.append(call_id)
        validate_acp_native_identity(native_epoch, *native_ids)
        if kind == "association.patch":
            validate_acp_association_patch(
                _require_string_keyed_object(
                    operation.get("patch"), "ACP association patch must be an object"
                )
            )
        now = now_epoch()

        def write(session: Session) -> dict[str, Any]:
            self._lock_conversation(session, root_conversation_id)
            if conversation_id != root_conversation_id:
                self._lock_conversation(session, conversation_id)
            receipt, _origin_is_active = self._validate_acp_report_delivery_origin(
                session,
                root_conversation_id=root_conversation_id,
                connection_admission_id=connection_admission_id,
                runtime_incarnation=runtime_incarnation,
                journal_id=journal_id,
                journal_sequence=journal_sequence,
                epoch_ordinal=epoch_ordinal,
                native_epoch=native_epoch,
                ingress_sequence=ingress_sequence,
                source_id=source_id,
                payload_hash=payload_hash,
            )
            epoch_roots = session.scalars(
                select(SqlAcpSessionAssociation).where(
                    SqlAcpSessionAssociation.workspace_id == current_workspace_id(),
                    SqlAcpSessionAssociation.root_conversation_id == root_conversation_id,
                    SqlAcpSessionAssociation.native_epoch == native_epoch,
                    SqlAcpSessionAssociation.parent_native_session_id.is_(None),
                )
            ).all()
            if any(row.native_session_id != root_native_session_id for row in epoch_roots):
                raise ValueError("ACP root native session identity changed within its epoch")
            root_key = (
                current_workspace_id(),
                root_conversation_id,
                native_epoch,
                root_native_session_id,
            )
            root_row = session.get(SqlAcpSessionAssociation, root_key)
            if root_row is None:
                root_identity = (native_epoch, root_native_session_id)
                root_row = SqlAcpSessionAssociation(
                    workspace_id=current_workspace_id(),
                    root_conversation_id=root_conversation_id,
                    native_epoch=native_epoch,
                    native_session_id=root_native_session_id,
                    context_generation=context_generation,
                    parent_native_session_id=None,
                    conversation_id=root_conversation_id,
                    association_source_id=None,
                    association_json=self._store_acp_payload_value(
                        workspace_id=current_workspace_id(),
                        root_conversation_id=root_conversation_id,
                        row_identity=root_identity,
                        field_name="association",
                        value={},
                    ),
                    observation_json=self._store_acp_payload_value(
                        workspace_id=current_workspace_id(),
                        root_conversation_id=root_conversation_id,
                        row_identity=root_identity,
                        field_name="observation",
                        value={},
                    ),
                    state_ingress_sequence=None,
                    state_observed_at=None,
                    last_reported_at=None,
                    action_origin_json=None,
                    last_ingress_sequence=0,
                )
                session.add(root_row)
                session.flush()
            elif (
                root_row.context_generation != context_generation
                or root_row.conversation_id != root_conversation_id
                or root_row.parent_native_session_id is not None
            ):
                raise ValueError("ACP root session identity changed within its native epoch")

            if receipt is not None:
                if receipt.applied:
                    target_row = session.get(
                        SqlAcpSessionAssociation,
                        (
                            current_workspace_id(),
                            root_conversation_id,
                            native_epoch,
                            target_session_id,
                        ),
                    )
                    return {
                        "duplicate": True,
                        "association": (
                            self._acp_association_dict(target_row)
                            if target_row is not None
                            else None
                        ),
                        "item": self._acp_report_materialized_item(
                            session,
                            root_conversation_id=root_conversation_id,
                            native_epoch=native_epoch,
                            root_native_session_id=root_native_session_id,
                            native_session_id=target_session_id,
                            conversation_id=(
                                target_row.conversation_id
                                if target_row is not None
                                else conversation_id
                            ),
                            operation=operation,
                        ),
                    }
            target_key = (
                current_workspace_id(),
                root_conversation_id,
                native_epoch,
                target_session_id,
            )
            target_row = session.get(SqlAcpSessionAssociation, target_key)
            if target_session_id == root_native_session_id:
                if conversation_id != root_conversation_id or parent_session_id is not None:
                    raise ValueError("ACP root report has conflicting Omnigent or parent identity")
                target_row = root_row
            elif kind != "association.patch":
                if target_row is None:
                    raise ValueError("ACP report references a session with no association")
                if (
                    target_row.context_generation != context_generation
                    or target_row.conversation_id != conversation_id
                    or target_row.parent_native_session_id != parent_session_id
                ):
                    raise ValueError("ACP report session association changed")

            if kind == "tool.references":
                if target_session_id == root_native_session_id:
                    if "references" not in operation:
                        self._bind_acp_tool_call_report_anchor(
                            session,
                            root_conversation_id=root_conversation_id,
                            journal_id=journal_id,
                            epoch_ordinal=epoch_ordinal,
                            native_epoch=native_epoch,
                            source_id=source_id,
                            context_generation=context_generation,
                            root_native_session_id=root_native_session_id,
                            target_session_id=target_session_id,
                            parent_session_id=parent_session_id,
                            conversation_id=conversation_id,
                            operation=operation,
                            action_origin=action_origin,
                            allow_create=True,
                            allow_source_alias=False,
                        )
                    elif action_origin is not None:
                        self._bind_acp_tool_call_report_anchor(
                            session,
                            root_conversation_id=root_conversation_id,
                            journal_id=journal_id,
                            epoch_ordinal=epoch_ordinal,
                            native_epoch=native_epoch,
                            source_id=source_id,
                            context_generation=context_generation,
                            root_native_session_id=root_native_session_id,
                            target_session_id=target_session_id,
                            parent_session_id=parent_session_id,
                            conversation_id=conversation_id,
                            operation=operation,
                            action_origin=action_origin,
                            allow_create=False,
                            allow_source_alias=True,
                        )
                    else:
                        self._validate_acp_tool_call_report_binding(
                            session,
                            root_conversation_id=root_conversation_id,
                            journal_id=journal_id,
                            epoch_ordinal=epoch_ordinal,
                            native_epoch=native_epoch,
                            context_generation=context_generation,
                            root_native_session_id=root_native_session_id,
                            target_session_id=target_session_id,
                            parent_session_id=parent_session_id,
                            conversation_id=conversation_id,
                            operation=operation,
                        )
                elif action_origin is not None:
                    raise ValueError("ACP child tool references cannot bind a root tool item")

            item: ConversationItem | None = None
            association: dict[str, Any] | None = None
            ext: list[str] = []  # acp-ext: relay
            if kind == "association.patch":
                session_id = operation.get("session_id")
                parent_id = operation.get("parent_session_id")
                patch = operation.get("patch")
                if (
                    session_id != target_session_id
                    or parent_id != parent_session_id
                    or not isinstance(patch, dict)
                ):
                    raise ValueError("ACP association patch identity is inconsistent")
                if session_id == root_native_session_id or parent_id is None:
                    raise ValueError("ACP association patch cannot reannounce the root")
                parent_row = session.get(
                    SqlAcpSessionAssociation,
                    (
                        current_workspace_id(),
                        root_conversation_id,
                        native_epoch,
                        parent_id,
                    ),
                )
                if parent_row is None or parent_row.context_generation != context_generation:
                    raise ValueError("ACP child association has no validated parent")
                if parent_row.conversation_id == conversation_id:
                    raise ValueError("ACP child association would create a self-cycle")
                if target_row is not None and (
                    target_row.context_generation != context_generation
                    or target_row.parent_native_session_id != parent_id
                    or target_row.conversation_id != conversation_id
                ):
                    raise ValueError("ACP child association attempted to reparent a session")
                target_identity = (native_epoch, target_session_id)
                current_association = (
                    self._load_acp_payload_value(
                        target_row.association_json,
                        workspace_id=target_row.workspace_id,
                        root_conversation_id=root_conversation_id,
                        row_identity=target_identity,
                        field_name="association",
                    )
                    if target_row is not None
                    else {}
                )
                current_association.update(patch)
                association_reference = self._store_acp_payload_value(
                    workspace_id=current_workspace_id(),
                    root_conversation_id=root_conversation_id,
                    row_identity=target_identity,
                    field_name="association",
                    value=current_association,
                )
                if target_row is None:
                    target_row = SqlAcpSessionAssociation(
                        workspace_id=current_workspace_id(),
                        root_conversation_id=root_conversation_id,
                        native_epoch=native_epoch,
                        native_session_id=target_session_id,
                        context_generation=context_generation,
                        parent_native_session_id=parent_id,
                        conversation_id=conversation_id,
                        association_source_id=source_id,
                        association_json=association_reference,
                        observation_json=self._store_acp_payload_value(
                            workspace_id=current_workspace_id(),
                            root_conversation_id=root_conversation_id,
                            row_identity=target_identity,
                            field_name="observation",
                            value={},
                        ),
                        state_ingress_sequence=None,
                        state_observed_at=None,
                        last_reported_at=now,
                        action_origin_json=(
                            self._store_acp_payload_value(
                                workspace_id=current_workspace_id(),
                                root_conversation_id=root_conversation_id,
                                row_identity=target_identity,
                                field_name="action_origin",
                                value=action_origin,
                            )
                            if action_origin is not None
                            else None
                        ),
                        last_ingress_sequence=ingress_sequence,
                    )
                    session.add(target_row)
                else:
                    if action_origin is not None:
                        stored_origin = (
                            self._load_acp_payload_value(
                                target_row.action_origin_json,
                                workspace_id=target_row.workspace_id,
                                root_conversation_id=root_conversation_id,
                                row_identity=(
                                    target_row.native_epoch,
                                    target_row.native_session_id,
                                ),
                                field_name="action_origin",
                            )
                            if target_row.action_origin_json
                            else None
                        )
                        if stored_origin != action_origin:
                            raise ValueError("ACP child action origin cannot be retargeted")
                    elif clear_action_origin_token is not None and target_row.action_origin_json:
                        stored_origin = self._load_acp_payload_value(
                            target_row.action_origin_json,
                            workspace_id=target_row.workspace_id,
                            root_conversation_id=root_conversation_id,
                            row_identity=(
                                target_row.native_epoch,
                                target_row.native_session_id,
                            ),
                            field_name="action_origin",
                        )
                        if (
                            isinstance(stored_origin, Mapping)
                            and stored_origin.get("token") == clear_action_origin_token
                        ):
                            target_row.action_origin_json = None
                    target_row.association_json = association_reference
                    target_row.last_ingress_sequence = ingress_sequence
                association = self._acp_association_dict(target_row)
                if "state" in patch:
                    current_observation = self._load_acp_payload_value(
                        target_row.observation_json,
                        workspace_id=target_row.workspace_id,
                        root_conversation_id=root_conversation_id,
                        row_identity=target_identity,
                        field_name="observation",
                    )
                    current_observation["state"] = {
                        "present": True,
                        "value": patch["state"],
                    }
                    target_row.observation_json = self._store_acp_payload_value(
                        workspace_id=target_row.workspace_id,
                        root_conversation_id=root_conversation_id,
                        row_identity=target_identity,
                        field_name="observation",
                        value=current_observation,
                    )
                    target_row.state_ingress_sequence = ingress_sequence
                    target_row.state_observed_at = now
            else:
                if target_row is None:
                    raise ValueError("ACP report target has no durable session association")
                if kind == "observation.patch":
                    observation = operation.get("observation")
                    if not isinstance(observation, dict):
                        raise ValueError("ACP observation patch must be an object")
                    target_identity = (native_epoch, target_session_id)
                    current_observation = self._load_acp_payload_value(
                        target_row.observation_json,
                        workspace_id=target_row.workspace_id,
                        root_conversation_id=root_conversation_id,
                        row_identity=target_identity,
                        field_name="observation",
                    )
                    current_protocol_extensions = current_observation.get("protocol_extensions")
                    incoming_protocol_extensions = observation.get("protocol_extensions")
                    ext = _acp_ext.patch_obs(current_observation, observation)  # acp-ext: relay
                    if isinstance(current_protocol_extensions, dict) and isinstance(
                        incoming_protocol_extensions, dict
                    ):
                        current_observation["protocol_extensions"] = {
                            **current_protocol_extensions,
                            **incoming_protocol_extensions,
                        }
                    target_row.observation_json = self._store_acp_payload_value(
                        workspace_id=target_row.workspace_id,
                        root_conversation_id=root_conversation_id,
                        row_identity=target_identity,
                        field_name="observation",
                        value=current_observation,
                    )
                    if "state" in observation:
                        target_row.state_ingress_sequence = ingress_sequence
                        target_row.state_observed_at = now
                    target_row.last_ingress_sequence = ingress_sequence
                    association = self._acp_association_dict(target_row)
                else:
                    canonical_tool_binding = None
                    canonical_tool_item_type = None
                    if target_session_id == root_native_session_id:
                        canonical_tool_binding, canonical_tool_item_type = (
                            self._resolve_acp_root_tool_item_binding(
                                session,
                                root_conversation_id=root_conversation_id,
                                journal_id=journal_id,
                                epoch_ordinal=epoch_ordinal,
                                native_epoch=native_epoch,
                                context_generation=context_generation,
                                root_native_session_id=root_native_session_id,
                                target_session_id=target_session_id,
                                parent_session_id=parent_session_id,
                                conversation_id=conversation_id,
                                kind=kind,
                                operation=operation,
                                action_origin=action_origin,
                            )
                        )
                    item = self._apply_acp_session_entity(
                        session,
                        root_conversation_id=root_conversation_id,
                        native_epoch=native_epoch,
                        root_native_session_id=root_native_session_id,
                        native_session_id=target_session_id,
                        conversation_id=conversation_id,
                        ingress_sequence=ingress_sequence,
                        kind=kind,
                        operation=operation,
                        now=now,
                        canonical_tool_binding=canonical_tool_binding,
                        canonical_tool_item_type=canonical_tool_item_type,
                    )
                    target_row.last_ingress_sequence = ingress_sequence
                    association = self._acp_association_dict(target_row)

            target_row.last_reported_at = now
            target_row.last_ingress_sequence = ingress_sequence
            association = self._acp_association_dict(target_row)

            if receipt is None:
                session.add(
                    SqlAcpSessionReportReceipt(
                        workspace_id=current_workspace_id(),
                        root_conversation_id=root_conversation_id,
                        journal_id=journal_id,
                        journal_sequence=journal_sequence,
                        epoch_ordinal=epoch_ordinal,
                        native_epoch=native_epoch,
                        ingress_sequence=ingress_sequence,
                        connection_admission_id=connection_admission_id,
                        runtime_incarnation=runtime_incarnation,
                        source_id=source_id,
                        payload_hash=payload_hash,
                        applied=True,
                    )
                )
            else:
                receipt.applied = True
            return _acp_ext.report_res(association, item, ext)  # acp-ext: relay

        with (
            _acp_payload_write_attempt(),
            _acp_ext.opted_scope(
                self.get_acp_session_settings(root_conversation_id)
                if conversation_id == root_conversation_id
                else None
            ),  # acp-ext: relay
        ):
            applied_result = run_write_transaction(
                self._conv_session_immediate,
                "apply_acp_session_report",
                write,
            )
        if kind == "association.patch" and not applied_result.get("duplicate"):
            cleared = self._clear_pending_acp_child(root_conversation_id, source_id)
            if conversation_id in cleared:
                applied_result["created_pending_child"] = True
        return applied_result

    def _acp_report_materialized_item(
        self,
        session: Session,
        *,
        root_conversation_id: str,
        native_epoch: str,
        root_native_session_id: str,
        native_session_id: str,
        conversation_id: str,
        operation: dict[str, Any],
    ) -> ConversationItem | None:
        """Return the current item snapshot when a committed report is replayed."""
        entity_type = operation.get("entity_type", "item")
        entity_id = operation.get("entity_id")
        if entity_type not in {"message", "item"} or not isinstance(entity_id, str):
            return None
        entity = session.get(
            SqlAcpSessionEntity,
            (
                current_workspace_id(),
                root_conversation_id,
                native_epoch,
                native_session_id,
                entity_type,
                entity_id,
            ),
        )
        if entity is None:
            return None
        if entity.item_type is None:
            if entity.references_json is None or entity_type != "item":
                return None
            native_ids = self._load_acp_payload_value(
                entity.references_json,
                workspace_id=entity.workspace_id,
                root_conversation_id=root_conversation_id,
                row_identity=(
                    entity.native_epoch,
                    entity.native_session_id,
                    entity.entity_type,
                    entity.entity_id,
                ),
                field_name="entity_references",
            )
            if not isinstance(native_ids, list):
                return None
            references = self._resolve_acp_tool_references(
                session,
                conversation_id=root_conversation_id,
                native_epoch=native_epoch,
                native_session_ids=native_ids,
            )
            if native_session_id == root_native_session_id:
                return self._patch_root_tool_call_references(
                    session,
                    root_conversation_id=root_conversation_id,
                    native_epoch=native_epoch,
                    call_id=operation.get("call_id", entity_id),
                    references=references,
                    now=now_epoch(),
                )
            return None
        item_row = self._get_unique_conversation_item_row(
            session,
            conversation_id=conversation_id,
            item_id=entity.stable_item_id,
        )
        if item_row is None:
            return None
        if (
            native_session_id == root_native_session_id
            and entity_type == "item"
            and entity.item_type in {"function_call", "function_call_output"}
        ):
            call_id = operation.get("call_id")
            if (
                not isinstance(call_id, str)
                or not call_id
                or len(call_id) > 512
                or len(call_id.encode("utf-8")) > 512
                or entity.entity_id
                != (
                    acp_standard_tool_entity_id(call_id)
                    if entity.item_type == "function_call"
                    else acp_standard_tool_output_entity_id(call_id)
                )
                or not isinstance(entity.response_id, str)
                or not entity.response_id
            ):
                raise ValueError("ACP canonical report replay entity identity is malformed")
            self._validate_acp_scoped_append_item(
                session,
                conversation_id=conversation_id,
                canonical_item_id=entity.stable_item_id,
                item_type=entity.item_type,
                response_id=entity.response_id,
                call_id=call_id,
                stored_item_row=item_row,
            )
            binding = session.scalar(
                select(SqlAcpToolCallItemBinding).where(
                    SqlAcpToolCallItemBinding.workspace_id == current_workspace_id(),
                    SqlAcpToolCallItemBinding.root_conversation_id == root_conversation_id,
                    SqlAcpToolCallItemBinding.native_epoch == native_epoch,
                    SqlAcpToolCallItemBinding.native_call_id == call_id,
                )
            )
            if binding is not None:
                expected_stable_id = acp_standard_canonical_tool_item_id(
                    root_conversation_id, binding.source_id, entity.item_type
                )
                expected_call_item_id = acp_standard_canonical_tool_item_id(
                    root_conversation_id, binding.source_id, "function_call"
                )
                if (
                    entity.stable_item_id != expected_stable_id
                    or entity.response_id != binding.response_id
                    or binding.canonical_item_id not in {None, expected_call_item_id}
                ):
                    raise ValueError("ACP canonical report replay does not match its anchor")
        decoded_data = self._decode_item_data_batch([item_row.data])[0]
        return _to_item(item_row, decoded_data)

    def _acp_association_dict(self, row: SqlAcpSessionAssociation) -> dict[str, Any]:
        row_identity = (row.native_epoch, row.native_session_id)
        return {
            "root_conversation_id": row.root_conversation_id,
            "native_epoch": row.native_epoch,
            "native_session_id": row.native_session_id,
            "context_generation": row.context_generation,
            "parent_native_session_id": row.parent_native_session_id,
            "conversation_id": row.conversation_id,
            "association_source_id": row.association_source_id,
            "association": self._load_acp_payload_value(
                row.association_json,
                workspace_id=row.workspace_id,
                root_conversation_id=row.root_conversation_id,
                row_identity=row_identity,
                field_name="association",
            ),
            "observation": self._load_acp_payload_value(
                row.observation_json,
                workspace_id=row.workspace_id,
                root_conversation_id=row.root_conversation_id,
                row_identity=row_identity,
                field_name="observation",
            ),
            "state_ingress_sequence": row.state_ingress_sequence,
            "state_observed_at": row.state_observed_at,
            "last_reported_at": row.last_reported_at,
            "action_origin": (
                self._load_acp_payload_value(
                    row.action_origin_json,
                    workspace_id=row.workspace_id,
                    root_conversation_id=row.root_conversation_id,
                    row_identity=row_identity,
                    field_name="action_origin",
                )
                if row.action_origin_json
                else None
            ),
            "last_ingress_sequence": row.last_ingress_sequence,
        }

    @staticmethod
    def _merge_acp_message_patch(
        session: Session,
        *,
        root_conversation_id: str,
        native_epoch: str,
        current: Mapping[str, Any],
        patch: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Merge sparse directed-message fields and resolve only trusted links."""
        merged = dict(patch)
        if "acp_session_message" not in patch:
            return merged
        directed_patch = patch["acp_session_message"]
        if directed_patch is None:
            merged["acp_session_message"] = None
            return merged
        if not isinstance(directed_patch, Mapping):
            raise ValueError("ACP directed message metadata must be an object or null")

        existing = current.get("acp_session_message")
        directed = dict(existing) if isinstance(existing, Mapping) else {}
        for field_name in (
            "kind",
            "sender_session_id",
            "recipient_session_id",
            "sender_message_id",
            "recipient_message_id",
        ):
            if field_name in directed_patch:
                directed[field_name] = directed_patch[field_name]
        SqlAlchemyConversationStore._resolve_acp_message_participants(
            session,
            root_conversation_id=root_conversation_id,
            native_epoch=native_epoch,
            item_data={"acp_session_message": directed},
        )
        merged["acp_session_message"] = directed
        return merged

    @staticmethod
    def _resolve_acp_message_participants(
        session: Session,
        *,
        root_conversation_id: str,
        native_epoch: str,
        item_data: dict[str, Any],
    ) -> None:
        """Drop reported Omnigent links and derive links from this epoch's registry."""
        directed = item_data.get("acp_session_message")
        if directed is None:
            return
        if not isinstance(directed, dict):
            raise ValueError("ACP directed message metadata must be an object or null")

        # These values are server-owned and must never be accepted from ACP data.
        directed.pop("sender_conversation_id", None)
        directed.pop("recipient_conversation_id", None)
        for native_field, conversation_field in (
            ("sender_session_id", "sender_conversation_id"),
            ("recipient_session_id", "recipient_conversation_id"),
        ):
            native_session_id = directed.get(native_field)
            if not isinstance(native_session_id, str) or not native_session_id:
                continue
            association = session.get(
                SqlAcpSessionAssociation,
                (
                    current_workspace_id(),
                    root_conversation_id,
                    native_epoch,
                    native_session_id,
                ),
            )
            if association is not None and association.conversation_id:
                directed[conversation_field] = association.conversation_id

    def _apply_acp_session_entity(
        self,
        session: Session,
        *,
        root_conversation_id: str,
        native_epoch: str,
        root_native_session_id: str,
        native_session_id: str,
        conversation_id: str,
        ingress_sequence: int,
        kind: str,
        operation: dict[str, Any],
        now: int,
        canonical_tool_binding: SqlAcpToolCallItemBinding | None = None,
        canonical_tool_item_type: str | None = None,
    ) -> ConversationItem | None:
        entity_type = operation.get("entity_type", "item")
        entity_id = operation.get("entity_id")
        if (
            entity_type not in {"message", "item"}
            or not isinstance(entity_id, str)
            or not entity_id
        ):
            raise ValueError("ACP entity operation has an invalid native entity identity")
        if len(entity_id) > 512:
            raise ValueError("ACP native entity id exceeds its size limit")
        key = (
            current_workspace_id(),
            root_conversation_id,
            native_epoch,
            native_session_id,
            entity_type,
            entity_id,
        )
        row = session.get(SqlAcpSessionEntity, key)
        if row is not None and row.conversation_id != conversation_id:
            raise ValueError("ACP entity changed its owning conversation")
        entity_identity = (native_epoch, native_session_id, entity_type, entity_id)
        stable_item_id = (
            row.stable_item_id
            if row is not None
            else hashlib.sha256(
                b"".join(
                    len(encoded).to_bytes(4, "big") + encoded
                    for encoded in (
                        root_conversation_id.encode("utf-8"),
                        native_epoch.encode("utf-8"),
                        native_session_id.encode("utf-8"),
                        entity_type.encode("utf-8"),
                        entity_id.encode("utf-8"),
                    )
                )
            ).hexdigest()[:32]
        )
        item_data: dict[str, Any] = (
            _require_string_keyed_object(
                self._load_acp_payload_value(
                    row.item_data_json,
                    workspace_id=row.workspace_id,
                    root_conversation_id=root_conversation_id,
                    row_identity=entity_identity,
                    field_name="entity_data",
                ),
                "ACP stored entity data is malformed",
            )
            if row is not None
            else {}
        )
        pending: dict[str, Any] = (
            _require_string_keyed_object(
                self._load_acp_payload_value(
                    row.pending_json,
                    workspace_id=row.workspace_id,
                    root_conversation_id=root_conversation_id,
                    row_identity=entity_identity,
                    field_name="entity_pending",
                ),
                "ACP stored pending entity data is malformed",
            )
            if row is not None
            else {"patch": {}, "content": []}
        )
        references = (
            self._load_acp_payload_value(
                row.references_json,
                workspace_id=row.workspace_id,
                root_conversation_id=root_conversation_id,
                row_identity=entity_identity,
                field_name="entity_references",
            )
            if row is not None and row.references_json
            else None
        )
        item_type = row.item_type if row is not None else None
        response_id = row.response_id if row is not None else None
        if canonical_tool_binding is not None:
            if (
                canonical_tool_item_type not in {"function_call", "function_call_output"}
                or operation.get("call_id") != canonical_tool_binding.native_call_id
            ):
                raise ValueError("ACP canonical tool entity has no exact native call identity")
            stable_item_id = acp_standard_canonical_tool_item_id(
                root_conversation_id,
                canonical_tool_binding.source_id,
                canonical_tool_item_type,
            )
            if row is not None and row.stable_item_id != stable_item_id:
                raise ValueError("ACP canonical tool entity points at another item")
            if item_type is not None and (
                item_type != canonical_tool_item_type
                or response_id != canonical_tool_binding.response_id
            ):
                raise ValueError("ACP canonical tool entity identity changed")
            if item_type is None:
                baseline_row = session.execute(
                    select(SqlConversationItem).where(
                        SqlConversationItem.workspace_id == current_workspace_id(),
                        SqlConversationItem.conversation_id == conversation_id,
                        SqlConversationItem.id == stable_item_id,
                    )
                ).scalar_one_or_none()
                if baseline_row is not None:
                    if (
                        decode_item_type(baseline_row.type) != canonical_tool_item_type
                        or baseline_row.response_id != canonical_tool_binding.response_id
                    ):
                        raise ValueError("ACP canonical tool baseline identity changed")
                    baseline_json = self._decode_item_data_batch([baseline_row.data])[0]
                    baseline_item = parse_item_data(
                        canonical_tool_item_type, json.loads(baseline_json)
                    )
                    if (
                        getattr(baseline_item, "call_id", None)
                        != canonical_tool_binding.native_call_id
                    ):
                        raise ValueError("ACP canonical tool baseline has another native call")
                    item_data = baseline_item.model_dump(exclude_none=True) | item_data
                    pending_patch = pending.get("patch", {})
                    if not isinstance(pending_patch, dict):
                        raise ValueError("ACP pending tool entity patch is malformed")
                    item_data.update(pending_patch)
                    pending_content = pending.get("content", [])
                    if pending_content:
                        existing_content = item_data.get("content", [])
                        if not isinstance(existing_content, list) or not isinstance(
                            pending_content, list
                        ):
                            raise ValueError("ACP pending tool entity content is malformed")
                        item_data["content"] = [*pending_content, *existing_content]
                    pending = {"patch": {}, "content": []}
                    item_type = canonical_tool_item_type
                    response_id = canonical_tool_binding.response_id
        replace_pending_message_identity = False
        canonical_root_tool_call: ConversationItem | None = None

        if kind == "entity.upsert":
            value = operation.get("value")
            if not isinstance(value, dict):
                raise ValueError("ACP entity upsert value must be an object")
            next_type = value.get("item_type")
            next_response_id = value.get("response_id")
            next_data = value.get("item_data")
            if (
                not isinstance(next_type, str)
                or len(next_type) > 64
                or not isinstance(next_response_id, str)
                or not next_response_id
                or len(next_response_id) > 64
                or not isinstance(next_data, dict)
            ):
                raise ValueError("ACP entity upsert value is malformed")
            pending_message_response_id = f"acp2p_{stable_item_id}"
            replace_pending_message_identity = (
                item_type == "message" and response_id == pending_message_response_id
            )
            if item_type is not None and (
                item_type != next_type
                or (response_id != next_response_id and not replace_pending_message_identity)
            ):
                raise ValueError("ACP entity type and response identity are immutable")
            item_type = next_type
            response_id = next_response_id
            next_item_data = _require_string_keyed_object(
                next_data, "ACP entity upsert data must be an object"
            )
            pending_patch = _require_string_keyed_object(
                pending.get("patch", {}), "ACP pending entity patch is malformed"
            )
            if canonical_tool_binding is not None:
                item_data.update(pending_patch)
                item_data.update(next_item_data)
            else:
                item_data = next_item_data
            pending_content = pending.get("content", [])
            if pending_content:
                existing_content = item_data.get("content", [])
                if not isinstance(existing_content, list):
                    raise ValueError("ACP entity content is malformed")
                if not (canonical_tool_binding is not None and "content" in next_item_data):
                    item_data["content"] = [*pending_content, *existing_content]
            if references is not None:
                resolved_references = self._resolve_acp_tool_references(
                    session,
                    conversation_id=root_conversation_id,
                    native_epoch=native_epoch,
                    native_session_ids=references,
                )
                item_data["acp_session_references"] = [
                    reference.model_dump(exclude_none=True) for reference in resolved_references
                ]
            pending = {"patch": {}, "content": []}
            if entity_type == "message":
                self._resolve_acp_message_participants(
                    session,
                    root_conversation_id=root_conversation_id,
                    native_epoch=native_epoch,
                    item_data=item_data,
                )
        elif kind == "entity.patch":
            patch = _require_string_keyed_object(
                operation.get("patch"), "ACP entity patch must be an object"
            )
            if entity_type == "message":
                pending_patch = _require_string_keyed_object(
                    pending.get("patch", {}), "ACP pending entity patch is malformed"
                )
                current_message_data = item_data if item_type is not None else pending_patch
                if item_type is None:
                    combined_patch = dict(pending_patch)
                    combined_patch.update(patch)
                    patch = combined_patch
                patch = self._merge_acp_message_patch(
                    session,
                    root_conversation_id=root_conversation_id,
                    native_epoch=native_epoch,
                    current=current_message_data,
                    patch=patch,
                )
                if "content" in patch:
                    if patch["content"] is None:
                        patch["content"] = []
                    pending_content = pending.get("content", [])
                    if not isinstance(pending_content, list):
                        raise ValueError("ACP pending entity content is malformed")
                    pending["content"] = []
                if item_type is None:
                    pending_content = pending.get("content", [])
                    if not isinstance(pending_content, list):
                        raise ValueError("ACP pending entity content is malformed")
                    if pending_content and "content" not in patch:
                        item_data["content"] = list(pending_content)
                    item_type = "message"
                    response_id = f"acp2p_{stable_item_id}"
                    pending["patch"] = {}
                item_data.update(patch)
            elif item_type is None:
                pending_patch = _require_string_keyed_object(
                    pending.get("patch", {}), "ACP pending entity patch is malformed"
                )
                pending_patch.update(patch)
                pending["patch"] = pending_patch
            else:
                item_data.update(patch)
        elif kind == "entity.append":
            content = operation.get("content")
            if entity_type != "message" or not isinstance(content, list) or not content:
                raise ValueError("ACP entity append requires message content blocks")
            if item_type is None:
                pending_content = pending.setdefault("content", [])
                if not isinstance(pending_content, list):
                    raise ValueError("ACP pending entity content is malformed")
                pending_content.extend(content)
            else:
                existing_content = item_data.get("content", [])
                if not isinstance(existing_content, list):
                    raise ValueError("ACP entity content is malformed")
                item_data["content"] = [*existing_content, *content]
        elif kind == "tool.references":
            call_id = operation.get("call_id")
            if (
                entity_type != "item"
                or not isinstance(call_id, str)
                or not call_id
                or len(call_id) > 512
                or len(call_id.encode("utf-8")) > 512
                or entity_id != acp_standard_tool_entity_id(call_id)
            ):
                raise ValueError("ACP tool references are malformed")
            if "references" in operation:
                next_references = operation["references"]
                if not isinstance(next_references, list) or len(next_references) > 128:
                    raise ValueError("ACP tool references are malformed")
                resolved_references = self._resolve_acp_tool_references(
                    session,
                    conversation_id=root_conversation_id,
                    native_epoch=native_epoch,
                    native_session_ids=next_references,
                )
                references = next_references
                if item_type is not None:
                    item_data["acp_session_references"] = [
                        reference.model_dump(exclude_none=True)
                        for reference in resolved_references
                    ]
                elif native_session_id == root_native_session_id:
                    canonical_root_tool_call = self._patch_root_tool_call_references(
                        session,
                        root_conversation_id=root_conversation_id,
                        native_epoch=native_epoch,
                        call_id=call_id,
                        references=resolved_references,
                        now=now,
                    )
        else:
            raise ValueError("unsupported ACP entity operation")

        if item_type is not None and (not isinstance(response_id, str) or not response_id):
            raise ValueError("ACP entity has no response identity")

        serialized_data = json.dumps(
            item_data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        )
        serialized_pending = json.dumps(
            pending, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        )
        if (
            len(serialized_data.encode("utf-8")) + len(serialized_pending.encode("utf-8"))
            > 512 * 1024
        ):
            raise ValueError("ACP entity value exceeds its size limit")
        if row is None:
            row = SqlAcpSessionEntity(
                workspace_id=current_workspace_id(),
                root_conversation_id=root_conversation_id,
                native_epoch=native_epoch,
                native_session_id=native_session_id,
                entity_type=entity_type,
                entity_id=entity_id,
                conversation_id=conversation_id,
                item_type=item_type,
                response_id=response_id,
                item_data_json=self._store_acp_payload_value(
                    workspace_id=current_workspace_id(),
                    root_conversation_id=root_conversation_id,
                    row_identity=entity_identity,
                    field_name="entity_data",
                    value=item_data,
                ),
                pending_json=self._store_acp_payload_value(
                    workspace_id=current_workspace_id(),
                    root_conversation_id=root_conversation_id,
                    row_identity=entity_identity,
                    field_name="entity_pending",
                    value=pending,
                ),
                references_json=(
                    self._store_acp_payload_value(
                        workspace_id=current_workspace_id(),
                        root_conversation_id=root_conversation_id,
                        row_identity=entity_identity,
                        field_name="entity_references",
                        value=references,
                    )
                    if references is not None
                    else None
                ),
                stable_item_id=stable_item_id,
                last_ingress_sequence=ingress_sequence,
            )
            session.add(row)
        else:
            if ingress_sequence <= row.last_ingress_sequence:
                raise ValueError("ACP entity report sequence moved backwards")
            row.item_type = item_type
            row.response_id = response_id
            row.item_data_json = self._store_acp_payload_value(
                workspace_id=row.workspace_id,
                root_conversation_id=root_conversation_id,
                row_identity=entity_identity,
                field_name="entity_data",
                value=item_data,
            )
            row.pending_json = self._store_acp_payload_value(
                workspace_id=row.workspace_id,
                root_conversation_id=root_conversation_id,
                row_identity=entity_identity,
                field_name="entity_pending",
                value=pending,
            )
            row.references_json = (
                self._store_acp_payload_value(
                    workspace_id=row.workspace_id,
                    root_conversation_id=root_conversation_id,
                    row_identity=entity_identity,
                    field_name="entity_references",
                    value=references,
                )
                if references is not None
                else None
            )
            row.last_ingress_sequence = ingress_sequence

        if item_type is None:
            return canonical_root_tool_call
        try:
            parsed_data = parse_item_data(item_type, item_data)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid ACP {item_type} entity data: {exc}") from exc
        new_item = NewConversationItem(
            type=item_type,
            response_id=response_id or "",
            data=parsed_data,
            stable_id=stable_item_id,
        )
        data_json = strip_nul_bytes(json.dumps(parsed_data.model_dump(exclude_none=True)))
        encoded_data = self._encode_item_data(data_json)
        search_text = self._item_search_text(new_item) or ""
        item_row = self._get_unique_conversation_item_row(
            session,
            conversation_id=conversation_id,
            item_id=stable_item_id,
        )
        if item_row is not None and canonical_tool_item_type is not None:
            self._validate_acp_scoped_append_item(
                session,
                conversation_id=conversation_id,
                canonical_item_id=stable_item_id,
                item_type=canonical_tool_item_type,
                response_id=response_id or "",
                call_id=canonical_tool_binding.native_call_id
                if canonical_tool_binding is not None
                else cast(str, operation.get("call_id")),
                stored_item_row=item_row,
            )
        if item_row is None:
            conv_row = session.get(SqlConversation, (current_workspace_id(), conversation_id))
            if conv_row is None:
                raise ValueError("ACP entity conversation does not exist")
            next_position = conv_row.next_position
            if next_position is None:
                next_position = (
                    session.execute(
                        select(func.coalesce(func.max(SqlConversationItem.position), -1)).where(
                            SqlConversationItem.workspace_id == current_workspace_id(),
                            SqlConversationItem.conversation_id == conversation_id,
                        )
                    ).scalar_one()
                    + 1
                )
            session.execute(
                insert(SqlConversationItem).values(
                    workspace_id=current_workspace_id(),
                    conversation_id=conversation_id,
                    id=stable_item_id,
                    created_at=now,
                    response_id=response_id,
                    status=encode_item_status("completed"),
                    position=next_position,
                    type=encode_item_type(item_type),
                    data=encoded_data,
                    search_text=search_text,
                    created_by=None,
                )
            )
            conv_row.next_position = next_position + 1
            conv_row.updated_at = now
            if search_text:
                insert_fts(session, stable_item_id, conversation_id, search_text)
            created_at = now
        else:
            existing_item_type = decode_item_type(item_row.type)
            if not replace_pending_message_identity and (
                item_row.response_id != response_id or existing_item_type != item_type
            ):
                raise ValueError("ACP materialized entity identity changed")
            if replace_pending_message_identity:
                if not isinstance(response_id, str) or not response_id:
                    raise ValueError("ACP entity has no response identity")
                item_row.response_id = response_id
                item_row.type = encode_item_type(item_type)
            item_row.data = encoded_data
            item_row.search_text = search_text
            delete_fts_by_item_id(session, stable_item_id)
            if search_text:
                insert_fts(session, stable_item_id, conversation_id, search_text)
            conv_row = session.get(SqlConversation, (current_workspace_id(), conversation_id))
            if conv_row is not None:
                conv_row.updated_at = now
            created_at = item_row.created_at
        return ConversationItem(
            id=stable_item_id,
            type=item_type,
            status="completed",
            response_id=response_id or "",
            created_at=created_at,
            data=parsed_data,
            created_by=None,
        )

    def list_projects(
        self,
        accessible_by: str | None = None,
        owned_by: str | None = None,
    ) -> list[str]:
        """
        Return all distinct project names, ordered alphabetically.

        Projects are implicit: they exist as long as at least one
        *non-archived* ``conversation_labels`` row with ``key="omni_project"``
        references them. Archived sessions keep their project label (so
        unarchiving restores a session to its original project), but a project
        whose every member is archived drops out of this list — that is what
        makes "Delete project" (which archives all members) remove the folder
        while leaving the sessions recoverable. The label key is namespaced
        (``omni_*``) to keep this internal storage key distinct from the
        user-facing "project" term and from any future reserved keys; it is
        never surfaced as a label in the UI.

        :param accessible_by: When set, restrict to sessions that
            ``accessible_by`` has a permission row for (mirrors the
            ``list_conversations`` ACL filter).
        :param owned_by: When set, restrict to projects that contain at
            least one session ``owned_by`` owns (an ``owner``-level grant).
            Filing into a project is owner-only, so the sidebar renders
            folders only on "My sessions"; scoping by ownership keeps a
            project shared *with* the user (but owned by someone else) from
            surfacing as one of their own folders.
        :returns: List of project names ordered ascending.
        """
        from omnigent.server.auth import LEVEL_OWNER

        # ACL strategy mirrors list_conversations: single-DB pushes the
        # permission check into the labels query as correlated EXISTS (no
        # id materialization); split-DB keeps the prefetch fallback since a
        # cross-DB EXISTS is impossible. Archived lives on the AP
        # conversations table and is filtered inline below either way.
        needs_acl = accessible_by is not None or owned_by is not None
        acl_pushdown = needs_acl and self._conv_engine is self._engine

        permission_ids: list[str] | None = None
        if needs_acl and not acl_pushdown:
            with self._session("list_projects") as meta_sess:
                accessible_set: set[str] | None = None
                owned_set: set[str] | None = None
                if accessible_by is not None:
                    accessible_set = set(
                        meta_sess.execute(
                            select(SqlSessionPermission.conversation_id).where(
                                SqlSessionPermission.workspace_id == current_workspace_id(),
                                SqlSessionPermission.user_id == accessible_by,
                            )
                        ).scalars()
                    )
                if owned_by is not None:
                    owned_set = set(
                        meta_sess.execute(
                            select(SqlSessionPermission.conversation_id).where(
                                SqlSessionPermission.workspace_id == current_workspace_id(),
                                SqlSessionPermission.user_id == owned_by,
                                SqlSessionPermission.level >= LEVEL_OWNER,
                            )
                        ).scalars()
                    )
                if accessible_set is not None and owned_set is not None:
                    permission_ids = list(accessible_set & owned_set)
                else:
                    permission_ids = list(
                        accessible_set if accessible_set is not None else owned_set or set()
                    )
        with self._conv_session("list_projects") as ap_sess:
            # Non-archived conversations, resolved on the AP table.
            non_archived_ids = select(SqlConversation.id).where(
                SqlConversation.workspace_id == current_workspace_id(),
                SqlConversation.archived.is_(False),
            )
            stmt = (
                select(SqlConversationLabel.value)
                .where(
                    SqlConversationLabel.workspace_id == current_workspace_id(),
                    SqlConversationLabel.key == PROJECT_LABEL_KEY,
                    SqlConversationLabel.conversation_id.in_(non_archived_ids),
                )
                .distinct()
                .order_by(SqlConversationLabel.value)
            )
            if permission_ids is not None:
                stmt = stmt.where(SqlConversationLabel.conversation_id.in_(permission_ids))
            if acl_pushdown:
                if accessible_by is not None:
                    stmt = stmt.where(
                        select(SqlSessionPermission.conversation_id)
                        .where(
                            SqlSessionPermission.workspace_id == SqlConversationLabel.workspace_id,
                            SqlSessionPermission.conversation_id
                            == SqlConversationLabel.conversation_id,
                            SqlSessionPermission.user_id == accessible_by,
                        )
                        .exists()
                    )
                if owned_by is not None:
                    stmt = stmt.where(
                        select(SqlSessionPermission.conversation_id)
                        .where(
                            SqlSessionPermission.workspace_id == SqlConversationLabel.workspace_id,
                            SqlSessionPermission.conversation_id
                            == SqlConversationLabel.conversation_id,
                            SqlSessionPermission.user_id == owned_by,
                            SqlSessionPermission.level >= LEVEL_OWNER,
                        )
                        .exists()
                    )
            return [row[0] for row in ap_sess.execute(stmt).all()]

    def delete_label(
        self,
        conversation_id: str,
        key: str,
    ) -> None:
        """
        Delete a single label key from a conversation.

        No-op if the label does not exist.

        :param conversation_id: The conversation to update.
        :param key: The label key to remove, e.g. ``"omni_project"``.
        """

        _prepare_label_updates({key: ""})

        def write(session: Session) -> None:
            session.execute(
                delete(SqlConversationLabel).where(
                    SqlConversationLabel.workspace_id == current_workspace_id(),
                    SqlConversationLabel.conversation_id == conversation_id,
                    SqlConversationLabel.key == key,
                )
            )

        run_write_transaction(self._conv_session_immediate, "delete_label", write)

    def list_conversations(
        self,
        limit: int = 20,
        after: str | None = None,
        before: str | None = None,
        kind: str | None = "default",
        parent_conversation_id: str | None = None,
        root_conversation_id: str | None = None,
        agent_id: str | None = None,
        agent_name: str | None = None,
        has_agent_id: bool | None = None,
        order: str = "desc",
        sort_by: str = "created_at",
        search_query: str | None = None,
        search_scope: str = "all",
        accessible_by: str | None = None,
        owned_by: str | None = None,
        shared_only: bool = False,
        include_archived: bool = False,
        archived_only: bool = False,
        project: str | None = None,
        pinned: bool = False,
        pinned_owner: str | None = None,
        title: str | None = None,
    ) -> PagedList[Conversation]:
        """
        List conversations with cursor-based pagination.

        :param limit: Maximum number of conversations to return.
        :param after: Cursor conversation ID; return
            conversations appearing after this one in sort
            order, e.g. ``"conv_abc123"``.
        :param before: Cursor conversation ID; return
            conversations appearing before this one in sort
            order.
        :param kind: Filter to conversations of this kind.
        :param parent_conversation_id: Phase 4 — when set, only
            return conversations whose parent matches. ``None``
            disables the filter.
        :param agent_id: When set, only return conversations
            that have at least one task whose ``agent_id``
            matches. Implemented as an EXISTS subquery on
            ``tasks`` so the resulting rows stay distinct (no
            JOIN duplication). ``None`` disables the filter.
        :param agent_name: When set, only return conversations
            whose bound ``conversations.agent_id`` points at an
            agent row with this name. Unlike ``agent_id``, this
            intentionally matches session-scoped agents that share
            a user-authored name. ``None`` disables the filter.
        :param has_agent_id: When ``True``, only return
            conversations whose ``agent_id`` column is not
            ``None``. Powers ``GET /v1/sessions`` — sessions
            always have an agent binding. ``None`` disables.
        :param order: Sort direction, ``"desc"`` or ``"asc"``.
        :param sort_by: Column to sort on, ``"created_at"``,
            ``"updated_at"``, or ``"id"``.
        :param search_query: Case-insensitive substring filter on
            the session title OR conversation item content.
            ``None`` or empty string disables the filter;
            otherwise matches conversations where
            ``LOWER(title) LIKE %query%`` or any
            ``conversation_items.search_text`` contains the
            query. Implemented with the SQL ``LIKE`` operator
            (no FTS) so it works against both SQLite and
            Postgres without extra extensions.
        :param search_scope: Which matches ``search_query`` returns:
            ``"all"`` (title or content), ``"title"`` (title matches
            only), or ``"content"`` (content matches whose title does
            not match), so the two groups never overlap. Ignored when
            ``search_query`` is empty.
        :param include_archived: When ``False`` (default), exclude
            rows where ``archived`` is true. When ``True``, include
            archived rows alongside non-archived ones.
        :param project: Filter by project NAME, dual-reading both storage
            paths. A non-empty string returns sessions that EITHER have a
            first-class membership (``metadata.project_id`` → ``owned_by``'s
            project of this name) OR carry the legacy ``omni_project`` label
            with this value. ``""`` returns sessions with NEITHER (unfiled).
            ``None`` disables the filter. The name→id resolution is scoped to
            ``owned_by`` (projects are owner-private), so pass ``owned_by``
            alongside a specific name for the first-class half to resolve.
        :param pinned: When ``True``, restrict to sessions ``pinned_owner`` has
            pinned (their per-user ``omnigent.pinned.<user>`` label — the
            sidebar's Pinned section). ``False`` (default) disables the filter.
            Lets the client enumerate its pinned sessions independent of the
            loaded pagination window.
        :param pinned_owner: The user whose pins ``pinned=True`` filters to.
            ``None`` → the single-user ``local`` sentinel.
        :param owned_by: When set, restrict to sessions the user owns
            (an ``owner``-level grant) — stricter than ``accessible_by``,
            which also matches sessions merely shared with them. Powers
            the per-project folder fetch. ``None`` disables the filter.
        :param shared_only: When ``True``, restrict to sessions the user
            can access but does NOT own — i.e. sessions shared with them
            by another user. Requires ``accessible_by`` to be set.
            ``False`` (default) disables the filter.
        :returns: A :class:`PagedList` of :class:`Conversation`
            objects.
        :raises ValueError: If ``search_scope`` is not a known scope.
        :raises StaleCursorError: If a cursor names a vanished conversation,
            or one that ``accessible_by``/``owned_by`` has no grant on.
        """
        from omnigent.server.auth import LEVEL_OWNER

        sort_col = self._resolve_sort_column(sort_by)
        is_desc = order == "desc"
        sort_fn = desc if is_desc else asc

        # ``kind`` is fully determined by ``parent_conversation_id`` nullness — a
        # child always has a parent, a top-level session never does — so the kind
        # filter is expressed directly on the AP ``conversations`` table below
        # instead of prefetching the metadata ``kind`` column across the pool.
        kind_requires_parent: bool | None = None
        if kind == "sub_agent":
            kind_requires_parent = True
        elif kind == "default":
            kind_requires_parent = False

        # kind and archived both live on the AP ``conversations`` table now
        # (kind derived from parent-nullness, archived a real column), so they
        # are filtered directly on the AP query below. The only filters that
        # still require Omnigent-side data are the permission scopes.
        # shared_only (accessible − owned) is a permission scope too.
        needs_meta_filter = (accessible_by is not None) or (owned_by is not None) or shared_only
        if shared_only and accessible_by is None:
            raise ValueError("shared_only=True requires accessible_by to be set")
        if search_scope not in _SEARCH_SCOPES:
            raise ValueError(f"invalid search_scope: {search_scope!r}")

        # ACL strategy. Single-DB (the AP and Omnigent tables share one bind):
        # push the permission check into the conversations query as a
        # correlated EXISTS, so LIMIT bounds the work and no ids round-trip
        # through Python — the prefetch otherwise costs O(all-accessible) per
        # request (ids out, ids back in as an IN clause, two UUID conversions
        # each). Split-DB: a cross-DB EXISTS is impossible, so keep the
        # prefetch fallback.
        acl_pushdown = needs_meta_filter and self._conv_engine is self._engine

        qualifying_ids: list[str] | None = None
        if needs_meta_filter and not acl_pushdown:
            # Pre-fetch permission-qualifying IDs from the Omnigent DB
            # (session_permissions), then filter the AP query. accessible_by and
            # owned_by are intersected (both applied) to match the prior
            # behaviour.
            with self._session("list_conversations") as meta_sess:
                accessible_set: set[str] | None = None
                owned_set: set[str] | None = None
                if accessible_by is not None or shared_only:
                    acl_user = accessible_by
                    accessible_set = set(
                        meta_sess.execute(
                            select(SqlSessionPermission.conversation_id).where(
                                SqlSessionPermission.workspace_id == current_workspace_id(),
                                SqlSessionPermission.user_id == acl_user,
                            )
                        ).scalars()
                    )
                if owned_by is not None or shared_only:
                    # shared_only needs the owned set to subtract from the
                    # accessible set; use accessible_by as the user anchor when
                    # owned_by isn't explicitly set (they refer to the same user).
                    owner_user = owned_by if owned_by is not None else accessible_by
                    owned_set = set(
                        meta_sess.execute(
                            select(SqlSessionPermission.conversation_id).where(
                                SqlSessionPermission.workspace_id == current_workspace_id(),
                                SqlSessionPermission.user_id == owner_user,
                                SqlSessionPermission.level >= LEVEL_OWNER,
                            )
                        ).scalars()
                    )
                if shared_only:
                    # shared_only = accessible but NOT owned
                    qualifying_ids = list((accessible_set or set()) - (owned_set or set()))
                elif accessible_set is not None and owned_set is not None:
                    qualifying_ids = list(accessible_set & owned_set)
                else:
                    qualifying_ids = list(
                        accessible_set if accessible_set is not None else owned_set or set()
                    )

        # A permission-scoped page only lists sessions the viewer has a grant
        # on, so a cursor without one didn't come from a page. Resolving it
        # anyway would reveal where that session sorts.
        cursor_viewer = accessible_by if accessible_by is not None else owned_by
        if cursor_viewer is not None:
            for cursor_id in (after, before):
                if cursor_id:
                    self._require_cursor_grant(cursor_id, cursor_viewer)

        with self._conv_session("list_conversations") as session:
            # Bound the content-search scan server-side (Postgres only). SET
            # LOCAL scopes to this transaction and reverts on commit, so it
            # can't leak to the connection's next pooled use. See
            # _SEARCH_STATEMENT_TIMEOUT_MS. A worker-thread query is not stopped
            # by a client disconnect, so this is the only server-side bound.
            is_postgres = session.bind is not None and is_postgresql_family(
                session.bind.dialect.name
            )
            if search_query and is_postgres:
                # Postgres SET does not accept a bind parameter, so the value is
                # inlined. Safe from injection: it is an int module constant, not
                # caller input — coerced through int() to keep it that way.
                session.execute(
                    text(f"SET LOCAL statement_timeout = {int(_SEARCH_STATEMENT_TIMEOUT_MS)}")
                )

            stmt = select(SqlConversation).where(
                SqlConversation.workspace_id == current_workspace_id()
            )

            if qualifying_ids is not None:
                stmt = stmt.where(SqlConversation.id.in_(qualifying_ids))

            if acl_pushdown:
                # Correlated on both PK members so Postgres can drive the
                # semi-join off pk_session_permissions
                # (workspace_id, user_id, conversation_id). accessible_by and
                # owned_by are intersected (both applied), matching the
                # prefetch path.
                if accessible_by is not None:
                    stmt = stmt.where(
                        select(SqlSessionPermission.conversation_id)
                        .where(
                            SqlSessionPermission.workspace_id == SqlConversation.workspace_id,
                            SqlSessionPermission.conversation_id == SqlConversation.id,
                            SqlSessionPermission.user_id == accessible_by,
                        )
                        .exists()
                    )
                if shared_only:
                    # shared_only = accessible but NOT owned: an anti-semi-join
                    # (NOT EXISTS on an owner-level grant) mirrors the prefetch
                    # path's set difference row by row.
                    owner_user = owned_by if owned_by is not None else accessible_by
                    stmt = stmt.where(
                        ~select(SqlSessionPermission.conversation_id)
                        .where(
                            SqlSessionPermission.workspace_id == SqlConversation.workspace_id,
                            SqlSessionPermission.conversation_id == SqlConversation.id,
                            SqlSessionPermission.user_id == owner_user,
                            SqlSessionPermission.level >= LEVEL_OWNER,
                        )
                        .exists()
                    )
                elif owned_by is not None:
                    stmt = stmt.where(
                        select(SqlSessionPermission.conversation_id)
                        .where(
                            SqlSessionPermission.workspace_id == SqlConversation.workspace_id,
                            SqlSessionPermission.conversation_id == SqlConversation.id,
                            SqlSessionPermission.user_id == owned_by,
                            SqlSessionPermission.level >= LEVEL_OWNER,
                        )
                        .exists()
                    )

            # Kind filter as parent-nullness (see above): sub_agent ⇔ parent set.
            if kind_requires_parent is True:
                stmt = stmt.where(SqlConversation.parent_conversation_id.is_not(None))
            elif kind_requires_parent is False:
                stmt = stmt.where(SqlConversation.parent_conversation_id.is_(None))

            # archived lives on the AP conversations table, so exclude it inline
            # (no metadata prefetch, no post-fetch filtering).
            if archived_only:
                stmt = stmt.where(SqlConversation.archived.is_(True))
            elif not include_archived:
                stmt = stmt.where(SqlConversation.archived.is_(False))

            if parent_conversation_id is not None:
                stmt = stmt.where(
                    SqlConversation.parent_conversation_id == parent_conversation_id,
                )
            if root_conversation_id is not None:
                stmt = stmt.where(
                    SqlConversation.root_conversation_id == root_conversation_id,
                )
            if has_agent_id is True:
                stmt = stmt.where(SqlConversation.agent_id.is_not(None))
            if agent_name is not None:
                # Agents live in the Omnigent DB — resolve to IDs first, then
                # filter on the conversations.agent_id column directly.
                with self._session("list_conversations") as agent_sess:
                    agent_ids_for_name = list(
                        agent_sess.execute(
                            select(SqlAgent.id).where(
                                SqlAgent.workspace_id == current_workspace_id(),
                                SqlAgent.name == agent_name,
                            )
                        )
                        .scalars()
                        .all()
                    )
                stmt = stmt.where(SqlConversation.agent_id.in_(agent_ids_for_name))
            if agent_id is not None:
                # Conversations without an agent binding (legacy rows) correctly
                # return no results: their agent_id column is NULL.
                stmt = stmt.where(SqlConversation.agent_id == agent_id)
            if title is not None:
                stmt = stmt.where(SqlConversation.title == title)
            if search_query:
                pattern = _like_contains_pattern(search_query)
                title_match = func.lower(SqlConversation.title).like(pattern, escape=_LIKE_ESCAPE)
                # Correlated EXISTS rather than ``id IN (SELECT ...)``: the IN
                # form is uncorrelated, so the match set is built for the WHOLE
                # workspace before the outer query discards every row the caller
                # cannot see. Correlating on conversation_id keeps each probe on
                # the (workspace_id, conversation_id) index and lets it stop at
                # the first matching item per conversation.
                # ``ILIKE`` on the raw column, NOT ``lower(search_text) LIKE``:
                # the latter matches the ``lower(search_text)`` pg_trgm index
                # expression, and the planner then prefers that index — scanning
                # every item in the workspace out of a multi-GB index that does
                # not fit in shared_buffers. ILIKE is the same case-insensitive
                # match but cannot use that index, so the probe stays on the
                # (workspace_id, conversation_id) btree above. Do not "simplify"
                # this back to lower(...) LIKE; see the covering test.
                content_match = (
                    select(SqlConversationItem.conversation_id)
                    .where(
                        SqlConversationItem.workspace_id == current_workspace_id(),
                        SqlConversationItem.conversation_id == SqlConversation.id,
                        SqlConversationItem.search_text.ilike(pattern, escape=_LIKE_ESCAPE),
                    )
                    .exists()
                )
                if search_scope == "title":
                    stmt = stmt.where(title_match)
                elif search_scope == "content":
                    stmt = stmt.where(~title_match, content_match)
                else:
                    stmt = stmt.where(or_(title_match, content_match))
            if project is not None:
                # Dual-read by project NAME: a session is "in <name>" if it has
                # EITHER the first-class membership (metadata.project_id → the
                # owner's project of that name) OR the legacy ``omni_project``
                # label. The label is colocated on the AP DB (inline subquery);
                # projects + metadata are on the Omnigent DB, so member ids are
                # resolved there first, then combined with the label subquery.
                label_filed = select(SqlConversationLabel.conversation_id).where(
                    SqlConversationLabel.workspace_id == current_workspace_id(),
                    SqlConversationLabel.key == PROJECT_LABEL_KEY,
                )
                if project == "":
                    # Unfiled: no first-class membership AND no label.
                    first_class_stmt = select(SqlConversationMetadata.id).where(
                        SqlConversationMetadata.workspace_id == current_workspace_id(),
                        SqlConversationMetadata.project_id.is_not(None),
                    )
                    if self._conv_engine is self._engine:
                        # Single-DB: metadata is colocated with conversations, so
                        # push the exclusion down as a NOT IN subquery — no need to
                        # pull every filed id into Python.
                        first_class_filed: Any = first_class_stmt
                    else:
                        # Split-DB: metadata lives elsewhere, so prefetch the ids.
                        # Bound to qualifying_ids (when permission-scoped) so the
                        # NOT IN list stays capped to the caller's own sessions.
                        if qualifying_ids is not None:
                            first_class_stmt = first_class_stmt.where(
                                SqlConversationMetadata.id.in_(qualifying_ids)
                            )
                        with self._session("list_conversations") as meta_sess:
                            first_class_filed = list(meta_sess.execute(first_class_stmt).scalars())
                    stmt = stmt.where(
                        SqlConversation.id.not_in(first_class_filed),
                        SqlConversation.id.not_in(label_filed),
                    )
                else:
                    # Resolve the owner's project of this name → its member ids
                    # (one join). No such project yields an empty match, so the
                    # filter collapses to the label match alone (v1 behaviour).
                    member_stmt = (
                        select(SqlConversationMetadata.id)
                        .join(
                            SqlProject,
                            SqlConversationMetadata.project_id == SqlProject.id,
                        )
                        .where(
                            SqlConversationMetadata.workspace_id == current_workspace_id(),
                            SqlProject.workspace_id == current_workspace_id(),
                            SqlProject.user_id == owned_by,
                            SqlProject.name == project,
                        )
                    )
                    if self._conv_engine is self._engine:
                        # Single-DB: metadata + projects are colocated with
                        # conversations, so use the SELECT as an IN subquery — no
                        # need to pull member ids into Python.
                        member_match: Any = member_stmt
                    else:
                        # Split-DB: resolve member ids first, bounded to
                        # qualifying_ids (when permission-scoped) so the IN list
                        # stays capped to the caller's own sessions.
                        if qualifying_ids is not None:
                            member_stmt = member_stmt.where(
                                SqlConversationMetadata.id.in_(qualifying_ids)
                            )
                        with self._session("list_conversations") as meta_sess:
                            member_match = list(meta_sess.execute(member_stmt).scalars())
                    stmt = stmt.where(
                        or_(
                            SqlConversation.id.in_(member_match),
                            SqlConversation.id.in_(
                                label_filed.where(SqlConversationLabel.value == project)
                            ),
                        )
                    )
            if pinned:
                # Restrict to sessions the caller has pinned. Pins are per-user,
                # so match the caller's own key (``omnigent.pinned.<user>``), not
                # a shared key — otherwise one user's pin would surface for every
                # user with access. The row exists only while pinned (unpin
                # deletes it), so key presence alone is the filter; the value is
                # the pin timestamp, not a flag. Colocated on the AP DB, so an
                # inline IN-subquery is enough (no cross-DB prefetch).
                stmt = stmt.where(
                    SqlConversation.id.in_(
                        select(SqlConversationLabel.conversation_id).where(
                            SqlConversationLabel.workspace_id == current_workspace_id(),
                            SqlConversationLabel.key.in_(
                                [
                                    pinned_label_key(pinned_owner),
                                    family_pinned_label_key(pinned_owner),
                                ]
                            ),
                        )
                    )
                )
            if after:
                stmt = self._apply_cursor(
                    session,
                    stmt,
                    after,
                    sort_col,
                    is_desc,
                    tiebreaker_col=self._tiebreaker_col,
                    forward=True,
                )
            if before:
                stmt = self._apply_cursor(
                    session,
                    stmt,
                    before,
                    sort_col,
                    is_desc,
                    tiebreaker_col=self._tiebreaker_col,
                    forward=False,
                )
            stmt = stmt.order_by(
                sort_fn(sort_col),
                sort_fn(self._tiebreaker_col),  # insertion-order tiebreaker for timestamp ties
            ).limit(limit + 1)
            rows = list(session.execute(stmt).scalars().all())
            has_more = len(rows) > limit
            if has_more:
                rows = rows[:limit]
            row_ids = [r.id for r in rows]
            # Fetch labels for all returned conversations in a single IN-clause
            # query so the list-path is O(1) queries regardless of page size.
            # The agent binding + overrides ride on each conversation row.
            labels_by_conv = _fetch_labels_bulk(session, row_ids)
            # On a content search, fetch a preview excerpt of the matching
            # chat text so the UI can show *where* each session matched (the
            # match is often invisible in the title). Title-only matches keep
            # search_snippet=None — the title already shows the hit. Items
            # are AP-side, so this must run inside the conv session.
            snippets = (
                _fetch_search_snippets(session, row_ids, search_query)
                if search_query and search_scope != "title"
                else {}
            )
            # Build AP-only entities; metadata fetched separately below.
            ap_entities = [(r, labels_by_conv.get(r.id, {})) for r in rows]

        # Fetch metadata from Omnigent DB and merge.
        meta_by_id: dict[str, SqlConversationMetadata] = {}
        if row_ids:
            with self._session("list_conversations") as meta_sess:
                meta_rows = (
                    meta_sess.execute(
                        select(SqlConversationMetadata).where(
                            SqlConversationMetadata.workspace_id == current_workspace_id(),
                            SqlConversationMetadata.id.in_(row_ids),
                        )
                    )
                    .scalars()
                    .all()
                )
                # Access .id inside the session to avoid DetachedInstanceError.
                meta_by_id = {m.id: m for m in meta_rows}
                convs = [
                    _to_conversation(r, meta_by_id.get(r.id), labels) for r, labels in ap_entities
                ]
        else:
            convs = []
        for conv in convs:
            conv.search_snippet = snippets.get(conv.id)
        return PagedList(
            data=convs,
            first_id=convs[0].id if convs else None,
            last_id=convs[-1].id if convs else None,
            has_more=has_more,
        )

    def _require_cursor_grant(self, cursor_id: str, viewer: str) -> None:
        """
        Reject a list cursor naming a session the viewer has no grant on.

        Fails the same way as a deleted cursor, so it doesn't reveal whether
        the session exists.

        :param cursor_id: The ``after`` or ``before`` session ID.
        :param viewer: The user whose listing the cursor pages.
        :raises StaleCursorError: If the viewer has no grant on the session.
        """
        with self._session("authorize_session_list_cursor") as meta_sess:
            granted = meta_sess.execute(
                select(SqlSessionPermission.conversation_id).where(
                    SqlSessionPermission.workspace_id == current_workspace_id(),
                    SqlSessionPermission.conversation_id == cursor_id,
                    SqlSessionPermission.user_id == viewer,
                )
            ).first()
        if granted is None:
            raise StaleCursorError(cursor_id)

    def list_spawn_tree(self, root_conversation_id: str, *, limit: int) -> PagedList[Conversation]:
        """Read one spawn tree, breaking timestamp ties by this store's tiebreaker.

        The one-level listing orders siblings by ``(created_at,
        _tiebreaker_col)`` (insertion order on SQLite, id elsewhere), so the
        tree is ordered the same way. Both reads walk the
        ``(workspace_id, root_conversation_id, id)`` index in id order, so
        *limit* bounds the rows each examines.

        :param root_conversation_id: Root of the spawn tree.
        :param limit: Maximum conversations to return.
        :returns: The tree's conversations in listing order.
        """
        page = super().list_spawn_tree(root_conversation_id, limit=limit)
        if self._conv_engine.dialect.name != "sqlite":
            return page
        with self._conv_session("list_spawn_tree") as session:
            tiebreakers: dict[str, Any] = {
                str(row[0]): row[1]
                for row in session.execute(
                    select(SqlConversation.id, self._tiebreaker_col)
                    .where(
                        SqlConversation.workspace_id == current_workspace_id(),
                        SqlConversation.root_conversation_id == root_conversation_id,
                    )
                    .order_by(SqlConversation.id)
                    .limit(limit)
                ).all()
            }
        rows = sorted(
            page.data, key=lambda c: (c.created_at, tiebreakers.get(c.id, 0)), reverse=True
        )
        return PagedList(
            data=rows,
            first_id=rows[0].id if rows else None,
            last_id=rows[-1].id if rows else None,
            has_more=page.has_more,
        )

    @staticmethod
    def _resolve_sort_column(sort_by: str) -> QueryableAttribute[Any]:
        """
        Map a ``sort_by`` string to the corresponding
        :class:`SqlConversation` column.

        :param sort_by: ``"created_at"``, ``"updated_at"``, or ``"id"``
            (index order, for bounded reads of one spawn tree).
        :returns: The mapped column attribute.
        :raises ValueError: If ``sort_by`` is not a valid column
            name.
        """
        allowed = {
            "created_at": SqlConversation.created_at,
            "updated_at": SqlConversation.updated_at,
            "id": SqlConversation.id,
        }
        col = allowed.get(sort_by)
        if col is None:
            raise ValueError(f"invalid sort_by: {sort_by!r}")
        return col

    @staticmethod
    def _apply_cursor(
        session: Session,
        stmt: Select[tuple[SqlConversation]],
        cursor_id: str,
        sort_col: QueryableAttribute[Any],
        is_desc: bool,
        tiebreaker_col: ColumnElement[Any],
        forward: bool,
    ) -> Select[tuple[SqlConversation]]:
        """
        Add a cursor-based WHERE clause to the query.

        Add a ``(sort_col, tiebreaker_col)`` composite WHERE clause so
        that cursor pagination is consistent with the ORDER BY key. The
        cursor row's position is resolved here with a point lookup and
        embedded as literal bounds (a keyset cursor) rather than left as a
        correlated scalar subquery: on a row deleted between two page
        fetches the subquery yields NULL, every comparison evaluates to
        NULL, and the page reads as empty with ``has_more=False`` — silent
        truncation indistinguishable from a completed enumeration. A
        vanished cursor row now raises instead, and a delete landing after
        the lookup still pages from the resolved position.

        :param session: Open conversation-DB session used to resolve the
            cursor row's position.
        :param stmt: The current SELECT statement to augment.
        :param cursor_id: The conversation ID acting as the page cursor,
            e.g. ``"conv_abc123"``.
        :param sort_col: Primary sort column (``created_at`` or ``updated_at``).
        :param is_desc: ``True`` for descending, ``False`` for ascending.
        :param tiebreaker_col: Secondary sort column; must match the
            secondary ORDER BY column. See ``_tiebreaker_col`` in
            ``__init__`` for the SQLite/non-SQLite choice.
        :param forward: ``True`` for ``after`` cursors, ``False`` for
            ``before`` cursors.
        :returns: The statement with the cursor WHERE clause applied.
        :raises StaleCursorError: If the cursor row no longer exists (it
            was deleted between two page fetches).
        """
        # Point lookup on the (workspace_id, id) key. For the non-SQLite id
        # tiebreaker this re-selects cursor_id; for SQLite it fetches rowid.
        cursor_row = session.execute(
            select(sort_col, tiebreaker_col).where(
                SqlConversation.workspace_id == current_workspace_id(),
                SqlConversation.id == cursor_id,
            )
        ).first()
        if cursor_row is None:
            raise StaleCursorError(cursor_id)
        sort_val, tiebreaker_val = cursor_row
        # "after" (forward=True) = further in sort direction;
        # "before" (forward=False) = opposite of sort direction.
        #
        # Emitted as a ROW-VALUES comparison — ``(sort, tiebreak) < (:ts, :id)``
        # — not the equivalent ``sort < :ts OR (sort = :ts AND tiebreak < :id)``.
        # The two are semantically identical, but PostgreSQL can only turn the
        # row-values form into an index range condition; the OR form is left as
        # a residual Filter, so a deep cursor re-reads and discards every row
        # between the index start and the cursor (cost growing with cursor
        # depth, not page size). Row values are supported by every dialect the
        # store targets (PostgreSQL, SQLite >= 3.15, MySQL).
        row = tuple_(sort_col, tiebreaker_col)
        # Bind the tiebreaker with its column's type. Inside ``tuple_`` a bare
        # Python value gets no type context, so the ``Uuid16`` decorator never
        # runs and PostgreSQL is handed a hex string against a ``bytea``
        # column ("operator does not exist: bytea < character varying"). The
        # SQLite-rowid branch is an untyped ``literal_column``, whose plain int
        # value SQLAlchemy already binds correctly.
        cursor_tiebreaker = (
            literal(tiebreaker_val, tiebreaker_col.type)
            if isinstance(tiebreaker_col, QueryableAttribute)
            else tiebreaker_val
        )
        cursor_row_values = tuple_(literal(sort_val, sort_col.type), cursor_tiebreaker)
        descending_scan = is_desc if forward else not is_desc
        return stmt.where(row < cursor_row_values if descending_scan else row > cursor_row_values)

    def update_conversation_with_changes(
        self,
        conversation_id: str,
        title: str | None = None,
        reasoning_effort: str | None = None,
        _unset_reasoning_effort: bool = False,
        model_override: str | None = None,
        _unset_model_override: bool = False,
        cost_control_mode_override: str | None = None,
        _unset_cost_control_mode_override: bool = False,
        subagent_routing_override: str | None = None,
        _unset_subagent_routing_override: bool = False,
        harness_override: str | None = None,
        _unset_harness_override: bool = False,
        share_workspace_files: bool | None = None,
        terminal_launch_args: list[str] | None = None,
        archived: bool | None = None,
        reported_model: str | None = None,
        label_updates: dict[str, str] | None = None,
    ) -> ConversationUpdateResult | None:
        """
        Update mutable fields on a conversation.

        :param conversation_id: Unique conversation identifier,
            e.g. ``"conv_abc123"``.
        :param title: New title, or ``None`` to leave unchanged.
        :param reasoning_effort: Per-session reasoning effort,
            e.g. ``"high"``. ``None`` leaves unchanged.
        :param _unset_reasoning_effort: When ``True``, clear
            ``reasoning_effort`` to ``None``.
        :param model_override: Per-session LLM model override — the
            user's request, e.g. ``"claude-opus-4-7"``. ``None``
            leaves unchanged.
        :param _unset_model_override: When ``True``, clear
            ``model_override`` to ``None``.
        :param reported_model: The model the harness last reported the
            session is actually on, verbatim, e.g.
            ``"claude-opus-4-8[1m]"``. ``None`` leaves unchanged.
            No ``_unset`` variant — reports only ever move forward.
        :param cost_control_mode_override: Per-session cost-control
            switch, ``"on"`` or ``"off"``. ``None`` leaves unchanged.
        :param _unset_cost_control_mode_override: When ``True``, clear
            ``cost_control_mode_override`` to ``None``.
        :param subagent_routing_override: Per-session subagent-routing
            switch, ``"on"`` or ``"off"``. ``None`` leaves unchanged.
        :param _unset_subagent_routing_override: When ``True``, clear
            ``subagent_routing_override`` to ``None``, which reads as
            Default (the switch is two-state; nothing is inherited).
        :param harness_override: Per-session brain-harness override,
            e.g. ``"pi"``. ``None`` leaves unchanged.
        :param _unset_harness_override: When ``True``, clear
            ``harness_override`` to ``None`` (used to replace the
            ``"auto"`` sentinel after first-message routing resolves).
        :param share_workspace_files: Whether view-level collaborators may
            browse the workspace. ``True`` stores the share flag, ``False``
            clears it (back to edit-only), ``None`` leaves it unchanged.
        :param terminal_launch_args: Per-session native-terminal
            pass-through args, e.g.
            ``["--dangerously-skip-permissions"]``. ``None`` leaves
            unchanged; a list (including ``[]``) replaces the stored
            value wholesale (resume is last-write-wins, never an
            append). JSON-encoded into the column.
        :param archived: New archived state. ``True`` archives,
            ``False`` unarchives, ``None`` leaves unchanged.
        :param label_updates: Labels to merge in the same transaction as model
            and effort settings. Omitted labels remain unchanged.
        :returns: The updated conversation and requested model-setting change
            flags, or ``None`` if the conversation does not exist.
        """
        now = now_epoch()
        encoded_terminal_launch_args = (
            json.dumps(terminal_launch_args) if terminal_launch_args is not None else None
        )

        # Two transactions: AP (the conversation row, which carries the agent
        # binding + per-session override blob) and Omnigent (metadata).
        def update_ap(
            ap_sess: Session,
        ) -> tuple[SqlConversation, dict[str, str], bool, bool] | None:
            row_query = select(SqlConversation).where(
                SqlConversation.workspace_id == current_workspace_id(),
                SqlConversation.id == conversation_id,
            )
            if self._supports_for_update:
                row_query = row_query.with_for_update()
            row = ap_sess.scalar(row_query)
            if not row:
                return None
            ap_changed = False
            if title is not None:
                row.title = title or ""
                ap_changed = True
            # This pure JSON merge stays beside the locked read so partial updates
            # preserve keys changed by another writer. It is deterministic on replay.
            overrides = _decode_session_overrides(row.session_overrides)
            overrides_changed = False
            reasoning_effort_changed = False
            model_override_changed = False
            if _unset_reasoning_effort:
                reasoning_effort_changed = overrides["reasoning_effort"] is not None
                overrides["reasoning_effort"] = None
                overrides_changed = True
            elif reasoning_effort is not None:
                reasoning_effort_changed = overrides["reasoning_effort"] != reasoning_effort
                overrides["reasoning_effort"] = reasoning_effort
                overrides_changed = True
            if _unset_model_override:
                model_override_changed = overrides["model_override"] is not None
                overrides["model_override"] = None
                overrides_changed = True
            elif model_override is not None:
                model_override_changed = overrides["model_override"] != model_override
                overrides["model_override"] = model_override
                overrides_changed = True
            if reported_model is not None:
                overrides["reported_model"] = reported_model
                overrides_changed = True
            if _unset_cost_control_mode_override:
                overrides["cost_control_mode_override"] = None
                overrides_changed = True
            elif cost_control_mode_override is not None:
                overrides["cost_control_mode_override"] = cost_control_mode_override
                overrides_changed = True
            if _unset_subagent_routing_override:
                overrides["subagent_routing_override"] = None
                overrides_changed = True
            elif subagent_routing_override is not None:
                overrides["subagent_routing_override"] = subagent_routing_override
                overrides_changed = True
            if _unset_harness_override:
                overrides["harness_override"] = None
                overrides_changed = True
            elif harness_override is not None:
                overrides["harness_override"] = harness_override
                overrides_changed = True
            # Two-state flag: True stores ``"on"``, False clears it (edit-only
            # again), None leaves it untouched.
            if share_workspace_files is not None:
                overrides["share_workspace_files"] = "on" if share_workspace_files else None
                overrides_changed = True
            if overrides_changed:
                row.session_overrides = _encode_session_overrides(overrides)
                ap_changed = True
            if archived is not None:
                # archived lives on the AP conversations row; a visible state change.
                # Record the archive time as a label on the false->true transition
                # only, so a redundant re-archive PATCH can't reset the retention
                # clock; unarchiving clears it. Same transaction as the flag, and
                # ahead of the _fetch_labels below, so the response carries it.
                if archived and not row.archived:
                    _upsert_labels(
                        ap_sess, conversation_id, {ARCHIVED_AT_LABEL_KEY: str(now)}, now
                    )
                elif not archived:
                    ap_sess.execute(
                        delete(SqlConversationLabel).where(
                            SqlConversationLabel.workspace_id == current_workspace_id(),
                            SqlConversationLabel.conversation_id == conversation_id,
                            SqlConversationLabel.key == ARCHIVED_AT_LABEL_KEY,
                        )
                    )
                row.archived = archived
                ap_changed = True
            if label_updates:
                _upsert_labels(ap_sess, conversation_id, label_updates, now)
                ap_changed = True
            if ap_changed:
                row.updated_at = now
            labels = _fetch_labels(ap_sess, conversation_id)
            return row, labels, reasoning_effort_changed, model_override_changed

        ap_result = run_write_transaction(
            self._conv_session_immediate,
            "update_conversation",
            update_ap,
        )
        if ap_result is None:
            return None
        row, labels, reasoning_effort_changed, model_override_changed = ap_result
        if terminal_launch_args is not None:
            recreated_metadata_kind = encode_conversation_kind(
                "sub_agent" if row.parent_conversation_id else "default"
            )

            def update_metadata(meta_sess: Session) -> SqlConversationMetadata:
                meta = meta_sess.get(
                    SqlConversationMetadata, (current_workspace_id(), conversation_id)
                )
                if meta is None:
                    # Orphaned conversation (a crash between the AP and
                    # metadata transactions during creation left no metadata
                    # row). Recreate it rather than silently dropping the
                    # update; kind derives from the parent pointer, same as
                    # at creation.
                    _logger.warning(
                        "conversation %s has no metadata row; recreating it",
                        conversation_id,
                    )
                    meta = SqlConversationMetadata(
                        id=conversation_id,
                        kind=recreated_metadata_kind,
                    )
                    meta_sess.add(meta)
                meta.terminal_launch_args = encoded_terminal_launch_args
                return meta

            meta = run_write_transaction(
                self._session_immediate,
                "update_conversation_metadata",
                update_metadata,
            )
        else:
            meta = self._get_meta(conversation_id)
        return ConversationUpdateResult(
            conversation=_to_conversation(row, meta, labels),
            reasoning_effort_changed=reasoning_effort_changed,
            model_override_changed=model_override_changed,
        )

    def update_conversation(
        self,
        conversation_id: str,
        title: str | None = None,
        reasoning_effort: str | None = None,
        _unset_reasoning_effort: bool = False,
        model_override: str | None = None,
        _unset_model_override: bool = False,
        cost_control_mode_override: str | None = None,
        _unset_cost_control_mode_override: bool = False,
        subagent_routing_override: str | None = None,
        _unset_subagent_routing_override: bool = False,
        harness_override: str | None = None,
        _unset_harness_override: bool = False,
        share_workspace_files: bool | None = None,
        terminal_launch_args: list[str] | None = None,
        archived: bool | None = None,
        reported_model: str | None = None,
    ) -> Conversation | None:
        """Update a conversation, preserving the legacy return contract."""
        result = self.update_conversation_with_changes(
            conversation_id=conversation_id,
            title=title,
            reasoning_effort=reasoning_effort,
            _unset_reasoning_effort=_unset_reasoning_effort,
            model_override=model_override,
            _unset_model_override=_unset_model_override,
            cost_control_mode_override=cost_control_mode_override,
            _unset_cost_control_mode_override=_unset_cost_control_mode_override,
            subagent_routing_override=subagent_routing_override,
            _unset_subagent_routing_override=_unset_subagent_routing_override,
            harness_override=harness_override,
            _unset_harness_override=_unset_harness_override,
            share_workspace_files=share_workspace_files,
            terminal_launch_args=terminal_launch_args,
            archived=archived,
            reported_model=reported_model,
        )
        return result.conversation if result is not None else None

    def restore_session_settings_if_matches(
        self,
        conversation_id: str,
        *,
        previous: Conversation,
        attempted: Conversation,
        restore_effort: bool = True,
        restore_model: bool = False,
    ) -> None:
        """Roll back refused settings under the row lock, retaining newer field values."""
        settings: dict[str, tuple[str | None, str | None]] = {}
        if restore_effort:
            settings["reasoning_effort"] = (attempted.reasoning_effort, previous.reasoning_effort)
        if restore_model:
            settings["model_override"] = (attempted.model_override, previous.model_override)
        if not settings:
            return

        def restore(session: Session) -> None:
            query = select(SqlConversation).where(
                SqlConversation.workspace_id == current_workspace_id(),
                SqlConversation.id == conversation_id,
            )
            if self._supports_for_update:
                query = query.with_for_update()
            row = session.scalar(query)
            if row is None:
                return
            overrides = _decode_session_overrides(row.session_overrides)
            changed = False
            for key, (expected, original) in settings.items():
                if overrides.get(key) == expected and expected != original:
                    overrides[key] = original
                    changed = True
            if changed:
                row.session_overrides = _encode_session_overrides(overrides)
                row.updated_at = now_epoch()

        run_write_transaction(
            self._conv_session_immediate, "restore_session_settings_if_matches", restore
        )

    def clear_model_override_if_matches(
        self,
        conversation_id: str,
        expected_model_override: str,
    ) -> bool:
        """Clear only a matching model selection with an atomic settings compare-and-swap."""
        workspace_id = current_workspace_id()
        with self._conv_session("clear_model_override_if_matches") as session:
            original = session.scalar(
                select(SqlConversation.session_overrides).where(
                    SqlConversation.workspace_id == workspace_id,
                    SqlConversation.id == conversation_id,
                )
            )
            overrides: dict[str, Any] = json.loads(original) if original else {}
            if overrides.get("model_override") != expected_model_override:
                return False
            del overrides["model_override"]
            encoded = json.dumps(overrides, separators=(",", ":")) if overrides else None
            unchanged = SqlConversation.session_overrides == original
            if self._conv_engine.dialect.name == "mysql":
                # MySQL text collations can equate distinct, case-only model selections.
                unchanged = SqlConversation.session_overrides.cast(LargeBinary) == (
                    original.encode("utf-8") if original is not None else None
                )
            # Comparing the whole blob preserves concurrent updates to sibling settings too.
            result = cast(
                _RowCountResult,
                session.execute(
                    update(SqlConversation)
                    .where(
                        SqlConversation.workspace_id == workspace_id,
                        SqlConversation.id == conversation_id,
                        unchanged,
                    )
                    .values(session_overrides=encoded, updated_at=now_epoch())
                ),
            )
            return result.rowcount == 1

    def rename_conversation_if_title_matches(
        self,
        conversation_id: str,
        expected_title: str,
        title: str,
    ) -> Conversation | None:
        """Rename a conversation with an atomic title compare-and-swap."""
        updated_at = now_epoch()

        def write(session: Session) -> bool:
            result = cast(
                _RowCountResult,
                session.execute(
                    update(SqlConversation)
                    .where(
                        SqlConversation.workspace_id == current_workspace_id(),
                        SqlConversation.id == conversation_id,
                        SqlConversation.title == expected_title,
                    )
                    .values(
                        title=title,
                        updated_at=updated_at,
                    )
                ),
            )
            return result.rowcount == 1

        if not run_write_transaction(
            self._conv_session_immediate,
            "rename_conversation_if_title_matches",
            write,
        ):
            return None
        # Bulk UPDATE leaves no in-session ORM row to reuse; re-read.
        return self.get_conversation(conversation_id)

    def set_task_summary(self, conversation_id: str, task_summary: str) -> Conversation | None:
        """Set a human-readable task summary on a sub-agent conversation."""

        def write(session: Session) -> bool:
            result = cast(
                _RowCountResult,
                session.execute(
                    update(SqlConversationMetadata)
                    .where(
                        SqlConversationMetadata.workspace_id == current_workspace_id(),
                        SqlConversationMetadata.id == conversation_id,
                    )
                    .values(task_summary=task_summary)
                ),
            )
            return result.rowcount == 1

        if not run_write_transaction(self._session_immediate, "set_task_summary", write):
            return None
        return self.get_conversation(conversation_id)

    def set_runner_id(self, conversation_id: str, runner_id: str) -> bool:
        """
        Pin a conversation to a runner via atomic
        ``UPDATE ... WHERE runner_id IS NULL``.

        See :meth:`ConversationStore.set_runner_id` for the
        contract. Implementation: a single ``UPDATE`` statement
        whose ``WHERE`` clause matches both the conversation id
        and ``runner_id IS NULL``. Concurrent first-dispatches
        racing to pin the same conversation are serialized by
        the database — exactly one wins, the other's UPDATE
        affects zero rows and returns ``False``. The caller can
        then re-read the row to discover the winning runner.

        :param conversation_id: Conversation to pin.
        :param runner_id: Runner UUID to pin to.
        :returns: ``True`` if this call won the race and
            transitioned the row from NULL → ``runner_id``;
            ``False`` if the row was already pinned or doesn't
            exist.
        """
        from sqlalchemy import update

        def write(session: Session) -> bool:
            stmt = (
                update(SqlConversationMetadata)
                .where(
                    SqlConversationMetadata.workspace_id == current_workspace_id(),
                    SqlConversationMetadata.id == conversation_id,
                )
                .where(SqlConversationMetadata.runner_id.is_(None))
                # A flag written while unbound is not the new runner's to report.
                .values(
                    runner_id=runner_id,
                    background_work_running=None,
                    background_work_reported_at=None,
                )
            )
            result = cast(_RowCountResult, session.execute(stmt))
            return result.rowcount == 1

        return run_write_transaction(self._session_immediate, "set_runner_id", write)

    def touch_runner_liveness(self, runner_ids: list[str], now: int) -> None:
        """
        Stamp ``runner_last_seen`` for sessions bound to live runners.

        One bulk ``UPDATE`` on ``omnigent_conversation_metadata``, so
        ``conversations.updated_at`` (sidebar ordering) is untouched by
        construction. See the abstract method.

        :param runner_ids: Runner ids with a live tunnel. Empty = no-op.
        :param now: Epoch seconds to stamp.
        """
        if not runner_ids:
            return
        from sqlalchemy import update

        def write(session: Session) -> None:
            session.execute(
                update(SqlConversationMetadata)
                .where(
                    SqlConversationMetadata.workspace_id == current_workspace_id(),
                    SqlConversationMetadata.runner_id.in_(runner_ids),
                )
                .values(runner_last_seen=now)
            )

        run_write_transaction(self._session_immediate, "touch_runner_liveness", write)

    def clear_runner_liveness(self, runner_id: str, not_after: int | None = None) -> None:
        """
        Clear ``runner_last_seen`` for sessions bound to a runner.

        Lives on ``omnigent_conversation_metadata``, so ``conversations.updated_at``
        (sidebar ordering) is untouched by construction. See the abstract method.

        :param runner_id: The disconnected runner's id.
        :param not_after: When given, skip a row whose stamp is newer —
            another replica already re-stamped it after the runner
            reconnected there.
        """
        from sqlalchemy import update

        def write(session: Session) -> None:
            stmt = update(SqlConversationMetadata).where(
                SqlConversationMetadata.workspace_id == current_workspace_id(),
                SqlConversationMetadata.runner_id == runner_id,
            )
            if not_after is not None:
                stmt = stmt.where(
                    or_(
                        SqlConversationMetadata.runner_last_seen.is_(None),
                        SqlConversationMetadata.runner_last_seen <= not_after,
                    )
                )
            session.execute(stmt.values(runner_last_seen=None))

        run_write_transaction(self._session_immediate, "clear_runner_liveness", write)

    def set_session_live_status(self, conversation_id: str, status: str) -> None:
        """
        Persist the relay-observed turn status for one session.

        Lives on ``omnigent_conversation_metadata``, so ``conversations.updated_at``
        (sidebar ordering) is untouched by construction. See the abstract method.

        :param conversation_id: Session/conversation identifier.
        :param status: One of ``enum_codecs.SESSION_LIVE_STATUS``.
        """
        encoded_status = encode_session_live_status(status)

        def write(session: Session) -> None:
            _acp_ext.write_live_status(  # acp-ext: session-settings
                session,
                SqlConversationMetadata,
                current_workspace_id(),
                conversation_id,
                encoded_status,
                use_for_update=self._meta_supports_for_update,
            )

        run_write_transaction(self._session_immediate, "set_session_live_status", write)

    def settle_intentionally_stopped_session(self, conversation_id: str, runner_id: str) -> bool:
        """Settle stop intent without overwriting a replacement runner or failure."""

        def write(session: Session) -> bool:
            result = cast(
                _RowCountResult,
                session.execute(
                    update(SqlConversationMetadata)
                    .where(
                        SqlConversationMetadata.workspace_id == current_workspace_id(),
                        SqlConversationMetadata.id == conversation_id,
                        SqlConversationMetadata.runner_id == runner_id,
                        or_(
                            SqlConversationMetadata.live_status.is_(None),
                            SqlConversationMetadata.live_status.in_(
                                [
                                    encode_session_live_status("idle"),
                                    encode_session_live_status("running"),
                                    encode_session_live_status("waiting"),
                                ]
                            ),
                        ),
                    )
                    .values(live_status=encode_session_live_status("idle"))
                ),
            )
            return result.rowcount == 1

        return run_write_transaction(
            self._session_immediate, "settle_intentionally_stopped_session", write
        )

    def settle_orphaned_live_status(self, conversation_id: str, stale_before: int) -> bool:
        """Settle a stale running row with one conditional update."""

        def write(session: Session) -> bool:
            result = cast(
                _RowCountResult,
                session.execute(
                    update(SqlConversationMetadata)
                    .where(
                        SqlConversationMetadata.workspace_id == current_workspace_id(),
                        SqlConversationMetadata.id == conversation_id,
                        SqlConversationMetadata.runner_id.is_not(None),
                        SqlConversationMetadata.live_status.in_(
                            [
                                encode_session_live_status("running"),
                                encode_session_live_status("waiting"),
                            ]
                        ),
                        or_(
                            SqlConversationMetadata.runner_last_seen.is_(None),
                            SqlConversationMetadata.runner_last_seen < stale_before,
                        ),
                    )
                    .values(live_status=encode_session_live_status("idle"))
                ),
            )
            return result.rowcount == 1

        return run_write_transaction(self._session_immediate, "settle_orphaned_live_status", write)

    def set_pending_elicitation_count(self, conversation_id: str, count: int) -> None:
        """
        Persist the outstanding elicitation count for one session.

        Lives on ``omnigent_conversation_metadata``, so ``conversations.updated_at``
        (sidebar ordering) is untouched by construction. See the abstract method.

        :param conversation_id: Session/conversation identifier.
        :param count: Outstanding elicitations, ``>= 0``.
        """
        from sqlalchemy import update

        def write(session: Session) -> None:
            session.execute(
                update(SqlConversationMetadata)
                .where(
                    SqlConversationMetadata.workspace_id == current_workspace_id(),
                    SqlConversationMetadata.id == conversation_id,
                )
                .values(pending_elicitation_count=count)
            )

        run_write_transaction(self._session_immediate, "set_pending_elicitation_count", write)

    def set_background_work_running(
        self,
        conversation_id: str,
        running: bool,
        *,
        runner_id: str | None = None,
        unseen_since: int | None = None,
        reported_at: int | None = None,
    ) -> None:
        """
        Persist whether a session's background shells outlive its ended turn.

        Lives on ``omnigent_conversation_metadata``, so ``conversations.updated_at``
        (sidebar ordering) is untouched by construction. See the abstract method.

        :param conversation_id: Session/conversation identifier.
        :param running: ``True`` while a background shell outlives the turn.
        :param runner_id: When set, write only while the session is bound to it.
        :param unseen_since: When set, write only while the runner was last seen
            before this epoch second, or never.
        :param reported_at: When set, write only if no newer report is stored.
        """
        from sqlalchemy import or_, update

        conditions = [
            SqlConversationMetadata.workspace_id == current_workspace_id(),
            SqlConversationMetadata.id == conversation_id,
        ]
        if runner_id is not None:
            conditions.append(SqlConversationMetadata.runner_id == runner_id)
        if unseen_since is not None:
            conditions.append(
                or_(
                    SqlConversationMetadata.runner_last_seen.is_(None),
                    SqlConversationMetadata.runner_last_seen < unseen_since,
                )
            )

        values: dict[str, object] = {"background_work_running": running}
        if reported_at is not None:
            conditions.append(
                or_(
                    SqlConversationMetadata.background_work_reported_at.is_(None),
                    SqlConversationMetadata.background_work_reported_at < reported_at,
                )
            )
            values["background_work_reported_at"] = reported_at

        def write(session: Session) -> None:
            session.execute(update(SqlConversationMetadata).where(*conditions).values(**values))

        run_write_transaction(self._session_immediate, "set_background_work_running", write)

    def set_blocked_on(self, conversation_id: str, blocked_on: str | None) -> None:
        """
        Persist why a running session's agent is parked on a terminal prompt.

        Lives on ``omnigent_conversation_metadata``, so ``conversations.updated_at``
        (sidebar ordering) is untouched by construction. See the abstract method.

        :param conversation_id: Session/conversation identifier.
        :param blocked_on: The reason, at most 128 characters, or ``None``.
        """
        from sqlalchemy import update

        def write(session: Session) -> None:
            session.execute(
                update(SqlConversationMetadata)
                .where(
                    SqlConversationMetadata.workspace_id == current_workspace_id(),
                    SqlConversationMetadata.id == conversation_id,
                )
                .values(blocked_on=blocked_on)
            )

        run_write_transaction(self._session_immediate, "set_blocked_on", write)

    def replace_runner_id(
        self,
        conversation_id: str,
        runner_id: str,
        *,
        expected_runner_id: str | None = None,
        expected_binding: Conversation | None = None,
    ) -> Conversation:
        """
        Atomically overwrite ``conversations.runner_id``.

        Public ``PATCH /v1/sessions/{id}`` callers validate
        session-scoped agent ownership in the route before calling
        this method. Internal sub-agent code may also use this to
        rebind child conversations to their parent's current runner.

        :param conversation_id: Session/conversation identifier,
            e.g. ``"conv_abc123"``.
        :param runner_id: New runner id, e.g. ``"runner_abc123"``.
        :returns: The updated :class:`Conversation`.
        :raises ConversationNotFoundError: If no conversation row
            exists for ``conversation_id``.
        """

        def write(session: Session) -> SqlConversationMetadata:
            meta = session.get(
                SqlConversationMetadata,
                (current_workspace_id(), conversation_id),
                with_for_update=expected_binding is not None,
            )
            if meta is None:
                raise ConversationNotFoundError(
                    f"conversation {conversation_id!r} does not exist",
                )
            if expected_binding is not None and (
                meta.runner_id != expected_binding.runner_id
                or meta.host_id != expected_binding.host_id
            ):
                raise ValueError("The session binding changed; retry the request")
            if expected_runner_id is None:
                _bind_runner(meta, runner_id)
            else:
                # The old runner's background work is not the new runner's to report.
                reset = (
                    {"background_work_running": None, "background_work_reported_at": None}
                    if runner_id != expected_runner_id
                    else {}
                )
                session.execute(
                    update(SqlConversationMetadata)
                    .where(
                        SqlConversationMetadata.workspace_id == current_workspace_id(),
                        SqlConversationMetadata.id == conversation_id,
                        SqlConversationMetadata.runner_id == expected_runner_id,
                    )
                    .values(runner_id=runner_id, **reset)
                )
                session.refresh(meta)
            return meta

        meta = run_write_transaction(self._session_immediate, "replace_runner_id", write)
        with self._conv_session("replace_runner_id") as ap_sess:
            ap_row = ap_sess.get(SqlConversation, (current_workspace_id(), conversation_id))
            if ap_row is None:
                raise ConversationNotFoundError(
                    f"conversation {conversation_id!r} does not exist",
                )
            labels = _fetch_labels(ap_sess, conversation_id)
        return _to_conversation(ap_row, meta, labels)

    def clear_runner_id(
        self, conversation_id: str, *, expected_binding: Conversation | None = None
    ) -> Conversation:
        """
        Null out ``conversations.runner_id``. Atomic last-write-wins.

        :param conversation_id: Session/conversation identifier,
            e.g. ``"conv_abc123"``.
        :returns: The updated :class:`Conversation`.
        :raises ConversationNotFoundError: If no conversation row
            exists for ``conversation_id``.
        """

        def write(session: Session) -> SqlConversationMetadata:
            meta = session.get(
                SqlConversationMetadata,
                (current_workspace_id(), conversation_id),
                with_for_update=expected_binding is not None,
            )
            if meta is None:
                raise ConversationNotFoundError(
                    f"conversation {conversation_id!r} does not exist",
                )
            if expected_binding is not None and (
                meta.runner_id != expected_binding.runner_id
                or meta.host_id != expected_binding.host_id
            ):
                raise ValueError("The session binding changed; retry the request")
            _bind_runner(meta, None)
            return meta

        meta = run_write_transaction(self._session_immediate, "clear_runner_id", write)
        with self._conv_session("clear_runner_id") as ap_sess:
            ap_row = ap_sess.get(SqlConversation, (current_workspace_id(), conversation_id))
            if ap_row is None:
                raise ConversationNotFoundError(
                    f"conversation {conversation_id!r} does not exist",
                )
            labels = _fetch_labels(ap_sess, conversation_id)
        return _to_conversation(ap_row, meta, labels)

    def clear_host_binding(
        self,
        conversation_id: str,
        *,
        expected_host_id: str | None = None,
        expected_sandbox_id: str | None = None,
        clear_profile: bool = False,
    ) -> Conversation:
        """
        NULL ``host_id``/``workspace``/``git_branch``/``runner_id`` together.

        Single-transaction full unbind — see
        :meth:`ConversationStore.clear_host_binding`. ``host_id`` and
        ``workspace`` are cleared together so the row never violates
        ``ck_conversations_workspace_required_for_host`` mid-update.

        :param conversation_id: Session/conversation identifier,
            e.g. ``"conv_abc123"``.
        :param expected_host_id: When supplied, clear only if the current host
            still matches this identity; otherwise leave every binding field unchanged.
        :returns: The current :class:`Conversation` after the conditional clear.
        :raises ConversationNotFoundError: If no conversation row
            exists for ``conversation_id``.
        """

        if expected_host_id is not None:
            expected_host_id = uuid_to_bytes(expected_host_id).hex()

        def write(session: Session) -> SqlConversationMetadata:
            host = (
                session.get(
                    SqlHost, (current_workspace_id(), expected_host_id), with_for_update=True
                )
                if expected_host_id
                else None
            )

            meta = session.get(
                SqlConversationMetadata,
                (current_workspace_id(), conversation_id),
                with_for_update=True,
            )
            if meta is None:
                raise ConversationNotFoundError(
                    f"conversation {conversation_id!r} does not exist",
                )
            if expected_host_id is not None and meta.host_id != expected_host_id:
                return meta
            if expected_sandbox_id is not None and (
                host is None or host.sandbox_id != expected_sandbox_id
            ):
                return meta
            if not clear_profile and meta.host_id is not None:
                with self._profile_label_session(session, read_only=True) as labels:
                    profiled = has_profile_reference(
                        _fetch_labels(labels, conversation_id, keys=PROFILE_LABEL_KEYS)
                    )
                host = session.get(SqlHost, (current_workspace_id(), meta.host_id))
                if profiled and host is not None and host.deleted_at is None:
                    return meta
            meta.host_id = None
            meta.workspace = None
            meta.git_branch = None
            _bind_runner(meta, None)
            return meta

        meta = run_write_transaction(self._session_immediate, "clear_host_binding", write)
        with self._conv_session("clear_host_binding") as ap_sess:
            ap_row = ap_sess.get(SqlConversation, (current_workspace_id(), conversation_id))
            if ap_row is None:
                raise ConversationNotFoundError(
                    f"conversation {conversation_id!r} does not exist",
                )
            labels = _fetch_labels(ap_sess, conversation_id)
        return _to_conversation(ap_row, meta, labels)

    def list_runner_session_statuses(
        self, runner_id: str, *, after: str | None = None, limit: int = 200
    ) -> list[tuple[str, str | None]]:
        """Page teardown candidates through the workspace/runner/session-ID index."""
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        statement = select(SqlConversationMetadata.id, SqlConversationMetadata.live_status).where(
            SqlConversationMetadata.workspace_id == current_workspace_id(),
            SqlConversationMetadata.runner_id == runner_id,
        )
        if after is not None:
            statement = statement.where(SqlConversationMetadata.id > after)
        statement = statement.order_by(SqlConversationMetadata.id).limit(limit)
        with self._session("list_runner_session_statuses") as session:
            rows = session.execute(statement).all()
        statuses: list[tuple[str, str | None]] = []
        for session_id, status in rows:
            try:
                decoded = decode_session_live_status(status) if status is not None else None
            except ValueError:
                # A newer replica's status must not discard the rest of this page.
                _logger.debug(
                    "Unknown live status %r for session %s during runner teardown",
                    status,
                    session_id,
                )
                decoded = None
            statuses.append((session_id, decoded))
        return statuses

    def get_runner_host_ids(self, runner_id: str) -> list[str]:
        """Resolve legacy runner-only clients through the existing runner index."""
        # One statement keeps a consistent snapshot during concurrent runner rotation.
        # Discovery has its own safety budget; mutation source lookups stay smaller.
        with self._session("resolve_runner_host") as session:
            rows = (
                session.execute(
                    select(SqlConversationMetadata.host_id)
                    .where(
                        SqlConversationMetadata.workspace_id == current_workspace_id(),
                        SqlConversationMetadata.runner_id == runner_id,
                    )
                    .order_by(SqlConversationMetadata.id)
                    .limit(_RUNNER_HOST_LOOKUP_LIMIT + 1)
                )
                .scalars()
                .all()
            )
        host_ids = sorted({host_id for host_id in rows if host_id is not None})
        if len(host_ids) > 1:
            return host_ids[:2]
        if len(rows) > _RUNNER_HOST_LOOKUP_LIMIT:
            raise ValueError("Runner host lookup exceeds the safety limit; launch a new runner")
        return host_ids

    def touch_profile_runner_liveness(self, runner_id: str, now: int) -> None:
        def write(session: Session) -> None:
            ids = list(
                session.scalars(
                    select(SqlConversationMetadata.id)
                    .where(
                        SqlConversationMetadata.workspace_id == current_workspace_id(),
                        SqlConversationMetadata.runner_id == runner_id,
                    )
                    .order_by(SqlConversationMetadata.id)
                    .limit(_RUNNER_HOST_LOOKUP_LIMIT + 1)
                    .with_for_update()
                )
            )
            if len(ids) > _RUNNER_HOST_LOOKUP_LIMIT:
                raise ValueError(
                    "Runner host lookup exceeds the safety limit; launch a new runner"
                )
            if ids:
                # Row locks retain each runner binding until its liveness stamp commits.
                session.execute(
                    update(SqlConversationMetadata)
                    .where(
                        SqlConversationMetadata.workspace_id == current_workspace_id(),
                        SqlConversationMetadata.id.in_(ids),
                    )
                    .values(runner_last_seen=now)
                )

        run_write_transaction(self._session_immediate, "admit_profile_runner", write)

    @staticmethod
    def _runner_binding_candidates(session: Session, runner_id: str | None) -> list[Any]:
        # Apply residual host/source checks in Python after this indexed, bounded read.
        statement = select(
            SqlConversationMetadata.id,
            SqlConversationMetadata.host_id,
            SqlConversationMetadata.workspace,
            SqlConversationMetadata.git_branch,
        ).where(
            SqlConversationMetadata.workspace_id == current_workspace_id(),
            SqlConversationMetadata.runner_id == runner_id,
        )
        return list(
            session.execute(
                statement.order_by(SqlConversationMetadata.id).limit(_RUNNER_BINDING_LIMIT + 1)
            )
        )

    @contextmanager
    def _profile_label_session(
        self, metadata_session: Session, *, read_only: bool = False
    ) -> Iterator[Session]:
        if self._conv_engine is self._engine:
            yield metadata_session
        else:
            session_maker = self._conv_session if read_only else self._conv_session_immediate
            operation = "check_profile_host_affinity" if read_only else "accept_sandbox_profile"
            with session_maker(operation) as session:
                yield session

    @staticmethod
    def _accept_profile_labels(
        session: Session, conversation_id: str, snapshot: dict[str, Any]
    ) -> None:
        row = session.get(
            SqlConversation, (current_workspace_id(), conversation_id), with_for_update=True
        )
        if row is None:
            raise ConversationNotFoundError(f"conversation {conversation_id!r} does not exist")
        saved = profile_from_labels(
            _fetch_labels(session, conversation_id, keys=PROFILE_LABEL_KEYS)
        )
        if saved is not None:
            if not same_profile_identity(saved, snapshot):
                raise ValueError("A session's sandbox profile cannot be changed")
            return
        _upsert_prepared_labels(session, conversation_id, profile_labels(snapshot), now_epoch())

    def accept_sandbox_profile(self, conversation_id: str, snapshot: dict[str, Any]) -> None:
        run_write_transaction(
            self._conv_session_immediate,
            "accept_sandbox_profile",
            lambda session: self._accept_profile_labels(session, conversation_id, snapshot),
        )

    @staticmethod
    def _can_bind_profile_host(session: Session, previous_host: str | None, host_id: str) -> bool:
        if previous_host in (None, host_id):
            return True
        previous = session.get(SqlHost, (current_workspace_id(), previous_host))
        return previous is None or previous.deleted_at is not None

    def can_bind_profile_host(self, conversation_id: str, host_id: str) -> bool:
        host_id = uuid_to_bytes(host_id).hex()
        with self._session("check_profile_host_affinity") as session:
            meta = session.get(SqlConversationMetadata, (current_workspace_id(), conversation_id))
            return meta is not None and self._can_bind_profile_host(session, meta.host_id, host_id)

    def reassign_runner_with_host(
        self,
        conversation_id: str,
        host_id: str,
        runner_id: str | None,
        *,
        expected_runner_id: str | None,
        keep_hostless: bool = False,
        profile_snapshot: dict[str, Any] | None = None,
    ) -> None:
        """Validate the source before accepting labels and transferring its binding."""
        host_id = uuid_to_bytes(host_id).hex()

        def write(session: Session) -> None:
            host = session.get(SqlHost, (current_workspace_id(), host_id), with_for_update=True)
            if host is None or host.deleted_at is not None:
                raise ValueError("The runner's host is no longer available")
            meta = session.get(
                SqlConversationMetadata,
                (current_workspace_id(), conversation_id),
                with_for_update=True,
            )
            if meta is None:
                raise ConversationNotFoundError(f"conversation {conversation_id!r} does not exist")
            if meta.runner_id != expected_runner_id or meta.host_id not in (None, host_id):
                raise ValueError("The session binding changed; retry the request")
            candidates = self._runner_binding_candidates(session, runner_id or expected_runner_id)
            source = next(
                (
                    row
                    for row in candidates
                    if row.host_id == host_id and row.id != conversation_id
                ),
                None,
            )
            if source is None:
                raise ValueError(
                    "Bind the replacement session before detaching the managed runner"
                )
            if profile_snapshot is not None:
                with self._profile_label_session(session) as labels:
                    self._accept_profile_labels(labels, conversation_id, profile_snapshot)
            if runner_id is not None and not keep_hostless:
                meta.host_id, meta.workspace, meta.git_branch = (
                    source.host_id,
                    source.workspace,
                    source.git_branch,
                )
            _bind_runner(meta, runner_id)

        run_write_transaction(self._session_immediate, "rotate_profiled_runner", write)

    @staticmethod
    def _profile_host_binding(
        meta: SqlConversationMetadata, snapshot: dict[str, Any] | None
    ) -> ProfileHostBinding:
        return ProfileHostBinding(
            meta.id,
            meta.host_id,
            meta.workspace,
            meta.git_branch,
            meta.runner_id,
            encode_snapshot(snapshot) if snapshot else None,
            meta.host_id if snapshot else None,
        )

    def get_profile_host_binding(self, conversation_id: str) -> ProfileHostBinding:
        with self._conv_session("read_session_profile") as labels:
            snapshot = profile_from_labels(
                _fetch_labels(labels, conversation_id, keys=PROFILE_LABEL_KEYS)
            )
        with self._session("read_profile_host_binding") as session:
            meta = session.get(SqlConversationMetadata, (current_workspace_id(), conversation_id))
            if meta is None:
                raise ConversationNotFoundError(f"conversation {conversation_id!r} does not exist")
            return self._profile_host_binding(meta, snapshot)

    def bind_profiled_host(
        self,
        conversation_id: str,
        host_id: str,
        workspace: str,
        snapshot: dict[str, Any],
        *,
        runner_id: str | None = None,
        git_branch: str | None = None,
        expected_binding: ProfileHostBinding | None = None,
        replace_stale_runner: bool = False,
    ) -> ProfileHostBinding:
        host_id = uuid_to_bytes(host_id).hex()

        def write(session: Session) -> ProfileHostBinding:
            lock_host_for_binding(session, host_id)
            meta = session.get(
                SqlConversationMetadata,
                (current_workspace_id(), conversation_id),
                with_for_update=True,
            )
            if meta is None:
                raise ConversationNotFoundError(f"conversation {conversation_id!r} does not exist")
            if not self._can_bind_profile_host(session, meta.host_id, host_id):
                raise ValueError("The session binding changed; retry the request")
            if runner_id is not None and meta.runner_id is not None:
                if (
                    not replace_stale_runner
                    or expected_binding is None
                    or meta.host_id != host_id
                    or meta.runner_id != expected_binding.runner_id
                ):
                    raise ValueError("The session binding changed; retry the request")
                if runner_seen_is_fresh(meta.runner_last_seen):
                    raise ValueError(
                        "The previous runner is still connected; retry after disconnect"
                    )
            with self._profile_label_session(session) as labels:
                saved = profile_from_labels(
                    _fetch_labels(labels, conversation_id, keys=PROFILE_LABEL_KEYS)
                )
                previous = self._profile_host_binding(meta, saved)
                if expected_binding is not None and previous != expected_binding:
                    raise ValueError("The session binding changed; retry the request")
                self._accept_profile_labels(labels, conversation_id, snapshot)
            if git_branch is not None or meta.host_id != host_id or meta.workspace != workspace:
                meta.git_branch = git_branch
            meta.host_id, meta.workspace = host_id, workspace
            if runner_id is not None:
                _bind_runner(meta, runner_id)
                meta.runner_last_seen = None
            return previous

        return run_write_transaction(self._session_immediate, "bind_profiled_host", write)

    def rollback_profiled_host(
        self, previous: ProfileHostBinding, *, expected_host_id: str, expected_runner_id: str
    ) -> bool:
        expected_host_id = uuid_to_bytes(expected_host_id).hex()

        def write(session: Session) -> bool:
            previous_host = (
                session.get(
                    SqlHost, (current_workspace_id(), previous.host_id), with_for_update=True
                )
                if previous.host_id is not None
                else None
            )
            meta = session.get(
                SqlConversationMetadata,
                (current_workspace_id(), previous.session_id),
                with_for_update=True,
            )
            if meta is None:
                return False
            if meta.host_id != expected_host_id or meta.runner_id != expected_runner_id:
                return (meta.host_id, meta.workspace, meta.git_branch, meta.runner_id) == (
                    previous.host_id,
                    previous.workspace,
                    previous.git_branch,
                    previous.runner_id,
                )
            if previous.host_id is not None and (
                previous_host is None or previous_host.deleted_at is not None
            ):
                # A removed source host cannot be restored; leave the session
                # unbound so a failed transfer can be retried.
                meta.host_id = meta.workspace = meta.git_branch = None
                _bind_runner(meta, None)
            else:
                meta.host_id, meta.workspace, meta.git_branch = (
                    previous.host_id,
                    previous.workspace,
                    previous.git_branch,
                )
                _bind_runner(meta, previous.runner_id)
            # Split databases retain the accepted reference if metadata rolls back;
            # deleting it first could leave a live binding without its profile.
            if previous.profile_snapshot is None and self._conv_engine is self._engine:
                with self._profile_label_session(session) as labels:
                    labels.execute(
                        delete(SqlConversationLabel).where(
                            SqlConversationLabel.workspace_id == current_workspace_id(),
                            SqlConversationLabel.conversation_id == previous.session_id,
                            SqlConversationLabel.key.in_(PROFILE_LABEL_KEYS),
                        )
                    )
            return True

        return run_write_transaction(self._session_immediate, "rollback_profiled_host", write)

    def rollback_runner_reassignment(
        self,
        previous: Conversation,
        *,
        expected_runner_id: str,
        expected_host_id: str | None,
    ) -> bool:
        """Undo a failed rotation without erasing a newer binding or the last host link."""

        def write(session: Session) -> bool:
            hosts = {
                host_id: session.get(
                    SqlHost, (current_workspace_id(), host_id), with_for_update=True
                )
                for host_id in sorted(
                    {value for value in (previous.host_id, expected_host_id) if value}
                )
            }
            meta = session.get(
                SqlConversationMetadata,
                (current_workspace_id(), previous.id),
                with_for_update=True,
            )
            if meta is None:
                raise ConversationNotFoundError(f"conversation {previous.id!r} does not exist")
            if meta.runner_id != expected_runner_id or meta.host_id != expected_host_id:
                return False
            if meta.host_id is not None:
                candidates = self._runner_binding_candidates(session, expected_runner_id)
                if not any(
                    row.host_id == expected_host_id and row.id != previous.id for row in candidates
                ):
                    return False
            if previous.runner_id is not None:
                previous_host = hosts.get(previous.host_id) if previous.host_id else None
                if previous_host is not None and previous_host.deleted_at is not None:
                    return False
                meta.host_id = previous.host_id
                meta.workspace = previous.workspace
                meta.git_branch = previous.git_branch
            _bind_runner(meta, previous.runner_id)
            return True

        return run_write_transaction(self._session_immediate, "rollback_profiled_runner", write)

    def list_conversations_by_runner_id(
        self,
        runner_id: str,
    ) -> list[Conversation]:
        """
        Return all conversations bound to the given ``runner_id``.

        :param runner_id: Runner identifier, e.g.
            ``"runner_token_a1b2c3d4..."``.
        :returns: List of :class:`Conversation` entities.
        """
        with self._session("list_conversations_by_runner_id") as session:
            meta_rows = (
                session.execute(
                    select(SqlConversationMetadata).where(
                        SqlConversationMetadata.workspace_id == current_workspace_id(),
                        SqlConversationMetadata.runner_id == runner_id,
                    )
                )
                .scalars()
                .all()
            )
        if not meta_rows:
            return []
        conv_ids = [m.id for m in meta_rows]
        meta_by_id = {m.id: m for m in meta_rows}
        with self._conv_session("list_conversations_by_runner_id") as ap_sess:
            ap_rows = (
                ap_sess.execute(
                    select(SqlConversation).where(
                        SqlConversation.workspace_id == current_workspace_id(),
                        SqlConversation.id.in_(conv_ids),
                    )
                )
                .scalars()
                .all()
            )
            # Hydrate labels (one batched query, no N+1): the runner
            # session-init envelope is built from ``conversation.labels``, and
            # the reconnect path (``_on_runner_connect``) sources its
            # conversations here. Without this the envelope ships empty labels,
            # so fork directives (carry-history / source transcript) never reach
            # the runner and a forked native session launches without history.
            labels_by_conv = _fetch_labels_bulk(ap_sess, conv_ids)
        return [
            _to_conversation(r, meta_by_id.get(r.id), labels_by_conv.get(r.id, {}))
            for r in ap_rows
        ]

    def set_host_id(
        self,
        conversation_id: str,
        host_id: str,
        workspace: str | None = None,
        git_branch: str | None = None,
    ) -> Conversation:
        """
        Set the host that launched (or should launch) the runner.

        Last-write-wins — mirrors :meth:`replace_runner_id`.

        ``workspace`` is updated together with ``host_id`` when
        provided so the row never violates
        ``ck_conversations_workspace_required_for_host`` mid-update.
        Callers that already populated ``workspace`` at session
        create can pass ``None`` to leave it untouched.

        :param conversation_id: Session/conversation identifier,
            e.g. ``"conv_abc123"``.
        :param host_id: Host identifier, e.g.
            ``"host_a1b2c3d4..."``.
        :param workspace: Optional canonical absolute workspace
            path to set alongside ``host_id``, e.g.
            ``"/Users/corey/projects/myapp"``. ``None`` (default)
            leaves the existing workspace value untouched —
            useful when the workspace was set at session create.
        :param git_branch: Optional git branch checked out in a
            server-created worktree, e.g. ``"feature/login"``. Set
            together with ``host_id``/``workspace`` when binding an
            existing session to a freshly created worktree (the fork
            resume path). ``None`` preserves the branch on the same
            host/workspace, but clears it when the host or an explicitly
            supplied workspace changes.
        :returns: The updated :class:`Conversation`.
        :raises ConversationNotFoundError: If no conversation row
            exists for ``conversation_id``.
        :raises IntegrityError: If the resulting row violates
            ``ck_conversations_workspace_required_for_host`` (i.e.
            ``host_id`` is being set on a row with no ``workspace``
            and the caller did not supply one).
        """

        def write(session: Session) -> SqlConversationMetadata:
            lock_host_for_binding(session, host_id)
            meta = session.get(
                SqlConversationMetadata,
                (current_workspace_id(), conversation_id),
                with_for_update=True,
            )
            if meta is None:
                raise ConversationNotFoundError(
                    f"conversation {conversation_id!r} does not exist",
                )
            if meta.host_id is not None and meta.host_id != host_id:
                with self._profile_label_session(session, read_only=True) as labels:
                    profiled = has_profile_reference(
                        _fetch_labels(labels, conversation_id, keys=PROFILE_LABEL_KEYS)
                    )
                if profiled and not self._can_bind_profile_host(session, meta.host_id, host_id):
                    raise ValueError("A profiled session cannot be moved to a different host")
            binding_changed = meta.host_id != host_id or (
                workspace is not None and meta.workspace != workspace
            )
            meta.host_id = host_id
            if workspace is not None:
                meta.workspace = workspace
            if git_branch is not None or binding_changed:
                meta.git_branch = git_branch
            return meta

        meta = run_write_transaction(self._session_immediate, "set_host_id", write)
        with self._conv_session("set_host_id") as ap_sess:
            ap_row = ap_sess.get(SqlConversation, (current_workspace_id(), conversation_id))
            if ap_row is None:
                raise ConversationNotFoundError(
                    f"conversation {conversation_id!r} does not exist",
                )
            labels = _fetch_labels(ap_sess, conversation_id)
        return _to_conversation(ap_row, meta, labels)

    def set_external_session_id(
        self,
        conversation_id: str,
        value: str,
    ) -> Conversation:
        """
        Persist the runtime-native session id this conversation wraps.

        Idempotent on same-value writes; raises ``ValueError`` on
        attempted overwrite of an existing different value. See
        :meth:`ConversationStore.set_external_session_id` for the
        full contract.

        :param conversation_id: Conversation to update, e.g.
            ``"conv_abc123"``.
        :param value: Runtime-native session id, e.g.
            ``"a1b2c3d4-..."``.
        :returns: The updated :class:`Conversation`.
        :raises ConversationNotFoundError: If no conversation row
            exists for ``conversation_id``.
        :raises ValueError: If the row already has a different
            ``external_session_id``.
        """
        updated_at = now_epoch()

        def update_metadata(session: Session) -> tuple[SqlConversationMetadata, bool]:
            meta_query = select(SqlConversationMetadata).where(
                SqlConversationMetadata.workspace_id == current_workspace_id(),
                SqlConversationMetadata.id == conversation_id,
            )
            if self._meta_supports_for_update:
                meta_query = meta_query.with_for_update()
            meta = session.scalar(meta_query)
            if meta is None:
                raise ConversationNotFoundError(
                    f"conversation {conversation_id!r} does not exist",
                )
            existing = meta.external_session_id
            if existing is not None and existing != value:
                raise ValueError(
                    f"conversation {conversation_id!r} already has "
                    f"external_session_id={existing!r}; refusing to "
                    f"overwrite with {value!r}",
                )
            changed = existing != value
            if changed:
                meta.external_session_id = value
            return meta, changed

        meta, changed = run_write_transaction(
            self._session_immediate,
            "set_external_session_id_metadata",
            update_metadata,
        )

        def update_ap(ap_sess: Session) -> tuple[SqlConversation, dict[str, str]]:
            ap_row = ap_sess.get(SqlConversation, (current_workspace_id(), conversation_id))
            if ap_row is None:
                raise ConversationNotFoundError(
                    f"conversation {conversation_id!r} does not exist",
                )
            if changed:
                ap_row.updated_at = updated_at
            labels = _fetch_labels(ap_sess, conversation_id)
            return ap_row, labels

        ap_row, labels = run_write_transaction(
            self._conv_session_immediate,
            "set_external_session_id_conversation",
            update_ap,
        )
        return _to_conversation(ap_row, meta, labels)

    def create_session_with_agent(
        self,
        *,
        agent_id: str,
        agent_name: str,
        agent_bundle_location: str,
        agent_description: str | None,
        title: str | None = None,
        labels: dict[str, str] | None = None,
        reasoning_effort: str | None = None,
        model_override: str | None = None,
        workspace: str | None = None,
        git_branch: str | None = None,
        terminal_launch_args: list[str] | None = None,
        parent_conversation_id: str | None = None,
        runner_id: str | None = None,
        project_id: str | None = None,
        host_id: str | None = None,
        inference_snapshot: dict[str, Any] | None = None,
        created_by: str | None = None,
        acp_session_settings: dict[str, Any] | None = None,  # acp-ext: session-settings
    ) -> CreatedSession:
        """
        Insert a conversation row and session-scoped agent.

        The AP conversation phase commits before the Omnigent agent and
        metadata phase. Each transaction retries independently on CRDB;
        the split databases cannot provide one atomic commit across both.

        :param agent_id: Pre-generated agent id, e.g.
            ``"ag_abc123"``.
        :param agent_name: Human-readable agent name from the
            uploaded spec, e.g. ``"code-assistant"``.
        :param agent_bundle_location: Artifact-store key for the
            uploaded bundle, e.g. ``"ag_abc123/a1b2c3d4"``.
        :param agent_description: Optional spec description.
            ``None`` when the spec omits it.
        :param title: Optional session title, e.g.
            ``"debugging auth flow"``.
        :param labels: Optional initial guardrails labels,
            e.g. ``{"env": "test"}``. ``None`` writes no labels.
        :param reasoning_effort: Optional per-session
            reasoning-effort hint, e.g. ``"high"``. ``None``
            means use the agent default.
        :param workspace: Optional starting cwd to record on the
            session for display, e.g.
            ``"/Users/corey/projects/myapp"``. CLI-launched
            sessions populate this with ``os.getcwd()``;
            multipart bundle uploads from the Web UI may pass
            ``None`` — but only when ``host_id`` is also unset (the
            ``ck_conversations_workspace_required_for_host``
            constraint requires the pair).
        :param git_branch: Optional branch associated with ``workspace``.
        :param terminal_launch_args: Optional pass-through CLI args
            for a native terminal wrapper (claude / codex), e.g.
            ``["--dangerously-skip-permissions"]``. ``None`` leaves
            the column NULL.
        :param parent_conversation_id: Optional parent conversation
            id, e.g. ``"conv_parent1"``. When set, the new session
            is a sub-agent child of that conversation
            (``kind="sub_agent"``) and inherits its spawn-tree root.
            ``None`` creates a top-level session.
        :param runner_id: Optional runner binding to persist at
            creation time, e.g. ``"runner_abc123"``. Child sessions
            inherit the parent's binding through this field so
            runner dispatch remains explicit in store state.
        :param host_id: Optional external host the session binds to,
            e.g. ``"host_a1b2c3d4..."``. Persisted at creation so a
            bundled create with a caller-supplied host can launch a
            runner on it, mirroring the JSON create path. Requires a
            non-``None`` ``workspace``.
        :param created_by: Identity of the creating user, recorded on the
            session-scoped agent so its code can only be mutated by the
            owner. ``None`` in single-user mode.
        :returns: A :class:`CreatedSession` with both entities.
        :raises ConversationNotFoundError: If
            ``parent_conversation_id`` is set but no such
            conversation exists.
        """
        return self._create_session_with_agent_with_id(
            generate_conversation_id(),
            agent_id=agent_id,
            agent_name=agent_name,
            agent_bundle_location=agent_bundle_location,
            agent_description=agent_description,
            title=title,
            labels=labels,
            reasoning_effort=reasoning_effort,
            model_override=model_override,
            workspace=workspace,
            git_branch=git_branch,
            terminal_launch_args=terminal_launch_args,
            parent_conversation_id=parent_conversation_id,
            runner_id=runner_id,
            project_id=project_id,
            host_id=host_id,
            inference_snapshot=inference_snapshot,
            created_by=created_by,
            acp_session_settings=acp_session_settings,  # acp-ext: session-settings
        )

    def _create_session_with_agent_with_id(
        self,
        conversation_id: str,
        *,
        agent_id: str,
        agent_name: str,
        agent_bundle_location: str,
        agent_description: str | None,
        title: str | None = None,
        labels: dict[str, str] | None = None,
        reasoning_effort: str | None = None,
        model_override: str | None = None,
        workspace: str | None = None,
        git_branch: str | None = None,
        terminal_launch_args: list[str] | None = None,
        parent_conversation_id: str | None = None,
        runner_id: str | None = None,
        project_id: str | None = None,
        host_id: str | None = None,
        inference_snapshot: dict[str, Any] | None = None,
        created_by: str | None = None,
        acp_session_settings: dict[str, Any] | None = None,  # acp-ext: session-settings
    ) -> CreatedSession:
        """Body of :meth:`create_session_with_agent` under a caller-supplied
        ``conversation_id``. The public method generates a fresh id; this seam
        lets a subclass inject one (MAS's WHS-homed store injects the WHS node id)."""
        from omnigent.stores.conversation_store import ConversationNotFoundError

        now = now_epoch()
        encoded_overrides = _encode_session_overrides(
            {
                "reasoning_effort": reasoning_effort,
                "model_override": model_override,
            }
        )
        encoded_inference_snapshot = (
            json.dumps(inference_snapshot) if inference_snapshot is not None else None
        )
        prepared_labels = _prepare_label_updates(labels) if labels else {}

        # Conversation + labels go to AP; agent + metadata go to Omnigent.
        # Get parent root_id from AP first.
        root_conversation_id: str | None = None
        if parent_conversation_id is not None:
            with self._conv_session("create_session_with_agent") as ap_sess:
                parent_row = ap_sess.get(
                    SqlConversation, (current_workspace_id(), parent_conversation_id)
                )
                if parent_row is None:
                    raise ConversationNotFoundError(
                        f"parent conversation {parent_conversation_id!r} does not exist"
                    )
                root_conversation_id = parent_row.root_conversation_id
            if inference_snapshot is None:
                parent_meta = self._get_meta(parent_conversation_id)
                encoded_inference_snapshot = (
                    parent_meta.inference_snapshot if parent_meta else None
                )

        _validate_inference_snapshot(encoded_inference_snapshot)

        def insert_ap(ap_sess: Session) -> SqlConversation:
            conversation_row = _new_session_conversation_row(
                conversation_id,
                now,
                title,
                parent_conversation_id=parent_conversation_id,
                root_conversation_id=root_conversation_id,
                agent_id=agent_id,
                session_overrides=encoded_overrides,
            )
            ap_sess.add(conversation_row)
            if prepared_labels:
                _upsert_prepared_labels(ap_sess, conversation_id, prepared_labels, now)
            return conversation_row

        _tx = _acp_ext.create_tx(self, acp_session_settings)  # acp-ext: session-settings
        conversation_row = _tx.conv(
            self._conv_session_immediate,
            "create_session_with_agent_conversation",
            insert_ap,
        )

        def insert_metadata(
            session: Session,
        ) -> tuple[SqlConversationMetadata, SqlAgent]:
            lock_host_for_binding(session, host_id)
            agent_row = _new_session_agent_row(
                created_by=created_by,
                agent_id=agent_id,
                agent_name=agent_name,
                agent_bundle_location=agent_bundle_location,
                agent_description=agent_description,
                now=now,
            )
            meta_row = _new_session_metadata_row(
                conversation_id,
                parent_conversation_id=parent_conversation_id,
                runner_id=runner_id,
                project_id=project_id,
                workspace=workspace,
                git_branch=git_branch,
                terminal_launch_args=terminal_launch_args,
                host_id=host_id,
                inference_snapshot=encoded_inference_snapshot,
                session_state=_acp_ext.encode_acp_state(acp_session_settings),
            )
            session.add(agent_row)
            session.add(meta_row)
            return meta_row, agent_row

        try:
            conversation_row, (meta_row, agent_row) = _tx.meta(
                self._session_immediate,
                "create_session_with_agent_metadata",
                insert_metadata,
            )
        except OmnigentError:
            self._discard_unbound_conversation(conversation_id)
            raise

        return _created_session_from_rows(
            conversation_row,
            meta_row,
            agent_row,
            prepared_labels,
        )

    def fork_conversation(
        self,
        source_conversation_id: str,
        *,
        title: str | None = None,
        agent_id: str | None = None,
        cloned_agent_name: str | None = None,
        cloned_agent_bundle_location: str | None = None,
        cloned_agent_description: str | None = None,
        copy_model_settings: bool = True,
        copy_terminal_launch_args: bool = True,
        copy_inference_snapshot: bool = True,
        override_model_override: str | None = None,
        override_model_override_set: bool = False,
        override_reasoning_effort: str | None = None,
        override_reasoning_effort_set: bool = False,
        override_terminal_launch_args: list[str] | None = None,
        override_terminal_launch_args_set: bool = False,
        dropped_label_keys: frozenset[str] = frozenset(),
        extra_labels: dict[str, str] | None = None,
        carry_history_into_native: bool = False,
        resume_source_native_session: bool = True,
        presentation_labels: dict[str, str] | None = None,
        up_to_response_id: str | None = None,
        before_item_id: str | None = None,
        copy_items: bool = True,
        continue_source: bool = False,
        project_id: str | None = None,
        file_id_map: Mapping[str, str] | None = None,
        created_by: str | None = None,
        conversation_id: str | None = None,
        side_chat_parent_id: str | None = None,
    ) -> Conversation:
        """
        Deep-copy a conversation and its items into a new conversation.

        Reads the source conversation and all its items in one
        transaction, creates a new top-level ``SqlConversation``
        (``kind="default"``, ``parent_conversation_id=None``)
        with the source's ``reasoning_effort``,
        ``terminal_launch_args``, and (unless overridden)
        ``agent_id``, copies each item with a fresh ID and position
        while preserving its original timestamp, and inserts FTS records
        for each copied item. Identity-bound
        columns (``external_session_id``, ``workspace``,
        ``git_branch``) are deliberately NOT copied — a fork is a
        fresh session that re-binds those on its own launch. Source
        ``workspace_missing`` errors become notices about that old binding.
        Labels are copied EXCEPT instance-scoped ones
        (:data:`_INSTANCE_SCOPED_LABEL_KEYS` — native bridge ids,
        context metrics), which belong to the source's running instance
        and would mis-route or mis-display on the clone.
        When the source had a ``workspace`` — or is a runner-bound native
        session whose workspace metadata was lost — the fork is additionally
        stamped with ``FORK_SOURCE_LABEL_KEY`` (value = source id) so the
        unbound clone reports offline until it rebinds a directory (see
        :class:`SessionConnectivity`).

        :param source_conversation_id: ID of the conversation to
            fork, e.g. ``"conv_abc123"``.
        :param title: Title for the new conversation. When
            ``None``, defaults to ``"Fork of <source_title>"``
            (or ``"Fork of <source_id>"`` when the source has no
            title).
        :param agent_id: Agent ID to bind the fork to. When ``None``,
            the fork inherits the source's ``agent_id``. With
            ``cloned_agent_bundle_location`` set, a fresh agent row is
            created with this id; otherwise it must name an existing
            agent, whose ``session_id`` is repointed at the fork.
        :param cloned_agent_name: Name for the cloned agent row.
            Required when ``cloned_agent_bundle_location`` is set.
        :param cloned_agent_bundle_location: When set, clone this
            bundle into a new session-scoped agent row (id
            ``agent_id``) in the same Omnigent transaction as the fork
            metadata. ``None`` keeps the legacy bind-existing behavior.
        :param cloned_agent_description: Optional description for the
            cloned agent row. Ignored unless
            ``cloned_agent_bundle_location`` is set.
        :param copy_model_settings: When ``True`` (default), copy the
            source's ``model_override`` and ``reasoning_effort``. When
            ``False``, both are left ``None`` so the fork falls back to
            the bound agent's defaults — used when the fork switches to
            an agent in a different provider family, where the source's
            model id is meaningless (a model is provider-bound).
        :param copy_inference_snapshot: When ``True`` (default), the fork
            keeps the source's saved provider binding. When ``False``, it has
            none and resolves its provider like a new session: used when the
            fork binds another agent, whose provider may differ.
        :param override_model_override: Explicit ``model_override`` for the
            fork, applied only when ``override_model_override_set`` is
            ``True`` — then it supersedes the ``copy_model_settings`` copy
            (a value pins that model; ``None`` clears to the agent default).
        :param override_model_override_set: Whether the caller chose an
            explicit ``model_override`` (the fork dialog's model picker).
            ``False`` (default) inherits per ``copy_model_settings``.
        :param override_reasoning_effort: Explicit ``reasoning_effort`` for
            the fork, applied only when ``override_reasoning_effort_set`` is
            ``True``.
        :param override_reasoning_effort_set: Whether the caller chose an
            explicit ``reasoning_effort``. ``False`` (default) inherits per
            ``copy_model_settings``.
        :param override_terminal_launch_args: Explicit
            ``terminal_launch_args`` for the fork (e.g. the permission-mode
            selector's ``["--permission-mode", "auto"]``), applied only when
            ``override_terminal_launch_args_set`` is ``True`` — then it
            supersedes the ``copy_terminal_launch_args`` copy (``[]`` clears
            them, ``None`` also clears).
        :param override_terminal_launch_args_set: Whether the caller chose
            explicit launch args. ``False`` (default) inherits per
            ``copy_terminal_launch_args``.
        :param dropped_label_keys: Source labels to NOT copy onto the fork,
            beyond the always-dropped instance-scoped set. The fork route
            passes the permission-mode / codex-bypass label keys here when
            the dialog picks explicit launch args, so the stale copied label
            can't shadow the freshly chosen mode.
        :param extra_labels: Labels to stamp on the fork AFTER the copy /
            drop / presentation-label logic, so a deliberate opt-in wins over
            the always-drop rule. The fork route passes the DANGEROUS
            ``codex_native.bypass_sandbox`` label here when the dialog's
            approval selector explicitly re-arms bypass — the only path that
            sets it, since the source's own bypass label is always dropped.
        :param carry_history_into_native: When ``True``, stamp
            :data:`FORK_CARRY_HISTORY_LABEL_KEY` on the fork so a native
            target harness rebuilds its transcript instead of starting
            fresh. Set by the route only for native targets whose harness can
            replay fork history.
        :param resume_source_native_session: When ``True`` (default), a
            full fork of a source with a native session stamps
            :data:`FORK_SOURCE_EXTERNAL_SESSION_LABEL_KEY` so the runner
            clones the source's local native transcript. ``False`` on a
            cross-family agent switch: the source's native transcript is
            the wrong format for the target harness, so the directive is
            skipped and the runner builds the native transcript from the
            copied Omnigent items instead.
        :param presentation_labels: When not ``None``, drop the source's
            ``omnigent.ui`` / ``omnigent.wrapper`` labels from the clone
            and apply these instead, so the clone's Web UI mode matches the
            switched-to TARGET harness (native → ``{ui: terminal, wrapper:
            ...}``; SDK → ``{}``). ``None`` keeps the copied labels (same-
            agent fork).
        :param up_to_response_id: When set, copy only the items up to and
            including the last item of this response (by position), e.g.
            ``"resp_abc123"`` — a "fork from this response" truncation.
            A truncated fork skips the
            :data:`FORK_SOURCE_EXTERNAL_SESSION_LABEL_KEY` directive so a
            native target rebuilds its transcript from the truncated
            items (the carry-history fork-rebuild path) instead of
            resuming the source's full native transcript; when the
            response is the source's last one the copy is equivalent to a
            full fork, so the directive is kept. ``None`` (default)
            copies the full history.
        :param before_item_id: When set, copy only the items positioned
            before this item, e.g. ``"msg_abc123"``; the item and everything
            after it are dropped. Always a truncation, so the
            external-session directive is skipped. Mutually exclusive with
            *up_to_response_id*.
        :param copy_items: ``False`` copies no items at all, whatever the
            source holds when the fork commits. A truncation; exclusive with
            both cutoffs.
        :param continue_source: Also copy the source's workspace and branch,
            its host (in the same write that creates the fork, holding the
            host row lock; a deleted host is not copied), its routing
            switches and its workspace-file sharing, for a same-owner
            continuation of the source's work.
        :param project_id: First-class project to file the fork into
            (``metadata.project_id``), or ``None`` (default) to leave it
            unfiled. The caller resolves whether the fork keeps the
            source's project — projects are owner-private, so the route
            passes the source's id only when the forker owns it.
        :param file_id_map: Source file id → fork-owned file id for the
            session-scoped file resources the caller copies into the fork.
            Copied items referencing a mapped id are rewritten to the
            fork's copy; ``None`` or empty copies every payload verbatim.
        :param created_by: Identity of the forking user, recorded on the
            cloned session-scoped agent (when a clone is created) so its
            code can only be mutated by the owner. ``None`` in single-user
            mode, or when the fork binds an existing agent (no clone).
        :param conversation_id: Id for the fork, chosen by a caller that must
            be able to remove it even if this call is interrupted; ``None``
            generates one.
        :param side_chat_parent_id: The session whose Workspace rail lists the
            fork as a side chat, e.g. ``"conv_abc123"``; written with the fork's
            metadata. Its copied items get ids starting with the fork's first
            ``SIDE_CHAT_COPY_ID_PREFIX_LEN`` id characters, so the side chat can
            hide them.
        :returns: The newly created :class:`Conversation`.
        :raises LookupError: If no conversation with
            *source_conversation_id* exists.
        :raises ValueError: If *up_to_response_id* is set but no item in
            the source conversation has that ``response_id``, if
            *before_item_id* names no source item, or if both are set.
        """
        return self._fork_conversation_with_id(
            conversation_id or generate_conversation_id(),
            source_conversation_id,
            title=title,
            agent_id=agent_id,
            cloned_agent_name=cloned_agent_name,
            cloned_agent_bundle_location=cloned_agent_bundle_location,
            cloned_agent_description=cloned_agent_description,
            copy_model_settings=copy_model_settings,
            copy_terminal_launch_args=copy_terminal_launch_args,
            copy_inference_snapshot=copy_inference_snapshot,
            override_model_override=override_model_override,
            override_model_override_set=override_model_override_set,
            override_reasoning_effort=override_reasoning_effort,
            override_reasoning_effort_set=override_reasoning_effort_set,
            override_terminal_launch_args=override_terminal_launch_args,
            override_terminal_launch_args_set=override_terminal_launch_args_set,
            dropped_label_keys=dropped_label_keys,
            extra_labels=extra_labels,
            carry_history_into_native=carry_history_into_native,
            resume_source_native_session=resume_source_native_session,
            presentation_labels=presentation_labels,
            up_to_response_id=up_to_response_id,
            before_item_id=before_item_id,
            copy_items=copy_items,
            continue_source=continue_source,
            project_id=project_id,
            file_id_map=file_id_map,
            created_by=created_by,
            side_chat_parent_id=side_chat_parent_id,
        )

    def _fork_conversation_with_id(
        self,
        conversation_id: str,
        source_conversation_id: str,
        *,
        title: str | None = None,
        agent_id: str | None = None,
        cloned_agent_name: str | None = None,
        cloned_agent_bundle_location: str | None = None,
        cloned_agent_description: str | None = None,
        copy_model_settings: bool = True,
        copy_terminal_launch_args: bool = True,
        copy_inference_snapshot: bool = True,
        override_model_override: str | None = None,
        override_model_override_set: bool = False,
        override_reasoning_effort: str | None = None,
        override_reasoning_effort_set: bool = False,
        override_terminal_launch_args: list[str] | None = None,
        override_terminal_launch_args_set: bool = False,
        dropped_label_keys: frozenset[str] = frozenset(),
        extra_labels: dict[str, str] | None = None,
        carry_history_into_native: bool = False,
        resume_source_native_session: bool = True,
        presentation_labels: dict[str, str] | None = None,
        up_to_response_id: str | None = None,
        before_item_id: str | None = None,
        copy_items: bool = True,
        continue_source: bool = False,
        project_id: str | None = None,
        file_id_map: Mapping[str, str] | None = None,
        created_by: str | None = None,
        side_chat_parent_id: str | None = None,
    ) -> Conversation:
        """Body of :meth:`fork_conversation` under a caller-supplied
        ``conversation_id``. The public method generates a fresh id; this seam
        lets a subclass inject one (MAS's WHS-homed store injects the WHS node id
        so a forked session keeps a single identity across storage backends)."""
        now = now_epoch()
        new_conv_id = conversation_id
        creating_clone = cloned_agent_bundle_location is not None
        encoded_default_kind = encode_conversation_kind("default")
        encoded_session_agent_kind = encode_agent_kind("user")

        # Fetch source metadata (workspace, external_session_id, terminal_launch_args)
        # from the Omnigent DB before opening the AP session.
        with self._session("fork_conversation") as meta_sess:
            source_meta_ref: SqlConversationMetadata | None = meta_sess.get(
                SqlConversationMetadata, (current_workspace_id(), source_conversation_id)
            )

        if copy_inference_snapshot:
            _validate_inference_snapshot(
                source_meta_ref.inference_snapshot if source_meta_ref else None
            )

        with self._conv_session("prepare_fork_conversation") as session:
            source = session.get(SqlConversation, (current_workspace_id(), source_conversation_id))
            if source is None:
                raise LookupError(f"conversation not found: {source_conversation_id!r}")
            source_overrides = _decode_session_overrides(source.session_overrides)

            fork_title = (
                title
                if title is not None
                # A legacy closed child's title carries the closed marker,
                # which would seal the fork as well.
                else (
                    f"Fork of {title_without_closed_marker(source.title)}"
                    if source.title
                    else f"Fork of {source_conversation_id[:16]}…"
                )
            )
            # Model-family-bound overrides (reasoning_effort, model_override, and
            # — same gate — harness_override) copy only when copy_model_settings.
            # The routing switches (cost_control_mode_override,
            # subagent_routing_override) are carried only onto a continuation.
            # An explicit dialog pick (override_*_set) supersedes the inherited
            # value — the fork dialog seeds the picker from the source, so an
            # untouched picker sends nothing and inheritance stands.
            fork_effort = (
                override_reasoning_effort
                if override_reasoning_effort_set
                else (source_overrides["reasoning_effort"] if copy_model_settings else None)
            )
            fork_model = (
                override_model_override
                if override_model_override_set
                else (source_overrides["model_override"] if copy_model_settings else None)
            )
            fork_overrides = _encode_session_overrides(
                {
                    "reasoning_effort": fork_effort,
                    "model_override": fork_model,
                    "harness_override": (
                        source_overrides["harness_override"] if copy_model_settings else None
                    ),
                    # A continuation is the same chat in the same workspace, shared
                    # exactly as its source, so the file-sharing opt-in carries over.
                    **(
                        {
                            key: source_overrides[key]
                            for key in (
                                "cost_control_mode_override",
                                "subagent_routing_override",
                                "share_workspace_files",
                            )
                        }
                        if continue_source
                        else {}
                    ),
                }
            )
            new_conv_values: dict[str, Any] = {
                "id": new_conv_id,
                "created_at": now,
                "updated_at": now,
                "title": fork_title or "",  # None → empty string at DB layer
                # A fork is a fresh top-level conversation, so its
                # root mirrors its own id (matches the
                # ``_new_session_conversation_row`` invariant).
                "root_conversation_id": new_conv_id,
                # An explicit agent_id (clone or existing) beats inheriting the
                # source's binding.
                "agent_id": agent_id if agent_id is not None else source.agent_id,
                "session_overrides": fork_overrides,
            }

            # Resolve the truncation cutoff: the position of the LAST item
            # of the selected response, so the fork never ends mid-turn.
            # When the selected response is also the conversation's last
            # one, the "truncation" copies everything — treat it as a full
            # fork (``truncated`` stays False) so the native fork-resume
            # directive below is preserved and the runner can still clone
            # the source's native transcript verbatim.
            truncated = False
            cutoff_position: int | None = None
            if up_to_response_id is not None:
                cutoff_position = session.execute(
                    select(func.max(SqlConversationItem.position)).where(
                        SqlConversationItem.workspace_id == current_workspace_id(),
                        SqlConversationItem.conversation_id == source_conversation_id,
                        SqlConversationItem.response_id == up_to_response_id,
                    )
                ).scalar_one()
                if cutoff_position is None:
                    raise ValueError(
                        f"response not found in conversation "
                        f"{source_conversation_id!r}: {up_to_response_id!r}"
                    )
                last_position = session.execute(
                    select(func.max(SqlConversationItem.position)).where(
                        SqlConversationItem.workspace_id == current_workspace_id(),
                        SqlConversationItem.conversation_id == source_conversation_id,
                    )
                ).scalar_one()
                truncated = cutoff_position < last_position
            if before_item_id is not None:
                if up_to_response_id is not None:
                    raise ValueError("up_to_response_id and before_item_id are mutually exclusive")
                before_position = session.execute(
                    select(SqlConversationItem.position).where(
                        SqlConversationItem.workspace_id == current_workspace_id(),
                        SqlConversationItem.conversation_id == source_conversation_id,
                        SqlConversationItem.id == before_item_id,
                    )
                ).scalar_one_or_none()
                if before_position is None:
                    raise ValueError(
                        f"item not found in conversation "
                        f"{source_conversation_id!r}: {before_item_id!r}"
                    )
                cutoff_position = before_position - 1
                truncated = True
            if not copy_items:
                if cutoff_position is not None:
                    raise ValueError("copy_items=False excludes a history cutoff")
                truncated = True

            # Copy items ordered by position so the fork preserves
            # the original chronological order.
            items_query = (
                select(SqlConversationItem)
                .where(
                    SqlConversationItem.workspace_id == current_workspace_id(),
                    SqlConversationItem.conversation_id == source_conversation_id,
                    SqlConversationItem.response_id != PENDING_INPUT_RESPONSE_ID,
                )
                .order_by(SqlConversationItem.position.asc())
            )
            if cutoff_position is not None:
                items_query = items_query.where(SqlConversationItem.position <= cutoff_position)
            source_items = session.execute(items_query).scalars().all() if copy_items else []

            # Compaction cursors refer to item IDs. Since every copied item gets
            # a fresh ID, build the complete mapping before copying any payloads
            # so compaction records can point at the fork's boundary item.
            copy_prefix = (
                new_conv_id[:SIDE_CHAT_COPY_ID_PREFIX_LEN]
                if side_chat_parent_id is not None
                else ""
            )
            copied_item_ids = {
                src_item.id: copy_prefix
                + generate_item_id(decode_item_type(src_item.type))[len(copy_prefix) :]
                for src_item in source_items
            }

            # A fork binds its own workspace. Keep the source diagnosis as a
            # historical notice, preserving item order and compaction cursors.
            error_positions = [
                pos
                for pos, item in enumerate(source_items)
                if decode_item_type(item.type) == "error"
            ]
            remapped_error_data: dict[int, str] = {}
            remapped_error_search_text: dict[int, str | None] = {}
            if error_positions:
                decoded_errors = self._decode_item_data_batch(
                    [source_items[pos].data for pos in error_positions]
                )
                changed_positions: list[int] = []
                changed_errors: list[str] = []
                for pos, payload in zip(error_positions, decoded_errors, strict=True):
                    error_data = json.loads(payload)
                    if error_data.get("code") != ErrorCode.WORKSPACE_MISSING:
                        continue
                    error_data.update(
                        code="source_workspace_missing",
                        level="info",
                        title="The original session’s workspace was unavailable.",
                        cause=None,
                        remediation=None,
                    )
                    changed_positions.append(pos)
                    changed_errors.append(json.dumps(error_data))
                    remapped_error_search_text[pos] = self._item_search_text(
                        NewConversationItem(
                            type="error",
                            response_id=source_items[pos].response_id,
                            data=parse_item_data("error", error_data),
                        )
                    )
                if changed_errors:
                    remapped_error_data = dict(
                        zip(
                            changed_positions,
                            self._encode_item_data_batch(changed_errors),
                            strict=True,
                        )
                    )
            # Payload rewrites use batch codecs before the insert transaction;
            # a CockroachDB retry repeats SQL only. Unchanged payloads reuse
            # their stored encoding, avoiding per-item codec round-trips.
            compaction_positions = [
                pos
                for pos, src_item in enumerate(source_items)
                if decode_item_type(src_item.type) == "compaction"
            ]
            remapped_compaction_data: dict[int, str] = {}
            if compaction_positions:
                decoded_compactions = self._decode_item_data_batch(
                    [source_items[pos].data for pos in compaction_positions]
                )
                remapped: list[str] = []
                for decoded_data in decoded_compactions:
                    compaction_data = json.loads(decoded_data)
                    boundary_id = compaction_data.get("last_item_id")
                    mapped_boundary_id = copied_item_ids.get(boundary_id)
                    if mapped_boundary_id is not None:
                        compaction_data["last_item_id"] = mapped_boundary_id
                    # Replay snapshots own attachment references just like message rows.
                    if file_id_map:
                        for message in compaction_data.get("compacted_messages") or []:
                            if isinstance(message, dict):
                                _remap_item_file_references(message, file_id_map, new_conv_id)
                    remapped.append(json.dumps(compaction_data))
                remapped_compaction_data = dict(
                    zip(
                        compaction_positions,
                        self._encode_item_data_batch(remapped),
                        strict=True,
                    )
                )

            # Copied items reference session-scoped files by file_id
            # (message attachment blocks, file resource events) that the
            # fork does not own. When the caller copied those files into
            # the fork, rewrite the references to the fork's own copies.
            remapped_file_data: dict[int, str] = {}
            if file_id_map:
                file_ref_positions = [
                    pos
                    for pos, src_item in enumerate(source_items)
                    if decode_item_type(src_item.type) in ("message", "resource_event")
                ]
                if file_ref_positions:
                    decoded_payloads = self._decode_item_data_batch(
                        [source_items[pos].data for pos in file_ref_positions]
                    )
                    changed_positions: list[int] = []
                    changed_payloads: list[str] = []
                    for ref_pos, decoded_payload in zip(
                        file_ref_positions, decoded_payloads, strict=True
                    ):
                        item_data = json.loads(decoded_payload)
                        if _remap_item_file_references(item_data, file_id_map, new_conv_id):
                            changed_positions.append(ref_pos)
                            changed_payloads.append(json.dumps(item_data))
                    if changed_payloads:
                        remapped_file_data = dict(
                            zip(
                                changed_positions,
                                self._encode_item_data_batch(changed_payloads),
                                strict=True,
                            )
                        )

            prepared_item_rows: list[dict[str, Any]] = []
            fts_rows: list[tuple[str, str, str]] = []
            for pos, src_item in enumerate(source_items):
                # Rewrite referenced IDs and historical workspace notices;
                # other payloads are copied verbatim.
                new_item_id = copied_item_ids[src_item.id]
                search_text = remapped_error_search_text.get(pos, src_item.search_text)
                # Forked items keep the source item's original timestamp
                # (#6924); only the conversation row itself is stamped `now`.
                prepared_item_rows.append(
                    {
                        "id": new_item_id,
                        # Complete primary keys let MySQL batch ORM inserts without RETURNING.
                        "workspace_id": src_item.workspace_id,
                        "conversation_id": new_conv_id,
                        "response_id": src_item.response_id,
                        "created_at": src_item.created_at,
                        "status": src_item.status,
                        "position": pos,
                        "type": src_item.type,
                        "data": remapped_compaction_data.get(
                            pos,
                            remapped_file_data.get(
                                pos, remapped_error_data.get(pos, src_item.data)
                            ),
                        ),
                        "search_text": search_text,
                        "created_by": src_item.created_by,
                    }
                )
                fts_rows.append((new_item_id, new_conv_id, search_text or ""))

            # The clone copied len(source_items) items at dense positions
            # 0..N-1, so its position allocator starts at N. Seed it from the
            # snapshot (not the source row's counter) so the fork is correct
            # even when the source predates the counter.
            new_conv_values["next_position"] = len(source_items)

            # Cloned agent: the row itself is written to the Omnigent DB after
            # the AP session commits (see the block below the with-statement);
            # the fork's binding already lives on new_conv.agent_id.
            if creating_clone:
                assert (
                    agent_id is not None
                    and cloned_agent_name is not None
                    and cloned_agent_bundle_location is not None
                )

            # Copy labels from the source conversation, minus the
            # instance-scoped ones (native bridge ids, context metrics)
            # — those belong to the source's running instance and would
            # mis-route or mis-display on the clone
            # (see _INSTANCE_SCOPED_LABEL_KEYS). When the source had a
            # working directory, also stamp the fork-source label: the
            # clone is unbound (workspace/host not copied) and must rebind
            # a directory before it can run, so the online-dot reports it
            # offline and the UI opens the directory picker on the first
            # message instead of dropping it. A runner-bound native source
            # with no workspace gets the same recovery treatment because
            # that combination reflects lost metadata, not a chat-only
            # session. Other workspace-less sources resume in-process like
            # a brand-new chat session.
            # Per-user pin keys (``omnigent.pinned.<user>``) and per-repo sandbox
            # labels (``omnigent.sandbox.repo.<index>``) are dynamic-suffix, so
            # they're never in the exact-match drop sets — drop them by prefix
            # instead. A fork is a NEW conversation; inheriting the source's pins
            # would show the clone as pinned for the forker AND carry every other
            # user's pin key along as dead data, and inheriting the repo labels
            # would re-clone the source's repos even into a fork asked for empty.
            source_labels = _fetch_labels(session, source_conversation_id)
            source_workspace_missing = (
                source_labels.get("omnigent.last_task_error_code") == ErrorCode.WORKSPACE_MISSING
            )
            fork_labels = {
                key: value
                for key, value in source_labels.items()
                if not key.startswith(PROFILE_LABEL_PREFIX)
                if key
                not in (
                    _INSTANCE_SCOPED_LABEL_KEYS
                    | _FORK_ONLY_DROPPED_LABEL_KEYS
                    | dropped_label_keys
                )
                and not key.startswith(f"{PINNED_LABEL_KEY}.")
                and not key.startswith(FAMILY_PIN_LABEL_PREFIX)
                and not key.startswith(f"{_SANDBOX_REPO_LABEL_KEY}.")
                and not (source_workspace_missing and key.startswith("omnigent.last_task_error_"))
            }
            source_workspace = source_meta_ref.workspace if source_meta_ref else None
            source_ext_session = source_meta_ref.external_session_id if source_meta_ref else None
            # ``terminal_launch_args`` are CLI-specific launch flags. A fork
            # that switches CLI family (e.g. claude-code → pi) must NOT inherit
            # them: the source's flags are meaningless or rejected by the new
            # CLI — Claude Code's ``--permission-mode auto`` makes ``pi`` exit 1
            # at launch (unknown option), which surfaces as
            # ``required_terminal_exited``. Drop them on a switching fork.
            # An explicit dialog pick (the permission-/approval-mode selector)
            # supersedes the inherited launch args; an untouched picker sends
            # nothing, so the same-agent copy / switch-drop rule stands. The
            # metadata column stores the JSON-encoded string, so the copy path
            # reuses the source's already-encoded value while an override list
            # is encoded here (matching create_conversation).
            source_terminal_args = (
                (
                    json.dumps(override_terminal_launch_args)
                    if override_terminal_launch_args is not None
                    else None
                )
                if override_terminal_launch_args_set
                else (
                    source_meta_ref.terminal_launch_args
                    if source_meta_ref and copy_terminal_launch_args
                    else None
                )
            )
            source_has_bound_native_runner = bool(
                source_meta_ref
                and source_meta_ref.runner_id
                and native_coding_agent_for_wrapper_label(source_labels.get(WRAPPER_LABEL_KEY))
                is not None
            )
            if source_workspace is not None or source_has_bound_native_runner:
                fork_labels[FORK_SOURCE_LABEL_KEY] = source_conversation_id
            # Carry the source's native session id as a one-shot fork
            # directive so a native harness can resume + branch the source's
            # local transcript into the clone (see
            # FORK_SOURCE_EXTERNAL_SESSION_LABEL_KEY). external_session_id
            # itself stays NULL — the clone isn't that session yet. A
            # TRUNCATED fork must not resume the source's full transcript,
            # and a CROSS-FAMILY fork can't (wrong transcript format —
            # ``resume_source_native_session=False``); in both cases the
            # directive is skipped so the runner's carry-history
            # fork-rebuild path synthesizes the native transcript from the
            # copied items instead.
            if source_ext_session and not truncated and resume_source_native_session:
                fork_labels[FORK_SOURCE_EXTERNAL_SESSION_LABEL_KEY] = source_ext_session
            # When the fork binds a native target, mark it so the runner
            # rebuilds the native transcript (clone the source's native
            # transcript when same-family, else build from the copied
            # Omnigent items) rather than launching fresh (see
            # FORK_CARRY_HISTORY_LABEL_KEY).
            if carry_history_into_native:
                fork_labels[FORK_CARRY_HISTORY_LABEL_KEY] = "1"
            # On an agent switch, the harness-presentation labels
            # (omnigent.ui / omnigent.wrapper) must reflect the TARGET
            # harness, not the source's: copying the source's would leave an
            # SDK clone of a claude-native session wrongly in terminal-first
            # mode (a stale interactive terminal + the source's transcript).
            # Drop the source's and apply the route-computed target labels.
            if presentation_labels is not None:
                for _pkey in (UI_MODE_LABEL_KEY, WRAPPER_LABEL_KEY):
                    fork_labels.pop(_pkey, None)
                fork_labels.update(presentation_labels)
            # Caller-supplied labels stamped LAST so a deliberate opt-in beats
            # both the copy and the always-drop rules — e.g. the fork dialog
            # re-arming the DANGEROUS codex bypass. The source's own bypass
            # label was already dropped (it's instance-scoped), so this is the
            # only path that sets it, and only from an explicit request field.
            if extra_labels:
                fork_labels.update(extra_labels)

        def insert_ap(session: Session) -> SqlConversation:
            if (
                session.get(
                    SqlConversation,
                    (current_workspace_id(), source_conversation_id),
                )
                is None
            ):
                raise LookupError(f"conversation not found: {source_conversation_id!r}")
            new_conv = SqlConversation(**new_conv_values)
            session.add(new_conv)
            for item_values in prepared_item_rows:
                session.add(SqlConversationItem(**item_values))
            insert_fts_bulk(session, fts_rows)
            if fork_labels:
                _upsert_labels(session, new_conv_id, fork_labels, now)
            return new_conv

        new_conv = run_write_transaction(
            self._conv_session_immediate,
            "insert_fork_conversation",
            insert_ap,
        )

        # Write fork metadata (and cloned agent if any) to the Omnigent DB.
        def insert_metadata(
            meta_sess: Session,
        ) -> SqlConversationMetadata:
            fork_meta = SqlConversationMetadata(
                id=new_conv_id,
                kind=encoded_default_kind,
                terminal_launch_args=source_terminal_args,
                inference_snapshot=(
                    source_meta_ref.inference_snapshot
                    if source_meta_ref and copy_inference_snapshot
                    else None
                ),
                project_id=project_id,
                side_chat_parent_id=side_chat_parent_id,
            )
            if continue_source:
                current = meta_sess.get(
                    SqlConversationMetadata, (current_workspace_id(), source_conversation_id)
                )
                if current is not None:
                    fork_meta.workspace = current.workspace
                    fork_meta.git_branch = current.git_branch
                    # Born on the source's host under the host row lock that
                    # host deletion takes, so a teardown either sees this
                    # reference or already removed the host (left unplaced).
                    host = (
                        meta_sess.get(
                            SqlHost,
                            (current_workspace_id(), current.host_id),
                            with_for_update=True,
                        )
                        if current.host_id and current.workspace
                        else None
                    )
                    if host is not None and host.deleted_at is None:
                        fork_meta.host_id = current.host_id
            meta_sess.add(fork_meta)
            if creating_clone and agent_id is not None:
                assert cloned_agent_name is not None and cloned_agent_bundle_location is not None
                meta_sess.add(
                    SqlAgent(
                        id=agent_id,
                        created_at=now,
                        name=cloned_agent_name,
                        bundle_location=cloned_agent_bundle_location,
                        version=1,
                        kind=encoded_session_agent_kind,
                        description=cloned_agent_description,
                        created_by=created_by,
                    )
                )
            return fork_meta

        fork_meta = run_write_transaction(
            self._session_immediate,
            "insert_fork_metadata",
            insert_metadata,
        )

        return _to_conversation(new_conv, fork_meta, fork_labels)

    def list_session_roots_for_agent(self, agent_id: str, limit: int) -> list[str]:
        """
        Up to *limit* distinct roots of sessions using *agent_id* (see the protocol docstring).

        Pages ``ix_conversations_agent_id`` in id order and dedupes as it goes, so
        one tree's children never crowd out other roots.
        """
        # ponytail: reads at most 1,000 rows, so an agent used by more sessions can
        # hide later roots; an index on (agent_id, root_conversation_id) lifts that.
        page_size, max_pages = 200, 5
        roots: dict[str, None] = {}
        after: str | None = None
        with self._conv_session("list_session_roots_for_agent") as session:
            for _ in range(max_pages):
                stmt = select(SqlConversation.id, SqlConversation.root_conversation_id).where(
                    SqlConversation.workspace_id == current_workspace_id(),
                    SqlConversation.agent_id == agent_id,
                )
                if after is not None:
                    stmt = stmt.where(SqlConversation.id > after)
                rows = session.execute(stmt.order_by(SqlConversation.id).limit(page_size)).all()
                roots.update(
                    dict.fromkeys(
                        row.root_conversation_id for row in rows if row.root_conversation_id
                    )
                )
                if len(rows) < page_size or len(roots) >= limit:
                    break
                after = rows[-1].id
        return list(roots)[:limit]

    def count_sessions_for_agent(self, agent_id: str, cap: int) -> int:
        """Unordered ``LIMIT`` over ``ix_conversations_agent_id``; reads at most *cap* rows."""
        with self._conv_session("count_sessions_for_agent") as session:
            rows = (
                select(SqlConversation.id)
                .where(
                    SqlConversation.workspace_id == current_workspace_id(),
                    SqlConversation.agent_id == agent_id,
                )
                .limit(cap)
                .subquery()
            )
            return session.execute(select(func.count()).select_from(rows)).scalar_one()

    def has_other_live_session_in_workspace(
        self,
        *,
        host_id: str,
        workspace: str,
        exclude_conversation_id: str,
        include_subdirectories: bool = False,
        include_archived: bool = False,
    ) -> bool:
        """
        Does another conversation use this workspace (active only unless ``include_archived``)?
        See the protocol docstring for the semantics.

        Two queries, not one: ``host_id`` / ``workspace`` live on the metadata
        table (Omnigent DB) while ``archived`` lives on ``conversations`` (AP
        DB, which may be a separate engine), so they cannot be joined. They
        are ordered so the overwhelmingly common answer — nothing else is in
        the directory — costs a single metadata query and returns before the AP
        DB is touched at all.
        """
        workspace_column: ColumnElement[str | None] = SqlConversationMetadata.workspace.expression
        workspace_match: ColumnElement[bool] = workspace_column == workspace
        windows_workspace = include_subdirectories and PureWindowsPath(workspace).is_absolute()
        if include_subdirectories:
            if windows_workspace:
                workspace = workspace.replace("\\", "/").lower()
            prefix = workspace.rstrip("/") + "/"
            if windows_workspace:
                # SQL lower() is not consistently Unicode-aware across databases.
                workspace_match = workspace_column.is_not(None)
            else:
                workspace_match = or_(
                    workspace_column == workspace,
                    # SQLite LIKE ignores ASCII case even for case-sensitive POSIX paths.
                    func.substr(workspace_column, 1, len(prefix)) == prefix,
                )
        with self._session("check_workspace_used_by_other_session") as meta_sess:
            candidates = list(
                meta_sess.execute(
                    select(SqlConversationMetadata.id, workspace_column)
                    .where(
                        SqlConversationMetadata.workspace_id == current_workspace_id(),
                        SqlConversationMetadata.host_id == host_id,
                        workspace_match,
                        SqlConversationMetadata.id != exclude_conversation_id,
                    )
                    .limit(_WORKSPACE_SHARER_SCAN_LIMIT)
                )
            )
        if not candidates:
            return False
        if len(candidates) >= _WORKSPACE_SHARER_SCAN_LIMIT:
            # The candidate bound was reached. "In use" is the safe
            # answer: a wrong "free" deletes a directory out from under a
            # running session, while a wrong "in use" only leaves it behind.
            return True
        if windows_workspace:
            candidate_ids = []
            prefix = workspace.rstrip("/") + "/"
            for candidate_id, candidate_workspace in candidates:
                normalized = (candidate_workspace or "").replace("\\", "/").lower()
                if normalized == workspace or normalized.startswith(prefix):
                    candidate_ids.append(candidate_id)
        else:
            candidate_ids = [candidate_id for candidate_id, _ in candidates]
        if not candidate_ids:
            return False
        if include_archived:
            return True
        with self._conv_session("check_workspace_sharers_are_archived") as conv_sess:
            return (
                conv_sess.scalar(
                    select(SqlConversation.id)
                    .where(
                        SqlConversation.workspace_id == current_workspace_id(),
                        SqlConversation.id.in_(candidate_ids),
                        SqlConversation.archived.is_(False),
                    )
                    .limit(1)
                )
                is not None
            )

    async def delete_conversation(
        self, conversation_id: str, *, preserve_host_binding: str | None = None
    ) -> bool:
        """
        Delete a conversation and all of its descendants, cleaning up
        every related row explicitly (no DB-level CASCADE).

        Collects the full subtree of conversation IDs (the target plus
        all direct/indirect children), then deletes their items, labels,
        comments, policies, and session-permission rows before deleting
        the conversation rows themselves (children before parent).

        :param conversation_id: Unique conversation identifier,
            e.g. ``"conv_abc123"``.
        :param preserve_host_binding: Keep the root's metadata reservation for
            same-host replacement. Creation consumes it under the host lock.
        :returns: ``True`` if the conversation existed,
            ``False`` otherwise.
        """
        # AP rows are deleted first so the conversation is immediately unreachable;
        # Omnigent-side rows (metadata/comments/policies/permissions) are cleaned up
        # second. A failure of the second transaction leaves orphaned Omnigent rows
        # for a conversation that no longer exists — an acceptable best-effort tradeoff.
        # Agent rows are never deleted here: agents outlive the sessions using them
        # and only an explicit agent removal deletes one.

        from omnigent.server.scheduled.schedule import continued_sandbox_host_id

        def delete_ap(ap_sess: Session) -> tuple[list[str], dict[str, str]] | None:
            row = ap_sess.get(SqlConversation, (current_workspace_id(), conversation_id))
            if not row:
                return None
            cte = (
                select(SqlConversation.id)
                .where(
                    SqlConversation.workspace_id == current_workspace_id(),
                    SqlConversation.id == conversation_id,
                )
                .cte(name="subtree", recursive=True)
            )
            cte = cte.union_all(
                select(SqlConversation.id).where(
                    SqlConversation.workspace_id == current_workspace_id(),
                    SqlConversation.parent_conversation_id == cte.c.id,
                )
            )
            # Keep origin capture in the same snapshot as the existing subtree deletion.
            entries = ap_sess.execute(
                select(cte.c.id, SqlConversationLabel.value).outerjoin(
                    SqlConversationLabel,
                    and_(
                        SqlConversationLabel.workspace_id == current_workspace_id(),
                        SqlConversationLabel.conversation_id == cte.c.id,
                        SqlConversationLabel.key == SCHEDULED_TASK_ORIGIN_LABEL_KEY,
                    ),
                )
            ).all()
            subtree_ids = [entry[0] for entry in entries]
            retained_tasks = {
                continued_sandbox_host_id(task_id, current_workspace_id()): task_id
                for _, task_id in entries
                if task_id is not None
            }
            delete_fts_by_conversation_ids(ap_sess, list(subtree_ids))
            ap_sess.execute(
                delete(SqlConversationItem).where(
                    SqlConversationItem.workspace_id == current_workspace_id(),
                    SqlConversationItem.conversation_id.in_(subtree_ids),
                )
            )
            ap_sess.execute(
                delete(SqlConversationLabel).where(
                    SqlConversationLabel.workspace_id == current_workspace_id(),
                    SqlConversationLabel.conversation_id.in_(subtree_ids),
                )
            )
            ap_sess.execute(
                delete(SqlConversation).where(
                    SqlConversation.workspace_id == current_workspace_id(),
                    SqlConversation.id.in_(subtree_ids),
                    SqlConversation.id != conversation_id,
                )
            )
            ap_sess.delete(row)
            return subtree_ids, retained_tasks

        ap_result = run_write_transaction(
            self._conv_session_immediate,
            "delete_conversation_rows",
            delete_ap,
        )
        if ap_result is None:
            return False
        subtree_ids, retained_tasks = ap_result

        def delete_metadata(session: Session, batch_ids: tuple[str, ...]) -> None:
            host_ids = session.scalars(
                select(SqlConversationMetadata.host_id)
                .where(
                    SqlConversationMetadata.workspace_id == current_workspace_id(),
                    SqlConversationMetadata.id.in_(batch_ids),
                    SqlConversationMetadata.host_id.is_not(None),
                )
                .distinct()
            ).all()
            hosts = session.scalars(
                select(SqlHost)
                .where(
                    SqlHost.workspace_id == current_workspace_id(),
                    SqlHost.host_id.in_(host_ids),
                )
                .order_by(SqlHost.host_id)
                .with_for_update()
            ).all()
            session.execute(
                delete(SqlComment).where(
                    SqlComment.workspace_id == current_workspace_id(),
                    SqlComment.conversation_id.in_(batch_ids),
                )
            )
            session.execute(
                delete(SqlPolicy).where(
                    SqlPolicy.workspace_id == current_workspace_id(),
                    SqlPolicy.session_id.in_(batch_ids),
                )
            )
            session.execute(
                delete(SqlSessionPermission).where(
                    SqlSessionPermission.workspace_id == current_workspace_id(),
                    SqlSessionPermission.conversation_id.in_(batch_ids),
                )
            )
            metadata_delete = delete(SqlConversationMetadata).where(
                SqlConversationMetadata.workspace_id == current_workspace_id(),
                SqlConversationMetadata.id.in_(batch_ids),
            )
            if preserve_host_binding is not None:
                metadata_delete = metadata_delete.where(
                    or_(
                        SqlConversationMetadata.id != conversation_id,
                        SqlConversationMetadata.host_id.is_(None),
                        SqlConversationMetadata.host_id != preserve_host_binding,
                    )
                )
            session.execute(metadata_delete)

            for host in hosts:
                task_id = retained_tasks.get(host.host_id)
                if task_id is not None:
                    key = (
                        current_workspace_id(),
                        "__host_lifecycle__",
                        "retained_sandbox:" + host.host_id,
                    )
                    marker = session.get(SqlPreference, key, with_for_update=True)
                    if marker is None:
                        session.add(
                            SqlPreference(
                                workspace_id=key[0],
                                user_id=key[1],
                                key=key[2],
                                value=task_id,
                            )
                        )
                    else:
                        marker.value = task_id
            session.flush()
            for host in hosts:
                delete_unused_host_in_session(session, host)

        for batch_ids in batched(subtree_ids, _DELETE_METADATA_BATCH_SIZE):
            run_write_transaction(
                self._session_immediate,
                "delete_conversation_metadata",
                lambda session, batch=batch_ids: delete_metadata(session, batch),
            )

        return True
