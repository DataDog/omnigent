"""Server-side validation, persistence, and projection for ACP session settings.

Validates ``acp_extensions`` and ``acp_config_options`` on ``POST /v1/sessions``,
persists them under a private ``session_state`` key invisible to policy
callables, translates them into private runner-body keys, and filters
``acp_session_observation.extensions`` against the session's opted namespaces.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import itertools
import logging
import re
import threading
import time
import uuid
import weakref
from collections import deque
from collections.abc import Awaitable, Callable, Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from cachetools import LRUCache

from omnigent.acp_extensions import (
    advertised_option_values,
    allow_report_ctx,
    clear_opted_settlement_token,
    find_config_option,
    host_allows,
    host_report,
    log_report_ctx_403,
    namespace_of_key,
    parse_acp_extensions,
    read_opted_settlement_token,
    relay_enabled_by_env,
    stamp_opted_settlement_token,
    to_grants,
)
from omnigent.db.workspace_cache import WorkspaceScopedCache
from omnigent.errors import ErrorCategory, ErrorCode, ErrorImpact, OmnigentError
from omnigent.runtime import pending_elicitations
from omnigent.server.acp_extension_metrics import record_negotiation_outcome

_logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from omnigent.stores.conversation_store import ConversationStore
    from omnigent.stores.host_store import Host, HostStore

# Reserved private key inside ``conversations.session_state`` JSON. Stripped
# before public Conversation reads so policy callables never observe it.
ACP_SESSION_SETTINGS_KEY = "_omnigent_acp_session_settings_v1"

# Private runner-body keys stripped from client input and populated by the server.
RUNNER_ACP_EXTENSIONS_KEY = "_omnigent_acp_extensions"
RUNNER_ACP_INITIAL_CONFIG_OPTIONS_KEY = "_omnigent_acp_initial_config_options"
RUNNER_ACP_RESUME_SESSION_ID_KEY = "_omnigent_acp_resume_session_id"
_PRIVATE_ACP_KEY_PREFIX = "_omnigent_acp_"

CONFIG_OPTION_KEY_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}\Z")
MAX_CONFIG_OPTIONS = 16
MAX_CONFIG_VALUE_LEN = 256
RESERVED_CONFIG_OPTION_KEYS = frozenset({"model"})


@dataclass(frozen=True)
class AcpSessionSettings:
    """Validated per-session ACP extension opt-in and desired config options."""

    extensions: tuple[str, ...] = ()
    config_desired: dict[str, str] | None = None

    @property
    def is_opted(self) -> bool:
        """Return whether this session opted into at least one ACP extension."""
        return bool(self.extensions)

    @property
    def is_observed(self) -> bool:
        """Return whether this session is ACP-observed (extensions or config options)."""
        return bool(self.extensions) or self.config_desired is not None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the private ``session_state`` storage format."""
        out: dict[str, Any] = {"extensions": list(self.extensions)}
        if self.config_desired is not None:
            out["config_desired"] = dict(self.config_desired)
        return out

    @classmethod
    def from_dict(cls, raw: object) -> AcpSessionSettings | None:
        """Deserialize from private storage; returns ``None`` if absent or invalid."""
        if not isinstance(raw, Mapping):
            return None
        raw_ext = raw.get("extensions")
        try:
            extensions = parse_acp_extensions(raw_ext) if raw_ext is not None else ()
        except ValueError:
            extensions = ()
        raw_cfg = raw.get("config_desired")
        config_desired: dict[str, str] | None = None
        if isinstance(raw_cfg, Mapping) and all(
            isinstance(k, str) and isinstance(v, str) for k, v in raw_cfg.items()
        ):
            config_desired = {str(k): str(v) for k, v in raw_cfg.items()}
        if not extensions and config_desired is None:
            return None
        return cls(extensions=extensions, config_desired=config_desired)


def agent_object_acp_extensions(
    harness: str | None, *, is_builtin: bool = True
) -> list[str] | None:
    """Return local-dev ``AgentObject.acp_extensions`` for seeded ``acp:<slug>`` agents."""
    if not is_builtin or not isinstance(harness, str) or not harness.startswith("acp:"):
        return None
    slug = harness[4:]
    if not slug:
        return None
    from omnigent.onboarding.acp_auth import resolve_acp_agent

    try:
        entry = resolve_acp_agent(slug)
    except Exception:  # noqa: BLE001
        return None
    if entry is None or not entry.acp_extensions:
        return None
    return list(entry.acp_extensions)


def validate_config_option_entry(config_id: object, value: object) -> tuple[str, str]:
    """Validate one ACP config option key/value pair (including reserved ``model``)."""
    if not isinstance(config_id, str) or not CONFIG_OPTION_KEY_RE.fullmatch(config_id):
        raise OmnigentError(
            f"Invalid acp_config_options key: {config_id!r}",
            code=ErrorCode.ACP_CONFIG_OPTIONS_INVALID,
        )
    if config_id in RESERVED_CONFIG_OPTION_KEYS:
        raise OmnigentError(
            f"acp_config_options key {config_id!r} is reserved; use model_override instead",
            code=ErrorCode.ACP_CONFIG_OPTIONS_INVALID,
        )
    if not isinstance(value, str) or not (1 <= len(value) <= MAX_CONFIG_VALUE_LEN):
        raise OmnigentError(
            f"acp_config_options[{config_id!r}] must be 1..{MAX_CONFIG_VALUE_LEN} chars",
            code=ErrorCode.ACP_CONFIG_OPTIONS_INVALID,
        )
    return config_id, value


def validate_config_option_known(observation: object, config_id: str, value: str) -> None:
    """Reject unknown option id or value with 422 once ``config_options`` is observed."""
    if not isinstance(observation, Mapping):
        return
    raw_options = observation.get("config_options")
    if not isinstance(raw_options, list):
        return
    option = find_config_option(raw_options, config_id)
    if option is None:
        raise OmnigentError(
            f"Unknown ACP config option: {config_id!r}",
            code=ErrorCode.ACP_CONFIG_OPTION_UNKNOWN,
        )
    allowed = advertised_option_values(option)
    if allowed is not None and value not in allowed:
        raise OmnigentError(
            f"Unknown value {value!r} for ACP config option {config_id!r}",
            code=ErrorCode.ACP_CONFIG_OPTION_UNKNOWN,
        )


def _validate_config_options(raw: object) -> dict[str, str]:
    """Validate ``acp_config_options`` bounds, key grammar, value length, and ``model`` lock."""
    if not isinstance(raw, Mapping):
        raise OmnigentError(
            "acp_config_options must be an object mapping option keys to string values",
            code=ErrorCode.ACP_CONFIG_OPTIONS_INVALID,
        )
    if len(raw) > MAX_CONFIG_OPTIONS:
        raise OmnigentError(
            f"acp_config_options exceeds maximum of {MAX_CONFIG_OPTIONS} entries",
            code=ErrorCode.ACP_CONFIG_OPTIONS_INVALID,
        )
    validated: dict[str, str] = {}
    for key, value in raw.items():
        valid_key, valid_value = validate_config_option_entry(key, value)
        validated[valid_key] = valid_value
    return validated


def _local_config_report_for_harness(harness: str) -> dict[str, list[str]] | None:
    """Fallback host report built from server-local config for caller-managed local dev."""
    if not harness.startswith("acp:"):
        return None
    slug = harness[4:]
    if not slug:
        return None
    from omnigent.onboarding.acp_auth import resolve_acp_agent

    try:
        entry = resolve_acp_agent(slug)
    except Exception:  # noqa: BLE001
        return None
    if entry is None:
        return None
    return host_report([entry])


def validate_create(
    *,
    acp_extensions: list[str] | None,
    acp_config_options: dict[str, str] | None,
    agent_harness: str | None,
    launch_host: Host | None,
    host_id: str | None = None,
    host_type: str = "external",
    parent_session_id: str | None = None,
    is_multipart: bool = False,
) -> AcpSessionSettings | None:
    """Validate create-time ``acp_extensions`` and ``acp_config_options``."""
    if acp_extensions is None and acp_config_options is None:
        return None

    parsed_extensions: tuple[str, ...] = ()
    if acp_extensions is not None:
        try:
            parsed_extensions = parse_acp_extensions(acp_extensions)
        except ValueError as exc:
            record_negotiation_outcome("rejected")
            raise OmnigentError(
                f"Invalid acp_extensions: {exc}",
                code=ErrorCode.ACP_EXTENSION_NOT_ALLOWED,
            ) from exc

    if parsed_extensions:
        if not relay_enabled_by_env():
            record_negotiation_outcome("rejected")
            raise OmnigentError(
                "ACP extension relay is disabled on this server",
                code=ErrorCode.ACP_EXTENSION_NOT_ALLOWED,
            )
        if is_multipart:
            record_negotiation_outcome("rejected")
            raise OmnigentError(
                "acp_extensions is accepted on JSON session creates only",
                code=ErrorCode.ACP_EXTENSION_NOT_ALLOWED,
            )
        if parent_session_id is not None:
            record_negotiation_outcome("rejected")
            raise OmnigentError(
                "acp_extensions is not allowed on child sessions",
                code=ErrorCode.ACP_EXTENSION_NOT_ALLOWED,
            )
        if host_type == "managed":
            record_negotiation_outcome("rejected")
            raise OmnigentError(
                "acp_extensions is not supported on managed-sandbox sessions",
                code=ErrorCode.ACP_EXTENSION_NOT_ALLOWED,
            )
        if not isinstance(agent_harness, str) or not agent_harness.startswith("acp:"):
            record_negotiation_outcome("rejected")
            raise OmnigentError(
                "acp_extensions requires an ACP agent harness",
                code=ErrorCode.ACP_EXTENSION_NOT_ALLOWED,
            )
        if host_id is not None or launch_host is not None:
            report = launch_host.acp_extensions if launch_host is not None else None
            if not host_allows(report, agent_harness, parsed_extensions):
                record_negotiation_outcome("rejected")
                raise OmnigentError(
                    "Requested acp_extensions are not granted on the selected host "
                    "(restart `omnigent host` after registering the agent)",
                    code=ErrorCode.ACP_EXTENSION_NOT_ALLOWED,
                )
        else:
            fallback_report = _local_config_report_for_harness(agent_harness)
            if not host_allows(fallback_report, agent_harness, parsed_extensions):
                record_negotiation_outcome("rejected")
                raise OmnigentError(
                    "Requested acp_extensions are not granted for this ACP agent",
                    code=ErrorCode.ACP_EXTENSION_NOT_ALLOWED,
                )

    validated_config: dict[str, str] | None = None
    if acp_config_options is not None:
        validated_config = _validate_config_options(acp_config_options)

    if not parsed_extensions and validated_config is None:
        return None
    return AcpSessionSettings(extensions=parsed_extensions, config_desired=validated_config)


def _resolve_raw_acp_harness(
    selected_harness: str | None,
    *,
    agent: Any = None,
    selection_spec: Any = None,
    harness_override: str | None = None,
    agent_cache: Any = None,
) -> str | None:
    """Return the un-canonicalized ``acp:<slug>`` harness when applicable."""
    if isinstance(harness_override, str) and harness_override.strip():
        raw_override = harness_override.strip()
        return raw_override if raw_override.startswith("acp:") else selected_harness
    if isinstance(selected_harness, str) and selected_harness.startswith("acp:"):
        return selected_harness
    if selected_harness is not None and selected_harness != "acp":
        return selected_harness
    if selection_spec is not None:
        raw = getattr(getattr(selection_spec, "executor", None), "harness_kind", None)
        if isinstance(raw, str) and raw.startswith("acp:"):
            return raw
    if agent is not None and agent_cache is not None:
        try:
            loaded = agent_cache.load(
                agent.id, agent.bundle_location, expand_env=agent.operator_authored
            )
            raw = getattr(getattr(loaded.spec, "executor", None), "harness_kind", None)
            if isinstance(raw, str) and raw.startswith("acp:"):
                return raw
        except (KeyError, AttributeError, ValueError, ImportError, OSError):
            pass
    return selected_harness


async def validate_session_create_acp_settings(
    body: Any,
    selected_harness: str | None,
    *,
    host_store: HostStore | None,
    is_multipart: bool = False,
    agent: Any = None,
    selection_spec: Any = None,
    harness_override: str | None = None,
    agent_cache: Any = None,
) -> AcpSessionSettings | None:
    """Resolve the launch host (when ``host_id`` is set) and run :func:`validate_create`."""
    acp_extensions = getattr(body, "acp_extensions", None)
    acp_config_options = getattr(body, "acp_config_options", None)
    if acp_extensions is None and acp_config_options is None:
        return None
    resolved_harness = await asyncio.to_thread(
        _resolve_raw_acp_harness,
        selected_harness,
        agent=agent,
        selection_spec=selection_spec,
        harness_override=harness_override,
        agent_cache=agent_cache,
    )
    host_id = getattr(body, "host_id", None)
    launch_host: Host | None = None
    if host_id is not None and host_store is not None:
        launch_host = await asyncio.to_thread(host_store.get_host, host_id)
    return validate_create(
        acp_extensions=acp_extensions,
        acp_config_options=acp_config_options,
        agent_harness=resolved_harness,
        launch_host=launch_host,
        host_id=host_id,
        host_type=getattr(body, "host_type", "external"),
        parent_session_id=getattr(body, "parent_session_id", None),
        is_multipart=is_multipart,
    )


def strip_private_acp_keys(body: dict[str, Any]) -> None:
    """Remove any client-supplied ``_omnigent_acp_*`` keys before server injection."""
    for key in [k for k in body if isinstance(k, str) and k.startswith(_PRIVATE_ACP_KEY_PREFIX)]:
        body.pop(key, None)


def runner_body_private_keys(settings: AcpSessionSettings | None) -> dict[str, Any]:
    """Return private runner-body keys for an ACP-observed/opted session."""
    if settings is None or not settings.is_observed:
        return {}
    keys: dict[str, Any] = {}
    if settings.extensions:
        keys[RUNNER_ACP_EXTENSIONS_KEY] = list(settings.extensions)
    keys[RUNNER_ACP_INITIAL_CONFIG_OPTIONS_KEY] = (
        dict(settings.config_desired) if settings.config_desired is not None else {}
    )
    return keys


async def _load_acp_session_settings(
    conversation_store: Any,
    session_id: str,
) -> dict[str, Any] | None:
    getter = getattr(conversation_store, "get_acp_session_settings", None)
    if not callable(getter):
        return None
    raw = await asyncio.to_thread(getter, session_id)
    return raw if isinstance(raw, dict) else None


async def _load_persisted_root_acp_session_id(
    conversation_store: Any,
    session_id: str,
) -> str | None:
    """Authoritatively look up the persisted root ACP ``sessionId``; fail closed on read error."""
    direct_fn = getattr(conversation_store, "get_latest_root_acp_session_id", None)
    if callable(direct_fn):
        try:
            direct = await asyncio.to_thread(direct_fn, session_id)
        except NotImplementedError:
            pass
        else:
            if direct is None:
                return None
            if isinstance(direct, str) and direct:
                return direct
            raise RuntimeError("Persisted ACP root session lookup returned an invalid session id")

    list_fn = getattr(conversation_store, "list_acp_session_associations", None)
    if not callable(list_fn):
        raise RuntimeError(
            "Conversation store cannot authoritatively verify persisted ACP sessions"
        )
    roots: list[Mapping[str, Any]] = []
    after: str | None = None
    seen_cursors: set[str] = set()
    while True:
        page = (
            await asyncio.to_thread(list_fn, session_id)
            if after is None
            else await asyncio.to_thread(list_fn, session_id, after=after)
        )
        items = getattr(page, "data", None)
        if not isinstance(items, list):
            raise RuntimeError("Persisted ACP association lookup returned malformed page data")
        for item in items:
            if (
                isinstance(item, Mapping)
                and item.get("parent_native_session_id") is None
                and isinstance(item.get("native_session_id"), str)
                and item["native_session_id"]
            ):
                roots.append(item)
        if not getattr(page, "has_more", False):
            break
        next_cursor = getattr(page, "last_id", None)
        if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
            raise RuntimeError("Persisted ACP association pagination cursor is missing or cyclic")
        seen_cursors.add(next_cursor)
        after = next_cursor
    if not roots:
        return None
    roots.sort(
        key=lambda item: (
            str(item.get("last_reported_at") or ""),
            str(item.get("state_observed_at") or ""),
            str(item.get("native_epoch") or ""),
            str(item.get("native_session_id") or ""),
        )
    )
    return str(roots[-1]["native_session_id"])


async def attach_runner_body_acp_settings(
    runner_body: dict[str, Any],
    conversation_store: ConversationStore,
    session_id: str,
) -> dict[str, str] | None:
    """Strip client-supplied private ACP keys, attach persisted settings, return header if set."""
    from omnigent.acp_extensions import ACP_SESSION_SETTINGS_HEADER

    strip_private_acp_keys(runner_body)
    raw = await _load_acp_session_settings(conversation_store, session_id)
    settings = AcpSessionSettings.from_dict(raw)
    private_keys = runner_body_private_keys(settings)
    if not private_keys:
        return None
    if settings is not None and settings.is_opted:
        getter = getattr(conversation_store, "get_conversation", None)
        if callable(getter):
            conv = await asyncio.to_thread(getter, session_id)
            if conv is not None:
                with _opted_tunnel_lock:
                    _opted_session_runners[session_id] = getattr(conv, "runner_id", None)
        resume_sid = await _load_persisted_root_acp_session_id(conversation_store, session_id)
        if resume_sid is not None:
            private_keys[RUNNER_ACP_RESUME_SESSION_ID_KEY] = resume_sid
        session_init = runner_body.get("session_init")
        if isinstance(session_init, dict):
            # Opted ACP sessions need a bound action origin for extension relay;
            # suppress unbound history recovery so session/resume runs on the next turn.
            session_init["suppress_recovery_turn"] = True
    runner_body.update(private_keys)
    return {ACP_SESSION_SETTINGS_HEADER: "1"}


def filter_observation_extensions(
    observation: dict[str, Any] | None,
    settings: AcpSessionSettings | None,
) -> dict[str, Any] | None:
    """Filter ``observation["extensions"]`` to opted namespaces and merge desired config."""
    if observation is None:
        return None
    out = dict(observation)
    if "extensions" in out:
        raw_ext = out["extensions"]
        opted_namespaces = (
            tuple(g.namespace for g in to_grants(settings.extensions)) if settings else ()
        )
        if not opted_namespaces or not isinstance(raw_ext, Mapping):
            out.pop("extensions", None)
        else:
            filtered = {
                k: v
                for k, v in raw_ext.items()
                if isinstance(k, str) and namespace_of_key(k, opted_namespaces) is not None
            }
            if filtered:
                out["extensions"] = filtered
            else:
                out.pop("extensions", None)
    if settings is not None and settings.config_desired is not None:
        out["config_option_desired"] = dict(settings.config_desired)
    return out


async def validate_multipart_acp_settings(
    metadata: Any,
    spec: Any,
    request: Any,
) -> dict[str, Any] | None:
    """Validate multipart session-create ACP settings and return the stored dict."""
    settings = await validate_session_create_acp_settings(
        metadata,
        spec.executor.harness_kind,
        host_store=getattr(request.app.state, "host_store", None),
        is_multipart=True,
    )
    return settings_to_dict(settings)


async def with_runner_session_init_acp_settings(
    payload: dict[str, Any],
    conversation_store: Any,
    session_id: str,
) -> dict[str, Any]:
    """Attach persisted ACP settings to a runner session-init payload and return it."""
    await attach_runner_body_acp_settings(payload, conversation_store, session_id)
    return payload


async def post_runner_session_init(
    client: Any,
    conversation_store: Any,
    session_id: str,
    path: str,
    *,
    json: dict[str, Any],
    timeout: float = 10.0,
) -> Any:
    """Attach persisted ACP settings to *json* and POST runner session init."""
    await attach_runner_body_acp_settings(json, conversation_store, session_id)
    return await client.post(path, json=json, timeout=timeout)


validate_mp = validate_multipart_acp_settings
attach_init = attach_runner_body_acp_settings
post_init = post_runner_session_init


def raise_if_acp_field_validation_error(exc: Exception) -> None:
    """Map Pydantic errors on ACP create fields to contracted 400 error codes."""
    errors_fn = getattr(exc, "errors", None)
    if not callable(errors_fn):
        return
    errors = errors_fn(include_context=False)
    if not isinstance(errors, list):
        return
    for err in errors:
        if not isinstance(err, Mapping):
            continue
        loc = err.get("loc") or ()
        if not loc:
            continue
        field = loc[0]
        if field == "acp_extensions":
            record_negotiation_outcome("rejected")
            raise OmnigentError(
                f"Invalid acp_extensions: {err.get('msg', 'invalid value')}",
                code=ErrorCode.ACP_EXTENSION_NOT_ALLOWED,
            ) from exc
        if field == "acp_config_options":
            raise OmnigentError(
                f"Invalid acp_config_options: {err.get('msg', 'invalid value')}",
                code=ErrorCode.ACP_CONFIG_OPTIONS_INVALID,
            ) from exc


async def validate_existing_agent_acp_settings(
    body: Any,
    selected_harness: str | None,
    request: Any,
    agent: Any,
    selection_spec: Any,
    harness_override: str | None,
    agent_cache: Any,
) -> dict[str, Any] | None:
    """Validate ACP create fields for an existing-agent session and return the stored dict."""
    settings = await validate_session_create_acp_settings(
        body,
        selected_harness,
        host_store=getattr(request.app.state, "host_store", None),
        agent=agent,
        selection_spec=selection_spec,
        harness_override=harness_override,
        agent_cache=agent_cache,
    )
    return settings_to_dict(settings)


def settings_to_dict(settings: AcpSessionSettings | None) -> dict[str, Any] | None:
    """Return the persisted dict form of *settings*, or ``None``."""
    return settings.to_dict() if settings is not None else None


async def enrich_acp_observation(
    observation: dict[str, Any] | None,
    conversation_store: ConversationStore,
    conversation_id: str,
) -> dict[str, Any] | None:
    """Load persisted ACP session settings and apply observation filtering/enrichment."""
    if observation is None:
        return None
    raw = await _load_acp_session_settings(conversation_store, conversation_id)
    return filter_observation_extensions(observation, AcpSessionSettings.from_dict(raw))


def is_session_lost_response(resp: Any) -> bool:
    """Return True when *resp* is a runner 503 ``acp_extension_session_lost`` error."""
    if getattr(resp, "status_code", None) != 503:
        return False
    try:
        payload = resp.json()
    except (ValueError, TypeError, AttributeError):
        return False
    return isinstance(payload, Mapping) and payload.get("error") == "acp_extension_session_lost"


def raise_if_session_lost(resp: Any) -> None:
    """Raise fatal 503 ``OmnigentError`` when runner session init reports session lost."""
    if not is_session_lost_response(resp):
        return
    payload = resp.json()
    detail = payload.get("detail") if isinstance(payload, Mapping) else None
    message = (
        detail
        if isinstance(detail, str) and detail.strip()
        else "Opted ACP session could not be resumed."
    )
    raise OmnigentError(
        message,
        code=ErrorCode.ACP_EXTENSION_SESSION_LOST,
        category=ErrorCategory.RUNNER,
        impact=ErrorImpact.BLOCKING,
    )


def raise_if_elicitation_already_resolved(resp: Any) -> None:
    """Map a harness/runner 409 ``elicitation_already_resolved`` response to ``OmnigentError``."""
    if getattr(resp, "status_code", None) != 409:
        return
    try:
        payload = resp.json()
    except (ValueError, TypeError, AttributeError):
        return
    error = payload.get("error") if isinstance(payload, Mapping) else None
    if isinstance(error, Mapping) and error.get("code") == ErrorCode.ELICITATION_ALREADY_RESOLVED:
        message = error.get("message")
        raise OmnigentError(
            message if isinstance(message, str) and message else "Elicitation already resolved.",
            code=ErrorCode.ELICITATION_ALREADY_RESOLVED,
        )


ACP_ELICITATION_RELAYED_HEADER = "x-omnigent-acp-elicitation-relayed"
AcpForwardOutcome = Literal["relayed", "not_relayed", "unknown"]


@dataclass(eq=False)
class _AcpForwardAttempt:
    action: str | None
    relayed: bool = False
    settled: bool = False
    superseded: bool = False


@dataclass
class _AcpDeferredResolution:
    action: str | None
    stream_token: int


_WS_LRU_SLOT = 0
_FALLBACK_TWINS_LRU_MAXSIZE = 2048
_MAX_FALLBACK_TWINS_PER_KEY = 8
_relay_stream_token_counter = itertools.count(1)
_acp_handoff_lock = threading.Lock()
# custom-lint: disable-next=workspace-scoped-cache -- holds asyncio.Task objects to prevent GC
_background_mirror_tasks: set[asyncio.Task[None]] = set()
_live_relay_streams: WorkspaceScopedCache[str, set[int]] = WorkspaceScopedCache()
# Active forwarding attempts and deferred resolutions live in plain dicts (never LRUs)
# so churn in any workspace can never evict or supersede an in-flight handoff.
_acp_forwarding_attempts: WorkspaceScopedCache[tuple[str, str], list[_AcpForwardAttempt]] = (
    WorkspaceScopedCache()
)
_acp_deferred_resolutions: WorkspaceScopedCache[tuple[str, str], _AcpDeferredResolution] = (
    WorkspaceScopedCache()
)
# Historical fallback-suppression twins get an independent per-workspace LRU so one
# workspace's churn never evicts another workspace's state.
_acp_fallback_twins: WorkspaceScopedCache[int, LRUCache[tuple[str, str], deque[str | None]]] = (
    WorkspaceScopedCache()
)


def _get_ws_fallback_twins_lru() -> LRUCache[tuple[str, str], deque[str | None]]:
    lru = _acp_fallback_twins.get(_WS_LRU_SLOT)
    if lru is None:
        lru = LRUCache(maxsize=_FALLBACK_TWINS_LRU_MAXSIZE)
        _acp_fallback_twins[_WS_LRU_SLOT] = lru
    return lru


def _record_fallback_twin(key: tuple[str, str], action: str | None) -> None:
    lru = _get_ws_fallback_twins_lru()
    twins = lru.get(key)
    if twins is None:
        twins = deque(maxlen=_MAX_FALLBACK_TWINS_PER_KEY)
    twins.append(action)
    lru[key] = twins


def _clear_fallback_twins(key: tuple[str, str], *, action: str | None = None) -> None:
    lru = _acp_fallback_twins.get(_WS_LRU_SLOT)
    if lru is None:
        return
    if action is None:
        lru.pop(key, None)
        return
    twins = lru.get(key)
    if not twins:
        return
    kept = deque(
        (item for item in twins if item != action),
        maxlen=_MAX_FALLBACK_TWINS_PER_KEY,
    )
    if kept:
        lru[key] = kept
    else:
        lru.pop(key, None)


def _actions_match(frame_action: Any, expected_action: str | None) -> bool:
    return frame_action is None or frame_action == expected_action


def _consume_matching_fallback_twin(key: tuple[str, str], action: Any, reason: Any) -> bool:
    if reason is not None:
        return False
    lru = _acp_fallback_twins.get(_WS_LRU_SLOT)
    if lru is None:
        return False
    twins = lru.get(key)
    if not twins:
        return False
    for idx, pending_action in enumerate(twins):
        if action is None or action == pending_action:
            del twins[idx]
            if not twins:
                lru.pop(key, None)
            else:
                lru[key] = twins
            return True
    return False


def _remove_forwarding_attempt(key: tuple[str, str], attempt: _AcpForwardAttempt) -> None:
    attempts = _acp_forwarding_attempts.get(key)
    if attempts is None:
        return
    remaining = [item for item in attempts if item is not attempt]
    if remaining:
        _acp_forwarding_attempts[key] = remaining
    else:
        _acp_forwarding_attempts.pop(key, None)


def next_relay_stream_token() -> int:
    """Return a unique token identifying one runner relay stream attempt."""
    return next(_relay_stream_token_counter)


def mark_relay_stream_connected(session_id: str, stream_token: int) -> None:
    """Mark a runner relay stream attempt as actively connected after its ready heartbeat."""
    with _acp_handoff_lock:
        tokens = _live_relay_streams.get(session_id)
        if tokens is None:
            tokens = set()
            _live_relay_streams[session_id] = tokens
        tokens.add(stream_token)


def _active_relay_stream_token(session_id: str, relay_handle: Any) -> int | None:
    if relay_handle is None:
        return None
    task = getattr(relay_handle, "task", None)
    ready = getattr(relay_handle, "ready", None)
    if task is None or task.done() or ready is None or not ready.is_set():
        return None
    cancelling = getattr(task, "cancelling", None)
    if callable(cancelling) and cancelling():
        return None
    with _acp_handoff_lock:
        tokens = _live_relay_streams.get(session_id)
        return max(tokens) if tokens else None


def classify_acp_approval_forward_response(resp: Any) -> AcpForwardOutcome:
    """Classify a runner approval HTTP response as relayed, not_relayed, or unknown."""
    status_code = getattr(resp, "status_code", None)
    if not isinstance(status_code, int):
        return "not_relayed"
    if status_code >= 500:
        return "unknown"
    if not (200 <= status_code < 300):
        return "not_relayed"
    headers = getattr(resp, "headers", None)
    if headers is not None and headers.get(ACP_ELICITATION_RELAYED_HEADER) == "1":
        return "relayed"
    return "not_relayed"


def on_acp_elicitation_request(session_id: str, elicitation_id: str) -> None:
    """Mark active in-flight resolves superseded and clear stale deferrals on re-park."""
    if not elicitation_id.startswith("elicit_acp_"):
        return
    key = (session_id, elicitation_id)
    with _acp_handoff_lock:
        for attempt in _acp_forwarding_attempts.get(key, ()):
            attempt.superseded = True
        _acp_deferred_resolutions.pop(key, None)


async def forward_acp_elicitation_resolve(
    session_id: str,
    elicitation_id: str,
    *,
    action: Any,
    forward: Callable[[], Awaitable[AcpForwardOutcome]],
    get_relay_handle: Callable[[], Any],
) -> bool:
    """Forward an ACP approval and coordinate ephemeral vs. relayed resolution."""
    key = (session_id, elicitation_id)
    normalized_action = action if isinstance(action, str) else None
    attempt = _AcpForwardAttempt(action=normalized_action)
    with _acp_handoff_lock:
        attempts = _acp_forwarding_attempts.get(key)
        if attempts is None:
            attempts = []
            _acp_forwarding_attempts[key] = attempts
        attempts.append(attempt)
    try:
        outcome = await forward()
    except BaseException:
        with _acp_handoff_lock:
            _remove_forwarding_attempt(key, attempt)
        raise

    stream_token = _active_relay_stream_token(session_id, get_relay_handle())
    clear_pending = False
    skip_ephemeral = False
    with _acp_handoff_lock:
        _remove_forwarding_attempt(key, attempt)
        has_active_sibling = key in _acp_deferred_resolutions or any(
            not other.superseded for other in _acp_forwarding_attempts.get(key, ())
        )
        if attempt.relayed:
            # The live relay already delivered the sequenced resolved event while awaiting.
            skip_ephemeral = True
        elif attempt.superseded:
            # A newer prompt with the same id parked before the HTTP ack returned.
            skip_ephemeral = True
        elif outcome == "relayed" and stream_token is not None:
            _acp_deferred_resolutions[key] = _AcpDeferredResolution(
                action=normalized_action,
                stream_token=stream_token,
            )
            # Drop stale same-action fallback twins from an earlier dropped relay frame
            # without erasing different-action twins that may still arrive late.
            _clear_fallback_twins(key, action=normalized_action)
            clear_pending = True
            skip_ephemeral = True
        elif attempt.settled and outcome in ("not_relayed", "unknown"):
            # A relayed resolution already settled this prompt while awaiting; do not
            # publish a false unsequenced verdict for a losing or ambiguous response.
            skip_ephemeral = True
        elif outcome == "not_relayed" and has_active_sibling:
            # A sibling resolve attempt or live deferral already owns this elicitation;
            # skip publishing a false unsequenced fallback verdict ahead of the winner.
            skip_ephemeral = True
        else:
            # Publish fallback now; record a twin when the runner either woke a waiter
            # without a live relay or failed ambiguously (e.g. ReadTimeout/5xx) and may
            # still relay the sequenced frame.
            if outcome in ("relayed", "unknown"):
                _record_fallback_twin(key, normalized_action)
            skip_ephemeral = False
    if clear_pending:
        pending_elicitations.resolve(session_id, elicitation_id)
    return skip_ephemeral


def should_suppress_relayed_acp_elicitation_resolved(
    session_id: str, event: Mapping[str, Any]
) -> bool:
    """Coordinate a relayed ACP elicitation_resolved against server-side handoff state."""
    elicitation_id = event.get("elicitation_id")
    if not isinstance(elicitation_id, str) or not elicitation_id.startswith("elicit_acp_"):
        return False
    key = (session_id, elicitation_id)
    reason = event.get("reason")
    action = event.get("action")
    with _acp_handoff_lock:
        # Check action-matching active deferrals and non-superseded in-flight attempts
        # FIRST so a stale same-action twin never swallows a new active answer, while a
        # delayed different-action frame from answer 1 falls through to its own twin.
        deferred = _acp_deferred_resolutions.get(key)
        deferred_matches = deferred is not None and (
            reason is not None or _actions_match(action, deferred.action)
        )
        attempts = _acp_forwarding_attempts.get(key)
        matching_attempts = (
            [
                a
                for a in attempts
                if not a.superseded and (reason is not None or _actions_match(action, a.action))
            ]
            if attempts
            else []
        )
        if deferred_matches or matching_attempts:
            if deferred_matches:
                _acp_deferred_resolutions.pop(key, None)
            for attempt in matching_attempts:
                attempt.relayed = True
            if attempts:
                remaining = []
                for attempt in attempts:
                    if not attempt.superseded:
                        attempt.settled = True
                    else:
                        remaining.append(attempt)
                if remaining:
                    _acp_forwarding_attempts[key] = remaining
                else:
                    _acp_forwarding_attempts.pop(key, None)
            if reason is None and isinstance(action, str):
                _clear_fallback_twins(key, action=action)
            return False
        if _consume_matching_fallback_twin(key, action, reason):
            return True
        # Relayed resolution will publish and settle the current prompt; mark every
        # overlapping non-superseded in-flight attempt settled regardless of action.
        if attempts:
            remaining = []
            for attempt in attempts:
                if not attempt.superseded:
                    attempt.settled = True
                else:
                    remaining.append(attempt)
            if remaining:
                _acp_forwarding_attempts[key] = remaining
            else:
                _acp_forwarding_attempts.pop(key, None)
        return False


async def on_relay_stream_disconnected(
    session_id: str,
    stream_token: int,
    publish_resolved: Callable[..., None],
    publish_ancestors: Callable[..., None],
    conversation_store: Any,
) -> None:
    """Mark relay disconnected, finish all live publishes synchronously, then mirror."""
    with _acp_handoff_lock:
        tokens = _live_relay_streams.get(session_id)
        if tokens is not None:
            tokens.discard(stream_token)
            if not tokens:
                _live_relay_streams.pop(session_id, None)
    to_mirror: list[tuple[str, str | None]] = []
    while True:
        claimed: tuple[str, str | None] | None = None
        with _acp_handoff_lock:
            for key, entry in list(_acp_deferred_resolutions.items()):
                sid, eid = key
                if sid == session_id and entry.stream_token == stream_token:
                    _acp_deferred_resolutions.pop(key, None)
                    claimed = (eid, entry.action)
                    break
        if claimed is None:
            break
        eid, action = claimed
        publish_resolved(session_id, eid, action=action)
        # Record fallback suppression only AFTER live publish succeeded; complete all
        # synchronous live publishes before awaiting ancestor mirroring so cancellation
        # during mirror #1 cannot strand subsequent deferred items on the dead token.
        with _acp_handoff_lock:
            _record_fallback_twin((session_id, eid), action)
        to_mirror.append((eid, action))
    if conversation_store is not None and to_mirror:

        async def _run_mirrors() -> None:
            for eid, action in to_mirror:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(
                        publish_ancestors, conversation_store, session_id, eid, action
                    )

        mirror_task = asyncio.create_task(_run_mirrors())
        _background_mirror_tasks.add(mirror_task)
        mirror_task.add_done_callback(_background_mirror_tasks.discard)
        await asyncio.shield(mirror_task)


def omit_unset_acp_field(self: Any, handler: Any) -> dict[str, Any]:
    """Wrap-serializer dropping unset ``acp`` so legacy payloads stay byte-identical."""
    data = handler(self)
    if getattr(self, "acp", None) is None:
        data.pop("acp", None)
    return data


def validate_observed_acp_model(
    spec: Any,
    model_override: str | None,
    conversation_id: str,
    conversation_store: ConversationStore | None,
) -> None:
    """Reject an unadvertised model for an uncurated ACP session with observed options."""
    if model_override is None or conversation_store is None:
        return
    from omnigent.inner.acp_model_options import extract_model_config_option
    from omnigent.models.model_catalog import acp_curated_models

    if acp_curated_models(spec):
        return
    observation = conversation_store.get_acp_session_observation(conversation_id)
    config_options = observation.get("config_options") if isinstance(observation, dict) else None
    _, _, advertised = extract_model_config_option(config_options)
    if advertised and model_override not in advertised:
        raise OmnigentError(
            f"Model {model_override!r} is not in this ACP session's advertised model options.",
            code=ErrorCode.INVALID_INPUT,
        )


async def is_opted_acp_session(
    conversation_store: Any,
    session_id: str,
) -> bool:
    """Return True when *session_id* opted into at least one ACP extension."""
    raw = await _load_acp_session_settings(conversation_store, session_id)
    settings = AcpSessionSettings.from_dict(raw)
    return bool(settings is not None and settings.is_opted)


is_opted = is_opted_acp_session


def resolve_opted_acp_upload_content_type(
    declared_type: str | None,
    filename: str,
) -> str:
    """Resolve the MIME type for an opted-ACP session upload without 415 gating."""
    from omnigent.runtime.content_resolver import (
        _resolve_content_type,
        attachment_text_type_for_extension,
    )

    content_type = _resolve_content_type(declared_type, filename)
    if content_type == "application/octet-stream":
        ext_type = attachment_text_type_for_extension(filename)
        if ext_type is not None:
            content_type = ext_type
    return content_type


async def read_opted_acp_upload(
    file: Any,
    *,
    limit_bytes: int | None = None,
) -> bytes:
    """Read an opted-ACP upload up to *limit_bytes*, raising 413 ``attachment_too_large``."""
    from omnigent.inner.acp_prompt_blocks import ACP_ATTACHMENT_MAX_BYTES

    cap = ACP_ATTACHMENT_MAX_BYTES if limit_bytes is None else limit_bytes
    chunk_size = 64 * 1024
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > cap:
            raise OmnigentError(
                f"Attachment exceeds the {cap} byte per-attachment limit.",
                code=ErrorCode.ATTACHMENT_TOO_LARGE,
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def validate_opted_acp_event_content(
    conversation_store: Any,
    session_id: str,
    content: object,
    *,
    file_store: Any = None,
    event_type: str = "message",
) -> bool:
    """Validate message blocks for an opted-ACP session; return False for non-opted sessions."""
    if not await is_opted_acp_session(conversation_store, session_id):
        return False
    if event_type != "message" and content is None:
        return True

    from omnigent.inner.acp_prompt_blocks import validate_opted_acp_message_blocks
    from omnigent.inner.native_attachments import DELIVERY_KEY

    file_sizes: dict[str, int] = {}
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            block.pop(DELIVERY_KEY, None)
            file_id = block.get("file_id")
            if file_store is not None and isinstance(file_id, str) and file_id:
                stored = await asyncio.to_thread(file_store.get, file_id)
                if stored is not None and stored.session_id in (None, session_id):
                    file_sizes[file_id] = stored.bytes

    observation: dict[str, Any] | None = None
    get_obs = getattr(conversation_store, "get_acp_session_observation", None)
    if callable(get_obs):
        raw_obs = await asyncio.to_thread(get_obs, session_id)
        if isinstance(raw_obs, Mapping):
            observation = dict(raw_obs)

    validate_opted_acp_message_blocks(
        content,
        observation=observation,
        file_sizes=file_sizes or None,
    )
    return True


async def handle_opted_acp_event(
    body: Any,
    conversation_store: Any,
    session_id: str,
    file_store: Any = None,
) -> bool:
    """Validate an incoming message/slash-command event for an opted-ACP session."""
    return await validate_opted_acp_event_content(
        conversation_store,
        session_id,
        body.data.get("content"),
        file_store=file_store,
        event_type=body.type,
    )


@dataclass(frozen=True)
class OptedReconnectSnapshot:
    """Interrupted turn identity captured when a runner disconnects."""

    cached_status: str | None
    active_response_id: str | None


_DISCONNECTED_TURN_TTL_S: float = 300.0


@dataclass
class _DisconnectedTurnBucket:
    entries: dict[str, OptedReconnectSnapshot]
    captured_at: float
    owner_generation: int | None = None


class _LazyWorkspaceCache:
    """Defer importing ``omnigent.db`` until server-side reconnect code runs."""

    def __init__(self) -> None:
        self._cache: WorkspaceScopedCache[str, Any] | None = None

    def _get(self) -> WorkspaceScopedCache[str, Any]:
        if self._cache is None:
            from omnigent.db.workspace_cache import WorkspaceScopedCache

            self._cache = WorkspaceScopedCache()
        return self._cache

    def get(self, key: str, default: Any = None) -> Any:
        return self._get().get(key, default)

    def pop(self, key: str, default: Any = None) -> Any:
        return self._get().pop(key, default)

    def items(self) -> Any:
        return self._get().items()

    def clear(self) -> None:
        if self._cache is not None:
            self._cache.clear()

    def __contains__(self, key: str) -> bool:
        return key in self._get()

    def __setitem__(self, key: str, value: Any) -> None:
        self._get()[key] = value

    def __getitem__(self, key: str) -> Any:
        return self._get()[key]


_disconnected_opted_turns = _LazyWorkspaceCache()
_opted_session_runners = _LazyWorkspaceCache()
_in_flight_opted_settlements = _LazyWorkspaceCache()
_tracked_registries: weakref.WeakSet[Any] = weakref.WeakSet()
_opted_tunnel_lock = threading.RLock()


def _track_in_flight_opted_settlement(
    session_id: str, fut: concurrent.futures.Future[Any]
) -> None:
    """Register a running settlement/compensation future for async ordering."""
    ctx = contextvars.copy_context()
    with _opted_tunnel_lock:
        active = _in_flight_opted_settlements.get(session_id)
        if active is None:
            active = []
            _in_flight_opted_settlements[session_id] = active
        active.append(fut)

    def _cleanup() -> None:
        with _opted_tunnel_lock:
            current = _in_flight_opted_settlements.get(session_id)
            if current is None:
                return
            try:
                current.remove(fut)
            except ValueError:
                return
            if not current:
                _in_flight_opted_settlements.pop(session_id, None)

    fut.add_done_callback(lambda _done: ctx.run(_cleanup))


async def _await_in_flight_opted_settlements(session_id: str) -> None:
    """Await any prior worker settlement/compensation before reading DB eligibility."""
    while True:
        with _opted_tunnel_lock:
            pending = [
                fut
                for fut in (_in_flight_opted_settlements.get(session_id) or ())
                if not fut.done()
            ]
        if not pending:
            return
        for fut in pending:
            try:
                await asyncio.shield(asyncio.wrap_future(fut))
            except asyncio.CancelledError:
                if not fut.cancelled():
                    raise
            except Exception:  # noqa: BLE001
                pass


def _prune_expired_disconnected_turns(now: float) -> None:
    expired = [
        rid
        for rid, bucket in list(_disconnected_opted_turns.items())
        if now - bucket.captured_at >= _DISCONNECTED_TURN_TTL_S
    ]
    for rid in expired:
        _disconnected_opted_turns.pop(rid, None)


def record_disconnected_turns(runner_id: str) -> None:
    """Capture in-memory mid-turn response IDs synchronously without DB I/O.

    Called on the event loop at tunnel disconnect or supersession before a
    replacement tunnel can accept work; opted-session and runner ownership
    checks run off-loop inside :func:`settle_opted_reconnect`.
    """
    now = time.monotonic()
    _prune_expired_disconnected_turns(now)
    from omnigent.server.routes._sessions.common import (
        _session_active_response_cache,
        _session_status_cache,
    )
    from omnigent.server.routes._sessions.orchestration import _MID_TURN_STATUSES

    active_mid_turn = {
        sid: OptedReconnectSnapshot(
            cached_status=status,
            active_response_id=_session_active_response_cache.get(sid),
        )
        for sid, status in list(_session_status_cache.items())
        if status in _MID_TURN_STATUSES and _opted_session_runners.get(sid) == runner_id
    }
    if active_mid_turn:
        _disconnected_opted_turns[runner_id] = _DisconnectedTurnBucket(
            entries=active_mid_turn,
            captured_at=now,
        )
    else:
        _disconnected_opted_turns.pop(runner_id, None)


def clear_disconnected_turns(runner_id: str) -> None:
    """Discard any unconsumed disconnected-turn snapshots for *runner_id*."""
    _disconnected_opted_turns.pop(runner_id, None)


def clear_grace_turns(
    runner_id: str,
    tunnel_registry: Any,
    grace_task: asyncio.Task[None],
) -> None:
    """Drop unconsumed snapshots once disconnect-grace reconciliation completes."""
    if not grace_task.cancelled() and tunnel_registry.get(runner_id) is None:
        _disconnected_opted_turns.pop(runner_id, None)


def finish_opted_reconnect(runner_id: str, connection: Any) -> None:
    """Drop unconsumed snapshots owned by *connection* after reconnect finishes."""
    bucket = _disconnected_opted_turns.get(runner_id)
    if bucket is not None and bucket.owner_generation == getattr(connection, "generation", None):
        _disconnected_opted_turns.pop(runner_id, None)


def _track_opted_conversation_store(conversation_store: Any) -> None:
    """Maintain in-memory opted ``session_id -> runner_id`` index without event-loop SQL."""
    if conversation_store is None or getattr(
        conversation_store, "_acp_opted_tracking_installed", False
    ):
        return
    conversation_store._acp_opted_tracking_installed = True
    store_dict: dict[str, Any] = getattr(conversation_store, "__dict__", {})
    store_cls = type(conversation_store)

    def _resolve(method_name: str, instance_orig: Any) -> Any:
        if instance_orig is not None:
            return instance_orig
        attr = getattr(store_cls, method_name)
        get_fn = getattr(attr, "__get__", None)
        return get_fn(conversation_store, store_cls) if callable(get_fn) else attr

    if callable(getattr(conversation_store, "create_conversation", None)):
        inst_create = store_dict.get("create_conversation")

        def tracked_create(*args: Any, **kwargs: Any) -> Any:
            conv = _resolve("create_conversation", inst_create)(*args, **kwargs)
            settings = AcpSessionSettings.from_dict(kwargs.get("acp_session_settings"))
            if settings is not None and settings.is_opted:
                with _opted_tunnel_lock:
                    _opted_session_runners[conv.id] = conv.runner_id
            return conv

        conversation_store.create_conversation = tracked_create

    if callable(getattr(conversation_store, "set_runner_id", None)):
        inst_set = store_dict.get("set_runner_id")

        def tracked_set_runner(conversation_id: str, runner_id: str) -> Any:
            updated = _resolve("set_runner_id", inst_set)(conversation_id, runner_id)
            if updated:
                with _opted_tunnel_lock:
                    if conversation_id in _opted_session_runners:
                        _opted_session_runners[conversation_id] = runner_id
            return updated

        conversation_store.set_runner_id = tracked_set_runner

    if callable(getattr(conversation_store, "replace_runner_id", None)):
        inst_replace = store_dict.get("replace_runner_id")

        def tracked_replace_runner(
            conversation_id: str, runner_id: str, *args: Any, **kwargs: Any
        ) -> Any:
            conv = _resolve("replace_runner_id", inst_replace)(
                conversation_id, runner_id, *args, **kwargs
            )
            with _opted_tunnel_lock:
                if conversation_id in _opted_session_runners:
                    _opted_session_runners[conversation_id] = conv.runner_id
            return conv

        conversation_store.replace_runner_id = tracked_replace_runner

    if callable(getattr(conversation_store, "clear_runner_id", None)):
        inst_clear = store_dict.get("clear_runner_id")

        def tracked_clear_runner(conversation_id: str, *args: Any, **kwargs: Any) -> Any:
            conv = _resolve("clear_runner_id", inst_clear)(conversation_id, *args, **kwargs)
            with _opted_tunnel_lock:
                if conversation_id in _opted_session_runners:
                    _opted_session_runners[conversation_id] = None
            return conv

        conversation_store.clear_runner_id = tracked_clear_runner

    if callable(getattr(conversation_store, "reassign_runner_with_host", None)):
        inst_reassign = store_dict.get("reassign_runner_with_host")

        def tracked_reassign(
            conversation_id: str,
            host_id: str,
            runner_id: str | None,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            res = _resolve("reassign_runner_with_host", inst_reassign)(
                conversation_id, host_id, runner_id, *args, **kwargs
            )
            with _opted_tunnel_lock:
                if conversation_id in _opted_session_runners:
                    _opted_session_runners[conversation_id] = runner_id
            return res

        conversation_store.reassign_runner_with_host = tracked_reassign

    if callable(getattr(conversation_store, "rollback_runner_reassignment", None)):
        inst_rollback = store_dict.get("rollback_runner_reassignment")

        def tracked_rollback(previous: Any, *args: Any, **kwargs: Any) -> Any:
            restored = _resolve("rollback_runner_reassignment", inst_rollback)(
                previous, *args, **kwargs
            )
            if restored:
                with _opted_tunnel_lock:
                    if previous.id in _opted_session_runners:
                        _opted_session_runners[previous.id] = previous.runner_id
            return restored

        conversation_store.rollback_runner_reassignment = tracked_rollback

    if callable(getattr(conversation_store, "bind_profiled_host", None)):
        inst_bind_profiled = store_dict.get("bind_profiled_host")

        def tracked_bind_profiled(conversation_id: str, *args: Any, **kwargs: Any) -> Any:
            previous = _resolve("bind_profiled_host", inst_bind_profiled)(
                conversation_id, *args, **kwargs
            )
            bound_runner_id = kwargs.get("runner_id")
            if bound_runner_id is not None:
                with _opted_tunnel_lock:
                    if conversation_id in _opted_session_runners:
                        _opted_session_runners[conversation_id] = bound_runner_id
            return previous

        conversation_store.bind_profiled_host = tracked_bind_profiled

    if callable(getattr(conversation_store, "rollback_profiled_host", None)):
        inst_rollback_profiled = store_dict.get("rollback_profiled_host")

        def tracked_rollback_profiled(previous: Any, *args: Any, **kwargs: Any) -> Any:
            restored = _resolve("rollback_profiled_host", inst_rollback_profiled)(
                previous, *args, **kwargs
            )
            conv_id = getattr(previous, "conversation_id", None)
            if restored and conv_id:
                with _opted_tunnel_lock:
                    if conv_id in _opted_session_runners:
                        _opted_session_runners[conv_id] = getattr(previous, "runner_id", None)
            return restored

        conversation_store.rollback_profiled_host = tracked_rollback_profiled

    if callable(getattr(conversation_store, "delete_conversation", None)):
        inst_delete = store_dict.get("delete_conversation")

        async def tracked_delete(conversation_id: str, *args: Any, **kwargs: Any) -> Any:
            deleted = await _resolve("delete_conversation", inst_delete)(
                conversation_id, *args, **kwargs
            )
            with _opted_tunnel_lock:
                _opted_session_runners.pop(conversation_id, None)
            return deleted

        conversation_store.delete_conversation = tracked_delete


def track_opted_tunnels(tunnel_registry: Any, conversation_store: Any = None) -> None:
    """Capture mid-turn state synchronously on tunnel disconnect and supersession."""
    with _opted_tunnel_lock:
        _tracked_registries.add(tunnel_registry)
    _track_opted_conversation_store(conversation_store)
    orig_register = tunnel_registry.register
    orig_deregister = tunnel_registry.deregister

    def tracked_register(
        runner_id: str,
        ws: Any,
        hello: Any,
        *,
        owner: str | None = None,
    ) -> Any:
        with _opted_tunnel_lock:
            replacing = tunnel_registry.get(runner_id) is not None
            if replacing:
                record_disconnected_turns(runner_id)
            session = orig_register(runner_id, ws, hello, owner=owner)
            bucket = _disconnected_opted_turns.get(runner_id)
            if bucket is not None:
                bucket.owner_generation = getattr(session, "generation", None)
            return session

    def tracked_deregister(
        runner_id: str,
        session: Any = None,
        *,
        retire: bool = True,
    ) -> Any:
        with _opted_tunnel_lock:
            removed = orig_deregister(runner_id, session, retire=retire)
            if removed is not None:
                record_disconnected_turns(runner_id)
            return removed

    tunnel_registry.register = tracked_register
    tunnel_registry.deregister = tracked_deregister


def _is_current_connection_unlocked(
    tunnel_registry: Any, runner_id: str | None, connection: Any
) -> bool:
    if connection is None or not runner_id:
        return True
    if getattr(connection, "superseded", False):
        return False
    if tunnel_registry is not None:
        return tunnel_registry.get(runner_id) is connection
    if not _tracked_registries:
        return True
    return any(reg.get(runner_id) is connection for reg in list(_tracked_registries))


def _is_current_connection(tunnel_registry: Any, runner_id: str | None, connection: Any) -> bool:
    with _opted_tunnel_lock:
        return _is_current_connection_unlocked(tunnel_registry, runner_id, connection)


def _pop_disconnected_turn(
    runner_id: str | None,
    session_id: str,
    *,
    expected_generation: int | None = None,
) -> OptedReconnectSnapshot | None:
    if not runner_id:
        return None
    now = time.monotonic()
    _prune_expired_disconnected_turns(now)
    bucket = _disconnected_opted_turns.get(runner_id)
    if bucket is None:
        return None
    if (
        expected_generation is not None
        and bucket.owner_generation is not None
        and bucket.owner_generation != expected_generation
    ):
        return None
    snap = bucket.entries.pop(session_id, None)
    if not bucket.entries:
        _disconnected_opted_turns.pop(runner_id, None)
    return snap


async def settle_opted_reconnect(
    conv: Any,
    response: Any,
    conversation_store: ConversationStore,
    store_slots: asyncio.Semaphore | None = None,
    connection: Any = None,
    tunnel_registry: Any = None,
) -> bool:
    """Settle an orphaned mid-turn status when an opted ACP reconnect init returns idle.

    Matches the exact interrupted response ID recorded at runner disconnect
    (or a cold-cache orphaned DB row when no in-memory turn exists yet), so
    a cached ``201 idle`` settles the interrupted turn when no new turn ran
    while never failing a newer authorized turn or a newer tunnel generation.
    """
    session_id = conv.id
    runner_id = getattr(conv, "runner_id", None)
    if not _is_current_connection(tunnel_registry, runner_id, connection):
        return False
    prior_turn = _pop_disconnected_turn(
        runner_id,
        session_id,
        expected_generation=getattr(connection, "generation", None),
    )
    try:
        payload = response.json()
    except (ValueError, TypeError, AttributeError):
        return False
    if not isinstance(payload, Mapping) or payload.get("status") != "idle":
        return False

    await _await_in_flight_opted_settlements(session_id)
    if not _is_current_connection(tunnel_registry, runner_id, connection):
        return False

    from omnigent.server import session_live_state
    from omnigent.server.routes._sessions.common import (
        _session_active_response_cache,
        _session_status_cache,
    )
    from omnigent.server.routes._sessions.helpers import (
        _persist_session_status_error_labels,
        _publish_status,
    )
    from omnigent.server.routes._sessions.orchestration import _MID_TURN_STATUSES
    from omnigent.server.schemas import ErrorDetail
    from omnigent.server.subagent_activity import record_subagent_activity

    if prior_turn is None:
        if (
            _session_status_cache.get(session_id) is not None
            or _session_active_response_cache.get(session_id) is not None
        ):
            return False
        prior_turn = OptedReconnectSnapshot(cached_status=None, active_response_id=None)
    elif (
        _session_status_cache.get(session_id) not in _MID_TURN_STATUSES
        or _session_active_response_cache.get(session_id) != prior_turn.active_response_id
    ):
        return False

    if store_slots is not None:
        async with store_slots:
            raw_settings = await _load_acp_session_settings(conversation_store, session_id)
    else:
        raw_settings = await _load_acp_session_settings(conversation_store, session_id)
    settings = AcpSessionSettings.from_dict(raw_settings)
    if settings is None or not settings.is_opted:
        return False

    if store_slots is not None:
        async with store_slots:
            fresh = await asyncio.to_thread(conversation_store.get_conversation, session_id)
    else:
        fresh = await asyncio.to_thread(conversation_store.get_conversation, session_id)
    if fresh is None:
        return False
    with _opted_tunnel_lock:
        _opted_session_runners[session_id] = fresh.runner_id
    if fresh.runner_id != runner_id:
        return False

    if prior_turn.cached_status is None and fresh.live_status not in _MID_TURN_STATUSES:
        return False
    if not runner_id:
        return False

    def _fence() -> bool:
        if not _is_current_connection_unlocked(tunnel_registry, runner_id, connection):
            return False
        if _opted_session_runners.get(session_id) != runner_id:
            return False
        if prior_turn.cached_status is None:
            return (
                _session_status_cache.get(session_id) is None
                and _session_active_response_cache.get(session_id) is None
            )
        return (
            _session_status_cache.get(session_id) in _MID_TURN_STATUSES
            and _session_active_response_cache.get(session_id) == prior_turn.active_response_id
        )

    with _opted_tunnel_lock:
        if not _fence():
            return False

    def _restore_status() -> str | None:
        cached = _session_status_cache.get(session_id)
        if isinstance(cached, str):
            return cached
        return fresh.live_status if isinstance(fresh.live_status, str) else None

    def _sync_last_status(target_status: str) -> None:
        if session_live_state.conversation_store() is not conversation_store:
            return
        with _opted_tunnel_lock:
            if _session_status_cache.get(session_id) == target_status:
                session_live_state._last_status[session_id] = target_status

    settlement_snapshot: dict[str, Any] = {}
    require_mid_turn = prior_turn.cached_status is None
    if session_live_state.conversation_store() is conversation_store:
        settled_fut = session_live_state.submit(
            "required_live_status",
            _settle_opted_live_status_if_owned,
            conversation_store,
            session_id,
            runner_id,
            require_mid_turn,
            _fence,
            _restore_status,
            _sync_last_status,
            settlement_snapshot,
            propagate_errors=True,
        )
        _track_in_flight_opted_settlement(session_id, settled_fut)
        try:
            settled = bool(await asyncio.wrap_future(settled_fut))
        except asyncio.CancelledError:
            if (
                settled_fut.done()
                and not settled_fut.cancelled()
                and settled_fut.exception() is None
                and bool(settled_fut.result())
            ):
                restore_fut = session_live_state.submit(
                    "restore_superseded_opted_live_status",
                    _compensate_superseded_opted_settlement,
                    conversation_store,
                    session_id,
                    runner_id,
                    settlement_snapshot.get("prior_error_label"),
                    settlement_snapshot.get("prior_db_status"),
                    _restore_status,
                    _sync_last_status,
                    settlement_snapshot.get("settlement_token"),
                )
                _track_in_flight_opted_settlement(session_id, restore_fut)
            raise
    else:
        thread_done: concurrent.futures.Future[None] = concurrent.futures.Future()
        _track_in_flight_opted_settlement(session_id, thread_done)

        def _run_threaded_settle() -> bool:
            try:
                return _settle_opted_live_status_if_owned(
                    conversation_store,
                    session_id,
                    runner_id,
                    require_mid_turn,
                    _fence,
                    restore_status_fn=_restore_status,
                    sync_last_status_fn=_sync_last_status,
                    snapshot_out=settlement_snapshot,
                )
            finally:
                if not thread_done.done():
                    thread_done.set_result(None)

        settled = await asyncio.to_thread(_run_threaded_settle)
    if not settled:
        return False

    if not _check_fence(_fence):
        if session_live_state.conversation_store() is conversation_store:
            restore_fut = session_live_state.submit(
                "restore_superseded_opted_live_status",
                _compensate_superseded_opted_settlement,
                conversation_store,
                session_id,
                runner_id,
                settlement_snapshot.get("prior_error_label"),
                settlement_snapshot.get("prior_db_status"),
                _restore_status,
                _sync_last_status,
                settlement_snapshot.get("settlement_token"),
            )
            _track_in_flight_opted_settlement(session_id, restore_fut)
            wrapped_restore = asyncio.wrap_future(restore_fut)
            wrapped_restore.add_done_callback(
                lambda fut: fut.exception() if not fut.cancelled() else None
            )
            await asyncio.shield(wrapped_restore)
        else:
            restore_done: concurrent.futures.Future[None] = concurrent.futures.Future()
            _track_in_flight_opted_settlement(session_id, restore_done)

            def _run_threaded_restore() -> bool:
                try:
                    return _compensate_superseded_opted_settlement(
                        conversation_store,
                        session_id,
                        runner_id,
                        settlement_snapshot.get("prior_error_label"),
                        settlement_snapshot.get("prior_db_status"),
                        _restore_status,
                        _sync_last_status,
                        settlement_snapshot.get("settlement_token"),
                    )
                finally:
                    if not restore_done.done():
                        restore_done.set_result(None)

            restore_task = asyncio.ensure_future(asyncio.to_thread(_run_threaded_restore))
            restore_task.add_done_callback(
                lambda fut: fut.exception() if not fut.cancelled() else None
            )
            await asyncio.shield(restore_task)
        return False
    if session_live_state.conversation_store() is conversation_store:
        session_live_state._last_status[session_id] = "failed"

    error = ErrorDetail(
        code="runner_interrupted",
        message="The runner reconnected while a turn was in flight, so the turn was interrupted.",
    )
    _publish_status(
        session_id,
        "failed",
        error,
        failure_origin="opted_acp_reconnect_idle",
        persist_live_status=False,
    )

    async def _persist_followups() -> None:
        if not _is_current_connection(tunnel_registry, runner_id, connection):
            return
        if _opted_session_runners.get(session_id) != runner_id:
            return
        await record_subagent_activity(
            session_id,
            "returned",
            conversation_store,
            turn_id=prior_turn.active_response_id,
            status="failed",
        )
        await _persist_session_status_error_labels(
            session_id, error, conversation_store, owner_runner_id=conv.runner_id
        )

    if store_slots is not None:
        async with store_slots:
            await _persist_followups()
    else:
        await _persist_followups()
    return True


class _StaleOptedSettlement(Exception):
    """Sentinel raised inside a settlement transaction to roll back a superseded write."""


def _check_fence(fence: Callable[[], bool] | None) -> bool:
    """Evaluate *fence* briefly under ``_opted_tunnel_lock`` without holding it across I/O."""
    if fence is None:
        return True
    with _opted_tunnel_lock:
        return fence()


_LAST_ERROR_CODE_KEY = "omnigent.last_task_error_code"


def _read_error_label_fingerprint(
    conversation_store: Any, session_id: str, session: Any | None = None
) -> tuple[str, int | None] | None:
    """Read ``(value, updated_at)`` of the last-error label to detect newer failures."""
    if session is not None:
        from sqlalchemy import select

        from omnigent.db.db_models import SqlConversationLabel
        from omnigent.stores.conversation_store.sqlalchemy_store import current_workspace_id

        row = session.execute(
            select(SqlConversationLabel.value, SqlConversationLabel.updated_at).where(
                SqlConversationLabel.workspace_id == current_workspace_id(),
                SqlConversationLabel.conversation_id == session_id,
                SqlConversationLabel.key == _LAST_ERROR_CODE_KEY,
            )
        ).first()
        return (str(row[0]), int(row[1])) if row is not None else None

    conv_session = getattr(conversation_store, "_conv_session", None)
    if conv_session is not None:
        with conv_session("read_opted_error_label_fingerprint") as read_session:
            return _read_error_label_fingerprint(conversation_store, session_id, read_session)

    fresh = conversation_store.get_conversation(session_id)
    if fresh is None:
        return None
    labels = getattr(fresh, "labels", None) or {}
    code = labels.get(_LAST_ERROR_CODE_KEY)
    return (str(code), None) if isinstance(code, str) else None


def _resolve_restore_target(
    session_id: str,
    runner_id: str,
    prior_db_status: str | None,
    restore_status_fn: Callable[[], str | None] | None,
) -> tuple[str | None, str]:
    """Read authoritative restore status and owner under ``_opted_tunnel_lock``."""
    from omnigent.server import session_live_state

    with _opted_tunnel_lock:
        cached = restore_status_fn() if restore_status_fn is not None else None
        owner = _opted_session_runners.get(session_id)
    expected_runner = owner if isinstance(owner, str) and owner else runner_id
    if cached == "failed":
        return None, expected_runner
    target = cached if isinstance(cached, str) else prior_db_status
    if (
        not isinstance(target, str)
        or target == "failed"
        or target not in session_live_state._KNOWN_LIVE_STATUSES
    ):
        return None, expected_runner
    return target, expected_runner


def _compensate_superseded_opted_settlement(
    conversation_store: Any,
    session_id: str,
    runner_id: str,
    prior_error_label: tuple[str, int | None] | None,
    prior_db_status: str | None,
    restore_status_fn: Callable[[], str | None] | None,
    sync_last_status_fn: Callable[[str], None] | None = None,
    settlement_token: str | None = None,
) -> bool:
    """Undo B's ``failed`` write on the worker thread without clobbering newer failures."""
    target_status, expected_runner = _resolve_restore_target(
        session_id, runner_id, prior_db_status, restore_status_fn
    )
    if target_status is None:
        return False
    if _read_error_label_fingerprint(conversation_store, session_id) != prior_error_label:
        return False

    session_immediate = getattr(conversation_store, "_session_immediate", None)
    if session_immediate is None:
        fresh = conversation_store.get_conversation(session_id)
        if fresh is None or fresh.live_status != "failed" or fresh.runner_id != expected_runner:
            return False
        if _read_error_label_fingerprint(conversation_store, session_id) != prior_error_label:
            return False
        conversation_store.set_session_live_status(session_id, target_status)
        if sync_last_status_fn is not None:
            sync_last_status_fn(target_status)
        return True

    from sqlalchemy import select, update

    from omnigent.db.enum_codecs import encode_session_live_status
    from omnigent.stores.conversation_store.sqlalchemy_store import (
        SqlConversationMetadata,
        current_workspace_id,
        run_write_transaction,
    )

    same_engine = getattr(conversation_store, "_conv_engine", None) is getattr(
        conversation_store, "_engine", None
    )
    use_for_update = bool(getattr(conversation_store, "_meta_supports_for_update", False))
    failed_code = encode_session_live_status("failed")
    applied_target: str | None = None

    def write(session: Any) -> bool:
        nonlocal applied_target
        latest_target, latest_runner = _resolve_restore_target(
            session_id, runner_id, prior_db_status, restore_status_fn
        )
        if latest_target is None:
            return False
        label_session = session if same_engine else None
        if (
            _read_error_label_fingerprint(conversation_store, session_id, label_session)
            != prior_error_label
        ):
            return False
        sel = select(
            SqlConversationMetadata.live_status, SqlConversationMetadata.session_state
        ).where(
            SqlConversationMetadata.workspace_id == current_workspace_id(),
            SqlConversationMetadata.id == session_id,
            SqlConversationMetadata.runner_id == latest_runner,
        )
        if use_for_update:
            sel = sel.with_for_update()
        row = session.execute(sel).first()
        if row is None or row[0] != failed_code:
            return False
        raw_state = row[1]
        # Match B's metadata-row write identity directly so split-DB and label-less
        # newer failures (which clear the token in set_session_live_status) never undo.
        if (
            settlement_token is not None
            and read_opted_settlement_token(raw_state) != settlement_token
        ):
            return False
        cleared_state = clear_opted_settlement_token(raw_state)
        values: dict[str, Any] = {"live_status": encode_session_live_status(latest_target)}
        if cleared_state != raw_state:
            values["session_state"] = cleared_state
        stmt = update(SqlConversationMetadata).where(
            SqlConversationMetadata.workspace_id == current_workspace_id(),
            SqlConversationMetadata.id == session_id,
            SqlConversationMetadata.runner_id == latest_runner,
            SqlConversationMetadata.live_status == failed_code,
        )
        result = session.execute(stmt.values(**values))
        restored = getattr(result, "rowcount", 0) == 1
        if restored:
            recheck_target, _ = _resolve_restore_target(
                session_id, runner_id, prior_db_status, restore_status_fn
            )
            if recheck_target != latest_target:
                raise _StaleOptedSettlement
            if (
                _read_error_label_fingerprint(conversation_store, session_id, label_session)
                != prior_error_label
            ):
                raise _StaleOptedSettlement
            applied_target = latest_target
        return restored

    try:
        restored = bool(
            run_write_transaction(session_immediate, "restore_superseded_opted_live_status", write)
        )
    except _StaleOptedSettlement:
        return False
    if restored and applied_target is not None and sync_last_status_fn is not None:
        sync_last_status_fn(applied_target)
    return restored


def _settle_opted_live_status_if_owned(
    conversation_store: Any,
    session_id: str,
    runner_id: str,
    require_mid_turn: bool,
    fence: Callable[[], bool] | None = None,
    restore_status_fn: Callable[[], str | None] | None = None,
    sync_last_status_fn: Callable[[str], None] | None = None,
    snapshot_out: dict[str, Any] | None = None,
) -> bool:
    """Set live_status=failed while *runner_id* and *fence* hold without locking across SQL."""
    if not _check_fence(fence):
        return False
    prior_error_label = _read_error_label_fingerprint(conversation_store, session_id)
    if snapshot_out is not None:
        snapshot_out["prior_error_label"] = prior_error_label
    session_immediate = getattr(conversation_store, "_session_immediate", None)
    if session_immediate is None:
        fresh = conversation_store.get_conversation(session_id)
        if fresh is None or fresh.runner_id != runner_id:
            return False
        if require_mid_turn and fresh.live_status not in ("running", "queued", "in_progress"):
            return False
        if snapshot_out is not None:
            snapshot_out["prior_db_status"] = fresh.live_status
        if not _check_fence(fence):
            return False
        conversation_store.set_session_live_status(session_id, "failed")
        if fence is not None and not _check_fence(fence):
            _compensate_superseded_opted_settlement(
                conversation_store,
                session_id,
                runner_id,
                prior_error_label,
                fresh.live_status,
                restore_status_fn,
                sync_last_status_fn,
            )
            return False
        return True

    from sqlalchemy import select, update

    from omnigent.db.enum_codecs import decode_session_live_status, encode_session_live_status
    from omnigent.server.routes._sessions.orchestration import _MID_TURN_STATUSES
    from omnigent.stores.conversation_store.sqlalchemy_store import (
        SqlConversationMetadata,
        current_workspace_id,
        run_write_transaction,
    )

    use_for_update = bool(getattr(conversation_store, "_meta_supports_for_update", False))
    settlement_token = uuid.uuid4().hex
    prior_db_status: str | None = None

    def write(session: Any) -> bool:
        nonlocal prior_db_status
        if not _check_fence(fence):
            return False
        sel = select(
            SqlConversationMetadata.live_status, SqlConversationMetadata.session_state
        ).where(
            SqlConversationMetadata.workspace_id == current_workspace_id(),
            SqlConversationMetadata.id == session_id,
            SqlConversationMetadata.runner_id == runner_id,
        )
        if use_for_update:
            sel = sel.with_for_update()
        row = session.execute(sel).first()
        if row is None:
            return False
        if row[0] is not None:
            prior_db_status = decode_session_live_status(row[0])
        stamped_state = stamp_opted_settlement_token(row[1], settlement_token)
        stmt = update(SqlConversationMetadata).where(
            SqlConversationMetadata.workspace_id == current_workspace_id(),
            SqlConversationMetadata.id == session_id,
            SqlConversationMetadata.runner_id == runner_id,
        )
        if require_mid_turn:
            stmt = stmt.where(
                SqlConversationMetadata.live_status.in_(
                    [encode_session_live_status(status) for status in _MID_TURN_STATUSES]
                )
            )
        result = session.execute(
            stmt.values(
                live_status=encode_session_live_status("failed"),
                session_state=stamped_state,
            )
        )
        updated = getattr(result, "rowcount", 0) == 1
        # Re-check before commit so a tunnel superseding mid-SQL rolls back cleanly.
        if updated and not _check_fence(fence):
            raise _StaleOptedSettlement
        return updated

    try:
        committed = bool(
            run_write_transaction(session_immediate, "settle_opted_reconnect_live_status", write)
        )
    except _StaleOptedSettlement:
        return False
    if snapshot_out is not None:
        snapshot_out["prior_db_status"] = prior_db_status
        snapshot_out["settlement_token"] = settlement_token
    # Repair on the non-cancellable worker thread if superseded during session.commit().
    if committed and fence is not None and not _check_fence(fence):
        _compensate_superseded_opted_settlement(
            conversation_store,
            session_id,
            runner_id,
            prior_error_label,
            prior_db_status,
            restore_status_fn,
            sync_last_status_fn,
            settlement_token,
        )
        return False
    return committed


class _ReportContextHelper:
    """Server-side facade keeping ACP report hooks compact in ``routes_events.py``."""

    @staticmethod
    def log_403(
        reason: str,
        conv: Any,
        report: Mapping[str, Any],
        expected: Any,
    ) -> None:
        log_report_ctx_403(reason, conv, report, expected)

    @staticmethod
    async def allow(
        conversation_store: Any,
        conv: Any,
        report: Mapping[str, Any],
        trusted_context_generations: Collection[str],
    ) -> bool:
        return await allow_report_ctx(
            conversation_store,
            conv,
            report,
            trusted_context_generations,
        )

    @staticmethod
    async def publish_config_options(
        conversation_store: Any,
        root_id: str,
        operation: Mapping[str, Any],
    ) -> None:
        from omnigent.server.acp_config_option_events import publish_config_option_events

        await publish_config_option_events(
            conversation_store,
            root_id,
            operation.get("observation"),
        )


report_context = _ReportContextHelper()
