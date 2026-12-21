"""Generic ACP extension namespace grammar, filtering, and host-report helpers.

Pure module shared across onboarding config, host frames, server validation,
runner forwarding, and executor negotiation. Imports nothing from ``server/`` or
``inner/``.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import os
import re
from collections.abc import Awaitable, Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NoReturn, TypeVar

if TYPE_CHECKING:
    import httpx

    from omnigent.onboarding.acp_auth import AcpAgentEntry
    from omnigent.runner.acp_resume_support import RunnerAcpReportSupport

_logger = logging.getLogger(__name__)

NAMESPACE_ENTRY_RE = re.compile(r"^[a-z0-9]+(\.[a-z0-9-]+)+(/[a-z0-9_-]+)+@[1-9][0-9]{0,3}\Z")
MAX_ENTRIES = 8
RELAY_API_VERSION = 1
RELAY_META_KEY = "ai.omnigent/extensionRelay"
EXTENSION_RELAY_FEATURE = "acp-extension-relay-v1"
MAX_PROMPT_ACP_META_BYTES = 8 * 1024
MAX_PROMPT_ACP_META_DEPTH = 32
RESERVED_OMNIGENT_NAMESPACE = "ai.omnigent"
RELAY_KILL_SWITCH_ENV = "OMNIGENT_ACP_EXTENSION_RELAY"
ACP_EXTENSION_IDLE_TIMEOUT_ENV = "OMNIGENT_ACP_EXTENSION_IDLE_TIMEOUT_S"
DEFAULT_ACP_EXTENSION_IDLE_TIMEOUT_S = 24 * 60 * 60
ACP_EXTENSION_RELAY_ACTIVITY_ID = "acp-extension-relay"
ACP_SESSION_SETTINGS_HEADER = "X-Omnigent-Acp-Session-Settings"


@dataclass(frozen=True)
class NamespaceGrant:
    """One granted ACP extension namespace and its allowed major versions."""

    namespace: str
    majors: tuple[int, ...]


def parse_acp_extensions(raw: object) -> tuple[str, ...]:
    """Validate an ``acp_extensions`` list into a tuple of ``ns@major`` strings.

    :param raw: ``None`` or a list/tuple of ``<reverse-dns>/<path>@<major>`` strings.
    :returns: Validated entries in input order, or ``()`` when ``raw`` is ``None``.
    :raises ValueError: On non-list input, malformed entries, duplicates, or
        more than :data:`MAX_ENTRIES` items.
    """
    if raw is None:
        return ()
    if not isinstance(raw, list | tuple):
        raise ValueError("acp_extensions must be a list of namespace@major strings")
    if len(raw) > MAX_ENTRIES:
        raise ValueError(f"acp_extensions may contain at most {MAX_ENTRIES} entries")
    entries: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not NAMESPACE_ENTRY_RE.fullmatch(item):
            raise ValueError(f"invalid acp_extensions entry: {item!r}")
        if item in seen:
            raise ValueError(f"duplicate acp_extensions entry: {item!r}")
        seen.add(item)
        entries.append(item)
    return tuple(entries)


def to_grants(entries: Iterable[str]) -> tuple[NamespaceGrant, ...]:
    """Group validated ``ns@major`` entries into :class:`NamespaceGrant` tuples."""
    validated = parse_acp_extensions(list(entries))
    grouped: dict[str, list[int]] = {}
    for entry in validated:
        namespace, major_str = entry.rsplit("@", 1)
        grouped.setdefault(namespace, []).append(int(major_str))
    return tuple(
        NamespaceGrant(namespace=namespace, majors=tuple(sorted(majors)))
        for namespace, majors in grouped.items()
    )


def intersect(requested: Iterable[str], allowed: Iterable[str]) -> tuple[str, ...]:
    """Return entries from *requested* that are present in *allowed*."""
    allowed_set = set(allowed)
    result: list[str] = []
    for entry in requested:
        if entry in allowed_set and entry not in result:
            result.append(entry)
    return tuple(result)


def namespace_of_key(key: str, namespaces: Iterable[str]) -> str | None:
    """Return the longest *ns* where ``key == ns`` or ``key.startswith(ns + "/")``."""
    matched: str | None = None
    for namespace in namespaces:
        if key == namespace or key.startswith(namespace + "/"):
            if matched is None or len(namespace) > len(matched):
                matched = namespace
    return matched


def filter_meta(meta: object, namespaces: Iterable[str]) -> dict[str, Any] | None:
    """Keep only ``_meta`` keys matching *namespaces*, preserving values verbatim."""
    if not isinstance(meta, dict):
        return None
    ns_tuple = tuple(namespaces)
    if not ns_tuple:
        return None
    filtered = {
        key: value
        for key, value in meta.items()
        if isinstance(key, str) and namespace_of_key(key, ns_tuple) is not None
    }
    return filtered or None


def _is_reserved_omnigent_key(key: str) -> bool:
    return key == RESERVED_OMNIGENT_NAMESPACE or key.startswith(RESERVED_OMNIGENT_NAMESPACE + "/")


def _check_json_depth(root: object, max_depth: int) -> None:
    """Iteratively reject container nesting deeper than *max_depth*."""
    stack: list[tuple[object, int]] = [(root, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > max_depth:
            raise ValueError(f"acp_meta exceeds maximum nesting depth of {max_depth}")
        if isinstance(node, dict):
            for value in node.values():
                if isinstance(value, dict | list | tuple):
                    stack.append((value, depth + 1))
        elif isinstance(node, list | tuple):
            for value in node:
                if isinstance(value, dict | list | tuple):
                    stack.append((value, depth + 1))


def validate_prompt_acp_meta(raw: object) -> dict[str, Any] | None:
    """Validate optional user-message ``acp_meta`` against size and nesting caps."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("acp_meta must be a JSON object")
    if not all(isinstance(key, str) for key in raw):
        raise ValueError("acp_meta keys must be strings")
    _check_json_depth(raw, MAX_PROMPT_ACP_META_DEPTH)
    try:
        encoded = json.dumps(
            raw, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"acp_meta must be valid JSON: {exc}") from exc
    if len(encoded) > MAX_PROMPT_ACP_META_BYTES:
        raise ValueError(f"acp_meta exceeds {MAX_PROMPT_ACP_META_BYTES} bytes of canonical JSON")
    return raw


def merge_prompt_meta(
    base: dict[str, Any], client_meta: object, namespaces: Iterable[str]
) -> dict[str, Any]:
    """Merge namespace-filtered *client_meta* under *base* (Omnigent keys win)."""
    merged: dict[str, Any] = dict(base)
    filtered = filter_meta(client_meta, namespaces)
    if filtered:
        for key, value in filtered.items():
            if not _is_reserved_omnigent_key(key) and key not in base:
                merged[key] = value
    return merged


def build_prompt_meta(
    base: dict[str, Any],
    messages: Sequence[Any],
    grants: Iterable[NamespaceGrant],
) -> dict[str, Any]:
    """Build opted-session ``session/prompt`` ``_meta`` from the initiating user message."""
    last = messages[-1] if messages else None
    client_meta = (
        last.get("acp_meta") if isinstance(last, Mapping) and last.get("role") == "user" else None
    )
    return merge_prompt_meta(base, client_meta, (grant.namespace for grant in grants))


def host_report(agents: Iterable[AcpAgentEntry]) -> dict[str, list[str]] | None:
    """Build the sparse ``{harness: [ns@major, ...]}`` host report map.

    Returns ``None`` when no configured agent declares any ``acp_extensions``,
    so hosts without grants omit the key on the wire.
    """
    report: dict[str, list[str]] = {}
    for agent in agents:
        if agent.acp_extensions:
            report[f"acp:{agent.slug}"] = list(agent.acp_extensions)
    return report or None


def parse_host_report(raw: object) -> dict[str, tuple[str, ...]] | None:
    """Tolerantly parse a host-reported ``acp_extensions`` map.

    Returns ``None`` (logging a warning on malformed input) so older or broken
    frames fail closed without crashing the connection.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        _logger.warning("Ignoring malformed host acp_extensions report (expected mapping)")
        return None
    if not raw:
        return None
    parsed: dict[str, tuple[str, ...]] = {}
    for harness, entries in raw.items():
        if not isinstance(harness, str) or not harness.startswith("acp:") or len(harness) <= 4:
            _logger.warning("Ignoring host acp_extensions report with invalid harness %r", harness)
            return None
        try:
            validated = parse_acp_extensions(entries)
        except ValueError as exc:
            _logger.warning(
                "Ignoring malformed host acp_extensions entries for %s: %s", harness, exc
            )
            return None
        if not validated:
            _logger.warning("Ignoring host acp_extensions report with empty list for %s", harness)
            return None
        parsed[harness] = validated
    return parsed or None


def host_allows(
    report: Mapping[str, Sequence[str]] | None,
    harness: str,
    requested: Iterable[str],
) -> bool:
    """Return whether *report* authorizes every entry in *requested* for *harness*."""
    if not report or not harness:
        return False
    allowed = report.get(harness)
    if not allowed:
        return False
    req = tuple(requested)
    if not req:
        return False
    allowed_set = set(allowed)
    return all(entry in allowed_set for entry in req)


def encode_host_report_field(
    report: dict[str, list[str]] | None, *, as_json: bool = False
) -> dict[str, Any]:
    """Return ``{"acp_extensions": ...}`` when *report* is not ``None``, else ``{}``."""
    if report is None:
        return {}
    return {"acp_extensions": json.dumps(report) if as_json else report}


def parse_host_report_lists(
    raw: object, *, allow_empty: bool = False
) -> dict[str, list[str]] | None:
    """Tolerantly parse a host report as ``dict[str, list[str]]`` (or ``None``).

    When *allow_empty* is True (readiness refresh frames), an explicit empty
    ``{}`` dict is preserved as ``{}`` so hosts can withdraw their final grant
    while legacy frames that omit ``acp_extensions`` still decode to ``None``.
    """
    if allow_empty and isinstance(raw, dict) and not raw:
        return {}
    parsed = parse_host_report(raw)
    return {harness: list(entries) for harness, entries in parsed.items()} if parsed else None


def encode_host_readiness_db_values(
    acp_extensions: dict[str, list[str]] | None,
) -> dict[str, Any]:
    """Return the DB column update dict for ``update_harness_readiness``.

    ``None`` (omitted legacy frame) returns ``{}`` to preserve the stored column;
    ``{}`` (explicit grant withdrawal) returns ``{"acp_extensions": None}``.
    """
    if acp_extensions is None:
        return {}
    return {"acp_extensions": json.dumps(acp_extensions) if acp_extensions else None}


def parse_host_report_json(raw: str | None) -> dict[str, list[str]] | None:
    """Parse a JSON-encoded host ``acp_extensions`` column tolerantly."""
    if raw is None:
        return None
    try:
        return parse_host_report_lists(json.loads(raw))
    except json.JSONDecodeError:
        _logger.warning("Ignoring malformed hosts.acp_extensions JSON value")
        return None


def probe_host_acp_extensions() -> dict[str, list[str]] | None:
    """Read local ``acp.agents`` config and return the host report (never raises)."""
    from omnigent.onboarding.acp_auth import acp_agents

    try:
        return host_report(acp_agents())
    except Exception as exc:  # noqa: BLE001
        _logger.warning("Host acp_extensions probe failed: %s", exc)
        return None


def relay_enabled_by_env() -> bool:
    """Return whether the ``OMNIGENT_ACP_EXTENSION_RELAY`` kill switch allows relay."""
    return os.environ.get(RELAY_KILL_SWITCH_ENV, "1").strip() != "0"


def parse_relay_support(report_support: bool | None, info: object) -> bool:
    """Return whether ``/v1/info`` advertises ACP extension relay support."""
    relay_ver = info.get("acp_extension_relay_version") if isinstance(info, dict) else 0
    return bool(
        report_support
        and isinstance(relay_ver, int)
        and not isinstance(relay_ver, bool)
        and relay_ver >= 1
    )


def attach_runner_acp_report_features(
    event_body: dict[str, Any],
    reporter: Any,
    action_subscriber: Any,
    report_support: bool | None,
    relay_support: bool | None,
    action_origin_token: str | None,
    action_generation: str | None,
) -> None:
    """Attach proven ACP report/action features under the unchanged report+action gate."""
    if not (
        report_support is True
        and action_origin_token is not None
        and reporter is not None
        and reporter.is_ready
        and action_subscriber is not None
        and action_subscriber.generation == action_generation
    ):
        return
    event_body["_omnigent_acp_report_features"] = filter_runner_report_features(
        reporter.features, server_relay_supported=relay_support is True
    )
    event_body["_omnigent_acp_action_features"] = list(action_subscriber.features)


def filter_runner_report_features(
    features: Sequence[str], *, server_relay_supported: bool
) -> list[str]:
    """Strip ``acp-extension-relay-v1`` unless server relay support and env allow it."""
    out = list(features)
    if not (server_relay_supported and relay_enabled_by_env()):
        return [feat for feat in out if feat != EXTENSION_RELAY_FEATURE]
    return out


RUNNER_PRIVATE_KEYS: tuple[str, ...] = (
    "_omnigent_acp_extensions",
    "_omnigent_acp_initial_config_options",
    "_omnigent_acp_resume_session_id",
)


def cache_runner_acp_settings(
    cache: dict[str, dict[str, Any]], session_id: str, body: Mapping[str, Any]
) -> None:
    """Remember server-supplied private ACP session keys for recovery turns."""
    saved: dict[str, Any] = dict(cache.get(session_id) or {})
    for key in RUNNER_PRIVATE_KEYS:
        if key in body:
            saved[key] = body[key]
    if saved:
        cache[session_id] = saved


ACP_SESSION_SETTINGS_STATE_KEY = "_omnigent_acp_session_settings_v1"
ACP_SKIPPED_TARGETS_STATE_KEY = "_omnigent_private_acp_skipped_targets_v1"
ACP_PENDING_CHILDREN_STATE_KEY = "_omnigent_private_acp_pending_children_v1"
ACP_RELEASED_ORIGINS_STATE_KEY = "_omnigent_private_acp_released_origins_v1"
ACP_EPOCH_ADMISSIONS_STATE_KEY = "_omnigent_private_acp_epoch_admissions_v1"
OPTED_SETTLEMENT_TOKEN_KEY = "optedSettlementToken"


class AtomicCreateTx:
    """Coordinate atomic conversation + metadata/ACP-settings creation.

    - Single-DB (*same_engine* is True) with *acp_session_settings*: runs both
      inserts inside one write transaction so no reader can observe the
      conversation row before its ACP settings commit.
    - Split-DB (*same_engine* is False) or no *acp_session_settings*: inserts
      the conversation row first so duplicate IDs fail immediately with
      ``ConversationAlreadyExistsError`` without overwriting or deleting an
      existing session's metadata or conversation row; only a conversation row
      inserted by this attempt can be discarded on a subsequent metadata error.
    """

    def __init__(self, store: Any, acp_session_settings: Any) -> None:
        self._same_engine = store._conv_engine is store._engine
        self._defer = acp_session_settings is not None and self._same_engine
        self._row: Any = None
        self._conv_fn: Any = None

    def conv(self, maker: Any, op: str, fn: Any) -> Any:
        from omnigent.db.utils import run_write_transaction

        if not self._defer:
            self._row = run_write_transaction(maker, op, fn)
            return self._row
        self._conv_fn = fn
        return None

    def meta(self, maker: Any, op: str, fn: Any) -> tuple[Any, Any]:
        from omnigent.db.utils import run_write_transaction

        if not self._defer:
            return self._row, run_write_transaction(maker, op, fn)
        conv_fn = self._conv_fn
        return run_write_transaction(maker, f"{op}_atomic", lambda sess: (conv_fn(sess), fn(sess)))


def decode_acp_settings(raw_session_state: str | None) -> dict[str, Any] | None:
    """Extract private ACP session settings dict from a raw ``session_state`` JSON string."""
    if not raw_session_state:
        return None
    try:
        parsed = json.loads(raw_session_state)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    raw = parsed.get(ACP_SESSION_SETTINGS_STATE_KEY)
    if not isinstance(raw, dict):
        return None
    cleaned = {k: v for k, v in raw.items() if k != OPTED_SETTLEMENT_TOKEN_KEY}
    return cleaned or None


def read_opted_settlement_token(raw_session_state: str | None) -> str | None:
    """Return the active opted-settlement write token stamped on ``session_state``."""
    if not raw_session_state or OPTED_SETTLEMENT_TOKEN_KEY not in raw_session_state:
        return None
    try:
        parsed = json.loads(raw_session_state)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    raw = parsed.get(ACP_SESSION_SETTINGS_STATE_KEY)
    if not isinstance(raw, dict):
        return None
    token = raw.get(OPTED_SETTLEMENT_TOKEN_KEY)
    return token if isinstance(token, str) and token else None


def stamp_opted_settlement_token(raw_session_state: str | None, token: str) -> str:
    """Stamp *token* inside private ACP settings on ``session_state`` JSON."""
    parsed: dict[str, Any] = {}
    if raw_session_state:
        try:
            loaded = json.loads(raw_session_state)
        except json.JSONDecodeError:
            loaded = None
        if isinstance(loaded, dict):
            parsed = dict(loaded)
    existing = parsed.get(ACP_SESSION_SETTINGS_STATE_KEY)
    settings = dict(existing) if isinstance(existing, dict) else {}
    settings[OPTED_SETTLEMENT_TOKEN_KEY] = token
    parsed[ACP_SESSION_SETTINGS_STATE_KEY] = settings
    return json.dumps(parsed, separators=(",", ":"))


def clear_opted_settlement_token(raw_session_state: str | None) -> str | None:
    """Remove any opted-settlement write token from ``session_state`` JSON."""
    if not raw_session_state or OPTED_SETTLEMENT_TOKEN_KEY not in raw_session_state:
        return raw_session_state
    try:
        parsed = json.loads(raw_session_state)
    except json.JSONDecodeError:
        return raw_session_state
    if not isinstance(parsed, dict):
        return raw_session_state
    raw = parsed.get(ACP_SESSION_SETTINGS_STATE_KEY)
    if not isinstance(raw, dict) or OPTED_SETTLEMENT_TOKEN_KEY not in raw:
        return raw_session_state
    updated_settings = {k: v for k, v in raw.items() if k != OPTED_SETTLEMENT_TOKEN_KEY}
    updated = dict(parsed)
    if updated_settings:
        updated[ACP_SESSION_SETTINGS_STATE_KEY] = updated_settings
    else:
        updated.pop(ACP_SESSION_SETTINGS_STATE_KEY, None)
    return json.dumps(updated, separators=(",", ":")) if updated else None


def write_live_status(
    session: Any,
    meta_model: Any,
    workspace_id: int,
    conversation_id: str,
    encoded_status: int,
    *,
    use_for_update: bool = False,
) -> None:
    """Persist ``live_status`` and clear any pending opted-settlement write token."""
    from sqlalchemy import or_, select, update

    from omnigent.db.enum_codecs import encode_session_live_status

    failed_code = encode_session_live_status("failed")
    # Only failed rows with session_state can hold an active settlement token.
    fast_result = session.execute(
        update(meta_model)
        .where(
            meta_model.workspace_id == workspace_id,
            meta_model.id == conversation_id,
            or_(
                meta_model.session_state.is_(None),
                meta_model.live_status.is_(None),
                meta_model.live_status != failed_code,
            ),
        )
        .values(live_status=encoded_status)
    )
    if getattr(fast_result, "rowcount", 0) > 0:
        return
    sel = select(meta_model.session_state).where(
        meta_model.workspace_id == workspace_id,
        meta_model.id == conversation_id,
    )
    if use_for_update:
        sel = sel.with_for_update()
    row = session.execute(sel).first()
    if row is None:
        return
    raw_state = row[0]
    cleared_state = clear_opted_settlement_token(raw_state)
    values: dict[str, Any] = {"live_status": encoded_status}
    if cleared_state != raw_state:
        values["session_state"] = cleared_state
    session.execute(
        update(meta_model)
        .where(
            meta_model.workspace_id == workspace_id,
            meta_model.id == conversation_id,
        )
        .values(**values)
    )


def encode_acp_state(settings: Mapping[str, Any] | None) -> str | None:
    """Serialize initial private ACP session settings for ``session_state``."""
    if settings is None:
        return None
    return json.dumps({ACP_SESSION_SETTINGS_STATE_KEY: dict(settings)})


def merge_acp_session_state(
    new_state: Mapping[str, Any], old_state: Mapping[str, Any]
) -> dict[str, Any]:
    """Merge public session_state updates while preserving private ACP settings."""
    private_keys = (
        ACP_SESSION_SETTINGS_STATE_KEY,
        ACP_SKIPPED_TARGETS_STATE_KEY,
        ACP_PENDING_CHILDREN_STATE_KEY,
        ACP_RELEASED_ORIGINS_STATE_KEY,
        ACP_EPOCH_ADMISSIONS_STATE_KEY,
    )
    merged = {k: v for k, v in new_state.items() if k not in private_keys}
    for key in private_keys:
        if key in old_state:
            merged[key] = old_state[key]
    return merged


def sanitize_runner_acp_event(
    headers: Mapping[str, str],
    cache: dict[str, dict[str, Any]],
    session_id: str,
    body: dict[str, Any],
) -> None:
    """Strip untrusted private ACP keys from an event, or cache trusted server ones."""
    if headers.get(ACP_SESSION_SETTINGS_HEADER) != "1":
        for key in RUNNER_PRIVATE_KEYS:
            body.pop(key, None)
    else:
        cache_runner_acp_settings(cache, session_id, body)


def merge_encoded_state(raw: str | None, state: Mapping[str, Any], dec: Any, enc: Any) -> str:
    """Decode private state, merge public update preserving ACP settings, and re-encode."""
    old, todos, origins = dec(raw)
    return enc(merge_acp_session_state(state, old), todos, origins)


def apply_runner_acp_settings(
    target_body: dict[str, Any], cache: Mapping[str, dict[str, Any]], session_id: str
) -> None:
    """Re-attach cached private ACP session keys onto a runner recovery turn body."""
    saved = cache.get(session_id)
    if not saved:
        return
    for key, value in saved.items():
        target_body.setdefault(key, value)


MAX_EXTENSION_SEQ = (1 << 53) - 1
DEFAULT_ACP_PAYLOAD_MAX_BYTES = 512 * 1024
DEFAULT_ACP_BLOB_WRITE_MAX_BYTES = 2 * 1024 * 1024
MAX_EXTENSION_ENTRY_BYTES = 512 * 1024
MAX_EXTENSION_KEYS_PER_NAMESPACE = 64
MAX_EXTENSION_OBSERVATION_READ_BYTES = (
    DEFAULT_ACP_PAYLOAD_MAX_BYTES
    + MAX_ENTRIES * MAX_EXTENSION_KEYS_PER_NAMESPACE * MAX_EXTENSION_ENTRY_BYTES
)

_ACP_OPTED_NAMESPACES: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "_acp_opted_namespaces", default=()
)


def opted_namespaces_from_settings(settings: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Extract unique opted namespace prefixes from persisted ACP session settings."""
    if not isinstance(settings, Mapping):
        return ()
    raw_ext = settings.get("extensions")
    if not raw_ext:
        return ()
    try:
        grants = to_grants(parse_acp_extensions(raw_ext))
    except ValueError:
        return ()
    return tuple(grant.namespace for grant in grants)


@contextmanager
def opted_namespaces_scope(settings: Mapping[str, Any] | None) -> Iterator[tuple[str, ...]]:
    """Bind persisted opted namespaces for the current store write transaction."""
    namespaces = opted_namespaces_from_settings(settings)
    token = _ACP_OPTED_NAMESPACES.set(namespaces)
    try:
        yield namespaces
    finally:
        _ACP_OPTED_NAMESPACES.reset(token)


def extension_observation_max_bytes(
    opted_namespaces: Sequence[str],
    default_max: int = DEFAULT_ACP_PAYLOAD_MAX_BYTES,
) -> int:
    """Return the aggregate observation byte budget scaled by opted grant count."""
    if not opted_namespaces:
        return default_max
    return (
        default_max
        + len(opted_namespaces) * MAX_EXTENSION_KEYS_PER_NAMESPACE * MAX_EXTENSION_ENTRY_BYTES
    )


def _has_extension_entries(field_name: str, value: object) -> bool:
    return (
        field_name == "observation"
        and isinstance(value, Mapping)
        and isinstance(value.get("extensions"), Mapping)
        and bool(value["extensions"])
    )


def validate_acp_payload_size(
    field_name: str,
    value: object,
    payload_len: int,
    default_max: int = DEFAULT_ACP_PAYLOAD_MAX_BYTES,
    opted_namespaces: Sequence[str] | None = None,
) -> None:
    """Enforce legacy 512 KiB cap unless opted grants permit per-namespace extension slots."""
    namespaces = (
        _ACP_OPTED_NAMESPACES.get() if opted_namespaces is None else tuple(opted_namespaces)
    )
    if not namespaces or not _has_extension_entries(field_name, value):
        if payload_len > default_max:
            raise ValueError("ACP report payload exceeds its established size limit")
        return
    assert isinstance(value, Mapping)
    non_ext: dict[str, Any] = {k: v for k, v in value.items() if k != "extensions"}
    unopted_ext: dict[str, Any] = {}
    extensions = value["extensions"]
    ns_counts: dict[str, int] = {}
    for key, entry in extensions.items():
        ns = namespace_of_key(key, namespaces) if isinstance(key, str) else None
        if ns is None:
            if isinstance(key, str):
                unopted_ext[key] = entry
            continue
        ns_counts[ns] = ns_counts.get(ns, 0) + 1
        if ns_counts[ns] > MAX_EXTENSION_KEYS_PER_NAMESPACE:
            raise ValueError("ACP report payload exceeds its established size limit")
        entry_bytes = json.dumps(
            {key: entry},
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(entry_bytes) > MAX_EXTENSION_ENTRY_BYTES:
            raise ValueError("ACP report payload exceeds its established size limit")
    if unopted_ext:
        non_ext["extensions"] = unopted_ext
    non_ext_bytes = json.dumps(
        non_ext, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    if len(non_ext_bytes) > default_max:
        raise ValueError("ACP report payload exceeds its established size limit")
    if payload_len > extension_observation_max_bytes(namespaces, default_max):
        raise ValueError("ACP report payload exceeds its established size limit")


def acp_blob_write_budget(
    field_name: str,
    value: object,
    default_max: int = DEFAULT_ACP_BLOB_WRITE_MAX_BYTES,
    opted_namespaces: Sequence[str] | None = None,
) -> int:
    """Return per-attempt blob write byte budget (widened only for opted extension writes)."""
    namespaces = (
        _ACP_OPTED_NAMESPACES.get() if opted_namespaces is None else tuple(opted_namespaces)
    )
    if namespaces and _has_extension_entries(field_name, value):
        return max(default_max, extension_observation_max_bytes(namespaces) + 1024)
    return default_max


def acp_payload_max_bytes(
    field_name: str, default_max: int = DEFAULT_ACP_PAYLOAD_MAX_BYTES
) -> int:
    """Return max canonical payload bytes allowed in an ACP report artifact reference."""
    if field_name == "observation":
        return max(default_max, MAX_EXTENSION_OBSERVATION_READ_BYTES)
    return default_max


def merge_extension_observation(current: dict[str, Any], incoming: object) -> list[str]:
    """Merge incoming ``observation.extensions`` with per-key monotonic ``seq`` CAS.

    Stores ``{"seq": seq, "value": value}`` verbatim (preserving explicit ``None``
    values inside ``value`` and omitting any ``epoch`` field). Returns the list of
    keys whose incoming ``seq`` strictly exceeded the stored ``seq``.
    """
    if not isinstance(incoming, Mapping):
        return []
    raw_existing = current.get("extensions")
    merged: dict[str, Any] = dict(raw_existing) if isinstance(raw_existing, Mapping) else {}
    applied: list[str] = []
    for key, entry in incoming.items():
        if not isinstance(key, str) or not key or not isinstance(entry, Mapping):
            continue
        seq = entry.get("seq")
        if (
            isinstance(seq, bool)
            or not isinstance(seq, int)
            or not (1 <= seq <= MAX_EXTENSION_SEQ)
        ):
            continue
        value = entry.get("value")
        if not isinstance(value, dict):
            continue
        existing = merged.get(key)
        existing_seq = existing.get("seq") if isinstance(existing, Mapping) else None
        if (
            isinstance(existing_seq, int)
            and not isinstance(existing_seq, bool)
            and seq <= existing_seq
        ):
            continue
        merged[key] = {"seq": seq, "value": value}
        applied.append(key)
    if applied:
        current["extensions"] = merged
    return applied


class _ObservationPatchResult(list[str]):
    """Applied extension keys with optional persisted relay-stats delta."""

    def __init__(
        self,
        keys: Iterable[str] = (),
        *,
        relay_stats_delta: dict[str, int] | None = None,
    ) -> None:
        super().__init__(keys)
        self.relay_stats_delta = relay_stats_delta


def _non_negative_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def compute_relay_stats_delta(
    prior_stats: object,
    incoming_stats: object,
) -> tuple[dict[str, int] | None, dict[str, int] | None]:
    """Compute monotonic ``(stale, invalid_params)`` deltas from persisted totals."""
    if not isinstance(incoming_stats, Mapping):
        return None, None
    stale_total = _non_negative_int(incoming_stats.get("stale"))
    invalid_total = _non_negative_int(incoming_stats.get("invalid_params"))
    if stale_total is None and invalid_total is None:
        return None, None

    prev_stale = (
        _non_negative_int(prior_stats.get("stale")) if isinstance(prior_stats, Mapping) else None
    ) or 0
    prev_invalid = (
        _non_negative_int(prior_stats.get("invalid_params"))
        if isinstance(prior_stats, Mapping)
        else None
    ) or 0

    stale_delta = 0
    next_stale = prev_stale
    if stale_total is not None:
        stale_delta = stale_total - prev_stale if stale_total >= prev_stale else stale_total
        next_stale = stale_total

    invalid_delta = 0
    next_invalid = prev_invalid
    if invalid_total is not None:
        invalid_delta = (
            invalid_total - prev_invalid if invalid_total >= prev_invalid else invalid_total
        )
        next_invalid = invalid_total

    return (
        {"stale": stale_delta, "invalid_params": invalid_delta},
        {"stale": next_stale, "invalid_params": next_invalid},
    )


def apply_observation_patch(
    current_observation: dict[str, Any], observation: Mapping[str, Any]
) -> list[str]:
    """Apply an ACP ``observation.patch`` without mutating *observation*."""
    delta, next_stats = compute_relay_stats_delta(
        current_observation.get("extension_relay_stats"),
        observation.get("extension_relay_stats"),
    )
    if "extensions" not in observation:
        for key, value in observation.items():
            if key != "extension_relay_stats":
                current_observation[key] = value
        if next_stats is not None:
            current_observation["extension_relay_stats"] = next_stats
        return _ObservationPatchResult(relay_stats_delta=delta) if delta is not None else []
    applied = merge_extension_observation(current_observation, observation["extensions"])
    for key, value in observation.items():
        if key not in ("extensions", "extension_relay_stats"):
            current_observation[key] = value
    if next_stats is not None:
        current_observation["extension_relay_stats"] = next_stats
    if delta is not None:
        return _ObservationPatchResult(applied, relay_stats_delta=delta)
    return applied


def acp_report_result(
    association: dict[str, Any] | None,
    item: Any,
    extensions_applied: list[str],
) -> dict[str, Any]:
    """Build ``apply_acp_session_report`` result, omitting empty ``extensions_applied``."""
    result: dict[str, Any] = {"duplicate": False, "association": association, "item": item}
    if extensions_applied:
        result["extensions_applied"] = list(extensions_applied)
    relay_stats_delta = getattr(extensions_applied, "relay_stats_delta", None)
    if relay_stats_delta is not None:
        result["extension_relay_stats_delta"] = relay_stats_delta
    return result


def find_config_option(options: object, config_id: str) -> dict[str, Any] | None:
    """Return the first ACP ``SessionConfigOption`` dict matching *config_id*."""
    if not isinstance(options, list):
        return None
    for opt in options:
        if isinstance(opt, dict) and opt.get("id") == config_id:
            return opt
    return None


def advertised_option_values(option: Mapping[str, Any]) -> set[str] | None:
    """Return advertised string values from a flat or grouped ACP select option.

    Returns ``None`` when the option does not declare an ``options`` list (so
    callers skip value-membership validation for non-select option types).
    """
    raw_opts = option.get("options")
    if not isinstance(raw_opts, list):
        return None
    values: set[str] = set()
    for item in raw_opts:
        if not isinstance(item, Mapping):
            continue
        val = item.get("value")
        if isinstance(val, str):
            values.add(val)
            continue
        grouped = item.get("options")
        if isinstance(grouped, list):
            for sub in grouped:
                if isinstance(sub, Mapping) and isinstance(sub.get("value"), str):
                    values.add(sub["value"])
    return values


def save_acp_config_desired(
    store: Any,
    conversation_id: str,
    config_id: str,
    value: str,
    *,
    max_entries: int = 16,
) -> dict[str, Any] | None:
    """Atomically merge ``config_desired[config_id] = value`` on an ACP-observed session.

    Returns the updated private ACP settings dict, or ``None`` if the session
    does not exist or is not ACP-observed. Enforces *max_entries* atomically
    inside the write transaction.
    """
    from sqlalchemy import select

    from omnigent.db.db_models import SqlConversationMetadata, current_workspace_id
    from omnigent.db.utils import run_write_transaction
    from omnigent.errors import ErrorCode, OmnigentError
    from omnigent.stores.conversation_store.sqlalchemy_store import (
        _decode_session_state_private,
        _encode_session_state,
    )

    session_maker = getattr(store, "_session_immediate", None)
    if session_maker is None:
        return None
    supports_for_update = bool(getattr(store, "_meta_supports_for_update", False))

    def write(session: Any) -> dict[str, Any] | None:
        query = select(SqlConversationMetadata).where(
            SqlConversationMetadata.workspace_id == current_workspace_id(),
            SqlConversationMetadata.id == conversation_id,
        )
        if supports_for_update:
            query = query.with_for_update()
        meta = session.scalars(query).first()
        if meta is None:
            return None
        state, todos, origins = _decode_session_state_private(meta.session_state)
        raw_settings = state.get(ACP_SESSION_SETTINGS_STATE_KEY)
        if not isinstance(raw_settings, dict):
            return None
        raw_ext = raw_settings.get("extensions")
        raw_desired = raw_settings.get("config_desired")
        is_observed = bool(raw_ext) or isinstance(raw_desired, dict)
        if not is_observed:
            return None
        desired = (
            {
                str(k): str(v)
                for k, v in raw_desired.items()
                if isinstance(k, str) and isinstance(v, str)
            }
            if isinstance(raw_desired, dict)
            else {}
        )
        if config_id not in desired and len(desired) >= max_entries:
            raise OmnigentError(
                f"acp_config_options exceeds maximum of {max_entries} entries",
                code=ErrorCode.ACP_CONFIG_OPTIONS_INVALID,
            )
        desired[config_id] = value
        updated_settings = dict(raw_settings)
        updated_settings["config_desired"] = desired
        updated_state = dict(state)
        updated_state[ACP_SESSION_SETTINGS_STATE_KEY] = updated_settings
        meta.session_state = _encode_session_state(updated_state, todos, origins)
        return updated_settings

    return run_write_transaction(session_maker, "merge_acp_config_desired", write)


async def forward_runner_acp_config_option(
    process_manager: Any,
    conversation_id: str,
    body: Any,
    acp_cfg_cache: dict[str, dict[str, Any]],
    forward_response: Any,
) -> Any:
    """Update cached recovery config options and forward to a live harness (204 if none)."""
    from fastapi import Response
    from fastapi.responses import JSONResponse

    from omnigent.runtime.harnesses.process_manager import NoLiveHarnessError

    config_id = body.get("config_id") if isinstance(body, dict) else None
    value = body.get("value") if isinstance(body, dict) else None
    if not isinstance(config_id, str) or not config_id or not isinstance(value, str) or not value:
        return JSONResponse(
            status_code=400,
            content={
                "error": "invalid_input",
                "detail": "Body 'config_id' and 'value' must be non-empty strings",
            },
        )
    saved = acp_cfg_cache.get(conversation_id)
    if saved is not None:
        initial = dict(saved.get("_omnigent_acp_initial_config_options") or {})
        initial[config_id] = value
        saved["_omnigent_acp_initial_config_options"] = initial
    try:
        harness_client = await process_manager.get_client(conversation_id, "any")
    except NoLiveHarnessError:
        return Response(status_code=204)
    except RuntimeError:
        return Response(status_code=204)
    try:
        resp = await harness_client.post(
            f"/v1/sessions/{conversation_id}/events",
            json={"type": "acp_config_option", "config_id": config_id, "value": value},
            timeout=10.0,
        )
    except Exception as exc:  # noqa: BLE001
        _logger.warning(
            "Failed to forward acp_config_option %s for %s: %s",
            config_id,
            conversation_id,
            exc,
        )
        return JSONResponse(
            status_code=502,
            content={
                "error": "harness_forward_failed",
                "detail": "Failed to forward acp_config_option to live harness",
                "event_type": "acp_config_option",
            },
        )
    return forward_response(resp)


OBS_KEYS = ("extensions", "extension_negotiation", "config_option_results", "prompt_capabilities")


def is_opted_runner_session(cfg: Mapping[str, Any], session_id: str) -> bool:
    """Return True when cached runner ACP settings for *session_id* include extensions."""
    entry = cfg.get(session_id)
    if not isinstance(entry, Mapping):
        return False
    return bool(entry.get("_omnigent_acp_extensions"))


apply_acp = apply_runner_acp_settings
create_tx = AtomicCreateTx
fwd_cfg = forward_runner_acp_config_option
merge_state = merge_acp_session_state
check_payload = validate_acp_payload_size
blob_budget = acp_blob_write_budget
max_blob_bytes = acp_payload_max_bytes
opted_scope = opted_namespaces_scope
patch_obs = apply_observation_patch


def is_acp_elicitation(elicitation_id: object) -> bool:
    """Return True when *elicitation_id* belongs to an ACP form elicitation."""
    return str(elicitation_id or "").startswith("elicit_acp_")


def _has_opted_acp_extensions(
    cache: Mapping[str, Mapping[str, Any]],
    session_id: str,
    body: Mapping[str, Any],
) -> bool:
    """Return True when *session_id* or *body* carries opted ACP extensions."""
    return bool(body.get("_omnigent_acp_extensions")) or bool(
        (cache.get(session_id) or {}).get("_omnigent_acp_extensions")
    )


def runner_report_unavailable_payload(
    cache: Mapping[str, Mapping[str, Any]],
    session_id: str,
    body: Mapping[str, Any],
    detail: str,
) -> dict[str, Any]:
    """Return fatal ``acp_extension_session_lost`` for opted sessions, else unavailable."""
    if _has_opted_acp_extensions(cache, session_id, body):
        return {
            "error": "acp_extension_session_lost",
            "detail": (
                "ACP extension session recovery/resume was attempted, but the "
                f"session report channel could not be restored: {detail}"
            ),
            "diagnostics": {
                "phase": "report_channel",
                "reason_category": "runner_lost",
            },
        }
    return {"error": "acp_session_reports_unavailable", "detail": detail}


_ACP_CANCEL_DRAIN_SECONDS = 1.5
_REPORT_TRANSPORT_RETRY_DELAYS: tuple[float, ...] = (0.05, 0.15)
_DeadlineResultT = TypeVar("_DeadlineResultT")


class _ReadinessDeadlineExpired(TimeoutError):
    """Internal TimeoutError subclass marking that the outer readiness deadline expired."""


def transient_client_errors() -> tuple[type[BaseException], ...]:
    """Return transient client/spawn error types retriable for opted ACP sessions."""
    import httpx

    from omnigent.runtime.harnesses.process_manager import HarnessSpawnStartupError

    return (httpx.TransportError, OSError, TimeoutError, HarnessSpawnStartupError)


async def within_deadline(
    deadline: float,
    awaitable: Awaitable[_DeadlineResultT],
    *,
    loop: asyncio.AbstractEventLoop | None = None,
    as_runtime_error: bool = False,
) -> _DeadlineResultT:
    """Await *awaitable* in the current task, failing closed once *deadline* passes."""
    active_loop = loop or asyncio.get_running_loop()
    err_type: type[Exception] = RuntimeError if as_runtime_error else _ReadinessDeadlineExpired
    if active_loop.time() >= deadline:
        if hasattr(awaitable, "close"):
            awaitable.close()  # type: ignore[union-attr]
        raise err_type("Timed out waiting for ACP report subscriber readiness")
    timeout_cm = asyncio.timeout_at(deadline)
    try:
        async with timeout_cm:
            result = await awaitable
    except TimeoutError as exc:
        if timeout_cm.expired():
            raise err_type("Timed out waiting for ACP report subscriber readiness") from exc
        raise
    if active_loop.time() >= deadline:
        raise err_type("Timed out waiting for ACP report subscriber readiness")
    return result


async def bounded_get_client(
    process_manager: Any,
    session_id: str,
    harness_name: str,
    spawn_env: Mapping[str, str],
    deadline: float,
) -> Any:
    """Reacquire a harness client within the ACP report readiness deadline."""
    loop = asyncio.get_running_loop()
    if loop.time() >= deadline:
        raise RuntimeError("Timed out waiting for ACP report subscriber readiness")
    return await within_deadline(
        deadline,
        process_manager.get_client(session_id, harness_name, env=dict(spawn_env)),
        loop=loop,
        as_runtime_error=True,
    )


async def retry_report_subscriber_transport(
    exc: BaseException,
    *,
    attempt: int,
    deadline: float,
    loop: asyncio.AbstractEventLoop,
    session_id: str,
    harness_name: str,
    spawn_env: Mapping[str, str],
    process_manager: Any,
    generation_before: str | None,
    expected_generation: str | None,
    harness_client: Any,
    delays: Sequence[float] = _REPORT_TRANSPORT_RETRY_DELAYS,
) -> tuple[int, Any]:
    """Retry transient transport errors during ACP report-subscriber readiness."""
    import httpx

    def _raise_exhausted(err: BaseException) -> NoReturn:
        if isinstance(err, httpx.HTTPError):
            raise err
        raise RuntimeError(f"ACP report subscriber transport failed after retries: {err}") from err

    last_exc: BaseException = exc
    while True:
        generation_after = process_manager.get_session_report_subscriber_generation(session_id)
        if expected_generation is not None and generation_after != expected_generation:
            raise RuntimeError(
                "ACP report recovery lost ownership of the replacement generation"
            ) from last_exc
        remaining = deadline - loop.time()
        if (
            isinstance(last_exc, _ReadinessDeadlineExpired)
            or attempt >= len(delays)
            or remaining <= 0
        ):
            _raise_exhausted(last_exc)
        rotated = expected_generation is None and generation_after != generation_before
        _logger.warning(
            "Transient ACP report subscriber transport error for %s (attempt %d/%d); retrying: %s",
            session_id,
            attempt + 1,
            len(delays) + 1,
            last_exc,
            extra={"session_id": session_id},
        )
        delay = delays[attempt]
        attempt += 1
        if not rotated:
            await asyncio.sleep(min(delay, remaining))
        if expected_generation is not None:
            return attempt, harness_client
        if loop.time() >= deadline:
            _raise_exhausted(TimeoutError("Timed out waiting for ACP report subscriber readiness"))
        try:
            refreshed = await within_deadline(
                deadline,
                process_manager.get_client(session_id, harness_name, env=dict(spawn_env)),
                loop=loop,
            )
        except transient_client_errors() as client_exc:
            last_exc = client_exc
            generation_before = generation_after
            continue
        return attempt, refreshed


async def retry_subscriber_err(
    exc: BaseException,
    attempt: int,
    deadline: float,
    loop: asyncio.AbstractEventLoop,
    session_id: str,
    harness_name: str,
    spawn_env: Mapping[str, str],
    process_manager: Any,
    generation_before: str | None,
    expected_generation: str | None,
    harness_client: Any,
) -> tuple[int, Any]:
    """Compact runner hook delegating to ``retry_report_subscriber_transport``."""
    return await retry_report_subscriber_transport(
        exc,
        attempt=attempt,
        deadline=deadline,
        loop=loop,
        session_id=session_id,
        harness_name=harness_name,
        spawn_env=spawn_env,
        process_manager=process_manager,
        generation_before=generation_before,
        expected_generation=expected_generation,
        harness_client=harness_client,
    )


class SubscriberRetry:
    """Bounded deadline/retry coordinator for runner ACP report-subscriber startup."""

    def __init__(
        self,
        process_manager: Any,
        session_id: str,
        harness_name: str,
        spawn_env: Mapping[str, str],
        deadline: float,
    ) -> None:
        self._process_manager = process_manager
        self._session_id = session_id
        self._harness_name = harness_name
        self._spawn_env = spawn_env
        self._deadline = deadline
        self._attempts = 0

    async def run(self, awaitable: Awaitable[_DeadlineResultT]) -> _DeadlineResultT:
        """Await *awaitable* bounded by this coordinator's monotonic deadline."""
        return await within_deadline(self._deadline, awaitable)

    async def get_client(self) -> Any:
        """Reacquire the harness client bounded by this coordinator's deadline."""
        return await bounded_get_client(
            self._process_manager,
            self._session_id,
            self._harness_name,
            self._spawn_env,
            self._deadline,
        )

    async def retry(
        self,
        exc: BaseException,
        generation_before: str | None,
        expected_generation: str | None,
        harness_client: Any,
    ) -> Any:
        """Retry a transient subscriber transport error and return the active client."""
        self._attempts, client = await retry_report_subscriber_transport(
            exc,
            attempt=self._attempts,
            deadline=self._deadline,
            loop=asyncio.get_running_loop(),
            session_id=self._session_id,
            harness_name=self._harness_name,
            spawn_env=self._spawn_env,
            process_manager=self._process_manager,
            generation_before=generation_before,
            expected_generation=expected_generation,
            harness_client=harness_client,
        )
        return client


def _is_opted_acp_harness(
    cache: Mapping[str, Mapping[str, Any]],
    session_id: str,
    body: Mapping[str, Any],
    harness_name: str,
) -> bool:
    """Return True when *session_id* is an opted ACP session."""
    return (
        harness_name == "acp" or harness_name.startswith("acp:")
    ) and _has_opted_acp_extensions(cache, session_id, body)


async def _acquire_stream_client(
    manager: Any,
    session_id: str,
    harness_name: str,
    spawn_env: Any,
    *,
    deadline: float,
    loop: asyncio.AbstractEventLoop,
    delays: Sequence[float],
) -> Any:
    """Acquire a harness client within *deadline*, retrying transient spawn/transport errors."""
    import httpx

    transient = transient_client_errors()
    attempt = 0
    while True:
        try:
            return await within_deadline(
                deadline,
                manager.get_client(session_id, harness_name, env=spawn_env),
                loop=loop,
            )
        except transient as exc:
            remaining = deadline - loop.time()
            if (
                isinstance(exc, _ReadinessDeadlineExpired)
                or attempt >= len(delays)
                or remaining <= 0
            ):
                if isinstance(exc, httpx.HTTPError):
                    raise
                if isinstance(exc, _ReadinessDeadlineExpired) or remaining <= 0:
                    raise TimeoutError(
                        "Timed out waiting for ACP report subscriber readiness"
                    ) from exc
                raise
            _logger.warning(
                "Transient stream-phase harness client error for %s (attempt %d/%d); retrying: %s",
                session_id,
                attempt + 1,
                len(delays) + 1,
                exc,
                extra={"session_id": session_id},
            )
            delay = delays[attempt]
            attempt += 1
            await asyncio.sleep(min(delay, remaining))
            if loop.time() >= deadline:
                raise TimeoutError(
                    "Timed out waiting for ACP report subscriber readiness"
                ) from exc


async def acquire_prestream_client(
    manager: Any,
    session_id: str,
    harness_name: str,
    spawn_env: Any,
    cache: Mapping[str, Mapping[str, Any]],
    body: Mapping[str, Any],
    format_detail: Callable[..., str],
    readiness_timeout: float,
    *,
    delays: Sequence[float] | None = None,
) -> tuple[float | None, Any, dict[str, str] | None]:
    """Acquire the pre-stream harness client, bounding/retrying opted ACP sessions.

    Non-opted sessions call ``manager.get_client`` directly with no retry or
    deadline override so existing ``harness_spawn_failed`` behavior is unchanged.
    Opted ACP sessions share one monotonic deadline across client acquisition
    and report-subscriber readiness.
    """
    import httpx

    if not _is_opted_acp_harness(cache, session_id, body, harness_name):
        return None, await manager.get_client(session_id, harness_name, env=spawn_env), None

    loop = asyncio.get_running_loop()
    deadline = loop.time() + readiness_timeout
    retry_delays = _REPORT_TRANSPORT_RETRY_DELAYS if delays is None else delays
    try:
        client = await _acquire_stream_client(
            manager,
            session_id,
            harness_name,
            spawn_env,
            deadline=deadline,
            loop=loop,
            delays=retry_delays,
        )
        return deadline, client, None
    except (httpx.HTTPError, ValueError, *transient_client_errors()) as exc:
        _logger.error(
            "ACP session-report channel is unavailable for %s",
            session_id,
            exc_info=True,
            extra={"session_id": session_id},
        )
        return (
            deadline,
            None,
            runner_report_unavailable_payload(
                cache,
                session_id,
                body,
                format_detail(exc, context="ACP session reporting"),
            ),
        )


async def bound_subscriber(
    deadline: float | None,
    awaitable: Awaitable[_DeadlineResultT],
) -> _DeadlineResultT:
    """Await subscriber readiness, enforcing *deadline* when set for an opted session."""
    if deadline is None:
        return await awaitable
    return await within_deadline(deadline, awaitable, as_runtime_error=True)


async def ensure_stream_report_subscriber(
    manager: Any,
    ensure_subscriber: Callable[[str, Any, Mapping[str, str], str], Awaitable[Any]],
    session_id: str,
    harness_name: str,
    spawn_env: Any,
    cache: Mapping[str, Mapping[str, Any]],
    body: Mapping[str, Any],
    format_detail: Callable[..., str],
    readiness_timeout: float,
    *,
    delays: Sequence[float] | None = None,
) -> tuple[Any, dict[str, Any] | None]:
    """Reacquire harness client and report subscriber inside a live proxy stream.

    Returns ``(client, None)`` on success or ``(None, error_dict)`` when
    reacquisition or subscriber readiness fails so the stream can emit a
    terminal ``response.failed`` SSE event instead of crashing the ASGI body.
    """
    import httpx

    if not _is_opted_acp_harness(cache, session_id, body, harness_name):
        return await manager.get_client(session_id, harness_name, env=spawn_env), None

    env_map: Mapping[str, str] = spawn_env if isinstance(spawn_env, Mapping) else {}
    loop = asyncio.get_running_loop()
    deadline = loop.time() + readiness_timeout
    retry_delays = _REPORT_TRANSPORT_RETRY_DELAYS if delays is None else delays
    try:
        client = await _acquire_stream_client(
            manager,
            session_id,
            harness_name,
            spawn_env,
            deadline=deadline,
            loop=loop,
            delays=retry_delays,
        )
        ready_client = await within_deadline(
            deadline,
            ensure_subscriber(session_id, client, env_map, harness_name),
            loop=loop,
            as_runtime_error=True,
        )
        return ready_client, None
    except (httpx.HTTPError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
        _logger.error(
            "ACP session-report channel is unavailable during stream for %s",
            session_id,
            exc_info=True,
            extra={"session_id": session_id},
        )
        payload = runner_report_unavailable_payload(
            cache,
            session_id,
            body,
            format_detail(exc, context="ACP session reporting"),
        )
        err_payload: dict[str, Any] = {
            "code": payload["error"],
            "message": payload["detail"],
            "type": payload["error"],
            "undelivered": True,
        }
        if isinstance(payload.get("diagnostics"), Mapping):
            err_payload["diagnostics"] = dict(payload["diagnostics"])
        return None, err_payload


async def await_cancel_grace(
    target: asyncio.Task[Any],
    cache: Mapping[str, Mapping[str, Any]],
    session_id: str,
    harness: str | None,
    desynced: bool = False,
    *,
    timeout: float = _ACP_CANCEL_DRAIN_SECONDS,
) -> None:
    """Wait briefly for an opted ACP turn task to unwind cleanly after session/cancel."""
    is_opted = bool((cache.get(session_id) or {}).get("_omnigent_acp_extensions"))
    if (
        not is_opted
        or desynced
        or target.done()
        or not isinstance(harness, str)
        or (harness != "acp" and not harness.startswith("acp:"))
    ):
        return
    await asyncio.wait({target}, timeout=timeout)


cancel_grace = await_cancel_grace


report_res = acp_report_result


def runner_report_support(
    scope: Mapping[str, Any],
    wait_seconds: Callable[[], float],
) -> RunnerAcpReportSupport:
    """Build a ``RunnerAcpReportSupport`` instance without extra imports in ``runner/app.py``."""
    from omnigent.runner.acp_resume_support import RunnerAcpReportSupport

    core = (
        scope["_ensure_acp_report_subscriber_once"],
        scope["_AcpReportRecoveryPending"],
        scope["process_manager"],
    )
    tracking = (
        scope["_acp_report_recovery_tasks"],
        scope["_acp_report_readiness_barriers"],
        scope["_publish_event"],
    )
    session_state = (
        scope["_acp_session_report_subscribers"],
        scope["_acp_cfg"],
        scope["_on_proxy_stream_end"],
        scope["_desynced_sessions"],
    )
    return RunnerAcpReportSupport(
        core,
        tracking,
        session_state,
        wait_seconds,
        turn_live_model_switch=scope.get("_turn_live_model_switch"),
    )


def report_ctl(
    scope: Mapping[str, Any],
) -> tuple[
    RunnerAcpReportSupport,
    Callable[..., Awaitable[httpx.AsyncClient]],
    Callable[..., Awaitable[bool]],
]:
    """Return ``(support, ensure_subscriber, child_lease_callback)`` for runner wiring."""
    from omnigent.runner.acp_resume_support import make_child_lease_callback

    app = scope.get("app")
    default_wait = float(scope["_ACP_REPORT_RECOVERY_WAIT_SECONDS"])

    def _read_wait() -> float:
        override = getattr(getattr(app, "state", None), "acp_report_recovery_wait_seconds", None)
        return float(override) if override is not None else default_wait

    support = runner_report_support(scope, _read_wait)
    lease_cb = make_child_lease_callback(scope.get("process_manager"))
    return support, support.ensure_subscriber, lease_cb


def _cg_prefix(value: object) -> str | None:
    """Return a short non-secret prefix of a context_generation hash for logs."""
    return value[:12] if isinstance(value, str) and value else None


def log_report_ctx_403(
    reason: str,
    conv: Any,
    report: Mapping[str, Any],
    expected: Mapping[str, Any] | Collection[str] = (),
    *,
    detail: str | None = None,
) -> None:
    """Log diagnostic context for a 403 ACP report rejection without leaking secrets."""
    root_id = str(getattr(conv, "id", None) or report.get("root_conversation_id") or "")
    runner_id = getattr(conv, "runner_id", None)
    expected_prefixes = (
        [_cg_prefix(expected.get("bound_context_generation"))]
        if isinstance(expected, Mapping)
        else sorted(p for p in (_cg_prefix(v) for v in expected) if p is not None)
    )
    _logger.warning(
        "Rejecting external_acp_session_report (403 %s) for session %s: "
        "kind=%s native_epoch=%s runner_id=%s report_cg=%s expected_cg=%s "
        "action_origin_present=%s detail=%s",
        reason,
        root_id,
        report.get("kind"),
        report.get("native_epoch"),
        runner_id,
        _cg_prefix(report.get("context_generation")),
        expected_prefixes,
        report.get("_omnigent_action_origin") is not None,
        detail or reason,
        extra={"session_id": root_id},
    )


def _has_same_session_prior_origin(
    active_origins: Mapping[str, Mapping[str, Any]] | None,
    *,
    workspace_id: int,
    root_id: str,
    context_generation: str,
    credential_principal: str | None,
    released_origins: Mapping[str, Mapping[str, Any]] | None = None,
) -> bool:
    """Return True if active or released origins hold a bound record for this session/principal."""
    for origin_pool in (active_origins, released_origins):
        if not isinstance(origin_pool, Mapping):
            continue
        for origin_record in origin_pool.values():
            if not isinstance(origin_record, Mapping):
                continue
            if (
                origin_record.get("session_id") == root_id
                and origin_record.get("workspace_id") == workspace_id
                and origin_record.get("bound_context_generation") == context_generation
                and (
                    credential_principal is None
                    or origin_record.get("bound_credential_principal") == credential_principal
                )
            ):
                return True
    return False


def _is_admitted_historical_report_epoch(
    conversation_store: Any,
    root_id: str,
    journal_id: str,
    epoch_ordinal: int,
    native_epoch: str,
    *,
    credential_principal: str | None = None,
    has_matching_root: bool = True,
    has_same_session_prior_origin: bool = False,
) -> tuple[bool, str]:
    """Verify an admitted prior or pre-rollover epoch strictly scoped to this session."""
    session_maker: Any = getattr(conversation_store, "_conv_session", None)
    if not callable(session_maker):
        return False, "store_session_unavailable"
    from sqlalchemy import select

    from omnigent.db.db_models import (
        SqlAcpReportConnectionAttempt,
        SqlAcpReportEpoch,
        SqlAcpReportRootState,
        current_workspace_id,
    )

    workspace_id = current_workspace_id()
    session_cm: Any = session_maker("check_acp_historical_report_epoch")
    with session_cm as session:
        state = session.get(SqlAcpReportRootState, (workspace_id, root_id))
        if state is None:
            return False, "missing_root_state"
        if credential_principal is not None:
            if state.principal_bound and state.authenticated_principal != credential_principal:
                return False, "principal_mismatch"
            if state.current_connection_admission_id is not None:
                attempt = session.get(
                    SqlAcpReportConnectionAttempt,
                    (workspace_id, state.current_connection_admission_id),
                )
                if (
                    attempt is not None
                    and attempt.authenticated_principal is not None
                    and attempt.authenticated_principal != credential_principal
                ):
                    return False, "principal_mismatch"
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
            return False, "epoch_not_admitted"
        is_superseded = state.current_native_epoch != native_epoch and (
            state.current_epoch_ordinal is None or epoch_ordinal < state.current_epoch_ordinal
        )
        if is_superseded:
            if has_matching_root:
                return True, "superseded_epoch"
            if has_same_session_prior_origin:
                return True, "superseded_epoch_prior_origin"
            return False, "no_root_association"
        is_pre_rollover_current = (
            state.current_native_epoch == native_epoch
            and state.current_journal_id == journal_id
            and state.current_epoch_ordinal == epoch_ordinal
        )
        if is_pre_rollover_current and has_matching_root:
            return True, "pre_rollover_current_epoch"
        return False, "epoch_not_prior_or_pre_rollover"


async def allow_report_ctx(
    conversation_store: Any,
    conv: Any,
    report: Mapping[str, Any],
    trusted_context_generations: Collection[str] = (),
    *,
    credential_principal: str | None = None,
    active_origins: Mapping[str, Mapping[str, Any]] | None = None,
    released_origins: Mapping[str, Mapping[str, Any]] | None = None,
) -> bool:
    """Allow unacknowledged non-action-origin tail reports from a session's own prior context.

    Returns ``True`` only for an opted ACP session strictly scoped to
    ``(workspace_id, root_id, credential_principal)`` when draining a
    non-action-origin observation/entity report from either a strictly
    superseded admitted epoch or an established pre-rollover current epoch
    whose persisted root association already recorded the same
    ``context_generation``. Otherwise logs a structured 403 diagnostic warning
    naming the exact rejection branch (without secrets) and returns ``False``.
    """
    from omnigent.db.db_models import current_workspace_id

    root_id = str(getattr(conv, "id", None) or report.get("root_conversation_id") or "")
    runner_id = getattr(conv, "runner_id", None)
    kind = report.get("kind")
    native_epoch = report.get("native_epoch")
    root_native_session_id = report.get("root_native_session_id")
    context_generation = report.get("context_generation")
    journal_id = report.get("journal_id")
    epoch_ordinal = report.get("epoch_ordinal")
    action_origin = report.get("_omnigent_action_origin")
    settings_getter = getattr(conversation_store, "get_acp_session_settings", None)
    assoc_getter = getattr(conversation_store, "get_acp_session_association", None)

    rejection_detail = "invalid_report_envelope"
    if action_origin is not None:
        rejection_detail = "action_origin_present"
    elif kind == "tool.references":
        rejection_detail = "disallowed_kind"
    elif (
        isinstance(native_epoch, str)
        and isinstance(root_native_session_id, str)
        and isinstance(context_generation, str)
        and isinstance(journal_id, str)
        and journal_id
        and isinstance(epoch_ordinal, int)
        and not isinstance(epoch_ordinal, bool)
        and epoch_ordinal >= 1
        and callable(settings_getter)
        and callable(assoc_getter)
    ):
        settings = await asyncio.to_thread(settings_getter, root_id)
        exts = settings.get("extensions") if isinstance(settings, Mapping) else None
        is_opted = isinstance(exts, list | tuple) and any(
            isinstance(item, str) and bool(item.strip()) for item in exts
        )
        if not is_opted:
            rejection_detail = "not_opted"
        else:
            existing_root = await asyncio.to_thread(
                assoc_getter, root_id, native_epoch, root_native_session_id
            )
            has_matching_root = (
                isinstance(existing_root, Mapping)
                and existing_root.get("parent_native_session_id") is None
                and existing_root.get("context_generation") == context_generation
            )
            if isinstance(existing_root, Mapping) and not has_matching_root:
                rejection_detail = "root_association_cg_mismatch"
            else:
                effective_released_origins = released_origins
                if effective_released_origins is None:
                    released_getter = getattr(
                        conversation_store, "list_released_session_action_origins", None
                    )
                    if callable(released_getter):
                        raw_released = await asyncio.to_thread(released_getter, root_id)
                        if isinstance(raw_released, Mapping):
                            effective_released_origins = raw_released
                has_prior_origin = _has_same_session_prior_origin(
                    active_origins,
                    workspace_id=current_workspace_id(),
                    root_id=root_id,
                    context_generation=context_generation,
                    credential_principal=credential_principal,
                    released_origins=effective_released_origins,
                )
                allowed, mode_or_detail = await asyncio.to_thread(
                    _is_admitted_historical_report_epoch,
                    conversation_store,
                    root_id,
                    journal_id,
                    epoch_ordinal,
                    native_epoch,
                    credential_principal=credential_principal,
                    has_matching_root=has_matching_root,
                    has_same_session_prior_origin=has_prior_origin,
                )
                if allowed:
                    _logger.info(
                        "Allowing historical ACP report tail (%s) for opted root epoch: "
                        "session=%s kind=%s native_epoch=%s runner_id=%s report_cg=%s",
                        mode_or_detail,
                        root_id,
                        kind,
                        native_epoch,
                        runner_id,
                        _cg_prefix(context_generation),
                        extra={"session_id": root_id},
                    )
                    return True
                rejection_detail = mode_or_detail

    log_report_ctx_403(
        "unbound_context_generation",
        conv,
        report,
        trusted_context_generations,
        detail=rejection_detail,
    )
    return False


def latest_root_acp_session_id(
    session: Any,
    assoc_model: Any,
    workspace_id: int,
    root_conversation_id: str,
) -> str | None:
    """Return the latest persisted root native ACP ``sessionId`` for *root_conversation_id*."""
    from sqlalchemy import select

    return session.scalar(
        select(assoc_model.native_session_id)
        .where(
            assoc_model.workspace_id == workspace_id,
            assoc_model.root_conversation_id == root_conversation_id,
            assoc_model.parent_native_session_id.is_(None),
        )
        .order_by(
            assoc_model.last_reported_at.desc(),
            assoc_model.state_observed_at.desc(),
            assoc_model.native_epoch.desc(),
            assoc_model.native_session_id.desc(),
        )
        .limit(1)
    )


def idle(app: Any, process_manager: Any, active_turns: Mapping[str, Any]) -> Any:
    """Install ``AcpExtensionIdleLeaseManager`` on *app* and return it."""
    from omnigent.runner.acp_extension_idle import AcpExtensionIdleLeaseManager

    mgr = AcpExtensionIdleLeaseManager(
        process_manager=process_manager,
        is_turn_active=lambda sid: (
            sid in active_turns
            or (process_manager is not None and process_manager.has_active_turn(sid))
        ),
    )
    app.state.acp_extension_idle = mgr
    return mgr


def elicit(app: Any, session_event_queues: Any) -> Any:
    """Install the ACP elicitation reconnect ledger on *app* and return it."""
    import omnigent.runner.acp_elicitation_ledger as _acp_ledger

    return _acp_ledger.install(app, session_event_queues)


class InitSessionLostError(Exception):
    """Fatal opted ACP startup failure raised from runner session init."""

    def __init__(self, payload: dict[str, str]) -> None:
        self.payload = payload
        super().__init__(
            payload.get("detail") or payload.get("error") or "acp_extension_session_lost"
        )
