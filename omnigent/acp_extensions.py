"""Generic ACP extension namespace grammar, filtering, and host-report helpers.

Pure module shared across onboarding config, host frames, server validation,
runner forwarding, and executor negotiation. Imports nothing from ``server/`` or
``inner/``.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from omnigent.onboarding.acp_auth import AcpAgentEntry

_logger = logging.getLogger(__name__)

NAMESPACE_ENTRY_RE = re.compile(r"^[a-z0-9]+(\.[a-z0-9-]+)+(/[a-z0-9_-]+)+@[1-9][0-9]{0,3}$")
MAX_ENTRIES = 8
RELAY_API_VERSION = 1
RELAY_META_KEY = "ai.omnigent/extensionRelay"
EXTENSION_RELAY_FEATURE = "acp-extension-relay-v1"
RELAY_KILL_SWITCH_ENV = "OMNIGENT_ACP_EXTENSION_RELAY"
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


def merge_prompt_meta(
    base: dict[str, Any], client_meta: object, namespaces: Iterable[str]
) -> dict[str, Any]:
    """Merge namespace-filtered *client_meta* under *base* (Omnigent keys win)."""
    merged: dict[str, Any] = {}
    filtered = filter_meta(client_meta, namespaces)
    if filtered:
        merged.update(filtered)
    merged.update(base)
    return merged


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


def parse_host_report_lists(raw: object) -> dict[str, list[str]] | None:
    """Tolerantly parse a host report as ``dict[str, list[str]]`` (or ``None``)."""
    parsed = parse_host_report(raw)
    return {harness: list(entries) for harness, entries in parsed.items()} if parsed else None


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
