"""ACP usage extraction and per-session ``usage_update`` tracking helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

_ACP_TOKEN_KEYS: tuple[tuple[str, str], ...] = (
    ("inputTokens", "input_tokens"),
    ("outputTokens", "output_tokens"),
    ("totalTokens", "total_tokens"),
    ("cachedReadTokens", "cache_read_input_tokens"),
    ("cachedWriteTokens", "cache_creation_input_tokens"),
)


def _is_opted_in(policy: Any) -> bool:
    """Return True when the ACP session opted in to negotiated extensions."""
    return bool(policy is not None and getattr(policy, "grants", None))


def _valid_usd_amount(value: object) -> float | None:
    """Return a finite non-negative non-bool float, or ``None``."""
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    ):
        return float(value)
    return None


def extract_usd_cost(raw_cost: object) -> float | None:
    """Extract a USD amount from an ACP ``{amount, currency}`` cost object."""
    if not isinstance(raw_cost, Mapping):
        return None
    currency = raw_cost.get("currency")
    if not isinstance(currency, str) or currency.strip().upper() != "USD":
        return None
    return _valid_usd_amount(raw_cost.get("amount"))


def _extract_token_counts(mapping: Mapping[str, Any]) -> dict[str, int]:
    """Extract validated non-negative integer ACP token counters from *mapping*."""
    out: dict[str, int] = {}
    for acp_key, omni_key in _ACP_TOKEN_KEYS:
        value = mapping.get(acp_key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            out[omni_key] = value
    return out


def _extract_meta_usage_tokens(
    meta: Mapping[str, Any],
    *,
    grants: tuple[Any, ...] = (),
) -> dict[str, int]:
    """Extract cumulative ACP token counters from a ``usage_update._meta`` mapping.

    Checks ``usage`` / ``tokens`` keys first, then keys scoped to granted
    extension namespaces (``<ns>/usage``, ``<ns>.usage``, and
    ``<domain>.usage``), and finally any namespaced ``*.usage`` or
    ``*/usage`` extension mapping carrying recognized ACP token counters.
    """
    for direct_key in ("usage", "tokens"):
        nested = meta.get(direct_key)
        if isinstance(nested, Mapping):
            tokens = _extract_token_counts(nested)
            if tokens:
                return tokens
    for grant in grants:
        namespace = getattr(grant, "namespace", None)
        if not isinstance(namespace, str) or not namespace:
            continue
        domain = namespace.split("/", 1)[0]
        for candidate in (f"{namespace}/usage", f"{namespace}.usage", f"{domain}.usage"):
            nested = meta.get(candidate)
            if isinstance(nested, Mapping):
                tokens = _extract_token_counts(nested)
                if tokens:
                    return tokens
    for key, value in meta.items():
        if (
            isinstance(key, str)
            and key.endswith((".usage", "/usage"))
            and isinstance(value, Mapping)
        ):
            tokens = _extract_token_counts(value)
            if tokens:
                return tokens
    return {}


def _extract_update_tokens(
    update: Mapping[str, Any],
    *,
    grants: tuple[Any, ...] = (),
) -> dict[str, int]:
    """Extract cumulative token counters from a ``usage_update`` payload.

    Accepts top-level camelCase ACP token keys first, then nested ``usage``
    or ``tokens`` mappings, and finally namespaced usage mappings under
    ``_meta``.
    """
    tokens = _extract_token_counts(update)
    if tokens:
        return tokens
    for nested_key in ("usage", "tokens"):
        nested = update.get(nested_key)
        if isinstance(nested, Mapping):
            tokens = _extract_token_counts(nested)
            if tokens:
                return tokens
    meta = update.get("_meta")
    if isinstance(meta, Mapping):
        return _extract_meta_usage_tokens(meta, grants=grants)
    return {}


def _extract_update_cost(update: Mapping[str, Any]) -> float | None:
    """Extract a cumulative USD cost from a ``usage_update`` payload."""
    cost = extract_usd_cost(update.get("cost"))
    if cost is not None:
        return cost
    cost = _valid_usd_amount(update.get("costUsd"))
    if cost is not None:
        return cost
    for nested_key in ("usage", "tokens"):
        nested = update.get(nested_key)
        if isinstance(nested, Mapping):
            cost = _valid_usd_amount(nested.get("costUsd"))
            if cost is None:
                cost = extract_usd_cost(nested.get("cost"))
            if cost is not None:
                return cost
    return None


def extract_result_usage(
    result: Mapping[str, Any],
    *,
    include_cost: bool = True,
) -> dict[str, Any] | None:
    """Map an ACP ``session/prompt`` ``result.usage`` dict to Omnigent usage keys.

    Reads camelCase token counters (``inputTokens``, ``outputTokens``,
    ``totalTokens``, ``cachedReadTokens``, ``cachedWriteTokens``) and optional
    authoritative USD cost (``costUsd`` or ``cost: {amount, currency: "USD"}``)
    when ``include_cost`` is enabled. Returns ``None`` when no recognized usage
    field is present.
    """
    usage = result.get("usage")
    if not isinstance(usage, Mapping):
        return None
    out: dict[str, Any] = dict(_extract_token_counts(usage))
    if include_cost:
        explicit_cost = _valid_usd_amount(usage.get("costUsd"))
        if explicit_cost is None:
            explicit_cost = extract_usd_cost(usage.get("cost"))
        if explicit_cost is not None:
            out["cost_usd"] = explicit_cost
    return out or None


class AcpUsageTracker:
    """Tracks ACP ``usage_update`` context fill, window, tokens, and cumulative USD cost."""

    def __init__(self) -> None:
        self.context_window: int | None = None
        self.context_used: int | None = None
        self._accounted_cost_usd: float = 0.0
        self._pending_cost_usd: float | None = None
        self._accounted_tokens: dict[str, int] = {}
        self._pending_tokens: dict[str, int] = {}
        self._emitted_cost_usd: float | None = None
        self._emitted_tokens: dict[str, int] = {}
        self._context_observed_this_turn: bool = False
        self._last_emitted_mid_turn: dict[str, Any] | None = None

    @property
    def last_emitted_mid_turn(self) -> dict[str, Any] | None:
        """Return a copy of the last mid-turn usage snapshot emitted for the active turn."""
        return None if self._last_emitted_mid_turn is None else dict(self._last_emitted_mid_turn)

    def reset(self) -> None:
        """Clear all per-session usage observations on session reset/restart."""
        self.context_window = None
        self.context_used = None
        self._accounted_cost_usd = 0.0
        self._pending_cost_usd = None
        self._accounted_tokens.clear()
        self._pending_tokens.clear()
        self._emitted_cost_usd = None
        self._emitted_tokens.clear()
        self._context_observed_this_turn = False
        self._last_emitted_mid_turn = None

    def observe_usage_update(
        self,
        update: Mapping[str, Any],
        policy: Any = None,
        *,
        active_model: str | None = None,
    ) -> dict[str, Any] | None:
        """Record ``size`` for all sessions and return a turn-so-far snapshot for opted ones."""
        updated = False
        size = update.get("size")
        if isinstance(size, int) and not isinstance(size, bool) and size > 0:
            self.context_window = size
            updated = True
        if not _is_opted_in(policy):
            return None

        used = update.get("used")
        if isinstance(used, int) and not isinstance(used, bool) and used >= 0:
            self.context_used = used
            self._context_observed_this_turn = True
            updated = True

        cost = _extract_update_cost(update)
        if cost is not None:
            self._pending_cost_usd = cost
            updated = True

        raw_grants = getattr(policy, "grants", ())
        grants = tuple(raw_grants) if isinstance(raw_grants, (tuple, list)) else ()
        observed_tokens = _extract_update_tokens(update, grants=grants)
        if observed_tokens:
            self._pending_tokens.update(observed_tokens)
            updated = True

        if not updated:
            return None

        snapshot: dict[str, Any] = {}
        for _, omni_key in _ACP_TOKEN_KEYS:
            pending_tok = self._pending_tokens.get(omni_key)
            if pending_tok is None:
                continue
            baseline_tok = self._accounted_tokens.get(omni_key, 0)
            if pending_tok > baseline_tok:
                snapshot[omni_key] = pending_tok - baseline_tok

        if (
            self._pending_cost_usd is not None
            and self._pending_cost_usd >= self._accounted_cost_usd
        ):
            cost_delta = self._pending_cost_usd - self._accounted_cost_usd
            if cost_delta > 0.0 or (
                self._pending_cost_usd == 0.0 and self._accounted_cost_usd == 0.0
            ):
                snapshot["cost_usd"] = cost_delta

        if self.context_used is not None and self._context_observed_this_turn:
            snapshot["context_tokens"] = self.context_used
        if self.context_window is not None:
            snapshot["context_window"] = self.context_window
        if not snapshot:
            return None
        if active_model:
            snapshot["model"] = active_model
        if snapshot == self._last_emitted_mid_turn:
            return None
        self._last_emitted_mid_turn = dict(snapshot)
        if "cost_usd" in snapshot and self._pending_cost_usd is not None:
            self._emitted_cost_usd = self._pending_cost_usd
        for _, omni_key in _ACP_TOKEN_KEYS:
            if omni_key in snapshot and omni_key in self._pending_tokens:
                self._emitted_tokens[omni_key] = self._pending_tokens[omni_key]
        return snapshot

    def commit_aborted_turn(self) -> None:
        """Advance baselines only through mid-turn usage actually emitted before abort."""
        if self._emitted_cost_usd is not None:
            self._accounted_cost_usd = max(self._accounted_cost_usd, self._emitted_cost_usd)
        for omni_key, emitted_tok in self._emitted_tokens.items():
            prev = self._accounted_tokens.get(omni_key, 0)
            if emitted_tok > prev:
                self._accounted_tokens[omni_key] = emitted_tok
        self._pending_cost_usd = None
        self._pending_tokens.clear()
        self._emitted_cost_usd = None
        self._emitted_tokens.clear()
        self._context_observed_this_turn = False
        self._last_emitted_mid_turn = None

    def finalize_turn(
        self,
        result: Mapping[str, Any],
        active_model: str | None = None,
        policy: Any = None,
    ) -> dict[str, Any] | None:
        """Compose the turn's usage dict from ``result.usage`` and ``usage_update``.

        Non-opted sessions preserve legacy accounting: only ``result.usage`` token
        counters (plus ``active_model`` when known) are returned. Opted sessions
        additionally fold in ``usage_update`` context fill/window and reconcile
        explicit ``result.usage`` tokens and USD cost with cumulative
        ``usage_update`` totals so mixed-source turns never double-count spend.
        """
        opted = _is_opted_in(policy)
        usage = extract_result_usage(result, include_cost=opted)
        if not opted:
            self._pending_cost_usd = None
            self._pending_tokens.clear()
            self._emitted_cost_usd = None
            self._emitted_tokens.clear()
            self._context_observed_this_turn = False
            self._last_emitted_mid_turn = None
            if usage is not None and active_model and "model" not in usage:
                usage["model"] = active_model
            return usage

        observed_cost = self._pending_cost_usd
        self._pending_cost_usd = None
        observed_tokens = dict(self._pending_tokens)
        self._pending_tokens.clear()
        context_observed = self._context_observed_this_turn
        self._context_observed_this_turn = False
        self._emitted_cost_usd = None
        self._emitted_tokens.clear()
        self._last_emitted_mid_turn = None

        explicit_cost = usage.get("cost_usd") if usage is not None else None
        cost_delta: float | None = None
        if isinstance(explicit_cost, float):
            # Reconcile accounted spend so any later cumulative usage_update
            # emits only the remaining delta above what this turn already billed.
            accounted = self._accounted_cost_usd + explicit_cost
            if observed_cost is not None:
                accounted = max(accounted, observed_cost)
            self._accounted_cost_usd = accounted
        elif observed_cost is not None:
            if observed_cost >= self._accounted_cost_usd:
                cost_delta = observed_cost - self._accounted_cost_usd
                self._accounted_cost_usd = observed_cost

        token_deltas: dict[str, int] = {}
        for _, omni_key in _ACP_TOKEN_KEYS:
            explicit_tok = usage.get(omni_key) if usage is not None else None
            observed_tok = observed_tokens.get(omni_key)
            prev_accounted = self._accounted_tokens.get(omni_key, 0)
            if isinstance(explicit_tok, int):
                accounted_tok = prev_accounted + explicit_tok
                if observed_tok is not None:
                    accounted_tok = max(accounted_tok, observed_tok)
                self._accounted_tokens[omni_key] = accounted_tok
            elif observed_tok is not None and observed_tok >= prev_accounted:
                delta_tok = observed_tok - prev_accounted
                if delta_tok > 0:
                    token_deltas[omni_key] = delta_tok
                self._accounted_tokens[omni_key] = observed_tok

        if usage is None:
            if cost_delta is None and not token_deltas and not context_observed:
                return None
            usage = {}

        for omni_key, delta_tok in token_deltas.items():
            if omni_key not in usage:
                usage[omni_key] = delta_tok
        if "cost_usd" not in usage and cost_delta is not None:
            usage["cost_usd"] = cost_delta
        if self.context_used is not None and "context_tokens" not in usage:
            usage["context_tokens"] = self.context_used
        if self.context_window is not None and "context_window" not in usage:
            usage["context_window"] = self.context_window
        if active_model and "model" not in usage:
            usage["model"] = active_model
        return usage or None
