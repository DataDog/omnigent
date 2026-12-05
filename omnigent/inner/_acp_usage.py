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
    out: dict[str, Any] = {}
    for acp_key, omni_key in _ACP_TOKEN_KEYS:
        value = usage.get(acp_key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            out[omni_key] = value
    if include_cost:
        explicit_cost = _valid_usd_amount(usage.get("costUsd"))
        if explicit_cost is None:
            explicit_cost = extract_usd_cost(usage.get("cost"))
        if explicit_cost is not None:
            out["cost_usd"] = explicit_cost
    return out or None


class AcpUsageTracker:
    """Tracks ACP ``usage_update`` context fill, window, and cumulative USD cost."""

    def __init__(self) -> None:
        self.context_window: int | None = None
        self.context_used: int | None = None
        self._accounted_cost_usd: float = 0.0
        self._pending_cost_usd: float | None = None
        self._context_observed_this_turn: bool = False

    def reset(self) -> None:
        """Clear all per-session usage observations on session reset/restart."""
        self.context_window = None
        self.context_used = None
        self._accounted_cost_usd = 0.0
        self._pending_cost_usd = None
        self._context_observed_this_turn = False

    def observe_usage_update(
        self,
        update: Mapping[str, Any],
        policy: Any = None,
    ) -> int | None:
        """Record validated ``size`` for all sessions and cost/fill for opted sessions."""
        size = update.get("size")
        if isinstance(size, int) and not isinstance(size, bool) and size > 0:
            self.context_window = size
        if _is_opted_in(policy):
            used = update.get("used")
            if isinstance(used, int) and not isinstance(used, bool) and used >= 0:
                self.context_used = used
                self._context_observed_this_turn = True
            cost = extract_usd_cost(update.get("cost"))
            if cost is not None:
                self._pending_cost_usd = cost
        return self.context_window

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
        explicit ``result.usage`` USD cost with cumulative ``usage_update`` USD
        cost so mixed-source turns never double-count spend.
        """
        opted = _is_opted_in(policy)
        usage = extract_result_usage(result, include_cost=opted)
        if not opted:
            self._pending_cost_usd = None
            self._context_observed_this_turn = False
            if usage is not None and active_model and "model" not in usage:
                usage["model"] = active_model
            return usage

        observed = self._pending_cost_usd
        self._pending_cost_usd = None
        context_observed = self._context_observed_this_turn
        self._context_observed_this_turn = False

        explicit_cost = usage.get("cost_usd") if usage is not None else None
        cost_delta: float | None = None
        if isinstance(explicit_cost, float):
            # Reconcile accounted spend so any later cumulative usage_update
            # emits only the remaining delta above what this turn already billed.
            accounted = self._accounted_cost_usd + explicit_cost
            if observed is not None:
                accounted = max(accounted, observed)
            self._accounted_cost_usd = accounted
        elif observed is not None:
            if observed >= self._accounted_cost_usd:
                cost_delta = observed - self._accounted_cost_usd
                self._accounted_cost_usd = observed

        if usage is None:
            if cost_delta is None and not context_observed:
                return None
            usage = {}

        if "cost_usd" not in usage and cost_delta is not None:
            usage["cost_usd"] = cost_delta
        if self.context_used is not None and "context_tokens" not in usage:
            usage["context_tokens"] = self.context_used
        if self.context_window is not None and "context_window" not in usage:
            usage["context_window"] = self.context_window
        if active_model and "model" not in usage:
            usage["model"] = active_model
        return usage or None
