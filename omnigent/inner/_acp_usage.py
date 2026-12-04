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


def extract_result_usage(result: Mapping[str, Any]) -> dict[str, Any] | None:
    """Map an ACP ``session/prompt`` ``result.usage`` dict to Omnigent usage keys.

    Reads camelCase token counters (``inputTokens``, ``outputTokens``,
    ``totalTokens``, ``cachedReadTokens``, ``cachedWriteTokens``) and optional
    authoritative USD cost (``costUsd`` or ``cost: {amount, currency: "USD"}``).
    Returns ``None`` when no recognized usage field is present.
    """
    usage = result.get("usage")
    if not isinstance(usage, Mapping):
        return None
    out: dict[str, Any] = {}
    for acp_key, omni_key in _ACP_TOKEN_KEYS:
        value = usage.get(acp_key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            out[omni_key] = value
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
        self._last_reported_cost_usd: float | None = None
        self._pending_cost_usd: float | None = None
        self._context_observed_this_turn: bool = False

    def reset(self) -> None:
        """Clear all per-session usage observations on session reset/restart."""
        self.context_window = None
        self.context_used = None
        self._last_reported_cost_usd = None
        self._pending_cost_usd = None
        self._context_observed_this_turn = False

    def observe_usage_update(self, update: Mapping[str, Any]) -> int | None:
        """Record ``size``, ``used``, and optional cumulative USD ``cost``."""
        size = update.get("size")
        if isinstance(size, int) and not isinstance(size, bool) and size > 0:
            self.context_window = size
        used = update.get("used")
        if isinstance(used, int) and not isinstance(used, bool) and used >= 0:
            self.context_used = used
            self._context_observed_this_turn = True
        cost = extract_usd_cost(update.get("cost"))
        if cost is not None:
            self._pending_cost_usd = cost
        return self.context_window

    def finalize_turn_usage(
        self,
        result: Mapping[str, Any],
        base_usage: dict[str, Any] | None = None,
        active_model: str | None = None,
    ) -> dict[str, Any] | None:
        """Compose the turn's usage dict from ``result.usage`` and ``usage_update``.

        Converts cumulative USD cost from ``usage_update`` into a non-negative
        per-turn delta when ``result.usage`` does not already carry an explicit
        cost, while always advancing the cumulative baseline so subsequent turns
        never double-count prior spend.
        """
        extracted = extract_result_usage(result)
        usage: dict[str, Any] | None
        if base_usage is not None:
            merged = dict(base_usage)
            if extracted is not None and "cost_usd" in extracted and "cost_usd" not in merged:
                merged["cost_usd"] = extracted["cost_usd"]
            usage = merged
        else:
            usage = extracted
        cost_delta: float | None = None
        if self._pending_cost_usd is not None:
            observed = self._pending_cost_usd
            self._pending_cost_usd = None
            prev = self._last_reported_cost_usd or 0.0
            self._last_reported_cost_usd = observed
            if observed >= prev:
                cost_delta = observed - prev

        context_observed = self._context_observed_this_turn
        self._context_observed_this_turn = False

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
