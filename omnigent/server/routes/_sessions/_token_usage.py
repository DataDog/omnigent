"""Flat session token-usage projection and ``session.usage`` payload helpers."""

from __future__ import annotations

import math
from typing import Any

from omnigent.server.routes._sessions.common import _MODEL_TOKEN_KEYS
from omnigent.server.schemas import ModelUsage


def _priced_cost(usage: dict[str, Any]) -> float | None:
    """Return ``total_cost_usd`` as a finite float when priced, else ``None``."""
    if "total_cost_usd" not in usage:
        return None
    raw = usage["total_cost_usd"]
    if isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _token_usage_for_display(usage: dict[str, Any]) -> ModelUsage | None:
    """
    Project the flat (model-independent) usage counters into :class:`ModelUsage`.

    The per-model view (:func:`_usage_by_model_for_display`) only exists when
    a turn's model is known, and ``total_cost_usd`` only when it was priced.
    Harnesses that report token counts without a model (such as generic ACP
    agents) would otherwise have recorded tokens with no way to read them back.
    This exposes the flat subtree totals regardless of model.

    :param usage: A subtree-summed usage dict, e.g.
        ``{"input_tokens": 1200, "output_tokens": 340, "total_tokens": 1540}``.
    :returns: The flat totals (``total_cost_usd`` only when priced), or
        ``None`` when no token counter was recorded.
    """
    fields: dict[str, Any] = {}
    for key in _MODEL_TOKEN_KEYS:
        value = usage.get(key)
        if value is None or isinstance(value, bool):
            continue
        try:
            fields[key] = int(value)
        except (TypeError, ValueError):
            continue
    if not any(fields.values()):
        return None
    cost = _priced_cost(usage)
    if cost is not None:
        fields["total_cost_usd"] = cost
    return ModelUsage(**fields)


def _valid_provider_cost_usd(usage_obj: dict[str, Any]) -> float | None:
    """Return an authoritative non-negative finite ``cost_usd``, or ``None``."""
    raw = usage_obj.get("cost_usd")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
        if raw >= 0:
            return float(raw)
    return None


def _explicit_context_window(resp_usage: dict[str, Any]) -> int | None:
    """Return a positive non-bool integer ``context_window``, or ``None``."""
    raw = resp_usage.get("context_window")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return raw
    return None


def _valid_context_tokens(resp_usage: dict[str, Any]) -> int | None:
    """Return a non-negative non-bool integer ``context_tokens``, or ``None``."""
    raw = resp_usage.get("context_tokens")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    return None
