"""Helpers for ACP ``model`` config options and live mid-session model overrides."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

logger = logging.getLogger(__name__)

_CONFIG_OPTION_MODEL = "model"


def extract_model_config_option(
    options: object,
    *,
    known_option_id: str | None = None,
) -> tuple[str | None, str | None, tuple[str, ...] | None]:
    """Extract ``(option_id, current_value, advertised_values)`` from ACP ``configOptions``.

    Precedence: an option literally named ``model``, then the first option with
    ``category == "model"``, then an option matching *known_option_id* (for
    partial echoes that omit ``category``). Supports both flat and grouped
    select options. Returns ``None`` for ``advertised_values`` when ``"options"``
    is absent so partial echoes do not erase previously advertised values.
    """
    if not isinstance(options, list):
        return None, None, None
    literal_match: dict[str, object] | None = None
    category_match: dict[str, object] | None = None
    known_match: dict[str, object] | None = None
    for opt in options:
        if not isinstance(opt, dict):
            continue
        opt_id = opt.get("id")
        if not isinstance(opt_id, str):
            continue
        if opt_id == _CONFIG_OPTION_MODEL:
            literal_match = opt
        elif category_match is None and opt.get("category") == _CONFIG_OPTION_MODEL:
            category_match = opt
        elif known_match is None and known_option_id is not None and opt_id == known_option_id:
            known_match = opt
    model_option = literal_match or category_match or known_match
    if model_option is None:
        return None, None, None
    option_id = model_option["id"]
    if not isinstance(option_id, str):
        return None, None, None
    raw_current = model_option.get("currentValue")
    current_value = raw_current if isinstance(raw_current, str) and raw_current else None
    if "options" not in model_option:
        return option_id, current_value, None
    raw_options = model_option.get("options")
    if not isinstance(raw_options, list):
        return option_id, current_value, None
    values: list[str] = []
    seen: set[str] = set()
    for item in raw_options:
        if not isinstance(item, dict):
            continue
        nested = item.get("options")
        entries = nested if isinstance(nested, list) else (item,)
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            val = entry.get("value")
            if isinstance(val, str) and val and val not in seen:
                seen.add(val)
                values.append(val)
    return option_id, current_value, tuple(values)


def check_advertised_model_pick(
    *,
    available: Sequence[str],
    advertised: Sequence[str],
    model: str,
    explicit_model: str | None,
    active_model: str | None,
) -> str | None:
    """Reject unadvertised model picks before the ``active_model`` no-op short-circuit."""
    if (
        not available
        and advertised
        and model not in advertised
        and (explicit_model is not None or model != active_model)
    ):
        return f"Model {model!r} is not in this ACP agent's advertised model options."
    return None


def resolve_model_switch_policy(
    *,
    available: Sequence[str],
    advertised: Sequence[str],
    opted: bool,
    has_picker: bool,
    has_prompted: bool,
    config_model: str | None,
    model: str,
) -> tuple[bool, bool, str | None]:
    """Return ``(strict, no_picker_check, fallback_active)`` for a live model switch.

    Fresh opted sessions without a model picker keep launch behavior on turn 1
    when using their configured launch model, while actual mid-session changes
    fail strictly without respawning.
    """
    is_mid_session_switch = has_prompted or (config_model is not None and model != config_model)
    strict = bool(available or advertised or (opted and (has_picker or is_mid_session_switch)))
    no_picker_check = bool(opted and not has_picker)
    fallback_active = model if (opted and not is_mid_session_switch) else None
    return strict, no_picker_check, fallback_active


def should_seed_launch_active_model(
    *,
    active_model: str | None,
    send_model_in_session_new: bool,
    config_model: str | None,
    available_models: Sequence[str],
    opted: bool,
    has_picker: bool,
) -> bool:
    """Return True only for fresh, opted, uncurated sessions without a model picker."""
    return bool(
        active_model is None
        and send_model_in_session_new
        and config_model
        and not available_models
        and opted
        and not has_picker
    )


def merge_config_options_for_observation(
    previous: list[dict[str, Any]] | None,
    incoming: object,
    *,
    preserve_unlisted: bool = False,
) -> list[dict[str, Any]] | None:
    """Merge partial ``configOptions`` echoes with prior option lists by option id.

    When ``preserve_unlisted`` is True (for ``session/set_config_option`` echoes
    that may omit unrelated options), prior entries whose ``id`` is absent from
    ``incoming`` are kept in place.
    """
    if not isinstance(incoming, list):
        return None
    prev_by_id: dict[str, dict[str, Any]] = {}
    if previous:
        for prev in previous:
            if isinstance(prev, dict):
                prev_id = prev.get("id")
                if isinstance(prev_id, str):
                    prev_by_id[prev_id] = prev
    incoming_by_id: dict[str, dict[str, Any]] = {}
    incoming_ordered: list[dict[str, Any]] = []
    for item in incoming:
        if not isinstance(item, dict):
            continue
        entry = dict(item)
        opt_id = entry.get("id")
        prev = prev_by_id.get(opt_id) if isinstance(opt_id, str) else None
        if prev is not None:
            for field in ("options", "category", "name", "description", "type"):
                if field not in entry and field in prev:
                    entry[field] = prev[field]
        if isinstance(opt_id, str):
            incoming_by_id[opt_id] = entry
        incoming_ordered.append(entry)
    if not preserve_unlisted or not previous:
        return incoming_ordered
    merged: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for prev in previous:
        if not isinstance(prev, dict):
            continue
        prev_id = prev.get("id")
        if isinstance(prev_id, str) and prev_id in incoming_by_id:
            merged.append(incoming_by_id[prev_id])
            seen_ids.add(prev_id)
        else:
            merged.append(dict(prev))
            if isinstance(prev_id, str):
                seen_ids.add(prev_id)
    for entry in incoming_ordered:
        opt_id = entry.get("id")
        if not isinstance(opt_id, str) or opt_id not in seen_ids:
            merged.append(entry)
    return merged


async def maybe_journal_root_config_options(
    port: Any,
    policy: Any,
    config_options: list[dict[str, Any]] | None,
    *,
    config_options_seq: int | None = None,
) -> None:
    """Publish a pre-merged root ``config_options`` snapshot for opted ACP sessions."""
    if config_options is None:
        return
    if policy is None or not getattr(policy, "grants", None):
        return
    if not port.report_identity_ready():
        return
    try:
        if config_options_seq is not None:
            await port.append_root_observation(
                {"config_options": config_options},
                latch_on_failure=False,
                config_options_seq=config_options_seq,
            )
        else:
            await port.append_root_observation(
                {"config_options": config_options}, latch_on_failure=False
            )
    except Exception:
        logger.debug("Could not journal ACP root config_options", exc_info=True)
