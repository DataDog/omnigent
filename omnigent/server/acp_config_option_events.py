"""Publish live ``session.acp_config_options`` SSE events for ACP-observed sessions."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Literal, cast

from omnigent.runtime import session_stream
from omnigent.server.acp_session_settings import AcpSessionSettings
from omnigent.server.schemas import SessionAcpConfigOptionsEvent
from omnigent.stores import ConversationStore

_ConfigOptionsSource = Literal["session_new", "set_config_option", "agent_update"]
_ConfigOptionOutcome = Literal[
    "applied",
    "already_set",
    "unknown_option",
    "unknown_value",
    "rejected",
]
_VALID_SOURCES = frozenset({"session_new", "set_config_option", "agent_update"})
_VALID_OUTCOMES = frozenset(
    {"applied", "already_set", "unknown_option", "unknown_value", "rejected"}
)


async def publish_config_option_events(
    conversation_store: ConversationStore,
    conversation_id: str,
    operation_observation: object,
) -> bool:
    """Publish ``session.acp_config_options`` when a root patch updates config options."""
    if not isinstance(operation_observation, Mapping):
        return False
    raw_options = operation_observation.get("config_options")
    source = operation_observation.get("config_options_source")
    if (
        not isinstance(raw_options, list)
        or not isinstance(source, str)
        or source not in _VALID_SOURCES
    ):
        return False
    raw_settings = await asyncio.to_thread(
        conversation_store.get_acp_session_settings, conversation_id
    )
    settings = AcpSessionSettings.from_dict(raw_settings)
    if settings is None or not settings.is_observed:
        return False
    results: dict[str, _ConfigOptionOutcome] | None = None
    if source == "set_config_option":
        raw_results = operation_observation.get("config_option_results")
        if isinstance(raw_results, Mapping):
            results = {
                str(key): cast(_ConfigOptionOutcome, val)
                for key, val in raw_results.items()
                if isinstance(key, str) and isinstance(val, str) and val in _VALID_OUTCOMES
            }
    event = SessionAcpConfigOptionsEvent(
        type="session.acp_config_options",
        conversation_id=conversation_id,
        source=cast(_ConfigOptionsSource, source),
        config_options=[dict(opt) if isinstance(opt, Mapping) else opt for opt in raw_options],
        results=results,
    )
    session_stream.publish(conversation_id, event.model_dump(exclude_none=True))
    return True
