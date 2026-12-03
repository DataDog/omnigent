"""Runner-side reconnect ledger for pending ACP form-elicitation cards.

Tracks live ``response.elicitation_request`` events whose ``elicitation_id``
starts with ``elicit_acp_`` so that a server restart / tunnel reconnect can
republish open cards verbatim and repopulate the server in-memory pending
index without disturbing non-ACP policy or MCP elicitations.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from typing import Any

from omnigent.inner.acp_elicitation_bridge import ELICITATION_ID_PREFIX

_TURN_TERMINAL_EVENT_TYPES = frozenset(
    {
        "response.completed",
        "response.failed",
        "response.incomplete",
        "response.cancelled",
    }
)


class AcpElicitationLedger:
    """In-memory runner ledger of unsettled ``elicit_acp_*`` cards."""

    def __init__(self) -> None:
        self._by_session: dict[str, dict[str, dict[str, Any]]] = {}

    def observe(self, session_id: str, event: Mapping[str, Any]) -> None:
        """Record open ACP elicitation cards and drop them on resolution or turn end."""
        ev_type = event.get("type")
        if ev_type == "response.elicitation_request":
            elicitation_id = event.get("elicitation_id")
            if isinstance(elicitation_id, str) and elicitation_id.startswith(
                ELICITATION_ID_PREFIX
            ):
                self._by_session.setdefault(session_id, {})[elicitation_id] = copy.deepcopy(
                    dict(event)
                )
            return
        if ev_type == "response.elicitation_resolved":
            elicitation_id = event.get("elicitation_id")
            if isinstance(elicitation_id, str):
                session_cards = self._by_session.get(session_id)
                if session_cards is not None:
                    session_cards.pop(elicitation_id, None)
                    if not session_cards:
                        self._by_session.pop(session_id, None)
            return
        if ev_type in _TURN_TERMINAL_EVENT_TYPES:
            self._by_session.pop(session_id, None)

    def pending(self, session_id: str | None = None) -> list[tuple[str, dict[str, Any]]]:
        """Return deep copies of pending ``(session_id, event)`` pairs."""
        if session_id is not None:
            session_cards = self._by_session.get(session_id)
            if not session_cards:
                return []
            return [(session_id, copy.deepcopy(event)) for event in session_cards.values()]
        return [
            (sid, copy.deepcopy(event))
            for sid, cards in self._by_session.items()
            for event in cards.values()
        ]

    def republish(self, publish: Callable[[str, Mapping[str, Any]], None]) -> int:
        """Re-emit every pending ACP elicitation card verbatim and return the count."""
        entries = self.pending()
        for sid, event in entries:
            publish(sid, event)
        return len(entries)


def install_acp_elicitation_ledger(app: Any) -> AcpElicitationLedger:
    """Create and attach an :class:`AcpElicitationLedger` to *app.state*."""
    ledger = AcpElicitationLedger()
    app.state.acp_elicitation_ledger = ledger
    return ledger


install = install_acp_elicitation_ledger

__all__ = [
    "AcpElicitationLedger",
    "install",
    "install_acp_elicitation_ledger",
]
