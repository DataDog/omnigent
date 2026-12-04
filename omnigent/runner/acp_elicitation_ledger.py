"""Runner-side reconnect ledger for pending ACP form-elicitation cards.

Tracks live ``response.elicitation_request`` events whose ``elicitation_id``
starts with ``elicit_acp_`` so that a server restart / tunnel reconnect can
republish open cards verbatim and repopulate the server in-memory pending
index without disturbing non-ACP policy or MCP elicitations. Guards session
event queues so stale ``elicit_acp_*`` request frames cannot be re-queued or
delivered after their card has resolved or its turn has ended.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
from collections.abc import Callable, Mapping, MutableMapping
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
_GUARDED_ATTR = "_acp_elicitation_ledger_guarded"
_ACTIVE_LEDGER_ATTR = "_acp_elicitation_active_ledger"


def _acp_request_id(event: Any) -> str | None:
    if not isinstance(event, Mapping):
        return None
    if event.get("type") != "response.elicitation_request":
        return None
    elicitation_id = event.get("elicitation_id")
    if isinstance(elicitation_id, str) and elicitation_id.startswith(ELICITATION_ID_PREFIX):
        return elicitation_id
    return None


class AcpElicitationLedger:
    """In-memory runner ledger of unsettled ``elicit_acp_*`` cards."""

    def __init__(
        self,
        session_event_queues: MutableMapping[str, asyncio.Queue[Any]] | None = None,
    ) -> None:
        self._by_session: dict[str, dict[str, dict[str, Any]]] = {}
        self._session_event_queues = session_event_queues

    def is_pending(self, session_id: str, elicitation_id: str) -> bool:
        """Return True iff *elicitation_id* is still unsettled for *session_id*."""
        session_cards = self._by_session.get(session_id)
        return session_cards is not None and elicitation_id in session_cards

    def is_stale_acp_request(self, session_id: str, event: Any) -> bool:
        """Return True for an ``elicit_acp_*`` request frame whose card already settled."""
        elicitation_id = _acp_request_id(event)
        if elicitation_id is None:
            return False
        return not self.is_pending(session_id, elicitation_id)

    def _guard_session_queue(self, session_id: str) -> None:
        queues = self._session_event_queues
        if queues is None:
            return
        queue = queues.get(session_id)
        if queue is None:
            queue = asyncio.Queue()
            queues[session_id] = queue
        setattr(queue, _ACTIVE_LEDGER_ATTR, self)
        if getattr(queue, _GUARDED_ATTR, False):
            return

        orig_put_nowait = queue.put_nowait
        orig_get = queue.get
        orig_get_nowait = queue.get_nowait

        def _is_stale(item: Any) -> bool:
            active = getattr(queue, _ACTIVE_LEDGER_ATTR, None)
            return isinstance(active, AcpElicitationLedger) and active.is_stale_acp_request(
                session_id, item
            )

        def _guarded_put_nowait(item: Any) -> None:
            if _is_stale(item):
                return
            orig_put_nowait(item)

        async def _guarded_get() -> Any:
            while True:
                try:
                    item = await orig_get()
                except asyncio.QueueEmpty:
                    continue
                if _is_stale(item):
                    continue
                return item

        def _guarded_get_nowait() -> Any:
            while True:
                item = orig_get_nowait()
                if _is_stale(item):
                    with contextlib.suppress(ValueError):
                        queue.task_done()
                    continue
                return item

        queue.put_nowait = _guarded_put_nowait  # type: ignore[method-assign]
        queue.get = _guarded_get  # type: ignore[method-assign]
        queue.get_nowait = _guarded_get_nowait  # type: ignore[method-assign]
        setattr(queue, _GUARDED_ATTR, True)

    def observe(self, session_id: str, event: Mapping[str, Any]) -> None:
        """Record open ACP elicitation cards and drop them on resolution or turn end."""
        ev_type = event.get("type")
        if ev_type == "response.elicitation_request":
            elicitation_id = _acp_request_id(event)
            if elicitation_id is not None:
                self._by_session.setdefault(session_id, {})[elicitation_id] = copy.deepcopy(
                    dict(event)
                )
                self._guard_session_queue(session_id)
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


def install_acp_elicitation_ledger(
    app: Any,
    session_event_queues: MutableMapping[str, asyncio.Queue[Any]] | None = None,
) -> AcpElicitationLedger:
    """Create and attach an :class:`AcpElicitationLedger` to *app.state*."""
    ledger = AcpElicitationLedger(session_event_queues)
    if session_event_queues is not None:
        for session_id in list(session_event_queues):
            ledger._guard_session_queue(session_id)
    app.state.acp_elicitation_ledger = ledger
    return ledger


install = install_acp_elicitation_ledger

__all__ = [
    "AcpElicitationLedger",
    "install",
    "install_acp_elicitation_ledger",
]
