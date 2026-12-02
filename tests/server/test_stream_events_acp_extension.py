"""Unit tests for SessionAcpExtensionEvent in ServerStreamEvent."""

from __future__ import annotations

import pytest
from pydantic import TypeAdapter, ValidationError

from omnigent.server.routes._sessions.common import CLIENT_SESSION_EVENT_TYPES
from omnigent.server.schemas import (
    ServerStreamEvent,
    SessionAcpExtensionEvent,
    is_known_event,
)

_ADAPTER: TypeAdapter[ServerStreamEvent] = TypeAdapter(ServerStreamEvent)


def test_session_acp_extension_event_roundtrip_and_invariants() -> None:
    assert is_known_event("session.acp_extension")
    # CI-1: server-authored only; never client-postable.
    assert "session.acp_extension" not in CLIENT_SESSION_EVENT_TYPES
    # B4: explicitly no epoch field.
    assert "epoch" not in SessionAcpExtensionEvent.model_fields

    payload = {
        "type": "session.acp_extension",
        "conversation_id": "conv_root_1",
        "key": "com.example/demo/run_state",
        "seq": 42,
        "value": {"phase": "plan", "note": None, "nested": {"x": None}},
    }
    parsed = _ADAPTER.validate_python(payload)
    assert isinstance(parsed, SessionAcpExtensionEvent)
    assert parsed.model_dump(exclude={"sequence_number"}) == payload

    # seq >= 1 constraint enforced.
    with pytest.raises(ValidationError):
        _ADAPTER.validate_python({**payload, "seq": 0})
