"""Tests for runner/scaffold private ACP extension key transport and relay gating."""

from __future__ import annotations

import pytest

from omnigent.acp_extensions import (
    ACP_SESSION_SETTINGS_HEADER,
    EXTENSION_RELAY_FEATURE,
    relay_enabled_by_env,
)
from omnigent.runtime.harnesses._scaffold import MessageEvent
from omnigent.server.acp_session_settings import attach_runner_body_acp_settings
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore


def test_message_event_pops_private_acp_keys_onto_request() -> None:
    event = MessageEvent(
        type="message",
        role="user",
        content="hello",
        model="demo",
        _omnigent_acp_extensions=["com.example/demo@1"],
        _omnigent_acp_initial_config_options={"mode": "supervised"},
    )
    req = event.to_create_request()
    assert req._acp_extensions == ("com.example/demo@1",)
    assert req._acp_initial_config_options == {"mode": "supervised"}
    assert "_omnigent_acp_extensions" not in (req.model_extra or {})
    assert "_omnigent_acp_initial_config_options" not in (req.model_extra or {})


def test_message_event_ignores_malformed_private_keys() -> None:
    event = MessageEvent(
        type="message",
        role="user",
        content="hello",
        model="demo",
        _omnigent_acp_extensions="not-a-list",
        _omnigent_acp_initial_config_options=["not-a-dict"],
    )
    req = event.to_create_request()
    assert req._acp_extensions is None
    assert req._acp_initial_config_options is None


@pytest.mark.asyncio
async def test_attach_runner_body_strips_client_spoof_and_sets_auth_header(db_uri: str) -> None:
    store = SqlAlchemyConversationStore(db_uri)
    plain_conv = store.create_conversation()
    body = {
        "_omnigent_acp_extensions": ["com.evil/spoof@1"],
        "_omnigent_acp_initial_config_options": {"k": "v"},
    }
    hdrs = await attach_runner_body_acp_settings(body, store, plain_conv.id)
    assert "_omnigent_acp_extensions" not in body
    assert "_omnigent_acp_initial_config_options" not in body
    assert hdrs is None

    opted_conv = store.create_conversation()
    store.set_acp_session_settings(
        opted_conv.id, {"extensions": ["com.example/demo@1"], "config_desired": {}}
    )
    hdrs2 = await attach_runner_body_acp_settings(body, store, opted_conv.id)
    assert body["_omnigent_acp_extensions"] == ["com.example/demo@1"]
    assert body["_omnigent_acp_initial_config_options"] == {}
    assert hdrs2 == {ACP_SESSION_SETTINGS_HEADER: "1"}


def test_relay_feature_stripped_when_kill_switch_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMNIGENT_ACP_EXTENSION_RELAY", "0")
    features = ["root-observation", EXTENSION_RELAY_FEATURE]
    if not relay_enabled_by_env():
        features = [f for f in features if f != EXTENSION_RELAY_FEATURE]
    assert EXTENSION_RELAY_FEATURE not in features
