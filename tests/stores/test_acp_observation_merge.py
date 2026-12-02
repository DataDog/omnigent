"""Store-level merge behavior for ACP observation.protocol_extensions."""

from __future__ import annotations

from typing import Any

from omnigent.db.db_models import SqlAcpSessionAssociation
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore
from tests.stores.test_acp_session_entities import _ROOT_NATIVE, _apply, _new_root


def _root_patch(
    store: SqlAlchemyConversationStore,
    root_id: str,
    sequence: int,
    observation: dict[str, Any],
) -> dict[str, object]:
    return _apply(
        store,
        root_id=root_id,
        sequence=sequence,
        target=_ROOT_NATIVE,
        parent=None,
        conversation_id=root_id,
        kind="observation.patch",
        operation={"observation": observation},
    )


def _load_stored_observation(store: SqlAlchemyConversationStore, root_id: str) -> dict[str, Any]:
    with store._conv_session("test_load_acp_observation") as session:
        row = (
            session.query(SqlAcpSessionAssociation)
            .filter_by(root_conversation_id=root_id, native_session_id=_ROOT_NATIVE)
            .one()
        )
        return store._load_acp_payload_value(
            row.observation_json,
            workspace_id=row.workspace_id,
            root_conversation_id=root_id,
            row_identity=(row.native_epoch, row.native_session_id),
            field_name="observation",
        )


def test_protocol_extensions_kinds_survive(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    """Subsequent protocol_extensions writes merge per kind without projecting to API clients."""
    root = _new_root(conversation_store)
    _root_patch(conversation_store, root.id, 1, {"protocol_extensions": {"kind_a": {"x": 1}}})
    _root_patch(conversation_store, root.id, 2, {"protocol_extensions": {"kind_b": {"y": 2}}})

    observation = conversation_store.get_acp_session_observation(root.id)
    assert observation is not None
    assert "protocol_extensions" not in observation

    stored = _load_stored_observation(conversation_store, root.id)
    assert stored["protocol_extensions"] == {
        "kind_a": {"x": 1},
        "kind_b": {"y": 2},
    }


def test_protocol_extensions_updates_existing_kind_without_mutating_input(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    """Updating one extension kind preserves other kinds and leaves caller input unmutated."""
    root = _new_root(conversation_store)
    _root_patch(conversation_store, root.id, 1, {"protocol_extensions": {"kind_a": {"x": 1}}})
    _root_patch(conversation_store, root.id, 2, {"protocol_extensions": {"kind_b": {"y": 2}}})

    incoming_extensions: dict[str, Any] = {"kind_a": {"x": 2}}
    incoming_observation: dict[str, Any] = {"protocol_extensions": incoming_extensions}
    _root_patch(conversation_store, root.id, 3, incoming_observation)

    assert incoming_extensions == {"kind_a": {"x": 2}}
    assert incoming_observation == {"protocol_extensions": {"kind_a": {"x": 2}}}

    _root_patch(conversation_store, root.id, 4, {"usage": {"tokens": 5}})

    observation = conversation_store.get_acp_session_observation(root.id)
    assert observation is not None
    assert "protocol_extensions" not in observation
    assert observation["usage"] == {"tokens": 5}

    stored = _load_stored_observation(conversation_store, root.id)
    assert stored["protocol_extensions"] == {
        "kind_a": {"x": 2},
        "kind_b": {"y": 2},
    }
