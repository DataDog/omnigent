"""Persistence and isolation contract for private session-action origins."""

from __future__ import annotations

import json
import time

import pytest

from omnigent.db.db_models import SqlConversationMetadata, workspace_scope
from omnigent.errors import SessionActionOriginCapacityError
from omnigent.stores.conversation_store import sqlalchemy_store as store_module
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore

_RUNNER_ID = "runner-origin-test"
_GENERATION = "generation-origin-test"
_PRINCIPAL = "runner-credential-origin-test"
_TOKEN = "origin-token-test"
_ORIGIN = {
    "runner_id": _RUNNER_ID,
    "actor": "alice@example.com",
    "agent_id": "ag_0123456789abcdef0123456789abcdef",
    "bundle_location": "agent/original-bundle",
    "agent_provenance": "tenant",
    "operator_authored": False,
    "effective_spec_digest": "1" * 64,
    "operator_environment_digest": "2" * 64,
    "mcp_selection_snapshot": {"omnigent.mcp_service.original": "1"},
    "metadata": {"revision": "first"},
}


def _bind(
    store: SqlAlchemyConversationStore,
    conversation_id: str,
    token: str = _TOKEN,
    *,
    runner_id: str = _RUNNER_ID,
    runner_generation: str = _GENERATION,
    credential_principal: str = _PRINCIPAL,
) -> dict[str, object] | None:
    return store.bind_session_action_origin(
        conversation_id,
        token,
        runner_id,
        runner_generation,
        credential_principal,
    )


def test_origin_registration_binding_and_release_are_exact_and_durable(
    conversation_store: SqlAlchemyConversationStore, db_uri: str
) -> None:
    conversation = conversation_store.create_conversation(title="Origin durability")
    conversation_store.register_session_action_origin(conversation.id, _TOKEN, _ORIGIN)
    with pytest.raises(ValueError, match="rebound"):
        conversation_store.register_session_action_origin(
            conversation.id, _TOKEN, {**_ORIGIN, "actor": "bob@example.com"}
        )
    # Exact registration retry is safe; token reuse for a different origin is not.
    conversation_store.register_session_action_origin(conversation.id, _TOKEN, _ORIGIN)
    with pytest.raises(ValueError, match="rebound"):
        conversation_store.register_session_action_origin(
            conversation.id,
            _TOKEN,
            {**_ORIGIN, "bundle_location": "agent/other-bundle"},
        )

    reopened = SqlAlchemyConversationStore(db_uri)
    assert reopened.get_session_action_origin(conversation.id, _TOKEN) == _ORIGIN

    assert _bind(reopened, conversation.id, runner_id="other-runner") is None
    bound = _bind(reopened, conversation.id)
    assert bound is not None
    assert bound["bound_runner_id"] == _RUNNER_ID
    assert bound["bound_harness_generation"] == _GENERATION
    assert bound["bound_credential_principal"] == _PRINCIPAL
    assert _bind(reopened, conversation.id) == bound
    assert _bind(reopened, conversation.id, runner_generation="new-generation") is None
    assert _bind(reopened, conversation.id, credential_principal="different-principal") is None

    # Reads return detached data, including nested bundle metadata.
    bound["metadata"]["revision"] = "caller-mutated"  # type: ignore[index]
    reread = reopened.get_session_action_origin(conversation.id, _TOKEN)
    assert reread is not None
    assert reread["metadata"] == {"revision": "first"}

    assert not reopened.release_session_action_origin(
        conversation.id, _TOKEN, _RUNNER_ID, "wrong-generation", _PRINCIPAL
    )
    assert not reopened.release_session_action_origin(
        conversation.id, _TOKEN, _RUNNER_ID, _GENERATION, "wrong-principal"
    )
    assert reopened.get_session_action_origin(conversation.id, _TOKEN) is not None
    assert reopened.release_session_action_origin(
        conversation.id, _TOKEN, _RUNNER_ID, _GENERATION, _PRINCIPAL
    )
    assert reopened.get_session_action_origin(conversation.id, _TOKEN) is None
    assert not reopened.release_session_action_origin(
        conversation.id, _TOKEN, _RUNNER_ID, _GENERATION, _PRINCIPAL
    )


def test_child_bind_is_idempotent_and_requires_exact_parent_child_and_generation(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    parent = conversation_store.create_conversation(title="Child origin parent")
    foreign_parent = conversation_store.create_conversation(title="Foreign child parent")
    child = conversation_store.create_conversation(
        title="worker",
        parent_conversation_id=parent.id,
        labels={"omnigent.acp.subagent_id": "stable-child-key"},
    )
    other_child = conversation_store.create_conversation(
        title="other worker",
        parent_conversation_id=parent.id,
        labels={"omnigent.acp.subagent_id": "other-child-key"},
    )
    foreign_child = conversation_store.create_conversation(
        title="foreign worker",
        parent_conversation_id=foreign_parent.id,
        labels={"omnigent.acp.subagent_id": "stable-child-key"},
    )
    token = "child-origin-token"
    origin = {
        **_ORIGIN,
        "session_id": parent.id,
        "workspace_id": store_module.current_workspace_id(),
    }
    conversation_store.register_session_action_origin(parent.id, token, origin)
    assert _bind(conversation_store, parent.id, token) is not None

    bind_child = conversation_store.bind_session_action_origin_child
    args = (
        parent.id,
        token,
        _RUNNER_ID,
        _GENERATION,
        _PRINCIPAL,
        "stable-child-key",
        child.id,
    )
    assert bind_child(*args)
    assert bind_child(*args)  # Retrying the exact binding is safe.
    assert not bind_child(*args[:-1], other_child.id)  # A key cannot be rebound.
    assert not bind_child(*args[:-2], "wrong-child-key", child.id)
    assert not bind_child(*args[:-1], foreign_child.id)
    assert not bind_child(
        parent.id,
        token,
        _RUNNER_ID,
        "stale-generation",
        _PRINCIPAL,
        "stable-child-key",
        child.id,
    )
    assert not bind_child(
        parent.id,
        "unregistered-token",
        _RUNNER_ID,
        _GENERATION,
        _PRINCIPAL,
        "stable-child-key",
        child.id,
    )
    assert not bind_child(
        foreign_parent.id,
        token,
        _RUNNER_ID,
        _GENERATION,
        _PRINCIPAL,
        "stable-child-key",
        child.id,
    )

    listed = conversation_store.list_session_action_origins(parent.id)
    assert listed[token]["children"] == {"stable-child-key": child.id}
    listed[token]["children"]["stable-child-key"] = "mutated-child"  # type: ignore[index]
    stored = conversation_store.get_session_action_origin(parent.id, token)
    assert stored is not None
    assert stored["children"] == {"stable-child-key": child.id}


def test_retired_generation_release_preserves_current_and_unbound_origins(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    conversation = conversation_store.create_conversation(title="Origin generation retirement")
    old_token, current_token, queued_token = "retired", "current", "queued"
    for token in (old_token, current_token, queued_token):
        conversation_store.register_session_action_origin(
            conversation.id,
            token,
            {**_ORIGIN, "session_id": conversation.id},
        )
    assert _bind(
        conversation_store, conversation.id, old_token, runner_generation="old-generation"
    )
    assert _bind(
        conversation_store, conversation.id, current_token, runner_generation="new-generation"
    )

    assert conversation_store.release_session_action_origin(
        conversation.id,
        old_token,
        _RUNNER_ID,
        "old-generation",
        _PRINCIPAL,
    )
    assert not conversation_store.release_session_action_origin(
        conversation.id,
        current_token,
        _RUNNER_ID,
        "old-generation",
        _PRINCIPAL,
    )
    assert not conversation_store.release_session_action_origin(
        conversation.id,
        queued_token,
        _RUNNER_ID,
        "old-generation",
        _PRINCIPAL,
    )
    assert conversation_store.get_session_action_origin(conversation.id, old_token) is None
    assert conversation_store.get_session_action_origin(conversation.id, current_token) is not None
    assert conversation_store.get_session_action_origin(conversation.id, queued_token) is not None


def test_failed_bind_can_release_its_pending_record_without_stranding_capacity(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    conversation = conversation_store.create_conversation(title="Bind overhead")
    # Fill just below the aggregate byte cap using records under the per-record cap
    # so binding `target` (which adds ~140 B of binding metadata) overflows the map.
    filler = {
        "runner_id": _RUNNER_ID,
        "payload": "x" * (store_module._SESSION_ACTION_ORIGIN_MAX_BYTES - 512),
    }
    seeded: dict[str, dict[str, object]] = {}
    index = 0
    while True:
        base_bytes = len(json.dumps(seeded, separators=(",", ":")).encode("utf-8"))
        remaining = store_module._SESSION_ACTION_ORIGINS_MAX_BYTES - base_bytes
        if remaining < store_module._SESSION_ACTION_ORIGIN_MAX_BYTES - 256:
            break
        token = f"reserved-{index}"
        seeded[token] = filler
        conversation_store.register_session_action_origin(conversation.id, token, filler)
        index += 1
    # Leave ~60 bytes of headroom so registering `target` fits, while binding it
    # pushes the aggregate map past _SESSION_ACTION_ORIGINS_MAX_BYTES.
    target_overhead = len(
        json.dumps({"target": {"runner_id": _RUNNER_ID, "payload": ""}}, separators=(",", ":"))
    )
    large_origin = {
        "runner_id": _RUNNER_ID,
        "payload": "x" * (remaining - target_overhead - 40),
    }
    assert len(json.dumps(large_origin, separators=(",", ":")).encode("utf-8")) < (
        store_module._SESSION_ACTION_ORIGIN_MAX_BYTES
    )
    conversation_store.register_session_action_origin(conversation.id, "target", large_origin)

    with pytest.raises(SessionActionOriginCapacityError, match="storage limit"):
        _bind(conversation_store, conversation.id, "target")
    pending = conversation_store.get_session_action_origin(conversation.id, "target")
    assert pending == large_origin

    assert not conversation_store.release_session_action_origin(
        conversation.id, "target", "other-runner", None, _PRINCIPAL
    )
    # Registration has no credential principal; exact runner proof is enough
    # to discard an origin whose bind failed before generation admission.
    assert conversation_store.release_session_action_origin(
        conversation.id, "target", _RUNNER_ID, None, "cleanup-runner-principal"
    )
    assert conversation_store.get_session_action_origin(conversation.id, "target") is None
    conversation_store.register_session_action_origin(
        conversation.id, "replacement", {"runner_id": _RUNNER_ID}
    )


def test_origins_are_private_and_client_state_cannot_inject_or_replace_them(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    conversation = conversation_store.create_conversation(title="Private origin")
    conversation_store.set_session_todos(
        conversation.id,
        [{"content": "Keep this plan", "status": "pending", "activeForm": "Keeping"}],
    )
    conversation_store.register_session_action_origin(conversation.id, _TOKEN, _ORIGIN)

    public_state = {
        "policy_counter": 4,
        store_module._SESSION_ACTION_ORIGINS_KEY: {"spoofed-token": {"runner_id": "attacker"}},
    }
    conversation_store.set_session_state(conversation.id, public_state)
    loaded = conversation_store.get_conversation(conversation.id)

    assert loaded is not None
    assert loaded.session_state == {"policy_counter": 4}
    assert loaded.session_todos == [
        {"content": "Keep this plan", "status": "pending", "activeForm": "Keeping"}
    ]
    assert conversation_store.get_session_action_origin(conversation.id, _TOKEN) == _ORIGIN
    assert conversation_store.get_session_action_origin(conversation.id, "spoofed-token") is None

    # A client-supplied reserved map cannot create an origin on a fresh session.
    clean = conversation_store.create_conversation(title="No injected origin")
    conversation_store.set_session_state(clean.id, public_state)
    clean_loaded = conversation_store.get_conversation(clean.id)
    assert clean_loaded is not None
    assert clean_loaded.session_state == {"policy_counter": 4}
    assert conversation_store.get_session_action_origin(clean.id, "spoofed-token") is None


def test_policy_and_todos_writes_preserve_origins_and_forks_drop_them(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    source = conversation_store.create_conversation(title="Origin fork")
    conversation_store.set_session_todos(
        source.id,
        [{"content": "Source plan", "status": "pending", "activeForm": "Keeping"}],
    )
    conversation_store.register_session_action_origin(source.id, _TOKEN, _ORIGIN)

    conversation_store.set_session_state(source.id, {"policy_counter": 5})
    conversation_store.set_session_todos(
        source.id,
        [{"content": "Updated plan", "status": "in_progress", "activeForm": "Updating"}],
    )
    assert conversation_store.get_session_action_origin(source.id, _TOKEN) == _ORIGIN

    fork = conversation_store.fork_conversation(source.id, title="Fork without origin")
    assert conversation_store.get_session_action_origin(fork.id, _TOKEN) is None
    fork_loaded = conversation_store.get_conversation(fork.id)
    assert fork_loaded is not None
    assert fork_loaded.session_state == {}
    assert fork_loaded.session_todos == []


def test_origin_operations_are_scoped_to_the_conversation_and_workspace(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    with workspace_scope(101):
        conversation = conversation_store.create_conversation(title="Workspace origin")
        conversation_store.register_session_action_origin(conversation.id, _TOKEN, _ORIGIN)

    with workspace_scope(102):
        assert conversation_store.get_session_action_origin(conversation.id, _TOKEN) is None
        assert _bind(conversation_store, conversation.id) is None
        assert not conversation_store.release_session_action_origin(
            conversation.id, _TOKEN, _RUNNER_ID, None, _PRINCIPAL
        )
        another = conversation_store.create_conversation(title="Different conversation")
        assert conversation_store.get_session_action_origin(another.id, _TOKEN) is None

    with workspace_scope(101):
        assert conversation_store.get_session_action_origin(conversation.id, _TOKEN) == _ORIGIN


def test_origin_capacity_and_payload_limits_fail_without_eviction(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    conversation = conversation_store.create_conversation(title="Bounded origins")
    for index in range(store_module._SESSION_ACTION_ORIGINS_MAX_COUNT):
        conversation_store.register_session_action_origin(conversation.id, str(index), {})

    with pytest.raises(ValueError, match="capacity"):
        conversation_store.register_session_action_origin(conversation.id, "overflow", {})
    for index in (0, 64, 127):
        assert conversation_store.get_session_action_origin(conversation.id, str(index)) == {}

    total_limited = conversation_store.create_conversation(title="Origin map byte limit")
    chunk_size = store_module._SESSION_ACTION_ORIGIN_MAX_BYTES - 512
    records_before_overflow = store_module._SESSION_ACTION_ORIGINS_MAX_BYTES // (chunk_size + 40)
    first = {"payload": "a" * chunk_size}
    conversation_store.register_session_action_origin(total_limited.id, "first", first)
    for index in range(1, records_before_overflow):
        conversation_store.register_session_action_origin(
            total_limited.id, f"fill-{index}", {"payload": "f" * chunk_size}
        )
    overflow = {"payload": "b" * chunk_size}
    with pytest.raises(SessionActionOriginCapacityError, match="storage limit"):
        conversation_store.register_session_action_origin(total_limited.id, "overflow", overflow)
    assert conversation_store.get_session_action_origin(total_limited.id, "first") == first
    assert conversation_store.get_session_action_origin(total_limited.id, "overflow") is None


def test_corrupt_private_origin_map_fails_closed(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    conversation = conversation_store.create_conversation(title="Corrupt origin map")
    with conversation_store._session("test_seed_corrupt_session_action_origins") as session:
        row = session.get(
            SqlConversationMetadata,
            (store_module.current_workspace_id(), conversation.id),
        )
        assert row is not None
        row.session_state = json.dumps(
            {store_module._SESSION_ACTION_ORIGINS_KEY: ["not", "a", "map"]}
        )

    with pytest.raises(TypeError, match="origin"):
        conversation_store.get_session_action_origin(conversation.id, _TOKEN)


def test_conversation_metadata_can_be_reloaded_after_store_recreation(
    db_uri: str,
) -> None:
    first_store = SqlAlchemyConversationStore(db_uri)
    conversation = first_store.create_conversation(title="Store restart")
    first_store.register_session_action_origin(conversation.id, _TOKEN, _ORIGIN)

    after_restart = SqlAlchemyConversationStore(db_uri)
    assert after_restart.get_session_action_origin(conversation.id, _TOKEN) == _ORIGIN


def test_released_origin_receipts_are_compact_bounded_private_and_bound_only(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    """Bound releases persist FIFO-bounded private verification receipts without leaking."""
    from omnigent.acp_extensions import ACP_RELEASED_ORIGINS_STATE_KEY

    conversation = conversation_store.create_conversation(title="Released receipts")

    # Unbound discard (runner_generation=None) never writes a released receipt.
    conversation_store.register_session_action_origin(conversation.id, "discarded-tok", _ORIGIN)
    assert conversation_store.release_session_action_origin(
        conversation.id, "discarded-tok", _RUNNER_ID, None, _PRINCIPAL
    )
    assert (
        conversation_store.get_released_session_action_origin(conversation.id, "discarded-tok")
        is None
    )

    # Bound release without bound_context_generation also writes no receipt.
    conversation_store.register_session_action_origin(conversation.id, "no-cg-tok", _ORIGIN)
    assert (
        conversation_store.bind_session_action_origin(
            conversation.id, "no-cg-tok", _RUNNER_ID, _GENERATION, _PRINCIPAL
        )
        is not None
    )
    assert conversation_store.release_session_action_origin(
        conversation.id, "no-cg-tok", _RUNNER_ID, _GENERATION, _PRINCIPAL
    )
    assert (
        conversation_store.get_released_session_action_origin(conversation.id, "no-cg-tok") is None
    )

    # Bound releases with bound_context_generation record compact FIFO-bounded receipts.
    total_released = store_module._SESSION_ACTION_RELEASED_ORIGINS_MAX_COUNT + 5
    for idx in range(total_released):
        tok = f"{idx:032x}"
        conversation_store.register_session_action_origin(
            conversation.id,
            tok,
            {
                **_ORIGIN,
                "session_id": conversation.id,
                "workspace_id": store_module.current_workspace_id(),
            },
        )
        assert (
            conversation_store.bind_session_action_origin(
                conversation.id,
                tok,
                _RUNNER_ID,
                _GENERATION,
                _PRINCIPAL,
                context_generation=f"cg-{idx}",
            )
            is not None
        )
        assert conversation_store.release_session_action_origin(
            conversation.id, tok, _RUNNER_ID, _GENERATION, _PRINCIPAL
        )

    # Active origin map was freed and never returns released receipts.
    assert conversation_store.list_session_action_origins(conversation.id) == {}
    latest_tok = f"{total_released - 1:032x}"
    assert conversation_store.get_session_action_origin(conversation.id, latest_tok) is None

    # Released receipts are capped at 64 in FIFO order and contain only binding fields.
    released = conversation_store.list_released_session_action_origins(conversation.id)
    assert len(released) == store_module._SESSION_ACTION_RELEASED_ORIGINS_MAX_COUNT
    for evicted_idx in range(5):
        assert f"{evicted_idx:032x}" not in released
    receipt = conversation_store.get_released_session_action_origin(conversation.id, latest_tok)
    assert receipt == {
        "session_id": conversation.id,
        "workspace_id": store_module.current_workspace_id(),
        "bound_runner_id": _RUNNER_ID,
        "bound_harness_generation": _GENERATION,
        "bound_credential_principal": _PRINCIPAL,
        "bound_context_generation": f"cg-{total_released - 1}",
    }

    # Public Conversation reads strip the private key; public state writes preserve it.
    public_conv = conversation_store.get_conversation(conversation.id)
    assert public_conv is not None
    assert ACP_RELEASED_ORIGINS_STATE_KEY not in (public_conv.session_state or {})
    conversation_store.set_session_state(conversation.id, {"public_key": "value"})
    assert (
        conversation_store.get_released_session_action_origin(conversation.id, latest_tok)
        == receipt
    )
    public_after = conversation_store.get_conversation(conversation.id)
    assert public_after is not None
    assert public_after.session_state == {"public_key": "value"}


def test_register_prunes_prior_runner_origins_and_archives_bound_receipts(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    """Registering an origin for the new runner prunes old-runner origins safely."""
    now = int(time.time())
    conversation = conversation_store.create_conversation(
        title="Runner restart pruning", runner_id="runner-old"
    )
    old_bound_token = "1" * 32
    old_unbound_token = "2" * 32
    live_token = "3" * 32
    incoming_token = "4" * 32

    conversation_store.register_session_action_origin(
        conversation.id,
        old_bound_token,
        {
            **_ORIGIN,
            "session_id": conversation.id,
            "workspace_id": store_module.current_workspace_id(),
            "runner_id": "runner-old",
            "registered_at": now,
        },
    )
    assert (
        conversation_store.bind_session_action_origin(
            conversation.id,
            old_bound_token,
            "runner-old",
            "gen-old",
            _PRINCIPAL,
            context_generation="cg-old",
        )
        is not None
    )
    conversation_store.register_session_action_origin(
        conversation.id,
        old_unbound_token,
        {**_ORIGIN, "runner_id": "runner-old", "registered_at": now},
    )

    assert conversation_store.replace_runner_id(
        conversation.id, "runner-new", expected_runner_id="runner-old"
    )
    # replace_runner_id itself preserves prior-runner origins until the next registration.
    assert (
        conversation_store.get_session_action_origin(conversation.id, old_bound_token) is not None
    )

    conversation_store.register_session_action_origin(
        conversation.id,
        live_token,
        {**_ORIGIN, "runner_id": "runner-new", "registered_at": now},
    )
    assert (
        conversation_store.bind_session_action_origin(
            conversation.id,
            live_token,
            "runner-new",
            "gen-new",
            _PRINCIPAL,
            context_generation="cg-new",
        )
        is not None
    )
    conversation_store.register_session_action_origin(
        conversation.id,
        incoming_token,
        {**_ORIGIN, "runner_id": "runner-new", "registered_at": now},
    )

    assert conversation_store.get_session_action_origin(conversation.id, old_bound_token) is None
    assert conversation_store.get_session_action_origin(conversation.id, old_unbound_token) is None
    assert conversation_store.get_session_action_origin(conversation.id, live_token) is not None
    assert (
        conversation_store.get_session_action_origin(conversation.id, incoming_token) is not None
    )
    # Bound prior-runner origin archived its PR #90 receipt; unbound did not.
    assert conversation_store.get_released_session_action_origin(
        conversation.id, old_bound_token
    ) == {
        "session_id": conversation.id,
        "workspace_id": store_module.current_workspace_id(),
        "bound_runner_id": "runner-old",
        "bound_harness_generation": "gen-old",
        "bound_credential_principal": _PRINCIPAL,
        "bound_context_generation": "cg-old",
    }
    assert (
        conversation_store.get_released_session_action_origin(conversation.id, old_unbound_token)
        is None
    )


def test_register_prunes_expired_unbound_and_preserves_fresh_unbound(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    """Expired unbound origins are pruned on next registration while fresh ones survive."""
    now = int(time.time())
    conversation = conversation_store.create_conversation(
        title="Unbound TTL pruning", runner_id=_RUNNER_ID
    )
    expired_token = "a" * 32
    fresh_token = "b" * 32
    incoming_token = "c" * 32

    conversation_store.register_session_action_origin(
        conversation.id,
        expired_token,
        {
            **_ORIGIN,
            "registered_at": now - store_module._SESSION_ACTION_ORIGIN_UNBOUND_TTL_SECONDS - 10,
        },
    )
    conversation_store.register_session_action_origin(
        conversation.id,
        fresh_token,
        {**_ORIGIN, "registered_at": now},
    )
    conversation_store.register_session_action_origin(
        conversation.id,
        incoming_token,
        {**_ORIGIN, "registered_at": now},
    )

    assert conversation_store.get_session_action_origin(conversation.id, expired_token) is None
    assert conversation_store.get_session_action_origin(conversation.id, fresh_token) is not None
    assert (
        conversation_store.get_session_action_origin(conversation.id, incoming_token) is not None
    )


def test_register_prunes_retired_generations_without_evicting_live_origins(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    """Retired-generation origins prune by TTL or capacity pressure; live ones never evict."""
    now = int(time.time())
    conversation = conversation_store.create_conversation(
        title="Retired generation pruning", runner_id=_RUNNER_ID
    )
    old_retired_tok = "1" * 32
    recent_retired_tok = "2" * 32
    live_tok = "3" * 32

    # Seed an aged retired-generation origin, a fresh retired-generation origin,
    # and a newer live-generation origin for the same runner + principal.
    with conversation_store._session("test_seed_retired_and_live_origins") as session:
        row = session.get(
            SqlConversationMetadata,
            (store_module.current_workspace_id(), conversation.id),
        )
        assert row is not None
        row.session_state = store_module._encode_session_state(
            {},
            None,
            {
                old_retired_tok: {
                    **_ORIGIN,
                    "session_id": conversation.id,
                    "workspace_id": store_module.current_workspace_id(),
                    "registered_at": now - 900,
                    "bound_at": now
                    - store_module._SESSION_ACTION_ORIGIN_RETIRED_GENERATION_TTL_SECONDS
                    - 60,
                    "bound_runner_id": _RUNNER_ID,
                    "bound_harness_generation": "gen-1",
                    "bound_credential_principal": _PRINCIPAL,
                    "bound_context_generation": "cg-1",
                },
                recent_retired_tok: {
                    **_ORIGIN,
                    "session_id": conversation.id,
                    "workspace_id": store_module.current_workspace_id(),
                    "registered_at": now - 60,
                    "bound_at": now - 30,
                    "bound_runner_id": _RUNNER_ID,
                    "bound_harness_generation": "gen-2",
                    "bound_credential_principal": _PRINCIPAL,
                    "bound_context_generation": "cg-2",
                },
                live_tok: {
                    **_ORIGIN,
                    "session_id": conversation.id,
                    "workspace_id": store_module.current_workspace_id(),
                    "registered_at": now,
                    "bound_at": now,
                    "bound_runner_id": _RUNNER_ID,
                    "bound_harness_generation": "gen-3",
                    "bound_credential_principal": _PRINCIPAL,
                    "bound_context_generation": "cg-3",
                },
            },
        )

    # Normal registration prunes only TTL-expired retired gen-1, archiving its receipt.
    conversation_store.register_session_action_origin(
        conversation.id, "4" * 32, {**_ORIGIN, "registered_at": now}
    )
    assert conversation_store.get_session_action_origin(conversation.id, old_retired_tok) is None
    assert (
        conversation_store.get_released_session_action_origin(conversation.id, old_retired_tok)
        is not None
    )
    assert (
        conversation_store.get_session_action_origin(conversation.id, recent_retired_tok)
        is not None
    )
    assert conversation_store.get_session_action_origin(conversation.id, live_tok) is not None

    # Under capacity pressure, even fresh retired-generation origins prune while live ones stay.
    chunk = "p" * 6_000
    pressure_conv = conversation_store.create_conversation(
        title="Retired generation pressure", runner_id=_RUNNER_ID
    )
    retired_tokens = [f"a{index:031x}" for index in range(10)]
    with conversation_store._session("test_seed_retired_pressure") as session:
        row = session.get(
            SqlConversationMetadata,
            (store_module.current_workspace_id(), pressure_conv.id),
        )
        assert row is not None
        origins_map = {
            tok: {
                **_ORIGIN,
                "session_id": pressure_conv.id,
                "workspace_id": store_module.current_workspace_id(),
                "payload": chunk,
                "registered_at": now - 20,
                "bound_at": now - 15,
                "bound_runner_id": _RUNNER_ID,
                "bound_harness_generation": "gen-retired",
                "bound_credential_principal": _PRINCIPAL,
                "bound_context_generation": f"cg-{tok}",
            }
            for tok in retired_tokens
        }
        origins_map[live_tok] = {
            **_ORIGIN,
            "session_id": pressure_conv.id,
            "workspace_id": store_module.current_workspace_id(),
            "registered_at": now,
            "bound_at": now,
            "bound_runner_id": _RUNNER_ID,
            "bound_harness_generation": "gen-live",
            "bound_credential_principal": _PRINCIPAL,
            "bound_context_generation": "cg-live",
        }
        row.session_state = store_module._encode_session_state(
            {}, None, origins_map, validate_origin_limits=False
        )

    conversation_store.register_session_action_origin(
        pressure_conv.id, "5" * 32, {**_ORIGIN, "payload": chunk, "registered_at": now}
    )
    for tok in retired_tokens:
        assert conversation_store.get_session_action_origin(pressure_conv.id, tok) is None
        assert (
            conversation_store.get_released_session_action_origin(pressure_conv.id, tok)
            is not None
        )
    assert conversation_store.get_session_action_origin(pressure_conv.id, live_tok) is not None
    assert conversation_store.get_session_action_origin(pressure_conv.id, "5" * 32) is not None

    # When the map is full of live current-generation origins, fail closed without eviction.
    live_full = conversation_store.create_conversation(
        title="Full live generation", runner_id=_RUNNER_ID
    )
    live_tokens = [f"b{index:031x}" for index in range(9)]
    for tok in live_tokens:
        conversation_store.register_session_action_origin(
            live_full.id, tok, {**_ORIGIN, "payload": chunk, "registered_at": now}
        )
        assert (
            conversation_store.bind_session_action_origin(
                live_full.id,
                tok,
                _RUNNER_ID,
                "gen-live",
                _PRINCIPAL,
                context_generation=f"cg-{tok}",
            )
            is not None
        )
    with pytest.raises(SessionActionOriginCapacityError, match="storage limit"):
        conversation_store.register_session_action_origin(
            live_full.id, "6" * 32, {**_ORIGIN, "payload": chunk, "registered_at": now}
        )
    for tok in live_tokens:
        assert conversation_store.get_session_action_origin(live_full.id, tok) is not None


def test_already_oversized_legacy_row_decodes_prunes_and_recovers(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    """An already-wedged pre-fix row decodes on read and recovers on the next event."""
    now = int(time.time())
    conversation = conversation_store.create_conversation(
        title="Wedged legacy session", runner_id=_RUNNER_ID
    )
    chunk = "z" * (store_module._SESSION_ACTION_ORIGIN_MAX_BYTES - 700)
    legacy_unbound = [f"c{index:031x}" for index in range(9)]
    prior_runner_tok = "d" * 32
    live_tok = "e" * 32
    with conversation_store._session("test_seed_oversized_legacy_row") as session:
        row = session.get(
            SqlConversationMetadata,
            (store_module.current_workspace_id(), conversation.id),
        )
        assert row is not None
        origins_map = {tok: {**_ORIGIN, "payload": chunk} for tok in legacy_unbound}
        origins_map[prior_runner_tok] = {
            **_ORIGIN,
            "runner_id": "runner-before-restart",
            "payload": chunk,
        }
        origins_map[live_tok] = {
            **_ORIGIN,
            "registered_at": now,
            "bound_at": now,
            "bound_runner_id": _RUNNER_ID,
            "bound_harness_generation": _GENERATION,
            "bound_credential_principal": _PRINCIPAL,
        }
        assert len(json.dumps(origins_map, separators=(",", ":")).encode("utf-8")) > (
            store_module._SESSION_ACTION_ORIGINS_MAX_BYTES
        )
        row.session_state = store_module._encode_session_state(
            {}, None, origins_map, validate_origin_limits=False
        )

    # Reading an oversized row must not raise so cleanup/pruning can inspect it.
    listed = conversation_store.list_session_action_origins(conversation.id)
    assert live_tok in listed
    assert prior_runner_tok in listed

    # Next timestamped registration prunes prior-runner and legacy unbound records.
    new_tok = "f" * 32
    conversation_store.register_session_action_origin(
        conversation.id, new_tok, {**_ORIGIN, "registered_at": now}
    )
    assert conversation_store.get_session_action_origin(conversation.id, prior_runner_tok) is None
    for tok in legacy_unbound:
        assert conversation_store.get_session_action_origin(conversation.id, tok) is None
    assert conversation_store.get_session_action_origin(conversation.id, live_tok) is not None
    assert conversation_store.get_session_action_origin(conversation.id, new_tok) is not None


def test_timestamp_tie_does_not_evict_live_generation_without_explicit_live_generation(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    """Tied timestamps never guess by order; bind prunes retired gens via live_generation."""
    now = int(time.time())
    live_tok = "1" * 32
    other_tok = "2" * 32

    # 1. Equal bound_at tie and legacy no-timestamp tie with live generation seeded FIRST:
    #    under_pressure=True without live_generation must preserve both generations.
    for case_name, ts_fields in (
        ("same_second", {"registered_at": now, "bound_at": now}),
        ("legacy_no_timestamp", {}),
    ):
        state: dict[str, object] = {}
        origins = {
            live_tok: {
                **_ORIGIN,
                **ts_fields,
                "bound_runner_id": _RUNNER_ID,
                "bound_harness_generation": "gen-live",
                "bound_credential_principal": _PRINCIPAL,
                "bound_context_generation": "cg-live",
            },
            other_tok: {
                **_ORIGIN,
                **ts_fields,
                "bound_runner_id": _RUNNER_ID,
                "bound_harness_generation": "gen-other",
                "bound_credential_principal": _PRINCIPAL,
                "bound_context_generation": "cg-other",
            },
        }
        pruned = store_module._prune_stale_session_action_origins(
            state,
            origins,
            conversation_id=f"conv-tie-{case_name}",
            active_runner_id=_RUNNER_ID,
            now=now,
            under_pressure=True,
        )
        assert pruned == 0, case_name
        assert set(origins) == {live_tok, other_tok}, case_name

    # 2. bind_session_action_origin under pressure with equal bound_at and known
    #    runner_generation prunes the retired generation (archiving its receipt)
    #    while preserving the live runner_generation token.
    conversation = conversation_store.create_conversation(
        title="Bind pressure timestamp tie", runner_id=_RUNNER_ID
    )
    chunk = "t" * 6_000
    retired_tokens = [f"a{index:031x}" for index in range(9)]
    live_existing_tok = "b" * 32
    incoming_bind_tok = "c" * 32
    with conversation_store._session("test_seed_bind_tie_pressure") as session:
        row = session.get(
            SqlConversationMetadata,
            (store_module.current_workspace_id(), conversation.id),
        )
        assert row is not None
        # Seed live_existing_tok FIRST with the exact same bound_at as retired_tokens.
        origins_map: dict[str, dict[str, object]] = {
            live_existing_tok: {
                **_ORIGIN,
                "session_id": conversation.id,
                "workspace_id": store_module.current_workspace_id(),
                "registered_at": now,
                "bound_at": now,
                "bound_runner_id": _RUNNER_ID,
                "bound_harness_generation": "gen-live",
                "bound_credential_principal": _PRINCIPAL,
                "bound_context_generation": "cg-live-existing",
            },
        }
        for tok in retired_tokens:
            origins_map[tok] = {
                **_ORIGIN,
                "session_id": conversation.id,
                "workspace_id": store_module.current_workspace_id(),
                "payload": chunk,
                "registered_at": now,
                "bound_at": now,
                "bound_runner_id": _RUNNER_ID,
                "bound_harness_generation": "gen-retired",
                "bound_credential_principal": _PRINCIPAL,
                "bound_context_generation": f"cg-{tok}",
            }
        origins_map[incoming_bind_tok] = {
            **_ORIGIN,
            "session_id": conversation.id,
            "workspace_id": store_module.current_workspace_id(),
            "payload": chunk,
            "registered_at": now,
        }
        row.session_state = store_module._encode_session_state(
            {}, None, origins_map, validate_origin_limits=False
        )

    bound = conversation_store.bind_session_action_origin(
        conversation.id,
        incoming_bind_tok,
        _RUNNER_ID,
        "gen-live",
        _PRINCIPAL,
        context_generation="cg-live-incoming",
    )
    assert bound is not None
    assert (
        conversation_store.get_session_action_origin(conversation.id, live_existing_tok)
        is not None
    )
    assert (
        conversation_store.get_session_action_origin(conversation.id, incoming_bind_tok)
        is not None
    )
    for tok in retired_tokens:
        assert conversation_store.get_session_action_origin(conversation.id, tok) is None
        assert (
            conversation_store.get_released_session_action_origin(conversation.id, tok) is not None
        )


def test_register_prefers_locked_meta_runner_id_over_stale_origin_runner_id(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    """A concurrent stale-runner registration cannot prune the newly bound runner's origins."""
    now = int(time.time())
    conversation = conversation_store.create_conversation(
        title="Locked meta runner precedence", runner_id="runner-new"
    )
    live_tok = "1" * 32
    stale_tok = "2" * 32
    conversation_store.register_session_action_origin(
        conversation.id,
        live_tok,
        {**_ORIGIN, "runner_id": "runner-new", "registered_at": now},
    )
    assert (
        conversation_store.bind_session_action_origin(
            conversation.id, live_tok, "runner-new", "gen-new", _PRINCIPAL
        )
        is not None
    )
    conversation_store.register_session_action_origin(
        conversation.id,
        stale_tok,
        {**_ORIGIN, "runner_id": "runner-old", "registered_at": now},
    )
    assert conversation_store.get_session_action_origin(conversation.id, live_tok) is not None
