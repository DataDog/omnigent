"""Tests for per-key ACP extension CAS, explicit-null retention, and non-extension result shape."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from omnigent.inner.acp_extension_relay import merge_extension_observation
from omnigent.inner.acp_standard_subagents import acp_standard_report_source_id
from omnigent.stores.artifact_store.local import LocalArtifactStore
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore

_SERVER = "cas-test-server"
_EPOCH = "cas-test-epoch"
_ROOT_NATIVE = "native-root-cas"


def _make_store(tmp_path: Path) -> SqlAlchemyConversationStore:
    return SqlAlchemyConversationStore(
        f"sqlite:///{tmp_path / 'cas.db'}",
        artifact_store=LocalArtifactStore(str(tmp_path / "artifacts")),
    )


def _admit_root(store: SqlAlchemyConversationStore, root_id: str) -> dict[str, Any]:
    conn_id = hashlib.sha256(f"conn:{root_id}".encode()).hexdigest()[:32]
    attempt_id = store.prepare_acp_report_connection_attempt(
        root_id, "runner-1", "owner@example.test", conn_id
    )
    store.admit_acp_report_connection(
        attempt_id,
        SimpleNamespace(
            runner_id="runner-1",
            owner="owner@example.test",
            server_connection_id=conn_id,
            superseded=False,
        ),
    )
    journal_id = hashlib.sha256(f"j:{root_id}".encode()).hexdigest()[:32]
    store.admit_acp_report_owner(root_id, attempt_id, 1, journal_id)
    store.activate_acp_report_epoch(root_id, attempt_id, 1, journal_id, _EPOCH, 1)
    return {"attempt_id": attempt_id, "journal_id": journal_id}


def _apply_obs(
    store: SqlAlchemyConversationStore,
    root_id: str,
    delivery: dict[str, Any],
    seq: int,
    observation: dict[str, Any],
) -> dict[str, Any]:
    operation = {"observation": observation}
    payload_hash = hashlib.sha256(
        json.dumps({"sequence": seq, "operation": operation}, sort_keys=True).encode()
    ).hexdigest()
    return store.apply_acp_session_report(
        root_conversation_id=root_id,
        connection_admission_id=delivery["attempt_id"],
        runtime_incarnation=1,
        journal_id=delivery["journal_id"],
        journal_sequence=seq,
        epoch_ordinal=1,
        native_epoch=_EPOCH,
        ingress_sequence=seq,
        source_id=acp_standard_report_source_id(_SERVER, root_id, _EPOCH, seq),
        payload_hash=payload_hash,
        context_generation="ctx-1",
        root_native_session_id=_ROOT_NATIVE,
        target_session_id=_ROOT_NATIVE,
        parent_session_id=None,
        conversation_id=root_id,
        kind="observation.patch",
        operation=operation,
    )


def test_per_key_cas_explicit_nulls_and_unchanged_non_extension_result(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    root = store.create_conversation(
        agent_id="ag_0123456789abcdef0123456789abcdef", runner_id="runner-1"
    )
    delivery = _admit_root(store, root.id)

    # Non-extension patch MUST NOT contain extensions_applied.
    plain = _apply_obs(store, root.id, delivery, 1, {"transport": {"state": "connected"}})
    assert set(plain.keys()) == {"duplicate", "association", "item"}
    assert "extensions_applied" not in plain

    # Extension patch with explicit null wins and reports extensions_applied.
    win1 = _apply_obs(
        store,
        root.id,
        delivery,
        2,
        {
            "extensions": {
                "com.example/demo/run_state": {
                    "seq": 5,
                    "value": {"phase": "plan", "cleared": None},
                }
            }
        },
    )
    assert win1["extensions_applied"] == ["com.example/demo/run_state"]

    # Stale seq is rejected; extensions_applied omitted when no key wins.
    stale = _apply_obs(
        store,
        root.id,
        delivery,
        3,
        {"extensions": {"com.example/demo/run_state": {"seq": 4, "value": {"phase": "stale"}}}},
    )
    assert "extensions_applied" not in stale

    # Mixed patch: only the strictly higher key wins.
    mixed = _apply_obs(
        store,
        root.id,
        delivery,
        4,
        {
            "extensions": {
                "com.example/demo/run_state": {"seq": 5, "value": {"phase": "dup"}},
                "com.example/demo/artifact#plan": {
                    "seq": 1,
                    "value": {"md": "# Plan", "err": None},
                },
            }
        },
    )
    assert mixed["extensions_applied"] == ["com.example/demo/artifact#plan"]

    obs = store.get_acp_session_observation(root.id)
    assert obs is not None
    assert obs["extensions"] == {
        "com.example/demo/run_state": {"seq": 5, "value": {"phase": "plan", "cleared": None}},
        "com.example/demo/artifact#plan": {"seq": 1, "value": {"md": "# Plan", "err": None}},
    }
    # Explicitly verify no epoch field is persisted.
    for entry in obs["extensions"].values():
        assert "epoch" not in entry


def test_permuted_frames_converge() -> None:
    """Random permutations of 20 frames across 3 keys always converge to per-key max seq."""
    keys = [
        "com.example/demo/run_state",
        "com.example/demo/artifact#a",
        "com.example/demo/artifact#b",
    ]
    frames: list[tuple[str, int, dict[str, Any]]] = []
    for idx in range(20):
        key = keys[idx % len(keys)]
        seq = (idx // len(keys)) + 1
        frames.append((key, seq, {"idx": idx, "nullable": None if idx % 2 == 0 else idx}))

    expected_max: dict[str, dict[str, Any]] = {}
    for key, seq, value in frames:
        if key not in expected_max or seq > expected_max[key]["seq"]:
            expected_max[key] = {"seq": seq, "value": value}

    rng = random.Random(2220)
    for _ in range(25):
        shuffled = list(frames)
        rng.shuffle(shuffled)
        obs: dict[str, Any] = {}
        for key, seq, value in shuffled:
            merge_extension_observation(obs, {key: {"seq": seq, "value": value}})
        assert obs["extensions"] == expected_max


def test_five_470kib_slots_persist_and_legacy_observation_cap_preserved(
    tmp_path: Path,
) -> None:
    """5+ distinct 470 KiB extension slots persist; legacy non-extension 512 KiB cap stays."""
    store = _make_store(tmp_path)
    root = store.create_conversation(
        agent_id="ag_0123456789abcdef0123456789abcdef", runner_id="runner-1"
    )
    delivery = _admit_root(store, root.id)

    # Legacy non-extension observation > 512 KiB must still be rejected.
    with pytest.raises(ValueError, match="established size limit"):
        _apply_obs(
            store,
            root.id,
            delivery,
            1,
            {"plan": {"text": "x" * (513 * 1024)}},
        )

    # Extension observation whose non-extension field exceeds 512 KiB must also be rejected.
    with pytest.raises(ValueError, match="established size limit"):
        _apply_obs(
            store,
            root.id,
            delivery,
            1,
            {
                "plan": {"text": "x" * (513 * 1024)},
                "extensions": {"com.example/demo/run_state": {"seq": 1, "value": {"ok": True}}},
            },
        )

    # Apply 5 distinct ~470 KiB slots sequentially (aggregate > 2.3 MiB) and assert all persist.
    slot_payload = "a" * (470 * 1024)
    for idx in range(1, 6):
        key = f"com.example/demo/artifact#slot{idx}"
        res = _apply_obs(
            store,
            root.id,
            delivery,
            idx,
            {"extensions": {key: {"seq": idx, "value": {"body": slot_payload, "n": idx}}}},
        )
        assert res["extensions_applied"] == [key]

    obs = store.get_acp_session_observation(root.id)
    assert obs is not None
    assert len(obs["extensions"]) == 5
    for idx in range(1, 6):
        key = f"com.example/demo/artifact#slot{idx}"
        assert obs["extensions"][key]["seq"] == idx
        assert obs["extensions"][key]["value"]["n"] == idx
        assert len(obs["extensions"][key]["value"]["body"]) == 470 * 1024
