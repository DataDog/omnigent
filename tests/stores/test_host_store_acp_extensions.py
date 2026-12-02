"""Tests for hosts.acp_extensions migration and HostStore persistence (items 2c-2d)."""

from __future__ import annotations

import uuid
from pathlib import Path

from alembic import command
from sqlalchemy import create_engine, inspect

from omnigent.db.utils import _build_alembic_config
from omnigent.stores.host_store import HostStore


def test_alembic_migration_upgrade_and_downgrade(tmp_path: Path) -> None:
    db_path = tmp_path / "migrate_hosts.db"
    uri = f"sqlite:///{db_path}"
    cfg = _build_alembic_config(uri)

    command.upgrade(cfg, "m023dd1121a")
    engine = create_engine(uri)
    assert "acp_extensions" not in {c["name"] for c in inspect(engine).get_columns("hosts")}

    command.upgrade(cfg, "c2d4e6f8a0b2")
    assert "acp_extensions" in {c["name"] for c in inspect(engine).get_columns("hosts")}

    command.downgrade(cfg, "m023dd1121a")
    assert "acp_extensions" not in {c["name"] for c in inspect(engine).get_columns("hosts")}
    engine.dispose()


def test_host_store_persists_and_preserves_acp_extensions(db_uri: str) -> None:
    store = HostStore(db_uri)
    host_id = uuid.uuid4().hex
    grants = {"acp:demo": ["com.example/demo@1"]}
    host = store.upsert_on_connect(
        host_id=host_id,
        name="ext-host",
        user_id="alice",
        acp_extensions=grants,
    )
    assert host.acp_extensions == grants
    loaded = store.get_host(host_id)
    assert loaded is not None and loaded.acp_extensions == grants

    # Readiness update with acp_extensions=None preserves existing grants.
    store.update_harness_readiness(
        host_id,
        configured_harnesses={"acp:demo": True},
        acp_extensions=None,
    )
    loaded = store.get_host(host_id)
    assert loaded is not None and loaded.acp_extensions == grants

    # Explicit update replaces stored grants.
    updated = {"acp:demo": ["com.example/demo@1", "com.example/demo@2"]}
    store.update_harness_readiness(
        host_id,
        configured_harnesses={"acp:demo": True},
        acp_extensions=updated,
    )
    loaded = store.get_host(host_id)
    assert loaded is not None and loaded.acp_extensions == updated

    # Explicit empty dict clears stored grants to None (withdrawal).
    store.update_harness_readiness(
        host_id,
        configured_harnesses={"acp:demo": True},
        acp_extensions={},
    )
    loaded = store.get_host(host_id)
    assert loaded is not None and loaded.acp_extensions is None
