"""Tests for GET /v1/hosts and GET /v1/hosts/{id} acp_extensions exposure (item 2f)."""

from __future__ import annotations

import uuid

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from omnigent.server.host_registry import HostRegistry
from omnigent.server.routes.hosts import create_hosts_router
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore
from omnigent.stores.host_store import HostStore

pytestmark = pytest.mark.asyncio


async def test_hosts_endpoints_omit_when_absent_and_expose_when_present(db_uri: str) -> None:
    store = HostStore(db_uri)
    registry = HostRegistry()
    plain_id = uuid.uuid4().hex
    ext_id = uuid.uuid4().hex
    grants = {"acp:demo": ["com.example/demo@1"]}

    store.upsert_on_connect(host_id=plain_id, name="plain-host", user_id="local")
    store.upsert_on_connect(
        host_id=ext_id, name="ext-host", user_id="local", acp_extensions=grants
    )

    app = FastAPI()
    conv_store = SqlAlchemyConversationStore(db_uri)
    app.include_router(create_hosts_router(registry, store, conv_store), prefix="/v1")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        listed = await client.get("/v1/hosts")
        assert listed.status_code == 200
        by_id = {row["host_id"]: row for row in listed.json()["hosts"]}
        assert "acp_extensions" not in by_id[plain_id]
        assert by_id[ext_id]["acp_extensions"] == grants

        plain_detail = await client.get(f"/v1/hosts/{plain_id}")
        assert plain_detail.status_code == 200
        assert "acp_extensions" not in plain_detail.json()

        ext_detail = await client.get(f"/v1/hosts/{ext_id}")
        assert ext_detail.status_code == 200
        assert ext_detail.json()["acp_extensions"] == grants

        # Withdrawing all grants via readiness empty dict removes acp_extensions from /v1/hosts.
        store.update_harness_readiness(
            ext_id,
            configured_harnesses={"acp:demo": True},
            acp_extensions={},
        )
        get_after = await client.get(f"/v1/hosts/{ext_id}")
        assert get_after.status_code == 200
        assert "acp_extensions" not in get_after.json()
