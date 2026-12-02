"""Tests for AgentObject.acp_extensions sparse exposure on /v1/agents (B2)."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import httpx
import pytest
import yaml

from omnigent.db.utils import builtin_agent_id, generate_agent_id
from omnigent.stores.agent_store.sqlalchemy_store import SqlAlchemyAgentStore
from omnigent.stores.artifact_store.local import LocalArtifactStore

pytestmark = pytest.mark.asyncio


def _make_acp_bundle(name: str, harness: str) -> bytes:
    buf = io.BytesIO()
    raw = yaml.safe_dump(
        {
            "spec_version": 1,
            "name": name,
            "instructions": "test",
            "llm": {"model": "placeholder"},
            "executor": {"type": "omnigent", "config": {"harness": harness}},
        }
    ).encode("utf-8")
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo(name="config.yaml")
        info.size = len(raw)
        tf.addfile(info, io.BytesIO(raw))
    return buf.getvalue()


async def test_builtin_agents_omits_when_unset_and_populates_when_configured(
    client: httpx.AsyncClient,
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OMNIGENT_CONFIG_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "acp": {
                    "agents": [
                        {
                            "name": "Demo",
                            "command": "demo acp",
                            "acp_extensions": ["com.example/demo@1"],
                        },
                        {"name": "Plain", "command": "plain acp"},
                    ]
                }
            }
        )
    )
    demo_id = builtin_agent_id("demo-agent")
    plain_id = builtin_agent_id("plain-agent")
    user_id = generate_agent_id()
    artifact_store = LocalArtifactStore(str(tmp_path / "artifacts"))
    agent_store = SqlAlchemyAgentStore(db_uri)
    artifact_store.put(f"{demo_id}/bundle.tar.gz", _make_acp_bundle("demo-agent", "acp:demo"))
    artifact_store.put(f"{plain_id}/bundle.tar.gz", _make_acp_bundle("plain-agent", "acp:plain"))
    artifact_store.put(f"{user_id}/bundle.tar.gz", _make_acp_bundle("custom-demo", "acp:demo"))
    agent_store.create(demo_id, name="demo-agent", bundle_location=f"{demo_id}/bundle.tar.gz")
    agent_store.create(plain_id, name="plain-agent", bundle_location=f"{plain_id}/bundle.tar.gz")
    agent_store.create(user_id, name="custom-demo", bundle_location=f"{user_id}/bundle.tar.gz")

    listed = await client.get("/v1/agents?limit=100")
    assert listed.status_code == 200
    by_id = {row["id"]: row for row in listed.json()["data"]}
    assert by_id[demo_id]["acp_extensions"] == ["com.example/demo@1"]
    assert "acp_extensions" not in by_id[plain_id]
    assert "acp_extensions" not in by_id[user_id]

    demo_get = await client.get(f"/v1/agents/{demo_id}")
    assert demo_get.status_code == 200
    assert demo_get.json()["acp_extensions"] == ["com.example/demo@1"]

    plain_get = await client.get(f"/v1/agents/{plain_id}")
    assert plain_get.status_code == 200
    assert "acp_extensions" not in plain_get.json()
