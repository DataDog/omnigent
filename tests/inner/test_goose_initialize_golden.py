"""Golden test verifying GooseExecutor initialize params remain untouched by ACP extensions."""

from __future__ import annotations

from typing import Any

import pytest

from omnigent.inner.goose_executor import GooseExecutor


@pytest.mark.asyncio
async def test_goose_initialize_params_unchanged() -> None:
    executor = GooseExecutor(goose_path="goose")
    sent: list[tuple[str, dict[str, Any]]] = []

    async def fake_rpc(
        method: str, params: dict[str, Any], *, timeout: float = 0.0
    ) -> dict[str, Any]:
        sent.append((method, params))
        return {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"protocolVersion": 1, "agentCapabilities": {}},
        }

    executor._rpc = fake_rpc  # type: ignore[method-assign]
    await executor._ensure_initialized()

    assert sent == [
        (
            "initialize",
            {
                "protocolVersion": 1,
                "clientInfo": {"name": "omnigent", "version": "1.0"},
                "clientCapabilities": {
                    "fs": {"readTextFile": False, "writeTextFile": False},
                    "terminal": False,
                },
            },
        )
    ]
