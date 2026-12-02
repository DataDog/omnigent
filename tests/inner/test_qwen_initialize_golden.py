"""Golden test verifying QwenExecutor initialize params remain untouched by ACP extensions."""

from __future__ import annotations

from typing import Any

import pytest

from omnigent.inner.qwen_executor import QwenExecutor


@pytest.mark.asyncio
async def test_qwen_initialize_params_unchanged() -> None:
    executor = QwenExecutor(qwen_path="qwen")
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
                },
            },
        )
    ]
