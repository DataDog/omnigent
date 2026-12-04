"""E2E: a generic ACP agent's per-turn usage reaches ``GET /v1/sessions/{id}`` and SSE.

Drives the real path with a hermetic fake ACP agent (``tests/_helpers/acp_agent``)
whose ``session/prompt`` result carries camelCase ``usage`` and no model:
acp_executor -> executor adapter -> ``response.completed`` -> server usage
accumulation -> live ``session.usage`` SSE event and durable session snapshot.
No browser is needed: assertions are on the HTTP snapshot and SSE stream.
"""

from __future__ import annotations

import json
import threading
import time

import httpx

from tests._helpers.acp_agent import FAKE_ACP_AGENT_REPLY, FAKE_ACP_AGENT_USAGE_SNAKE
from tests.e2e_ui.files.test_files_tab_survives_acp_reply import (  # noqa: F401  # pytest fixture
    acp_launcher_session,
)


def test_acp_model_less_usage_surfaces_as_session_token_usage(
    acp_launcher_session: tuple[str, str],  # noqa: F811
) -> None:
    """A model-less ACP turn's usage streams on ``session.usage`` and persists on reload."""
    base_url, session_id = acp_launcher_session
    usage_events: list[dict[str, object]] = []
    sse_ready = threading.Event()
    stop_sse = threading.Event()

    def _collect_sse() -> None:
        with httpx.Client(timeout=None) as stream_client:
            with stream_client.stream(
                "GET", f"{base_url}/v1/sessions/{session_id}/stream"
            ) as response:
                response.raise_for_status()
                sse_ready.set()
                for line in response.iter_lines():
                    if stop_sse.is_set():
                        break
                    if not line.startswith("data:"):
                        continue
                    payload = line.removeprefix("data:").strip()
                    if not payload:
                        continue
                    try:
                        event = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(event, dict) and event.get("type") == "session.usage":
                        usage_events.append(event)
                        if event.get("token_usage"):
                            break

    listener = threading.Thread(target=_collect_sse, daemon=True)
    listener.start()
    assert sse_ready.wait(timeout=10.0), "SSE stream did not connect"

    try:
        httpx.post(
            f"{base_url}/v1/sessions/{session_id}/events",
            json={
                "type": "message",
                "data": {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            },
            timeout=10.0,
        ).raise_for_status()

        snapshot: dict[str, object] = {}
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            snapshot = httpx.get(f"{base_url}/v1/sessions/{session_id}", timeout=10.0).json()
            replied = FAKE_ACP_AGENT_REPLY in str(snapshot.get("items"))
            if replied and snapshot.get("token_usage") and usage_events:
                break
            time.sleep(0.5)
    finally:
        stop_sse.set()
        listener.join(timeout=5.0)

    expected_token_usage = {**FAKE_ACP_AGENT_USAGE_SNAKE, "total_cost_usd": None}
    assert snapshot["harness"] == "acp"
    assert snapshot["usage_by_model"] is None
    assert snapshot["total_cost_usd"] is None
    assert snapshot["token_usage"] == expected_token_usage

    assert usage_events, "expected live session.usage SSE event"
    assert usage_events[-1]["conversation_id"] == session_id
    assert usage_events[-1].get("usage_by_model") is None
    assert usage_events[-1].get("total_cost_usd") is None
    assert usage_events[-1]["token_usage"] == expected_token_usage

    # Reconnect / reload snapshot persists identical totals with no double-counting.
    reloaded = httpx.get(f"{base_url}/v1/sessions/{session_id}", timeout=10.0).json()
    assert reloaded["token_usage"] == expected_token_usage
