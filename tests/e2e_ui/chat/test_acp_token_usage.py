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


def _run_turn_and_collect_usage(
    base_url: str,
    session_id: str,
    prompt_text: str,
    *,
    expected_total_tokens: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Connect a fresh SSE listener, send one user turn, and wait for snapshot + SSE."""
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
                        token_usage = event.get("token_usage")
                        if (
                            isinstance(token_usage, dict)
                            and token_usage.get("total_tokens") == expected_total_tokens
                        ):
                            break

    listener = threading.Thread(target=_collect_sse, daemon=True)
    listener.start()
    assert sse_ready.wait(timeout=10.0), "SSE stream did not connect"

    try:
        httpx.post(
            f"{base_url}/v1/sessions/{session_id}/events",
            json={
                "type": "message",
                "data": {"role": "user", "content": [{"type": "input_text", "text": prompt_text}]},
            },
            timeout=10.0,
        ).raise_for_status()

        snapshot: dict[str, object] = {}
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            snapshot = httpx.get(f"{base_url}/v1/sessions/{session_id}", timeout=10.0).json()
            token_usage = snapshot.get("token_usage")
            replied = FAKE_ACP_AGENT_REPLY in str(snapshot.get("items"))
            if (
                replied
                and isinstance(token_usage, dict)
                and token_usage.get("total_tokens") == expected_total_tokens
                and usage_events
            ):
                break
            time.sleep(0.5)
    finally:
        stop_sse.set()
        listener.join(timeout=5.0)

    return snapshot, usage_events


def test_acp_model_less_usage_surfaces_as_session_token_usage(
    acp_launcher_session: tuple[str, str],  # noqa: F811
) -> None:
    """A model-less ACP turn's usage streams on ``session.usage`` and accumulates across resume."""
    base_url, session_id = acp_launcher_session

    # Turn 1: verify GET snapshot and HTTP SSE wire event (which re-dumps validated
    # ServerStreamEvent models, so optional unpriced fields serialize as null).
    snapshot_1, sse_events_1 = _run_turn_and_collect_usage(
        base_url,
        session_id,
        "hi",
        expected_total_tokens=FAKE_ACP_AGENT_USAGE_SNAKE["total_tokens"],
    )
    expected_turn_1 = {**FAKE_ACP_AGENT_USAGE_SNAKE, "total_cost_usd": None}

    assert snapshot_1["harness"] == "acp"
    assert snapshot_1["usage_by_model"] is None
    assert snapshot_1["total_cost_usd"] is None
    assert snapshot_1["token_usage"] == expected_turn_1

    assert sse_events_1, "expected live session.usage SSE event on turn 1"
    sse_1 = sse_events_1[-1]
    assert sse_1["conversation_id"] == session_id
    assert sse_1["usage_by_model"] is None
    assert sse_1["total_cost_usd"] is None
    assert sse_1["token_usage"] == expected_turn_1

    # Reconnect / reload snapshot persists identical turn-1 totals with no double-counting.
    reloaded_1 = httpx.get(f"{base_url}/v1/sessions/{session_id}", timeout=10.0).json()
    assert reloaded_1["token_usage"] == expected_turn_1

    # Turn 2 after reconnect/reload: cumulative totals double cleanly on both SSE and GET.
    expected_turn_2 = {
        **{k: v * 2 for k, v in FAKE_ACP_AGENT_USAGE_SNAKE.items()},
        "total_cost_usd": None,
    }
    snapshot_2, sse_events_2 = _run_turn_and_collect_usage(
        base_url,
        session_id,
        "hi again",
        expected_total_tokens=expected_turn_2["total_tokens"],
    )

    assert snapshot_2["usage_by_model"] is None
    assert snapshot_2["total_cost_usd"] is None
    assert snapshot_2["token_usage"] == expected_turn_2

    assert sse_events_2, "expected live session.usage SSE event on turn 2"
    sse_2 = sse_events_2[-1]
    assert sse_2["conversation_id"] == session_id
    assert sse_2["usage_by_model"] is None
    assert sse_2["total_cost_usd"] is None
    assert sse_2["token_usage"] == expected_turn_2

    reloaded_2 = httpx.get(f"{base_url}/v1/sessions/{session_id}", timeout=10.0).json()
    assert reloaded_2["token_usage"] == expected_turn_2
