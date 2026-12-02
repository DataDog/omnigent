"""Tests for ACP root text delta messageId and filtered acp_meta passthrough (I6)."""

from __future__ import annotations

import asyncio
import json
import shlex
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE
from omnigent.errors import ErrorCode, OmnigentError
from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
from omnigent.inner.acp_negotiation import configure_adapter_acp_extensions
from omnigent.inner.executor import TextChunk, TurnComplete
from omnigent.runtime import inflight_text, session_stream
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
from omnigent.runtime.harnesses._scaffold import TurnContext, _format_sse_event
from omnigent.runtime.harnesses.session_reports import SessionReportJournal
from omnigent.server.routes._sessions.common import _SERVER_STREAM_EVENT_ADAPTER
from omnigent.server.routes._sessions.helpers import (
    _format_sse,
    _publish_external_output_text_delta,
)
from omnigent.server.schemas import OutputTextDeltaEvent, SessionEventInput
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore

_SCRIPTED_ACP_AGENT = r"""
import json, sys

turns = json.loads(sys.argv[1])
turn_idx = 0

def send(payload):
    print(json.dumps(payload), flush=True)

for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    if method == "initialize":
        send(
            {
                "jsonrpc": "2.0",
                "id": msg["id"],
                "result": {
                    "protocolVersion": 1,
                    "agentCapabilities": {
                        "_meta": {
                            "com.example/demo": {"version": 1, "features": []},
                        }
                    },
                },
            }
        )
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"sessionId": "s-i6"}})
    elif method == "session/prompt":
        updates = turns[turn_idx] if turn_idx < len(turns) else []
        turn_idx += 1
        for update in updates:
            send(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {"sessionId": "s-i6", "update": update},
                }
            )
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"stopReason": "end_turn"}})
"""


def _chunk_update(
    text: str,
    *,
    message_id: Any = None,
    include_message_id: bool = True,
    meta: Any = None,
) -> dict[str, Any]:
    update: dict[str, Any] = {
        "sessionUpdate": "agent_message_chunk",
        "content": {"type": "text", "text": text},
    }
    if include_message_id and message_id is not None:
        update["messageId"] = message_id
    elif include_message_id and message_id == "":
        update["messageId"] = ""
    if meta is not None:
        update["_meta"] = meta
    return update


async def _run_scripted_turns(
    tmp_path: Path,
    turns: list[list[dict[str, Any]]],
    *,
    allowed: tuple[str, ...] = (),
    opted: tuple[str, ...] = (),
) -> list[list[tuple[OutputTextDeltaEvent, bytes]]]:
    agent_script = tmp_path / "scripted_acp_agent.py"
    agent_script.write_text(_SCRIPTED_ACP_AGENT, encoding="utf-8")
    cmd = shlex.join([sys.executable, str(agent_script), json.dumps(turns)])
    executor = AcpExecutor(
        AcpAgentConfig(command=cmd, acp_extensions=allowed, standard_subagents=False),
        cwd=str(tmp_path),
    )
    if opted:
        journal = SessionReportJournal(
            "conv_i6",
            server_identity="srv-i6",
            subscriber_generation="sub-i6",
            root=tmp_path / "journal",
        )
        journal.acquire_owner()
        configure_adapter_acp_extensions(
            executor,
            requested=list(opted),
            observed=True,
            report_features=[EXTENSION_RELAY_FEATURE],
            journal=journal,
        )
        executor.bind_session_action_origin("tok-i6", None, "gen-i6", "ctx-i6")

    adapter = ExecutorAdapter(lambda: executor, harness_label="ACP")
    turn_results: list[list[tuple[OutputTextDeltaEvent, bytes]]] = []
    try:
        for turn_number in range(len(turns)):
            queue: asyncio.Queue[Any] = asyncio.Queue()
            ctx = TurnContext(
                response_id=f"resp_{turn_number}",
                event_queue=queue,
                cancelled=asyncio.Event(),
            )
            saw_complete = False
            async for event in executor.run_turn(
                [{"role": "user", "content": f"turn {turn_number}"}], [], ""
            ):
                if isinstance(event, TurnComplete):
                    saw_complete = True
                if isinstance(event, TextChunk):
                    adapter._translate_event(event, ctx)
            assert saw_complete
            deltas: list[tuple[OutputTextDeltaEvent, bytes]] = []
            while not queue.empty():
                emitted = queue.get_nowait()
                assert isinstance(emitted, OutputTextDeltaEvent)
                deltas.append((emitted, _format_sse_event(emitted)))
            turn_results.append(deltas)
    finally:
        await executor.close()
    return turn_results


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "allowed",
    [
        (),
        ("com.example/demo@1",),  # granted in config, but session is NOT opted
    ],
)
async def test_non_opted_delta_bytes(
    tmp_path: Path,
    allowed: tuple[str, ...],
) -> None:
    """Non-opted sessions stay byte-identical on both harness and server SSE wires."""
    turns = [
        [
            _chunk_update(
                "Hello",
                message_id="msg-1",
                meta={"com.example/demo/actor": {"role": "lead"}},
            )
        ]
    ]
    results = await _run_scripted_turns(tmp_path, turns, allowed=allowed, opted=())
    assert len(results) == 1
    assert len(results[0]) == 1
    event, raw_bytes = results[0][0]
    assert event.message_id is None
    assert event.acp_meta is None
    assert raw_bytes == (
        b"event: response.output_text.delta\n"
        b'data: {"type":"response.output_text.delta","delta":"Hello"}\n\n'
    )

    # Server wire boundary: validated.model_dump() keeps message_id: null and omits acp_meta.
    dumped = event.model_dump(exclude_none=True)
    validated = _SERVER_STREAM_EVENT_ADAPTER.validate_python(dumped)
    server_frame = _format_sse("response.output_text.delta", validated.model_dump())
    expected_server_payload = {
        "sequence_number": None,
        "type": "response.output_text.delta",
        "delta": "Hello",
        "message_id": None,
        "index": None,
        "final": None,
    }
    assert server_frame == _format_sse("response.output_text.delta", expected_server_payload)
    assert "acp_meta" not in server_frame


@pytest.mark.asyncio
async def test_opted_delta_has_message_id(tmp_path: Path) -> None:
    """Opted root text deltas carry validated ACP messageId as message_id."""
    turns = [
        [
            _chunk_update(
                "Hello",
                message_id="msg-1",
                meta={"com.example/demo/speaker": "lead"},
            )
        ]
    ]
    results = await _run_scripted_turns(
        tmp_path,
        turns,
        allowed=("com.example/demo@1",),
        opted=("com.example/demo@1",),
    )
    event, raw_bytes = results[0][0]
    assert event.delta == "Hello"
    assert event.message_id == "msg-1"
    assert event.acp_meta == {"com.example/demo/speaker": "lead"}
    wire_json = json.loads(raw_bytes.decode().split("data: ", 1)[1])
    assert wire_json == {
        "type": "response.output_text.delta",
        "delta": "Hello",
        "message_id": "msg-1",
        "acp_meta": {"com.example/demo/speaker": "lead"},
    }


@pytest.mark.asyncio
async def test_acp_meta_on_message_switch(tmp_path: Path) -> None:
    """A -> A -> B -> A attaches acp_meta on every switch (including A again)."""
    turns = [
        [
            _chunk_update("a1", message_id="A", meta={"com.example/demo/speaker": "lead"}),
            _chunk_update("a2", message_id="A", meta={"com.example/demo/speaker": "lead"}),
            _chunk_update("b1", message_id="B", meta={"com.example/demo/speaker": "worker"}),
            _chunk_update("a3", message_id="A", meta={"com.example/demo/speaker": "lead-return"}),
        ]
    ]
    results = await _run_scripted_turns(
        tmp_path,
        turns,
        allowed=("com.example/demo@1",),
        opted=("com.example/demo@1",),
    )
    deltas = results[0]
    assert [(ev.delta, ev.message_id, ev.acp_meta) for ev, _ in deltas] == [
        ("a1", "A", {"com.example/demo/speaker": "lead"}),
        ("a2", "A", None),
        ("b1", "B", {"com.example/demo/speaker": "worker"}),
        ("a3", "A", {"com.example/demo/speaker": "lead-return"}),
    ]
    # Second chunk of A must omit acp_meta on the wire.
    assert b"acp_meta" not in deltas[1][1]


@pytest.mark.asyncio
async def test_acp_meta_on_first_delta_of_next_turn(tmp_path: Path) -> None:
    """Per-turn reset ensures the first delta of turn 2 carries acp_meta even if id repeats."""
    turns = [
        [
            _chunk_update("t1", message_id="A", meta={"com.example/demo/turn": 1}),
        ],
        [
            _chunk_update("t2-1", message_id="A", meta={"com.example/demo/turn": 2}),
            _chunk_update("t2-2", message_id="A", meta={"com.example/demo/turn": 2}),
        ],
    ]
    results = await _run_scripted_turns(
        tmp_path,
        turns,
        allowed=("com.example/demo@1",),
        opted=("com.example/demo@1",),
    )
    assert [(ev.delta, ev.message_id, ev.acp_meta) for ev, _ in results[0]] == [
        ("t1", "A", {"com.example/demo/turn": 1}),
    ]
    assert [(ev.delta, ev.message_id, ev.acp_meta) for ev, _ in results[1]] == [
        ("t2-1", "A", {"com.example/demo/turn": 2}),
        ("t2-2", "A", None),
    ]


@pytest.mark.asyncio
async def test_foreign_meta_keys_dropped(tmp_path: Path) -> None:
    """Only opted namespace keys (exact or ns/...) pass through; siblings/foreign drop."""
    turns = [
        [
            _chunk_update(
                "mixed",
                message_id="m1",
                meta={
                    "com.example/demo": {"root": True},
                    "com.example/demo/actor": {"role": "lead"},
                    "com.example/demo2/spoof": {"role": "evil"},
                    "com.other/ns/key": "drop",
                    "plain": "drop",
                },
            ),
            _chunk_update(
                "foreign-only",
                message_id="m2",
                meta={
                    "com.example/demo2/spoof": {"role": "evil"},
                    "com.other/ns/key": "drop",
                },
            ),
        ]
    ]
    results = await _run_scripted_turns(
        tmp_path,
        turns,
        allowed=("com.example/demo@1",),
        opted=("com.example/demo@1",),
    )
    ev1, _ = results[0][0]
    ev2, raw2 = results[0][1]
    assert ev1.acp_meta == {
        "com.example/demo": {"root": True},
        "com.example/demo/actor": {"role": "lead"},
    }
    assert ev2.message_id == "m2"
    assert ev2.acp_meta is None
    assert b"acp_meta" not in raw2


@pytest.mark.asyncio
async def test_invalid_message_id_ignored(tmp_path: Path) -> None:
    """Missing, empty, non-str, or >512-char messageId carries no meta and leaves slot intact."""
    max_valid_id = "x" * 512
    too_long_id = "y" * 513
    turns = [
        [
            _chunk_update("a1", message_id="A", meta={"com.example/demo/k": 1}),
            _chunk_update(
                "missing",
                include_message_id=False,
                meta={"com.example/demo/k": 2},
            ),
            _chunk_update("empty", message_id="", meta={"com.example/demo/k": 3}),
            _chunk_update("non-str", message_id=42, meta={"com.example/demo/k": 4}),
            _chunk_update("too-long", message_id=too_long_id, meta={"com.example/demo/k": 5}),
            # Slot must still be "A", so this second "A" must NOT re-attach acp_meta.
            _chunk_update("a2", message_id="A", meta={"com.example/demo/k": 6}),
            # Exact 512-char id is valid and switches the slot.
            _chunk_update("max-ok", message_id=max_valid_id, meta={"com.example/demo/k": 7}),
        ]
    ]
    results = await _run_scripted_turns(
        tmp_path,
        turns,
        allowed=("com.example/demo@1",),
        opted=("com.example/demo@1",),
    )
    assert [(ev.delta, ev.message_id, ev.acp_meta) for ev, _ in results[0]] == [
        ("a1", "A", {"com.example/demo/k": 1}),
        ("missing", None, None),
        ("empty", None, None),
        ("non-str", None, None),
        ("too-long", None, None),
        ("a2", "A", None),
        ("max-ok", max_valid_id, {"com.example/demo/k": 7}),
    ]


@pytest.mark.asyncio
async def test_server_republish_paths_preserve_acp_meta_and_persist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """External delta, inflight_text, server SSE validation, and runner relay preserve acp_meta."""
    inflight_text.reset_for_tests()
    try:
        # 1. External delta helper preserves acp_meta and validates type.
        published: list[tuple[str, dict[str, Any]]] = []
        monkeypatch.setattr(
            session_stream,
            "publish",
            lambda sid, ev: (published.append((sid, ev)), 1)[1],
        )
        _publish_external_output_text_delta(
            "conv_ext",
            SessionEventInput(
                type="external_output_text_delta",
                data={
                    "delta": "hi",
                    "message_id": "m1",
                    "acp_meta": {"com.example/demo/k": "v"},
                },
            ),
        )
        assert published == [
            (
                "conv_ext",
                {
                    "type": "response.output_text.delta",
                    "delta": "hi",
                    "message_id": "m1",
                    "acp_meta": {"com.example/demo/k": "v"},
                },
            )
        ]
        with pytest.raises(OmnigentError) as bad_meta:
            _publish_external_output_text_delta(
                "conv_ext",
                SessionEventInput(
                    type="external_output_text_delta",
                    data={"delta": "hi", "acp_meta": "not-a-dict"},
                ),
            )
        assert bad_meta.value.code == ErrorCode.INVALID_INPUT

        # 2. inflight_text live return and reconnect snapshot preserve acp_meta.
        monkeypatch.undo()
        delta_1 = {
            "type": "response.output_text.delta",
            "delta": "Hello ",
            "message_id": "m1",
            "acp_meta": {"com.example/demo/actor": {"role": "lead"}},
        }
        delta_2 = {
            "type": "response.output_text.delta",
            "delta": "world",
            "message_id": "m1",
        }
        assert inflight_text.record_publish("conv_inflight", delta_1) == delta_1
        assert inflight_text.record_publish("conv_inflight", delta_2) == delta_2
        snap = inflight_text.snapshot_for("conv_inflight")
        assert len(snap) == 1
        assert snap[0]["delta"] == "Hello world"
        assert snap[0]["message_id"] == "m1"
        assert snap[0]["acp_meta"] == {"com.example/demo/actor": {"role": "lead"}}

        # 3. Server SSE validator preserves acp_meta on opted frames.
        validated = _SERVER_STREAM_EVENT_ADAPTER.validate_python(delta_1)
        assert isinstance(validated, OutputTextDeltaEvent)
        dumped = validated.model_dump()
        assert dumped["acp_meta"] == {"com.example/demo/actor": {"role": "lead"}}

        # 4. Server runner relay forwards message_id + acp_meta live and persists text.
        from omnigent.server.routes import sessions as sessions_module

        sessions_module._runner_relay_tasks.clear()
        db_uri = f"sqlite:///{tmp_path / 'relay.db'}"
        store = SqlAlchemyConversationStore(db_uri)
        conv = store.create_conversation()
        session_id = conv.id
        turn_events = [
            {"type": "session.heartbeat"},
            {"type": "response.in_progress", "response": {"id": "resp_acp_1", "model": "acp"}},
            {
                "type": "response.output_text.delta",
                "delta": "Hello ",
                "message_id": "m1",
                "acp_meta": {"com.example/demo/actor": {"role": "lead"}},
            },
            {
                "type": "response.output_text.delta",
                "delta": "world.",
                "message_id": "m1",
            },
            {"type": "response.completed", "response": {"id": "resp_acp_1", "model": "acp"}},
        ]

        class _Stream(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                for ev in turn_events:
                    yield f"data: {json.dumps(ev)}\n\n".encode()
                yield b"data: [DONE]\n\n"

        runner_client = httpx.AsyncClient(
            base_url="http://runner",
            transport=httpx.MockTransport(lambda _req: httpx.Response(200, stream=_Stream())),
        )
        live_events: list[dict[str, Any]] = []
        ready_sub = asyncio.Event()

        async def _consume() -> None:
            async for ev in session_stream.subscribe(session_id):
                live_events.append(ev)
                if ev.get("type") == "response.completed":
                    break

        sub_task = asyncio.create_task(_consume())
        # Give subscriber a tick to register.
        await asyncio.sleep(0.02)
        ready_sub.set()
        try:
            await sessions_module._relay_runner_stream(
                session_id,
                runner_client,
                conversation_store=store,
            )
            await asyncio.wait_for(sub_task, timeout=5.0)
        finally:
            await runner_client.aclose()
            session_stream.close(session_id)
            sessions_module._runner_relay_tasks.clear()

        live_deltas = [e for e in live_events if e.get("type") == "response.output_text.delta"]
        assert live_deltas == [
            {
                "type": "response.output_text.delta",
                "delta": "Hello ",
                "message_id": "m1",
                "acp_meta": {"com.example/demo/actor": {"role": "lead"}},
            },
            {
                "type": "response.output_text.delta",
                "delta": "world.",
                "message_id": "m1",
            },
        ]
        persisted_msgs = [it for it in store.list_items(session_id).data if it.type == "message"]
        assert len(persisted_msgs) == 1
        api_msg = persisted_msgs[0].to_api_dict()
        assert api_msg["content"] == [{"type": "output_text", "text": "Hello world."}]
        assert "acp_meta" not in api_msg
    finally:
        inflight_text.reset_for_tests()
