"""End-to-end fake-ACP-agent tests for opted ACP files, images, and resource_link passthrough."""

from __future__ import annotations

import base64
import hashlib
import json
import shlex
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import yaml

from omnigent.errors import ErrorCode
from omnigent.inner.acp_prompt_blocks import ACP_ATTACHMENT_MAX_BYTES
from tests._helpers.polling import poll_until
from tests._helpers.server_runner import server_runner
from tests._helpers.session import bind_session_runner

_FAKE_ACP_ATTACHMENT_AGENT = r"""
import json
import sys
import time
from pathlib import Path

root = Path(sys.argv[1])
caps = json.loads(sys.argv[2])
log_path = root / "prompts.jsonl"

def send(payload):
    print(json.dumps(payload), flush=True)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {
                    "promptCapabilities": caps,
                    "_meta": {"com.example/attach": {"version": 1, "features": ["v1"]}},
                },
            },
        })
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"sessionId": f"s-{root.name}"}})
    elif method == "session/prompt":
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(msg["params"]) + "\n")
        deadline = time.monotonic() + 30.0
        while (root / "hold").exists():
            assert time.monotonic() < deadline, "test did not release held turn"
            time.sleep(0.02)
        sid = msg["params"]["sessionId"]
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "ack"},
                },
            },
        })
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"stopReason": "end_turn"}})
"""


@contextmanager
def _capture_sse_events(base_url: str, session_id: str) -> Iterator[list[dict[str, Any]]]:
    """Collect live SSE JSON events for *session_id* after confirmed subscription."""
    events: list[dict[str, Any]] = []
    ready = threading.Event()
    stop = threading.Event()
    errors: list[BaseException] = []
    stream_client = httpx.Client(base_url=base_url, timeout=None)

    def _reader() -> None:
        try:
            with stream_client.stream("GET", f"/v1/sessions/{session_id}/stream") as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if stop.is_set():
                        break
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        events.append(parsed)
                        if parsed.get("type") == "session.heartbeat":
                            ready.set()
            if not stop.is_set() and not ready.is_set():
                errors.append(RuntimeError("SSE stream closed before emitting session.heartbeat"))
                ready.set()
        except BaseException as exc:
            if not stop.is_set():
                errors.append(exc)
            ready.set()

    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()
    assert ready.wait(timeout=10.0), "SSE stream did not confirm subscription in time"
    if errors:
        stop.set()
        stream_client.close()
        thread.join(timeout=5.0)
        raise AssertionError(f"SSE stream failed before readiness: {errors[0]!r}") from errors[0]
    try:
        yield events
    finally:
        stop.set()
        stream_client.close()
        thread.join(timeout=5.0)
    if errors:
        raise AssertionError(f"SSE stream failed during capture: {errors[0]!r}") from errors[0]


def _read_prompts(probe_dir: Path) -> list[dict[str, Any]]:
    log_path = probe_dir / "prompts.jsonl"
    if not log_path.exists():
        return []
    return [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _create_builtin_agent_session(
    client: httpx.Client,
    *,
    agent_id: str,
    acp_extensions: list[str] | None = None,
) -> str:
    payload: dict[str, Any] = {"agent_id": agent_id}
    if acp_extensions is not None:
        payload["acp_extensions"] = acp_extensions
    resp = client.post("/v1/sessions", json=payload)
    assert resp.status_code == 201, resp.text
    body = resp.json()
    return body.get("id") or body["session_id"]


def _wait_session_idle(
    client: httpx.Client, session_id: str, *, timeout_s: float = 30.0
) -> dict[str, Any]:
    result: dict[str, Any] = {}

    def _ready() -> bool:
        snap = client.get(f"/v1/sessions/{session_id}")
        if snap.status_code == 200:
            body = snap.json()
            if body.get("status") == "idle":
                result.update(body)
                return True
        return False

    poll_until(_ready, timeout_s=timeout_s, interval_s=0.1)
    return result


def test_acp_files_images_passthrough_e2e(tmp_path: Path) -> None:
    """Exercise image/JSON/binary/resource_link passthrough, injection, 413, 422, and legacy."""
    script_path = tmp_path / "fake_acp_agent.py"
    script_path.write_text(_FAKE_ACP_ATTACHMENT_AGENT, encoding="utf-8")

    full_probe = tmp_path / "full"
    text_probe = tmp_path / "textonly"
    plain_probe = tmp_path / "plain"
    for directory in (full_probe, text_probe, plain_probe):
        directory.mkdir()

    full_cmd = shlex.join(
        [
            sys.executable,
            str(script_path),
            str(full_probe),
            json.dumps({"image": True, "embeddedContext": True, "audio": False}),
        ]
    )
    text_cmd = shlex.join(
        [
            sys.executable,
            str(script_path),
            str(text_probe),
            json.dumps({"image": False, "embeddedContext": False, "audio": False}),
        ]
    )
    plain_cmd = shlex.join(
        [
            sys.executable,
            str(script_path),
            str(plain_probe),
            json.dumps({"image": True, "embeddedContext": True, "audio": False}),
        ]
    )

    config_home = tmp_path / "config"
    config_home.mkdir()
    (config_home / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "acp": {
                    "agents": [
                        {
                            "name": "fullattach",
                            "command": full_cmd,
                            "acp_extensions": ["com.example/attach@1"],
                        },
                        {
                            "name": "textonly",
                            "command": text_cmd,
                            "acp_extensions": ["com.example/attach@1"],
                        },
                        {
                            "name": "plainacp",
                            "command": plain_cmd,
                        },
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    repo = Path(__file__).resolve().parents[2]
    env = {
        "OMNIGENT_AUTH_PROVIDER": "header",
        "OMNIGENT_AUTH_ENABLED": "0",
        "OMNIGENT_CONFIG_HOME": str(config_home),
        "OPENAI_API_KEY": "unused-test-key",
    }

    with server_runner(
        tmp_path / "stack", server_env=env, server_cwd=repo, poll_interval=0.1
    ) as stack:
        stack.start_runner(cwd=repo, env=env)
        with httpx.Client(base_url=stack.base_url, timeout=60, trust_env=False) as client:
            agents_resp = client.get("/v1/agents")
            assert agents_resp.status_code == 200, agents_resp.text
            agents_by_name = {a["name"]: a["id"] for a in agents_resp.json()["data"]}
            assert "fullattach" in agents_by_name
            assert "textonly" in agents_by_name
            assert "plainacp" in agents_by_name

            # 1. Opted session: upload PNG, JSON, binary; verify passthrough + exact SHA-256.
            full_sid = _create_builtin_agent_session(
                client,
                agent_id=agents_by_name["fullattach"],
                acp_extensions=["com.example/attach@1"],
            )
            bind_session_runner(client.patch, stack.base_url, full_sid, stack.runner_id)

            png_bytes = b"\x89PNG\r\n\x1a\n" + bytes(range(128))
            json_bytes = b'{"feature": "acp-attachments", "items": [1, 2, 3]}\n'
            bin_bytes = bytes(range(256))

            png_up = client.post(
                f"/v1/sessions/{full_sid}/resources/files",
                files={"file": ("shot.png", png_bytes, "image/png")},
            )
            assert png_up.status_code == 201, png_up.text
            png_id = png_up.json()["id"]

            json_up = client.post(
                f"/v1/sessions/{full_sid}/resources/files",
                files={"file": ("payload.json", json_bytes, "application/json")},
            )
            assert json_up.status_code == 201, json_up.text
            json_id = json_up.json()["id"]

            bin_up = client.post(
                f"/v1/sessions/{full_sid}/resources/files",
                files={"file": ("raw.bin", bin_bytes, "application/octet-stream")},
            )
            assert bin_up.status_code == 201, bin_up.text
            bin_id = bin_up.json()["id"]

            # Exact 25 MiB accepted; 25 MiB + 1 byte returns 413 attachment_too_large.
            exact_up = client.post(
                f"/v1/sessions/{full_sid}/resources/files",
                files={
                    "file": (
                        "exact.bin",
                        b"z" * ACP_ATTACHMENT_MAX_BYTES,
                        "application/octet-stream",
                    )
                },
            )
            assert exact_up.status_code == 201, exact_up.text
            over_up = client.post(
                f"/v1/sessions/{full_sid}/resources/files",
                files={
                    "file": (
                        "too_big.bin",
                        b"z" * (ACP_ATTACHMENT_MAX_BYTES + 1),
                        "application/octet-stream",
                    )
                },
            )
            assert over_up.status_code == 413
            assert over_up.json()["error"]["code"] == ErrorCode.ATTACHMENT_TOO_LARGE

            # Hold turn 1 so we can also exercise next-turn queued injection with attachments!
            (full_probe / "hold").touch()
            turn1_content = [
                {"type": "input_text", "text": "turn one"},
                {"type": "input_image", "file_id": png_id},
                {"type": "input_file", "file_id": json_id},
                {"type": "input_file", "file_id": bin_id},
                {
                    "type": "resource_link",
                    "uri": "file:///workspace/schema.json",
                    "name": "schema.json",
                    "mimeType": "application/json",
                },
            ]
            t1_resp = client.post(
                f"/v1/sessions/{full_sid}/events",
                json={"type": "message", "data": {"role": "user", "content": turn1_content}},
            )
            assert t1_resp.status_code == 202, t1_resp.text

            poll_until(
                lambda: len(_read_prompts(full_probe)) >= 1,
                timeout_s=30,
                interval_s=0.1,
            )

            # Queue turn 2 while turn 1 is still active (next-turn injection).
            turn2_content = [
                {"type": "input_text", "text": "queued follow-up"},
                {"type": "input_image", "file_id": png_id},
                {"type": "input_file", "file_id": json_id},
                {
                    "type": "resource_link",
                    "uri": "file:///workspace/next.json",
                    "name": "next.json",
                },
            ]
            t2_resp = client.post(
                f"/v1/sessions/{full_sid}/events",
                json={"type": "message", "data": {"role": "user", "content": turn2_content}},
            )
            assert t2_resp.status_code == 202, t2_resp.text

            # Release turn 1 and wait for turn 2 to run and settle.
            (full_probe / "hold").unlink()
            poll_until(
                lambda: len(_read_prompts(full_probe)) >= 2,
                timeout_s=30,
                interval_s=0.1,
            )
            snap_full = _wait_session_idle(client, full_sid)

            # Verify prompt_capabilities persisted in acp_session_observation.
            assert snap_full["acp_session_observation"]["prompt_capabilities"] == {
                "image": True,
                "embeddedContext": True,
                "audio": False,
            }

            prompts = _read_prompts(full_probe)
            assert len(prompts) == 2

            # Turn 1 blocks: exact count, order, no duplication/flattening, byte-for-byte SHA-256.
            p1 = prompts[0]["prompt"]
            assert [b["type"] for b in p1] == [
                "text",
                "image",
                "resource",
                "resource",
                "resource_link",
            ]
            assert "turn one" in p1[0]["text"]
            assert p1[1]["mimeType"] == "image/png"
            assert _sha256(base64.b64decode(p1[1]["data"])) == _sha256(png_bytes)
            assert p1[2]["resource"] == {
                "uri": f"omnigent://files/{json_id}/payload.json",
                "mimeType": "application/json",
                "text": json_bytes.decode("utf-8"),
            }
            assert _sha256(p1[2]["resource"]["text"].encode("utf-8")) == _sha256(json_bytes)
            assert p1[3]["resource"]["uri"] == f"omnigent://files/{bin_id}/raw.bin"
            assert p1[3]["resource"]["mimeType"] == "application/octet-stream"
            assert _sha256(base64.b64decode(p1[3]["resource"]["blob"])) == _sha256(bin_bytes)
            assert p1[4] == {
                "type": "resource_link",
                "uri": "file:///workspace/schema.json",
                "name": "schema.json",
                "mimeType": "application/json",
            }

            # Turn 2 (queued next-turn injection) preserved all blocks intact.
            p2 = prompts[1]["prompt"]
            assert [b["type"] for b in p2] == ["text", "image", "resource", "resource_link"]
            assert p2[0] == {"type": "text", "text": "queued follow-up"}
            assert _sha256(base64.b64decode(p2[1]["data"])) == _sha256(png_bytes)
            assert p2[2]["resource"] == {
                "uri": f"omnigent://files/{json_id}/payload.json",
                "mimeType": "application/json",
                "text": json_bytes.decode("utf-8"),
            }
            assert p2[3] == {
                "type": "resource_link",
                "uri": "file:///workspace/next.json",
                "name": "next.json",
            }

            # Warm-turn unadvertised input_audio returns synchronous 422 with zero persisted
            # user items, zero session.input.consumed SSE events, and zero session/prompt.
            # Follow with a known-good event on the SAME live SSE stream to prove the observer
            # was actively receiving events during the negative assertion.
            items_before = len(snap_full["items"])
            with _capture_sse_events(stack.base_url, full_sid) as full_sse_events:
                audio_resp = client.post(
                    f"/v1/sessions/{full_sid}/events",
                    json={
                        "type": "message",
                        "data": {
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_audio",
                                    "mimeType": "audio/wav",
                                    "data": base64.b64encode(b"RIFF....WAVE").decode(),
                                }
                            ],
                        },
                    },
                )
                assert audio_resp.status_code == 422
                assert audio_resp.json()["error"]["code"] == (
                    ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED
                )
                assert len(_read_prompts(full_probe)) == 2
                assert len(client.get(f"/v1/sessions/{full_sid}").json()["items"]) == items_before
                assert not any(
                    ev.get("type") == "session.input.consumed" for ev in full_sse_events
                )

                probe_ok = client.post(
                    f"/v1/sessions/{full_sid}/events",
                    json={
                        "type": "message",
                        "data": {
                            "role": "user",
                            "content": [{"type": "input_text", "text": "post-422-probe"}],
                        },
                    },
                )
                assert probe_ok.status_code == 202, probe_ok.text
                poll_until(
                    lambda: any(ev.get("type") == "response.completed" for ev in full_sse_events),
                    timeout_s=30,
                    interval_s=0.1,
                )
            _wait_session_idle(client, full_sid)
            assert len(_read_prompts(full_probe)) == 3
            full_consumed = [
                ev for ev in full_sse_events if ev.get("type") == "session.input.consumed"
            ]
            assert len(full_consumed) == 1
            assert (full_consumed[0].get("data") or {}).get("item_id") == (
                probe_ok.json()["item_id"]
            )

            # 2. Text-only opted agent: cold-turn refusal + post-observation 422 + recovery turn.
            text_sid = _create_builtin_agent_session(
                client,
                agent_id=agents_by_name["textonly"],
                acp_extensions=["com.example/attach@1"],
            )
            bind_session_runner(client.patch, stack.base_url, text_sid, stack.runner_id)

            snap_text: dict[str, Any] = {}
            with _capture_sse_events(stack.base_url, text_sid) as cold_sse_events:
                cold_resp = client.post(
                    f"/v1/sessions/{text_sid}/events",
                    json={
                        "type": "message",
                        "data": {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": "COLD-REJECT-SENTINEL"},
                                {
                                    "type": "input_image",
                                    "image_url": (
                                        f"data:image/png;base64,{base64.b64encode(png_bytes).decode()}"
                                    ),
                                },
                            ],
                        },
                    },
                )
                assert cold_resp.status_code == 202, cold_resp.text

                def _obs_and_failed_sse_ready() -> bool:
                    if not any(ev.get("type") == "response.failed" for ev in cold_sse_events):
                        return False
                    snap = client.get(f"/v1/sessions/{text_sid}").json()
                    obs = snap.get("acp_session_observation") or {}
                    if snap.get("status") == "failed" and "prompt_capabilities" in obs:
                        snap_text.update(snap)
                        return True
                    return False

                poll_until(_obs_and_failed_sse_ready, timeout_s=30, interval_s=0.1)

            failed_events = [ev for ev in cold_sse_events if ev.get("type") == "response.failed"]
            assert failed_events, f"Expected response.failed SSE event, got: {cold_sse_events}"
            failed_payload = failed_events[-1]
            failed_response = failed_payload.get("response")
            failed_error = (
                failed_response.get("error")
                if isinstance(failed_response, dict)
                else failed_payload.get("error")
            ) or {}
            assert failed_error.get("code") == ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED
            assert failed_error.get("undelivered") is True
            assert (snap_text.get("last_task_error") or {}).get("code") == (
                ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED
            )
            assert (snap_text.get("last_task_error") or {}).get("undelivered") is True
            cold_item_id = cold_resp.json()["item_id"]
            cold_items = client.get(f"/v1/sessions/{text_sid}/items").json()["data"]
            cold_user_item = next(i for i in cold_items if i["id"] == cold_item_id)
            assert cold_user_item["status"] == "failed"
            cold_error_items = [
                i
                for i in cold_items
                if i["type"] == "error"
                and i.get("code") == ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED
            ]
            assert cold_error_items
            assert cold_error_items[-1].get("undelivered") is True
            assert snap_text["acp_session_observation"]["prompt_capabilities"] == {
                "image": False,
                "embeddedContext": False,
                "audio": False,
            }
            # Zero session/prompt reached the agent on the cold refusal!
            assert _read_prompts(text_probe) == []

            # Post-observation warm-turn 422: no item, no input.consumed, no prompt.
            # Keep the live SSE stream open through the known-good recovery turn so
            # its arrival proves the stream was live during the negative assertion.
            text_items_before = len(snap_text["items"])
            with _capture_sse_events(stack.base_url, text_sid) as text_sse_events:
                refuse_file = client.post(
                    f"/v1/sessions/{text_sid}/events",
                    json={
                        "type": "message",
                        "data": {
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_file",
                                    "filename": "a.json",
                                    "file_data": (
                                        f"data:application/json;base64,{base64.b64encode(json_bytes).decode()}"
                                    ),
                                }
                            ],
                        },
                    },
                )
                assert refuse_file.status_code == 422
                assert (
                    refuse_file.json()["error"]["code"]
                    == ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED
                )
                assert _read_prompts(text_probe) == []
                text_items = client.get(f"/v1/sessions/{text_sid}").json()["items"]
                assert len(text_items) == text_items_before
                assert not any(
                    ev.get("type") == "session.input.consumed" for ev in text_sse_events
                )

                # Preserved session still handles a plain text turn cleanly on the same stream.
                ok_text = client.post(
                    f"/v1/sessions/{text_sid}/events",
                    json={
                        "type": "message",
                        "data": {
                            "role": "user",
                            "content": [{"type": "input_text", "text": "still alive"}],
                        },
                    },
                )
                assert ok_text.status_code == 202, ok_text.text
                poll_until(
                    lambda: any(ev.get("type") == "response.completed" for ev in text_sse_events),
                    timeout_s=30,
                    interval_s=0.1,
                )
            _wait_session_idle(client, text_sid)
            recovery_prompts = _read_prompts(text_probe)
            assert len(recovery_prompts) == 1
            recovery_prompt_text = " ".join(
                block.get("text", "")
                for block in recovery_prompts[0]["prompt"]
                if block.get("type") == "text"
            )
            assert "still alive" in recovery_prompt_text
            assert "COLD-REJECT-SENTINEL" not in recovery_prompt_text
            assert "Conversation so far" not in recovery_prompt_text
            text_consumed = [
                ev for ev in text_sse_events if ev.get("type") == "session.input.consumed"
            ]
            assert len(text_consumed) == 1
            assert (text_consumed[0].get("data") or {}).get("item_id") == ok_text.json()["item_id"]

            # 3. Non-opted ACP session remains completely unchanged.
            plain_sid = _create_builtin_agent_session(
                client,
                agent_id=agents_by_name["plainacp"],
            )
            bind_session_runner(client.patch, stack.base_url, plain_sid, stack.runner_id)

            # Binary upload still gets legacy 415 on non-opted ACP session.
            plain_bin_resp = client.post(
                f"/v1/sessions/{plain_sid}/resources/files",
                files={"file": ("raw.bin", bin_bytes, "application/octet-stream")},
            )
            assert plain_bin_resp.status_code == 415

            plain_txt_resp = client.post(
                f"/v1/sessions/{plain_sid}/resources/files",
                files={"file": ("notes.txt", b"hello legacy", "text/plain")},
            )
            assert plain_txt_resp.status_code == 201
            plain_txt_id = plain_txt_resp.json()["id"]

            plain_ev = client.post(
                f"/v1/sessions/{plain_sid}/events",
                json={
                    "type": "message",
                    "data": {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "legacy msg"},
                            {"type": "input_file", "file_id": plain_txt_id},
                        ],
                    },
                },
            )
            assert plain_ev.status_code == 202, plain_ev.text
            poll_until(
                lambda: len(_read_prompts(plain_probe)) >= 1,
                timeout_s=30,
                interval_s=0.1,
            )
            snap_plain = _wait_session_idle(client, plain_sid)
            plain_prompts = _read_prompts(plain_probe)
            assert len(plain_prompts) == 1
            # Legacy behavior flattens input_file to text marker; no resource block emitted.
            assert all(b["type"] != "resource" for b in plain_prompts[0]["prompt"])
            assert "--- attached file: notes.txt ---" in plain_prompts[0]["prompt"][0]["text"]
            plain_obs = snap_plain.get("acp_session_observation") or {}
            assert "prompt_capabilities" not in plain_obs
