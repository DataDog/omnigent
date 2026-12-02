"""Persisted turn identity crosses server, runner, adapter and ACP stdio."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import httpx
import yaml

from tests._helpers.acp_agent import FAKE_ACP_AGENT_SCRIPT
from tests._helpers.polling import poll_until
from tests._helpers.server_runner import server_runner
from tests._helpers.session import (
    bind_session_runner,
    bundle_files,
    post_session_bundle,
    send_user_text,
)


def test_acp_prompt_names_readable_input_item(tmp_path: Path) -> None:
    """A cold helper, queued replies and a skill all name already-readable items."""
    probe = tmp_path / "probe"
    probe.mkdir()
    agent_script = probe / "agent.py"
    prompt_anchor = '        sid = msg["params"]["sessionId"]'
    session_anchor = '    elif method == "session/new":'
    assert prompt_anchor in FAKE_ACP_AGENT_SCRIPT
    assert session_anchor in FAKE_ACP_AGENT_SCRIPT
    agent_script.write_text(
        f"#!{sys.executable}\n"
        + FAKE_ACP_AGENT_SCRIPT.replace(
            prompt_anchor,
            """        import time, urllib.request
        from pathlib import Path
        root = Path(__file__).parent
        chat = (root / "chat").read_text()
        url = (root / "url").read_text() + "/v1/sessions/" + chat + "/items"
        with urllib.request.urlopen(url) as response:
            items = json.load(response)["data"]
        item_id = msg["params"]["_meta"]["ai.omnigent/inputItemId"]
        assert item_id is not None
        item = next(item for item in items if item["id"] == item_id)
        with (root / "prompts.jsonl").open("a") as log:
            log.write(json.dumps({"prompt": msg, "item": item}) + "\\n")
        deadline = time.monotonic() + 30
        while (root / "hold").exists():
            assert time.monotonic() < deadline, "test did not release prompt"
            time.sleep(0.01)
        sid = msg["params"]["sessionId"]""",
        ).replace(
            session_anchor,
            """    elif method == "session/new":
        import time
        from pathlib import Path
        root = Path(__file__).parent
        (root / "new_seen").touch()
        deadline = time.monotonic() + 30
        while (root / "hold_new").exists():
            assert time.monotonic() < deadline, "test did not release session/new"
            time.sleep(0.01)""",
        )
    )
    agent_script.chmod(0o755)
    config = tmp_path / "runner-config"
    config.mkdir()
    (config / "config.yaml").write_text(
        yaml.safe_dump({"harness": {"grok": {"command": str(agent_script)}}})
    )
    bundle = bundle_files(
        {
            "config.yaml": yaml.safe_dump(
                {
                    "spec_version": 1,
                    "name": "input-id",
                    "executor": {"type": "omnigent", "config": {"harness": "grok"}},
                }
            ).encode(),
            "skills/catch-up/SKILL.md": (
                b"---\nname: catch-up\ndescription: Catch up.\n---\nSummarize the current task.\n"
            ),
        }
    )
    repo = Path(__file__).resolve().parents[2]
    env = {
        "OMNIGENT_AUTH_PROVIDER": "header",
        "OMNIGENT_AUTH_ENABLED": "0",
        "OPENAI_API_KEY": "unused-test-key",
    }
    with server_runner(
        tmp_path / "stack", server_env=env, server_cwd=repo, poll_interval=0.1
    ) as stack:
        (probe / "url").write_text(stack.base_url)
        stack.start_runner(
            cwd=repo,
            env={
                **env,
                "OMNIGENT_CONFIG_HOME": str(config),
            },
        )
        with httpx.Client(base_url=stack.base_url, timeout=30, trust_env=False) as client:
            created = post_session_bundle(client.post, "/v1/sessions", bundle)
            assert created.status_code == 201, created.text
            chat = created.json()["session_id"]
            (probe / "chat").write_text(chat)

            def external_message(role: str, text: str) -> None:
                response = client.post(
                    f"/v1/sessions/{chat}/events",
                    json={
                        "type": "external_conversation_item",
                        "data": {
                            "item_type": "message",
                            "item_data": {
                                "role": role,
                                **({"agent": "external-agent"} if role == "assistant" else {}),
                                "content": [
                                    {
                                        "type": "input_text" if role == "user" else "output_text",
                                        "text": text,
                                    }
                                ],
                            },
                        },
                    },
                )
                assert response.is_success, response.text

            external_message("user", "previous external context")
            external_message("assistant", "previous reply")
            bind_session_runner(client.patch, stack.base_url, chat, stack.runner_id)

            def records() -> list[dict]:
                path = probe / "prompts.jsonl"
                return (
                    [json.loads(line) for line in path.read_text().splitlines()]
                    if path.exists()
                    else []
                )

            def wait_idle() -> None:
                poll_until(
                    lambda: client.get(f"/v1/sessions/{chat}").json()["status"] == "idle",
                    timeout_s=30,
                )

            (probe / "hold").touch()
            (probe / "hold_new").touch()
            try:
                send_user_text(client, session_id=chat, text="first input")
                poll_until(lambda: (probe / "new_seen").exists(), timeout_s=30)
                items = client.get(f"/v1/sessions/{chat}/items").json()["data"]
                input_id = items[-1]["id"]
                # An external client appends an identical item before the first prompt.
                external_message("user", "first input")
                (probe / "hold_new").unlink()
                poll_until(lambda: len(records()) == 1, timeout_s=30)
                # Both replies arrive while ACP is busy and refuses live injection.
                send_user_text(client, session_id=chat, text="queued input one")
                send_user_text(client, session_id=chat, text="queued input two")
            finally:
                (probe / "hold").unlink()
                (probe / "hold_new").unlink(missing_ok=True)
            poll_until(lambda: len(records()) == 2, timeout_s=30)
            wait_idle()
            rows = records()
            assert rows[0]["item"]["id"] == input_id
            assert "previous reply" in rows[0]["prompt"]["params"]["prompt"][0]["text"]
            assert rows[0]["item"]["content"][0]["text"] == "first input"
            assert rows[1]["item"]["content"][0]["text"] == "queued input two"
            assert rows[0]["item"]["id"] != rows[1]["item"]["id"]
            assert rows[1]["prompt"]["params"]["prompt"][0]["text"].endswith("queued input two")

            skill = client.post(
                f"/v1/sessions/{chat}/events",
                json={"type": "slash_command", "data": {"kind": "skill", "name": "catch-up"}},
            )
            assert skill.status_code == 202, skill.text
            poll_until(lambda: len(records()) == 3, timeout_s=30)
            wait_idle()
            meta = records()[2]["item"]
            assert meta["type"] == "message" and meta["is_meta"] is True
            assert "Summarize the current task." in meta["content"][0]["text"]


_I6_OPTED_ACP_AGENT = r"""
import json, sys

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
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"sessionId": "s-e2e-i6"}})
    elif method == "session/prompt":
        chunks = [
            (
                "a1",
                "m-1",
                {
                    "com.example/demo/speaker": "lead",
                    "com.example/demo2/spoof": "drop",
                    "com.other/ns/key": "drop",
                },
            ),
            ("a2", "m-1", {"com.example/demo/speaker": "lead"}),
            ("b1", "m-2", {"com.example/demo/speaker": "worker"}),
            ("a3", "m-1", {"com.example/demo/speaker": "lead-2"}),
        ]
        for text, mid, meta in chunks:
            send(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "s-e2e-i6",
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "messageId": mid,
                            "content": {"type": "text", "text": text},
                            "_meta": meta,
                        },
                    },
                }
            )
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"stopReason": "end_turn"}})
"""


def test_acp_opted_text_deltas_preserve_message_id_and_filtered_meta(
    tmp_path: Path,
) -> None:
    """Opted message_id and filtered acp_meta survive adapter -> runner -> server SSE."""
    agent_script = tmp_path / "opted_agent.py"
    agent_script.write_text(f"#!{sys.executable}\n" + _I6_OPTED_ACP_AGENT, encoding="utf-8")
    agent_script.chmod(0o755)
    config = tmp_path / "acp-config"
    config.mkdir()
    (config / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "acp": {
                    "agents": [
                        {
                            "name": "Demo",
                            "command": str(agent_script),
                            "acp_extensions": ["com.example/demo@1"],
                            "standard_subagents": False,
                        }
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
        "OPENAI_API_KEY": "unused-test-key",
        "OMNIGENT_CONFIG_HOME": str(config),
    }
    with server_runner(
        tmp_path / "stack", server_env=env, server_cwd=repo, poll_interval=0.1
    ) as stack:
        stack.start_runner(cwd=repo, env=env)
        with httpx.Client(base_url=stack.base_url, timeout=30, trust_env=False) as client:
            agents = client.get("/v1/agents").json()["data"]
            demo_agent = next(
                a for a in agents if a.get("acp_extensions") == ["com.example/demo@1"]
            )
            created = client.post(
                "/v1/sessions",
                json={
                    "agent_id": demo_agent["id"],
                    "acp_extensions": ["com.example/demo@1"],
                },
            )
            assert created.status_code == 201, created.text
            chat = created.json()["id"]
            bind_session_runner(client.patch, stack.base_url, chat, stack.runner_id)

            stream_ready = threading.Event()
            received_deltas: list[dict[str, object]] = []
            stream_errors: list[BaseException] = []

            def _read_sse() -> None:
                try:
                    with httpx.Client(
                        base_url=stack.base_url, timeout=30, trust_env=False
                    ) as sse_client:
                        with sse_client.stream("GET", f"/v1/sessions/{chat}/stream") as resp:
                            resp.raise_for_status()
                            for line in resp.iter_lines():
                                if not line.startswith("data: "):
                                    continue
                                payload = line[len("data: ") :]
                                if payload == "[DONE]":
                                    break
                                data = json.loads(payload)
                                if data.get("type") == "session.heartbeat":
                                    stream_ready.set()
                                elif data.get("type") == "response.output_text.delta":
                                    received_deltas.append(data)
                                elif data.get("type") == "response.completed":
                                    break
                except BaseException as exc:
                    stream_errors.append(exc)

            reader = threading.Thread(target=_read_sse, daemon=True)
            reader.start()
            assert stream_ready.wait(timeout=15), "SSE stream did not become ready"
            send_user_text(client, session_id=chat, text="hello")
            reader.join(timeout=30)
            assert not reader.is_alive(), "SSE stream did not receive response.completed"
            assert not stream_errors, f"SSE reader error: {stream_errors!r}"

            assert [
                (d.get("delta"), d.get("message_id"), d.get("acp_meta")) for d in received_deltas
            ] == [
                ("a1", "m-1", {"com.example/demo/speaker": "lead"}),
                ("a2", "m-1", None),
                ("b1", "m-2", {"com.example/demo/speaker": "worker"}),
                ("a3", "m-1", {"com.example/demo/speaker": "lead-2"}),
            ]
            assert "acp_meta" not in received_deltas[1]

            poll_until(
                lambda: client.get(f"/v1/sessions/{chat}").json()["status"] == "idle",
                timeout_s=30,
            )
            items = client.get(f"/v1/sessions/{chat}/items").json()["data"]
            assistant_msgs = [
                it for it in items if it.get("type") == "message" and it.get("role") == "assistant"
            ]
            assert len(assistant_msgs) == 1
            assert assistant_msgs[0]["content"] == [{"type": "output_text", "text": "a1a2b1a3"}]
            assert "acp_meta" not in assistant_msgs[0]
