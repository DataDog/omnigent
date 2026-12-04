"""Fake-ACP-agent E2E tests for mid-turn queued user messages across server, runner, and ACP."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import yaml

from tests._helpers.polling import poll_until
from tests._helpers.server_runner import server_runner
from tests._helpers.session import bind_session_runner, bundle_files, send_user_text

_NS = "com.example/demo"
_FALLBACK_WARNING = "LLM will not see the steered message until the next turn"

_FAKE_ACP_MIDTURN_AGENT = r"""
import json
import sys
import threading
import time
from pathlib import Path

mode = sys.argv[1]
probe = Path(sys.argv[2])
ns = "com.example/demo"
write_lock = threading.Lock()
queued_msgs = []
queued_cond = threading.Condition()
prompt_count = 0


def send(obj):
    with write_lock:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()


def record(name, obj):
    with (probe / name).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj) + "\n")


def handle_prompt(mid, params, turn_index):
    sid = params["sessionId"]
    record("prompts.jsonl", {"turn": turn_index, "params": params})
    (probe / f"turn_{turn_index}_started").write_text("1", encoding="utf-8")

    if mode == "live" and turn_index == 1:
        # Wait for two distinct mid-turn notifications, ack each in order, plus a
        # duplicate ack and an unknown-id ack to verify idempotency and safety.
        with queued_cond:
            deadline = time.monotonic() + 20.0
            while len(queued_msgs) < 2 and time.monotonic() < deadline:
                queued_cond.wait(timeout=0.05)
            batch = list(queued_msgs)
        for item in batch:
            send({
                "jsonrpc": "2.0",
                "method": f"_{ns}/user_message_consumed",
                "params": {
                    "v": 1,
                    "sessionId": sid,
                    "messageId": item["messageId"],
                    "consumedAt": "2026-12-04T19:00:00Z",
                },
            })
        if batch:
            # Duplicate ack for the first message and an unknown messageId ack.
            send({
                "jsonrpc": "2.0",
                "method": f"_{ns}/user_message_consumed",
                "params": {
                    "v": 1,
                    "sessionId": sid,
                    "messageId": batch[0]["messageId"],
                    "consumedAt": "2026-12-04T19:00:01Z",
                },
            })
            send({
                "jsonrpc": "2.0",
                "method": f"_{ns}/user_message_consumed",
                "params": {
                    "v": 1,
                    "sessionId": sid,
                    "messageId": "item_unknown_from_agent",
                    "consumedAt": "2026-12-04T19:00:02Z",
                },
            })
        reply = "turn1-consumed:" + "|".join(item["content"][0]["text"] for item in batch)
    elif mode == "unacked" and turn_index == 1:
        # Wait for the live notification, record it, then finish Turn 1 WITHOUT acking.
        with queued_cond:
            deadline = time.monotonic() + 20.0
            while len(queued_msgs) < 1 and time.monotonic() < deadline:
                queued_cond.wait(timeout=0.05)
        reply = "turn1-unacked"
    else:
        if turn_index == 1:
            deadline = time.monotonic() + 20.0
            while not (probe / "release_turn_1").exists() and time.monotonic() < deadline:
                time.sleep(0.02)
        reply = f"turn{turn_index}-reply"

    send({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": sid,
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": reply},
            },
        },
    })
    send({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}})


for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        caps = {}
        if mode in ("live", "unacked"):
            caps = {"_meta": {ns: {"version": 1, "features": ["user_message_queued"]}}}
        elif mode == "unadvertised":
            caps = {"_meta": {ns: {"version": 1, "features": []}}}
        send({
            "jsonrpc": "2.0",
            "id": mid,
            "result": {"protocolVersion": 1, "agentCapabilities": caps},
        })
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": f"acp-{mode}-1"}})
    elif method == f"_{ns}/user_message_queued":
        record("queued.jsonl", msg["params"])
        with queued_cond:
            queued_msgs.append(msg["params"])
            queued_cond.notify_all()
    elif method == "session/prompt":
        prompt_count += 1
        threading.Thread(
            target=handle_prompt, args=(mid, msg["params"], prompt_count), daemon=True
        ).start()
"""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _prompt_text(prompt_row: dict[str, Any]) -> str:
    return "\n".join(
        block.get("text", "")
        for block in prompt_row["params"].get("prompt", [])
        if isinstance(block, dict) and isinstance(block.get("text"), str)
    )


def _install_agent(client: httpx.Client, *, name: str, harness: str) -> str:
    bundle = bundle_files(
        {
            "config.yaml": yaml.safe_dump(
                {
                    "spec_version": 1,
                    "name": name,
                    "executor": {"type": "omnigent", "config": {"harness": harness}},
                }
            ).encode()
        }
    )
    resp = client.post(
        "/v1/agents",
        files={"bundle": ("agent.tar.gz", bundle, "application/gzip")},
    )
    assert resp.status_code in (200, 201), resp.text
    return resp.json()["id"]


def _read_all_logs(runner_log: Path, log_root: Path) -> str:
    chunks: list[str] = []
    if runner_log.exists():
        chunks.append(runner_log.read_text(encoding="utf-8", errors="replace"))
    if log_root.exists():
        for path in sorted(log_root.rglob("*.log")):
            chunks.append(path.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(chunks)


def _wait_idle(client: httpx.Client, session_id: str) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}

    def _is_idle() -> bool:
        nonlocal snapshot
        snapshot = client.get(f"/v1/sessions/{session_id}").json()
        return snapshot["status"] == "idle"

    poll_until(_is_idle, timeout_s=30)
    return snapshot


def test_acp_midturn_messages_live_unacked_unadvertised_and_non_opted_e2e(tmp_path: Path) -> None:
    """Exercise all four mid-turn ACP paths through real server, runner, and ACP stdio."""
    agent_script = tmp_path / "fake_acp_midturn.py"
    agent_script.write_text(f"#!{sys.executable}\n{_FAKE_ACP_MIDTURN_AGENT}", encoding="utf-8")
    agent_script.chmod(0o755)

    probes = {
        mode: tmp_path / f"probe_{mode}" for mode in ("live", "unacked", "unadvertised", "plain")
    }
    for probe in probes.values():
        probe.mkdir()

    config_dir = tmp_path / "omnigent-config"
    config_dir.mkdir()
    (config_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "acp": {
                    "agents": [
                        {
                            "name": "Opted Live",
                            "command": f"{sys.executable} {agent_script} live {probes['live']}",
                            "acp_extensions": [f"{_NS}@1"],
                            "standard_subagents": False,
                        },
                        {
                            "name": "Opted Unacked",
                            "command": (
                                f"{sys.executable} {agent_script} unacked {probes['unacked']}"
                            ),
                            "acp_extensions": [f"{_NS}@1"],
                            "standard_subagents": False,
                        },
                        {
                            "name": "Opted Fallback",
                            "command": (
                                f"{sys.executable} {agent_script} "
                                f"unadvertised {probes['unadvertised']}"
                            ),
                            "acp_extensions": [f"{_NS}@1"],
                            "standard_subagents": False,
                        },
                        {
                            "name": "Plain Nonopted",
                            "command": f"{sys.executable} {agent_script} plain {probes['plain']}",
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
        "OMNIGENT_CONFIG_HOME": str(config_dir),
        "OPENAI_API_KEY": "unused-test-key",
    }

    with server_runner(
        tmp_path / "stack", server_env=env, server_cwd=repo, poll_interval=0.1
    ) as stack:
        stack.start_runner(cwd=repo, env=env)
        runner_log = stack.log_path("runner")
        runner_logs_root = stack.runner_home / ".omnigent" / "logs"
        with httpx.Client(base_url=stack.base_url, timeout=30, trust_env=False) as client:
            live_agent = _install_agent(client, name="opted-live-e2e", harness="acp:opted-live")
            unacked_agent = _install_agent(
                client, name="opted-unacked-e2e", harness="acp:opted-unacked"
            )
            fallback_agent = _install_agent(
                client, name="opted-fallback-e2e", harness="acp:opted-fallback"
            )
            plain_agent = _install_agent(
                client, name="plain-nonopted-e2e", harness="acp:plain-nonopted"
            )

            # 1. Opted session advertising user_message_queued: live same-turn delivery,
            # two messages consumed in order, no replay, and no fallback warning log.
            live_resp = client.post(
                "/v1/sessions",
                json={"agent_id": live_agent, "acp_extensions": [f"{_NS}@1"]},
            )
            assert live_resp.status_code == 201, live_resp.text
            live_chat = live_resp.json()["id"]
            bind_session_runner(client.patch, stack.base_url, live_chat, stack.runner_id)

            send_user_text(client, session_id=live_chat, text="start turn one")
            poll_until(lambda: (probes["live"] / "turn_1_started").exists(), timeout_s=30)
            send_user_text(client, session_id=live_chat, text="mid-turn one")
            send_user_text(client, session_id=live_chat, text="mid-turn two")
            live_snapshot = _wait_idle(client, live_chat)

            live_prompts = _read_jsonl(probes["live"] / "prompts.jsonl")
            live_queued = _read_jsonl(probes["live"] / "queued.jsonl")
            assert len(live_prompts) == 1, f"Consumed mid-turn messages replayed: {live_prompts}"
            assert [row["content"][0]["text"] for row in live_queued] == [
                "mid-turn one",
                "mid-turn two",
            ]
            # Server-persisted item IDs match queued notification messageIds.
            live_items = client.get(f"/v1/sessions/{live_chat}/items").json()["data"]
            user_ids_by_text = {
                item["content"][0]["text"]: item["id"]
                for item in live_items
                if item.get("role") == "user"
            }
            assert [row["messageId"] for row in live_queued] == [
                user_ids_by_text["mid-turn one"],
                user_ids_by_text["mid-turn two"],
            ]
            assistant_texts = [
                item["data"]["content"][0]["text"]
                for item in live_snapshot.get("items", [])
                if item["type"] == "message" and item["data"].get("role") == "assistant"
            ]
            assert any("turn1-consumed:mid-turn one|mid-turn two" in t for t in assistant_texts)
            logs_after_live = _read_all_logs(runner_log, runner_logs_root)
            assert _FALLBACK_WARNING not in logs_after_live

            # 2. Opted session where mid-turn message is NOT acked before Turn 1 finishes:
            # runner replays it on Turn 2 with matching messageId in _meta["<ns>/user_message"].
            unacked_resp = client.post(
                "/v1/sessions",
                json={"agent_id": unacked_agent, "acp_extensions": [f"{_NS}@1"]},
            )
            assert unacked_resp.status_code == 201, unacked_resp.text
            unacked_chat = unacked_resp.json()["id"]
            bind_session_runner(client.patch, stack.base_url, unacked_chat, stack.runner_id)

            send_user_text(client, session_id=unacked_chat, text="unacked turn one")
            poll_until(lambda: (probes["unacked"] / "turn_1_started").exists(), timeout_s=30)
            send_user_text(client, session_id=unacked_chat, text="needs turn two replay")
            poll_until(
                lambda: len(_read_jsonl(probes["unacked"] / "prompts.jsonl")) == 2, timeout_s=30
            )
            _wait_idle(client, unacked_chat)

            unacked_queued = _read_jsonl(probes["unacked"] / "queued.jsonl")
            unacked_prompts = _read_jsonl(probes["unacked"] / "prompts.jsonl")
            assert len(unacked_queued) == 1
            queued_msg_id = unacked_queued[0]["messageId"]
            turn2_meta = unacked_prompts[1]["params"]["_meta"]
            assert turn2_meta["ai.omnigent/inputItemId"] == queued_msg_id
            assert turn2_meta[f"{_NS}/user_message"] == {"v": 1, "messageId": queued_msg_id}
            assert "needs turn two replay" in _prompt_text(unacked_prompts[1])

            # 3. Opted session whose agent omits "user_message_queued" from features:
            # no live notification, delivered on Turn 2, fallback warning logged.
            fallback_resp = client.post(
                "/v1/sessions",
                json={"agent_id": fallback_agent, "acp_extensions": [f"{_NS}@1"]},
            )
            assert fallback_resp.status_code == 201, fallback_resp.text
            fallback_chat = fallback_resp.json()["id"]
            bind_session_runner(client.patch, stack.base_url, fallback_chat, stack.runner_id)

            warnings_before_fallback = _read_all_logs(runner_log, runner_logs_root).count(
                _FALLBACK_WARNING
            )
            send_user_text(client, session_id=fallback_chat, text="fallback turn one")
            poll_until(lambda: (probes["unadvertised"] / "turn_1_started").exists(), timeout_s=30)
            send_user_text(client, session_id=fallback_chat, text="fallback mid-turn")
            poll_until(
                lambda: (
                    _read_all_logs(runner_log, runner_logs_root).count(_FALLBACK_WARNING)
                    > warnings_before_fallback
                ),
                timeout_s=15,
            )
            (probes["unadvertised"] / "release_turn_1").write_text("1", encoding="utf-8")
            poll_until(
                lambda: len(_read_jsonl(probes["unadvertised"] / "prompts.jsonl")) == 2,
                timeout_s=30,
            )
            _wait_idle(client, fallback_chat)

            assert not (probes["unadvertised"] / "queued.jsonl").exists()
            fallback_prompts = _read_jsonl(probes["unadvertised"] / "prompts.jsonl")
            assert f"{_NS}/user_message" not in fallback_prompts[1]["params"]["_meta"]
            assert "fallback mid-turn" in _prompt_text(fallback_prompts[1])

            # 4. Non-opted ACP session stays unchanged: next-turn delivery + warning log, no _meta.
            plain_resp = client.post("/v1/sessions", json={"agent_id": plain_agent})
            assert plain_resp.status_code == 201, plain_resp.text
            plain_chat = plain_resp.json()["id"]
            bind_session_runner(client.patch, stack.base_url, plain_chat, stack.runner_id)

            warnings_before_plain = _read_all_logs(runner_log, runner_logs_root).count(
                _FALLBACK_WARNING
            )
            send_user_text(client, session_id=plain_chat, text="plain turn one")
            poll_until(lambda: (probes["plain"] / "turn_1_started").exists(), timeout_s=30)
            send_user_text(client, session_id=plain_chat, text="plain mid-turn")
            poll_until(
                lambda: (
                    _read_all_logs(runner_log, runner_logs_root).count(_FALLBACK_WARNING)
                    > warnings_before_plain
                ),
                timeout_s=15,
            )
            (probes["plain"] / "release_turn_1").write_text("1", encoding="utf-8")
            poll_until(
                lambda: len(_read_jsonl(probes["plain"] / "prompts.jsonl")) == 2, timeout_s=30
            )
            _wait_idle(client, plain_chat)

            assert not (probes["plain"] / "queued.jsonl").exists()
            plain_prompts = _read_jsonl(probes["plain"] / "prompts.jsonl")
            assert set(plain_prompts[1]["params"]["_meta"].keys()) == {"ai.omnigent/inputItemId"}
            assert "plain mid-turn" in _prompt_text(plain_prompts[1])
