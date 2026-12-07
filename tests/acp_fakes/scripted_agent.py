"""Scripted stdio ACP fake agent with full JSONL wire logging.

This module serves two roles:

1. **Standalone stdio ACP agent** (pure stdlib; zero ``omnigent`` imports at
   import time so it runs inside ``omnigent host`` daemons with deny-by-default
   spawn environments)::

       python tests/acp_fakes/scripted_agent.py <spec.json> <log.jsonl>

2. **Test helper API** for both unit tests (:func:`make_scripted_acp_agent`)
   and end-to-end host/runner tests (:func:`write_scripted_agent_spec` and
   :class:`WireLog`).

Wire Log Format (``<log.jsonl>``)
---------------------------------
Every incoming (client -> agent) and outgoing (agent -> client) JSON-RPC line is
appended atomically as one JSON object per line::

    {"t": 0.0123, "dir": "in", "raw": '{"jsonrpc":"2.0",...}'}
    {"t": 0.0125, "dir": "out", "raw": '{"jsonrpc":"2.0",...}'}

``WireLog.received()`` returns ``dir == "in"`` frames (with ``_t`` attached),
``WireLog.sent()`` returns ``dir == "out"`` frames, and
``WireLog.transcript()`` returns both directions in wire order (with ``_t`` and
``_dir``).

Script Spec DSL (``<spec.json>``)
---------------------------------
Top-level keys (all optional):

- ``session_id`` (``str``, default ``"scripted-session-1"``): ACP session id
  returned from ``session/new``.
- ``pid_file`` (``str``): If set, writes ``os.getpid()`` on startup so tests
  can terminate the agent process deterministically.
- ``initialize`` (``dict``):
  - ``protocol_version`` (``int``, default ``1``)
  - ``agent_capabilities`` (``dict``, default
    ``{"promptCapabilities": {"image": False}}``)
  - ``ack_extensions`` (``dict[str, dict]``): Explicit
    ``agentCapabilities._meta`` map, e.g.
    ``{"com.example/demo": {"version": 1, "features": []}}``.
  - ``auto_ack_extensions`` (``bool``): When ``True``, acknowledges every
    namespace offered under
    ``clientCapabilities._meta["ai.omnigent/extensionRelay"]["namespaces"]``
    with its highest offered major version.
  - ``omit_ack`` (``bool``): When ``True``, strips ``_meta`` from
    ``agentCapabilities`` so missing-ack paths can be tested cleanly.
- ``session_new`` (``dict``):
  - ``config_options`` (``list[dict]``): ``configOptions`` returned in the
    ``session/new`` result (also seeds the mutable config-option table).
  - ``extra_result`` (``dict``): Extra fields merged into ``session/new``.
- ``config_options`` (``dict``): Controls ``session/set_config_option``:
  - ``initial`` (``list[dict]``): Initial options (used if
    ``session_new.config_options`` is not set).
  - ``reject_ids`` (``list[str]``): Config option ids to reject with an error.
  - ``reject_values`` (``dict[str, list[str]]``): Specific ``id -> [values]``
    to reject with an error.
  - ``error_code`` (``int``, default ``-32602``)
  - ``error_message`` (``str``, default ``"config option rejected"``)
- ``prompt_steps`` (``list[dict]``) or ``turns`` (``list[list[dict]]``):
  Step lists executed on each ``session/prompt`` (if more turns arrive than
  entries in ``turns``, the last turn script repeats).
- ``between_turns`` (``list[dict]``): Background scripts launched after a turn
  sends ``done``:
  - ``after_turn`` (``int``, 1-based, default ``1``)
  - ``trigger_file`` (``str``, optional): Wait until this file exists before
    running ``steps``.
  - ``delay_seconds`` (``float``, default ``0.0``): Optional delay before
    running ``steps``.
  - ``steps`` (``list[dict]``): Step list using the same step ops below.
- ``on_cancel`` (``list[dict]``): Optional steps executed if ``session/cancel``
  arrives while a prompt has not yet replied.

Supported Step Ops
------------------
- ``{"op": "chunk", "text": "...", "message_id": "...", "meta": {...}}``
- ``{"op": "config_option_update", "config_options": [...]}``
- ``{"op": "request", "id": 101, "method": "...", "params": {...}, "omit_session_id": false}``
- ``{"op": "extension_request", "id": 101, "method": "_com.example/demo/run_state",
  "seq": 1, "state": {...}, "slot": "..."}``
- ``{"op": "elicitation", "id": 201, "message": "...", "requested_schema": {...},
  "mode": "form", "meta": {...}}``
- ``{"op": "cancel_request", "request_id": 201}``
- ``{"op": "permission", "id": 601, "title": "shell", "kind": "execute",
  "raw_input": {...}, "options": [...]}``
- ``{"op": "wait_replies", "ids": [101]}``
- ``{"op": "wait_notification", "method": "session/cancel"}``
- ``{"op": "wait_file", "path": "/path/to/gate"}``
- ``{"op": "touch_file", "path": "/path/to/marker", "content": "..."}``
- ``{"op": "echo_reply", "id": 201, "prefix": "reply:"}``
- ``{"op": "done", "stop_reason": "end_turn", "usage": {...}}``
- ``{"op": "prompt_error", "code": -32000, "message": "...", "data": {...}}``
- ``{"op": "sleep", "seconds": 0.1}``
- ``{"op": "exit", "code": 0}``
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import io
import json
import os
import queue
import select
import shlex
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

if TYPE_CHECKING:
    from omnigent.inner.acp_executor import AcpExecutor

SCRIPTED_AGENT_PATH = Path(__file__).resolve()
_RELAY_META_KEY = "ai.omnigent/extensionRelay"


# ---------------------------------------------------------------------------
# Standalone stdio ACP fake agent runtime (stdlib-only)
# ---------------------------------------------------------------------------


class _ScriptedAgentRuntime:
    """Stdio JSON-RPC runtime executing a JSON turn/event script."""

    def __init__(self, spec: dict[str, Any], log_path: Path) -> None:
        self._spec = spec
        self._log_path = log_path
        self._start = time.monotonic()
        self._session_id: str = str(spec.get("session_id", "scripted-session-1"))
        raw_turns = spec.get("turns")
        if isinstance(raw_turns, list) and raw_turns:
            self._turns: list[list[dict[str, Any]]] = raw_turns
        else:
            self._turns = [list(spec.get("prompt_steps") or [])]
        raw_resume_turns = spec.get("resume_turns")
        self._resume_turns: list[list[dict[str, Any]]] | None = (
            raw_resume_turns if isinstance(raw_resume_turns, list) and raw_resume_turns else None
        )
        raw_sigterm_delay = spec.get("sigterm_cancel_exit_delay")
        self._sigterm_cancel_exit_delay: float | None = (
            float(raw_sigterm_delay) if raw_sigterm_delay is not None else None
        )

        self._io_lock = threading.Lock()
        self._log_fh: TextIO | None = None
        self._state_lock = threading.RLock()
        self._state_cond = threading.Condition(self._state_lock)
        self._shutdown = False
        self._sigterm_received = False

        self._received_reply_ids: set[Any] = set()
        self._received_replies: dict[Any, dict[str, Any]] = {}
        self._received_notifications: set[str] = set()
        self._notification_counts: dict[str, int] = {}

        self._turn_index = 0
        self._resumed_session = False
        self._active_prompt_id: Any = None
        self._active_prompt_replied = False
        self._active_sid: str = self._session_id

        # Mutable config options table maintained across session/new,
        # config_option_update, and session/set_config_option.
        session_new_cfg = (spec.get("session_new") or {}).get("config_options")
        cfg_spec_initial = (spec.get("config_options") or {}).get("initial")
        initial_options = session_new_cfg if session_new_cfg is not None else cfg_spec_initial
        self._compat_config_options: bool = bool(spec.get("compat_config_options", False))
        self._config_options_from_session_new: bool = isinstance(initial_options, list)
        if isinstance(initial_options, list):
            self._config_options: list[dict[str, Any]] | None = copy.deepcopy(initial_options)
        elif self._compat_config_options:
            resume_result = spec.get("resume_result")
            resume_cfg = (
                resume_result.get("configOptions")
                if isinstance(resume_result, dict)
                and isinstance(resume_result.get("configOptions"), list)
                else []
            )
            self._config_options = copy.deepcopy(resume_cfg)
        else:
            self._config_options = None

        self._log_outbound: bool = bool(spec.get("log_outbound", True))

        self._turn_queue: queue.Queue[
            tuple[int, Any, str, list[dict[str, Any]], dict[str, int]] | None
        ] = queue.Queue()
        self._worker = threading.Thread(target=self._turn_worker, daemon=True)
        self._bg_threads: list[threading.Thread] = []
        self.clean_shutdown = True

    def _bump_fail_counter(self, path_str: str) -> int:
        counter_path = Path(path_str)
        try:
            seen = int(counter_path.read_text(encoding="utf-8").strip() or 0)
        except FileNotFoundError:
            seen = 0
        counter_path.parent.mkdir(parents=True, exist_ok=True)
        counter_path.write_text(str(seen + 1), encoding="utf-8")
        return seen

    def _ensure_log_fh_locked(self) -> TextIO:
        if self._log_fh is None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = self._log_path.open("a", encoding="utf-8")
        return self._log_fh

    def _log_frames_locked(self, direction: str, raws: list[str]) -> None:
        log_fh = self._ensure_log_fh_locked()
        timestamp = round(time.monotonic() - self._start, 4)
        payload = "".join(
            json.dumps({"t": timestamp, "dir": direction, "raw": raw}, separators=(",", ":"))
            + "\n"
            for raw in raws
        )
        log_fh.write(payload)
        log_fh.flush()

    def _flush_outbound(self, outbound: list[str]) -> None:
        if not outbound:
            return
        batch = list(outbound)
        outbound.clear()
        with self._io_lock:
            if self._sigterm_received:
                return
            if self._log_outbound:
                self._log_frames_locked("out", batch)
            sys.stdout.write("".join(f"{raw}\n" for raw in batch))
            sys.stdout.flush()

    def _emit_prompt_terminal(
        self, prompt_id: Any, frame: dict[str, Any], outbound: list[str]
    ) -> bool:
        """Atomically flush *outbound* and emit a single terminal prompt reply."""
        raw = json.dumps(frame, separators=(",", ":"))
        with self._io_lock:
            if self._sigterm_received:
                outbound.clear()
                return False
            if prompt_id is not None and prompt_id == self._active_prompt_id:
                if self._active_prompt_replied:
                    return False
                self._active_prompt_replied = True
            batch = list(outbound)
            outbound.clear()
            batch.append(raw)
            if self._log_outbound:
                self._log_frames_locked("out", batch)
            sys.stdout.write("".join(f"{item}\n" for item in batch))
            sys.stdout.flush()
        return True

    def _send(self, obj: dict[str, Any], *, outbound: list[str] | None = None) -> None:
        raw = json.dumps(obj, separators=(",", ":"))
        if outbound is not None:
            outbound.append(raw)
            return
        with self._io_lock:
            if self._log_outbound:
                self._log_frames_locked("out", [raw])
            sys.stdout.write(raw + "\n")
            sys.stdout.flush()

    def _handle_initialize(self, mid: Any, params: dict[str, Any]) -> None:
        init_spec = self._spec.get("initialize") or {}
        protocol_version = int(init_spec.get("protocol_version", 1))
        agent_caps = copy.deepcopy(
            init_spec.get("agent_capabilities") or {"promptCapabilities": {"image": False}}
        )
        if not init_spec.get("omit_ack", False):
            ack_meta: dict[str, Any] = {}
            if init_spec.get("auto_ack_extensions", False):
                client_caps = params.get("clientCapabilities")
                client_meta = client_caps.get("_meta") if isinstance(client_caps, dict) else None
                relay_offer = (
                    client_meta.get(_RELAY_META_KEY) if isinstance(client_meta, dict) else None
                )
                offered = relay_offer.get("namespaces") if isinstance(relay_offer, dict) else None
                if isinstance(offered, dict):
                    for ns, versions in offered.items():
                        if isinstance(ns, str) and isinstance(versions, list) and versions:
                            valid = [v for v in versions if isinstance(v, int)]
                            if valid:
                                ack_meta[ns] = {"version": max(valid), "features": []}
            top_ack = self._spec.get("extension_ack")
            has_top_ack = isinstance(top_ack, dict)
            if has_top_ack:
                for ns, entry in top_ack.items():
                    ack_meta[ns] = copy.deepcopy(entry)
            explicit_acks = init_spec.get("ack_extensions")
            if isinstance(explicit_acks, dict):
                for ns, entry in explicit_acks.items():
                    ack_meta[ns] = copy.deepcopy(entry)
            if ack_meta or has_top_ack:
                existing_meta = agent_caps.get("_meta")
                merged_meta = dict(existing_meta) if isinstance(existing_meta, dict) else {}
                merged_meta.update(ack_meta)
                agent_caps["_meta"] = merged_meta
        else:
            agent_caps.pop("_meta", None)

        if "resume_capability" in self._spec:
            existing_session_caps = agent_caps.get("sessionCapabilities")
            merged_session_caps = (
                dict(existing_session_caps) if isinstance(existing_session_caps, dict) else {}
            )
            merged_session_caps["resume"] = copy.deepcopy(self._spec["resume_capability"])
            agent_caps["sessionCapabilities"] = merged_session_caps

        self._send(
            {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "protocolVersion": protocol_version,
                    "agentCapabilities": agent_caps,
                },
            }
        )

    def _handle_session_new(self, mid: Any) -> None:
        session_new_spec = self._spec.get("session_new") or {}
        result: dict[str, Any] = {"sessionId": self._session_id}
        extra = session_new_spec.get("extra_result")
        if isinstance(extra, dict):
            result.update(copy.deepcopy(extra))
        with self._state_lock:
            if self._config_options is not None and (
                not self._compat_config_options or self._config_options_from_session_new
            ):
                result["configOptions"] = copy.deepcopy(self._config_options)
        self._send({"jsonrpc": "2.0", "id": mid, "result": result})

    def _handle_session_resume(self, mid: Any, params: dict[str, Any]) -> None:
        fail_state_path = self._spec.get("fail_state_path")
        fail_before_resume_count = int(self._spec.get("fail_before_resume_count", 0))
        if (
            isinstance(fail_state_path, str)
            and fail_state_path
            and fail_before_resume_count > 0
            and self._bump_fail_counter(fail_state_path) < fail_before_resume_count
        ):
            sys.exit(1)

        with self._state_lock:
            self._resumed_session = True

        resume_error = self._spec.get("resume_error")
        if resume_error is not None:
            self._send({"jsonrpc": "2.0", "id": mid, "error": copy.deepcopy(resume_error)})
            return

        resume_result = self._spec.get("resume_result")
        if isinstance(resume_result, dict):
            resumed_sid = (
                resume_result["sessionId"]
                if isinstance(resume_result.get("sessionId"), str)
                else str(params.get("sessionId") or self._session_id)
            )
            with self._state_lock:
                self._active_sid = resumed_sid
                if not self._compat_config_options and isinstance(
                    resume_result.get("configOptions"), list
                ):
                    self._config_options = copy.deepcopy(resume_result["configOptions"])
            self._send({"jsonrpc": "2.0", "id": mid, "result": copy.deepcopy(resume_result)})
            return

        resume_session_id = self._spec.get("resume_session_id")
        resumed_sid = (
            resume_session_id
            if isinstance(resume_session_id, str)
            else str(params.get("sessionId") or self._session_id)
        )
        with self._state_lock:
            self._active_sid = resumed_sid
        self._send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": resumed_sid}})

    def _handle_set_config_option(self, mid: Any, params: dict[str, Any]) -> None:
        config_id = params.get("configId")
        value = params.get("value")
        if self._compat_config_options:
            with self._state_lock:
                current = self._config_options if self._config_options is not None else []
                compat_updated: list[dict[str, Any]] = []
                for opt in current:
                    entry = copy.deepcopy(opt)
                    if isinstance(entry, dict) and entry.get("id") == config_id:
                        entry["currentValue"] = value
                    compat_updated.append(entry)
                self._config_options = compat_updated
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": mid,
                    "result": {"configOptions": copy.deepcopy(compat_updated)},
                }
            )
            return

        cfg_spec = self._spec.get("config_options") or {}
        error_code = int(cfg_spec.get("error_code", -32602))
        error_message = str(cfg_spec.get("error_message", "config option rejected"))

        reject_ids = set(cfg_spec.get("reject_ids") or [])
        reject_values = cfg_spec.get("reject_values") or {}
        if (
            not isinstance(config_id, str)
            or not isinstance(value, str)
            or config_id in reject_ids
            or value in (reject_values.get(config_id) or [])
        ):
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": mid,
                    "error": {"code": error_code, "message": error_message},
                }
            )
            return

        with self._state_lock:
            if self._config_options is None:
                self._send(
                    {
                        "jsonrpc": "2.0",
                        "id": mid,
                        "error": {"code": error_code, "message": f"unknown option: {config_id}"},
                    }
                )
                return
            matched = False
            for opt in self._config_options:
                if isinstance(opt, dict) and opt.get("id") == config_id:
                    matched = True
                    if not cfg_spec.get("keep_value", False):
                        opt["currentValue"] = value
                    break
            if not matched:
                self._send(
                    {
                        "jsonrpc": "2.0",
                        "id": mid,
                        "error": {"code": error_code, "message": f"unknown option: {config_id}"},
                    }
                )
                return
            updated = copy.deepcopy(self._config_options)

        self._send({"jsonrpc": "2.0", "id": mid, "result": {"configOptions": updated}})

    def _run_steps(
        self,
        steps: list[dict[str, Any]],
        prompt_id: Any,
        sid: str,
        *,
        turn_num: int | None,
        notif_baseline: dict[str, int],
    ) -> None:
        # Coalesce consecutive immediate outbound frames into one pipe write so
        # adjacent requests (e.g. permission + queued follow-up request) reach
        # the client together before any blocking step or cancellation races.
        outbound: list[str] = []
        try:
            for step in steps:
                if self._shutdown:
                    return
                self._run_step(
                    step,
                    prompt_id,
                    sid,
                    turn_num=turn_num,
                    notif_baseline=notif_baseline,
                    outbound=outbound,
                )
        finally:
            self._flush_outbound(outbound)

    def _run_step(
        self,
        step: dict[str, Any],
        prompt_id: Any,
        sid: str,
        *,
        turn_num: int | None,
        notif_baseline: dict[str, int],
        outbound: list[str],
    ) -> None:
        op = step["op"]
        if op == "chunk":
            update: dict[str, Any] = {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": step["text"]},
            }
            if step.get("message_id") is not None:
                update["messageId"] = step["message_id"]
            if step.get("meta") is not None:
                update["_meta"] = step["meta"]
            self._send(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {"sessionId": sid, "update": update},
                },
                outbound=outbound,
            )
        elif op == "config_option_update":
            options = copy.deepcopy(step["config_options"])
            if not self._compat_config_options:
                with self._state_lock:
                    self._config_options = copy.deepcopy(options)
            self._send(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {
                            "sessionUpdate": "config_option_update",
                            "configOptions": options,
                        },
                    },
                },
                outbound=outbound,
            )
        elif op == "request":
            params = dict(step.get("params") or {})
            if not step.get("omit_session_id", False):
                params.setdefault("sessionId", sid)
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": step["id"],
                    "method": step["method"],
                    "params": params,
                },
                outbound=outbound,
            )
        elif op == "extension_request":
            params = {
                "sessionId": step.get("session_id", sid),
                "seq": step["seq"],
                "state": step["state"],
            }
            if step.get("slot") is not None:
                params["slot"] = step["slot"]
            extra_params = step.get("extra_params")
            if isinstance(extra_params, dict):
                params.update(extra_params)
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": step["id"],
                    "method": step["method"],
                    "params": params,
                },
                outbound=outbound,
            )
        elif op == "elicitation":
            params = {
                "sessionId": step.get("session_id", sid),
                "mode": step.get("mode", "form"),
                "message": step.get("message", "Please confirm"),
                "requestedSchema": step.get(
                    "requested_schema",
                    {"type": "object", "properties": {}},
                ),
            }
            if step.get("meta") is not None:
                params["_meta"] = step["meta"]
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": step["id"],
                    "method": "elicitation/create",
                    "params": params,
                },
                outbound=outbound,
            )
        elif op == "cancel_request":
            self._send(
                {
                    "jsonrpc": "2.0",
                    "method": "$/cancel_request",
                    "params": {"requestId": step["request_id"]},
                },
                outbound=outbound,
            )
        elif op == "permission":
            options = step.get("options") or [
                {"optionId": "ok", "kind": "allow_once"},
                {"optionId": "no", "kind": "reject_once"},
            ]
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": step["id"],
                    "method": "session/request_permission",
                    "params": {
                        "sessionId": sid,
                        "toolCall": {
                            "title": step.get("title", "shell"),
                            "kind": step.get("kind", "execute"),
                            "rawInput": step.get("raw_input", {"command": "echo ok"}),
                        },
                        "options": options,
                    },
                },
                outbound=outbound,
            )
        elif op == "wait_replies":
            self._flush_outbound(outbound)
            needed = set(step["ids"])
            with self._state_cond:
                while not self._shutdown and not needed.issubset(self._received_reply_ids):
                    self._state_cond.wait(timeout=0.05)
        elif op == "wait_notification":
            self._flush_outbound(outbound)
            target = step["method"]
            after_turn_start = bool(step.get("after_turn_start", False))
            base_count = notif_baseline.get(target, 0)
            with self._state_cond:
                while not self._shutdown:
                    if after_turn_start:
                        if self._notification_counts.get(target, 0) > base_count:
                            break
                    elif target in self._received_notifications:
                        break
                    self._state_cond.wait(timeout=0.05)
        elif op == "wait_file":
            self._flush_outbound(outbound)
            target_path = Path(step["path"])
            while not self._shutdown and not target_path.exists():
                time.sleep(0.01)
        elif op == "touch_file":
            self._flush_outbound(outbound)
            marker = Path(step["path"])
            marker.parent.mkdir(parents=True, exist_ok=True)
            content = step.get("content", "")
            text = (
                json.dumps(content, sort_keys=True)
                if isinstance(content, dict | list)
                else str(content)
            )
            marker.write_text(text, encoding="utf-8")
        elif op == "echo_reply":
            req_id = step["id"]
            with self._state_lock:
                reply = self._received_replies.get(req_id)
            payload = reply.get("result", reply.get("error")) if isinstance(reply, dict) else None
            prefix = str(step.get("prefix", ""))
            self._send(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {
                                "type": "text",
                                "text": prefix + json.dumps(payload, sort_keys=True),
                            },
                        },
                    },
                },
                outbound=outbound,
            )
        elif op == "done":
            result_obj: dict[str, Any] = {"stopReason": step.get("stop_reason", "end_turn")}
            if step.get("usage") is not None:
                result_obj["usage"] = step["usage"]
            emitted = self._emit_prompt_terminal(
                prompt_id,
                {"jsonrpc": "2.0", "id": prompt_id, "result": result_obj},
                outbound,
            )
            if emitted and turn_num is not None:
                self._schedule_between_turns(turn_num, sid)
        elif op == "prompt_error":
            err_obj: dict[str, Any] = {
                "code": step.get("code", -32000),
                "message": step.get("message", "prompt failed"),
            }
            if step.get("data") is not None:
                err_obj["data"] = step["data"]
            self._emit_prompt_terminal(
                prompt_id,
                {"jsonrpc": "2.0", "id": prompt_id, "error": err_obj},
                outbound,
            )
        elif op == "sleep":
            self._flush_outbound(outbound)
            time.sleep(float(step["seconds"]))
        elif op == "exit":
            self._flush_outbound(outbound)
            code = int(step.get("code", 0))
            with self._io_lock:
                sys.stdout.flush()
                if self._log_fh is not None:
                    self._log_fh.flush()
            os._exit(code)

    def _schedule_between_turns(self, completed_turn: int, sid: str) -> None:
        between = self._spec.get("between_turns")
        if not isinstance(between, list):
            return
        for entry in between:
            if not isinstance(entry, dict):
                continue
            if int(entry.get("after_turn", 1)) != completed_turn:
                continue
            steps = list(entry.get("steps") or [])
            trigger_file = entry.get("trigger_file")
            delay_seconds = float(entry.get("delay_seconds", 0.0))

            def _run_bg(
                _steps: list[dict[str, Any]] = steps,
                _trigger: str | None = trigger_file,
                _delay: float = delay_seconds,
                _sid: str = sid,
            ) -> None:
                if _trigger:
                    trigger_path = Path(_trigger)
                    while not self._shutdown and not trigger_path.exists():
                        time.sleep(0.01)
                if self._shutdown:
                    return
                if _delay > 0:
                    time.sleep(_delay)
                if self._shutdown:
                    return
                with self._state_lock:
                    baseline = dict(self._notification_counts)
                self._run_steps(
                    _steps,
                    None,
                    _sid,
                    turn_num=None,
                    notif_baseline=baseline,
                )

            thread = threading.Thread(target=_run_bg, daemon=True)
            self._bg_threads.append(thread)
            thread.start()

    def _turn_worker(self) -> None:
        while True:
            item = self._turn_queue.get()
            if item is None:
                return
            turn_num, prompt_id, sid, steps, notif_baseline = item
            self._run_steps(
                steps,
                prompt_id,
                sid,
                turn_num=turn_num,
                notif_baseline=notif_baseline,
            )

    def run(self) -> None:
        prev_sigterm: Any = None
        installed_sigterm = False
        if (
            self._sigterm_cancel_exit_delay is not None
            and threading.current_thread() is threading.main_thread()
        ):
            delay = self._sigterm_cancel_exit_delay

            def _write_stdout_nonblocking(raw: str) -> bool:
                try:
                    stdout_fd = sys.stdout.fileno()
                except (AttributeError, io.UnsupportedOperation, OSError, ValueError):
                    sys.stdout.write(raw + "\n")
                    sys.stdout.flush()
                    return True
                payload = (raw + "\n").encode("utf-8")
                try:
                    _, writable, _ = select.select([], [stdout_fd], [], 0.05)
                except (OSError, ValueError):
                    return False
                if not writable:
                    return False
                prev_blocking: bool | None = None
                try:
                    prev_blocking = os.get_blocking(stdout_fd)
                    if prev_blocking:
                        os.set_blocking(stdout_fd, False)
                    written = 0
                    while written < len(payload):
                        count = os.write(stdout_fd, payload[written:])
                        if count <= 0:
                            return False
                        written += count
                    return True
                except (BlockingIOError, BrokenPipeError, OSError):
                    return False
                finally:
                    if prev_blocking:
                        with contextlib.suppress(OSError):
                            os.set_blocking(stdout_fd, True)

            def _on_sigterm(_signum: int, _frame: Any) -> None:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                self._sigterm_received = True
                self._shutdown = True
                prompt_id = self._active_prompt_id
                if prompt_id is not None and not self._active_prompt_replied:
                    acquired = self._io_lock.acquire(timeout=0.05)
                    if acquired:
                        try:
                            if not self._active_prompt_replied:
                                self._active_prompt_replied = True
                                raw = json.dumps(
                                    {
                                        "jsonrpc": "2.0",
                                        "id": prompt_id,
                                        "result": {"stopReason": "cancelled"},
                                    },
                                    separators=(",", ":"),
                                )
                                wrote = _write_stdout_nonblocking(raw)
                                if wrote and self._log_outbound:
                                    self._log_frames_locked("out", [raw])
                        finally:
                            self._io_lock.release()
                if delay > 0:
                    time.sleep(delay)
                os._exit(0)

            prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
            installed_sigterm = True

        worker_started = False
        try:
            pid_file = self._spec.get("pid_file") or self._spec.get("pid_path")
            if isinstance(pid_file, str) and pid_file:
                p = Path(pid_file)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(str(os.getpid()), encoding="utf-8")

            fail_state_path = self._spec.get("fail_state_path")
            fail_start_count = int(self._spec.get("fail_start_count", 0))
            if (
                isinstance(fail_state_path, str)
                and fail_state_path
                and fail_start_count > 0
                and self._bump_fail_counter(fail_state_path) < fail_start_count
            ):
                sys.exit(1)

            self._worker.start()
            worker_started = True
            for raw_line in sys.stdin:
                raw = raw_line.rstrip("\n")
                if not raw.strip():
                    continue
                with self._io_lock:
                    self._log_frames_locked("in", [raw])
                msg = json.loads(raw)
                mid = msg.get("id")
                method = msg.get("method")
                params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

                if method == "initialize":
                    self._handle_initialize(mid, params)
                elif method == "session/new":
                    self._handle_session_new(mid)
                elif method == "session/resume":
                    self._handle_session_resume(mid, params)
                elif method == "session/set_config_option":
                    self._handle_set_config_option(mid, params)
                elif method == "session/prompt":
                    sid = str(params.get("sessionId") or self._session_id)
                    with self._state_lock:
                        active_turns = (
                            self._resume_turns
                            if (self._resumed_session and self._resume_turns)
                            else self._turns
                        )
                        idx = min(self._turn_index, len(active_turns) - 1)
                        self._turn_index += 1
                        turn_num = self._turn_index
                        self._active_prompt_id = None
                        self._active_prompt_replied = False
                        self._active_prompt_id = mid
                        self._active_sid = sid
                        baseline = dict(self._notification_counts)
                    self._turn_queue.put((turn_num, mid, sid, list(active_turns[idx]), baseline))
                elif mid is not None and method is None:
                    with self._state_cond:
                        self._received_reply_ids.add(mid)
                        self._received_replies[mid] = msg
                        self._state_cond.notify_all()
                elif mid is None and isinstance(method, str):
                    on_cancel_steps: list[dict[str, Any]] | None = None
                    cancel_prompt_id: Any = None
                    cancel_sid = self._session_id
                    cancel_baseline: dict[str, int] = {}
                    with self._state_cond:
                        self._received_notifications.add(method)
                        self._notification_counts[method] = (
                            self._notification_counts.get(method, 0) + 1
                        )
                        if (
                            method == "session/cancel"
                            and self._active_prompt_id is not None
                            and not self._active_prompt_replied
                            and isinstance(self._spec.get("on_cancel"), list)
                        ):
                            on_cancel_steps = list(self._spec["on_cancel"])
                            cancel_prompt_id = self._active_prompt_id
                            cancel_sid = self._active_sid
                            cancel_baseline = dict(self._notification_counts)
                        self._state_cond.notify_all()
                    if on_cancel_steps:
                        # Run cancel hooks off the stdin reader loop so wait_replies
                        # can receive client responses without deadlocking stdin.
                        def _run_cancel(
                            _steps: list[dict[str, Any]] = on_cancel_steps,
                            _pid: Any = cancel_prompt_id,
                            _sid: str = cancel_sid,
                            _baseline: dict[str, int] = cancel_baseline,
                        ) -> None:
                            self._run_steps(
                                _steps,
                                _pid,
                                _sid,
                                turn_num=None,
                                notif_baseline=_baseline,
                            )

                        cancel_thread = threading.Thread(target=_run_cancel, daemon=True)
                        self._bg_threads.append(cancel_thread)
                        cancel_thread.start()
        finally:
            with self._state_cond:
                self._shutdown = True
                self._state_cond.notify_all()
            if worker_started:
                self._turn_queue.put(None)
                join_deadline = time.monotonic() + 1.0
                threads = (self._worker, *self._bg_threads)
                for thread in threads:
                    thread.join(timeout=max(0.0, join_deadline - time.monotonic()))
                still_running = any(thread.is_alive() for thread in threads)
            else:
                still_running = False
            lock_acquired = self._io_lock.acquire(timeout=0.5)
            if lock_acquired:
                try:
                    if self._log_fh is not None:
                        self._log_fh.close()
                        self._log_fh = None
                finally:
                    self._io_lock.release()
            if installed_sigterm:
                signal.signal(signal.SIGTERM, prev_sigterm)
            self.clean_shutdown = not still_running and lock_acquired


def run_scripted_agent_cli(
    argv: list[str] | None = None, *, exit_on_blocked_io: bool = False
) -> int:
    """Entry point for running the scripted fake ACP agent over stdio."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        sys.stderr.write("Usage: scripted_agent.py <spec.json> <log.jsonl>\n")
        return 2
    spec_path = Path(args[0])
    log_path = Path(args[1])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    runtime = _ScriptedAgentRuntime(spec, log_path)
    runtime.run()
    if exit_on_blocked_io and not runtime.clean_shutdown:
        # Skip CPython's interpreter-exit stdout flush if a daemon thread is
        # still wedged in sys.stdout.write() on an unread pipe.
        os._exit(0)
    return 0


# ---------------------------------------------------------------------------
# Test helper API (wire log inspection + fixture builders)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WireLog:
    """Reader for a scripted fake ACP agent's JSONL wire capture log."""

    log_path: Path

    def entries(self) -> list[dict[str, Any]]:
        """Return raw JSONL records ``{t, dir, raw}`` in wire order."""
        if not self.log_path.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rows.append(json.loads(line))
        return rows

    def transcript(self) -> list[dict[str, Any]]:
        """Return all parsed JSON-RPC frames (both directions) with ``_t`` and ``_dir``."""
        frames: list[dict[str, Any]] = []
        for record in self.entries():
            frame = json.loads(record["raw"])
            frame["_t"] = record["t"]
            frame["_dir"] = record.get("dir", "in")
            frames.append(frame)
        return frames

    def received(self) -> list[dict[str, Any]]:
        """Return every client -> agent JSON-RPC frame in order (with ``_t``)."""
        messages: list[dict[str, Any]] = []
        for record in self.entries():
            if record.get("dir", "in") != "in":
                continue
            frame = json.loads(record["raw"])
            frame["_t"] = record["t"]
            messages.append(frame)
        return messages

    def sent(self) -> list[dict[str, Any]]:
        """Return every agent -> client JSON-RPC frame in order (with ``_t``)."""
        messages: list[dict[str, Any]] = []
        for record in self.entries():
            if record.get("dir") != "out":
                continue
            frame = json.loads(record["raw"])
            frame["_t"] = record["t"]
            messages.append(frame)
        return messages

    def responses_by_id(self) -> dict[Any, list[dict[str, Any]]]:
        """Group client -> agent JSON-RPC responses by request id (preserves duplicates)."""
        grouped: dict[Any, list[dict[str, Any]]] = {}
        for msg in self.received():
            if "method" not in msg and msg.get("id") is not None:
                grouped.setdefault(msg["id"], []).append(msg)
        return grouped

    def requests_by_method(self, method: str) -> list[dict[str, Any]]:
        """Return client -> agent requests/notifications matching *method*."""
        return [msg for msg in self.received() if msg.get("method") == method]

    async def wait_for_response_ids(
        self, expected_ids: set[Any], *, timeout: float = 2.0
    ) -> dict[Any, list[dict[str, Any]]]:
        """Poll the log asynchronously until replies for all *expected_ids* arrive."""
        deadline = time.monotonic() + timeout
        while True:
            by_id = self.responses_by_id()
            if expected_ids.issubset(by_id):
                return by_id
            if time.monotonic() >= deadline:
                raise AssertionError(
                    f"Timed out waiting for replies to {sorted(expected_ids)}; "
                    f"received {sorted(by_id)}"
                )
            await asyncio.sleep(0.01)

    def wait_for_response_ids_sync(
        self, expected_ids: set[Any], *, timeout: float = 10.0
    ) -> dict[Any, list[dict[str, Any]]]:
        """Poll the log synchronously until replies for all *expected_ids* arrive."""
        deadline = time.monotonic() + timeout
        while True:
            by_id = self.responses_by_id()
            if expected_ids.issubset(by_id):
                return by_id
            if time.monotonic() >= deadline:
                raise AssertionError(
                    f"Timed out waiting for replies to {sorted(expected_ids)}; "
                    f"received {sorted(by_id)}"
                )
            time.sleep(0.02)


@dataclass(frozen=True)
class ScriptedAgentSpecFiles:
    """Materialized spec/log paths and shell command for host or runner configs."""

    command: str
    spec_path: Path
    log_path: Path
    pid_path: Path
    wire_log: WireLog

    def read_pid(self) -> int | None:
        """Read the agent's recorded PID, or ``None`` if not yet written."""
        if not self.pid_path.exists():
            return None
        raw = self.pid_path.read_text(encoding="utf-8").strip()
        return int(raw) if raw.isdigit() else None


def write_scripted_agent_spec(
    root: Path,
    *,
    name: str = "demo",
    spec: dict[str, Any],
) -> ScriptedAgentSpecFiles:
    """Write a scripted fake ACP agent spec and return its runnable command + wire log.

    Suitable for placing directly in ``acp.agents[].command`` of an
    ``omnigent host`` or runner ``config.yaml``; the command uses only the
    Python standard library and needs no extra ``PYTHONPATH``.
    """
    root.mkdir(parents=True, exist_ok=True)
    spec_path = root / f"scripted_spec_{name}.json"
    log_path = root / f"scripted_wire_{name}.jsonl"
    pid_path = root / f"scripted_pid_{name}.txt"

    materialized = copy.deepcopy(spec)
    materialized.setdefault("pid_file", str(pid_path))
    spec_path.write_text(json.dumps(materialized, indent=2), encoding="utf-8")

    cmd = shlex.join([sys.executable, str(SCRIPTED_AGENT_PATH), str(spec_path), str(log_path)])
    return ScriptedAgentSpecFiles(
        command=cmd,
        spec_path=spec_path,
        log_path=log_path,
        pid_path=pid_path,
        wire_log=WireLog(log_path=log_path),
    )


@dataclass(frozen=True)
class ScriptedAcpAgent:
    """Handle to an in-process :class:`AcpExecutor` backed by the scripted fake agent."""

    executor: AcpExecutor
    log_path: Path

    @property
    def wire_log(self) -> WireLog:
        """Return a :class:`WireLog` reader for this agent's capture file."""
        return WireLog(log_path=self.log_path)

    def received(self) -> list[dict[str, Any]]:
        """Return every JSON-RPC frame the agent received from the client, in order."""
        return self.wire_log.received()

    def sent(self) -> list[dict[str, Any]]:
        """Return every JSON-RPC frame the agent sent to the client, in order."""
        return self.wire_log.sent()

    def transcript(self) -> list[dict[str, Any]]:
        """Return every incoming and outgoing JSON-RPC frame in wire order."""
        return self.wire_log.transcript()

    def responses_by_id(self) -> dict[Any, list[dict[str, Any]]]:
        """Group client->agent JSON-RPC responses by request id (preserves duplicates)."""
        return self.wire_log.responses_by_id()

    async def wait_for_response_ids(
        self, expected_ids: set[Any], *, timeout: float = 2.0
    ) -> dict[Any, list[dict[str, Any]]]:
        """Poll the agent's log until every id in *expected_ids* has been received."""
        return await self.wire_log.wait_for_response_ids(expected_ids, timeout=timeout)

    async def wait_for_barrier(
        self, tag: str = "barrier", *, timeout: float = 2.0
    ) -> dict[Any, list[dict[str, Any]]]:
        """Send a FIFO sentinel notification and wait until the agent logs it."""
        await self.executor._send(
            {"jsonrpc": "2.0", "method": "test/barrier", "params": {"tag": tag}}
        )
        deadline = time.monotonic() + timeout
        while True:
            received = self.received()
            if any(
                msg.get("method") == "test/barrier"
                and isinstance(msg.get("params"), dict)
                and msg["params"].get("tag") == tag
                for msg in received
            ):
                return self.responses_by_id()
            if time.monotonic() >= deadline:
                raise AssertionError(f"Timed out waiting for barrier {tag!r}")
            await asyncio.sleep(0.01)


def _build_legacy_spec(
    tmp_path: Path,
    *,
    name: str,
    prompt_steps: list[dict[str, Any]] | None,
    turns: list[list[dict[str, Any]]] | None,
    session_id: str,
    initialize: dict[str, Any] | None = None,
    session_new: dict[str, Any] | None = None,
    config_options: dict[str, Any] | None = None,
    between_turns: list[dict[str, Any]] | None = None,
    on_cancel: list[dict[str, Any]] | None = None,
    extension_ack: dict[str, dict[str, Any]] | None = None,
    resume_capability: Any = ...,
    resume_error: dict[str, Any] | None = None,
    resume_session_id: str | None = None,
    resume_result: dict[str, Any] | None = None,
    fail_start_count: int = 0,
    fail_before_resume_count: int = 0,
    pid_path: Path | None = None,
    resume_turns: list[list[dict[str, Any]]] | None = None,
    sigterm_cancel_exit_delay: float | None = None,
    log_outbound: bool = True,
    compat_config_options: bool = False,
) -> dict[str, Any]:
    spec: dict[str, Any] = {"session_id": session_id, "log_outbound": log_outbound}
    if compat_config_options:
        spec["compat_config_options"] = True
    if turns is not None:
        spec["turns"] = turns
    else:
        spec["prompt_steps"] = prompt_steps or []
    if initialize is not None:
        spec["initialize"] = initialize
    if session_new is not None:
        spec["session_new"] = session_new
    if config_options is not None:
        spec["config_options"] = config_options
    if between_turns is not None:
        spec["between_turns"] = between_turns
    if on_cancel is not None:
        spec["on_cancel"] = on_cancel
    if extension_ack is not None:
        spec["extension_ack"] = extension_ack
    if resume_capability is not ...:
        spec["resume_capability"] = resume_capability
    if resume_error is not None:
        spec["resume_error"] = resume_error
    if resume_session_id is not None:
        spec["resume_session_id"] = resume_session_id
    if resume_result is not None:
        spec["resume_result"] = resume_result
    if fail_start_count > 0 or fail_before_resume_count > 0:
        spec["fail_state_path"] = str(tmp_path / f"scripted_fail_{name}.txt")
        spec["fail_start_count"] = fail_start_count
        spec["fail_before_resume_count"] = fail_before_resume_count
    if pid_path is not None:
        spec["pid_file"] = str(pid_path)
    if resume_turns is not None:
        spec["resume_turns"] = resume_turns
    if sigterm_cancel_exit_delay is not None:
        spec["sigterm_cancel_exit_delay"] = sigterm_cancel_exit_delay
    return spec


def build_scripted_acp_command(
    tmp_path: Path,
    *,
    name: str = "ScriptedTest",
    prompt_steps: list[dict[str, Any]] | None = None,
    turns: list[list[dict[str, Any]]] | None = None,
    session_id: str = "scripted-session-1",
    extension_ack: dict[str, dict[str, Any]] | None = None,
    resume_capability: Any = ...,
    resume_error: dict[str, Any] | None = None,
    resume_session_id: str | None = None,
    resume_result: dict[str, Any] | None = None,
    fail_start_count: int = 0,
    fail_before_resume_count: int = 0,
    pid_path: Path | None = None,
    resume_turns: list[list[dict[str, Any]]] | None = None,
    sigterm_cancel_exit_delay: float | None = None,
) -> tuple[str, Path]:
    """Write a scripted fake ACP agent to *tmp_path* and return ``(cmd, log_path)``.

    Logs incoming client->agent frames only so callers scanning raw JSONL lines
    see the client's request sequence without interleaved agent notifications.
    """
    spec = _build_legacy_spec(
        tmp_path,
        name=name,
        prompt_steps=prompt_steps,
        turns=turns,
        session_id=session_id,
        extension_ack=extension_ack,
        resume_capability=resume_capability,
        resume_error=resume_error,
        resume_session_id=resume_session_id,
        resume_result=resume_result,
        fail_start_count=fail_start_count,
        fail_before_resume_count=fail_before_resume_count,
        pid_path=pid_path,
        resume_turns=resume_turns,
        sigterm_cancel_exit_delay=sigterm_cancel_exit_delay,
        log_outbound=False,
        compat_config_options=True,
    )
    files = write_scripted_agent_spec(tmp_path, name=name, spec=spec)
    return files.command, files.log_path


def make_scripted_acp_agent(
    tmp_path: Path,
    *,
    name: str = "ScriptedTest",
    prompt_steps: list[dict[str, Any]] | None = None,
    turns: list[list[dict[str, Any]]] | None = None,
    session_id: str = "scripted-session-1",
    fs_delegation: bool = False,
    initialize: dict[str, Any] | None = None,
    session_new: dict[str, Any] | None = None,
    config_options: dict[str, Any] | None = None,
    between_turns: list[dict[str, Any]] | None = None,
    on_cancel: list[dict[str, Any]] | None = None,
    extension_ack: dict[str, dict[str, Any]] | None = None,
    resume_capability: Any = ...,
    resume_error: dict[str, Any] | None = None,
    resume_session_id: str | None = None,
    resume_result: dict[str, Any] | None = None,
    fail_start_count: int = 0,
    fail_before_resume_count: int = 0,
    pid_path: Path | None = None,
    resume_turns: list[list[dict[str, Any]]] | None = None,
    sigterm_cancel_exit_delay: float | None = None,
    acp_extensions: tuple[str, ...] = (),
    standard_subagents: bool = True,
) -> ScriptedAcpAgent:
    """Create an :class:`AcpExecutor` backed by a hermetic scripted fake agent."""
    from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor

    spec = _build_legacy_spec(
        tmp_path,
        name=name,
        prompt_steps=prompt_steps,
        turns=turns,
        session_id=session_id,
        initialize=initialize,
        session_new=session_new,
        config_options=config_options,
        between_turns=between_turns,
        on_cancel=on_cancel,
        extension_ack=extension_ack,
        resume_capability=resume_capability,
        resume_error=resume_error,
        resume_session_id=resume_session_id,
        resume_result=resume_result,
        fail_start_count=fail_start_count,
        fail_before_resume_count=fail_before_resume_count,
        pid_path=pid_path,
        resume_turns=resume_turns,
        sigterm_cancel_exit_delay=sigterm_cancel_exit_delay,
        log_outbound=True,
    )
    files = write_scripted_agent_spec(tmp_path, name=name, spec=spec)
    executor = AcpExecutor(
        AcpAgentConfig(
            command=files.command,
            name=name,
            omnigent_mcp=False,
            acp_extensions=acp_extensions,
            standard_subagents=standard_subagents,
        ),
        cwd=str(tmp_path),
    )
    if fs_delegation:
        executor._fs_delegation = True
    return ScriptedAcpAgent(executor=executor, log_path=files.log_path)


if __name__ == "__main__":
    raise SystemExit(run_scripted_agent_cli(exit_on_blocked_io=True))
