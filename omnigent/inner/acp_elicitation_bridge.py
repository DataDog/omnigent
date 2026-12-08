"""Generic reader-side ACP form-elicitation bridge.

Relays opted-in root ACP ``elicitation/create`` (form mode) requests as
Omnigent elicitation cards via ``AcpClientPort.form_elicitation_handler()``,
allowing text streaming and concurrent asks to continue while humans decide.
Handles ``$/cancel_request`` withdrawals, client interrupts (cancel before
``session/cancel``), abnormal turn exits, and EOF/close abandonment with
atomic first-terminal-wins settlement.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import logging
import math
import os
import secrets
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from omnigent.acp_extensions import filter_meta
from omnigent.inner.acp_port import AcpClientPort, FormElicitationHandler
from omnigent.server.schemas import ElicitationRequestParams, ElicitationResult

_logger = logging.getLogger(__name__)

ELICITATION_CREATE_METHOD = "elicitation/create"
CANCEL_REQUEST_METHOD = "$/cancel_request"
ELICITATION_ID_PREFIX = "elicit_acp_"
MAX_PENDING_ELICITATIONS = 32
DEFAULT_MAX_WAIT_SECONDS = 86400.0
_MAX_WAIT_ENV_VAR = "OMNIGENT_ACP_ELICITATION_MAX_WAIT_S"
_ACP_REQUEST_CANCELLED_CODE = -32800
_TRANSPORT_CLOSED_ERRORS = (
    BrokenPipeError,
    ConnectionResetError,
    OSError,
    RuntimeError,
    AssertionError,
)


class _BadElicitation(ValueError):
    """Invalid ACP ``elicitation/create`` payload with contracted JSON-RPC reason."""

    def __init__(self, reason: str, message: str | None = None) -> None:
        super().__init__(message or reason)
        self.reason = reason
        self.message = message or reason


@dataclass
class _PendingEntry:
    elicitation_id: str
    task: asyncio.Task[None]
    wire_token: object
    timer: asyncio.TimerHandle | None = None


def _resolve_max_wait_seconds(explicit: float | None) -> float:
    if explicit is not None:
        return float(explicit)
    raw = os.environ.get(_MAX_WAIT_ENV_VAR)
    if raw is None or not raw.strip():
        return DEFAULT_MAX_WAIT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        _logger.warning(
            "Invalid %s=%r; falling back to %.1fs",
            _MAX_WAIT_ENV_VAR,
            raw,
            DEFAULT_MAX_WAIT_SECONDS,
        )
        return DEFAULT_MAX_WAIT_SECONDS
    if math.isnan(value) or math.isinf(value):
        return DEFAULT_MAX_WAIT_SECONDS
    return value


def _is_valid_request_id(request_id: Any) -> bool:
    return isinstance(request_id, (int, str)) and not isinstance(request_id, bool)


def _handler_accepts_kwarg(handler: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(handler)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def to_elicitation_params(
    acp_params: dict[str, Any],
    *,
    request_id: Any,
    tool_call_known: bool,
    meta_namespaces: Iterable[str],
) -> ElicitationRequestParams:
    """Validate an ACP ``elicitation/create`` params object into Omnigent card params."""
    if not isinstance(acp_params, dict):
        raise _BadElicitation("bad_schema", "elicitation/create params must be an object")

    mode = acp_params.get("mode", "form")
    if mode != "form":
        raise _BadElicitation("mode_not_supported", f"Unsupported elicitation mode: {mode!r}")

    message = acp_params.get("message")
    if not isinstance(message, str):
        raise _BadElicitation("bad_schema", "elicitation/create message must be a string")

    requested_schema = acp_params.get("requestedSchema")
    if not isinstance(requested_schema, dict) or requested_schema.get("type") != "object":
        raise _BadElicitation(
            "bad_schema",
            "elicitation/create requestedSchema must be a JSON Schema object with type='object'",
        )

    diag: dict[str, Any] = {
        "requestId": request_id,
        "sessionId": acp_params.get("sessionId"),
    }
    tool_call_id = acp_params.get("toolCallId")
    if isinstance(tool_call_id, str) and tool_call_id:
        if tool_call_known:
            diag["toolCallId"] = tool_call_id
        else:
            _logger.debug(
                "acp elicitation request_id=%r dropped unknown toolCallId=%r",
                request_id,
                tool_call_id,
            )

    acp_block: dict[str, Any] = {"diag": diag}
    filtered_meta = filter_meta(acp_params.get("_meta"), meta_namespaces)
    if filtered_meta:
        # Preserve filtered _meta values verbatim without model re-serialization.
        acp_block = {"_meta": copy.deepcopy(filtered_meta), "diag": diag}

    return ElicitationRequestParams(
        mode="form",
        message=message,
        requestedSchema=copy.deepcopy(requested_schema),
        acp=acp_block,
    )


class AcpElicitationBridge:
    """Reader-side handler bridging ACP form elicitations to Omnigent cards."""

    def __init__(
        self,
        port: AcpClientPort,
        *,
        meta_namespaces: tuple[str, ...],
        hold_absolute: bool = True,
        max_wait_seconds: float | None = None,
    ) -> None:
        self._port = port
        self._meta_namespaces = tuple(meta_namespaces)
        self._hold_absolute = bool(hold_absolute)
        self._max_wait_seconds: float = _resolve_max_wait_seconds(max_wait_seconds)
        self._pending: dict[Any, _PendingEntry] = {}
        # Maps each in-flight request id to its unique reservation token until reply finishes.
        self._in_flight_wire_ids: dict[Any, object] = {}
        self._expire_tasks: dict[asyncio.Task[None], tuple[Any, object]] = {}
        self._settle_epoch: int = 0
        self._seen_tool_calls: set[str] = set()
        # Ref-counted ids of TurnContexts currently being interrupted; rejects
        # late elicitation/create requests without mutating TurnContext.cancelled
        # before interrupt_session() completes.
        self._fenced_ctx_ids: dict[int, int] = {}

    @property
    def pending(self) -> bool:
        """Return True while at least one ACP elicitation is awaiting a reply."""
        return bool(self._pending)

    @property
    def settle_epoch(self) -> int:
        """Monotonic counter bumped on every terminal elicitation transition."""
        return self._settle_epoch

    def reset_epoch(self) -> None:
        """Clear per-epoch observed root tool call ids."""
        self._seen_tool_calls.clear()

    def fence_turns(self, ctxs: Iterable[Any]) -> None:
        """Reject new elicitation/create requests for turns currently being interrupted."""
        for ctx in ctxs:
            ctx_id = id(ctx)
            self._fenced_ctx_ids[ctx_id] = self._fenced_ctx_ids.get(ctx_id, 0) + 1

    def unfence_turns(self, ctxs: Iterable[Any]) -> None:
        """Release the interrupt fence once turn cancellation has finalized."""
        for ctx in ctxs:
            ctx_id = id(ctx)
            count = self._fenced_ctx_ids.get(ctx_id, 0)
            if count <= 1:
                self._fenced_ctx_ids.pop(ctx_id, None)
            else:
                self._fenced_ctx_ids[ctx_id] = count - 1

    def observe_notification(self, msg: Mapping[str, Any]) -> None:
        """Track root ``tool_call`` ids announced via ``session/update`` before queue drain."""
        if msg.get("method") != "session/update":
            return
        params = msg.get("params")
        if not isinstance(params, Mapping):
            return
        root_session_id = self._port.root_session_id
        if root_session_id is None or params.get("sessionId") != root_session_id:
            return
        update = params.get("update")
        if not isinstance(update, Mapping) or update.get("sessionUpdate") != "tool_call":
            return
        tool_call_id = update.get("toolCallId")
        if isinstance(tool_call_id, str) and tool_call_id:
            self._seen_tool_calls.add(tool_call_id)

    def claims(self, msg: Mapping[str, Any]) -> bool:
        """Return True for ``elicitation/create`` requests or ``$/cancel_request``."""
        method = msg.get("method")
        msg_id = msg.get("id")
        if method == ELICITATION_CREATE_METHOD and msg_id is not None:
            return True
        return method == CANCEL_REQUEST_METHOD and msg_id is None

    async def handle(self, msg: Mapping[str, Any]) -> None:
        """Dispatch one claimed ``elicitation/create`` request or ``$/cancel_request``."""
        method = msg.get("method")
        if method == CANCEL_REQUEST_METHOD:
            await self._handle_cancel_request(msg)
            return
        if method == ELICITATION_CREATE_METHOD:
            await self._handle_elicitation_create(msg)

    async def cancel_all(self, *, reason: Literal["interrupted", "agent_gone"]) -> None:
        """Settle all pending elicitations with ``{"action": "cancel"}`` and stop their waits."""
        items = list(self._pending.items())
        if not items:
            return
        self._pending.clear()
        self._settle_epoch += len(items)
        self._port.note_agent_activity()

        # Settle/cancel every card synchronously before awaiting wire writes so a
        # blocked or cancelled write can never orphan remaining cards.
        completed_tasks: list[asyncio.Task[None]] = []
        for _req_id, entry in items:
            self._cancel_entry_timer(entry)
            if reason == "interrupted":
                # Interrupt settles with action="cancel" and no serialized reason.
                self._record_settle_reason(entry.elicitation_id, None)
                if self._complete_cancel(entry.elicitation_id):
                    completed_tasks.append(entry.task)
                else:
                    entry.task.cancel()
            else:
                self._record_settle_reason(entry.elicitation_id, "agent_gone")
                self._cancel_elicitation_future(entry.elicitation_id)
                entry.task.cancel()

        try:
            for req_id, entry in items:
                try:
                    await self._send_result_best_effort(req_id, {"action": "cancel"})
                finally:
                    self._release_wire_id(req_id, entry.wire_token)
            if completed_tasks:
                await asyncio.gather(*completed_tasks, return_exceptions=True)
        finally:
            for req_id, entry in items:
                self._release_wire_id(req_id, entry.wire_token)
            for task in completed_tasks:
                if not task.done():
                    task.cancel()

    def abandon_all(self) -> None:
        """Abandon all pending elicitations on EOF/close without writing any wire reply."""
        expire_items = list(self._expire_tasks.items())
        self._expire_tasks.clear()
        for expire_task, (req_id, wire_token) in expire_items:
            self._release_wire_id(req_id, wire_token)
            if not expire_task.done():
                expire_task.cancel()
        items = list(self._pending.items())
        if not items:
            return
        self._pending.clear()
        self._settle_epoch += len(items)
        self._port.note_agent_activity()
        for req_id, entry in items:
            self._cancel_entry_timer(entry)
            self._release_wire_id(req_id, entry.wire_token)
            self._record_settle_reason(entry.elicitation_id, "agent_gone")
            self._cancel_elicitation_future(entry.elicitation_id)
            entry.task.cancel()

    def _is_known_root_tool_call(self, tool_call_id: object) -> bool:
        if not isinstance(tool_call_id, str) or not tool_call_id:
            return False
        if tool_call_id in self._seen_tool_calls:
            return True
        checker = getattr(self._port, "is_known_root_tool_call", None)
        return bool(callable(checker) and checker(tool_call_id))

    def _active_turn_context(self) -> Any:
        handler = self._port.form_elicitation_handler()
        if handler is None:
            return None
        owner = getattr(handler, "__self__", None)
        if owner is None:
            return None
        get_ctx = getattr(owner, "_callback_context", None)
        if callable(get_ctx):
            ctx = get_ctx()
            if ctx is not None:
                return ctx
        return getattr(owner, "_current_ctx", None)

    def _record_settle_reason(self, elicitation_id: str, reason: str | None) -> None:
        handler = self._port.form_elicitation_handler()
        targets = [
            handler,
            getattr(handler, "__self__", None) if handler is not None else None,
            self._active_turn_context(),
            self._port,
        ]
        for target in targets:
            if target is None:
                continue
            setter = getattr(target, "set_elicitation_settle_reason", None)
            if callable(setter):
                setter(elicitation_id, reason)
                return

    def _release_wire_id(self, req_id: Any, token: object) -> None:
        if self._in_flight_wire_ids.get(req_id) is token:
            self._in_flight_wire_ids.pop(req_id, None)

    def _is_entry_resolved(self, entry: _PendingEntry) -> bool:
        if entry.task.done():
            return True
        ctx = self._active_turn_context()
        if ctx is None:
            return False
        pending = getattr(ctx, "_pending_elicitations", None)
        if not isinstance(pending, Mapping):
            return False
        fut = pending.get(entry.elicitation_id)
        return fut is not None and fut.done() and not fut.cancelled()

    def _cancel_elicitation_future(self, elicitation_id: str) -> None:
        ctx = self._active_turn_context()
        if ctx is None:
            return
        pending = getattr(ctx, "_pending_elicitations", None)
        if not isinstance(pending, Mapping):
            return
        fut = pending.get(elicitation_id)
        if fut is not None and not fut.done():
            fut.cancel()

    def _complete_cancel(self, elicitation_id: str) -> bool:
        ctx = self._active_turn_context()
        if ctx is None:
            return False
        completer = getattr(ctx, "_complete_elicitation", None)
        if not callable(completer):
            return False
        return bool(completer(elicitation_id, ElicitationResult(action="cancel")))

    def _claim_terminal(
        self, req_id: Any, *, expected_wire_token: object | None = None
    ) -> _PendingEntry | None:
        entry = self._pending.get(req_id)
        if entry is None or (
            expected_wire_token is not None and entry.wire_token is not expected_wire_token
        ):
            _logger.debug(
                "acp elicitation request_id=%r already settled; dropping late transition",
                req_id,
            )
            return None
        del self._pending[req_id]
        self._cancel_entry_timer(entry)
        self._settle_epoch += 1
        self._port.note_agent_activity()
        return entry

    @staticmethod
    def _cancel_entry_timer(entry: _PendingEntry) -> None:
        if entry.timer is not None:
            entry.timer.cancel()
            entry.timer = None

    def _is_out_of_turn_handler(self, handler: FormElicitationHandler | None) -> bool:
        if handler is None:
            return True
        owner = getattr(handler, "__self__", None)
        if owner is None:
            return False
        get_ctx = getattr(owner, "_callback_context", None)
        if not callable(get_ctx):
            return False
        ctx = get_ctx()
        if ctx is None:
            return True
        if id(ctx) in self._fenced_ctx_ids:
            return True
        cancelled = getattr(ctx, "cancelled", None)
        return bool(cancelled is not None and cancelled.is_set())

    def _on_max_wait_expired(self, req_id: Any, wire_token: object) -> None:
        existing = self._pending.get(req_id)
        if (
            existing is None
            or existing.wire_token is not wire_token
            or self._is_entry_resolved(existing)
        ):
            return
        entry = self._claim_terminal(req_id, expected_wire_token=wire_token)
        if entry is None:
            return
        self._record_settle_reason(entry.elicitation_id, "unanswered")
        self._cancel_elicitation_future(entry.elicitation_id)
        entry.task.cancel()
        reply_task = asyncio.create_task(
            self._finish_expired_reply(req_id, wire_token),
            name=f"acp-elicitation-expire:{entry.elicitation_id}",
        )
        self._expire_tasks[reply_task] = (req_id, wire_token)
        reply_task.add_done_callback(self._on_expire_task_done)

    def _on_expire_task_done(self, task: asyncio.Task[None]) -> None:
        info = self._expire_tasks.pop(task, None)
        if info is not None:
            req_id, wire_token = info
            self._release_wire_id(req_id, wire_token)

    async def _finish_expired_reply(self, req_id: Any, wire_token: object) -> None:
        try:
            await self._send_result_best_effort(req_id, {"action": "cancel"})
        finally:
            self._release_wire_id(req_id, wire_token)

    async def _settle(
        self,
        req_id: Any,
        *,
        wire_token: object,
        result: dict[str, Any] | None = None,
        error: tuple[int, str, dict[str, Any] | None] | None = None,
    ) -> bool:
        """Atomically transition *req_id* to terminal and write the sole wire reply."""
        entry = self._claim_terminal(req_id, expected_wire_token=wire_token)
        if entry is None:
            return False
        try:
            if error is not None:
                code, message, data = error
                await self._reply_error_best_effort(req_id, code, message, data)
            elif result is not None:
                await self._send_result_best_effort(req_id, result)
        finally:
            self._release_wire_id(req_id, entry.wire_token)
        return True

    async def _send_result_best_effort(self, req_id: Any, result: dict[str, Any]) -> None:
        try:
            await self._port.send_raw({"jsonrpc": "2.0", "id": req_id, "result": result})
        except _TRANSPORT_CLOSED_ERRORS as exc:
            _logger.debug(
                "acp elicitation skipped result reply for id=%r (transport closed): %s",
                req_id,
                exc,
            )

    async def _reply_error_best_effort(
        self,
        req_id: Any,
        code: int,
        message: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        try:
            await self._port.reply_error(req_id, code, message, data)
        except _TRANSPORT_CLOSED_ERRORS as exc:
            _logger.debug(
                "acp elicitation skipped error reply for id=%r (transport closed): %s",
                req_id,
                exc,
            )

    async def _handle_cancel_request(self, msg: Mapping[str, Any]) -> None:
        params = msg.get("params")
        target_id = params.get("requestId") if isinstance(params, Mapping) else None
        if not _is_valid_request_id(target_id):
            return
        existing = self._pending.get(target_id)
        if existing is None or self._is_entry_resolved(existing):
            return
        entry = self._claim_terminal(target_id, expected_wire_token=existing.wire_token)
        if entry is None:
            return
        self._record_settle_reason(entry.elicitation_id, "withdrawn")
        self._cancel_elicitation_future(entry.elicitation_id)
        entry.task.cancel()
        try:
            await self._reply_error_best_effort(
                target_id, _ACP_REQUEST_CANCELLED_CODE, "Request cancelled"
            )
        finally:
            self._release_wire_id(target_id, entry.wire_token)

    async def _handle_elicitation_create(self, msg: Mapping[str, Any]) -> None:
        req_id = msg.get("id")
        if not _is_valid_request_id(req_id):
            await self._reply_error_best_effort(
                None,
                -32600,
                "Invalid elicitation request id",
            )
            return

        if req_id in self._pending or req_id in self._in_flight_wire_ids:
            # Use id=None (JSON-RPC Invalid Request) so no correlated id gets two replies.
            await self._reply_error_best_effort(
                None,
                -32600,
                f"Duplicate in-flight elicitation request id: {req_id!r}",
                {"reason": "duplicate_id", "requestId": req_id},
            )
            return

        wire_token = object()
        self._in_flight_wire_ids[req_id] = wire_token
        raw_params = msg.get("params")
        if not isinstance(raw_params, dict):
            try:
                await self._reply_error_best_effort(
                    req_id,
                    -32602,
                    "elicitation/create params must be an object",
                    {"reason": "bad_schema"},
                )
            finally:
                self._release_wire_id(req_id, wire_token)
            return

        session_id = raw_params.get("sessionId")
        root_session_id = self._port.root_session_id
        if (
            not isinstance(session_id, str)
            or not session_id
            or root_session_id is None
            or session_id != root_session_id
        ):
            try:
                await self._reply_error_best_effort(
                    req_id,
                    -32602,
                    "elicitation/create sessionId does not match the root ACP session",
                    {"reason": "bad_session"},
                )
            finally:
                self._release_wire_id(req_id, wire_token)
            return

        try:
            card_params = to_elicitation_params(
                raw_params,
                request_id=req_id,
                tool_call_known=self._is_known_root_tool_call(raw_params.get("toolCallId")),
                meta_namespaces=self._meta_namespaces,
            )
        except _BadElicitation as exc:
            try:
                await self._reply_error_best_effort(
                    req_id,
                    -32602,
                    exc.message,
                    {"reason": exc.reason},
                )
            finally:
                self._release_wire_id(req_id, wire_token)
            return

        if len(self._pending) >= MAX_PENDING_ELICITATIONS:
            try:
                await self._reply_error_best_effort(
                    req_id,
                    -32603,
                    f"Too many pending ACP elicitations (limit {MAX_PENDING_ELICITATIONS})",
                    {"reason": "bridge_failed"},
                )
            finally:
                self._release_wire_id(req_id, wire_token)
            return

        handler = self._port.form_elicitation_handler()
        if self._is_out_of_turn_handler(handler):
            self._settle_epoch += 1
            self._port.note_agent_activity()
            try:
                await self._send_result_best_effort(req_id, {"action": "cancel"})
            finally:
                self._release_wire_id(req_id, wire_token)
            return
        assert handler is not None

        elicitation_id = f"{ELICITATION_ID_PREFIX}{secrets.token_hex(16)}"
        task = asyncio.create_task(
            self._run_elicitation(req_id, elicitation_id, wire_token, handler, card_params),
            name=f"acp-elicitation:{elicitation_id}",
        )
        timer: asyncio.TimerHandle | None = None
        if self._max_wait_seconds > 0:
            timer = asyncio.get_running_loop().call_later(
                self._max_wait_seconds,
                self._on_max_wait_expired,
                req_id,
                wire_token,
            )
        self._pending[req_id] = _PendingEntry(
            elicitation_id=elicitation_id,
            task=task,
            wire_token=wire_token,
            timer=timer,
        )
        self._port.note_agent_activity()

    async def _call_handler(
        self,
        handler: FormElicitationHandler,
        elicitation_id: str,
        params: ElicitationRequestParams,
    ) -> Any:
        if _handler_accepts_kwarg(handler, "hold_absolute"):
            return await handler(elicitation_id, params, hold_absolute=self._hold_absolute)
        return await handler(elicitation_id, params)

    async def _run_elicitation(
        self,
        req_id: Any,
        elicitation_id: str,
        wire_token: object,
        handler: FormElicitationHandler,
        params: ElicitationRequestParams,
    ) -> None:
        try:
            result = await self._call_handler(handler, elicitation_id, params)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _logger.warning(
                "acp elicitation handler failed for id=%r (%s): %s",
                req_id,
                elicitation_id,
                exc,
            )
            await self._settle(
                req_id,
                wire_token=wire_token,
                error=(-32603, f"Elicitation bridge failed: {exc}", {"reason": "bridge_failed"}),
            )
            return

        reply = _format_handler_result(result)
        await self._settle(req_id, wire_token=wire_token, result=reply)


def _format_handler_result(result: Any) -> dict[str, Any]:
    if isinstance(result, Mapping):
        raw_action = result.get("action", "cancel")
        content = result.get("content")
    else:
        raw_action = getattr(result, "action", "cancel")
        content = getattr(result, "content", None)

    action = raw_action if raw_action in ("accept", "decline", "cancel") else "cancel"
    reply: dict[str, Any] = {"action": action}
    if action == "accept" and content is not None:
        reply["content"] = content
    return reply


__all__ = [
    "CANCEL_REQUEST_METHOD",
    "DEFAULT_MAX_WAIT_SECONDS",
    "ELICITATION_CREATE_METHOD",
    "ELICITATION_ID_PREFIX",
    "MAX_PENDING_ELICITATIONS",
    "AcpElicitationBridge",
    "to_elicitation_params",
]
