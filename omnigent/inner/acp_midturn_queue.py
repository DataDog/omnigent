"""Generic ACP mid-turn queued user message delivery and consumption tracking.

For opted ACP sessions whose agent advertises the ``user_message_queued``
feature under a granted extension namespace ``<ns>``, mid-turn user injections
are forwarded immediately as ``_<ns>/user_message_queued`` JSON-RPC
notifications instead of waiting for the next turn.

The runner keeps the message buffered until the agent acknowledges consumption
via ``_<ns>/user_message_consumed`` (handled synchronously in stdout FIFO order
before ``session/prompt`` completes), which emits ``injection.consumed`` so the
message is never replayed as a second prompt turn. If the turn ends without an
ack, the next-turn ``session/prompt`` carries the same ``messageId`` in
``_meta["<ns>/user_message"]`` so the agent can deduplicate any late race.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import enum
import logging
import re
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, NamedTuple

from omnigent.acp_extensions import NamespaceGrant
from omnigent.inner._acp_metadata import _META_INPUT_ITEM_ID
from omnigent.inner.acp_port import AcpClientPort

_logger = logging.getLogger(__name__)

USER_MESSAGE_QUEUED_FEATURE = "user_message_queued"
PROTOCOL_VERSION = 1
MAX_MESSAGE_ID_CHARS = 128
MAX_CONSUMED_IDS = 1024

_TEXT_BLOCK_TYPES = frozenset({"text", "input_text"})


class EnqueueOutcome(enum.Enum):
    """Result of attempting to deliver a mid-turn user message to an executor."""

    DELIVERED = "delivered"
    QUEUED = "queued"
    REFUSED = "refused"

    def __bool__(self) -> bool:
        return self is not EnqueueOutcome.REFUSED


class EnqueueClassification(NamedTuple):
    """Adapter-facing classification of an ``enqueue_session_message`` return value."""

    outcome: str
    warn_fallback: bool
    emit_consumed_now: bool


def classify_enqueue_result(result: bool | EnqueueOutcome) -> EnqueueClassification:
    """Classify an ``enqueue_session_message`` return value for adapter handling."""
    if result is EnqueueOutcome.QUEUED:
        return EnqueueClassification(
            outcome="executor_queued",
            warn_fallback=False,
            emit_consumed_now=False,
        )
    if result is EnqueueOutcome.DELIVERED or result is True:
        return EnqueueClassification(
            outcome="executor_accepted",
            warn_fallback=False,
            emit_consumed_now=True,
        )
    return EnqueueClassification(
        outcome="executor_refused",
        warn_fallback=True,
        emit_consumed_now=False,
    )


def outcome_label(result: bool | EnqueueOutcome) -> str:
    """Return the structured input-diagnostics outcome label for *result*."""
    return classify_enqueue_result(result).outcome


def is_deferred_ack(result: bool | EnqueueOutcome) -> bool:
    """Return True when *result* defers ``injection.consumed`` until an agent ack."""
    return result is EnqueueOutcome.QUEUED


@dataclass(frozen=True)
class _MidTurnDeliveryContext:
    message_id: str | None
    injection_id: str | None
    on_consumed: Callable[[str], None] | None
    raw_injection: Any = None


@dataclass
class _PendingMidTurnMessage:
    callbacks: list[tuple[str, Callable[[str], None]]]

    def add(self, injection_id: str | None, on_consumed: Callable[[str], None] | None) -> None:
        if injection_id is None or on_consumed is None:
            return
        if any(existing_id == injection_id for existing_id, _ in self.callbacks):
            return
        self.callbacks.append((injection_id, on_consumed))


_DELIVERY_CTX: contextvars.ContextVar[_MidTurnDeliveryContext | None] = contextvars.ContextVar(
    "omnigent_acp_midturn_delivery",
    default=None,
)

_NON_TEXT_BLOCK_KEYS = frozenset({"image_url", "file_data", "file_id", "filename", "data", "url"})


def _valid_message_id(value: object) -> str | None:
    if isinstance(value, str) and 0 < len(value) <= MAX_MESSAGE_ID_CHARS and bool(value.strip()):
        return value
    return None


_RFC3339_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)$",
    re.ASCII,
)


def _is_valid_rfc3339_timestamp(value: object) -> bool:
    if not isinstance(value, str) or _RFC3339_RE.fullmatch(value) is None:
        return False
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False
    return parsed.tzinfo is not None


def _has_non_text_blocks(raw_input: Any) -> bool:
    """Return True if *raw_input* contains any non-text content blocks or attachments."""
    if raw_input is None or isinstance(raw_input, str):
        return False
    if not isinstance(raw_input, list | tuple):
        return False
    for item in raw_input:
        if isinstance(item, str):
            continue
        if isinstance(item, Mapping):
            item_type = item.get("type")
            if isinstance(item_type, str) and item_type == "message" and "content" in item:
                if _has_non_text_blocks(item.get("content")):
                    return True
                continue
            if item_type is not None:
                if not isinstance(item_type, str) or item_type not in _TEXT_BLOCK_TYPES:
                    return True
                continue
            if any(key in item for key in _NON_TEXT_BLOCK_KEYS) or not isinstance(
                item.get("text"), str
            ):
                return True
            continue
        item_type = getattr(item, "type", None)
        if isinstance(item_type, str) and item_type == "message" and hasattr(item, "content"):
            if _has_non_text_blocks(getattr(item, "content", None)):
                return True
            continue
        if not isinstance(item_type, str) or item_type not in _TEXT_BLOCK_TYPES:
            return True
    return False


def _injection_has_non_text(injection: Any) -> bool:
    if injection is None:
        return False
    raw_input = getattr(injection, "input", None)
    if raw_input is None:
        raw_input = getattr(injection, "content", None)
    return _has_non_text_blocks(raw_input)


def _select_message_id(injection: Any) -> str | None:
    """Choose the most stable identifier available for a mid-turn injection."""
    for attr in ("_persisted_item_id", "injection_id", "input_stable_id", "pending_id"):
        candidate = _valid_message_id(getattr(injection, attr, None))
        if candidate is not None:
            return candidate
    return None


@contextlib.contextmanager
def midturn_delivery_scope(injection: Any, ctx: Any) -> Iterator[None]:
    """Bind injection identity and an ack callback for the active enqueue call."""
    message_id = _select_message_id(injection)
    raw_injection_id = getattr(injection, "injection_id", None)
    injection_id = (
        raw_injection_id if isinstance(raw_injection_id, str) and raw_injection_id else None
    )

    def _emit_consumed(inj_id: str) -> None:
        from omnigent.server.schemas import InjectionConsumedEvent

        ctx.emit(InjectionConsumedEvent(type="injection.consumed", injection_id=inj_id))

    token = _DELIVERY_CTX.set(
        _MidTurnDeliveryContext(
            message_id=message_id,
            injection_id=injection_id,
            on_consumed=_emit_consumed if injection_id is not None else None,
            raw_injection=injection,
        )
    )
    try:
        yield
    finally:
        _DELIVERY_CTX.reset(token)


def _extract_text_blocks(content: Any) -> list[dict[str, str]]:
    """Convert string or text content blocks into ACP ``text`` blocks.

    Returns an empty list when *content* is empty or carries any non-text block
    (such as an image or file attachment) so callers fall back to next-turn
    delivery without silently dropping attachments.
    """
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content.strip() else []
    if not isinstance(content, list | tuple):
        return []
    blocks: list[dict[str, str]] = []
    for item in content:
        if isinstance(item, str):
            if item.strip():
                blocks.append({"type": "text", "text": item})
            continue
        if not isinstance(item, Mapping):
            return []
        block_type = item.get("type")
        if block_type is not None and (
            not isinstance(block_type, str) or block_type not in _TEXT_BLOCK_TYPES
        ):
            return []
        text = item.get("text")
        if isinstance(text, str) and text.strip():
            blocks.append({"type": "text", "text": text})
    return blocks


class MidTurnMessageQueue:
    """Opted-session live mid-turn message sender and consumption tracker."""

    def __init__(self, port: AcpClientPort, grants: tuple[NamespaceGrant, ...]) -> None:
        self._port = port
        self._grants = grants
        self._namespace: str | None = None
        self._pending: dict[str, _PendingMidTurnMessage] = {}
        self._consumed_ids: OrderedDict[str, None] = OrderedDict()

    @property
    def namespace(self) -> str | None:
        """Negotiated namespace advertising ``user_message_queued``, or ``None``."""
        return self._namespace

    @property
    def supported(self) -> bool:
        """Return True once the agent advertised ``user_message_queued``."""
        return self._namespace is not None

    def set_negotiation(self, negotiation: Mapping[str, Any] | None) -> None:
        """Inspect ``check_ack`` output and select the first namespace with the feature."""
        self._namespace = None
        if not isinstance(negotiation, Mapping):
            return
        for grant in self._grants:
            entry = negotiation.get(grant.namespace)
            if not isinstance(entry, Mapping):
                continue
            acked = entry.get("acked")
            if isinstance(acked, bool) or acked != PROTOCOL_VERSION:
                continue
            features = entry.get("features")
            if isinstance(features, list | tuple) and USER_MESSAGE_QUEUED_FEATURE in features:
                self._namespace = grant.namespace
                return

    def _record_consumed(self, message_id: str) -> None:
        if message_id in self._consumed_ids:
            self._consumed_ids.move_to_end(message_id)
            return
        self._consumed_ids[message_id] = None
        while len(self._consumed_ids) > MAX_CONSUMED_IDS:
            self._consumed_ids.popitem(last=False)

    def _is_prompt_in_flight(self, executor: Any) -> bool:
        proc = getattr(executor, "_proc", None)
        if proc is None or getattr(proc, "returncode", None) is not None:
            return False
        stdin = getattr(proc, "stdin", None)
        if stdin is not None and getattr(stdin, "is_closing", lambda: False)():
            return False
        if not self._port.root_session_id:
            return False
        return getattr(executor, "_active_prompt_request_id", None) is not None and not getattr(
            executor, "_active_prompt_response_received", False
        )

    async def enqueue(self, executor: Any, content: Any) -> bool | EnqueueOutcome:
        """Send *content* as ``_<ns>/user_message_queued`` when an active turn can accept it."""
        if self._namespace is None or not self._is_prompt_in_flight(executor):
            return False
        session_id = self._port.root_session_id
        if not isinstance(session_id, str) or not session_id:
            return False

        delivery = _DELIVERY_CTX.get()
        if delivery is not None and _injection_has_non_text(delivery.raw_injection):
            return EnqueueOutcome.REFUSED
        blocks = _extract_text_blocks(content)
        if not blocks:
            return EnqueueOutcome.REFUSED

        message_id = (
            delivery.message_id
            if delivery is not None and delivery.message_id is not None
            else f"mid_{uuid.uuid4().hex[:16]}"
        )
        if message_id in self._consumed_ids:
            return EnqueueOutcome.DELIVERED

        injection_id = delivery.injection_id if delivery is not None else None
        on_consumed = delivery.on_consumed if delivery is not None else None

        existing = self._pending.get(message_id)
        if existing is not None:
            existing.add(injection_id, on_consumed)
            return EnqueueOutcome.QUEUED

        entry = _PendingMidTurnMessage(callbacks=[])
        entry.add(injection_id, on_consumed)
        # Register before awaiting send_raw so a fast agent ack is never missed.
        self._pending[message_id] = entry

        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "method": f"_{self._namespace}/user_message_queued",
            "params": {
                "v": PROTOCOL_VERSION,
                "sessionId": session_id,
                "messageId": message_id,
                "content": blocks,
                "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            },
        }
        try:
            await self._port.send_raw(payload)
        except asyncio.CancelledError:
            if message_id not in self._consumed_ids and self._pending.get(message_id) is entry:
                self._pending.pop(message_id, None)
            raise
        except Exception:
            if message_id in self._consumed_ids:
                return EnqueueOutcome.QUEUED
            if self._pending.get(message_id) is entry:
                self._pending.pop(message_id, None)
            _logger.warning(
                "ACP mid-turn user_message_queued notification failed; falling back to next turn",
                exc_info=True,
            )
            return False
        return EnqueueOutcome.QUEUED

    def claims(self, msg: Mapping[str, Any]) -> bool:
        """Return True iff *msg* is a ``_<ns>/user_message_consumed`` notification."""
        if self._namespace is None or msg.get("id") is not None:
            return False
        return msg.get("method") == f"_{self._namespace}/user_message_consumed"

    def handle(self, msg: Mapping[str, Any]) -> None:
        """Validate and apply one ``_<ns>/user_message_consumed`` notification."""
        params = msg.get("params")
        if not isinstance(params, Mapping):
            _logger.debug("Ignoring malformed ACP user_message_consumed: params not a mapping")
            return
        version = params.get("v")
        if isinstance(version, bool) or version != PROTOCOL_VERSION:
            _logger.debug("Ignoring ACP user_message_consumed with unsupported v=%r", version)
            return
        session_id = params.get("sessionId")
        if (
            not isinstance(session_id, str)
            or not session_id
            or self._port.root_session_id is None
            or session_id != self._port.root_session_id
        ):
            _logger.debug(
                "Ignoring ACP user_message_consumed for mismatched sessionId=%r", session_id
            )
            return
        message_id = _valid_message_id(params.get("messageId"))
        if message_id is None:
            _logger.debug("Ignoring ACP user_message_consumed with invalid messageId")
            return
        consumed_at = params.get("consumedAt")
        if not _is_valid_rfc3339_timestamp(consumed_at):
            _logger.debug(
                "Ignoring ACP user_message_consumed with invalid consumedAt=%r", consumed_at
            )
            return

        entry = self._pending.pop(message_id, None)
        if entry is None:
            if message_id in self._consumed_ids:
                self._port.note_agent_activity()
            else:
                _logger.debug(
                    "Ignoring unsolicited ACP user_message_consumed for unknown messageId=%r",
                    message_id,
                )
            return

        self._port.note_agent_activity()
        self._record_consumed(message_id)
        for inj_id, callback in entry.callbacks:
            try:
                callback(inj_id)
            except Exception:
                _logger.debug("ACP mid-turn consumption callback failed", exc_info=True)

    def prompt_meta(
        self,
        input_item_id: str | None,
        base: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build ``session/prompt._meta`` and clear stale per-turn pending entries.

        Always reserves ``<ns>/user_message`` for granted namespaces so client-supplied
        ``acp_meta`` cannot inject or spoof the dedupe control key when ``input_item_id``
        is missing or invalid.
        """
        self._pending.clear()
        result: dict[str, Any] = (
            dict(base) if base is not None else {_META_INPUT_ITEM_ID: input_item_id}
        )
        result.setdefault(_META_INPUT_ITEM_ID, input_item_id)
        for grant in self._grants:
            result.pop(f"{grant.namespace}/user_message", None)
        valid_id = _valid_message_id(input_item_id)
        if self._namespace is not None and valid_id is not None:
            result[f"{self._namespace}/user_message"] = {
                "v": PROTOCOL_VERSION,
                "messageId": valid_id,
            }
        return result

    def reset_epoch(self) -> None:
        """Clear per-epoch pending and consumed tracking (preserves negotiated namespace)."""
        self._pending.clear()
        self._consumed_ids.clear()


def _queue_for(executor: Any) -> MidTurnMessageQueue | None:
    router = getattr(executor, "_agent_request_router", None)
    queue = getattr(router, "midturn_queue", None)
    return queue if isinstance(queue, MidTurnMessageQueue) else None


def bind_negotiation(executor: Any) -> None:
    """Propagate ``initialize`` extension negotiation into the executor's mid-turn queue."""
    queue = _queue_for(executor)
    if queue is not None:
        queue.set_negotiation(getattr(executor, "_extension_negotiation", None))


def is_supported(executor: Any) -> bool:
    """Return True when *executor* negotiated mid-turn queued message delivery."""
    queue = _queue_for(executor)
    return queue is not None and queue.supported


async def enqueue(
    executor: Any,
    session_key: str,  # noqa: ARG001 — one ACP session per process
    content: Any,
) -> bool | EnqueueOutcome:
    """Forward a mid-turn user message through *executor*'s mid-turn queue, if active."""
    queue = _queue_for(executor)
    if queue is None:
        return False
    return await queue.enqueue(executor, content)


def meta(
    executor: Any,
    input_item_id: str | None,
    base: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return ``session/prompt._meta`` with reserved mid-turn dedupe identity."""
    queue = _queue_for(executor)
    if queue is None:
        return dict(base) if base is not None else {_META_INPUT_ITEM_ID: input_item_id}
    return queue.prompt_meta(input_item_id, base=base)


__all__ = [
    "MAX_CONSUMED_IDS",
    "MAX_MESSAGE_ID_CHARS",
    "PROTOCOL_VERSION",
    "USER_MESSAGE_QUEUED_FEATURE",
    "EnqueueClassification",
    "EnqueueOutcome",
    "MidTurnMessageQueue",
    "bind_negotiation",
    "classify_enqueue_result",
    "enqueue",
    "is_deferred_ack",
    "is_supported",
    "meta",
    "midturn_delivery_scope",
    "outcome_label",
]
