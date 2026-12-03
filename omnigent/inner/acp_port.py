"""Narrow port protocol isolating ACP extension modules from executor internals."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Protocol, runtime_checkable

FormElicitationHandler = Callable[..., Awaitable[Any]]


@runtime_checkable
class AcpClientPort(Protocol):
    """Narrow executor surface consumed by ACP extension negotiation/relay/elicitation."""

    @property
    def root_session_id(self) -> str | None: ...

    @property
    def native_epoch(self) -> str | None: ...

    def report_identity_ready(self) -> bool: ...

    async def send_raw(self, msg: dict[str, Any]) -> None: ...

    async def reply_error(
        self,
        request_id: Any,
        code: int,
        message: str,
        data: dict[str, Any] | None = None,
    ) -> None: ...

    async def append_root_observation(
        self,
        observation: dict[str, Any],
        *,
        latch_on_failure: bool,
    ) -> None: ...

    def note_agent_activity(self) -> None: ...

    def fail_report_delivery(self, exc: BaseException) -> None: ...

    def form_elicitation_handler(self) -> FormElicitationHandler | None: ...

    def is_known_root_tool_call(self, tool_call_id: str) -> bool: ...
