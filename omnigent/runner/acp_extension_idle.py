"""Runner-side idle-exemption lease manager for opted ACP extension sessions.

Holds the ``acp-extension-relay`` background activity in
:class:`HarnessProcessManager` while a runner hosts a live opted ACP session
whose root extension namespace has been negotiated, preventing both the runner
idle watchdog and the harness process-manager idle reaper from shutting it down
early. Releases the lease when the session ends, its harness exits, or
:envvar:`OMNIGENT_ACP_EXTENSION_IDLE_TIMEOUT_S` (default 24 h) elapses with no
turn or relay activity.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import math
import os
import time
from collections.abc import Awaitable, Callable
from typing import Any, cast

from omnigent.acp_extensions import (
    ACP_EXTENSION_IDLE_TIMEOUT_ENV,
    ACP_EXTENSION_RELAY_ACTIVITY_ID,
    DEFAULT_ACP_EXTENSION_IDLE_TIMEOUT_S,
)

_logger = logging.getLogger("omnigent.runner.app")
_DEFAULT_ACTIVE_TURN_POLL_S = 5.0


def resolve_acp_extension_idle_timeout_s() -> float:
    """Resolve the opted-ACP idle exemption cap in seconds.

    Honors :envvar:`OMNIGENT_ACP_EXTENSION_IDLE_TIMEOUT_S` (default 24 h =
    86400 s). ``0`` disables the idle exemption so opted sessions follow the
    normal runner and harness idle timeouts. Unparseable, non-finite, or
    negative values log a warning and fall back to the 24 h default rather
    than failing runner startup.
    """
    raw = os.environ.get(ACP_EXTENSION_IDLE_TIMEOUT_ENV)
    if raw is None or not raw.strip():
        return float(DEFAULT_ACP_EXTENSION_IDLE_TIMEOUT_S)
    try:
        value = float(raw)
    except ValueError:
        _logger.warning(
            "%s=%r is not a number; using default %ss",
            ACP_EXTENSION_IDLE_TIMEOUT_ENV,
            raw,
            DEFAULT_ACP_EXTENSION_IDLE_TIMEOUT_S,
        )
        return float(DEFAULT_ACP_EXTENSION_IDLE_TIMEOUT_S)
    if not math.isfinite(value) or value < 0:
        _logger.warning(
            "%s=%r must be a non-negative finite number; using default %ss",
            ACP_EXTENSION_IDLE_TIMEOUT_ENV,
            raw,
            DEFAULT_ACP_EXTENSION_IDLE_TIMEOUT_S,
        )
        return float(DEFAULT_ACP_EXTENSION_IDLE_TIMEOUT_S)
    return value


class AcpExtensionIdleLeaseManager:
    """Manage capped ``acp-extension-relay`` background-activity leases per session."""

    def __init__(
        self,
        *,
        process_manager: Any | None,
        is_turn_active: Callable[[str], bool],
        timeout_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        active_turn_poll_s: float = _DEFAULT_ACTIVE_TURN_POLL_S,
    ) -> None:
        self._process_manager = process_manager
        self._is_turn_active = is_turn_active
        self._timeout_s = (
            float(timeout_s) if timeout_s is not None else resolve_acp_extension_idle_timeout_s()
        )
        self._clock = clock
        self._sleep = sleep
        self._active_turn_poll_s = active_turn_poll_s
        # Live negotiated sessions stay distinct from active leases so a later
        # turn or relay on a still-live harness can re-arm after cap expiry.
        self._negotiated: set[str] = set()
        self._lease_active: set[str] = set()
        self._active_lease_seq: dict[str, int] = {}
        self._next_op_seq: int = 0
        self._last_activity: dict[str, float] = {}
        self._activity_seq: dict[str, int] = {}
        self._timer_tasks: dict[str, asyncio.Task[None]] = {}
        self._rearm_tasks: dict[str, asyncio.Task[bool]] = {}
        self._release_tasks: set[asyncio.Task[None]] = set()
        self._closed: bool = False
        self._lock = asyncio.Lock()

    @property
    def timeout_s(self) -> float:
        """Configured idle cap in seconds (``0.0`` disables exemption)."""
        return self._timeout_s

    def is_holding(self, session_id: str) -> bool:
        """Return whether *session_id* currently holds a live extension idle lease."""
        if session_id not in self._lease_active:
            return False
        return self._is_lease_live(session_id)

    def _bump_op_seq(self) -> int:
        self._next_op_seq += 1
        return self._next_op_seq

    async def on_negotiated(self, session_id: str) -> bool:
        """Acquire or refresh the ``acp-extension-relay`` lease after negotiation."""
        if self._closed or self._timeout_s <= 0 or self._process_manager is None:
            return False
        op_seq = self._bump_op_seq()
        async with self._lock:
            if self._closed:
                return False
            self._negotiated.add(session_id)
            self._bump_activity(session_id)
            armed = await self._arm_locked(session_id)
            if armed:
                self._active_lease_seq[session_id] = op_seq
            return armed

    def note_activity(self, session_id: str) -> None:
        """Refresh the idle-cap deadline on turn or extension-relay activity.

        Runs synchronously without acquiring :attr:`_lock` so activity arriving
        while cap expiry awaits the process-manager registry lock is observed
        immediately by the conditional clear predicate. If the cap previously
        expired while the negotiated session stayed live, schedules re-arming.
        """
        if self._closed or session_id not in self._negotiated:
            return
        self._bump_activity(session_id)
        if session_id not in self._lease_active:
            self._schedule_rearm(session_id)

    async def on_report_event(self, session_id: str, event: str) -> None:
        """Handle lifecycle events emitted by :class:`AcpSessionReportSubscriber`."""
        if event == "negotiated":
            await self.on_negotiated(session_id)
        elif event == "relay":
            # Bump synchronously before awaiting _lock so an in-flight expiry
            # clear sees this activity inside process_manager._registry_lock.
            if self._closed or session_id not in self._negotiated:
                return
            self._bump_activity(session_id)
            if session_id not in self._lease_active:
                await self._rearm_if_live(session_id)
        elif event == "release":
            await self.release(session_id)

    async def release(self, session_id: str, *, refresh_last_used: bool = False) -> None:
        """Release the ``acp-extension-relay`` lease and forget the negotiated session."""
        release_seq = self._bump_op_seq()
        # Spawn and shield immediately so caller cancellation while queued on self._lock
        # or process_manager._registry_lock still completes the clear without cross-task
        # lock ownership handoff.
        task = asyncio.create_task(
            self._do_release(
                session_id,
                refresh_last_used=refresh_last_used,
                release_seq=release_seq,
            ),
            name=f"acp-extension-idle-release:{session_id}",
        )
        self._release_tasks.add(task)
        task.add_done_callback(self._release_tasks.discard)
        await asyncio.shield(task)

    async def _do_release(
        self,
        session_id: str,
        *,
        refresh_last_used: bool,
        release_seq: int,
    ) -> None:
        async with self._lock:
            if self._active_lease_seq.get(session_id, 0) > release_seq:
                # A newer on_negotiated() already acquired the lease after this release().
                return
            had_lease = session_id in self._lease_active
            self._negotiated.discard(session_id)
            self._last_activity.pop(session_id, None)
            self._activity_seq.pop(session_id, None)
            timer = self._timer_tasks.pop(session_id, None)
            rearm = self._rearm_tasks.pop(session_id, None)
            current = asyncio.current_task()
            for task in (timer, rearm):
                if task is not None and task is not current and not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
            if had_lease:
                await self._clear_lease(session_id, refresh_last_used=refresh_last_used)
            # Only clear _lease_active once process_manager finishes clearing so
            # is_holding() stays aligned with has_active_background_activity().
            self._lease_active.discard(session_id)
            self._active_lease_seq.pop(session_id, None)

    async def shutdown(self) -> None:
        """Cancel all active cap and re-arm tasks during runner shutdown."""
        self._closed = True
        async with self._lock:
            tasks = [*self._timer_tasks.values(), *self._rearm_tasks.values()]
            self._timer_tasks.clear()
            self._rearm_tasks.clear()
            self._negotiated.clear()
            self._lease_active.clear()
            self._active_lease_seq.clear()
            self._last_activity.clear()
            self._activity_seq.clear()
            release_tasks = list(self._release_tasks)
        current = asyncio.current_task()
        for task in tasks:
            if task is not current and not task.done():
                task.cancel()
        pending = [t for t in (*tasks, *release_tasks) if t is not current]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    def _bump_activity(self, session_id: str) -> None:
        self._last_activity[session_id] = self._clock()
        self._activity_seq[session_id] = self._activity_seq.get(session_id, 0) + 1

    def _schedule_rearm(self, session_id: str) -> None:
        existing = self._rearm_tasks.get(session_id)
        if existing is not None and not existing.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(
            self._rearm_if_live(session_id),
            name=f"acp-extension-idle-rearm:{session_id}",
        )
        self._rearm_tasks[session_id] = task

        def _cleanup(done: asyncio.Task[bool]) -> None:
            if self._rearm_tasks.get(session_id) is done:
                self._rearm_tasks.pop(session_id, None)

        task.add_done_callback(_cleanup)

    async def _rearm_if_live(self, session_id: str) -> bool:
        if self._closed or self._timeout_s <= 0 or self._process_manager is None:
            return False
        async with self._lock:
            if self._closed or session_id not in self._negotiated:
                return False
            if session_id in self._lease_active and self._is_lease_live(session_id):
                self._ensure_watchdog_locked(session_id)
                return True
            return await self._arm_locked(session_id)

    async def _arm_locked(self, session_id: str) -> bool:
        if self._closed:
            return False
        raw_register = getattr(self._process_manager, "register_background_activity", None)
        if not callable(raw_register):
            self._forget_negotiated_locked(session_id)
            return False
        register = cast(Callable[[str, str], Awaitable[bool]], raw_register)
        registered = await register(session_id, ACP_EXTENSION_RELAY_ACTIVITY_ID)
        if not registered or self._closed:
            if registered and self._closed:
                await self._clear_lease(session_id, refresh_last_used=False)
            self._forget_negotiated_locked(session_id)
            return False
        self._lease_active.add(session_id)
        self._ensure_watchdog_locked(session_id)
        return True

    def _ensure_watchdog_locked(self, session_id: str) -> None:
        existing = self._timer_tasks.get(session_id)
        if existing is None or existing.done():
            self._timer_tasks[session_id] = asyncio.create_task(
                self._cap_watchdog(session_id),
                name=f"acp-extension-idle-cap:{session_id}",
            )

    def _forget_negotiated_locked(self, session_id: str) -> None:
        self._negotiated.discard(session_id)
        self._lease_active.discard(session_id)
        self._active_lease_seq.pop(session_id, None)
        self._last_activity.pop(session_id, None)
        self._activity_seq.pop(session_id, None)

    def _is_lease_live(self, session_id: str) -> bool:
        if self._process_manager is None:
            return False
        checker = getattr(self._process_manager, "has_active_background_activity", None)
        if callable(checker):
            return bool(checker(session_id))
        return True

    async def _clear_lease(
        self,
        session_id: str,
        *,
        refresh_last_used: bool,
        can_clear: Callable[[], bool] | None = None,
    ) -> bool:
        if self._process_manager is None:
            return True
        raw_clear = getattr(self._process_manager, "clear_background_activity", None)
        if not callable(raw_clear):
            return True
        clear = cast(Callable[..., Awaitable[object]], raw_clear)
        try:
            params = inspect.signature(clear).parameters
            kwargs: dict[str, Any] = {}
            if "refresh_last_used" in params:
                kwargs["refresh_last_used"] = refresh_last_used
            if "can_clear" in params and can_clear is not None:
                kwargs["can_clear"] = can_clear
            result = await clear(session_id, ACP_EXTENSION_RELAY_ACTIVITY_ID, **kwargs)
        except Exception:  # noqa: BLE001
            return True
        if "can_clear" in params and can_clear is not None and isinstance(result, bool):
            return result
        if can_clear is not None and not can_clear():
            raw_register = getattr(self._process_manager, "register_background_activity", None)
            if callable(raw_register):
                register = cast(Callable[[str, str], Awaitable[bool]], raw_register)
                with contextlib.suppress(Exception):
                    await register(session_id, ACP_EXTENSION_RELAY_ACTIVITY_ID)
            return False
        return True

    async def _cap_watchdog(self, session_id: str) -> None:
        while True:
            if self._closed or session_id not in self._lease_active:
                return
            last = self._last_activity.get(session_id)
            if last is None:
                return
            if not self._is_lease_live(session_id):
                async with self._lock:
                    if self._closed:
                        return
                    if not self._is_lease_live(session_id):
                        self._forget_negotiated_locked(session_id)
                        if self._timer_tasks.get(session_id) is asyncio.current_task():
                            self._timer_tasks.pop(session_id, None)
                        return
                continue
            remaining = (last + self._timeout_s) - self._clock()
            if remaining > 0:
                await self._sleep(remaining)
                continue
            if self._is_turn_active(session_id):
                await self._sleep(min(self._active_turn_poll_s, self._timeout_s))
                continue
            async with self._lock:
                if self._closed or session_id not in self._lease_active:
                    return
                current_last = self._last_activity.get(session_id)
                if current_last is None:
                    return
                if (current_last + self._timeout_s) - self._clock() > 0 or self._is_turn_active(
                    session_id
                ):
                    continue
                snapshot_seq = self._activity_seq.get(session_id, 0)

                def _still_expired(expected_seq: int = snapshot_seq) -> bool:
                    return (
                        session_id in self._negotiated
                        and self._activity_seq.get(session_id, 0) == expected_seq
                        and not self._is_turn_active(session_id)
                        and (self._last_activity.get(session_id, 0.0) + self._timeout_s)
                        <= self._clock()
                    )

                cleared = await self._clear_lease(
                    session_id,
                    refresh_last_used=False,
                    can_clear=_still_expired,
                )
                if not cleared:
                    # Newer activity arrived while waiting on the process-manager lock.
                    continue
                self._lease_active.discard(session_id)
                if self._timer_tasks.get(session_id) is asyncio.current_task():
                    self._timer_tasks.pop(session_id, None)
                _logger.info(
                    "ACP extension idle cap (%.1fs) elapsed with no activity; releasing %s lease",
                    self._timeout_s,
                    ACP_EXTENSION_RELAY_ACTIVITY_ID,
                    extra={"session_id": session_id},
                )
                return


__all__ = [
    "ACP_EXTENSION_IDLE_TIMEOUT_ENV",
    "ACP_EXTENSION_RELAY_ACTIVITY_ID",
    "DEFAULT_ACP_EXTENSION_IDLE_TIMEOUT_S",
    "AcpExtensionIdleLeaseManager",
    "resolve_acp_extension_idle_timeout_s",
]
