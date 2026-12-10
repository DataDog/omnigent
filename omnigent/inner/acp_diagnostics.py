"""Structured, non-secret diagnostics for ACP subprocess startup and session loss.

Classifies ``reason_category`` internally from in-memory stderr lines (stripping
ANSI escapes before pattern matching) and emits only allowlisted structured
fields (``phase``, ``reason_category``, ``exit_code``, ``exit_signal``,
``attempts``). Raw stderr text is never included in diagnostics payloads.
"""

from __future__ import annotations

import re
import signal
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

AcpDiagnosticPhase = Literal[
    "pre_initialize",
    "initialize",
    "session_resume",
    "session_new",
    "report_channel",
    "unknown",
]

AcpExitReasonCategory = Literal[
    "auth_expired",
    "runner_lost",
    "startup_failed",
    "resume_unsupported",
    "resume_refused",
    "timeout",
    "unknown",
]

_VALID_PHASES: frozenset[str] = frozenset(
    {
        "pre_initialize",
        "initialize",
        "session_resume",
        "session_new",
        "report_channel",
        "unknown",
    }
)
_VALID_REASON_CATEGORIES: frozenset[str] = frozenset(
    {
        "auth_expired",
        "runner_lost",
        "startup_failed",
        "resume_unsupported",
        "resume_refused",
        "timeout",
        "unknown",
    }
)
_CANONICAL_SIGNALS: dict[str, str] = {sig.name: sig.name for sig in signal.Signals}

# Strip CSI / OSC / single-char ANSI escape sequences before classifying stderr text.
_ANSI_ESCAPE_RE = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])"
)

# Conservative generic indicators of expired auth / login-required failures.
_AUTH_EXPIRED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)\b(?:token|session|credential|credentials|sso|oauth|login)\b[^.\n]{0,40}\bexpired\b"
    ),
    re.compile(
        r"(?i)\bexpired\b[^.\n]{0,40}\b(?:token|session|credential|credentials|sso|oauth|auth)\b"
    ),
    re.compile(
        r"(?i)\b(?:login|log\s+in|re-?authenticate|re-?login|sign\s+in)\s+(?:required|again|expired)\b"
    ),
    re.compile(r"(?i)\bplease\s+(?:log\s+in|re-?authenticate|sign\s+in)\b"),
    re.compile(r"(?i)\bnot\s+(?:logged\s+in|authenticated)\b"),
    re.compile(r"(?i)\bauthentication\s+(?:required|failed|expired)\b"),
    re.compile(r"(?i)\b(?:http\s*)?401\b|\bunauthorized\b|\binvalid_grant\b|\binvalid_token\b"),
    re.compile(r"(?i)\btoken\s+refresh\s+failed\b"),
    re.compile(r"(?i)\bsso\s+(?:login|session|token)\b[^.\n]{0,40}\b(?:expired|invalid|failed)\b"),
)


def strip_ansi_escapes(text: str) -> str:
    """Remove ANSI terminal escape sequences from *text*."""
    return _ANSI_ESCAPE_RE.sub("", text)


def canonicalize_exit_signal(value: object) -> str | None:
    """Return a canonical POSIX signal name (e.g. ``"SIGKILL"``) or ``None``."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        if value == 0:
            return None
        try:
            return signal.Signals(abs(value)).name
        except ValueError:
            return None
    if isinstance(value, str):
        cleaned = value.strip().upper()
        if not cleaned:
            return None
        if cleaned in _CANONICAL_SIGNALS:
            return _CANONICAL_SIGNALS[cleaned]
        if cleaned.isascii() and cleaned.isdigit() and len(cleaned) <= 3:
            try:
                num = int(cleaned)
                if num > 0:
                    return signal.Signals(num).name
            except ValueError:
                return None
    return None


def snapshot_acp_process_exit(
    proc: Any,
    recent_stderr: Iterable[str] | None = None,
) -> tuple[int | None, str | None, tuple[str, ...]]:
    """Capture ``(exit_code, exit_signal, raw_stderr_lines)`` from an ACP subprocess.

    The returned stderr lines are intended strictly for in-memory reason
    classification and must never be emitted in diagnostic payloads or user-visible
    ``acp_extension_session_lost`` error messages.
    """
    exit_code: int | None = None
    exit_signal: str | None = None
    returncode = getattr(proc, "returncode", None) if proc is not None else None
    if isinstance(returncode, int):
        if returncode < 0:
            exit_signal = canonicalize_exit_signal(-returncode)
        else:
            exit_code = returncode
    stderr_lines = (
        tuple(line for line in recent_stderr if isinstance(line, str))
        if recent_stderr is not None
        else ()
    )
    return exit_code, exit_signal, stderr_lines


def classify_acp_exit_reason(
    *,
    phase: AcpDiagnosticPhase,
    exc: BaseException | None = None,
    stderr_lines: Iterable[str] | None = None,
    exit_code: int | None = None,
    exit_signal: str | None = None,
) -> AcpExitReasonCategory:
    """Classify an ACP startup/resume failure into a structured reason category.

    Inspects *stderr_lines* and *exc* strictly in memory (after stripping ANSI
    escapes) and returns only an allowlisted enum category.
    """
    combined_parts: list[str] = []
    if stderr_lines is not None:
        for line in stderr_lines:
            if isinstance(line, str) and line:
                combined_parts.append(strip_ansi_escapes(line))
    if exc is not None:
        exc_text = str(exc)
        if exc_text:
            combined_parts.append(strip_ansi_escapes(exc_text))
    combined = "\n".join(combined_parts)
    if combined and any(pattern.search(combined) for pattern in _AUTH_EXPIRED_PATTERNS):
        return "auth_expired"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if phase == "report_channel":
        return "runner_lost"
    if exit_signal is not None:
        return "runner_lost"
    if exit_code is not None and exit_code != 0:
        return "startup_failed"
    if isinstance(exc, EOFError | ConnectionError | BrokenPipeError):
        return "runner_lost"
    if phase in ("pre_initialize", "initialize", "session_new"):
        return "startup_failed"
    if phase == "session_resume":
        return "runner_lost"
    return "unknown"


@dataclass(frozen=True)
class AcpExitDiagnostics:
    """Allowlisted, non-secret diagnostic metadata for ACP exit/loss events."""

    phase: AcpDiagnosticPhase
    reason_category: AcpExitReasonCategory
    exit_code: int | None = None
    exit_signal: str | None = None
    attempts: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a JSON-ready dict containing only allowlisted structured fields."""
        payload: dict[str, Any] = {
            "phase": self.phase if self.phase in _VALID_PHASES else "unknown",
            "reason_category": (
                self.reason_category
                if self.reason_category in _VALID_REASON_CATEGORIES
                else "unknown"
            ),
        }
        if isinstance(self.exit_code, int) and not isinstance(self.exit_code, bool):
            payload["exit_code"] = self.exit_code
        canonical_signal = canonicalize_exit_signal(self.exit_signal)
        if canonical_signal is not None:
            payload["exit_signal"] = canonical_signal
        if (
            isinstance(self.attempts, int)
            and not isinstance(self.attempts, bool)
            and self.attempts > 0
        ):
            payload["attempts"] = self.attempts
        return payload


def format_acp_exit_summary(diagnostics: Mapping[str, Any] | None) -> str:
    """Format a concise, non-secret summary string from allowlisted diagnostics."""
    sanitized = sanitize_acp_diagnostics_dict(diagnostics)
    if sanitized is None:
        return "phase=unknown, reason=unknown"
    parts = [
        f"phase={sanitized['phase']}",
        f"reason={sanitized['reason_category']}",
    ]
    if "exit_code" in sanitized:
        parts.append(f"exit_code={sanitized['exit_code']}")
    if "exit_signal" in sanitized:
        parts.append(f"exit_signal={sanitized['exit_signal']}")
    if "attempts" in sanitized:
        parts.append(f"attempts={sanitized['attempts']}")
    return ", ".join(parts)


def sanitize_acp_diagnostics_dict(raw: object) -> dict[str, Any] | None:
    """Validate and keep only allowlisted structured fields from a diagnostics mapping."""
    if not isinstance(raw, Mapping):
        return None
    raw_phase = raw.get("phase")
    phase = (
        cast(AcpDiagnosticPhase, raw_phase)
        if isinstance(raw_phase, str) and raw_phase in _VALID_PHASES
        else "unknown"
    )
    raw_reason = raw.get("reason_category")
    reason_category = (
        cast(AcpExitReasonCategory, raw_reason)
        if isinstance(raw_reason, str) and raw_reason in _VALID_REASON_CATEGORIES
        else "unknown"
    )
    raw_exit_code = raw.get("exit_code")
    exit_code = (
        raw_exit_code
        if isinstance(raw_exit_code, int) and not isinstance(raw_exit_code, bool)
        else None
    )
    exit_signal = canonicalize_exit_signal(raw.get("exit_signal"))
    raw_attempts = raw.get("attempts")
    attempts = (
        raw_attempts
        if isinstance(raw_attempts, int)
        and not isinstance(raw_attempts, bool)
        and raw_attempts > 0
        else None
    )
    return AcpExitDiagnostics(
        phase=phase,
        reason_category=reason_category,
        exit_code=exit_code,
        exit_signal=exit_signal,
        attempts=attempts,
    ).to_dict()
