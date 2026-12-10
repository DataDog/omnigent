"""Structured, sanitized, non-secret diagnostics for ACP startup and resume failures."""

from __future__ import annotations

import re
import signal
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from omnigent.process_logging import redact_log_text

AcpDiagnosticPhase = Literal[
    "pre_initialize",
    "initialize",
    "session_resume",
    "session_new",
    "report_channel",
    "unknown",
]

AcpReasonCategory = Literal[
    "auth_expired",
    "runner_lost",
    "startup_failed",
    "resume_unsupported",
    "resume_refused",
    "timeout",
    "unknown",
]

DEFAULT_DIAGNOSTIC_MAX_CHARS = 400
_STDERR_SUMMARY_LINES = 6
_REDACTED = "[REDACTED]"

_VALID_PHASES: dict[str, AcpDiagnosticPhase] = {
    "pre_initialize": "pre_initialize",
    "initialize": "initialize",
    "session_resume": "session_resume",
    "session_new": "session_new",
    "report_channel": "report_channel",
    "unknown": "unknown",
}
_VALID_REASON_CATEGORIES: dict[str, AcpReasonCategory] = {
    "auth_expired": "auth_expired",
    "runner_lost": "runner_lost",
    "startup_failed": "startup_failed",
    "resume_unsupported": "resume_unsupported",
    "resume_refused": "resume_refused",
    "timeout": "timeout",
    "unknown": "unknown",
}

_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]+-----[\s\S]*?-----END [A-Z0-9 ]+-----",
    re.IGNORECASE,
)
_PEM_LINE_RE = re.compile(r"-----BEGIN [A-Z0-9 ]+-----.*", re.IGNORECASE)
_COOKIE_HEADER_RE = re.compile(
    r"(?i)(\b(?:set-)?cookie\b\s*[:=]\s*)[^\r\n|]+?(?=\s*(?:\||\r|\n|$))"
)
_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:access_token|id_token|refresh_token|token|api[_-]?key|"
    r"client_secret|secret|password|passwd|auth|signature|sig|session|session_id|"
    r"credential|bearer|key|code)=)[^&\s\"'<>#]+"
)
_ENV_SECRET_RE = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|ACCESS_KEY|"
    r"PRIVATE_KEY|AUTH|COOKIE|SESSION_KEY|CREDENTIAL)[A-Z0-9_]*=)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)
_WHITESPACE_RE = re.compile(r"\s+")

_AUTH_EXPIRED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\btoken\b[^\n]{0,40}\b(?:expired|revoked|invalid)\b"),
    re.compile(r"(?i)\b(?:expired|revoked)\s+(?:access\s+|refresh\s+|sso\s+|oauth\s+)?token\b"),
    re.compile(r"(?i)\bcredentials?\s+(?:have\s+|has\s+|are\s+)?(?:expired|invalid|missing)\b"),
    re.compile(r"(?i)\b(?:session|sso|oauth|auth(?:entication)?)\s+(?:has\s+)?expired\b"),
    re.compile(r"(?i)\bauth(?:entication)?\s+(?:required|failed|expired)\b"),
    re.compile(r"(?i)\bre-?authenticate\b"),
    re.compile(r"(?i)\blogin\s+required\b"),
    re.compile(r"(?i)\bnot\s+logged\s+in\b"),
    re.compile(r"(?i)\bplease\s+(?:log\s*in|sign\s*in)\b"),
    re.compile(r"(?i)\brun\b[^\n]{0,40}\blogin\b"),
    re.compile(r"(?i)\b(?:unauthenticated|unauthorized|invalid_grant)\b"),
    re.compile(r"(?i)\b(?:http\s+)?401\b"),
)


def sanitize_acp_diagnostic_text(
    text: str,
    *,
    max_chars: int = DEFAULT_DIAGNOSTIC_MAX_CHARS,
) -> str:
    """Scrub credentials, cookies, PEM blocks, and ANSI escapes from diagnostic text."""
    if not text:
        return ""
    cleaned = _ANSI_ESCAPE_RE.sub("", text)
    cleaned = _PEM_BLOCK_RE.sub(_REDACTED, cleaned)
    cleaned = _PEM_LINE_RE.sub(_REDACTED, cleaned)
    cleaned = _COOKIE_HEADER_RE.sub(r"\1" + _REDACTED, cleaned)
    cleaned = _QUERY_SECRET_RE.sub(r"\1" + _REDACTED, cleaned)
    cleaned = _ENV_SECRET_RE.sub(r"\1" + _REDACTED, cleaned)
    cleaned = redact_log_text(cleaned, include_whitespace_credentials=True)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if max_chars > 0 and len(cleaned) > max_chars:
        if max_chars <= 3:
            return cleaned[:max_chars]
        return cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


def _signal_name(signum: int) -> str:
    """Return a POSIX signal name (e.g. ``"SIGKILL"``) for a positive signal number."""
    try:
        return signal.Signals(signum).name
    except ValueError:
        return f"SIG{signum}"


def snapshot_acp_process_exit(
    proc: object,
    recent_stderr: Iterable[str] | None = None,
    *,
    max_chars: int = DEFAULT_DIAGNOSTIC_MAX_CHARS,
) -> tuple[int | None, str | None, str | None]:
    """Capture ``(exit_code, exit_signal, stderr_summary)`` from an ACP subprocess."""
    returncode = getattr(proc, "returncode", None) if proc is not None else None
    exit_code: int | None = None
    exit_signal: str | None = None
    if isinstance(returncode, int) and not isinstance(returncode, bool):
        if returncode < 0:
            exit_signal = _signal_name(-returncode)
        else:
            exit_code = returncode

    stderr_summary: str | None = None
    if recent_stderr is not None:
        sanitized_lines = [
            cleaned
            for line in list(recent_stderr)[-_STDERR_SUMMARY_LINES:]
            if isinstance(line, str)
            and line.strip()
            and (cleaned := sanitize_acp_diagnostic_text(line, max_chars=max_chars))
        ]
        if sanitized_lines:
            joined = " | ".join(sanitized_lines)
            if max_chars > 0 and len(joined) > max_chars:
                joined = (
                    joined[: max_chars - 3].rstrip() + "..."
                    if max_chars > 3
                    else joined[:max_chars]
                )
            stderr_summary = joined
    return exit_code, exit_signal, stderr_summary


def classify_acp_exit_reason(
    *,
    phase: AcpDiagnosticPhase,
    exc: BaseException | None = None,
    stderr_summary: str | None = None,
    error_text: str | None = None,
    exit_code: int | None = None,
    exit_signal: str | None = None,
) -> AcpReasonCategory:
    """Conservatively categorize an ACP startup or resume failure for client recovery UX."""
    del exit_code
    combined_parts: list[str] = []
    if stderr_summary:
        combined_parts.append(stderr_summary)
    if error_text:
        combined_parts.append(error_text)
    if exc is not None:
        exc_text = str(exc)
        if exc_text:
            combined_parts.append(exc_text)
    combined = "\n".join(combined_parts)

    if combined and any(pattern.search(combined) for pattern in _AUTH_EXPIRED_PATTERNS):
        return "auth_expired"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if phase == "report_channel":
        return "runner_lost"
    if exit_signal is not None:
        return "runner_lost"
    if phase in ("pre_initialize", "initialize", "session_new"):
        return "startup_failed"
    if isinstance(exc, EOFError | BrokenPipeError | ConnectionError):
        return "runner_lost"
    return "unknown"


@dataclass(frozen=True)
class AcpExitDiagnostics:
    """Non-secret structured diagnostics attached to ACP startup/resume failures."""

    phase: AcpDiagnosticPhase = "unknown"
    reason_category: AcpReasonCategory = "unknown"
    exit_code: int | None = None
    exit_signal: str | None = None
    attempts: int | None = None
    stderr_summary: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a bounded, sanitized JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "phase": self.phase,
            "reason_category": self.reason_category,
        }
        if self.exit_code is not None and not isinstance(self.exit_code, bool):
            payload["exit_code"] = int(self.exit_code)
        if isinstance(self.exit_signal, str) and self.exit_signal.strip():
            payload["exit_signal"] = self.exit_signal.strip()[:32]
        if self.attempts is not None and not isinstance(self.attempts, bool) and self.attempts > 0:
            payload["attempts"] = int(self.attempts)
        if isinstance(self.stderr_summary, str) and self.stderr_summary.strip():
            sanitized = sanitize_acp_diagnostic_text(self.stderr_summary)
            if sanitized:
                payload["stderr_summary"] = sanitized
        return payload


def sanitize_acp_diagnostics_dict(raw: object) -> dict[str, Any] | None:
    """Validate and sanitize an arbitrary diagnostics mapping into the canonical safe shape."""
    if not isinstance(raw, Mapping):
        return None
    raw_phase = raw.get("phase")
    raw_reason = raw.get("reason_category")
    phase: AcpDiagnosticPhase = (
        _VALID_PHASES.get(raw_phase, "unknown") if isinstance(raw_phase, str) else "unknown"
    )
    reason_category: AcpReasonCategory = (
        _VALID_REASON_CATEGORIES.get(raw_reason, "unknown")
        if isinstance(raw_reason, str)
        else "unknown"
    )
    raw_exit_code = raw.get("exit_code")
    exit_code = (
        int(raw_exit_code)
        if isinstance(raw_exit_code, int) and not isinstance(raw_exit_code, bool)
        else None
    )
    raw_signal = raw.get("exit_signal")
    exit_signal = (
        raw_signal.strip()[:32] if isinstance(raw_signal, str) and raw_signal.strip() else None
    )
    raw_attempts = raw.get("attempts")
    attempts = (
        int(raw_attempts)
        if isinstance(raw_attempts, int)
        and not isinstance(raw_attempts, bool)
        and raw_attempts > 0
        else None
    )
    raw_stderr = raw.get("stderr_summary")
    stderr_summary = (
        sanitize_acp_diagnostic_text(raw_stderr)
        if isinstance(raw_stderr, str) and raw_stderr.strip()
        else None
    )
    return AcpExitDiagnostics(
        phase=phase,
        reason_category=reason_category,
        exit_code=exit_code,
        exit_signal=exit_signal,
        attempts=attempts,
        stderr_summary=stderr_summary,
    ).to_dict()
