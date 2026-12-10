"""Structured, sanitized, non-secret diagnostics for ACP startup and resume failures."""

from __future__ import annotations

import re
import signal
from collections import deque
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
    r"-----BEGIN ([A-Z0-9 ]+)-----[\s\S]*?-----END \1-----",
    re.IGNORECASE,
)
_PEM_BEGIN_RE = re.compile(r"-----BEGIN ([A-Z0-9 ]+)-----", re.IGNORECASE)
_PEM_END_RE = re.compile(r"-----END ([A-Z0-9 ]+)-----", re.IGNORECASE)
_PEM_UNTERMINATED_RE = re.compile(r"-----BEGIN [A-Z0-9 ]+-----[\s\S]*$", re.IGNORECASE)
_PEM_END_LINE_RE = re.compile(r".*-----END [A-Z0-9 ]+-----", re.IGNORECASE)
_PEM_BODY_LINE_RE = re.compile(r"^(?:[A-Za-z0-9+/=_-]{16,}|[A-Za-z0-9+/]{4,}={1,2})$")
_CANONICAL_SIGNALS: dict[str, str] = {sig.name.upper(): sig.name for sig in signal.Signals}
_SENSITIVE_HEADER_PREFIX = (
    r"""(?:['"]?)\b(?:(?:set-)?cookie|(?:proxy-)?authorization)\b(?:['"]?)\s*[:=]"""
)
_FOLDED_SENSITIVE_HEADER_RE = re.compile(
    rf"(?im)({_SENSITIVE_HEADER_PREFIX}[ \t]*)[^\r\n]*(?:\r?\n[ \t]+[^\r\n]*)+"
)
_SENSITIVE_HEADER_RE = re.compile(rf"(?i){_SENSITIVE_HEADER_PREFIX}")
_SENSITIVE_HEADER_VALUE_RE = re.compile(
    rf"""(?i)({_SENSITIVE_HEADER_PREFIX}[ \t]*)"""
    r"""(?![ \t]*\[REDACTED\](?:\s|$|[,;|}"']))"""
    r"""(?:"(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*'|[^\r\n]+)"""
)
_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:access_token|id_token|refresh_token|token|api[_-]?key|"
    r"client_secret|secret|password|passwd|auth|signature|sig|session|session_id|"
    r"credential|bearer|key|code)=)[^&\s\"'<>#]+"
)
_ENV_SECRET_KEY_PREFIX = (
    r"\b([A-Z0-9_]*(?:TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|ACCESS_KEY|"
    r"PRIVATE_KEY|AUTH|COOKIE|SESSION_KEY|CREDENTIAL)[A-Z0-9_]*=)"
)
_ENV_SECRET_RE = re.compile(
    rf"""(?i){_ENV_SECRET_KEY_PREFIX}(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;]+)"""
)
_OPEN_QUOTED_ENV_SECRET_RE = re.compile(
    rf"""(?i){_ENV_SECRET_KEY_PREFIX}(["'])(?:\\.|(?!\2)[^\\\r\n])*$"""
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


def strip_ansi_escapes(text: str) -> str:
    """Remove ANSI CSI/OSC escape sequences from *text*."""
    return _ANSI_ESCAPE_RE.sub("", text) if text else ""


def _sanitize_acp_single_line(text: str) -> str:
    """Scrub credentials, sensitive headers, and inline PEM markers from one line."""
    cleaned = strip_ansi_escapes(text)
    cleaned = _PEM_BLOCK_RE.sub(_REDACTED, cleaned)
    cleaned = _PEM_UNTERMINATED_RE.sub(_REDACTED, cleaned)
    cleaned = _PEM_END_LINE_RE.sub(_REDACTED, cleaned)
    cleaned = _FOLDED_SENSITIVE_HEADER_RE.sub(r"\1" + _REDACTED, cleaned)
    cleaned = _SENSITIVE_HEADER_VALUE_RE.sub(r"\1" + _REDACTED, cleaned)
    cleaned = _QUERY_SECRET_RE.sub(r"\1" + _REDACTED, cleaned)
    cleaned = _ENV_SECRET_RE.sub(r"\1" + _REDACTED, cleaned)
    cleaned = redact_log_text(cleaned, include_whitespace_credentials=True)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def sanitize_acp_diagnostic_text(
    text: str,
    *,
    max_chars: int = DEFAULT_DIAGNOSTIC_MAX_CHARS,
) -> str:
    """Scrub credentials, cookies, PEM blocks, and ANSI escapes from diagnostic text."""
    if not text:
        return ""
    if "\n" in text or "\r" in text:
        filtered: list[str] = []
        state = AcpStderrFilterState()
        for raw_line in text.splitlines():
            kept = process_acp_stderr_line(raw_line, kept_lines=filtered, state=state)
            if kept is not None:
                filtered.append(kept)
        cleaned = " ".join(
            piece for line in filtered if (piece := _sanitize_acp_single_line(line))
        )
        cleaned = _sanitize_acp_single_line(cleaned)
    else:
        cleaned = _sanitize_acp_single_line(text)
    if max_chars > 0 and len(cleaned) > max_chars:
        if max_chars <= 3:
            return cleaned[:max_chars]
        return cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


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


def filter_sensitive_header_continuation(
    line: str, *, in_sensitive_header: bool
) -> tuple[str | None, bool]:
    """Drop RFC-folded continuation lines after sensitive HTTP headers.

    Expects *line* with ANSI escapes stripped and only ``\\r\\n`` removed
    (preserving leading and whitespace-only spaces/tabs). A truly empty line
    (``""``) or a non-indented line clears the fold state; any line starting
    with space or tab (even whitespace-only) keeps the fold state active and
    is dropped while *in_sensitive_header* is ``True``.
    """
    if not line:
        return None, False
    if in_sensitive_header and line[0] in (" ", "\t"):
        return None, True
    if not line.strip():
        return None, False
    starts_sensitive = _SENSITIVE_HEADER_RE.search(line) is not None
    return line, starts_sensitive


def filter_pem_stderr_line(line: str, *, pem_label: str | None) -> tuple[str | None, str | None]:
    """Filter one stderr line while tracking multiline PEM blocks by label.

    Strips ANSI escapes before checking markers so colored ``BEGIN``/``END``
    lines cannot bypass PEM state tracking, only closes an active PEM block on
    a matching ``END <LABEL>`` marker, and handles another ``BEGIN`` starting
    on the same line after an ``END`` marker. Returns ``(kept_line_or_none,
    next_pem_label)``; PEM body lines are dropped so secrets never enter ring
    buffers even if the ``BEGIN`` header later scrolls out.
    """
    remaining = strip_ansi_escapes(line)
    active_label = pem_label.upper() if pem_label else None
    chunks: list[str] = []
    while remaining:
        if active_label is not None:
            end_pattern = re.compile(rf"-----END {re.escape(active_label)}-----", re.IGNORECASE)
            end_match = end_pattern.search(remaining)
            if end_match is None:
                break
            active_label = None
            remaining = remaining[end_match.end() :].lstrip()
            continue
        begin_match = _PEM_BEGIN_RE.search(remaining)
        if begin_match is None:
            tail = remaining.strip()
            if tail:
                chunks.append(tail)
            break
        prefix = remaining[: begin_match.start()].rstrip()
        if prefix:
            chunks.append(prefix)
        if not chunks or chunks[-1] != _REDACTED:
            chunks.append(_REDACTED)
        active_label = begin_match.group(1).upper()
        remaining = remaining[begin_match.end() :]
    out = " ".join(chunks).strip() or None
    return out, active_label


@dataclass
class AcpStderrFilterState:
    """Streaming line-filter state for PEM blocks, folded headers, and multiline secrets."""

    pem_label: str | None = None
    in_sensitive_header: bool = False
    open_secret_quote: str | None = None

    def reset(self) -> None:
        """Clear all streaming filter state (e.g. on subprocess restart)."""
        self.pem_label = None
        self.in_sensitive_header = False
        self.open_secret_quote = None


def looks_like_pem_body_line(line: str) -> bool:
    """Return whether *line* looks like a base64 PEM body line (possibly clipped)."""
    return bool(_PEM_BODY_LINE_RE.fullmatch(line.strip().removesuffix("...[truncated]")))


def _filter_multiline_quoted_secret(line: str, *, state: AcpStderrFilterState) -> str | None:
    """Scrub multiline quoted env-secret assignments (e.g. ``ACCESS_TOKEN=\"\nval\n\"``)."""
    if state.open_secret_quote is not None:
        close_match = re.search(rf"(?<!\\){re.escape(state.open_secret_quote)}", line)
        if close_match is None:
            return None
        state.open_secret_quote = None
        trailing = line[close_match.end() :].lstrip()
        if not trailing:
            return None
        line = trailing
    open_match = _OPEN_QUOTED_ENV_SECRET_RE.search(line)
    if open_match is not None:
        state.open_secret_quote = open_match.group(2)
        line = line[: open_match.start()] + open_match.group(1) + _REDACTED
    return line


def process_acp_stderr_line(
    raw_line: str,
    *,
    kept_lines: list[str] | deque[str],
    state: AcpStderrFilterState,
    pending_debug: list[str] | None = None,
) -> str | None:
    """Filter one stderr line for folded headers, PEM blocks, stray footers, and secrets.

    Shared by the live stderr reader, multiline ``sanitize_acp_diagnostic_text``,
    and ``sanitize_acp_stderr_lines`` so all three enforce identical redaction.
    When a stray ``-----END <LABEL>-----`` appears without an active ``BEGIN``,
    retroactively pops preceding PEM-body-like lines from *kept_lines* (and
    clears *pending_debug* so popped lines are never debug-logged).
    """
    plain = strip_ansi_escapes(raw_line).rstrip("\r\n")
    if state.open_secret_quote is not None:
        if not plain:
            return None
        remainder = _filter_multiline_quoted_secret(plain, state=state)
        if remainder is None:
            return None
        plain = remainder
    if not plain:
        state.in_sensitive_header = False
        return None
    if state.pem_label is None:
        header_kept, state.in_sensitive_header = filter_sensitive_header_continuation(
            plain, in_sensitive_header=state.in_sensitive_header
        )
        if header_kept is None:
            return None
        plain = header_kept
        end_match = _PEM_END_RE.search(plain)
        begin_match = _PEM_BEGIN_RE.search(plain)
        if end_match is not None and (
            begin_match is None or end_match.start() < begin_match.start()
        ):
            while kept_lines and looks_like_pem_body_line(kept_lines[-1]):
                kept_lines.pop()
            if pending_debug is not None:
                pending_debug.clear()
            suffix = plain[end_match.end() :].strip()
            kept_suffix, next_pem_label = (
                filter_pem_stderr_line(suffix, pem_label=None) if suffix else (None, None)
            )
            state.pem_label = next_pem_label
            state.in_sensitive_header = (
                next_pem_label is None
                and kept_suffix is not None
                and _SENSITIVE_HEADER_RE.search(kept_suffix) is not None
            )
            if kept_suffix is not None:
                kept_suffix = _filter_multiline_quoted_secret(kept_suffix, state=state)
            return f"{_REDACTED} {kept_suffix}" if kept_suffix else _REDACTED
    else:
        state.in_sensitive_header = False
        if not plain.strip():
            return None
    was_in_pem = state.pem_label is not None
    kept, next_pem_label = filter_pem_stderr_line(plain, pem_label=state.pem_label)
    state.pem_label = next_pem_label
    if kept is None or not kept.strip():
        return None
    if was_in_pem and next_pem_label is None:
        state.in_sensitive_header = _SENSITIVE_HEADER_RE.search(kept) is not None
    kept = _filter_multiline_quoted_secret(kept, state=state)
    if kept is None or not kept.strip():
        return None
    return kept


def sanitize_acp_stderr_lines(
    lines: Iterable[str],
    *,
    max_lines: int = _STDERR_SUMMARY_LINES,
    max_chars: int = DEFAULT_DIAGNOSTIC_MAX_CHARS,
) -> str | None:
    """Redact multiline PEM blocks and folded headers across *lines* before sanitizing."""
    filtered: list[str] = []
    state = AcpStderrFilterState()
    for raw in lines:
        if not isinstance(raw, str):
            continue
        kept = process_acp_stderr_line(raw, kept_lines=filtered, state=state)
        if kept is not None:
            filtered.append(kept)

    sanitized_lines = [
        cleaned
        for line in filtered[-max_lines:]
        if (cleaned := sanitize_acp_diagnostic_text(line, max_chars=max_chars))
    ]
    if not sanitized_lines:
        return None
    joined = " | ".join(sanitized_lines)
    if max_chars > 0 and len(joined) > max_chars:
        return joined[: max_chars - 3].rstrip() + "..." if max_chars > 3 else joined[:max_chars]
    return joined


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
            exit_signal = canonicalize_exit_signal(-returncode)
        else:
            exit_code = returncode

    stderr_summary = (
        sanitize_acp_stderr_lines(recent_stderr, max_chars=max_chars)
        if recent_stderr is not None
        else None
    )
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
        canonical_signal = canonicalize_exit_signal(self.exit_signal)
        if canonical_signal is not None:
            payload["exit_signal"] = canonical_signal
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
    exit_signal = canonicalize_exit_signal(raw.get("exit_signal"))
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
