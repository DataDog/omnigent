"""Unit tests for allowlisted structured ACP exit diagnostics."""

from __future__ import annotations

import signal
from types import SimpleNamespace

import pytest

from omnigent.inner.acp_diagnostics import (
    AcpExitDiagnostics,
    canonicalize_exit_signal,
    classify_acp_exit_reason,
    format_acp_exit_summary,
    sanitize_acp_diagnostics_dict,
    snapshot_acp_process_exit,
)

_ALLOWED_KEYS = frozenset({"phase", "reason_category", "exit_code", "exit_signal", "attempts"})


@pytest.mark.parametrize(
    ("phase", "exc", "stderr_lines", "exit_code", "exit_signal", "expected"),
    [
        (
            "pre_initialize",
            EOFError("agent closed stdout"),
            ["\x1b[31mWorkspace token expired; please log in\x1b[0m"],
            1,
            None,
            "auth_expired",
        ),
        (
            "pre_initialize",
            EOFError("eof"),
            ["HTTP 401 Unauthorized: invalid_grant"],
            1,
            None,
            "auth_expired",
        ),
        (
            "pre_initialize",
            EOFError("eof"),
            [
                "Authorization: Bearer synthetic-bearer-token-value",
                "Cookie: session=synthetic-cookie-secret",
                "-----BEGIN PRIVATE KEY-----",
                "MIIEvAIBADANBg==",
                "-----END PRIVATE KEY-----",
                "SSO login expired",
            ],
            1,
            None,
            "auth_expired",
        ),
        (
            "pre_initialize",
            TimeoutError("initialize timed out"),
            None,
            None,
            None,
            "timeout",
        ),
        (
            "pre_initialize",
            EOFError("eof"),
            ["terminated"],
            None,
            "SIGTERM",
            "runner_lost",
        ),
        (
            "pre_initialize",
            EOFError("eof"),
            ["missing config file"],
            1,
            None,
            "startup_failed",
        ),
        (
            "report_channel",
            RuntimeError("channel closed"),
            None,
            None,
            None,
            "runner_lost",
        ),
        (
            "session_resume",
            EOFError("eof"),
            None,
            None,
            None,
            "runner_lost",
        ),
    ],
)
def test_classify_acp_exit_reason_matrix(
    phase: str,
    exc: BaseException | None,
    stderr_lines: list[str] | None,
    exit_code: int | None,
    exit_signal: str | None,
    expected: str,
) -> None:
    """Exit classification handles ANSI-colored auth expiry, timeouts, signals, and crashes."""
    actual = classify_acp_exit_reason(
        phase=phase,  # type: ignore[arg-type]
        exc=exc,
        stderr_lines=stderr_lines,
        exit_code=exit_code,
        exit_signal=exit_signal,
    )
    assert actual == expected


def test_diagnostics_emits_only_allowlisted_structured_fields() -> None:
    """AcpExitDiagnostics and sanitize_acp_diagnostics_dict drop raw stderr and unknown keys."""
    secrets = [
        "synthetic-bearer-token-value",
        "synthetic-cookie-secret",
        "MIIEvAIBADANBg==",
        "ACCESS_TOKEN=myval",
        "digest-val",
    ]
    raw = {
        "phase": "pre_initialize",
        "reason_category": "auth_expired",
        "exit_code": 1,
        "attempts": 2,
        "stderr_summary": " ".join(secrets),
        "raw_stderr": secrets,
        "extra_secret": "sk-syntheticSecretKey9876543210",
    }

    sanitized = sanitize_acp_diagnostics_dict(raw)
    assert sanitized == {
        "phase": "pre_initialize",
        "reason_category": "auth_expired",
        "exit_code": 1,
        "attempts": 2,
    }
    assert set(sanitized) <= _ALLOWED_KEYS
    assert "stderr_summary" not in sanitized
    for secret in secrets:
        assert secret not in str(sanitized)

    summary = format_acp_exit_summary(sanitized)
    assert summary == "phase=pre_initialize, reason=auth_expired, exit_code=1, attempts=2"

    assert sanitize_acp_diagnostics_dict("not-a-mapping") is None
    fallback = sanitize_acp_diagnostics_dict(
        {"phase": "bogus", "reason_category": "bogus", "exit_code": True, "attempts": 0}
    )
    assert fallback == {"phase": "unknown", "reason_category": "unknown"}


def test_exit_signal_only_accepts_canonical_signals() -> None:
    """exit_signal rejects arbitrary strings and oversized numbers to prevent injection/DoS."""
    assert canonicalize_exit_signal("sigterm") == "SIGTERM"
    assert canonicalize_exit_signal(int(signal.SIGKILL)) == "SIGKILL"
    assert canonicalize_exit_signal(str(int(signal.SIGKILL))) == "SIGKILL"
    assert canonicalize_exit_signal("SIG_BEARER_SECRET_VALUE") is None
    assert canonicalize_exit_signal("SIG12345") is None
    assert canonicalize_exit_signal("9" * 10_000) is None
    assert canonicalize_exit_signal("١٥") is None
    assert canonicalize_exit_signal(True) is None
    assert canonicalize_exit_signal(0) is None

    sanitized = sanitize_acp_diagnostics_dict(
        {
            "phase": "pre_initialize",
            "reason_category": "runner_lost",
            "exit_signal": "Bearer sk-syntheticSecretSignal123456",
        }
    )
    assert sanitized == {"phase": "pre_initialize", "reason_category": "runner_lost"}


def test_snapshot_acp_process_exit_captures_code_signal_and_raw_lines_for_classification() -> None:
    """snapshot_acp_process_exit returns code/signal plus in-memory lines for classification."""
    proc_code = SimpleNamespace(returncode=2)
    code, sig, lines = snapshot_acp_process_exit(
        proc_code, ["Authorization: Bearer syntheticToken12345", "token expired; please log in"]
    )
    assert code == 2
    assert sig is None
    reason = classify_acp_exit_reason(
        phase="pre_initialize", stderr_lines=lines, exit_code=code, exit_signal=sig
    )
    assert reason == "auth_expired"
    diag = AcpExitDiagnostics(
        phase="pre_initialize", reason_category=reason, exit_code=code, exit_signal=sig, attempts=1
    ).to_dict()
    assert diag == {
        "phase": "pre_initialize",
        "reason_category": "auth_expired",
        "exit_code": 2,
        "attempts": 1,
    }
    assert "syntheticToken12345" not in str(diag)
    assert "stderr_summary" not in diag

    proc_sig = SimpleNamespace(returncode=-int(signal.SIGKILL))
    code2, sig2, lines2 = snapshot_acp_process_exit(proc_sig, [])
    assert code2 is None
    assert sig2 == "SIGKILL"
    assert lines2 == ()
