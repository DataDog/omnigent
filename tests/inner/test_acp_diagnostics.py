"""Unit tests for sanitized, structured ACP startup/resume exit diagnostics."""

from __future__ import annotations

import signal
from types import SimpleNamespace

import pytest

from omnigent.inner.acp_diagnostics import (
    AcpExitDiagnostics,
    classify_acp_exit_reason,
    sanitize_acp_diagnostic_text,
    sanitize_acp_diagnostics_dict,
    snapshot_acp_process_exit,
)


def test_sanitize_acp_diagnostic_text_scrubs_secrets_and_preserves_context() -> None:
    """Every secret shape is redacted while non-secret diagnostic text stays readable."""
    jwt = (
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyMTIzIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    )
    raw_secrets = [
        "sk-syntheticSecretKey9876543210",
        "dapi0123456789abcdef012345",
        "ghp_0123456789abcdef0123456789",
        "xoxb-111111-222222-secretTokenValue",
        "synthetic-bearer-token-value",
        "synthetic-cookie-val-999",
        "synthetic-query-token-888",
        "synthetic-url-password",
        "synthetic-env-secret-777",
        "MIIEvAIBADANBgkqhkiG9w0BAQEFAASCBKY",
        jwt,
    ]
    noisy = (
        "\x1b[31mError: workspace token expired; please log in\x1b[0m\n"
        "Authorization: Bearer synthetic-bearer-token-value\n"
        f"jwt={jwt}\n"
        "Cookie: __Host-session=synthetic-cookie-val-999; path=/\n"
        "url=https://synthetic-user:synthetic-url-password@auth.example.invalid/cb?token=synthetic-query-token-888&next=/home\n"
        "WORKSPACE_AUTH_TOKEN=synthetic-env-secret-777\n"
        "keys sk-syntheticSecretKey9876543210 dapi0123456789abcdef012345\n"
        "more ghp_0123456789abcdef0123456789 xoxb-111111-222222-secretTokenValue\n"
        "-----BEGIN PRIVATE KEY-----\n"
        "MIIEvAIBADANBgkqhkiG9w0BAQEFAASCBKY\n"
        "-----END PRIVATE KEY-----"
    )

    cleaned = sanitize_acp_diagnostic_text(noisy, max_chars=2000)

    assert "workspace token expired; please log in" in cleaned
    assert "auth.example.invalid/cb" in cleaned
    assert "[REDACTED]" in cleaned
    assert "\x1b[" not in cleaned
    for secret in raw_secrets:
        assert secret not in cleaned, f"secret leaked into sanitized diagnostics: {secret}"


def test_snapshot_acp_process_exit_captures_exit_code_signal_and_sanitized_stderr() -> None:
    proc_code = SimpleNamespace(returncode=2)
    exit_code, exit_sig, stderr = snapshot_acp_process_exit(
        proc_code,
        ["Authorization: Bearer topsecretvalue123", "Session expired: please log in"],
    )
    assert exit_code == 2
    assert exit_sig is None
    assert stderr is not None
    assert "Session expired: please log in" in stderr
    assert "topsecretvalue123" not in stderr

    proc_sig = SimpleNamespace(returncode=-int(signal.SIGKILL))
    sig_code, sig_name, sig_stderr = snapshot_acp_process_exit(proc_sig, [])
    assert sig_code is None
    assert sig_name == "SIGKILL"
    assert sig_stderr is None


@pytest.mark.parametrize(
    ("phase", "exc", "stderr", "exit_signal", "expected"),
    [
        (
            "pre_initialize",
            EOFError("eof"),
            "Token expired; please log in again",
            None,
            "auth_expired",
        ),
        (
            "pre_initialize",
            EOFError("eof"),
            "HTTP 401 Unauthorized (invalid_grant)",
            None,
            "auth_expired",
        ),
        ("pre_initialize", TimeoutError("timed out"), None, None, "timeout"),
        ("pre_initialize", EOFError("eof"), "terminated", "SIGKILL", "runner_lost"),
        ("pre_initialize", EOFError("eof"), "missing config file", None, "startup_failed"),
        ("report_channel", None, None, None, "runner_lost"),
        ("session_resume", EOFError("eof"), None, None, "runner_lost"),
    ],
)
def test_classify_acp_exit_reason_matrix(
    phase: str,
    exc: BaseException | None,
    stderr: str | None,
    exit_signal: str | None,
    expected: str,
) -> None:
    actual = classify_acp_exit_reason(
        phase=phase,  # type: ignore[arg-type]
        exc=exc,
        stderr_summary=stderr,
        exit_signal=exit_signal,
    )
    assert actual == expected


def test_sanitize_acp_diagnostics_dict_drops_unknown_fields_and_redacts() -> None:
    cleaned = sanitize_acp_diagnostics_dict(
        {
            "phase": "pre_initialize",
            "reason_category": "auth_expired",
            "exit_code": 1,
            "attempts": 1,
            "stderr_summary": "Cookie: sid=leakedCookie123\nToken expired",
            "raw_env": {"SECRET_KEY": "must-not-survive"},
        }
    )
    assert cleaned is not None
    assert "raw_env" not in cleaned
    assert "leakedCookie123" not in str(cleaned)
    assert cleaned["phase"] == "pre_initialize"
    assert cleaned["reason_category"] == "auth_expired"
    assert cleaned["exit_code"] == 1
    assert cleaned["attempts"] == 1
    d = AcpExitDiagnostics(
        phase="pre_initialize", reason_category="startup_failed", exit_code=1
    ).to_dict()
    assert d == {"phase": "pre_initialize", "reason_category": "startup_failed", "exit_code": 1}


def test_exit_signal_only_accepts_canonical_signals() -> None:
    """Arbitrary strings in exit_signal are discarded; valid names/numbers canonicalize."""
    rejected = sanitize_acp_diagnostics_dict(
        {
            "phase": "pre_initialize",
            "reason_category": "runner_lost",
            "exit_signal": "Bearer leaked-secret-value",
        }
    )
    assert rejected is not None
    assert "exit_signal" not in rejected

    direct_rejected = AcpExitDiagnostics(
        phase="pre_initialize",
        reason_category="runner_lost",
        exit_signal="arbitrary OOM text",
    ).to_dict()
    assert "exit_signal" not in direct_rejected

    canonical = sanitize_acp_diagnostics_dict(
        {
            "phase": "pre_initialize",
            "reason_category": "runner_lost",
            "exit_signal": "sigterm",
        }
    )
    assert canonical is not None and canonical["exit_signal"] == "SIGTERM"

    numeric = sanitize_acp_diagnostics_dict(
        {
            "phase": "pre_initialize",
            "reason_category": "runner_lost",
            "exit_signal": int(signal.SIGKILL),
        }
    )
    assert numeric is not None and numeric["exit_signal"] == "SIGKILL"

    # Non-ASCII digits and overlong digit strings must safely return None, never raise.
    for malformed in ("²", "9" * 5000, "0", "999"):
        parsed = sanitize_acp_diagnostics_dict(
            {
                "phase": "pre_initialize",
                "reason_category": "runner_lost",
                "exit_signal": malformed,
            }
        )
        assert parsed is not None
        assert "exit_signal" not in parsed


@pytest.mark.asyncio
async def test_multiline_pem_redacted_even_when_begin_scrolls_past_ring_buffer() -> None:
    """Multiline PEM bodies never leak into stderr ring, startup message, or diagnostics."""
    import asyncio

    from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor

    pem_body_secret = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQSecretBodyLine"
    pem_body_tail = "ZZZTrailingPemSecretChunk0123456789ABCDEFGH1234567890abcdefghijk"
    stderr_lines = [
        "-----BEGIN PRIVATE KEY-----",
        pem_body_secret,
        *[f"AAAAABBBBBCCCCCDDDDD{idx:02d}EEEEFFFFGGGGHHHH" for idx in range(14)],
        pem_body_tail,
        "-----END PRIVATE KEY-----",
        "auth handshake failed: token expired",
    ]

    # 1. Direct stderr_lines sanitization (even if BEGIN already dropped).
    _, _, summary_full = snapshot_acp_process_exit(SimpleNamespace(returncode=1), stderr_lines)
    assert summary_full is not None
    assert pem_body_secret not in summary_full
    assert pem_body_tail not in summary_full
    assert "token expired" in summary_full

    _, _, summary_orphan_end = snapshot_acp_process_exit(
        SimpleNamespace(returncode=1),
        [pem_body_tail, "-----END PRIVATE KEY-----", "token expired"],
    )
    assert summary_orphan_end is not None
    assert pem_body_tail not in summary_orphan_end
    assert "token expired" in summary_orphan_end

    # 2. Live AcpExecutor._read_stderr ring buffer + _startup_error_message.
    reader = asyncio.StreamReader()
    for line in stderr_lines:
        reader.feed_data((line + "\n").encode("utf-8"))
    reader.feed_eof()

    executor = AcpExecutor(AcpAgentConfig(name="demo", command="echo"))
    executor._proc = SimpleNamespace(stderr=reader, returncode=1)  # type: ignore[assignment]
    await executor._read_stderr()

    buffered = "\n".join(executor._recent_stderr)
    assert pem_body_secret not in buffered
    assert pem_body_tail not in buffered
    assert "token expired" in buffered

    startup_msg = executor._startup_error_message(EOFError("eof"))
    assert pem_body_secret not in startup_msg
    assert pem_body_tail not in startup_msg
    assert "token expired" in startup_msg


@pytest.mark.asyncio
async def test_unterminated_and_ansi_decorated_pem_blocks_are_redacted() -> None:
    """Unterminated PEM blocks and ANSI-colored PEM markers never leak key material."""
    import asyncio

    from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor

    body_1 = "MIIEvAIBADANBgkqhkiG9w0BAQEFAASCBKYUnterminatedSecretLine1"
    body_2 = "ZZZUnterminatedPemSecretChunk0123456789ABCDEFGH1234567890"
    unterminated = (
        f"prefix context: auth failed\n-----BEGIN PRIVATE KEY-----\n{body_1}\n{body_2}\n"
    )
    cleaned = sanitize_acp_diagnostic_text(unterminated, max_chars=2000)
    assert "prefix context: auth failed" in cleaned
    assert body_1 not in cleaned
    assert body_2 not in cleaned
    assert "[REDACTED]" in cleaned

    # ANSI-colored PEM markers must still engage PEM block state tracking.
    ansi_lines = [
        "\x1b[31m-----BEGIN PRIVATE KEY-----\x1b[0m",
        body_1,
        body_2,
        "\x1b[31m-----END PRIVATE KEY-----\x1b[0m",
        "\x1b[33mSession expired: please log in\x1b[0m",
    ]
    _, _, summary = snapshot_acp_process_exit(SimpleNamespace(returncode=1), ansi_lines)
    assert summary is not None
    assert body_1 not in summary
    assert body_2 not in summary
    assert "Session expired: please log in" in summary

    reader = asyncio.StreamReader()
    for line in ansi_lines:
        reader.feed_data((line + "\n").encode("utf-8"))
    reader.feed_eof()
    executor = AcpExecutor(AcpAgentConfig(name="demo", command="echo"))
    executor._proc = SimpleNamespace(stderr=reader, returncode=1)  # type: ignore[assignment]
    await executor._read_stderr()
    buffered = "\n".join(executor._recent_stderr)
    assert body_1 not in buffered
    assert body_2 not in buffered
    assert "Session expired: please log in" in buffered


@pytest.mark.asyncio
async def test_mismatched_pem_footer_same_line_begin_and_basic_auth_redaction() -> None:
    """Mismatched PEM footers, same-line END+BEGIN, and Basic auth never leak."""
    import asyncio

    from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor

    key_body = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKMismatchedFooterSecretBody"
    second_body = "ZZZSecondPemBlockSecretLine0123456789ABCDEFGH1234567890"
    basic_secret = "c3ludGhldGljLXVzZXI6c3ludGhldGljLXBhc3M="
    proxy_basic_secret = "cHJveHktdXNlcjpwcm94eS1wYXNz"
    stderr_lines = [
        "-----BEGIN PRIVATE KEY-----",
        "-----END CERTIFICATE-----",
        key_body,
        "-----END PRIVATE KEY----- -----BEGIN RSA PRIVATE KEY-----",
        second_body,
        "-----END RSA PRIVATE KEY-----",
        f"Authorization: Basic {basic_secret}",
        f"proxy-authorization: basic {proxy_basic_secret}",
        "auth handshake failed: please log in",
    ]

    # 1. Single-string sanitize_acp_diagnostic_text boundary.
    single = sanitize_acp_diagnostic_text("\n".join(stderr_lines), max_chars=2000)
    for secret in (key_body, second_body, basic_secret, proxy_basic_secret):
        assert secret not in single
    assert "auth handshake failed: please log in" in single

    # 2. Live AcpExecutor._read_stderr -> _startup_error_message + snapshot boundary.
    reader = asyncio.StreamReader()
    for line in stderr_lines:
        reader.feed_data((line + "\n").encode("utf-8"))
    reader.feed_eof()
    executor = AcpExecutor(AcpAgentConfig(name="demo", command="echo"))
    executor._proc = SimpleNamespace(stderr=reader, returncode=1)  # type: ignore[assignment]
    await executor._read_stderr()

    startup_msg = executor._startup_error_message(EOFError("eof"))
    _, _, summary = snapshot_acp_process_exit(executor._proc, executor._recent_stderr)
    assert summary is not None
    for rendered in (startup_msg, summary):
        for secret in (key_body, second_body, basic_secret, proxy_basic_secret):
            assert secret not in rendered
        assert "auth handshake failed: please log in" in rendered


@pytest.mark.asyncio
async def test_quoted_basic_headers_and_long_url_redacted_before_clip_and_debug_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Quoted Basic headers and long URLs redact completely before clipping or debug logging."""
    import asyncio
    import logging

    from omnigent.inner.acp_executor import _STDERR_LINE_LIMIT, AcpAgentConfig, AcpExecutor

    quoted_secret_1 = "cXVvdGVkLXVzZXI6cXVvdGVkLXBhc3M="
    quoted_secret_2 = "ZG91YmxlLXF1b3RlZC1zZWNyZXQ="
    quoted_proxy_secret = "cHJveHktcXVvdGVkLXNlY3JldA=="
    quoted_cookie_secret = "sid=syntheticCookieSecretValue12345"
    quoted_set_cookie_secret = "session=syntheticSetCookieSecretValue67890; HttpOnly"
    single_quoted_cookie_secret = "sid=syntheticSingleQuotedCookie98765"
    raw_cookie_pipe_marker = "syntheticRawCookiePipeMarker111"
    raw_set_cookie_pipe_marker = "syntheticRawSetCookiePipeMarker222"
    folded_cookie_marker = "SYNTHETIC_FOLDED_COOKIE_MARKER"
    folded_ws_cookie_marker = "SYNTHETIC_CRLF_WS_FOLDED_MARKER"
    folded_auth_marker = "SYNTHETIC_FOLDED_AUTH_MARKER"
    digest_response_secret = "digest-val"
    quoted_folded_digest_secret = "quoted-digest-val"
    aws_sig_secret = "syntheticAws4SignatureValue88888"
    long_password = "longUrlPassword_" + ("x" * (_STDERR_LINE_LIMIT + 40))
    long_url_line = f"redirect https://synthetic-user:{long_password}@auth.example.invalid/login"
    stderr_lines = [
        f"headers={{'Authorization': Basic {quoted_secret_1}}}",
        f'headers={{"Authorization": "Basic {quoted_secret_2}"}}',
        f"headers={{'Proxy-Authorization': 'Basic {quoted_proxy_secret}'}}",
        f'Authorization: Digest username="alice", realm="api", '
        f'response="{digest_response_secret}"',
        f"Authorization: AWS4-HMAC-SHA256 Credential=demo/20260101, Signature={aws_sig_secret}",
        f'headers={{"Cookie": "{quoted_cookie_secret}", '
        f'"Set-Cookie": "{quoted_set_cookie_secret}"}}',
        f"headers={{'Cookie': '{single_quoted_cookie_secret}'}}",
        f'Cookie: sid="prefix|{raw_cookie_pipe_marker}"',
        f"Set-Cookie: sid=prefix|{raw_set_cookie_pipe_marker}",
        "Cookie: sid=wrapped-prefix;",
        f"\tprivate={folded_cookie_marker}",
        "Cookie: sid=crlf-prefix;\r",
        "   \r",
        f"\tprivate={folded_ws_cookie_marker}\r",
        "Authorization: Bearer wrapped-prefix",
        f"  {folded_auth_marker}",
        '"Authorization": "Digest username="alice",\r',
        "   \r",
        f'\tresponse="{quoted_folded_digest_secret}"\r',
        "auth expired: please log in",
        long_url_line,
    ]

    reader = asyncio.StreamReader()
    for line in stderr_lines:
        reader.feed_data((line + "\n").encode("utf-8"))
    reader.feed_eof()

    executor = AcpExecutor(AcpAgentConfig(name="demo", command="echo"))
    executor._proc = SimpleNamespace(stderr=reader, returncode=1)  # type: ignore[assignment]
    with caplog.at_level(logging.DEBUG, logger="omnigent.inner.acp_executor"):
        await executor._read_stderr()

    buffered = "\n".join(executor._recent_stderr)
    debug_logged = "\n".join(rec.getMessage() for rec in caplog.records)
    startup_msg = executor._startup_error_message(EOFError("eof"))
    _, _, summary = snapshot_acp_process_exit(executor._proc, executor._recent_stderr)
    assert summary is not None
    for rendered in (buffered, debug_logged, startup_msg, summary):
        for secret in (
            quoted_secret_1,
            quoted_secret_2,
            quoted_proxy_secret,
            quoted_cookie_secret,
            quoted_set_cookie_secret,
            single_quoted_cookie_secret,
            raw_cookie_pipe_marker,
            raw_set_cookie_pipe_marker,
            folded_cookie_marker,
            folded_ws_cookie_marker,
            folded_auth_marker,
            digest_response_secret,
            quoted_folded_digest_secret,
            aws_sig_secret,
            "longUrlPassword_",
        ):
            assert secret not in rendered
        assert "[REDACTED]" in rendered
        assert "auth expired: please log in" in rendered

    # Multiline string redactor must scrub CRLF whitespace-only folds and any auth scheme.
    folded_blob = (
        f"Cookie: sid=wrapped-prefix;\r\n   \r\n\tprivate={folded_ws_cookie_marker}\r\n"
        f'Authorization: Digest username="alice", response="{digest_response_secret}"\r\n'
        f"  {folded_auth_marker}\r\n"
        "auth expired: please log in"
    )
    cleaned_folded = sanitize_acp_diagnostic_text(folded_blob, max_chars=2000)
    assert folded_ws_cookie_marker not in cleaned_folded
    assert digest_response_secret not in cleaned_folded
    assert folded_auth_marker not in cleaned_folded
    assert "auth expired: please log in" in cleaned_folded

    quoted_folded_blob = (
        '"Authorization": "Digest username="alice",\r\n'
        "   \r\n"
        f'\tresponse="{quoted_folded_digest_secret}"\r\n'
        "auth expired: please log in"
    )
    cleaned_quoted_folded = sanitize_acp_diagnostic_text(quoted_folded_blob, max_chars=2000)
    assert quoted_folded_digest_secret not in cleaned_quoted_folded
    assert "auth expired: please log in" in cleaned_quoted_folded


@pytest.mark.asyncio
async def test_stray_pem_end_strips_preceding_body_lines_without_begin(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A stray PEM END marker strips short base64 body lines across all paths and debug logs."""
    import asyncio
    import logging

    from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor

    # Short base64 markers that survive generic opaque-token redaction on their own.
    stray_body_1 = "MIIEvAIBADANBg=="
    stray_body_2 = "YWJjZGVmZ2hpam=="
    lines = [
        "context before key",
        stray_body_1,
        stray_body_2,
        "-----END PRIVATE KEY-----",
        "auth failed: token expired",
    ]

    # 1. Line-sequence snapshot_acp_process_exit path.
    _, _, summary = snapshot_acp_process_exit(SimpleNamespace(returncode=1), lines)
    assert summary is not None
    assert stray_body_1 not in summary
    assert stray_body_2 not in summary
    assert "context before key" in summary
    assert "auth failed: token expired" in summary

    # 2. Multiline sanitize_acp_diagnostic_text path.
    cleaned_text = sanitize_acp_diagnostic_text("\n".join(lines), max_chars=2000)
    assert stray_body_1 not in cleaned_text
    assert stray_body_2 not in cleaned_text
    assert "context before key" in cleaned_text
    assert "auth failed: token expired" in cleaned_text

    # 3. Live AcpExecutor._read_stderr -> buffer, debug logs, startup error, exit summary.
    reader = asyncio.StreamReader()
    for line in lines:
        reader.feed_data((line + "\n").encode("utf-8"))
    reader.feed_eof()
    executor = AcpExecutor(AcpAgentConfig(name="demo", command="echo"))
    executor._proc = SimpleNamespace(stderr=reader, returncode=1)  # type: ignore[assignment]
    with caplog.at_level(logging.DEBUG, logger="omnigent.inner.acp_executor"):
        await executor._read_stderr()

    buffered = "\n".join(executor._recent_stderr)
    debug_logged = "\n".join(rec.getMessage() for rec in caplog.records)
    startup_msg = executor._startup_error_message(EOFError("eof"))
    _, _, live_summary = snapshot_acp_process_exit(executor._proc, executor._recent_stderr)
    assert live_summary is not None
    for rendered in (buffered, debug_logged, startup_msg, live_summary):
        assert stray_body_1 not in rendered
        assert stray_body_2 not in rendered
        assert "context before key" in rendered
        assert "auth failed: token expired" in rendered


@pytest.mark.asyncio
async def test_pem_end_suffix_sensitive_header_and_multiline_quoted_secret(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """PEM END suffixes arm header folds and multiline quoted secrets redact everywhere."""
    import asyncio
    import logging

    from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor

    pem_body = "MIIEvAIBADANBg=="
    digest_marker = "digest-val"
    stray_digest_marker = "stray-digest-val"
    short_env_marker = "myval"
    lines = [
        "-----BEGIN PRIVATE KEY-----",
        pem_body,
        "-----END PRIVATE KEY----- Authorization: Digest",
        f'\tresponse="{digest_marker}"',
        "-----END CERTIFICATE----- Authorization: Digest",
        f'  response="{stray_digest_marker}"',
        'ACCESS_TOKEN="',
        short_env_marker,
        '"',
        "auth failed: please log in",
    ]

    # 1. Multiline sanitize_acp_diagnostic_text path.
    cleaned_text = sanitize_acp_diagnostic_text("\n".join(lines), max_chars=2000)
    # 2. Line-sequence snapshot_acp_process_exit path.
    _, _, snapshot_summary = snapshot_acp_process_exit(SimpleNamespace(returncode=1), lines)
    assert snapshot_summary is not None

    # 3. Live AcpExecutor._read_stderr path (buffer, debug logs, startup error, exit summary).
    reader = asyncio.StreamReader()
    for line in lines:
        reader.feed_data((line + "\n").encode("utf-8"))
    reader.feed_eof()
    executor = AcpExecutor(AcpAgentConfig(name="demo", command="echo"))
    executor._proc = SimpleNamespace(stderr=reader, returncode=1)  # type: ignore[assignment]
    with caplog.at_level(logging.DEBUG, logger="omnigent.inner.acp_executor"):
        await executor._read_stderr()

    buffered = "\n".join(executor._recent_stderr)
    debug_logged = "\n".join(rec.getMessage() for rec in caplog.records)
    startup_msg = executor._startup_error_message(EOFError("eof"))
    _, _, live_summary = snapshot_acp_process_exit(executor._proc, executor._recent_stderr)
    assert live_summary is not None

    for rendered in (
        cleaned_text,
        snapshot_summary,
        buffered,
        debug_logged,
        startup_msg,
        live_summary,
    ):
        for secret in (pem_body, digest_marker, stray_digest_marker, short_env_marker):
            assert secret not in rendered
        assert "auth failed: please log in" in rendered
