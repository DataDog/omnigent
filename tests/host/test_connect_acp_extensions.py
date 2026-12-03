"""Tests for host-side probing of ACP extension grants (item 2b)."""

from __future__ import annotations

import pytest

from omnigent.host.connect import HostProcess
from omnigent.host.identity import HostIdentity
from omnigent.onboarding.acp_auth import AcpAgentEntry


def _make_process() -> HostProcess:
    identity = HostIdentity(host_id="host_test_1", name="test-host")
    return HostProcess(
        identity=identity, server_url="http://127.0.0.1:8000", interactive_shells=[]
    )


def test_probe_acp_extensions_granted_ungranted_and_malformed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc = _make_process()
    monkeypatch.setattr(
        "omnigent.onboarding.acp_auth.acp_agents",
        lambda: [
            AcpAgentEntry(name="Plain", slug="plain", command="plain acp"),
            AcpAgentEntry(
                name="Demo",
                slug="demo",
                command="demo acp",
                acp_extensions=("com.example/demo@1",),
            ),
        ],
    )
    assert proc._probe_acp_extensions() == {"acp:demo": ["com.example/demo@1"]}

    monkeypatch.setattr(
        "omnigent.onboarding.acp_auth.acp_agents",
        lambda: [AcpAgentEntry(name="Plain", slug="plain", command="plain acp")],
    )
    assert proc._probe_acp_extensions() is None

    def _raise_bad_config() -> list[AcpAgentEntry]:
        raise ValueError("malformed config")

    monkeypatch.setattr("omnigent.onboarding.acp_auth.acp_agents", _raise_bad_config)
    assert proc._probe_acp_extensions() is None


@pytest.mark.asyncio
async def test_readiness_loop_emits_empty_grant_map_when_final_grant_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drive the real _harness_readiness_loop across a 60s full refresh after grant removal."""
    import asyncio
    import json

    import omnigent.host.connect as host_connect
    from omnigent.host.frames import HostHarnessReadinessFrame, decode_host_frame

    class _RecordingWS:
        def __init__(self) -> None:
            self.sent: list[str] = []
            self.first_send = asyncio.Event()

        async def send(self, text: str) -> None:
            self.sent.append(text)
            self.first_send.set()

    # Advance a fake monotonic clock past the 60s full-refresh interval deterministically.
    loop = asyncio.get_running_loop()
    start_time = 1000.0
    fake_now = [start_time]
    real_sleep = asyncio.sleep
    two_full_refreshes_done = asyncio.Event()
    send_times: list[float] = []

    monkeypatch.setattr(loop, "time", lambda: fake_now[0])

    async def _fast_sleep(delay: float) -> None:
        fake_now[0] += max(delay, 0.0)
        if (
            fake_now[0]
            >= start_time + 2 * host_connect.HARNESS_READINESS_FULL_REFRESH_INTERVAL_S + 5.0
        ):
            two_full_refreshes_done.set()
        await real_sleep(0)

    monkeypatch.setattr(host_connect.asyncio, "sleep", _fast_sleep)
    monkeypatch.setattr(host_connect, "configured_harness_map", lambda: {"codex": True})
    monkeypatch.setattr(host_connect, "gateway_inference_map", lambda: {"codex": True})
    monkeypatch.setattr(host_connect, "_unavailable_harness_became_ready", lambda _c: False)
    # Final ACP extension grant has been removed from host config.
    monkeypatch.setattr(
        "omnigent.onboarding.acp_auth.acp_agents",
        lambda: [AcpAgentEntry(name="Plain", slug="plain", command="plain acp")],
    )

    host = _make_process()
    host._configured_harnesses = {"codex": True}
    host._harness_accounts = {}
    host._gateway_inference = {"codex": True}
    host._acp_extensions = {"acp:demo": ["com.example/demo@1"]}
    ws = _RecordingWS()
    orig_send = ws.send

    async def _timed_send(text: str) -> None:
        send_times.append(fake_now[0] - start_time)
        await orig_send(text)

    ws.send = _timed_send  # type: ignore[method-assign]

    task = asyncio.create_task(host._harness_readiness_loop(ws))  # type: ignore[arg-type]
    try:
        await two_full_refreshes_done.wait()
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    # Withdrawal was emitted only when the 60s full refresh fired (not on 5s quick ticks).
    assert send_times == [host_connect.HARNESS_READINESS_FULL_REFRESH_INTERVAL_S]

    # Exactly one withdrawal frame emitted with explicit acp_extensions: {}, no extra frame after.
    assert len(ws.sent) == 1
    raw_payload = json.loads(ws.sent[0])
    assert raw_payload["acp_extensions"] == {}
    frame = decode_host_frame(ws.sent[0])
    assert isinstance(frame, HostHarnessReadinessFrame)
    assert frame.acp_extensions == {}
