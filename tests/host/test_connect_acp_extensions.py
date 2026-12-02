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


def test_readiness_refresh_encodes_withdrawal_when_final_grant_removed() -> None:
    from omnigent.acp_extensions import encode_host_readiness_ext_field

    published = {"acp:demo": ["com.example/demo@1"]}
    # Final grant removed (current is None, published was non-empty) -> explicit {}.
    assert encode_host_readiness_ext_field(None, published) == {}
    # Steady-state no grants (None -> None) -> None (omitted on wire).
    assert encode_host_readiness_ext_field(None, None) is None
    # Non-empty grants updated -> emit current grants.
    updated = {"acp:demo": ["com.example/demo@2"]}
    assert encode_host_readiness_ext_field(updated, published) == updated
