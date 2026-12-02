"""Unit tests for omnigent.inner.acp_negotiation offer, ack, and continuity guard."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE, RELAY_META_KEY
from omnigent.inner.acp_negotiation import (
    AcpExtensionError,
    SessionExtensionPolicy,
    build_session_extension_policy,
    check_ack,
    initialize_capability_additions,
    require_session_continuity,
)
from omnigent.runtime.harnesses.session_reports import SessionReportJournal


def test_build_policy_accepts_granted_and_rejects_missing_or_unavailable() -> None:
    policy = build_session_extension_policy(
        requested=["com.example/demo@1"],
        allowed=["com.example/demo@1", "com.example/demo@2"],
        observed=False,
        report_features=[EXTENSION_RELAY_FEATURE],
    )
    assert policy.form_elicitation is True
    assert policy.observed is True
    assert len(policy.grants) == 1

    with pytest.raises(AcpExtensionError) as not_perm:
        build_session_extension_policy(
            requested=["com.example/demo@1"],
            allowed=[],
            observed=False,
            report_features=[EXTENSION_RELAY_FEATURE],
        )
    assert not_perm.value.code == "acp_extension_not_permitted"

    with pytest.raises(AcpExtensionError) as no_relay:
        build_session_extension_policy(
            requested=["com.example/demo@1"],
            allowed=["com.example/demo@1"],
            observed=False,
            report_features=["root-observation"],
        )
    assert no_relay.value.code == "acp_extension_relay_unavailable"


def test_initialize_capability_additions_shape() -> None:
    assert initialize_capability_additions(None) == {}
    assert initialize_capability_additions(SessionExtensionPolicy(observed=True)) == {}
    policy = build_session_extension_policy(
        requested=["com.example/demo@1", "com.example/demo@2"],
        allowed=["com.example/demo@1", "com.example/demo@2"],
        observed=True,
        report_features=[EXTENSION_RELAY_FEATURE],
    )
    assert initialize_capability_additions(policy) == {
        "elicitation": {"form": {}},
        "_meta": {
            RELAY_META_KEY: {
                "v": 1,
                "namespaces": {"com.example/demo": [1, 2]},
            }
        },
    }


def test_check_ack_matrix() -> None:
    policy = build_session_extension_policy(
        requested=["com.example/demo@1"],
        allowed=["com.example/demo@1"],
        observed=True,
        report_features=[EXTENSION_RELAY_FEATURE],
    )
    good = {
        "agentCapabilities": {"_meta": {"com.example/demo": {"version": 1, "features": ["alpha"]}}}
    }
    assert check_ack(good, policy) == {
        "com.example/demo": {"offered": [1], "acked": 1, "features": ["alpha"]}
    }

    bad_cases = [
        {},
        {"agentCapabilities": {}},
        {"agentCapabilities": {"_meta": {}}},
        {"agentCapabilities": {"_meta": {"com.example/demo": {"version": 2, "features": []}}}},
        {"agentCapabilities": {"_meta": {"com.example/demo": {"version": True, "features": []}}}},
        {"agentCapabilities": {"_meta": {"com.example/demo": {"version": 1, "features": "bad"}}}},
    ]
    for case in bad_cases:
        with pytest.raises(AcpExtensionError) as exc_info:
            check_ack(case, policy)
        assert exc_info.value.code == "acp_extension_not_acknowledged"


def test_require_session_continuity_keys_on_bound_epochs(tmp_path: Path) -> None:
    journal = SessionReportJournal(
        "conv_test_continuity",
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path,
    )
    policy = build_session_extension_policy(
        requested=["com.example/demo@1"],
        allowed=["com.example/demo@1"],
        observed=True,
        report_features=[EXTENSION_RELAY_FEATURE],
    )
    # 0 epochs (before and after owner claim): allowed.
    assert journal.has_bound_epoch() is False
    require_session_continuity(journal, policy)
    journal.acquire_owner()
    assert journal.has_bound_epoch() is False
    require_session_continuity(journal, policy)

    # Unbound auth-retry epoch: still allowed.
    journal.begin_native_epoch("epoch-auth-retry")
    assert journal.has_bound_epoch() is False
    require_session_continuity(journal, policy)

    # Once an epoch binds a native session id, a subsequent epoch is refused.
    journal.bind_native_session("epoch-auth-retry", "native-1")
    assert journal.has_bound_epoch() is True
    with pytest.raises(AcpExtensionError) as exc_info:
        require_session_continuity(journal, policy)
    assert exc_info.value.code == "acp_extension_session_lost"

    # Non-opted policy is never blocked by continuity guard.
    require_session_continuity(journal, SessionExtensionPolicy(observed=True))
