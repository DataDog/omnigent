"""Fork-only golden test for the Vitrine ACP extension namespace contract."""

from __future__ import annotations

from omnigent.acp_extensions import (
    EXTENSION_RELAY_FEATURE,
    RELAY_META_KEY,
    filter_meta,
    parse_acp_extensions,
)
from omnigent.inner.acp_negotiation import (
    build_session_extension_policy,
    check_ack,
    initialize_capability_additions,
)

_VITRINE_ENTRY = "com.datadog.vitrine/session@1"
_VITRINE_NS = "com.datadog.vitrine/session"


def test_vitrine_namespace_golden_offer_ack_and_boundary_filter() -> None:
    assert parse_acp_extensions([_VITRINE_ENTRY]) == (_VITRINE_ENTRY,)
    policy = build_session_extension_policy(
        requested=[_VITRINE_ENTRY],
        allowed=[_VITRINE_ENTRY],
        observed=True,
        report_features=[EXTENSION_RELAY_FEATURE],
    )
    assert initialize_capability_additions(policy) == {
        "elicitation": {"form": {}},
        "_meta": {
            RELAY_META_KEY: {
                "v": 1,
                "namespaces": {_VITRINE_NS: [1]},
            }
        },
    }
    neg = check_ack(
        {"agentCapabilities": {"_meta": {_VITRINE_NS: {"version": 1, "features": ["plan"]}}}},
        policy,
    )
    assert neg == {_VITRINE_NS: {"offered": [1], "acked": 1, "features": ["plan"]}}

    # CCR-1 boundary: sibling prefix must not leak.
    filtered = filter_meta(
        {
            f"{_VITRINE_NS}/state": {"k": 1},
            f"{_VITRINE_NS}2/spoof": {"k": 2},
        },
        [_VITRINE_NS],
    )
    assert filtered == {f"{_VITRINE_NS}/state": {"k": 1}}
