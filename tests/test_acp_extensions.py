"""Unit tests for omnigent.acp_extensions grammar, filtering, and host-report helpers."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from omnigent.acp_extensions import (
    MAX_PROMPT_ACP_META_BYTES,
    MAX_PROMPT_ACP_META_DEPTH,
    NamespaceGrant,
    build_prompt_meta,
    filter_meta,
    host_allows,
    host_report,
    intersect,
    merge_prompt_meta,
    namespace_of_key,
    parse_acp_extensions,
    parse_host_report,
    relay_enabled_by_env,
    to_grants,
    validate_prompt_acp_meta,
)


@dataclass(frozen=True)
class _FakeAgent:
    slug: str
    acp_extensions: tuple[str, ...] = ()


def test_parse_acp_extensions_valid_and_none() -> None:
    assert parse_acp_extensions(None) == ()
    assert parse_acp_extensions([]) == ()
    assert parse_acp_extensions(["com.example/demo@1", "com.example/demo@2"]) == (
        "com.example/demo@1",
        "com.example/demo@2",
    )


@pytest.mark.parametrize(
    "raw",
    [
        "com.example/demo@1",
        [123],
        ["Com.Example/demo@1"],
        ["example/demo@1"],
        ["com.example@1"],
        ["com.example/demo@0"],
        ["com.example/demo@10000"],
        ["com.example/demo@1", "com.example/demo@1"],
        [f"com.example/ext{i}@1" for i in range(9)],
    ],
)
def test_parse_acp_extensions_rejects_invalid(raw: object) -> None:
    with pytest.raises(ValueError):
        parse_acp_extensions(raw)


def test_to_grants_and_intersect() -> None:
    grants = to_grants(["com.example/a@2", "com.example/a@1", "org.test/b/sub@3"])
    assert grants == (
        NamespaceGrant(namespace="com.example/a", majors=(1, 2)),
        NamespaceGrant(namespace="org.test/b/sub", majors=(3,)),
    )
    assert intersect(
        ["com.example/a@1", "com.example/b@1"],
        ["com.example/b@1", "com.example/c@1"],
    ) == ("com.example/b@1",)


def test_namespace_of_key_and_filter_meta_respect_segment_boundary() -> None:
    namespaces = ("com.example/root", "com.example/root/nested")
    assert namespace_of_key("com.example/root", namespaces) == "com.example/root"
    assert namespace_of_key("com.example/root/state", namespaces) == "com.example/root"
    assert (
        namespace_of_key("com.example/root/nested/item", namespaces) == "com.example/root/nested"
    )
    # CCR-1: sibling prefix without slash boundary must not match.
    assert namespace_of_key("com.example/root2/state", namespaces) is None
    assert namespace_of_key("com.other/root/state", namespaces) is None

    filtered = filter_meta(
        {
            "com.example/root": {"v": 1},
            "com.example/root/actor": {"role": "lead"},
            "com.example/root2/actor": {"role": "spoof"},
            "ai.omnigent/internal": True,
        },
        ("com.example/root",),
    )
    assert filtered == {
        "com.example/root": {"v": 1},
        "com.example/root/actor": {"role": "lead"},
    }
    assert filter_meta({"com.other/x": 1}, ("com.example/root",)) is None
    assert filter_meta(None, ("com.example/root",)) is None


def test_merge_prompt_meta_preserves_reserved_keys() -> None:
    merged = merge_prompt_meta(
        {"ai.omnigent/inputItemId": "item_1"},
        {
            "com.example/demo/hint": {"k": 1},
            "ai.omnigent/inputItemId": "evil",
            "ai.omnigent/other": True,
            "ai.omnigent": "root",
            "other/k": 2,
        },
        ("com.example/demo", "ai.omnigent"),
    )
    assert merged == {
        "ai.omnigent/inputItemId": "item_1",
        "com.example/demo/hint": {"k": 1},
    }


def test_validate_prompt_acp_meta_enforces_8kib_canonical_json() -> None:
    assert validate_prompt_acp_meta(None) is None
    small = {"com.example/demo/control": {"v": 1, "action": "reissue"}}
    assert validate_prompt_acp_meta(small) == small

    overhead = len('{"k":""}')
    exact = {"k": "a" * (MAX_PROMPT_ACP_META_BYTES - overhead)}
    assert validate_prompt_acp_meta(exact) == exact

    too_big = {"k": "a" * (MAX_PROMPT_ACP_META_BYTES - overhead + 1)}
    with pytest.raises(ValueError, match="8192"):
        validate_prompt_acp_meta(too_big)

    # Multi-byte UTF-8 characters are counted in UTF-8 bytes, not code points.
    multibyte_over = {"k": "\u2603" * ((MAX_PROMPT_ACP_META_BYTES // 3) + 1)}
    with pytest.raises(ValueError, match="8192"):
        validate_prompt_acp_meta(multibyte_over)

    with pytest.raises(ValueError, match="JSON object"):
        validate_prompt_acp_meta(["not-a-dict"])
    with pytest.raises(ValueError, match="valid JSON"):
        validate_prompt_acp_meta({"bad": float("nan")})

    # Nesting at the exact depth limit succeeds; deeper nesting fails cleanly.
    at_limit: object = 1
    for _ in range(MAX_PROMPT_ACP_META_DEPTH - 1):
        at_limit = [at_limit]
    assert validate_prompt_acp_meta({"k": at_limit}) == {"k": at_limit}

    with pytest.raises(ValueError, match="nesting depth"):
        validate_prompt_acp_meta({"k": [at_limit]})

    very_deep: object = 1
    for _ in range(260):
        very_deep = [very_deep]
    with pytest.raises(ValueError, match="nesting depth"):
        validate_prompt_acp_meta({"k": very_deep})


def test_build_prompt_meta_reads_only_trailing_user_message() -> None:
    grants = to_grants(["com.example/demo@1"])
    base = {"ai.omnigent/inputItemId": "msg_1"}
    assert build_prompt_meta(base, [], grants) == base
    assert (
        build_prompt_meta(
            base,
            [{"role": "assistant", "content": "hi", "acp_meta": {"com.example/demo/x": 1}}],
            grants,
        )
        == base
    )
    assert build_prompt_meta(
        base,
        [{"role": "user", "content": "", "acp_meta": {"com.example/demo/x": 1}}],
        grants,
    ) == {"ai.omnigent/inputItemId": "msg_1", "com.example/demo/x": 1}


def test_host_report_parse_and_allows() -> None:
    assert host_report([_FakeAgent("plain")]) is None
    report = host_report([_FakeAgent("plain"), _FakeAgent("demo", ("com.example/demo@1",))])
    assert report == {"acp:demo": ["com.example/demo@1"]}

    parsed = parse_host_report(report)
    assert parsed == {"acp:demo": ("com.example/demo@1",)}
    assert parse_host_report("not-a-dict") is None
    assert parse_host_report({"acp:demo": ["bad-entry"]}) is None
    assert parse_host_report({"codex": ["com.example/demo@1"]}) is None

    assert host_allows(report, "acp:demo", ["com.example/demo@1"]) is True
    assert host_allows(report, "acp:demo", ["com.example/demo@2"]) is False
    assert host_allows(report, "acp:other", ["com.example/demo@1"]) is False
    assert host_allows(None, "acp:demo", ["com.example/demo@1"]) is False


def test_relay_enabled_by_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMNIGENT_ACP_EXTENSION_RELAY", raising=False)
    assert relay_enabled_by_env() is True
    monkeypatch.setenv("OMNIGENT_ACP_EXTENSION_RELAY", "0")
    assert relay_enabled_by_env() is False
    monkeypatch.setenv("OMNIGENT_ACP_EXTENSION_RELAY", "1")
    assert relay_enabled_by_env() is True
