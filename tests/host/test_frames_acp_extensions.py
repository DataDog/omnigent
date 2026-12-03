"""Tests for host frame encoding/decoding of acp_extensions (item 2a)."""

from __future__ import annotations

import json

from omnigent.host.frames import (
    HostHarnessReadinessFrame,
    HostHelloFrame,
    decode_host_frame,
    encode_host_frame,
)


def test_hello_and_readiness_omit_acp_extensions_when_none() -> None:
    hello = HostHelloFrame(version="1.0", frame_protocol_version=1, name="host-a")
    raw_hello = encode_host_frame(hello)
    assert "acp_extensions" not in json.loads(raw_hello)
    decoded_hello = decode_host_frame(raw_hello)
    assert isinstance(decoded_hello, HostHelloFrame)
    assert decoded_hello.acp_extensions is None

    ready = HostHarnessReadinessFrame(configured_harnesses={"acp:demo": True})
    raw_ready = encode_host_frame(ready)
    assert "acp_extensions" not in json.loads(raw_ready)
    decoded_ready = decode_host_frame(raw_ready)
    assert isinstance(decoded_ready, HostHarnessReadinessFrame)
    assert decoded_ready.acp_extensions is None


def test_hello_and_readiness_round_trip_acp_extensions() -> None:
    grants = {"acp:demo": ["com.example/demo@1"]}
    hello = HostHelloFrame(
        version="1.0", frame_protocol_version=1, name="host-a", acp_extensions=grants
    )
    payload = json.loads(encode_host_frame(hello))
    assert payload["acp_extensions"] == grants
    decoded = decode_host_frame(json.dumps(payload))
    assert isinstance(decoded, HostHelloFrame)
    assert decoded.acp_extensions == grants

    ready = HostHarnessReadinessFrame(
        configured_harnesses={"acp:demo": True}, acp_extensions=grants
    )
    decoded_ready = decode_host_frame(encode_host_frame(ready))
    assert isinstance(decoded_ready, HostHarnessReadinessFrame)
    assert decoded_ready.acp_extensions == grants


def test_malformed_acp_extensions_decodes_to_none_and_unknown_keys_ignored() -> None:
    raw = json.dumps(
        {
            "kind": "host.hello",
            "version": "1.0",
            "frame_protocol_version": 1,
            "name": "host-a",
            "acp_extensions": {"acp:demo": ["BAD"]},
            "future_unknown_field": {"nested": True},
        }
    )
    decoded = decode_host_frame(raw)
    assert isinstance(decoded, HostHelloFrame)
    assert decoded.acp_extensions is None


def test_readiness_frame_distinguishes_withdrawal_from_omission() -> None:
    # Explicit empty dict signals withdrawal of all previously reported grants.
    withdraw = HostHarnessReadinessFrame(
        configured_harnesses={"acp:demo": True}, acp_extensions={}
    )
    encoded = json.loads(encode_host_frame(withdraw))
    assert encoded["acp_extensions"] == {}
    decoded = decode_host_frame(json.dumps(encoded))
    assert isinstance(decoded, HostHarnessReadinessFrame)
    assert decoded.acp_extensions == {}

    # Legacy frame omitting acp_extensions decodes to None (preserve stored grants).
    legacy = HostHarnessReadinessFrame(
        configured_harnesses={"acp:demo": True}, acp_extensions=None
    )
    legacy_encoded = json.loads(encode_host_frame(legacy))
    assert "acp_extensions" not in legacy_encoded
    legacy_decoded = decode_host_frame(json.dumps(legacy_encoded))
    assert isinstance(legacy_decoded, HostHarnessReadinessFrame)
    assert legacy_decoded.acp_extensions is None
