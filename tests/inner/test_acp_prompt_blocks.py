"""Unit tests for omnigent.inner.acp_prompt_blocks."""

from __future__ import annotations

import base64
import hashlib

import pytest

from omnigent.errors import ErrorCode, OmnigentError
from omnigent.inner.acp_prompt_blocks import (
    ACP_ATTACHMENT_MAX_BYTES,
    ACP_SOURCE_FILE_ID_KEY,
    AcpPromptBlockError,
    AcpPromptCapabilities,
    build_acp_prompt_blocks,
    build_opted_acp_turn_prompt,
    is_text_like_mime,
    parse_prompt_capabilities,
    validate_opted_acp_message_blocks,
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_parse_prompt_capabilities_and_observation_round_trip() -> None:
    assert parse_prompt_capabilities(None) == AcpPromptCapabilities()
    assert parse_prompt_capabilities({}) == AcpPromptCapabilities()
    caps = parse_prompt_capabilities(
        {
            "protocolVersion": 1,
            "agentCapabilities": {
                "promptCapabilities": {
                    "image": True,
                    "embeddedContext": True,
                    "audio": False,
                }
            },
        }
    )
    assert caps == AcpPromptCapabilities(image=True, embedded_context=True, audio=False)
    obs = caps.to_observation_dict()
    assert obs == {"image": True, "embeddedContext": True, "audio": False}
    assert AcpPromptCapabilities.from_observation_dict(obs) == caps
    assert AcpPromptCapabilities.from_observation_dict(None) is None


@pytest.mark.parametrize("bad_value", ["false", "true", 1, {}, [], None])
def test_parse_prompt_capabilities_requires_literal_booleans(bad_value: object) -> None:
    caps = parse_prompt_capabilities(
        {
            "agentCapabilities": {
                "promptCapabilities": {
                    "image": bad_value,
                    "embeddedContext": bad_value,
                    "audio": bad_value,
                }
            }
        }
    )
    assert caps == AcpPromptCapabilities(image=False, embedded_context=False, audio=False)
    obs_caps = AcpPromptCapabilities.from_observation_dict(
        {"image": bad_value, "embeddedContext": bad_value, "audio": bad_value}
    )
    assert obs_caps == AcpPromptCapabilities(image=False, embedded_context=False, audio=False)
    with pytest.raises(AcpPromptBlockError) as exc_info:
        build_acp_prompt_blocks(
            [{"type": "input_image", "image_url": "data:image/png;base64,AA=="}],
            caps,
        )
    assert exc_info.value.code == ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED
    with pytest.raises(OmnigentError) as obs_exc:
        validate_opted_acp_message_blocks(
            [{"type": "input_image", "image_url": "data:image/png;base64,AA=="}],
            observation={"prompt_capabilities": {"image": bad_value}},
        )
    assert obs_exc.value.code == ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED


@pytest.mark.parametrize(
    ("mime", "expected"),
    [
        ("text/plain", True),
        ("text/markdown; charset=utf-8", True),
        ("application/json", True),
        ("application/javascript", True),
        ("application/jsonl", True),
        ("application/x-ndjson", True),
        ("application/xml", True),
        ("application/vnd.api+json", True),
        ("application/atom+xml", True),
        ("application/pdf", False),
        ("application/octet-stream", False),
        ("image/png", False),
    ],
)
def test_is_text_like_mime(mime: str, expected: bool) -> None:
    assert is_text_like_mime(mime) is expected


def test_build_acp_prompt_blocks_preserves_order_and_bytes() -> None:
    png_bytes = b"\x89PNG\r\n\x1a\n" + bytes(range(64))
    json_bytes = b'{"hello": "world", "nested": [1, 2, 3]}\n'
    bin_bytes = bytes(range(256))
    non_utf8_text = b"\xff\xfeinvalid-utf8"

    blocks = build_acp_prompt_blocks(
        [
            {"type": "input_text", "text": "Inspect these attachments."},
            {
                "type": "input_image",
                "image_url": f"data:image/png;base64,{base64.b64encode(png_bytes).decode()}",
            },
            {
                "type": "input_file",
                "filename": "dir/payload.json",
                ACP_SOURCE_FILE_ID_KEY: "file_json_1",
                "file_data": (
                    f"data:application/json;base64,{base64.b64encode(json_bytes).decode()}"
                ),
            },
            {
                "type": "input_file",
                "filename": "archive.bin",
                ACP_SOURCE_FILE_ID_KEY: "file_bin_2",
                "file_data": (
                    f"data:application/octet-stream;base64,{base64.b64encode(bin_bytes).decode()}"
                ),
            },
            {
                "type": "input_file",
                "filename": "raw.txt",
                "file_data": f"data:text/plain;base64,{base64.b64encode(non_utf8_text).decode()}",
            },
            {
                "type": "resource_link",
                "uri": "file:///workspace/README.md",
                "name": "README.md",
                "mimeType": "text/markdown",
                "title": "Project README",
                "size": 128,
            },
        ],
        AcpPromptCapabilities(image=True, embedded_context=True, audio=False),
    )

    assert len(blocks) == 6
    assert blocks[0] == {"type": "text", "text": "Inspect these attachments."}
    assert blocks[1]["type"] == "image"
    assert blocks[1]["mimeType"] == "image/png"
    assert _sha256(base64.b64decode(blocks[1]["data"])) == _sha256(png_bytes)

    assert blocks[2] == {
        "type": "resource",
        "resource": {
            "uri": "omnigent://files/file_json_1/payload.json",
            "mimeType": "application/json",
            "text": json_bytes.decode("utf-8"),
        },
    }
    assert _sha256(blocks[2]["resource"]["text"].encode("utf-8")) == _sha256(json_bytes)

    assert blocks[3]["type"] == "resource"
    assert blocks[3]["resource"]["uri"] == "omnigent://files/file_bin_2/archive.bin"
    assert blocks[3]["resource"]["mimeType"] == "application/octet-stream"
    assert "text" not in blocks[3]["resource"]
    assert _sha256(base64.b64decode(blocks[3]["resource"]["blob"])) == _sha256(bin_bytes)

    assert blocks[4]["type"] == "resource"
    assert blocks[4]["resource"]["uri"] == "omnigent://inline/raw.txt"
    assert blocks[4]["resource"]["mimeType"] == "text/plain"
    assert _sha256(base64.b64decode(blocks[4]["resource"]["blob"])) == _sha256(non_utf8_text)

    assert blocks[5] == {
        "type": "resource_link",
        "uri": "file:///workspace/README.md",
        "name": "README.md",
        "mimeType": "text/markdown",
        "title": "Project README",
        "size": 128,
    }


def test_build_acp_prompt_blocks_refuses_unadvertised_capabilities_and_unknown_types() -> None:
    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()
    json_b64 = base64.b64encode(b'{"a": 1}').decode()
    wav_b64 = base64.b64encode(b"RIFF....WAVE").decode()

    with pytest.raises(AcpPromptBlockError) as exc_img:
        build_acp_prompt_blocks(
            [{"type": "input_image", "image_url": f"data:image/png;base64,{png_b64}"}],
            AcpPromptCapabilities(image=False, embedded_context=True, audio=True),
        )
    assert exc_img.value.code == ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED

    with pytest.raises(AcpPromptBlockError) as exc_file:
        build_acp_prompt_blocks(
            [{"type": "input_file", "file_data": f"data:application/json;base64,{json_b64}"}],
            AcpPromptCapabilities(image=True, embedded_context=False, audio=True),
        )
    assert exc_file.value.code == ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED

    with pytest.raises(AcpPromptBlockError) as exc_res:
        build_acp_prompt_blocks(
            [{"type": "resource", "resource": {"uri": "file:///a", "text": "hi"}}],
            AcpPromptCapabilities(image=True, embedded_context=False, audio=True),
        )
    assert exc_res.value.code == ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED

    with pytest.raises(AcpPromptBlockError) as exc_audio:
        build_acp_prompt_blocks(
            [{"type": "input_audio", "data": wav_b64, "mimeType": "audio/wav"}],
            AcpPromptCapabilities(image=True, embedded_context=True, audio=False),
        )
    assert exc_audio.value.code == ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED

    with pytest.raises(AcpPromptBlockError) as exc_unknown:
        build_acp_prompt_blocks(
            [{"type": "custom_widget", "value": 42}],
            AcpPromptCapabilities(image=True, embedded_context=True, audio=True),
        )
    assert exc_unknown.value.code == ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED

    # resource_link is baseline ACP and succeeds even when all optional capabilities are False.
    out = build_acp_prompt_blocks(
        [
            {
                "type": "resource_link",
                "uri": "file:///a.txt",
                "name": "a.txt",
                "mime_type": "text/plain",
            }
        ],
        AcpPromptCapabilities(image=False, embedded_context=False, audio=False),
    )
    assert out == [
        {
            "type": "resource_link",
            "uri": "file:///a.txt",
            "name": "a.txt",
            "mimeType": "text/plain",
        }
    ]

    with pytest.raises(AcpPromptBlockError) as exc_conflict:
        build_acp_prompt_blocks(
            [
                {
                    "type": "resource_link",
                    "uri": "file:///a.txt",
                    "name": "a.txt",
                    "mimeType": "text/plain",
                    "mime_type": "application/json",
                }
            ],
            AcpPromptCapabilities(),
        )
    assert exc_conflict.value.code == ErrorCode.INVALID_INPUT


def test_build_acp_prompt_blocks_exact_size_boundary() -> None:
    limit = 64
    exact_payload = b"x" * limit
    over_payload = b"x" * (limit + 1)

    ok_blocks = build_acp_prompt_blocks(
        [
            {
                "type": "input_file",
                "filename": "exact.bin",
                "file_data": (
                    f"data:application/octet-stream;base64,{base64.b64encode(exact_payload).decode()}"
                ),
            }
        ],
        AcpPromptCapabilities(embedded_context=True),
        max_attachment_bytes=limit,
    )
    assert len(ok_blocks) == 1

    with pytest.raises(AcpPromptBlockError) as exc_over:
        build_acp_prompt_blocks(
            [
                {
                    "type": "input_file",
                    "filename": "over.bin",
                    "file_data": (
                        "data:application/octet-stream;base64,"
                        f"{base64.b64encode(over_payload).decode()}"
                    ),
                }
            ],
            AcpPromptCapabilities(embedded_context=True),
            max_attachment_bytes=limit,
        )
    assert exc_over.value.code == ErrorCode.ATTACHMENT_TOO_LARGE
    assert ACP_ATTACHMENT_MAX_BYTES == 25 * 1024 * 1024 == 26_214_400


def test_build_opted_acp_turn_prompt_prefixes_fresh_session() -> None:
    blocks = build_opted_acp_turn_prompt(
        [
            {"role": "user", "content": "earlier"},
            {"role": "assistant", "content": "ok"},
            {
                "role": "user",
                "content": [
                    {"type": "resource_link", "uri": "file:///x.json", "name": "x.json"},
                ],
            },
        ],
        capabilities=AcpPromptCapabilities(),
        fresh_session=True,
        system_prompt="SYS",
        inject_system_prompt=True,
        history_prefix_fn=lambda prior: f"hist({len(prior)})",
    )
    assert blocks == [
        {"type": "text", "text": "SYS\n\nhist(2)"},
        {"type": "resource_link", "uri": "file:///x.json", "name": "x.json"},
    ]


def test_validate_opted_acp_message_blocks_strips_internal_file_id_and_enforces_caps() -> None:
    spoofed = [
        {
            "type": "input_file",
            "file_id": "file_1",
            ACP_SOURCE_FILE_ID_KEY: "forged_id",
        }
    ]
    validate_opted_acp_message_blocks(
        spoofed,
        observation={
            "prompt_capabilities": {"image": True, "embeddedContext": True, "audio": False}
        },
        file_sizes={"file_1": ACP_ATTACHMENT_MAX_BYTES},
    )
    assert ACP_SOURCE_FILE_ID_KEY not in spoofed[0]

    with pytest.raises(OmnigentError) as exc_size:
        validate_opted_acp_message_blocks(
            [{"type": "input_file", "file_id": "file_big"}],
            observation={
                "prompt_capabilities": {"image": True, "embeddedContext": True, "audio": False}
            },
            file_sizes={"file_big": ACP_ATTACHMENT_MAX_BYTES + 1},
        )
    assert exc_size.value.code == ErrorCode.ATTACHMENT_TOO_LARGE
    assert exc_size.value.http_status == 413

    with pytest.raises(OmnigentError) as exc_audio:
        validate_opted_acp_message_blocks(
            [
                {
                    "type": "input_audio",
                    "data": base64.b64encode(b"abc").decode(),
                    "mimeType": "audio/wav",
                }
            ],
            observation={
                "prompt_capabilities": {"image": True, "embeddedContext": True, "audio": False}
            },
        )
    assert exc_audio.value.code == ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED
    assert exc_audio.value.http_status == 422

    # Before prompt_capabilities is observed, known capability-gated blocks are allowed through
    # so the executor can run initialize first, while unknown block types still fail 422.
    validate_opted_acp_message_blocks(
        [{"type": "input_image", "file_id": "file_img"}],
        observation=None,
        file_sizes={"file_img": 128},
    )
    with pytest.raises(OmnigentError) as exc_unknown:
        validate_opted_acp_message_blocks(
            [{"type": "unsupported_block"}],
            observation=None,
        )
    assert exc_unknown.value.code == ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED
    assert exc_unknown.value.http_status == 422
