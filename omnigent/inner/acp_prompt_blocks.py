"""ACP ``promptCapabilities`` parsing and native ``session/prompt`` ContentBlock translation.

Isolates opted-ACP attachment validation, byte-size enforcement (25 MiB cap),
MIME classification (text vs. blob embedded resources), and strict capability
checking so unsupported or unadvertised block types fail closed instead of
being dropped or flattened.
"""

from __future__ import annotations

import base64
import binascii
import mimetypes
import posixpath
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from omnigent.errors import ErrorCode, OmnigentError

ACP_ATTACHMENT_MAX_BYTES = 25 * 1024 * 1024  # 26,214,400 bytes (25 MiB)
ACP_SOURCE_FILE_ID_KEY = "_acp_file_id"

_TEXT_BLOCK_TYPES = frozenset({"input_text", "output_text", "text"})
_TEXT_LIKE_MIME_EXACT = frozenset(
    {
        "application/json",
        "application/javascript",
        "application/jsonl",
        "application/x-ndjson",
        "application/xml",
    }
)
_TEXT_LIKE_MIME_SUFFIXES = ("+json", "+xml")
_DATA_URI_PREFIX = "data:"
_DEFAULT_BINARY_MIME = "application/octet-stream"


class AcpPromptBlockError(ValueError):
    """Stable-code failure when validating or translating ACP prompt content blocks."""

    def __init__(
        self,
        code: str,
        message: str,
        remediation: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.remediation = remediation


@dataclass(frozen=True)
class AcpPromptCapabilities:
    """Advertised ACP ``agentCapabilities.promptCapabilities`` flags."""

    image: bool = False
    embedded_context: bool = False
    audio: bool = False

    def to_observation_dict(self) -> dict[str, bool]:
        """Serialize to the ``acp_session_observation.prompt_capabilities`` shape."""
        return {
            "image": self.image,
            "embeddedContext": self.embedded_context,
            "audio": self.audio,
        }

    @classmethod
    def from_observation_dict(cls, raw: object) -> AcpPromptCapabilities | None:
        """Deserialize from an observation dict, returning ``None`` when absent."""
        if not isinstance(raw, Mapping):
            return None
        return cls(
            image=raw.get("image") is True,
            embedded_context=raw.get("embeddedContext") is True,
            audio=raw.get("audio") is True,
        )


def parse_prompt_capabilities(initialize_result: object) -> AcpPromptCapabilities:
    """Extract ``agentCapabilities.promptCapabilities`` from an ACP ``initialize`` result."""
    if not isinstance(initialize_result, Mapping):
        return AcpPromptCapabilities()
    agent_caps = initialize_result.get("agentCapabilities")
    if not isinstance(agent_caps, Mapping):
        return AcpPromptCapabilities()
    prompt_caps = agent_caps.get("promptCapabilities")
    if not isinstance(prompt_caps, Mapping):
        return AcpPromptCapabilities()
    return AcpPromptCapabilities(
        image=prompt_caps.get("image") is True,
        embedded_context=prompt_caps.get("embeddedContext") is True,
        audio=prompt_caps.get("audio") is True,
    )


def _normalize_mime(raw: str | None, fallback: str = _DEFAULT_BINARY_MIME) -> str:
    if not isinstance(raw, str):
        return fallback
    cleaned = raw.split(";", 1)[0].strip().lower()
    return cleaned or fallback


def is_text_like_mime(mime_type: str) -> bool:
    """Return True when *mime_type* should be sent as UTF-8 ``resource.text`` if decodable."""
    normalized = _normalize_mime(mime_type, fallback="")
    if not normalized:
        return False
    return (
        normalized.startswith("text/")
        or normalized in _TEXT_LIKE_MIME_EXACT
        or normalized.endswith(_TEXT_LIKE_MIME_SUFFIXES)
    )


def _guess_mime_from_filename(filename: str | None) -> str:
    if not isinstance(filename, str) or not filename.strip():
        return _DEFAULT_BINARY_MIME
    guessed, _ = mimetypes.guess_type(filename)
    if guessed:
        return _normalize_mime(guessed)
    lower = filename.lower()
    if lower.endswith((".jsonl", ".ndjson")):
        return "application/x-ndjson"
    return _DEFAULT_BINARY_MIME


def _sanitize_filename(filename: object) -> str:
    if not isinstance(filename, str):
        return "attachment"
    # Strip both POSIX and Windows directory prefixes so URIs stay flat.
    normalized = filename.replace("\\", "/")
    base = posixpath.basename(normalized).strip()
    if not base or base in (".", ".."):
        return "attachment"
    return base


def build_resource_uri(filename: object, *, file_id: str | None = None) -> str:
    """Build a canonical ``omnigent://`` URI for an embedded ACP resource block."""
    safe_name = quote(_sanitize_filename(filename), safe=".-_")
    if isinstance(file_id, str) and file_id.strip():
        safe_id = quote(file_id.strip(), safe=".-_")
        return f"omnigent://files/{safe_id}/{safe_name}"
    return f"omnigent://inline/{safe_name}"


def _decode_base64_checked(
    b64_payload: str,
    *,
    max_attachment_bytes: int,
    label: str,
) -> tuple[str, bytes]:
    """Decode *b64_payload*, enforcing *max_attachment_bytes* and strict base64 syntax."""
    compact = "".join(b64_payload.split())
    if not compact:
        return "", b""
    # Fast upper-bound rejection before allocating a huge decoded buffer.
    if (len(compact) // 4) * 3 - 2 > max_attachment_bytes:
        raise AcpPromptBlockError(
            ErrorCode.ATTACHMENT_TOO_LARGE,
            f"{label} exceeds the {max_attachment_bytes} byte per-attachment limit.",
            remediation=f"Reduce the attachment size to {max_attachment_bytes} bytes or less.",
        )
    try:
        decoded = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise AcpPromptBlockError(
            ErrorCode.INVALID_INPUT,
            f"Malformed base64 payload in {label}.",
        ) from exc
    if len(decoded) > max_attachment_bytes:
        raise AcpPromptBlockError(
            ErrorCode.ATTACHMENT_TOO_LARGE,
            f"{label} exceeds the {max_attachment_bytes} byte per-attachment limit "
            f"({len(decoded)} bytes).",
            remediation=f"Reduce the attachment size to {max_attachment_bytes} bytes or less.",
        )
    return compact, decoded


def _parse_data_uri_payload(
    raw: str,
    *,
    max_attachment_bytes: int,
    label: str,
    allow_raw_base64: bool = False,
    fallback_mime: str = _DEFAULT_BINARY_MIME,
) -> tuple[str, str, bytes]:
    """Parse a ``data:<mime>;base64,<b64>`` URI (or raw base64 when allowed)."""
    if raw.startswith(_DATA_URI_PREFIX):
        header_and_data = raw[len(_DATA_URI_PREFIX) :]
        comma = header_and_data.find(",")
        if comma < 0:
            raise AcpPromptBlockError(
                ErrorCode.INVALID_INPUT,
                f"Malformed data URI in {label}: missing comma separator.",
            )
        header = header_and_data[:comma]
        payload = header_and_data[comma + 1 :]
        parts = [part.strip() for part in header.split(";") if part.strip()]
        is_base64 = any(part.lower() == "base64" for part in parts)
        if not is_base64:
            raise AcpPromptBlockError(
                ErrorCode.INVALID_INPUT,
                f"Data URI in {label} must be base64-encoded.",
            )
        mime_candidate = parts[0] if parts and parts[0].lower() != "base64" else fallback_mime
        mime = _normalize_mime(mime_candidate, fallback=fallback_mime)
        normalized_b64, decoded = _decode_base64_checked(
            payload,
            max_attachment_bytes=max_attachment_bytes,
            label=label,
        )
        return mime, normalized_b64, decoded

    if not allow_raw_base64:
        raise AcpPromptBlockError(
            ErrorCode.INVALID_INPUT,
            f"{label} must use a base64 data URI or uploaded file_id.",
        )
    normalized_b64, decoded = _decode_base64_checked(
        raw,
        max_attachment_bytes=max_attachment_bytes,
        label=label,
    )
    return _normalize_mime(fallback_mime), normalized_b64, decoded


def _extract_acp_mime_type(
    mapping: Mapping[str, Any],
    *,
    label: str,
    allow_empty: bool = True,
) -> str | None:
    camel = mapping.get("mimeType")
    snake = mapping.get("mime_type")
    for key, val in (("mimeType", camel), ("mime_type", snake)):
        if val is None:
            continue
        if not isinstance(val, str) or (not allow_empty and not val.strip()):
            qualifier = "a string" if allow_empty else "a non-empty string"
            raise AcpPromptBlockError(
                ErrorCode.INVALID_INPUT,
                f"{label}.{key} must be {qualifier}.",
            )
    if camel is not None and snake is not None and camel != snake:
        raise AcpPromptBlockError(
            ErrorCode.INVALID_INPUT,
            f"{label} cannot specify conflicting 'mimeType' and 'mime_type'.",
        )
    return camel if camel is not None else snake


def _validate_resource_link_block(block: Mapping[str, Any]) -> dict[str, Any]:
    uri = block.get("uri")
    name = block.get("name")
    if not isinstance(uri, str) or not uri.strip():
        raise AcpPromptBlockError(
            ErrorCode.INVALID_INPUT,
            "resource_link block requires a non-empty string 'uri'.",
        )
    if not isinstance(name, str) or not name.strip():
        raise AcpPromptBlockError(
            ErrorCode.INVALID_INPUT,
            "resource_link block requires a non-empty string 'name'.",
        )
    out: dict[str, Any] = {
        "type": "resource_link",
        "uri": uri,
        "name": name,
    }
    mime_type = _extract_acp_mime_type(block, label="resource_link")
    if mime_type is not None:
        out["mimeType"] = mime_type
    for key in ("title", "description"):
        val = block.get(key)
        if val is not None:
            if not isinstance(val, str):
                raise AcpPromptBlockError(
                    ErrorCode.INVALID_INPUT,
                    f"resource_link.{key} must be a string.",
                )
            out[key] = val
    size = block.get("size")
    if size is not None:
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise AcpPromptBlockError(
                ErrorCode.INVALID_INPUT,
                "resource_link.size must be a non-negative integer.",
            )
        out["size"] = size
    meta = block.get("_meta")
    if meta is not None:
        if not isinstance(meta, Mapping):
            raise AcpPromptBlockError(
                ErrorCode.INVALID_INPUT,
                "resource_link._meta must be an object.",
            )
        out["_meta"] = dict(meta)
    annotations = block.get("annotations")
    if annotations is not None:
        if not isinstance(annotations, Mapping):
            raise AcpPromptBlockError(
                ErrorCode.INVALID_INPUT,
                "resource_link.annotations must be an object.",
            )
        out["annotations"] = dict(annotations)
    return out


def _validate_embedded_resource_block(
    block: Mapping[str, Any],
    *,
    max_attachment_bytes: int,
) -> dict[str, Any]:
    raw_res = block.get("resource")
    if not isinstance(raw_res, Mapping):
        raise AcpPromptBlockError(
            ErrorCode.INVALID_INPUT,
            "resource block requires a 'resource' object.",
        )
    uri = raw_res.get("uri")
    if not isinstance(uri, str) or not uri.strip():
        raise AcpPromptBlockError(
            ErrorCode.INVALID_INPUT,
            "resource.resource requires a non-empty string 'uri'.",
        )
    has_text = "text" in raw_res and raw_res["text"] is not None
    has_blob = "blob" in raw_res and raw_res["blob"] is not None
    if has_text == has_blob:
        raise AcpPromptBlockError(
            ErrorCode.INVALID_INPUT,
            "resource.resource must provide exactly one of 'text' or 'blob'.",
        )
    res_out: dict[str, Any] = {"uri": uri}
    mime = _extract_acp_mime_type(raw_res, label="resource.resource", allow_empty=False)
    if mime is not None:
        res_out["mimeType"] = mime
    if has_text:
        text = raw_res["text"]
        if not isinstance(text, str):
            raise AcpPromptBlockError(
                ErrorCode.INVALID_INPUT,
                "resource.resource.text must be a string.",
            )
        byte_len = len(text.encode("utf-8"))
        if byte_len > max_attachment_bytes:
            raise AcpPromptBlockError(
                ErrorCode.ATTACHMENT_TOO_LARGE,
                f"resource attachment exceeds the {max_attachment_bytes} byte per-attachment "
                f"limit ({byte_len} bytes).",
                remediation=f"Reduce the attachment size to {max_attachment_bytes} bytes or less.",
            )
        res_out["text"] = text
    else:
        blob = raw_res["blob"]
        if not isinstance(blob, str):
            raise AcpPromptBlockError(
                ErrorCode.INVALID_INPUT,
                "resource.resource.blob must be a base64 string.",
            )
        normalized_b64, _ = _decode_base64_checked(
            blob,
            max_attachment_bytes=max_attachment_bytes,
            label="resource attachment",
        )
        res_out["blob"] = normalized_b64
    res_meta = raw_res.get("_meta")
    if res_meta is not None:
        if not isinstance(res_meta, Mapping):
            raise AcpPromptBlockError(
                ErrorCode.INVALID_INPUT,
                "resource.resource._meta must be an object.",
            )
        res_out["_meta"] = dict(res_meta)

    out: dict[str, Any] = {"type": "resource", "resource": res_out}
    for key in ("annotations", "_meta"):
        val = block.get(key)
        if val is not None:
            if not isinstance(val, Mapping):
                raise AcpPromptBlockError(
                    ErrorCode.INVALID_INPUT,
                    f"resource.{key} must be an object.",
                )
            out[key] = dict(val)
    return out


def _translate_input_image(
    block: Mapping[str, Any],
    *,
    capabilities: AcpPromptCapabilities,
    max_attachment_bytes: int,
) -> dict[str, Any]:
    if not capabilities.image:
        raise AcpPromptBlockError(
            ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED,
            "ACP agent does not advertise promptCapabilities.image.",
            remediation="Remove image attachments or use an ACP agent that advertises "
            "promptCapabilities.image.",
        )
    image_url = block.get("image_url")
    if isinstance(image_url, Mapping):
        image_url = image_url.get("url")
    if not isinstance(image_url, str) or not image_url:
        raise AcpPromptBlockError(
            ErrorCode.INVALID_INPUT,
            "input_image block requires a resolved base64 data URI or uploaded file_id.",
        )
    mime, raw_b64, _ = _parse_data_uri_payload(
        image_url,
        max_attachment_bytes=max_attachment_bytes,
        label="input_image attachment",
        allow_raw_base64=False,
        fallback_mime="image/png",
    )
    return {"type": "image", "mimeType": mime, "data": raw_b64}


def _translate_input_file(
    block: Mapping[str, Any],
    *,
    capabilities: AcpPromptCapabilities,
    max_attachment_bytes: int,
) -> dict[str, Any]:
    if not capabilities.embedded_context:
        raise AcpPromptBlockError(
            ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED,
            "ACP agent does not advertise promptCapabilities.embeddedContext.",
            remediation="Remove file attachments or use an ACP agent that advertises "
            "promptCapabilities.embeddedContext.",
        )
    file_data = block.get("file_data")
    if not isinstance(file_data, str) or not file_data:
        raise AcpPromptBlockError(
            ErrorCode.INVALID_INPUT,
            "input_file block requires resolved file_data or an uploaded file_id.",
        )
    filename = block.get("filename")
    explicit_mime = block.get("mime_type") or block.get("content_type")
    fallback_mime = (
        _normalize_mime(explicit_mime)
        if isinstance(explicit_mime, str) and explicit_mime.strip()
        else _guess_mime_from_filename(filename if isinstance(filename, str) else None)
    )
    mime, raw_b64, raw_bytes = _parse_data_uri_payload(
        file_data,
        max_attachment_bytes=max_attachment_bytes,
        label="input_file attachment",
        allow_raw_base64=True,
        fallback_mime=fallback_mime,
    )
    raw_file_id = block.get(ACP_SOURCE_FILE_ID_KEY)
    file_id = raw_file_id if isinstance(raw_file_id, str) and raw_file_id.strip() else None
    uri = build_resource_uri(filename, file_id=file_id)
    resource: dict[str, Any] = {"uri": uri, "mimeType": mime}
    if is_text_like_mime(mime):
        try:
            resource["text"] = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            resource["blob"] = raw_b64
    else:
        resource["blob"] = raw_b64
    return {"type": "resource", "resource": resource}


def _translate_input_audio(
    block: Mapping[str, Any],
    *,
    capabilities: AcpPromptCapabilities,
    max_attachment_bytes: int,
) -> dict[str, Any]:
    if not capabilities.audio:
        raise AcpPromptBlockError(
            ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED,
            "ACP agent does not advertise promptCapabilities.audio.",
            remediation="Remove audio attachments or use an ACP agent that advertises "
            "promptCapabilities.audio.",
        )
    raw_data = block.get("data") or block.get("file_data")
    if not isinstance(raw_data, str) or not raw_data:
        raise AcpPromptBlockError(
            ErrorCode.INVALID_INPUT,
            "input_audio block requires base64 'data' or uploaded file_id.",
        )
    explicit_mime = block.get("mimeType") or block.get("mime_type")
    audio_format = block.get("format")
    if isinstance(explicit_mime, str) and explicit_mime.strip():
        fallback_mime = _normalize_mime(explicit_mime)
    elif isinstance(audio_format, str) and audio_format.strip():
        fallback_mime = f"audio/{audio_format.strip().lower()}"
    else:
        fallback_mime = "audio/wav"
    mime, raw_b64, _ = _parse_data_uri_payload(
        raw_data,
        max_attachment_bytes=max_attachment_bytes,
        label="input_audio attachment",
        allow_raw_base64=True,
        fallback_mime=fallback_mime,
    )
    return {"type": "audio", "mimeType": mime, "data": raw_b64}


def build_acp_prompt_blocks(
    content: str | Sequence[object],
    capabilities: AcpPromptCapabilities,
    *,
    max_attachment_bytes: int = ACP_ATTACHMENT_MAX_BYTES,
    text_prefix: str = "",
) -> list[dict[str, Any]]:
    """Translate Omnigent message content into ACP ``session/prompt`` ContentBlocks.

    Preserves block order without duplicating or flattening non-text blocks,
    validates byte sizes against *max_attachment_bytes*, and raises
    :class:`AcpPromptBlockError` on unadvertised capabilities or unsupported
    block types.
    """
    blocks: list[dict[str, Any]] = []
    if isinstance(content, str):
        if content:
            blocks.append({"type": "text", "text": content})
    elif isinstance(content, Sequence):
        for raw_block in content:
            if not isinstance(raw_block, Mapping):
                raise AcpPromptBlockError(
                    ErrorCode.INVALID_INPUT,
                    "Prompt content blocks must be JSON objects.",
                )
            block_type = raw_block.get("type")
            if not isinstance(block_type, str) or not block_type:
                raise AcpPromptBlockError(
                    ErrorCode.INVALID_INPUT,
                    "Prompt content block is missing a string 'type'.",
                )
            if block_type in _TEXT_BLOCK_TYPES:
                text = raw_block.get("text")
                if not isinstance(text, str):
                    raise AcpPromptBlockError(
                        ErrorCode.INVALID_INPUT,
                        f"{block_type} block requires a string 'text'.",
                    )
                blocks.append({"type": "text", "text": text})
            elif block_type == "input_image":
                blocks.append(
                    _translate_input_image(
                        raw_block,
                        capabilities=capabilities,
                        max_attachment_bytes=max_attachment_bytes,
                    )
                )
            elif block_type == "input_file":
                blocks.append(
                    _translate_input_file(
                        raw_block,
                        capabilities=capabilities,
                        max_attachment_bytes=max_attachment_bytes,
                    )
                )
            elif block_type == "resource":
                if not capabilities.embedded_context:
                    raise AcpPromptBlockError(
                        ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED,
                        "ACP agent does not advertise promptCapabilities.embeddedContext.",
                        remediation="Remove embedded resource attachments or use an ACP agent "
                        "that advertises promptCapabilities.embeddedContext.",
                    )
                blocks.append(
                    _validate_embedded_resource_block(
                        raw_block,
                        max_attachment_bytes=max_attachment_bytes,
                    )
                )
            elif block_type == "resource_link":
                blocks.append(_validate_resource_link_block(raw_block))
            elif block_type in ("input_audio", "audio"):
                blocks.append(
                    _translate_input_audio(
                        raw_block,
                        capabilities=capabilities,
                        max_attachment_bytes=max_attachment_bytes,
                    )
                )
            else:
                raise AcpPromptBlockError(
                    ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED,
                    f"Unsupported ACP prompt block type: {block_type!r}.",
                    remediation="Send supported content block types only (input_text, "
                    "input_image, input_file, resource, resource_link, input_audio).",
                )
    else:
        raise AcpPromptBlockError(
            ErrorCode.INVALID_INPUT,
            "Message content must be a string or list of content blocks.",
        )

    if text_prefix:
        if blocks and blocks[0].get("type") == "text":
            existing = blocks[0]["text"]
            blocks[0] = {
                "type": "text",
                "text": f"{text_prefix}\n\n{existing}" if existing else text_prefix,
            }
        else:
            blocks.insert(0, {"type": "text", "text": text_prefix})

    if not blocks:
        blocks.append({"type": "text", "text": ""})
    return blocks


def build_opted_acp_turn_prompt(
    messages: Sequence[Mapping[str, Any]],
    *,
    capabilities: AcpPromptCapabilities,
    fresh_session: bool,
    system_prompt: str,
    inject_system_prompt: bool,
    history_prefix_fn: Callable[[Sequence[Mapping[str, Any]]], str],
    max_attachment_bytes: int = ACP_ATTACHMENT_MAX_BYTES,
) -> list[dict[str, Any]]:
    """Build ACP ``session/prompt`` blocks for the latest user message in *messages*."""
    latest_user_idx: int | None = None
    latest_content: str | Sequence[object] = ""
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        role = msg.get("role", "") if isinstance(msg, Mapping) else ""
        if role == "user":
            latest_user_idx = idx
            raw_content = msg.get("content", "")
            latest_content = raw_content if isinstance(raw_content, (str, list)) else ""
            break

    prefix_parts: list[str] = []
    if fresh_session and system_prompt and inject_system_prompt:
        prefix_parts.append(system_prompt)
    if fresh_session and latest_user_idx is not None and latest_user_idx > 0:
        history_prefix = history_prefix_fn(messages[:latest_user_idx])
        if history_prefix:
            prefix_parts.append(history_prefix)
    text_prefix = "\n\n".join(prefix_parts)
    return build_acp_prompt_blocks(
        latest_content,
        capabilities,
        max_attachment_bytes=max_attachment_bytes,
        text_prefix=text_prefix,
    )


def validate_opted_acp_message_blocks(
    content: object,
    *,
    observation: Mapping[str, Any] | None,
    file_sizes: Mapping[str, int] | None = None,
    max_attachment_bytes: int = ACP_ATTACHMENT_MAX_BYTES,
) -> None:
    """Validate opted-ACP message blocks at ``POST /v1/sessions/{id}/events``.

    Enforces observed ``prompt_capabilities``, the 25 MiB per-attachment limit,
    and structural validity synchronously before persisting or forwarding the
    event. Strips internal ``_acp_file_id`` keys from client-supplied blocks.
    """
    if isinstance(content, str):
        return
    if not isinstance(content, list):
        raise OmnigentError(
            "Message content must be a string or list of content blocks.",
            code=ErrorCode.INVALID_INPUT,
        )

    observed_caps = AcpPromptCapabilities.from_observation_dict(
        observation.get("prompt_capabilities") if isinstance(observation, Mapping) else None
    )

    try:
        for block in content:
            if not isinstance(block, Mapping):
                raise AcpPromptBlockError(
                    ErrorCode.INVALID_INPUT,
                    "Prompt content blocks must be JSON objects.",
                )
            if isinstance(block, dict):
                # Never trust client-supplied internal URI metadata.
                block.pop(ACP_SOURCE_FILE_ID_KEY, None)
            block_type = block.get("type")
            if not isinstance(block_type, str) or not block_type:
                raise AcpPromptBlockError(
                    ErrorCode.INVALID_INPUT,
                    "Prompt content block is missing a string 'type'.",
                )

            if block_type in _TEXT_BLOCK_TYPES:
                if not isinstance(block.get("text"), str):
                    raise AcpPromptBlockError(
                        ErrorCode.INVALID_INPUT,
                        f"{block_type} block requires a string 'text'.",
                    )
                continue

            if block_type == "input_image":
                if observed_caps is not None and not observed_caps.image:
                    raise AcpPromptBlockError(
                        ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED,
                        "ACP agent does not advertise promptCapabilities.image.",
                    )
                file_id = block.get("file_id")
                if isinstance(file_id, str) and file_id:
                    _check_file_id_size(file_id, file_sizes, max_attachment_bytes)
                else:
                    _translate_input_image(
                        block,
                        capabilities=AcpPromptCapabilities(image=True),
                        max_attachment_bytes=max_attachment_bytes,
                    )
                continue

            if block_type == "input_file":
                if observed_caps is not None and not observed_caps.embedded_context:
                    raise AcpPromptBlockError(
                        ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED,
                        "ACP agent does not advertise promptCapabilities.embeddedContext.",
                    )
                file_id = block.get("file_id")
                if isinstance(file_id, str) and file_id:
                    _check_file_id_size(file_id, file_sizes, max_attachment_bytes)
                else:
                    _translate_input_file(
                        block,
                        capabilities=AcpPromptCapabilities(embedded_context=True),
                        max_attachment_bytes=max_attachment_bytes,
                    )
                continue

            if block_type == "resource":
                if observed_caps is not None and not observed_caps.embedded_context:
                    raise AcpPromptBlockError(
                        ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED,
                        "ACP agent does not advertise promptCapabilities.embeddedContext.",
                    )
                _validate_embedded_resource_block(
                    block,
                    max_attachment_bytes=max_attachment_bytes,
                )
                continue

            if block_type == "resource_link":
                _validate_resource_link_block(block)
                continue

            if block_type in ("input_audio", "audio"):
                if observed_caps is not None and not observed_caps.audio:
                    raise AcpPromptBlockError(
                        ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED,
                        "ACP agent does not advertise promptCapabilities.audio.",
                    )
                file_id = block.get("file_id")
                if isinstance(file_id, str) and file_id:
                    _check_file_id_size(file_id, file_sizes, max_attachment_bytes)
                else:
                    _translate_input_audio(
                        block,
                        capabilities=AcpPromptCapabilities(audio=True),
                        max_attachment_bytes=max_attachment_bytes,
                    )
                continue

            raise AcpPromptBlockError(
                ErrorCode.ACP_PROMPT_CAPABILITY_UNSUPPORTED,
                f"Unsupported ACP prompt block type: {block_type!r}.",
            )
    except AcpPromptBlockError as exc:
        raise OmnigentError(str(exc), code=exc.code) from exc


def _check_file_id_size(
    file_id: str,
    file_sizes: Mapping[str, int] | None,
    max_attachment_bytes: int,
) -> None:
    if file_sizes is None or file_id not in file_sizes:
        return
    size = file_sizes[file_id]
    if size > max_attachment_bytes:
        raise AcpPromptBlockError(
            ErrorCode.ATTACHMENT_TOO_LARGE,
            f"Attachment {file_id!r} exceeds the {max_attachment_bytes} byte per-attachment "
            f"limit ({size} bytes).",
        )
