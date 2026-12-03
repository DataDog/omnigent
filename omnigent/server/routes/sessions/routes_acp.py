"""ACP session control routes (config option updates)."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from pydantic import BaseModel

from omnigent.errors import ErrorCode, OmnigentError
from omnigent.runner.routing import RunnerRouter
from omnigent.server.acp_session_settings import (
    MAX_CONFIG_OPTIONS,
    AcpSessionSettings,
    validate_config_option_entry,
    validate_config_option_known,
)
from omnigent.server.auth import AuthProvider
from omnigent.server.routes._auth_helpers import (
    get_user_id as _get_user_id,
)
from omnigent.server.routes._auth_helpers import (
    require_access_and_level as _require_access_and_level,
)
from omnigent.server.routes._errors import session_not_found as _session_not_found
from omnigent.server.routes._sessions.helpers import (
    _forward_session_change_to_runner,
)
from omnigent.server.routes.sessions.routes_elicitations import (
    ELICITATION_RESOLVE_LEVEL,
)
from omnigent.stores import ConversationStore
from omnigent.stores.permission_store import PermissionStore


class AcpConfigOptionUpdateRequest(BaseModel):
    """Request payload for updating one ACP session config option."""

    config_id: str
    value: str


class AcpConfigOptionUpdateResponse(BaseModel):
    """Acknowledgement for a queued ACP session config option change."""

    queued: bool = True


def create_acp_router(
    conversation_store: ConversationStore,
    *,
    auth_provider: AuthProvider | None = None,
    permission_store: PermissionStore | None = None,
    runner_router: RunnerRouter | None = None,
) -> APIRouter:
    """Create the router for ACP session config option updates."""
    router = APIRouter()

    @router.post(
        "/sessions/{session_id}/acp/config_options",
        status_code=202,
        response_model=AcpConfigOptionUpdateResponse,
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/json": {
                        "schema": AcpConfigOptionUpdateRequest.model_json_schema()
                    }
                },
            }
        },
    )
    async def set_acp_config_option(
        request: Request,
        session_id: str,
    ) -> AcpConfigOptionUpdateResponse:
        """Queue an ACP session config option change for an observed session."""
        user_id = _get_user_id(request, auth_provider)
        access = await _require_access_and_level(
            user_id,
            session_id,
            ELICITATION_RESOLVE_LEVEL,
            permission_store,
            conversation_store,
        )
        conv = access.conversation
        if conv is None:
            conv = await asyncio.to_thread(conversation_store.get_conversation, session_id)
            if conv is None:
                raise _session_not_found()

        raw_settings = await asyncio.to_thread(
            conversation_store.get_acp_session_settings, session_id
        )
        settings = AcpSessionSettings.from_dict(raw_settings)
        if settings is None or not settings.is_observed:
            raise OmnigentError(
                "Session is not ACP-observed; create with acp_extensions or acp_config_options",
                code=ErrorCode.ACP_SESSION_NOT_OBSERVED,
            )

        try:
            payload: Any = await request.json()
        except Exception as exc:
            raise OmnigentError(
                "Request body must be a JSON object with config_id and value",
                code=ErrorCode.ACP_CONFIG_OPTIONS_INVALID,
            ) from exc
        if not isinstance(payload, dict):
            raise OmnigentError(
                "Request body must be a JSON object with config_id and value",
                code=ErrorCode.ACP_CONFIG_OPTIONS_INVALID,
            )
        config_id, value = validate_config_option_entry(
            payload.get("config_id"), payload.get("value")
        )
        existing_desired = settings.config_desired or {}
        if config_id not in existing_desired and len(existing_desired) >= MAX_CONFIG_OPTIONS:
            raise OmnigentError(
                f"acp_config_options exceeds maximum of {MAX_CONFIG_OPTIONS} entries",
                code=ErrorCode.ACP_CONFIG_OPTIONS_INVALID,
            )

        observation = await asyncio.to_thread(
            conversation_store.get_acp_session_observation, session_id
        )
        validate_config_option_known(observation, config_id, value)

        updated = await asyncio.to_thread(
            conversation_store.merge_acp_config_desired, session_id, config_id, value
        )
        if updated is None:
            raise OmnigentError(
                "Session is not ACP-observed; create with acp_extensions or acp_config_options",
                code=ErrorCode.ACP_SESSION_NOT_OBSERVED,
            )

        await _forward_session_change_to_runner(
            session_id,
            runner_router,
            {"type": "acp_config_option", "config_id": config_id, "value": value},
        )
        return AcpConfigOptionUpdateResponse(queued=True)

    return router


def mount_acp_router(
    app: FastAPI,
    conversation_store: ConversationStore,
    auth_provider: AuthProvider | None = None,
    permission_store: PermissionStore | None = None,
    runner_router: RunnerRouter | None = None,
) -> None:
    """Mount the ACP config-options router under ``/v1``."""
    app.include_router(
        create_acp_router(
            conversation_store,
            auth_provider=auth_provider,
            permission_store=permission_store,
            runner_router=runner_router,
        ),
        prefix="/v1",
        tags=["sessions"],
    )
