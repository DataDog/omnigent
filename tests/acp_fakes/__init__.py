"""Reusable fake ACP agents for unit, integration, and e2e tests."""

from tests.acp_fakes.scripted_agent import (
    SCRIPTED_AGENT_PATH,
    ScriptedAcpAgent,
    ScriptedAgentSpecFiles,
    WireLog,
    build_scripted_acp_command,
    make_scripted_acp_agent,
    write_scripted_agent_spec,
)

__all__ = [
    "SCRIPTED_AGENT_PATH",
    "ScriptedAcpAgent",
    "ScriptedAgentSpecFiles",
    "WireLog",
    "build_scripted_acp_command",
    "make_scripted_acp_agent",
    "write_scripted_agent_spec",
]
