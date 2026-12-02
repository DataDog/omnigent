from __future__ import annotations

import pytest
import yaml

from omnigent.onboarding.acp_auth import (
    acp_agents,
    acp_agents_settings,
    shadowed_builtin_acp_rows,
)


def test_omnigent_mcp_round_trips_only_when_disabled() -> None:
    entries = acp_agents(
        {
            "acp": {
                "agents": [
                    {
                        "name": "OpenClaw",
                        "command": "openclaw acp --url https://gateway --token token",
                        "omnigent_mcp": False,
                    },
                    {
                        "name": "Goose",
                        "command": "goose acp",
                        "model": "gpt-5.3",
                        "session_id_mode": "client",
                    },
                ]
            }
        }
    )

    assert [entry.omnigent_mcp for entry in entries] == [False, True]
    assert acp_agents_settings(entries) == {
        "acp": {
            "agents": [
                {
                    "name": "OpenClaw",
                    "command": "openclaw acp --url https://gateway --token token",
                    "omnigent_mcp": False,
                },
                {
                    "name": "Goose",
                    "command": "goose acp",
                    "model": "gpt-5.3",
                    "session_id_mode": "client",
                },
            ]
        }
    }


@pytest.mark.parametrize("value", ["false", None, 0, 1])
def test_omnigent_mcp_requires_boolean(value: object) -> None:
    with pytest.raises(ValueError, match="omnigent_mcp must be a boolean"):
        acp_agents(
            {
                "acp": {
                    "agents": [
                        {
                            "name": "OpenClaw",
                            "command": "openclaw acp",
                            "omnigent_mcp": value,
                        }
                    ]
                }
            }
        )


def test_acp_extensions_and_standard_subagents_round_trip() -> None:
    entries = acp_agents(
        {
            "acp": {
                "agents": [
                    {
                        "name": "Demo",
                        "command": "demo acp",
                        "acp_extensions": ["com.example/demo@1"],
                        "standard_subagents": False,
                    },
                    {
                        "name": "Plain",
                        "command": "plain acp",
                    },
                ]
            }
        }
    )
    assert entries[0].acp_extensions == ("com.example/demo@1",)
    assert entries[0].standard_subagents is False
    assert entries[1].acp_extensions == ()
    assert entries[1].standard_subagents is True
    # Default fields are omitted on write-back so existing configs stay byte-identical.
    assert acp_agents_settings(entries) == {
        "acp": {
            "agents": [
                {
                    "name": "Demo",
                    "command": "demo acp",
                    "acp_extensions": ["com.example/demo@1"],
                    "standard_subagents": False,
                },
                {
                    "name": "Plain",
                    "command": "plain acp",
                },
            ]
        }
    }


@pytest.mark.parametrize("value", ["false", None, 0, 1])
def test_standard_subagents_requires_boolean(value: object) -> None:
    with pytest.raises(ValueError, match="standard_subagents must be a boolean"):
        acp_agents(
            {
                "acp": {
                    "agents": [
                        {"name": "Demo", "command": "demo acp", "standard_subagents": value}
                    ]
                }
            }
        )


def test_invalid_acp_extensions_rejected() -> None:
    with pytest.raises(ValueError):
        acp_agents(
            {
                "acp": {
                    "agents": [
                        {
                            "name": "Demo",
                            "command": "demo acp",
                            "acp_extensions": ["not-valid"],
                        }
                    ]
                }
            }
        )


def test_embedded_acp_agent_ignores_acp_extensions(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from omnigent.runtime.workflow import _build_acp_spawn_env
    from omnigent.spec.types import AgentSpec, ExecutorSpec, LLMConfig

    monkeypatch.setenv("OMNIGENT_CONFIG_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "acp": {
                    "agents": [
                        {
                            "name": "Demo",
                            "command": "demo acp",
                            "acp_extensions": ["com.example/demo@1"],
                            "standard_subagents": False,
                        }
                    ]
                }
            }
        )
    )
    host_spec = AgentSpec(
        spec_version=1,
        name="demo",
        instructions="test",
        executor=ExecutorSpec(type="omnigent", config={"harness": "acp:demo"}),
        llm=LLMConfig(model="placeholder"),
    )
    host_env = _build_acp_spawn_env(host_spec)
    assert host_env["HARNESS_ACP_EXTENSIONS"] == "com.example/demo@1"
    assert host_env["HARNESS_ACP_STANDARD_SUBAGENTS"] == "0"

    embedded_spec = AgentSpec(
        spec_version=1,
        name="demo",
        instructions="test",
        executor=ExecutorSpec(
            type="omnigent",
            config={
                "harness": "acp:demo",
                "acp_agent": {
                    "name": "Embedded",
                    "command": "embedded acp",
                    "acp_extensions": ["com.example/demo@1"],
                },
            },
        ),
        llm=LLMConfig(model="placeholder"),
    )
    embedded_env = _build_acp_spawn_env(embedded_spec)
    assert "HARNESS_ACP_EXTENSIONS" not in embedded_env


def test_legacy_acp_extension_is_ignored_and_dropped_on_save() -> None:
    """Old vendor selectors do not change generic ACP configuration."""
    parsed = acp_agents(
        {
            "acp": {
                "agents": [
                    {
                        "name": "Gemini CLI",
                        "command": "gemini --experimental-acp",
                        "extension": "gemini",
                    }
                ]
            }
        }
    )

    assert [(entry.slug, entry.command) for entry in parsed] == [
        ("gemini-cli", "gemini --experimental-acp")
    ]
    saved = acp_agents_settings(parsed)
    assert saved == {
        "acp": {"agents": [{"name": "Gemini CLI", "command": "gemini --experimental-acp"}]}
    }
    reloaded = acp_agents(yaml.safe_load(yaml.safe_dump(saved)))
    assert [(entry.slug, entry.command) for entry in reloaded] == [
        ("gemini-cli", "gemini --experimental-acp")
    ]


def test_env_passthrough_parses_and_round_trips() -> None:
    """Declared names survive parse → persist, so the config is stable."""
    entries = acp_agents(
        {
            "acp": {
                "agents": [
                    {
                        "name": "Grok Build",
                        "command": "grok agent stdio",
                        "env_passthrough": ["XAI_API_KEY", "XAI_API_KEY", " GROK_TOKEN "],
                    },
                    {"name": "Goose", "command": "goose acp"},
                ]
            }
        }
    )

    # De-duplicated, trimmed, order preserved; absent → empty.
    assert entries[0].env_passthrough == ("XAI_API_KEY", "GROK_TOKEN")
    assert entries[1].env_passthrough == ()
    assert acp_agents_settings(entries) == {
        "acp": {
            "agents": [
                {
                    "name": "Grok Build",
                    "command": "grok agent stdio",
                    "env_passthrough": ["XAI_API_KEY", "GROK_TOKEN"],
                },
                {"name": "Goose", "command": "goose acp"},
            ]
        }
    }


def test_env_passthrough_accepts_a_bare_string() -> None:
    entries = acp_agents(
        {"acp": {"agents": [{"name": "A", "command": "a", "env_passthrough": "XAI_API_KEY"}]}}
    )
    assert entries[0].env_passthrough == ("XAI_API_KEY",)


def test_env_passthrough_rejects_a_value_instead_of_a_name() -> None:
    """``NAME=secret`` would put a credential in plaintext and not reach the agent."""
    with pytest.raises(ValueError, match="NAMES, not values"):
        acp_agents(
            {
                "acp": {
                    "agents": [
                        {"name": "A", "command": "a", "env_passthrough": ["XAI_API_KEY=sk-secret"]}
                    ]
                }
            }
        )


@pytest.mark.parametrize("value", [5, {"a": 1}, [""], [None]])
def test_env_passthrough_rejects_non_names(value: object) -> None:
    with pytest.raises(ValueError, match="env_passthrough"):
        acp_agents({"acp": {"agents": [{"name": "A", "command": "a", "env_passthrough": value}]}})


def test_shadowed_builtin_acp_rows_matches_row_ids_only() -> None:
    """Only a slug equal to a row id shadows it — an alias-shaped name does not.

    "Grok" slugifies onto the ``grok`` row id, so the two name the same harness
    and the row is dropped in favor of the user's command. "Grok Build" slugifies
    to ``grok-build``, which is a *different* harness id from the ``grok`` row
    (the ``acp:`` prefix survives canonicalization), so both stay addressable.

    "Devin" is the negative case that used to be the positive one: Devin's ACP
    row is keyed ``devin-acp`` now (the bare spelling belongs to the native
    ``devin-native`` wrap), so a configured agent named "Devin" shadows nothing.
    """
    entries = acp_agents(
        {
            "acp": {
                "agents": [
                    {"name": "Grok", "command": "grok agent stdio"},
                    {"name": "Grok Build", "command": "grok agent stdio"},
                    {"name": "Devin", "command": "devin acp --model swe-2-medium"},
                    {"name": "Gemini CLI", "command": "gemini --experimental-acp"},
                ]
            }
        }
    )
    assert [e.slug for e in entries] == ["grok", "grok-build", "devin", "gemini-cli"]
    assert shadowed_builtin_acp_rows(entries) == {"grok"}


def test_shadowed_builtin_acp_rows_empty_without_config() -> None:
    """No configured agents → no rows suppressed (the common case)."""
    assert shadowed_builtin_acp_rows([]) == frozenset()
