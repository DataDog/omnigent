"""Tests for ExecutorAdapter ACP extension gating, capability features, and continuity guard."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from omnigent.acp_extensions import EXTENSION_RELAY_FEATURE
from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
from omnigent.inner.acp_negotiation import AcpExtensionError, configure_adapter_acp_extensions
from omnigent.inner.acp_standard_subagents import ACTION_FEATURES, REPORT_FEATURES
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter, InnerExecutorError
from omnigent.runtime.harnesses._scaffold import MessageEvent, TurnContext
from omnigent.runtime.harnesses.session_reports import SessionReportJournal


@pytest.mark.asyncio
async def test_session_report_capabilities_relay_feature_only_when_configured(
    tmp_path: Path,
) -> None:
    # Default agent without acp_extensions MUST NOT advertise EXTENSION_RELAY_FEATURE (10-M2).
    default_adapter = ExecutorAdapter(
        lambda: AcpExecutor(AcpAgentConfig(command="demo acp"), cwd=str(tmp_path)),
        harness_label="ACP",
        session_report_protocol="acp-session-reports",
        session_report_server_identity="srv-1",
        session_report_subscriber_generation="sub-1",
        session_report_root=tmp_path / "default_reports",
    )
    default_journal = SessionReportJournal(
        "conv_default",
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / "default_reports",
    )
    default_journal.acquire_owner()
    default_adapter._session_report_journal = default_journal
    default_adapter._session_report_conversation_id = "conv_default"
    default_adapter._executor = default_adapter._executor_factory()
    default_caps = await default_adapter.session_report_capabilities("conv_default")
    assert default_caps is not None
    assert EXTENSION_RELAY_FEATURE not in default_caps["features"]

    # Agent with acp_extensions advertises EXTENSION_RELAY_FEATURE.
    ext_adapter = ExecutorAdapter(
        lambda: AcpExecutor(
            AcpAgentConfig(
                command="demo acp",
                acp_extensions=("com.example/demo@1",),
                standard_subagents=False,
            ),
            cwd=str(tmp_path),
        ),
        harness_label="ACP",
        session_report_protocol="acp-session-reports",
        session_report_server_identity="srv-1",
        session_report_subscriber_generation="sub-1",
        session_report_root=tmp_path / "ext_reports",
    )
    ext_journal = SessionReportJournal(
        "conv_ext",
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / "ext_reports",
    )
    ext_journal.acquire_owner()
    ext_adapter._session_report_journal = ext_journal
    ext_adapter._session_report_conversation_id = "conv_ext"
    ext_adapter._executor = ext_adapter._executor_factory()
    ext_caps = await ext_adapter.session_report_capabilities("conv_ext")
    assert ext_caps is not None
    assert EXTENSION_RELAY_FEATURE in ext_caps["features"]


def test_configure_adapter_paths_primary_secondary_and_errors(tmp_path: Path) -> None:
    journal = SessionReportJournal(
        "conv_adapt",
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / "journal",
    )
    journal.acquire_owner()

    # Primary CCR-3 path: relay opted + standard_subagents=False.
    ex_primary = AcpExecutor(
        AcpAgentConfig(
            command="demo acp",
            acp_extensions=("com.example/demo@1",),
            standard_subagents=False,
        ),
        cwd=str(tmp_path),
    )
    configure_adapter_acp_extensions(
        ex_primary,
        requested=("com.example/demo@1",),
        observed=True,
        report_features=(*REPORT_FEATURES, EXTENSION_RELAY_FEATURE),
        journal=journal,
    )
    assert ex_primary._standard_subagents_enabled is False
    assert ex_primary._session_reports_enabled is True
    assert ex_primary._session_report_sink is journal

    # Secondary path: relay opted + standard_subagents=True.
    ex_secondary = AcpExecutor(
        AcpAgentConfig(
            command="demo acp",
            acp_extensions=("com.example/demo@1",),
            standard_subagents=True,
        ),
        cwd=str(tmp_path),
    )
    ex_secondary.enable_standard_subagents(
        report_features=REPORT_FEATURES, action_features=ACTION_FEATURES
    )
    configure_adapter_acp_extensions(
        ex_secondary,
        requested=("com.example/demo@1",),
        observed=True,
        report_features=(*REPORT_FEATURES, EXTENSION_RELAY_FEATURE),
        journal=journal,
    )
    assert ex_secondary._standard_subagents_enabled is True
    assert ex_secondary._session_reports_enabled is True

    # Not permitted when config lacks grant.
    ex_ungranted = AcpExecutor(AcpAgentConfig(command="demo acp"), cwd=str(tmp_path))
    with pytest.raises(AcpExtensionError) as not_perm:
        configure_adapter_acp_extensions(
            ex_ungranted,
            requested=("com.example/demo@1",),
            observed=True,
            report_features=(*REPORT_FEATURES, EXTENSION_RELAY_FEATURE),
            journal=journal,
        )
    assert not_perm.value.code == "acp_extension_not_permitted"

    # Relay unavailable when report_features lacks EXTENSION_RELAY_FEATURE.
    ex_no_relay = AcpExecutor(
        AcpAgentConfig(command="demo acp", acp_extensions=("com.example/demo@1",)),
        cwd=str(tmp_path),
    )
    with pytest.raises(AcpExtensionError) as no_relay:
        configure_adapter_acp_extensions(
            ex_no_relay,
            requested=("com.example/demo@1",),
            observed=True,
            report_features=REPORT_FEATURES,
            journal=journal,
        )
    assert no_relay.value.code == "acp_extension_relay_unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize("pre_created_executor", [False, True])
async def test_continuity_guard_blocks_second_turn_through_adapter(
    tmp_path: Path, pre_created_executor: bool
) -> None:
    journal = SessionReportJournal(
        "conv_cont",
        server_identity="srv-1",
        subscriber_generation="sub-1",
        root=tmp_path / "journal_cont",
    )
    journal.acquire_owner()
    journal.begin_native_epoch("ep-1")
    journal.bind_native_session("ep-1", "native-1")

    factory_calls = 0

    def _factory() -> AcpExecutor:
        nonlocal factory_calls
        factory_calls += 1
        return AcpExecutor(
            AcpAgentConfig(command="demo acp", acp_extensions=("com.example/demo@1",)),
            cwd=str(tmp_path),
        )

    adapter = ExecutorAdapter(
        _factory,
        harness_label="ACP",
        session_report_protocol="acp-session-reports",
        session_report_server_identity="srv-1",
        session_report_subscriber_generation="sub-1",
        session_report_root=tmp_path / "journal_cont",
    )
    adapter._session_report_journal = journal
    adapter._session_report_conversation_id = "conv_cont"
    if pre_created_executor:
        # Simulates a restarted runner where on_startup constructed an unbound executor.
        adapter._executor = _factory()
        factory_calls = 0

    req = MessageEvent(
        type="message",
        role="user",
        content="turn 2",
        model="demo",
        _omnigent_acp_extensions=["com.example/demo@1"],
    ).to_create_request()
    ctx = TurnContext(
        response_id="resp_2",
        session_id="conv_cont",
        event_queue=asyncio.Queue(),
        cancelled=asyncio.Event(),
    )

    with pytest.raises(InnerExecutorError) as exc_info:
        await adapter.run_turn(req, ctx)

    assert exc_info.value.code == "acp_extension_session_lost"
    assert factory_calls == 0
