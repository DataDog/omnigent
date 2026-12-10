"""ACP extension negotiation, offer/ack verification, and continuity guard."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from omnigent.acp_extensions import (
    EXTENSION_RELAY_FEATURE,
    RELAY_API_VERSION,
    RELAY_META_KEY,
    NamespaceGrant,
    intersect,
    parse_acp_extensions,
    to_grants,
)


class AcpExtensionError(RuntimeError):
    """Stable-code failure raised during ACP extension negotiation or continuity checks."""

    def __init__(
        self,
        code: str,
        message: str,
        remediation: str | None = None,
        diagnostics: Mapping[str, Any] | None = None,
    ) -> None:
        from omnigent.inner.acp_diagnostics import sanitize_acp_diagnostics_dict

        super().__init__(message)
        self.code = code
        self.remediation = remediation
        self.diagnostics: dict[str, Any] | None = (
            sanitize_acp_diagnostics_dict(diagnostics) if diagnostics is not None else None
        )


@dataclass(frozen=True)
class SessionExtensionPolicy:
    """Negotiation policy for a single ACP session."""

    grants: tuple[NamespaceGrant, ...] = ()
    form_elicitation: bool = False
    observed: bool = False


def build_session_extension_policy(
    *,
    requested: Sequence[str],
    allowed: Sequence[str],
    observed: bool,
    report_features: Sequence[str] | None,
) -> SessionExtensionPolicy:
    """Validate requested extensions against host config and relay features."""
    try:
        parsed_requested = parse_acp_extensions(list(requested)) if requested else ()
    except ValueError as exc:
        raise AcpExtensionError(
            "acp_extension_not_permitted",
            f"Invalid ACP extension request: {exc}",
        ) from exc
    if parsed_requested:
        granted = intersect(parsed_requested, allowed)
        if len(granted) != len(parsed_requested):
            missing = [entry for entry in parsed_requested if entry not in granted]
            raise AcpExtensionError(
                "acp_extension_not_permitted",
                "Requested ACP extensions are not permitted by host agent config: "
                + ", ".join(missing),
                remediation="Configure acp_extensions on the host ACP agent entry and restart.",
            )
        if report_features is None or EXTENSION_RELAY_FEATURE not in report_features:
            raise AcpExtensionError(
                "acp_extension_relay_unavailable",
                "ACP extension relay is unavailable on this server or runner.",
                remediation="Ensure the server supports ACP extension relay v1 and is enabled.",
            )
        return SessionExtensionPolicy(
            grants=to_grants(granted),
            form_elicitation=True,
            observed=True,
        )
    return SessionExtensionPolicy(grants=(), form_elicitation=False, observed=observed)


def initialize_capability_additions(policy: SessionExtensionPolicy | None) -> dict[str, Any]:
    """Build additive ``initialize.params.clientCapabilities`` entries for opted sessions."""
    if policy is None or not policy.grants:
        return {}
    return {
        "elicitation": {"form": {}},
        "_meta": {
            RELAY_META_KEY: {
                "v": RELAY_API_VERSION,
                "namespaces": {grant.namespace: list(grant.majors) for grant in policy.grants},
            }
        },
    }


def check_ack(
    initialize_result: object,
    policy: SessionExtensionPolicy | None,
) -> dict[str, dict[str, Any]]:
    """Verify ``initialize.result.agentCapabilities._meta`` acks every granted namespace."""
    if policy is None or not policy.grants:
        return {}
    agent_caps = (
        initialize_result.get("agentCapabilities")
        if isinstance(initialize_result, Mapping)
        else None
    )
    meta = agent_caps.get("_meta") if isinstance(agent_caps, Mapping) else None
    negotiation: dict[str, dict[str, Any]] = {}
    for grant in policy.grants:
        entry = meta.get(grant.namespace) if isinstance(meta, Mapping) else None
        if not isinstance(entry, Mapping):
            raise AcpExtensionError(
                "acp_extension_not_acknowledged",
                f"ACP agent did not acknowledge extension namespace {grant.namespace!r}.",
                remediation="Update the ACP agent or remove acp_extensions from the session.",
            )
        version = entry.get("version")
        if (
            not isinstance(version, int)
            or isinstance(version, bool)
            or version not in grant.majors
        ):
            raise AcpExtensionError(
                "acp_extension_not_acknowledged",
                f"ACP agent acknowledged unsupported version {version!r} for "
                f"namespace {grant.namespace!r} (offered {list(grant.majors)}).",
                remediation="Update the ACP agent or remove acp_extensions from the session.",
            )
        raw_features = entry.get("features", [])
        if not isinstance(raw_features, list) or not all(
            isinstance(feature, str) for feature in raw_features
        ):
            raise AcpExtensionError(
                "acp_extension_not_acknowledged",
                f"ACP agent returned malformed features for namespace {grant.namespace!r}.",
                remediation="Update the ACP agent or remove acp_extensions from the session.",
            )
        negotiation[grant.namespace] = {
            "offered": list(grant.majors),
            "acked": version,
            "features": list(raw_features),
        }
    return negotiation


def require_session_continuity(
    sink: object,
    policy: SessionExtensionPolicy | None,
    *,
    resume_session_id: str | None = None,
) -> None:
    """Refuse starting a second native epoch for an opted session once an epoch was bound."""
    if policy is None or not policy.grants:
        return
    has_bound_epoch = getattr(sink, "has_bound_epoch", None) if sink is not None else None
    if resume_session_id or (callable(has_bound_epoch) and has_bound_epoch()):
        raise AcpExtensionError(
            "acp_extension_session_lost",
            "ACP extension session ended and cannot start a fresh native epoch.",
            remediation=None,
        )


def should_preserve_opted_session(
    policy: SessionExtensionPolicy | None,
    error_msg: str,
    proc: Any,
    reader_task: Any,
) -> bool:
    """Return True when an opted session hit a prompt error with its process still alive."""
    return (
        bool(policy and policy.grants)
        and "Session not found" not in error_msg
        and proc is not None
        and proc.returncode is None
        and reader_task is not None
        and not reader_task.done()
    )


async def journal_extension_negotiation(
    port: Any,
    policy: SessionExtensionPolicy | None,
    negotiation: dict[str, dict[str, Any]] | None,
) -> None:
    """Journal ``extension_negotiation`` as the first root observation patch after bind."""
    if policy is None or not policy.grants or negotiation is None:
        return
    if not port.report_identity_ready():
        raise AcpExtensionError(
            "acp_extension_delivery_failed",
            "Cannot journal ACP extension negotiation without bound report identity.",
            remediation="Start a new session.",
        )
    observation: dict[str, Any] = {"extension_negotiation": negotiation}
    prompt_caps = getattr(port, "_prompt_capabilities", None)
    to_obs = getattr(prompt_caps, "to_observation_dict", None)
    if callable(to_obs):
        observation["prompt_capabilities"] = to_obs()
    try:
        await port.append_root_observation(observation, latch_on_failure=True)
    except Exception as exc:
        raise AcpExtensionError(
            "acp_extension_delivery_failed",
            f"Failed to journal ACP extension negotiation: {exc}",
            remediation="Start a new session.",
        ) from exc


def configure_adapter_acp_extensions(
    executor: Any,
    *,
    requested: Sequence[str] | None,
    observed: bool,
    report_features: Sequence[str] | None,
    journal: Any,
) -> None:
    """Enable ACP session extensions and bind the report journal before initialization."""
    if not requested and not observed:
        return
    if (
        getattr(executor, "_initialized", False)
        or getattr(executor, "_session_id", None) is not None
    ):
        return
    enable = getattr(executor, "enable_session_extensions", None)
    if not callable(enable):
        return
    effective_features = report_features if journal is not None else None
    policy = enable(
        requested=requested or (),
        observed=observed and journal is not None,
        report_features=effective_features,
    )
    if (
        getattr(policy, "observed", False)
        and journal is not None
        and getattr(executor, "_session_report_sink", None) is not journal
    ):
        executor.set_session_report_sink(journal)
