# ACP Extension Hook Inventory

This file lists every `# acp-ext:` hook in upstream Omnigent files together
with its anchor function, tag count, and per-file diff budget (added + removed
lines relative to the merge base, excluding `[upstream-fix]` commits).

Run `uv run --no-sync python scripts/fork/check_acp_ext_hooks.py` to verify
that tags and diff budgets match this inventory after edits or rebases.

## Upstream Hook Table

Budgets are effort-wide caps for VIT-2220 owned by the I2 branch; other pieces update only the Tags and Anchors columns.

| File | Budget | Tags | Anchors / Features |
|---|---:|---:|---|
| `omnigent/db/db_models.py` | 10 | 1 | `SqlHost.acp_extensions` (`host-report`) |
| `omnigent/entities/conversation.py` | 15 | 2 | `MessageData.acp_meta` + 8 KiB canonical JSON validator (`prompt-meta`) |
| `omnigent/errors.py` | 25 | 2 | `ErrorCode` enum + HTTP/category/impact/phase maps (`error-codes`) |
| `omnigent/host/connect.py` | 25 | 10 | `_acp_extensions`, `_probe_acp_extensions`, hello + readiness (`host-report`), idle-timeout passthrough (`idle-exemption`) |
| `omnigent/host/frames.py` | 30 | 7 | `HostHelloFrame`, `HostHarnessReadinessFrame`, encode/decode (`host-report`) |
| `omnigent/inner/acp_executor.py` | 320 | 66 | `AcpAgentConfig` (`config`), sink decoupling (`sink-decouple`), `AcpClientPort` (`port`), `enable_session_extensions`/offer/ack/journal/error mapping (`negotiation`), continuity guard/hardening/resume (`continuity`), reader-dispatch router and fatal relay error mapping (`reader-dispatch`, `relay`), config options (`config-options`), root text delta identity (`message-identity`), `session/prompt` `_meta` merge (`prompt-meta`), mid-turn queued messages (`midturn-queue`), prompt capabilities and opted prompt block translation (`prompt-blocks`) |
| `omnigent/inner/acp_harness.py` | 20 | 3 | `HARNESS_ACP_EXTENSIONS` + `HARNESS_ACP_STANDARD_SUBAGENTS` (`harness-env`) |
| `omnigent/inner/executor.py` | 10 | 4 | `TextChunk.message_id` and `TextChunk.meta` additive defaults (`message-identity`), `EnqueueOutcome` return annotation on `enqueue_session_message` (`midturn-queue`) |
| `omnigent/onboarding/acp_auth.py` | 25 | 4 | `AcpAgentEntry` fields, parse, write-back (`config`, `config-parse`, `config-write-back`) |
| `omnigent/runner/app.py` | 60 | 27 | `/v1/info` relay probe + feature strip (`relay-probe`), private key strip/cache/recovery/cancel-grace/opted report fallback + deadline-bounded transport retry (`session-settings`), elicitation reconnect ledger (`elicitation-ledger`), live config option forward (`config-options`), `_history_message_from_body` `acp_meta` passthrough (`prompt-meta`), opted-session idle lease (`idle-exemption`) |
| `omnigent/runner/session_history.py` | 15 | 1 | `_convert_raw_items_to_input` `acp_meta` passthrough on reload/retry (`prompt-meta`) |
| `omnigent/runtime/harnesses/_executor_adapter.py` | 100 | 17 | `standard_subagents` gate (`sink-decouple`), relay feature (`relay-feature`), extension setup (`negotiation`), continuity guard/resume/capabilities (`continuity`), opted `TurnComplete` forward barrier (`forward-barrier`), config options (`config-options`), `OutputTextDeltaEvent` identity passthrough (`message-identity`), initiating user `acp_meta` passthrough (`prompt-meta`), mid-turn queued message delivery scope (`midturn-queue`), poll state + relay activity count (`idle-exemption`) |
| `omnigent/runtime/harnesses/_scaffold.py` | 80 | 12 | `MessageEvent.to_create_request` private keys (`session-settings`, `midturn-queue`), `AcpConfigOptionEvent` dispatch (`config-options`), report long-poll retirement/relay wakeups (`idle-exemption`) |
| `omnigent/runtime/harnesses/session_reports.py` | 15 | 2 | `SessionReportJournal.bound_epoch` / `has_bound_epoch` (`continuity`) |
| `omnigent/runtime/inflight_text.py` | 35 | 7 | Route ACP vs legacy index-less deltas and replay ordered identity segments (`message-identity`) |
| `omnigent/runtime/pending_elicitations.py` | 10 | 2 | `record_publish` ACP form elicitation opened/settled counters (`metrics`) |
| `omnigent/runtime/workflow.py` | 10 | 1 | `_resolve_acp_spawn_env` (`spawn-env`) |
| `omnigent/server/app.py` | 15 | 9 | `ServerInfoResponse` + `/v1/info` `acp_extension_relay_version` (`info`), ACP config options router mount (`config-options`), opted-ACP tunnel/grace tracking and quick-reconnect idle settlement (`session-settings`) |
| `omnigent/server/routes/_sessions/helpers.py` | 15 | 5 | Multipart metadata 400 mapping and atomic persistence forwarding (`session-settings`) |
| `omnigent/server/routes/_sessions/orchestration.py` | 40 | 13 | Create validation/atomic persistence, runner private keys (`session-settings`), snapshot filter (`observation-projection`), index-less delta accumulation (`message-identity`), B10 turn failure observer (`metrics`) |
| `omnigent/server/routes/builtin_agents.py` | 15 | 2 | `AgentObject.acp_extensions` (`agent-object`) |
| `omnigent/server/routes/host_tunnel.py` | 15 | 3 | Persist/update host-reported `acp_extensions` (`host-report`) |
| `omnigent/server/routes/hosts.py` | 10 | 2 | Expose `acp_extensions` on `/v1/hosts` when present (`host-report`) |
| `omnigent/server/routes/sessions/routes_core.py` | 15 | 4 | JSON/multipart create 400 validation mapping and atomic persistence (`session-settings`) |
| `omnigent/server/routes/sessions/routes_events.py` | 25 | 2 | Root-only opted-namespace `observation.patch` SSE publication and metrics (`sse-event`), root `observation.patch` live `session.acp_config_options` SSE publish (`config-options`) |
| `omnigent/server/runner_session_init.py` | 10 | 1 | Attach persisted ACP session settings on runner session init/recovery (`session-settings`) |
| `omnigent/server/schemas.py` | 100 | 16 | `AgentObject` (`agent-object`), create/private attrs (`session-settings`, `midturn-queue`), `AcpSessionObservation` (`observation-schema`), `SessionAcpExtensionEvent` (`sse-event`), `SessionAcpConfigOptionsEvent` (`config-options`), `OutputTextDeltaEvent.acp_meta` (`message-identity`), `SessionMessageItem.acp_meta` + `SessionEventInput.reject_framework_blocks` (`prompt-meta`) |
| `omnigent/stores/conversation_store/__init__.py` | 20 | 5 | `get_acp_session_settings`, `get_latest_root_acp_session_id`, `merge_acp_config_desired`, and atomic create `acp_session_settings` base hooks (`session-settings`, `config-options`) |
| `omnigent/stores/conversation_store/sqlalchemy_store.py` | 65 | 21 | Private `session_state` atomic create/isolation + root session lookup + settlement-token clear on live status (`session-settings`), `_acp_observation_dict` (`observation-projection`), per-key extension CAS and `extensions_applied` (`relay`) |
| `omnigent/stores/host_store.py` | 30 | 18 | `Host.acp_extensions` read/write/readiness preserve (`host-report`) |

## New Modules (No Line Budget)

- `omnigent/acp_extensions.py`
- `omnigent/inner/acp_port.py`
- `omnigent/inner/acp_negotiation.py`
- `omnigent/inner/acp_config_options.py`
- `omnigent/server/acp_config_option_events.py`
- `omnigent/inner/acp_text_identity.py`
- `omnigent/server/acp_session_settings.py`
- `omnigent/server/routes/sessions/routes_acp.py`
- `omnigent/db/migrations/versions/c2d4e6f8a0b2_add_acp_extensions_to_hosts.py`
- `omnigent/inner/acp_extension_relay.py`
- `omnigent/server/acp_observation_events.py`
- `omnigent/runtime/harnesses/report_barrier.py`
- `omnigent/inner/acp_elicitation_bridge.py`
- `omnigent/inner/acp_midturn_queue.py`
- `omnigent/runner/acp_elicitation_ledger.py`
- `omnigent/server/acp_extension_metrics.py`
- `omnigent/runner/acp_extension_idle.py`
- `omnigent/inner/acp_prompt_blocks.py`
- `omnigent/inner/acp_resume.py`
- `omnigent/runner/acp_resume_support.py`
