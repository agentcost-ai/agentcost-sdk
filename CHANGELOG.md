# Changelog

All notable changes to the `agentcost` Python SDK.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

## [0.4.3] - 2026-12-26

### Fixed
- A project's hard budget cap now always applies. A guardrail set to observe,
  warn or switch models could let a call through after the monthly budget was
  spent. Once the cap is reached, only the budget's fallback model can let
  calls continue, and a call whose model cannot be switched is stopped.
- The cost-per-run check uses the fallback model's price when a call is
  switched to it.
- Coding-agent sync no longer misses calls when two log writes share one
  filesystem timestamp, and Antigravity calls are no longer resent after a
  SQLite WAL checkpoint.
- Gemini async calls are recognised correctly on Python 3.11 when the caller
  is a closure.

### Changed
- Examples and docstrings use the project UUID for `project_id`. The display
  name cannot be used as the project ID.

## [0.4.2] - 2026-12-11

### Fixed
- OpenAI calls made through `with_raw_response` or `with_streaming_response`
  are now recorded with their real token usage. `create()` returns the HTTP
  response unread in that mode, so the call was recorded before its body was
  parsed, with no usage. The OpenAI Agents SDK streams this way, so every
  `Runner.run_streamed` run was recorded at $0. The call is now recorded when
  the caller parses the response (a stream, when it is consumed). Calls made
  through LangChain are still recorded once.

## [0.4.1] - 2026-12-04

### Added
- Offline fallback prices for current models: `gpt-5.6`, `gpt-5.5`,
  `gpt-5.4-mini`, `gpt-5.4-nano`, `claude-opus-5`, `claude-sonnet-5-5`,
  `claude-haiku-5-5`, `gemini-3.5-flash`, `gemini-3.1-pro-preview`,
  `deepseek-v4-pro` and `deepseek-v4-flash`. In `local_mode`, or before the
  live price list has loaded, these were costed at $0.00. Older models stay
  listed so calls to them are still priced.

### Changed
- `agentcost analyze` prices against `gpt-5.5` by default (was `gpt-4o`,
  which OpenAI retires on January 14, 2027).
- README and docstring examples use current models.

## [0.4.0] - 2026-11-30

### Added
- **Runtime limits.** The project's guardrails and budget are applied before
  each call, in this process, from a policy held in memory and refreshed every
  minute (`agentcost/limits.py`). Each guardrail's mode decides what a breaking
  call does: `observe` (runs, recorded), `warn` (runs, one warning per agent
  and rule), `block` (raises `agentcost.LimitReached` before anything is
  sent), or `downgrade` (sent to the guardrail's fallback model). Applies to
  OpenAI, Anthropic and Gemini calls, sync, async and streamed. LangChain
  calls can be stopped but not switched; a switch there becomes a warning.
- Checked before each call: a paused agent (always refused), the allowed
  models, the budget hard cap (refused, or switched to the budget's fallback
  model), and the per-run cost limit, from the run's recorded spend plus an
  estimate for this call.
- Checked in `track_costs.tool(...)`, before the tool runs: allowed tools,
  read-only (write-tagged tools) and tool calls per run. A tool has no cheaper
  model, so `downgrade` stops it.
- Every decision travels in the call's event as `metadata.limit_decision`; a
  refused call or a tool decision is sent as a record of its own, which the
  server stores as a decision, never as usage.
- The tools a request offers the model are reported by name, once per new
  set, so a guardrail can cover a tool before it first runs.
- The policy is fetched with `If-None-Match`, by the SDK and by
  `agentcost sync`; an unchanged policy costs a 304 with no body.
- `init(limits=False)` turns it off. It is off in `local_mode`. Existing
  guardrails start in `observe`, so upgrading changes no call until a mode is
  chosen in the dashboard. With no current policy (never fetched, or older
  than a day) calls are allowed, unless the project fails closed.
- Coding-agent gate: follows each guardrail's mode. `block` and `downgrade`
  refuse (a coding agent's model cannot be switched from outside), `warn`
  lets the call run and shows the reason in Claude Code, `observe` lets it
  run. A policy without modes, from an older server, still refuses every
  breach. An agent paused in the dashboard has its prompts and tools refused.
- Coding-agent gate: every decision is kept locally and sent with the next
  `agentcost sync`, so the dashboard shows what was stopped on each machine.
  Refusals are kept every time; observations and warnings once per session,
  rule and action. A failed send is retried without being counted twice.

## [0.3.2] - 2026-11-30

### Added
- **Idempotency key on every event.** Each intercepted call (OpenAI,
  Anthropic, Gemini, LangChain) now carries a UUID `event_id`, minted once when
  the event is created. Retries of the same batch resend the same ids, so a
  batch the server stored but whose response was lost (timeout, 502) is
  reported back as a duplicate instead of being billed twice. A caller-supplied
  `event_id` is kept.
- **OpenAI-compatible gateways.** OpenAI events record, in `metadata`:
  `response_model` (the model the endpoint reported serving; the requested
  `model` is still the priced field), `response_id` (the endpoint's id for the
  call, for reconciling against a gateway console), and `gateway_host` (the
  base_url host, only when it is not `api.openai.com`; host only, never the
  path).
- **`metadata.usage_source`** on OpenAI events: `response` (counts from the
  endpoint's usage object), `estimated` (streamed call whose output tokens were
  counted locally because no usage arrived; input tokens are 0 unless the
  endpoint reported them), or `missing` (no usage at all; the zero counts are
  placeholders, not zero usage). Previously all three looked identical.

### Changed
- **`stream_options` fallback.** When the SDK has injected
  `stream_options.include_usage` and the endpoint refuses it, the call is resent
  once without it. This used to require the error text to name
  `stream_options`; a 400/422 that rejects an "unsupported/unknown/extra field
  or parameter" now qualifies too. Rate limits, auth and server errors are
  never resent. Such events carry `metadata.stream_options_rejected: true`.
  Options the caller set themselves are never removed.
- Interceptor-written metadata keys (`usage_source`, `response_model`,
  `response_id`, `gateway_host`, `stream_options_rejected`) take precedence over
  caller metadata of the same name.

### Fixed
- **A rotated API key works after one `agentcost connect`.** The key saved by
  `agentcost connect` now wins over `AGENTCOST_API_KEY`. Before, a variable left
  set for the Python SDK (often for another project) replaced the saved key at
  sync time, so the CLI sent one project's id with another project's key and
  every sync was refused with HTTP 403. The variable is still used when no key
  is saved, and by `connect` when `--api-key` is not given.
- **`agentcost sync` says why usage was refused and how to fix it.** A rejected
  key (HTTP 401, typically after the key was regenerated in the dashboard) or a
  key from another project (HTTP 403) now prints the cause and the one command
  that fixes it, `agentcost connect <agent> --api-key <new key>`, instead of a
  hint about `track_costs.init()`. Unsent usage is kept for the next sync.
- **`agentcost status`** shows which key a machine uses (first and last
  characters) and warns when `AGENTCOST_API_KEY` holds a different one.

## [0.3.1] - 2026-10-12

### Added
- **Session names.** `agentcost connect <agent> --session-names` also sends the
  title Claude Code gives each chat and the thread name Codex gives each thread,
  so sessions and runs are listed by name. Off by default: a title summarises
  what was asked, which makes it the one piece of conversation content AgentCost
  can send. Names are sent once per title and separately from usage, so chats
  that were synced before the option was turned on get their names too. Needs a
  backend that accepts `sessions` on `/v1/events/batch`.

## [0.3.0] - 2026-10-12

### Added
- **Claude Code and Codex tracking.** `agentcost connect claude-code` (or
  `codex`) reads the session logs those agents already keep and sends each model
  call as an ordinary event: a session is the run, the tool a call invoked is its
  `tool_name`, and subagents are their own agents. A hook syncs after every turn.
  `agentcost sync --dry-run` shows what would be sent without an API key.
- **Guardrails that block.** `agentcost connect <agent> --enforce` installs a
  gate that runs before every tool call and prompt in Claude Code and Codex and
  refuses what the project's guardrails or hard budget cap do not allow:
  undeclared tools, writes by a read-only agent, undeclared models, per-run
  tool-call and cost limits, and a spent budget. It answers in the hooks'
  structured form, so the model is told why. It decides locally from a policy
  the sync keeps current, never waits on the network, and allows the call
  whenever it cannot decide. Needs a backend that serves
  `GET /v1/guardrails/policy`.
- Codex tools are reported under the names Codex's hooks use (`Bash`,
  `apply_patch`), read out of the script Codex wraps each call in.
- A request the API refused or dropped in Claude Code is recorded as a failed
  call against the session's model, so error rate is real.
- One-hour prompt-cache writes are priced at twice the input rate, as Anthropic
  bills them, in local estimates and (with a current backend) on the server.
- The sync hook starts the sync in its own process and returns, so a turn is
  sent even when the agent exits immediately after it.
- `agentcost` with no arguments lists every command and its main flags.
- **Antigravity tracking, as an estimate.** `agentcost connect antigravity`
  reads the per-conversation databases Antigravity keeps. The format is
  undocumented, so events are marked `metadata.estimated`, carry no tool
  attribution, and are never used for enforcement. Antigravity has no hooks; it
  is synced whenever another connected agent syncs, or on a schedule.
- A Claude Code call is identified by its API request id, the same id Claude
  Code's OpenTelemetry export carries, so a machine reporting both through
  `agentcost connect` and through the backend's OTLP receiver is counted once.
- The sync hook now syncs every connected agent, not only the one that fired it.
- `agentcost status` and `agentcost disconnect`.
- Events from coding agents carry `metadata.billing` (`subscription` or `api`),
  so usage covered by a plan can be told apart from metered spend.

Only usage numbers, model names, tool names and ids are read. Prompt text,
replies, tool arguments and tool output are never sent or kept. The working
folder's name and branch are sent only with `--include-repo`.

## [0.2.2] - 2026-09-02

### Changed
- `track_costs.tool()` now works outside a `workflow()`: calls made inside it
  carry `tool_name` (and nothing else) so guardrail compliance can see the tool
  boundary without a declared run. Inside a workflow, behaviour is unchanged.

## [0.2.1] — 2026-08-15

All changes are additive: the public API is unchanged and the new event fields are
optional, so a backend older than this release ignores them rather than storing them.

### Fixed

- **Cost was overstated on cached prompts.** `cached_tokens` was read off the provider
  response and put on the event, but the backend schema silently dropped it, so the full
  prompt was priced at the standard input rate. Client-side estimates now apply cache
  rates too, and the backend stores and reprices them. Where a provider publishes no
  cache rate, cached tokens fall back to the standard input rate — never a guessed
  discount.

- **Anthropic cache accounting was wrong in shape.** Anthropic reports
  `cache_read_input_tokens` *alongside* `input_tokens` (which holds only the uncached
  remainder), the opposite of OpenAI, where cached tokens are a subset of the prompt
  count. `_usage_from` now normalises both to one convention: `input_tokens` is the whole
  prompt, `cached_tokens` is the part read from cache. Cache *writes* stay separate,
  because they are billed at a premium over standard input rather than a discount —
  folding them in would have the wrong sign.

### Added

- **Capability fingerprinting.** Each call now records what it exercised —
  `{"vision": true, "tools": true, "tool_count": 3, "structured_output": true}` — under
  the reserved metadata key `_ac_caps`. This is what lets the optimizer tell whether a
  cheaper model would still serve the workload; without it, requirements resolved to
  unknown and unsafe downgrades could be suggested.

  **Booleans and counts only.** No prompt text, no tool definitions, no image data. The
  privacy posture is unchanged: nothing leaves the process that did not before. Omitted
  entirely when a call used none of these, so ordinary calls add no bytes. Written after
  caller metadata so a user's own keys can never be clobbered.

  Covers OpenAI, Anthropic, Gemini and their streaming paths. Gemini's nested `config`
  is flattened first, since tools and response schema live there rather than beside
  `contents`; Gemini image parts (`parts`, `inline_data`/`file_data`, PIL images passed
  directly) are detected alongside the OpenAI and Anthropic content shapes.

- **Trace inheritance from the environment, on every event.** A process that wraps an
  agent — a policy layer, an orchestrator, a CI job — exports `AGENTCOST_TRACE_ID`
  (and optionally `AGENTCOST_WORKFLOW`) and every event this SDK emits carries that run
  id, whether or not the agent uses `workflow()`. Inside `workflow()` the same
  environment id becomes the trace id unless an explicit `trace_id` argument is given;
  an active workflow always beats the environment. Ids are capped at 64 characters to
  match the backend column.

- `calculate_cost()` accepts `cached_tokens` and `cache_write_tokens`.

### Changed

- `anthropic_interceptor._usage_from()` returns a 4-tuple
  `(input, output, cache_read, cache_write)` instead of a 2-tuple. Internal, but noted
  because anything vendoring the module directly will need updating.

### Testing

- 26 new tests covering the fingerprint, environment inheritance, and — importantly —
  end-to-end interceptor enrichment: driving the real interceptors against fake provider
  clients and asserting on the emitted event. The unit tests alone could not prove the
  wiring, and a fingerprint computed but never attached would have passed them.

---

## [0.2.0] — 2026-08-11

- Workflow tracing with step-level cost attribution
- Pre-deployment cost analysis and loop detection via `agentcost analyze`
- Gemini (Google Gen AI) interceptor
