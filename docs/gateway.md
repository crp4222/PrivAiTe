# Agent CLI gateway (Claude Code, Codex in beta)

Gateway mode lets an agent CLI point its base URL at PrivAiTe. On the way out,
the request is scrubbed by the same engine and presets as the OpenAI-compatible
endpoints, tool-call arguments included, and whatever auth the CLI itself sends
is relayed verbatim upstream. On the way back, the real values are restored,
streaming included. It is opt-in and off by default: with `gateway.enabled:
false` the routes do not exist and nothing about the proxy changes.

**Status.** The Claude Code path (Anthropic Messages API: `/v1/messages` and
`/v1/messages/count_tokens`) is the validated path: it was exercised live end
to end against the real Anthropic API, and running with restore disabled proved
the provider only ever received placeholders, restore and streaming included.
The Codex path (OpenAI Responses API: `/v1/responses`) is **beta**: it passes
the same test suite, but the Responses protocol has more moving parts and this
path has had less live validation than Claude Code. Expect rough edges and
please report what you hit.

## How a request flows

```mermaid
sequenceDiagram
    participant CLI as Agent CLI (Claude Code, Codex)
    participant PVT as PrivAiTe gateway
    participant API as Provider API

    CLI->>PVT: request, with the CLI's own auth token
    Note over PVT: scrub at the single engine choke point<br/>message text, tool-call arguments, tool results
    PVT->>API: placeholders only, auth token relayed verbatim
    Note over API: the provider never sees the detected values
    API-->>PVT: response (streaming or not)
    Note over PVT: restore the real values, streaming included
    PVT-->>CLI: response with the real values back in place
```

In legacy mode, gateway routes carry the client's own provider credentials. PrivAiTe neither
injects nor validates any key there (`PRIVAITE_API_KEYS` applies to the
OpenAI-compatible endpoints only). The mapping between real values and
placeholders lives in memory for the length of the request, on your machine.

**Legacy native routes accept callers without a local credential.**
With `gateway.enabled: true`, `POST /v1/messages`, `POST /v1/messages/count_tokens`
and `POST /v1/responses` accept a request that carries no PrivAiTe key at all:
the auth middleware skips exactly those paths, because the only credential in
that request is the CLI's own upstream token and there is no PrivAiTe key in it
to verify. On top of that the server binds `0.0.0.0` by default (`server.host`)
and applies no rate limit of any kind (the only inbound guard is
`server.max_request_bytes`). So an exposed port plus gateway mode is an endpoint
that anyone who can reach it can drive, spending your provider quota and being
billed to whatever account the relayed token belongs to. Set
`server.host: "127.0.0.1"`, or keep the port off untrusted networks, before
enabling gateway mode anywhere but localhost.

`GET /v1/models` is the one shared path. The core proxy lists its own model
aliases there, and Codex refreshes its catalog from the same path with its own
provider token. In gateway mode a caller holding a valid PrivAiTe key gets
PrivAiTe's list; any other caller is relayed to the `openai_responses` upstream
with its own credentials, which the upstream then accepts or rejects, so a valid
PrivAiTe key is never sent to the provider. With `auth.enabled: false` no caller
can prove it holds a key, so in gateway mode the route always relays: keep auth
on, the default, if a client of the core proxy relies on that list.

## Access profiles

These options are available on the development branch. Select `gateway.mode` in the operator's YAML.

| Mode | Listener and admission | Upstream credentials |
|---|---|---|
| `legacy` (default) | The existing listener and open native routes | Forwarded from the CLI |
| `personal` | Numeric loopback, or a Unix socket in a directory owned by the server with mode 0700. The secure profiles default to 127.0.0.1 when the host is omitted. | Forwarded from the CLI |
| `enterprise` | A separate local key for each caller. A non-loopback listener requires TLS. | Forwarded independently of the local key |

Set `PRIVAITE_GATEWAY_KEYS` to comma-separated local keys, one per account. Send the key in `X-PrivAiTe-Key`. Both this header and the optional `X-PrivAiTe-Session` stay at the gateway, including on the model-catalog relay. A valid core bearer still selects the local catalog. A front end can authenticate its caller with mTLS and inject the corresponding local key. It must replace any client-supplied copy. For direct TLS set `server.tls_certfile`, `server.tls_keyfile` and optionally `server.tls_client_ca` to require a trusted client certificate as well as the key. A Unix-socket listener is selected with `server.uds`.

In the Docker image, personal mode listens on loopback only, so a published port does not reach it: run the container with host networking, or use enterprise mode with TLS. The image's health check probes `/ready` on port 8400 over HTTP, then over HTTPS without verifying the certificate, since it only reads a status on its own loopback. A listener that requires a client certificate (`server.tls_client_ca`), a Unix socket or another port needs its own health command (`--health-cmd`, or `healthcheck` in Compose).

```yaml
gateway:
  enabled: true
  mode: enterprise
  max_concurrent_requests: 16
  requests_per_minute: 120
  content_policy:
    system: sanitize
    instructions: sanitize
    tool_definitions: block_only
    opaque_content: reject
    unknown_fields: reject
  tenants:                            # optional named accounts
    support:
      key_env: SUPPORT_GATEWAY_KEY
      requests_per_minute: 60
pii:
  on_error: block
  block_entities: [CREDIT_CARD]
  detection_cache:
    enabled: true
    scope: segments
```

A named account can supply its own complete `content_policy`. Omit that section to inherit the gateway policy. A key must belong to exactly one account. A named account stays one caller whichever key presents it: its cache partition, quota and statistics follow the account name, while a key listed in `PRIVAITE_GATEWAY_KEYS` is its own caller. In enterprise mode `GET /stats` returns only the counters of the core key that asks: it never shows another key's or another account's activity. The rate limit is a sliding one-minute window per credential in enterprise mode, or per installation in personal mode. The concurrency limit covers the entire request, including streaming and body reads. In enterprise mode one caller holds at most `max_concurrent_requests_per_caller` of those slots (half the pool when unset; a named account can set its own `max_concurrent_requests`), so a single caller cannot keep the others out. Both profiles require one worker for consistent in-memory quotas and a positive body size limit. Excess traffic receives HTTP 429 before the body is buffered.

Secure relays use the configured protocol base URLs, require HTTPS except on numeric loopback, and refuse redirects. They do not read the process environment: `HTTPS_PROXY`, `HTTP_PROXY` and `NO_PROXY`, `SSL_CERT_FILE` and `SSL_CERT_DIR`, and `.netrc` are all ignored, and no setting replaces them. A host that reaches the provider only through a forward proxy, or through a TLS-inspecting proxy with a private CA, cannot use these profiles: every relayed request fails there, while legacy mode still honors the environment. A provider that stays silent for 600 seconds is cut off (HTTP 504 when the response had not started), because a stalled upstream would otherwise hold a concurrency slot forever. That is how long Claude Code waits for a request, and twice what Codex gives a silent stream. `gateway.upstream_read_timeout_seconds` changes the bound, and sets one in legacy mode, which has none by default. The default secure header list covers provider authorization, API version and beta negotiation, account ID, content negotiation and user agent. Operators can set `forward_headers` for additional protocol requirements. Supported query forms are `beta=true` and a numeric dotted `client_version`. The CLI disables Uvicorn access logs in the secure profiles. Provider relays log route and status, and authentication refusals log a fixed event. These lines, and admission refusals, are a record rather than diagnostics: they are written whatever `logging.level` is set to. A reverse proxy has its own logging configuration.

## Field policy

With the default policy, the coverage lists below describe the existing gateway. The stricter settings let an operator narrow the accepted protocol.

| Setting | Default | Other supported decisions |
|---|---|---|
| `system`, `instructions` | `block_only` | `sanitize` shares the request's reversible mapping with the messages. `reject` declines the field. |
| `tool_definitions` | `passthrough` | `block_only` checks schema keys and values against `pii.block_entities`. `reject` declines tool declarations. |
| `opaque_content` | `passthrough` | `reject` declines signed thinking, opaque Responses items, recognized binary parts and declared Base64 data URIs. |
| `unknown_fields` | `passthrough` | `reject` admits only the protocol fields, nested carriers and value shapes the strict adapter understands. |

A `block_only` field reaches the provider intact when it passes the operator's block list. Select `sanitize` for prompt pseudonymization. Strict mode understands ordinary messages, tool arguments and results, text sources, prompt variables, and common sampling options. New or unsupported provider features receive HTTP 400 before transmission. Tool inputs and outputs can contain application-defined JSON keys. Strict mode gates those keys against blocked entity types and scans their values. It also checks contiguous message text parts for detected spans crossing a part boundary. Encodings hidden inside ordinary prose and independent fragments across turns can still escape detection.

The HTTP Chat Completions endpoint also applies the configured field checks. With `unknown_fields: reject` it validates nested shapes, anonymizes user and metadata values, and keeps its existing system-message anonymization. `pii.passthrough.system_messages` and `pii.passthrough.tool_calls` keep their meaning there: what they name is relayed verbatim, after the same shape checks and the `block_entities` gate. It authenticates with the core bearer key and uses the configured LiteLLM provider. Named native-gateway keys and per-tenant policies apply to Messages and Responses. The standalone Open WebUI filter and LiteLLM guardrail run in their host process and use their own settings.

The strict native adapters accept Claude Code's output effort and clear-thinking context edits, and scan Codex client metadata, including its serialized turn metadata. Contiguous text checks can conservatively decline two independent prompt parts that form a detected value when joined. A paragraph boundary in the prompt preserves that separation.

## Code and local tool calls

Install the optional `code` extra from the branch to use `gateway.code_privacy: true`. Configure irreversible treatment for `SECRET` in `pii.anonymization.entity_overrides`. For native agent traffic, detected emails and simple hosts receive aliases in `example.invalid`. Detected absolute POSIX paths keep their directory depth and common source-file extensions. A detected span that covers exactly one Python or Java identifier token receives a valid identifier alias. A configured detector can also label a confidential identifier `CODE_IDENTIFIER` to rename its occurrences consistently. Ordinary class names keep their spelling unless detected. Aliases use a process-private key, the credential partition and, by default, the session. Reversible maps are rebuilt for each request.

For example, this operator-defined Presidio pattern marks an internal class at its definition and uses, including imports. It applies to exact word matches wherever the engine scans text. Use the same provider credential and session ID across calls in personal mode to keep the alias stable.

```yaml
gateway:
  enabled: true
  mode: personal
  code_privacy: true
pii:
  anonymization:
    entity_overrides:
      SECRET: {method: redact}
  custom_patterns:
    - entity_type: CODE_IDENTIFIER
      pattern: '\bInternalLedger\b'
```

A complete Markdown fence labeled `python`, `py` or `java` is parsed before and after anonymization when a value was replaced inside it. A parse error or a change to the syntax tree shape rejects the request. A fence the scrub left untouched is not parsed, and a fence that is never closed is scrubbed as plain text: a pasted fragment, or a reply cut off inside its code block, does not reject the later turns that resend it. This check covers syntax. Linking, imports, reflection, dynamic bindings and other languages require separate execution tests. Plain tool output without a language fence still passes through the PII engine.

An operator can restrict native tool responses to single-path operations under explicit directories. For example, `gateway.tool_paths: {read_file: {argument: path, root: /srv/project}}` accepts a call to `read_file` with exactly one `path` argument. Its value must be a complete alias in the current request mapping, and the resolved original must lie under the configured root. Unknown aliases, composed paths, additional arguments and unsupported tools are withheld with HTTP 502. The local executor remains responsible for filesystem permissions and changes between validation and use.

This option buffers both JSON and SSE tool responses before releasing any action data. The default cap is 4 MiB (`gateway.max_tool_response_bytes`). Text streaming therefore also waits for validation in this mode. Anthropic tool-use blocks and Responses function calls are supported. Text, reasoning summaries, the response metadata event of the Codex backend and a provider error event are released as they are. An event type this build does not know is withheld, so a new one from the provider withholds every turn until it is listed. A Responses turn that stops early (`response.incomplete`, `response.failed`) is relayed when every call it lists was verified and none was left open. Ordinary native streaming keeps its incremental restoration when `tool_paths` is empty. [Local measurements](gateway-evaluation.md)

## Enable legacy mode

```yaml
gateway:
  enabled: true
  anthropic:
    base_url: "https://api.anthropic.com/v1"
  openai_responses:                                         # beta (Codex)
    base_url: "https://api.openai.com/v1"                   # API-key mode
    # base_url: "https://chatgpt.com/backend-api/codex"     # Codex subscription login
```

**Enable the detection cache for agent sessions.** Agent CLIs resend the whole
conversation every turn, so without the cache every turn re-scans the entire
history and the scrub cost grows with the context: on a large measured session
the per-request scrub peaked at 42 s with Claude Code and 72 s with Codex,
against a median of 1 to 3 s with the cache on. The tradeoff (PII-derived metadata, never values, staying in process memory
up to the TTL) is spelled out in the
[threat model](threat-model.md); config
details in the
[configuration reference](configuration.md#detection-cache-agent-sessions).

```yaml
pii:
  detection_cache:
    enabled: true
```

## Claude Code

```bash
ANTHROPIC_BASE_URL=http://localhost:8400 claude
```

That is the whole setup. Claude Code sends its own login with each request; the
gateway relays it as-is to `gateway.anthropic.base_url`.

## Codex (beta)

Codex only speaks the Responses API, and the `/v1/responses` route is the beta
part of the gateway (see the status note above). Add a custom provider to
`~/.codex/config.toml`:

```toml
model_provider = "privaite"

[model_providers.privaite]
name = "PrivAiTe"                # PrivAiTe Responses support is beta
base_url = "http://localhost:8400/v1"
wire_api = "responses"
requires_openai_auth = true      # Codex login relayed as-is
# env_key = "OPENAI_API_KEY"     # API-key mode instead: use this line, drop requires_openai_auth
```

With `requires_openai_auth`, also set the gateway upstream to the backend Codex
actually talks to (`https://chatgpt.com/backend-api/codex`, commented in the
YAML above). For API-key mode, keep the default `https://api.openai.com/v1`;
that is the durable, documented upstream.

## What is scanned (and what is not)

The following lists describe the default field policy.

**Anthropic Messages.** Scanned: `messages[]` content when it is a plain
string; `text` blocks; `tool_use` input (the tool-call-argument leak) and the
`server_tool_use` / `mcp_tool_use` input the client echoes back after a restore;
`tool_result` and `mcp_tool_result` content (a bare string, a nested block, or a
list of both); `document` blocks (`title`, `context`, and a `text` or `content`
source); `search_result` blocks (`title`, `source`, `content`). A block type
this build does not know is **also** scanned rather than relayed raw: its
allowlisted plaintext fields go through the engine, its `input`/`output` payload
is walked leaf by leaf, and its `content` and a dict `source` follow the same
rules as a known block. Not scanned: the `system` field (relayed verbatim, see
below), `tools`/`tool_choice` definitions, and JSON object keys. Relayed
byte-for-byte: `thinking` and `redacted_thinking` blocks (Anthropic rejects
modified thinking blocks echoed back on a later turn, so they pass through
untouched in both directions), the binary/pointer blocks, base64/url/file
document sources, and on an unknown block everything outside the allowlist (a
`source.data` blob, a `signature`, `encrypted_content`, ids).

**OpenAI Responses (beta).** Scanned: `input` as a plain string, or item by
item: the `content` of an item that carries both a `role` and a `content`
(including the `text` and `refusal` fields of its parts, and bare strings in the
part list); `function_call` `arguments` (parsed as JSON, scrubbed value by value,
re-encoded); `custom_tool_call` `input`; the typed data field of a typed item;
the `output` of any `*_output` item (this is where a file the agent read comes
back, walked leaf by leaf); the text-bearing fields (`output`, `arguments`,
`input`, `text`, `reason`) and the `content` of an item shape this build does not
know; bare strings in the `input` list; and `prompt.variables` (the prompt
template's own `id` and `version` are not user text and are left alone). Not
scanned: the top-level `instructions` field (relayed verbatim, see below),
`tools` definitions, and JSON object keys. Relayed byte-for-byte: the opaque
item types (encrypted reasoning and compaction, generated images, server-side
pointers, tool listings) and the binary content/output parts.

### Exact lists (pinned to the code by a test)

These are the frozensets the scrubber actually uses; `tests/test_gateway/test_gateway_docs.py`
fails if this page and the code drift apart, in either direction.

- Anthropic blocks relayed byte-for-byte: `thinking`, `redacted_thinking`, `image`, `container_upload`
- Anthropic tool blocks scanned: `tool_use`, `server_tool_use`, `mcp_tool_use`, `tool_result`, `mcp_tool_result`
- Unknown Anthropic block, plaintext fields scanned: `text`, `title`, `context`, `source`, `url`, `reason`, `stdout`, `stderr`
- Unknown Anthropic block, JSON payload fields walked: `input`, `output`
- Responses items relayed byte-for-byte: `reasoning`, `compaction`, `compaction_trigger`, `computer_call_output`, `image_generation_call`, `item_reference`, `mcp_list_tools`, `tool_search_call`, `tool_search_output`, `additional_tools`
- Responses typed item fields scanned: `computer_call.action`, `computer_call.actions`, `local_shell_call.action`, `shell_call.action`, `web_search_call.action`, `apply_patch_call.operation`, `file_search_call.queries`, `file_search_call.results`, `code_interpreter_call.code`, `code_interpreter_call.outputs`, `program.code`, `program_output.result`
- Responses content and output parts relayed byte-for-byte: `input_image`, `input_file`, `input_audio`, `image`, `output_image`, `computer_screenshot`

The default treatment of `system` and `instructions` matters in practice: they are
the agent's own prompt, and Claude Code injects your `CLAUDE.md` and project
context there, so PII inside those reaches the provider. Keep secrets and
personal data out of them. They are read for policy even so: both go through the
same `block_entities` gate, so a blocked type sitting in the agent's prompt
rejects the request instead of being relayed.

Restore covers both streaming and non-streaming responses. The same fail-closed
policy applies: if scrubbing fails, the request is rejected and nothing is
forwarded.

## Measured, not promised

The measurements in this section are historical (PrivAiTe 0.4.1).
**Shipped in 0.5.0:** structured-secret rules now target the log fields
below, and overlap resolution respects redaction and block policies. See
[detection](detection.md). The original live-agent results remain unchanged;
offline regression replays are a separate measurement.

The [agent-workflow benchmark](https://github.com/crp4222/privaite-bench/blob/main/agent_workflow/RESULTS.md)
drives real Claude Code and Codex sessions over a repository with 24 planted
PII values and secrets and records every byte the provider actually receives.
Directly, Claude Code sent 24/24 planted values to the provider and Codex
20/24. Through the gateway with the default `onnx` preset, 0/24 reached the
provider on that fixture; on a larger, more realistic session, 2 of 24 still
got through. Both are secrets in `key=value` log lines, and the mechanism is
now measured rather than guessed. It is a detection miss, not a routing bug:
the gateway traversed and scrubbed those exact lines (they arrive at the
provider with `<DATE_TIME_n>` placeholders already substituted into them), the
detector simply did not flag the two values.

What the miss actually depends on is surrounding context, not input size:

- On their own, both values are caught: in `.env` assignment form and on an
  isolated log line, they are scrubbed every time.
- Roughly **one preceding line of log-shaped context is enough to break it**. A
  7-line, ~1 KB excerpt of that same log already reproduces the miss: the API
  key survives all 5 of its occurrences there, the SMTP password 4 of 5.
  41-line windows leak 4 of 5 and 3 of 5.
- The effect is **order dependent**: text appended *after* the line never
  triggers it. Only text in front of the value does.
- Because this is a property of the detector and not of the gateway, it applies
  to **every surface that runs the engine**: the OpenAI-compatible proxy, the
  Open WebUI filter and the LiteLLM guardrail leak the same values on the same
  input. Nothing about this is gateway-specific.

It lands where the benchmark already says the detector is weakest (SECRET
recall 71.4% on the comparison corpus). Read the 2 of 24 as a strong measured
reduction, never as zero leaks, and read it as a floor rather than a ceiling:
one of the four database-URL password occurrences is held back only by a
Presidio `EMAIL_ADDRESS` false positive scoring 1.0 over the URI userinfo, so
that password was typed and placeholdered as an email (and therefore
reversible) rather than redacted as a secret. The results page also carries the
latency and cache measurements behind the recommendation above.

The same larger session through the opt-in `ultrafast` preset (PrivAiTe's
MiniLM model on the Apple Neural Engine, Presidio without spaCy; see
[detection](detection.md#privaite-minilm-opt-in)) leaked 0 of 24 in one run per
cache setting, Claude Code read all 11 files (10 with the cache on) and its
audit named the same tickets, variables and customers. The median scrub per request, on bodies of
110 to 230 KB, was 3.4 s against 23.8 s for `onnx` in the same harness, and
0.2 s against 1.3 s with the detection cache.

## Known behaviors (from live validation)

Observed in real Claude Code and Codex sessions through the gateway. These are
fidelity notes and beta edges, not leaks: in each case the real values stayed
on the machine.

- **The model may confabulate scrubbed values.** The model only ever sees
  placeholders, so it sometimes invents a plausible stand-in in its prose (a
  name, an env var name). The invention is silent: if a reply states a
  concrete value the model could not have seen, treat it as made up.
- **A redacted value is written back as `[SECRET]`.** The shipped configs
  redact `SECRET` for good ([entity overrides](configuration.md#entity-overrides-per-type-methods)):
  the model reads `[SECRET]`, and when it rewrites that text it writes
  `[SECRET]` into the file. For a real secret that is the point, the agent can
  neither use it nor send it anywhere. For a detection that is wrong (a bare commit
  hash; pinned actions and image digests are let through since 0.8.5), the file
  is damaged. Setting `SECRET` to `placeholder`
  makes such an error harmless, since the value is restored in the reply and
  in tool-call arguments. The price: a real secret is restored in tool calls
  too, so a command the model was tricked into writing can carry it off the
  machine. Exempt the values you know are not secrets with
  [`pii.allow_list`](configuration.md#allowing-known-non-pii-values),
  and keep `redact` unless those errors cost you more than that risk.
- **Absolute file paths can be scrubbed as URLs.** A path inside tool-call
  input may be replaced by a URL placeholder, so the provider sees a mangled
  path in the echoed tool history. The local tool loop keeps working on the
  real path; only the model's view of the path degrades.
- **Codex (beta) rough edges.** A detection span can swallow an adjacent label
  or newline, so a faithful restore reproduces a small cosmetic formatting
  artifact in the displayed output. (Codex's model refresh used to log a 401
  on every turn because `/v1/models` answered PrivAiTe's own list; it is now
  relayed upstream, see the auth note above.)

## Honest limits

- **The gateway protects the egress, not the agent.** Claude Code and Codex
  still hold the real values in their own context and local transcripts; only
  what reaches the provider is scrubbed. Keeping values out of the agent's own
  context would take a source-side interceptor, which a gateway is not.
- **Auth is relayed, not managed.** The gateway forwards whatever credentials
  the CLI sends, unchanged, for your own traffic, and the gateway routes
  themselves accept no PrivAiTe key (see [How a request flows](#how-a-request-flows):
  the legacy profile has open routes, a `0.0.0.0` bind and no rate limit). Whether your provider's terms
  of service permit that traffic to transit a local proxy is between you and
  the provider: this is not a provider-supported or provider-endorsed
  integration, the `chatgpt.com` Codex backend is undocumented and could change
  without notice, and API-key mode is the durable path.
- Everything in the README
  [threat model](https://github.com/crp4222/PrivAiTe#threat-model) still
  applies: this is pseudonymization, not anonymization, and detection is
  best-effort.
