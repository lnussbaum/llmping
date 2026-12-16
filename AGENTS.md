# AGENTS.md

Operating notes for working on llmping (a `ping` CLI for OpenAI-compatible,
Anthropic Messages, and OpenAI Responses LLM servers). `README.md` covers
usage; this file covers how the code is
actually wired and the conventions to keep.

## Layout (the non-obvious parts)

- src-layout package (`src/llmping/`); CLI entrypoint `llmping.cli:main`
  (typer app) — **single command, no subcommand**
  (`invoke_without_command` callback; the app *is* the command).
- `client.py` is the stable public `LLMClient` façade. `transport.py` owns
  httpx/auth/deadlines/streaming envelopes/exchange recording, `models.py`
  the shared result types, `headers.py` case-insensitive header merging,
  `sse.py` shared SSE event reassembly, and `dialects/` the three wire
  implementations. Dialects retain event/terminal/usage/tool/TTFT policy;
  a one-shot guard prevents duplicate records for successful and anticipated
  transport outcomes (cancellation and unexpected parser exceptions are not
  yet finalized). `LLMClient(..., http_transport=...)` is the test seam;
  existing `llmping.client` type imports remain valid.
- `tests/mockserver/` is the testing backbone: tests hit it as a *real* HTTP
  server (uvicorn in a thread, see `tests/conftest.py`), on an ephemeral
  port. It must stay deterministic and GPU-free. It lives in `tests/`, not
  `src/`, because the test suite is its only consumer — it is **not** shipped
  in the installed package. `behavior.py` centralizes deterministic replies
  and protocol-specific tool-turn planning; `app.py`/`common.py` hold ASGI
  plumbing, `config.py` the presets, and `openai_chat.py`/`anthropic.py`/
  `responses.py` the codecs.
- `runs/` holds `--dump-traffic` output and is gitignored.
- `rundir.py` holds run-dir creation and `TrafficDump`; `recording.py` owns
  header redaction (`rundir.redact_headers` remains a compatibility
  re-export). No manifest/report files are written — the JSON report is
  stdout-only.
- `fingerprint.py` names the reply fields that identify the backend that
  answered — the hardcoded set `RESPONSE_FIELDS` (top-level response
  members) + `RESPONSE_HEADERS` (response headers, matched
  case-insensitively) — and picks (`capture`), merges stream pieces
  (`keep_first`), de-duplicates (`distinct`) and spells them
  (`format_fields`).

## Config — one file

Config is **one file**: `providers.yaml` (gitignored) holds named endpoints +
auth only (`providers:` list of `name` / `api` / `base_url` / `token` /
optional `headers`). There is no `config.yaml` — what to ping is given
entirely on the command line.

- A **target** = `--model MODEL` against the run's one provider, plus the
  scenario to run (`--scenario NAME`, default `pingpong`), optional
  `--extra-body JSON`, optional `--reasoning-effort LEVEL`, and optional
  prompt shaping (`--pad N`, `--nonce`).
  The CLI builds a slim `Target(model, scenario, extra_body,
  reasoning_effort, padding, nonce)` — no name, no provider field
  (`src/llmping/config.py`, plus a wrap validator so any pydantic failure
  surfaces as `ConfigError` → exit 2). `--extra-body` may override native
  dialect fields (including native `tools`/`tool_choice`, which pass through
  unchanged), but `n` must be 1 because llmping is a single-answer probe.
- One run = one provider + **one model**: `--provider NAME` (optional —
  resolution order `--provider` > `$LLMPING_PROVIDER` (typer `envvar`) >
  the provider named `default` in providers.yaml) picks the endpoint/auth;
  `--model MODEL` names the single model to ping (a repeat is exit 2 —
  run one llmping per model; the JSON report's `stats` block is flat, not
  keyed by model). The CLI builds **one client per run**
  (cli `_client(prov, timeout, …)`, running
  `providers.by_name(provider)`).
- Providers discovery: `--providers PATH` → `$LLMPING_PROVIDERS` →
  `./providers.yaml` (if it exists) → `~/.config/llmping/providers.yaml`
  (`$XDG_CONFIG_HOME` honoured; `discover_providers` in config.py). Load
  with `load_providers()` +
  `ProvidersConfig.by_name(provider)` (cli `_load_providers(explicit)`).
- **Connection secrets are never CLI flags** — there is no `--base-url` /
  `--token` (they would leak into shell history and `ps`). A
  `base_url` missing from YAML comes from
  `$LLMPING_BASE_URL_<NAME>` (name uppercased, non-alnum → `_`) else
  `$LLMPING_BASE_URL`; a missing `token` from `$LLMPING_TOKEN_<NAME>` else
  `$LLMPING_TOKEN` (`src/llmping/config.py`, env resolution in
  `ProviderEntry._env_fallback`). Explicit YAML always wins over env
  — including an explicit empty `token: ""` ("no auth", header omitted).
- `headers:` is an optional name → value map on a provider, sent verbatim on
  every request (including `--list-models` and `--list-models-info`). Scalar
  YAML values are stringified (`true` → `"true"`) so unquoted flags work;
  header names are validated as RFC 7230 tokens and values may not contain
  CR/LF. Custom headers are applied **after** the built-in
  auth/`anthropic-version` headers, so an explicit header wins
  case-insensitively. They are recorded in `--dump-traffic` request headers
  (credential-bearing names masked by `redact_headers`).
- **`--header` / `-H 'Name: value'`** (repeatable) adds/overrides headers for
  one run and for `--list-models` / `--list-models-info`; CLI values win over
  the provider's `headers:` by name (merge in `_client`). Parsing lives in
  `config.parse_headers` (first colon splits; value may contain colons,
  missing colon ⇒ exit 2) and shares `_header_value` validation with the
  YAML path. Unlike `--base-url`/`--token` this flag exists because the user
  asked for it explicitly, but docs warn that header values on a command
  line are visible in shell history and `ps` — provider YAML is the safer
  place for secrets. A bare `--scenario` listing warns about `--header` as
  ignored.
- **`--reasoning-effort LEVEL`** is one CLI spelling for three native
  fields: `reasoning_effort` (openai chat, left as-is), `reasoning:
  {"effort": LEVEL}` (responses) and `output_config: {"effort": LEVEL}`
  (anthropic). The value is stripped + lowercased in `Target` (empty ⇒
  exit 2); llmping does not restrict the ladder (servers differ:
  `minimal`/`low`/`medium`/`high`/`xhigh`/`max`), so an unsupported level
  surfaces as the server's own 4xx loss. `--extra-body` still wins, like
  any payload field. Ignored (with a warning) by `--list-models`,
  `--list-models-info` and the bare `--scenario` listing.
- `api` selects the **wire protocol**, not the model: `openai` (the default:
  `POST /chat/completions`, `Authorization: Bearer`), `anthropic` (the
  Messages API: `POST /messages`, `x-api-key` + `Authorization: Bearer` +
  `anthropic-version:
  2023-06-01`), or `responses` (OpenAI Responses: `POST /responses`,
  `Authorization: Bearer`, `input` items, `store: false` by default).
  Aliases (`chat`, `claude`, `resp`, `openai-responses`, …) are normalised
  to those canonical names. `--api ...` overrides the provider's setting for
  one run (and for `--list-models` / `--list-models-info`); it never changes
  the endpoint or the token. The internal conversation stays
  OpenAI-chat-shaped (assistant `tool_calls`, `role: "tool"` results); the
  client translates it to Anthropic `tool_use` / `tool_result` blocks or
  Responses `function_call` / `function_call_output` items and back, so all
  scenarios — including the tool pipelines — work on all three.
  `--list-models` uses `/models` on all three; `--list-models-info` adds
  `/model/info`. Anthropic thinking blocks and Responses reasoning items feed
  `chars`/TTFT but are **not** passed back on tool continuations,
  so extended thinking/reasoning + tools is not supported yet.
- Models are **generation-only** — there is no model `type:` field; `api`
  selects the protocol.
- Unknown keys are rejected everywhere except `extra_body` (typo
  protection) → exit 2.
- **`--scenario <name>`** (optional, names the run's scenario)
  is a **registry name of a code-defined scenario**, not a file path —
  scenarios live in `llmping/scenario.py` (`Tool` + `Scenario` +
  `SCENARIOS`/`load_scenario`) because tool use needs executable mocking and
  validation that YAML can't express. Built-ins: `pingpong` (the default
  plain probe: one turn, no tools, any non-empty reply counts),
  `agentic-basic` (read mocked files, answer fuzzy facts) and `agentic`
  (read a buggy source → write the fix → compile → run; `required_tools` +
  `required_success` gates). A **bare `--scenario`** (no value, anywhere on
  the command line) lists the valid names and exits 0 — a purely local
  query (scenarios are code-defined: no providers file, no `--provider`)
  that answers like `--help` does: it wins regardless of what else is on
  the command line, and the flags it makes irrelevant (`--model`,
  `--provider`, `--count`, …) are warned about, not errors
  (`--format json` prints
  `{"scenarios": [...]}`; implemented in `_ScenarioListGroup.parse_args`
  because typer's vendored click rejects a valueless option before any
  callback runs). Unknown scenario name ⇒ exit 2 (validated up
  front in the CLI). The plain probe shares the scenario code path:
  `run_ping` always resolves `Target.scenario` (default `pingpong`) and runs
  `_run_scenario` — tool-less scenarios take the single-turn path there.
- **Never `.env`, never a token on the command line** — the token lives in
  `providers.yaml` or `LLMPING_TOKEN*` only; empty token ⇒ the auth header
  is omitted (`Authorization` for OpenAI; `Authorization` and `x-api-key` for
  Anthropic).

## Behavior you'd otherwise get wrong

- `--provider NAME` and `--model MODEL` — `--model` is **required** and
  names the run's **single** model (a repeated `--model` is exit 2 — one
  model per run, so the report's stats block is flat, not keyed by model);
  `--provider` is optional (env/`default` fallback above).
  Missing `--model` ⇒ usage error, exit 2. Three model-less query modes
  need no `--model`:
  - **`llmping --list-models`** — GET `{base_url}/models` via
    `client.models()` (`_list_models` in cli.py), print the advertised model
    IDs, exit 0.
  - **`llmping --list-models-info`** — GET `{base_url}/models` **and**
    `{base_url}/model/info` (LiteLLM's metadata endpoint; a server without it
    answers 404) via `client.models_info()` (`_list_models_info` in cli.py),
    and print every model with **all** the metadata the server gave, as JSON.
    The join (`_join_model_info` in client.py) drops nothing: each element is
    the `/models` entry as sent plus `info`, the list of `/model/info`
    entries naming it (`model_name`, `model_info.key` or
    `litellm_params.model`; several per name are possible, empty allowed); an
    entry naming no listed model is appended as a bare `{"info": [entry]}`.
    A `/models` entry that already has an `info` field keeps it (records then
    go under `llmping_info`). The metadata has no fixed shape, so table mode
    prints that JSON under a header line; `--format json` wraps it in the
    `--list-models` envelope with object-valued `models` (`ModelsInfoReport`).
    `--hide-null` then drops every null-valued object member from the
    printed models, at any depth, in both formats (`_hide_null` in cli.py:
    containers are rebuilt, so the client's lossless data is untouched; a
    null array *element* stays — a position, not a field). It shapes that
    listing only: given with a ping, `--list-models` or a bare `--scenario`,
    it is ignored with a stderr warning (`_HIDE_NULL_IGNORED`; the bare
    listing lists the flag in `_SCENARIO_LISTING_IGNORES`).
  Both listings: no ping, no run dir, no `--model` (combining one with
  `--model` → exit 2, and so is passing both); run-only flags (`--scenario`,
  `--extra-body`, `--reasoning-effort`, `--count`, `--interval`, `--runs-dir`,
  `--dump-traffic`, `--fingerprint`) are ignored with a stderr warning. A failed request
  (timeout/connect/HTTP) prints the error and exits 1, like a lost ping.
  The mock server advertises `MockOpenAIServer.DEFAULT_MODELS`
  (`gpt-oss-120b`, `mistral-small-4-119b`) on `GET /v1/models`, serves
  LiteLLM-shaped records for them on `GET /v1/model/info` (override with
  `MockOpenAIServer(model_info=[...])`; `serve_model_info=False` removes the
  route), and serves all three dialects (`POST /v1/chat/completions`,
  Anthropic `POST /v1/messages`, OpenAI `POST /v1/responses`) — and a **bare
  `--scenario`** lists scenario names (see the scenario bullet above for its
  contract). Fingerprint ground truth: chat replies carry
  `MockOpenAIServer.SYSTEM_FINGERPRINT` as `system_fingerprint` (the plain
  body and every streamed chunk) and every POST answer, on every dialect,
  carries `llm_provider-x-litellm-model-api-base:
  MockOpenAIServer.MODEL_API_BASE`.
- Client never retries (httpx never retries by default, explicit in code
  because a retry would corrupt latency stats); errors surface as
  `RequestError` with a `status`. `--timeout` is a **total deadline per
  request** (default 60 s, streamed body included), not a per-read
  inactivity gap; connect is capped at 10 s. HTTP error bodies retain a
  bounded 64 KiB tail with an explicit truncation marker (in both the error
  and traffic dump); successful response bodies are unaffected.
- Streaming reassembles complete SSE events (multiple `data:` lines joined
  at the blank-line boundary). Responses `failed` and `incomplete` envelopes
  are losses in plain and streaming modes, only nested `status: completed`
  is a successful Responses outcome, and terminal full output reconciles
  partial text/reasoning/tool accumulators; `[DONE]` alone is not a Responses
  terminal event. Anthropic requires `message_stop` even after a
  `stop_reason`. TTFT starts only on payload-bearing output, not empty
  lifecycle/signature events. `usage_source` is `"server"` vs `"none"` — a
  cheap way to tell real servers (which honour `include_usage`) from wrappers.
  Ping's `tokens=N` comes from the server usage block; a server that sends
  no usage block reports no token count (the live line omits `tokens=` — a
  chunk count is not a token count).
- Chat-completions `content` is a string **or a list of typed chunks**
  (Mistral), on the plain and the streaming path alike: `text` chunks are
  the answer, `thinking` chunks the reasoning trace (a nested list of text
  chunks; a closing chunk may carry none), `reference`/`tool_reference`
  chunks are citation markers with no text. A stream alternates shapes
  within one reply — thinking lists, then one list holding a closing
  thinking chunk and the first text chunk, then plain strings. Any other
  chunk type is a protocol loss that names the type. Concatenating the
  list onto a string was the `can only concatenate str (not "list") to
  str` loss.
- Mock server timing is ground truth: `LLMPING_MOCK_FIRST_CHUNK_MS` /
  `LLMPING_MOCK_CHUNK_MS`. Model-behaviour presets (comma-separated model
  names via `LLMPING_MOCK_*`): `FAIL` → 503s, `THINK_ONLY` → reasoning with
  no visible answer, `SERIAL` → one file read per tool turn (qwen),
  `EMPTY` → HTTP 200 with 0 content AND 0 reasoning (the empty-response
  loss), `WRONG_ANSWER` → plausible text that fails the scenario's fact
  checks, `NO_NAMED_TOOL_CHOICE` → 400 on a named `tool_choice` (the
  deepseek-v4.1-flash-1017 thinking-mode validation),
  `REASONING_PASSTHROUGH` → the other half of that server: streams the
  reasoning channel EMPTY on tool turns (the model didn't think) and 400s
  a continuation whose assistant tool_calls message drops the field —
  presence, not content, is the contract. `CONTENT_CHUNKS` → Mistral's
  typed-chunk reasoning (its reasoning models and the GLM models it hosts,
  e.g. zai-glm-5-4): every turn answers with `thinking`/`text` chunks
  inside a list-valued `content` — never a `reasoning_content` field — and
  an assistant message that carries that field back is a 422 (Mistral
  rejects request members its schema does not define).
- Conftest exposes one fixture per preset (`mock_server`, `mock_server_failing`,
  `mock_server_think_only`, `mock_server_serial_reader`, `mock_server_empty`,
  `mock_server_wrong_answer`, `mock_server_no_named_tool_choice`,
  `mock_server_reasoning_passthrough`, `mock_server_content_chunks`,
  `mock_server_no_model_info`) — reuse them; don't hand-roll a server in a test.
  For a non-standard preset use `mock_server_factory(**preset_kwargs)`; every
  server it starts is stopped at teardown. The agentic-basic mock
  replays the *unread* mock files (`MOCK_FILES`: `src/fib.py` + `README.md`)
  from prior `tool` results, so a tool loop terminates once both are read.
  The mock also plays the whole `agentic` pipeline automatically when the
  toolbox contains `write_source` (one ideal one-step-per-turn tool call:
  read → write FIXED → compile → run → answer).
- `--format json` prints only the report JSON on stdout; status/warnings go
  to stderr. The report carries `provider`, `model`, `scenario`, `stats`
  (flat, not keyed by model — one model per run),
  `duration_s`, `timestamp` (run start, ISO-8601 UTC), `api` and
  `base_url` — there is **no `command` field** — plus `fingerprints` only
  with `--fingerprint` (see below). **Nothing is written to disk**: the
  report is stdout-only under `--format json`. The **table** summary is a labeled
  block — `--- ping statistics ---` header, then `provider:`, `model:`,
  `scenario:`, `target: <base_url>` lines, then the sent/received/loss
  line, the e2e/ttft min/avg/max/mdev lines and, with `--fingerprint`, the
  fingerprints lines.
- **`--fingerprint`** reports the fields that name the backend that
  answered (`fingerprint.py`; hardcoded set: response member
  `system_fingerprint`, response header
  `llm_provider-x-litellm-model-api-base`). Capture is unconditional and
  dialect-agnostic: every dialect reads the fields from its reply's
  top-level object plus the response headers into
  `ChatResult.fingerprint` (headers keyed lowercase; a field the server
  left out, sent as `null` or sent empty is left out). Plain bodies are
  read directly; streams merge their pieces with first-value-wins
  (`keep_first`): every chat chunk's top-level member, the Responses
  terminal envelope, Anthropic's `message_start` message — and the
  response headers, which travel on `StreamTrace.headers`. `_run_scenario`
  keeps one entry **per turn** in `Sample.fingerprints` (every turn is
  its own request, so a gateway may route the turns of one session to
  different upstreams), and `PingStats.fingerprints()` tallies the
  distinct fingerprints with a **turn** count, in first-seen order (the
  answered turns of a lost round count too). The flag only shapes the
  output: a live-line suffix `fingerprint: <fields>[ | <fields>]` (`none`
  when a reply carried nothing), summary lines `fingerprints: N distinct
  over M turns` plus one indented line per fingerprint with `(K turns)` —
  or `fingerprints: none reported (…)` — and the JSON key `fingerprints`
  (`[{"fingerprint": {...}, "turns": N}]`), absent without the flag.
- **Ctrl-C on `--count inf`** arrives as `asyncio.CancelledError` on the
  main task under `asyncio.run` (its SIGINT handler cancels it) — *not* as
  `KeyboardInterrupt`, which is only re-raised if the CancelledError escapes.
  `run_ping` catches both, swallows the cancel deliberately, and returns
  `(partial_stats, interrupted=True)` so the CLI still prints the summary
  (and the JSON report on stdout) and exits 130.
- **No subcommand** — the CLI is one command (typer callback with
  `invoke_without_command`): `llmping --providers X --dump-traffic --provider
  p --model m` — every flag is an option on that one command; there is no
  `ping --providers X` form. Short forms: `-p` provider, `-a` api,
  `-m` model, `-s` scenario (bare `-s`, like bare `--scenario`, lists the names),
  `-c` count, `-i` interval, `-t` timeout, `-d` dump-traffic, `-f` format,
  `-l` list-models, `-V` version, `-h` help
  (`context_settings={"help_option_names": ["-h", "--help"]}`).
- Run dirs exist **only for `--dump-traffic`**: without it a run writes
  nothing to disk.
  `runs/<provider>_<model>_<scenario>_<ts>/`, created only when the dump
  is on, holding the exchange log split **per round/seq**:
  `traffic-<seq>.jsonl` (one timestamped, kind-tagged JSON line per
  exchange; bodies raw AND decoded, auth headers masked) — handy for
  inspecting actual SSE from proxies. When the dump is on, the CLI prints
  `traffic dump: <path>/` first thing (stdout in table mode, stderr under
  `--format json` so the report stays pure) so the traces are one
  copy-paste away. `/` (and `\`, NUL) in
  provider/model/scenario names is escaped to `_` (`RunDir._escape_name`)
  so a name can't break out of the runs dir; a same-second collision
  appends `-1`, `-2`, … (atomic `mkdir`, so concurrent runs never share or
  overwrite a dir). `begin()` closes
  the previous seq's handle, so at most one dump file is open at a time (a
  `--count inf` run must not leak one fd per round).
- `chars=` counts content + reasoning content, summed across all turns for
  scenarios. Thinking models (e.g. the qwen model) emit **only**
  `reasoning_content` deltas, so `content` is empty and content-only lengths
  would read 0. TTFT is taken from the first content *or* reasoning delta.
- An **empty plain reply** — HTTP 200 with zero `content` AND zero
  `reasoning_content` (the thinking-starved signature: `tokens=N chars=0`,
  ttft missing) — is a **loss** (`empty response (0 chars)`), not a reply;
  reasoning-only streams still count. The probe's `max_tokens` is a **cap,
  not a spend**: `PROBE_MAX_TOKENS = 4096` — classic models still stop right
  after "pong" so probes stay cheap, and thinking models get headroom to
  answer (a tiny budget starves them into the empty reply; the scenario
  `turn_max_tokens` is separate, 256). `--extra-body '{"max_tokens": N}'`
  can still override it — the client sets `max_tokens` first, then
  `payload.update(extra_body)`.
- Scenario sessions (`--scenario NAME`; every run executes one, default
  `pingpong`) — each round is a
  **tool loop, not a fixed 2-turn script** (the tool-less `pingpong` probe
  is the single-turn special case of the same loop):
  - Every turn advertises the tools with `tool_choice: "auto"` — **never a
    named/forced choice**: thinking-mode servers (deepseek-v4.1-flash-1017)
    reject one with HTTP 400, and there is deliberately no knob — `auto` is
    always what's sent (`--extra-body '{"tool_choice": ...}'` still
    overrides, as with any payload field). The scenario's prompt commands
    the tool use and the round gates enforce it, so a model that answers
    without calling the required tool loses the round (`max_turns` default
    6 caps the loop, 8 for `agentic`). A tool-less scenario sends neither
    tools nor `tool_choice`.
  - The assistant `tool_calls` message handed back carries `reasoning_content`
    when the turn produced any — or, sticky per session, once any reply
    exposed a reasoning channel even EMPTY: thinking-mode servers
    (deepseek-v4.1-flash-1017) stream the channel on tool turns that didn't
    think (empty `reasoning_content` delta, `reasoning_tokens: 0`) and still
    400 a continuation that drops the field ("The `reasoning_content` in the
    thinking mode must be passed back to the API") — the field's PRESENCE is
    the contract. The client parses the marker as
    `ChatResult.reasoning_channel`. Classic servers never expose the
    channel, so the field is simply absent and their wire shape is
    unchanged.
  - Reasoning that arrives as **typed content chunks** is a different
    contract. Mistral's reasoning models and the GLM models it hosts
    (zai-glm-5-4) answer with a list-valued `content` of `thinking`/`text`
    chunks instead of a `reasoning_content` field. The client flattens it
    into `content`/`reasoning_content` like any other reply, leaves
    `reasoning_channel` alone, and sets `ChatResult.thinking_chunks`. On a
    tool continuation that trace is handed back as a `thinking` chunk in
    the assistant `content` — never `reasoning_content`, which those
    servers reject with a 422 — and only on the turn that produced it:
    there is no sticky presence contract, and chunk-delivered reasoning
    must not arm the sticky field above. Unsigned chunks are rebuilt as one
    thinking chunk holding the whole trace (the shape the server itself
    returns unstreamed); signed chunks (`signature`) are replayed verbatim.
  - **Parallel and multi-turn tool calls are both handled**: every call the
    model emits — batched (gemma-4-31b read `src/fib.py` + `README.md` in
    one turn) or spread over turns (qwen-3.8-27b reads one file per turn) —
    gets its own mocked result handed back.
  - Metrics: `ttft` = turn-1 first token; `e2e` spans the whole session;
    `tokens`/`chars` sum all turns; live line + report carry `turns=`;
    `input_tokens` sums the server-counted prompt size of every turn
    (reported as `in=` on the live line and `input_tokens` in the stats).
  - **`--pad N`** appends N inert characters to the first user message of
    any scenario (growing every later turn with it) — used to exercise
    size-dependent behavior/token accounting; `Target.padding` (≥ 0,
    invalid → exit 2), applied in `_run_scenario` via `_pad`.
  - **`--nonce`** prepends a random per-round nonce line as the literal
    FIRST content of the first user message (caches match sequential
    prefixes — a nonce at the start busts the whole cache, at the end
    almost nothing), forcing true cold prefill each round; off by default
    (warm rounds match repeated-workload reality). `Target.nonce`, applied
    in `_run_scenario` via `_nonce`, before `_pad`.
  - **`cached_tokens`**: the server's `prompt_tokens_details.cached_tokens`
    is parsed (Usage), summed per session, shown as `cached=` on the live
    line and folded into the summary's input line — `input tokens: N total
    (C cached) (all turns)` — making cache hit/miss observable instead of
    guessed. Anthropic splits the prompt across `input_tokens` (uncached),
    `cache_creation_input_tokens` and `cache_read_input_tokens`: the
    reported input size is their sum (like OpenAI's inclusive
    `prompt_tokens`), while `cached=` stays the read bucket.
  - Round ok requires, in order: required tool called (tool-less scenarios
    skip this); **non-empty visible `content`** final answer
    (`reasoning_content` alone doesn't count — thinking models stop after a
    thinking pass with empty `content`; the tool-less `pingpong` probe is the
    one exception: reasoning alone still counts as a reply, only the
    fully-empty stream is the `empty response (0 chars)` loss); the
    answer passes the scenario's **fuzzy fact checks**
    (`Scenario.answer_checks` via `check_answer` — agentic-basic needs
    `fib`/`fibonacci` and `42`/`forty-two`, case-insensitive substring),
    else `answer missing: …`; `Scenario.required_tools` — all pipeline
    tools called (agentic: `read_source`→`write_source`→`compile`→`run`;
    reading alone fails → `required tools not used: …`);
    `Scenario.required_success` — the **latest** mocked result of
    compile/run must report `ok: true` (writing the buggy source back
    fails the round even if the answer names the output).
  - Executors take `(args, history)` and stay stateless: they read earlier
    tool results via `tool_results(messages)` (correlates assistant
    `tool_calls` ids with `tool` messages) — `compile` validates what the
    prior `write_source` reported written; `run` only succeeds after
    `compile` ok. A model that answers without calling the required tool
    loses every round (exit 1). `--dump-traffic` writes one exchange per turn, so a
    `traffic-<seq>` file holds one line per turn.

## Commands on this box

System pip is PEP 668-blocked and `uv` is not installed — use the checkout
venv (`.venv`, already set up). Prefer the `.venv/bin/` forms so commands
don't depend on activation state:

```bash
.venv/bin/pip install -e ".[dev]"     # deps (once)
.venv/bin/python -m pytest -q           # whole suite (no GPU)
.venv/bin/python -m pytest tests/test_client.py::test_name -q   # one test; add -k to filter
```

Gate — all four, verified in order, before committing:

```bash
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
.venv/bin/mypy src                    # [tool.mypy] files = ["src"]
.venv/bin/python -m pytest
```

Coverage is informational, not a gate:
`.venv/bin/python -m pytest --cov=llmping --cov-report=term-missing`.

`tests/test_cli.py` has an autouse fixture that chdirs into `tmp_path`, so
the CLI's default `--runs-dir ./runs` lands there and a suite run leaves
no run dirs in the repo working tree.

Standalone loopback target for manual CLI runs:

```bash
.venv/bin/python -m tests.mockserver.serve --port 8321
# providers.yaml base_url needs the /v1 suffix: http://127.0.0.1:8321/v1
```

## Commits

Add a git pseudo-header when a commit is agent-authored:
`AI-assisted: yes, <agent> + <model>`.

## Debian packaging

`debian/` is standard `dh-python`/`pybuild` packaging: `dh-sequence-python3`
+ `pybuild-plugin-pyproject` + `python3-hatchling` build the project, and
every runtime dependency is an archive `python3-*` package
(`python3-httpx`, `python3-pydantic`, `python3-yaml`, `python3-rich`,
`python3-typer`). Nothing is vendored and there is no private venv, so the
package is archive-eligible (Policy 4.13) and the build needs no network.

- Requires Debian trixie or later (`requires-python = ">= 3.13"`);
  `debian/control` pins `python3 (>= 3.13)`.
- The build runs the upstream pytest suite (`override_dh_auto_test`:
  `PYTHONPATH=src python3 -m pytest -q`, skipped under `nocheck`); its deps
  (`python3-pytest`, `python3-pytest-asyncio`, `python3-uvicorn`) are
  Build-Depends. Tests must stay compatible with trixie's click 8.1.8, where
  `result.stderr` raises — use `tests/test_cli.py::cli_output()` instead of
  reading it directly.
- `debian/tests/control` is a one-command autopkgtest smoke check.
- `${python3:Depends}` is computed by `dh_python3`; keep the `python3-*`
  Build-Depends in sync with `dependencies` in `pyproject.toml` so the mapping
  stays complete.
