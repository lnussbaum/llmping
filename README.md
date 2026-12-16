# llmping

`ping` for OpenAI-compatible, Anthropic Messages, and OpenAI Responses LLM
servers (vLLM, SGLang, TGI, llama.cpp, Ollama, Anthropic, OpenAI, gateways):
repeated minimal probes with ping-style live output, loss %, latency stats,
and exit codes that monitoring can act on.

![llmping run against the repo's mock server: live per-round lines, then the statistics summary](doc/screenshot1.png)

Each round runs one scenario session (one request for `pingpong`, one or
more for tool scenarios) and prints a live line; a Ctrl-C-safe statistics
summary closes the run:

```
reply from mistral: seq=0 ttft=56.5ms e2e=1571.6ms turns=2 in=150 cached=62 tokens=21 chars=92
reply from mistral: seq=1 ttft=27.7ms e2e=1537.9ms turns=2 in=150 cached=62 tokens=21 chars=92
reply from mistral: seq=2 ttft=26.9ms e2e=1544.5ms turns=2 in=150 cached=62 tokens=21 chars=92

--- ping statistics ---
provider: mock
model: mistral
scenario: agentic-basic
target: http://127.0.0.1:8321/v1
3 requests sent, 3 received, 0.0% loss
input tokens: 450 total (186 cached) (all turns)
e2e  min/avg/max/mdev = 1537.9/1551.3/1571.6/13.5 ms
ttft min/avg/max/mdev = 26.9/37.1/56.5/13.0 ms
```

`in=`/`cached=` are the server's own token counts (`cached` = how much of
the prompt the server served from KV cache); `tokens=`/`chars=` are the
output side. When the server reports no usage, the live token fields are
omitted and JSON token totals are `null`, not zero. The example above is an
`agentic-basic` session (two model turns per round) against the repo's mock
server.

## What it measures

- **`pingpong`** (the default) — the plain probe: one turn, "please reply
  pong". TTFT/e2e/loss per round, ping(8)-style summary.
- **`agentic-basic`** — the model must call a `read_file` tool and answer
  a question about the file; the tool execution is **mocked** (llmping
  never touches a real filesystem — no side effects, no untrusted code
  runs).
- **`agentic`** — a full read → write → compile → run pipeline, every
  step mocked; the round is ok only if the answer passes the scenario's
  fact checks AND the pipeline actually succeeded.

Scenarios are defined in code (`src/llmping/scenario.py`), not YAML —
tool use needs executable mocking that config files can't express.
(The test suite is GPU-free for a separate reason: `tests/mockserver`
also plays the model's side deterministically, so no LLM server is
needed to test the whole loop.)
Assets: a run writes **nothing** to disk in its default form — the JSON
report goes to stdout (`--format json`); with `--dump-traffic`, raw wire
traffic lands in
`runs/<provider>_<model>_<scenario>_<ts>/traffic-<seq>.jsonl` (bodies both
raw and decoded, auth redacted, `/` in names escaped) and llmping prints
the run-dir path up front so the traces are one copy-paste away.

## Install

With [pipx](https://pipx.pypa.io) (recommended — isolated, on PATH):

```bash
pipx install git+https://github.com/lnussbaum/llmping
```

From a checkout (development):

```bash
git clone https://github.com/lnussbaum/llmping
cd llmping
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Requires Python ≥ 3.13. System `pip` is blocked on PEP 668-managed boxes —
use pipx or a venv (or `uv` if you have it).

As a Debian package (dependencies from the archive; Debian trixie or later,
Python ≥ 3.13):

```bash
dpkg-buildpackage -b -us -uc   # → ../llmping_<version>_all.deb
```

The packaging uses `dh-python`/`pybuild`; nothing is vendored and every
runtime dependency is a `python3-*` package.

## Configure

One file: **`providers.yaml`** — named endpoints + auth (gitignored;
tokens live here, never `.env`). There is **no `config.yaml`**: what to
ping is given on the command line. Copy `providers.example.yaml` and edit:

```yaml
# providers.yaml
providers:
  - name: local-vllm
    base_url: http://localhost:8000/v1
    token: ""                 # empty ⇒ Authorization header omitted
  - name: prod
    base_url: https://api.example.fr/v1
    token: s3cr3t
    headers:                  # optional extra request headers, sent verbatim
      x-litellm-enable-message-redaction: true
  - name: claude
    api: anthropic            # Messages API: POST /messages, x-api-key + Bearer
    base_url: https://api.anthropic.com/v1
    token: sk-ant-...
  - name: openai-responses
    api: responses            # Responses API: POST /responses
    base_url: https://api.openai.com/v1
    token: sk-...
```

`api` defaults to `openai` (`/chat/completions`, `Authorization: Bearer`).
Set `api: anthropic` for Claude's Messages API (`/messages`, `x-api-key` and
`Authorization: Bearer` plus `anthropic-version`), or `api: responses` for
OpenAI's Responses API (`/responses`). Aliases such as `chat`, `claude`, `resp`, and
`openai-responses` are accepted and normalised in the report. Streaming,
usage/cached tokens, `--list-models` / `--list-models-info`, and all scenarios — including tool use —
work on all three protocols. Anthropic thinking blocks and Responses
reasoning items are counted in `chars=` but are not sent back on tool
continuations, so extended thinking/reasoning with tools is not supported yet.
On the chat-completions protocol, a server that returns its answer as typed
content chunks (Mistral's reasoning models and the GLM models it hosts:
`thinking` chunks for the trace, `text` chunks for the answer) is read as
such, and the trace is handed back on tool continuations in the same shape,
as those servers expect.

`--reasoning-effort LEVEL` sets the model's reasoning effort using one
spelling for every protocol; llmping translates it to the native field:

| `--api` | request field |
| --- | --- |
| `openai` (chat completions) | `reasoning_effort` |
| `responses` | `reasoning: {"effort": …}` |
| `anthropic` | `output_config: {"effort": …}` |

The level is passed through as given (lowercased), so provider-specific
values such as `minimal`, `xhigh`, or `max` work too. `--extra-body` still
overrides it, like any other payload field.

A provider may carry extra request headers via `headers:` (a name → value
map, sent verbatim on every request, including `--list-models` and
`--list-models-info`). Values are
stringified, so unquoted YAML scalars like `true` work; an explicit header
wins case-insensitively over llmping's built-in `Authorization` / `x-api-key` /
`anthropic-version` defaults. Names matching a credential-bearing header
(`Authorization`, `x-api-key`, `cookie`, …) are masked in `--dump-traffic`.

You can also pass headers for one run with a repeatable `--header` / `-H`
option, which overrides the provider's `headers:` entries by name
(case-insensitively):

```bash
llmping --provider prod --model gpt-oss-120b \
  -H 'x-litellm-enable-message-redaction: true' \
  --header 'x-routing: canary' --list-models
```

The value may contain colons (`-H 'x-url: https://…'`); only the first colon
separates name from value. Headers given on the command line are visible in
shell history and `ps`, so prefer providers.yaml for anything secret.

Providers discovery: `--providers PATH` → `$LLMPING_PROVIDERS` →
`./providers.yaml` → `~/.config/llmping/providers.yaml`
(`$XDG_CONFIG_HOME` honoured).

Connection details can also come from the environment when `providers.yaml`
leaves them out: per-provider `LLMPING_BASE_URL_<NAME>` /
`LLMPING_TOKEN_<NAME>` (name uppercased, non-alphanumeric → `_`) override the
global `LLMPING_BASE_URL` / `LLMPING_TOKEN`; an explicit YAML value always
wins. `$LLMPING_PROVIDER` is the default `--provider`. There are
**no `--base-url` / `--token` flags** — connection credentials come from
providers.yaml or the environment instead. Header values supplied with
`--header` are visible in shell history and `ps`, so use provider YAML for
anything secret.

## Usage

```bash
llmping --provider local-vllm --model gpt-oss-120b        # 1 round of the default pingpong scenario; exit 1 on any loss
llmping --provider local-vllm --model gpt-oss-120b --count 10 --interval 1.0
llmping --provider prod --model m1 --count inf           # until Ctrl-C (exit 130); one llmping per model
llmping --scenario                                        # list the valid scenario names, then exit
llmping --provider prod --model gpt-oss-120b --scenario agentic-basic   # model must call read_file (mocked) → answer
llmping --provider prod --model deepseek-v4-flash-0731 --scenario agentic  # read→write→compile→run pipeline (mocked)
llmping --provider prod --model gpt-oss-120b --extra-body '{"reasoning_effort": "high"}'  # extra request body
llmping --provider prod --model gpt-oss-120b --reasoning-effort high  # all three APIs; translated per dialect
llmping --provider prod --model gpt-oss-120b --fingerprint  # show, per round, which backend answered
llmping --provider prod --model gpt-oss-120b -H 'x-litellm-enable-message-redaction: true'  # per-run header (repeatable)
llmping --provider prod --model gpt-oss-120b --pad 8000   # grow the prompt; server-counted input tokens are reported
llmping --provider prod --model gpt-oss-120b --nonce --pad 8000   # + bust the KV cache: true cold prefill each round
llmping --provider prod --api anthropic --model claude-sonnet-4-5  # override the provider's wire protocol for this run
llmping --provider prod --list-models                    # query mode: list the provider's advertised models, then exit
llmping --provider prod --list-models-info                 # query mode: the models with all the metadata the server gives (JSON), then exit
```

`--provider NAME` picks the provider; it's optional — without it the run
uses `$LLMPING_PROVIDER`, else the provider named `default` in
providers.yaml. One run pings **exactly one model** (`--model MODEL`);
repeating `--model` is a usage error — run one llmping per model.

Run flags: `--providers`, `--api openai|anthropic|responses` (aliases such as
`chat`, `claude`, and `resp` are accepted; overrides the provider's wire
protocol for this run and for `--list-models` / `--list-models-info`; the
endpoint and token still come from providers.yaml), `--runs-dir`,
`--dump-traffic` (log
every HTTP exchange — raw + decoded — to
`<runs-dir>/<provider>_<model>_<scenario>_<ts>/traffic-<seq>.jsonl`),
`--pad N` (N chars of inert padding appended to the first user message —
grows the prompt to exercise token accounting; input tokens are reported),
`--nonce` (prepends a random per-round nonce to the first message — busts
the server's KV/prefix cache so every round pays a true cold prefill; the
server-reported cached token count shows up as `cached=`),
`--header/-H 'Name: value'` (repeatable extra HTTP header for this run,
overriding the provider's `headers:` by name),
`--reasoning-effort LEVEL` (reasoning effort, translated to each protocol's
native field),
`--fingerprint` (report the fields that name the backend that answered each
round — see below),
`--format table|json` (JSON prints the report on stdout, status on stderr).

The JSON report carries `provider`, `api` (canonical), `model`, `scenario`, `base_url`,
`providers_path`, `duration_s`, `timestamp` (run start, ISO-8601 UTC) and
`stats` — sent/replies/loss_pct, e2e/ttft min-avg-max-mdev, tokens,
input_tokens, cached_tokens, chars, turns — flat, not keyed by model.
With `--fingerprint` it also carries `fingerprints` (see below).
The `--list-models --format json` payload carries `provider`, `api`,
`base_url`, and `models`.

**`--fingerprint`** reports the fields that name the backend that actually
answered — useful when a gateway serves one model name from several
upstreams. Two fields are reported (hardcoded for now): the response's
`system_fingerprint` member (OpenAI's marker for the backend configuration
the model ran with) and the `llm_provider-x-litellm-model-api-base` response
header (LiteLLM names the upstream it called as `x-litellm-model-api-base`,
and forwards an upstream's own headers under a `llm_provider-` prefix). A
field the server did not send, or sent as `null`, is left out; a live line
ending in `fingerprint: none` means no reply carried any of them.

Every live line ends with the round's fingerprint — one per backend that
answered a turn of the round — and the summary lists each distinct
fingerprint with the number of turns that carried it:

```
reply from mistral: seq=1 ttft=27.6ms e2e=130.9ms turns=1 in=8 cached=0 tokens=1 chars=4 fingerprint: system_fingerprint=fp_mock llm_provider-x-litellm-model-api-base=http://mock.invalid/v1

--- ping statistics ---
provider: mock
model: mistral
scenario: pingpong
target: http://127.0.0.1:8321/v1
2 requests sent, 2 received, 0.0% loss
input tokens: 16 total (all turns)
e2e  min/avg/max/mdev = 130.9/163.4/195.8/32.4 ms
ttft min/avg/max/mdev = 27.6/59.6/91.6/32.0 ms
fingerprints: 1 distinct over 2 turns
  system_fingerprint=fp_mock llm_provider-x-litellm-model-api-base=http://mock.invalid/v1 (2 turns)
```

Turns are counted, not rounds: each turn of a tool scenario is its own
request, and a gateway may route the turns of one session to different
upstreams — such a round shows both fingerprints, separated by `|`. Under
`--format json`, `fingerprints` is a list of
`{"fingerprint": {…fields…}, "turns": N}` entries in first-seen order. The
key is present only with `--fingerprint`; an empty list means the flag was
on but nothing was reported.

`--list-models-info` lists the models with **all** the metadata the server
provides, as JSON. It reads `GET {base_url}/models` and
`GET {base_url}/model/info` (the LiteLLM proxy's metadata endpoint — `mode`,
token limits, capability flags, pricing…; other servers usually answer 404)
and keeps every field as sent. Each element of `models` is the server's
`/models` entry, plus `info`: the `/model/info` entries naming that model (by
`model_name`, `model_info.key` or `litellm_params.model`) — several when one
name fronts several deployments, empty when none. An entry naming no listed
model is appended as a bare `{"info": [entry]}`, so nothing the server sent
is left out:

```bash
llmping --provider prod --list-models-info --format json | jq '.models[] | {id, mode: .info[0].model_info.mode}'
```

Servers often send many fields as `null` (a capability a model lacks, a
price they don't publish). `--hide-null` leaves out every field whose value
is `null`, at any depth and in either format; a `null` inside an array is a
position, not a field, and stays. Elsewhere the option has nothing to act on
and is ignored with a warning.

```bash
llmping --provider prod --list-models-info --hide-null
```

The metadata has no fixed shape to turn into a table, so the default format
prints that JSON as well, under a line naming the provider. A server without
`/model/info` fails the query: the 404 is printed and llmping exits 1 — use
`--list-models` there.

The CLI is one command — no subcommand.
Short options: `-p` provider, `-a` api, `-m` model, `-s` scenario, `-c` count,
`-i` interval, `-t` timeout, `-H` header, `-d` dump-traffic, `-f` format, `-l`
list-models, `-V` version, `-h` help (values attach too: `-mmistral`,
`-fjson`).

Exit codes: `0` ok · `1` degraded (ping loss, or a failed `--list-models` / `--list-models-info` request) ·
`2` config/usage error · `130` interrupted `--count inf`.

## Recurring monitoring

`scripts/llmping-run.py` (see [scripts/README.md](scripts/README.md))
schedules llmping across a target list on cron and renders the collected
history into a static HTML dashboard (status cards, per-target uPlot
charts, comparison pages for targets sharing a `group:`, time-window
chips). History is append-only JSONL. The site needs no application server,
but interactive charts load pinned uPlot assets from a CDN and therefore
need internet access. This monitoring addon lives in the source checkout,
not the pipx-installed package, so run it from a checkout.

```bash
python scripts/llmping-run.py probe --report    # probe all targets, regenerate site/
```

## Development

```bash
pip install -e ".[dev]"     # in the venv from Install
pytest                      # tests run against the repo's mock server (tests/mockserver)
```

Quality gate — all four must pass before committing:
`ruff check`, `ruff format --check`, `mypy src`, `pytest`.
Coverage is informational: `pytest --cov=llmping --cov-report=term-missing`.

Tests need no GPU: they run against the deterministic mock server
(`tests/mockserver`). Run it standalone as a loopback target:

```bash
python -m tests.mockserver.serve --port 8321
```

Tune it with `LLMPING_MOCK_FIRST_CHUNK_MS`, `LLMPING_MOCK_CHUNK_MS`, and the
comma-separated model-name presets `LLMPING_MOCK_FAIL` (503),
`LLMPING_MOCK_THINK_ONLY` (reasoning, no visible answer),
`LLMPING_MOCK_SERIAL` (one file read per tool turn),
`LLMPING_MOCK_EMPTY` (HTTP 200 with no content and no reasoning),
`LLMPING_MOCK_WRONG_ANSWER` (plausible text that fails the scenario's
checks), `LLMPING_MOCK_NO_NAMED_TOOL_CHOICE` (thinking-mode validation:
a named `tool_choice` is a 400) and `LLMPING_MOCK_REASONING_PASSTHROUGH`
(the deepseek thinking-mode round-trip: the reasoning channel streams
empty on tool turns, and a continuation that drops the field is a 400),
and `LLMPING_MOCK_CONTENT_CHUNKS` (Mistral's typed-chunk reasoning: the
answer and the thinking trace arrive as chunks inside a list-valued
`content`, and an assistant message that carries `reasoning_content` back
is a 422).

## License

MIT — see [LICENSE](LICENSE).
