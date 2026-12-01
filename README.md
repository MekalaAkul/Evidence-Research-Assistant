# Evidence Research Assistant

A command-line research assistant being rebuilt so that **every claim in its report traces to a web passage it actually holds**. It is the second project in a series. The first, [Research-Assistant](https://github.com/MekalaAkul/Research-Assistant), was a learning project about how an application talks to an LLM: it answered from model memory only, and in testing it invented DOIs that do not exist. This project keeps that foundation (the NVIDIA client, retries, structured output, logging, tests) and adds the missing piece: **evidence**.

> **Status: work in progress.** Phases 0, A and B of [`blueprint.md`](blueprint.md) Part 2 are done. Search and safe page fetching exist and are tested, but they are **not yet wired into `research`**. Today the command still runs the v1 pipeline, so its reports come from model knowledge only: the structure is validated, **the facts are not**.

## Where it is going

```
question
  -> plan (LLM)            sub-questions, each with search queries
  -> search (Tavily)       candidate URLs (leads, never evidence)
  -> fetch + extract       SSRF-guarded fetch, clean text, drop boilerplate
  -> chunk                 passages with exact offsets into the stored page
  -> rank                  BM25, then a cross-encoder reranker, with a score trace
  -> gate (code)           not enough evidence? say "insufficient", never fall back to memory
  -> answer (LLM)          claims that cite sentence IDs
  -> verify (second LLM)   only "supported" claims survive
  -> synthesize + assemble report with sources, evidence and ranking trace
```

Nine invariants define success (full table in [`blueprint.md`](blueprint.md) section 1). Among them: no claim without a valid citation; URLs, quotes, scores and confidence are written by code, never by the model; weak claims are removed rather than softened; page content is data and never steers the app; nothing degrades silently. What this **cannot** promise: sources can be wrong and a verifier can be fooled. The goal is traceability and abstention, not truth.

| Phase | Delivers | State |
|---|---|---|
| 0 | What NVIDIA and Tavily really do; model bake-off | done (`docs/NVIDIA_NOTES.md`) |
| A | Swap Groq for NVIDIA Nemotron; shared error taxonomy | done |
| B | Tavily search and hostile-URL-safe fetching | done |
| C | Extraction and chunking | done |
| D | Ranking and sufficiency gate | planned |
| E | Calibrate thresholds on a golden set | planned |
| F | Grounded answers and verifier | planned |
| G | End-to-end web pipeline | planned |
| H | CLI, trace, cache | planned |
| I | Adversarial and live acceptance | planned |
| J | Scanned-PDF fallback (only if needed) | conditional |

## What exists today

- **Nemotron client** over plain `httpx` (no SDK) with per-model request profiles, `stream:false`, and a 200-is-not-success rule (truncation and empty output are errors).
- **Hand-written retries**: full-jitter exponential backoff, `Retry-After` honoured, a wall-clock budget, and a separate repair budget for invalid JSON.
- **Structured output** using the API's `json_schema` mode plus our own pydantic validation, with truncation handled by cause (a repetition loop does not get more tokens; a thinking model does).
- **Web search** (`web/search.py`): Tavily, with full page text as a fallback source for sites that block us.
- **Safe fetching** (`web/fetch.py`): treats every URL as hostile. No IP-literal hosts in any spelling, only ports 80/443, every DNS answer checked and the connection pinned to the checked address (so DNS rebinding fails), redirects re-checked per hop, decoded-size and time caps, content-type sniffing, robots.txt obeyed.
- **Extraction** (`web/extract.py`, `web/pdf.py`): turns a page into clean text. Hidden elements, zero-width and bidirectional characters are removed (they are how a page talks to a model unseen); reference lists, "related articles" and comment sections are dropped; challenge screens, paywalls and link-only pages are refused with a reason. PDFs are read in a child process with an empty environment, a time limit and a memory limit. Our own fetch and the search provider's page text are both cleaned and the better one is kept.
- **Chunking** (`web/chunk.py`): cuts the text into passages of about 120 to 180 words that never cross a heading. Every passage is an exact slice of the stored text, so a quote can always be checked against it.
- **URL helpers** (`web/urls.py`): canonicalisation, dedupe keys, registrable domains, secret-redacting URLs.
- **Structured JSON logs** with a per-run request ID; keys are redacted by name and by shape (`nvapi-`, `tvly-`).
- **953 offline tests** (no key, no network, about six seconds), checked by deliberate breakage: 27 mutations on the original code, 25 more for the NVIDIA client, 50 more for search and fetch, 71 more for extraction and chunking.
- **Labs** and a **failure catalog** from the first project, plus new observations of the NVIDIA API.

## Quick start

You need [uv](https://docs.astral.sh/uv/) (it installs Python 3.14 for you) and an NVIDIA API key from <https://build.nvidia.com> (open a model page and use **Generate API Key**; the key starts with `nvapi-`). NVIDIA describes this free API as a trial for evaluation, with limits it does not publish. A Tavily key (<https://app.tavily.com>, starts with `tvly-`) is only needed for the search labs for now.

```bash
git clone https://github.com/MekalaAkul/Evidence-Research-Assistant.git && cd Evidence-Research-Assistant
uv sync
cp .env.example .env        # then edit .env and set NVIDIA_API_KEY=...
uv run research "Why did the Bronze Age collapse?"     # v1 behaviour: model knowledge only
uv run pytest                                          # offline suite
```

`.env` is gitignored. Never commit your keys.

**Privacy:** questions go to NVIDIA, and (once web mode lands) search queries go to Tavily and fetched page text goes to NVIDIA. Do not ask anything confidential.

## Usage (current)

```bash
uv run research "your question"                         # readable report
uv run research --json "your question" | jq .           # JSON only on stdout, logs on stderr
uv run research --temperature 0 --seed 7 "your question"
uv run research --model nvidia/nemotron-3-ultra-550b-a55b "your question"
```

Flags: `--model`, `--temperature`, `--top-p`, `--seed`, `--max-tokens`, `--json`.

**Exit codes:** `0` success · `2` bad config, flag or question · `3` API failure · `4` no valid report, or the run exceeded `MAX_RUN_S`.

## Configuration

Only `NVIDIA_API_KEY` is required. Everything else is optional, set in `.env` or the environment (the environment wins).

| Variable | Default | Meaning |
|---|---|---|
| `NVIDIA_API_KEY` | (required) | Your NVIDIA key |
| `NVIDIA_BASE_URL` | `https://integrate.api.nvidia.com/v1` | https only |
| `MODEL` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Model id. `nvidia/nemotron-3-ultra-550b-a55b` also has a profile; any other id gets the most conservative request |
| `REASONING_EFFORT` | `high` | `none` or `high` |
| `STRUCTURED_MODE` | `auto` | `auto`: the API enforces the schema; `prompt`: the schema is written into the prompt |
| `LLM_CONCURRENCY` | `3` | Parallel LLM calls (1 to 8); for the web pipeline, not used yet |
| `TAVILY_API_KEY` | unset | Web search key. Blank counts as missing |
| `SEARCH_DEPTH` | `basic` | `basic` = 1 Tavily credit per search, `advanced` = 2 |
| `SEARCH_RESULTS` | `8` | Results per search (1 to 20) |
| `FETCH_TIMEOUT_S` | `10` | Time limit for fetching one page, redirects included |
| `TIMEOUT_S` | `120` | Per-request timeout |
| `MAX_ATTEMPTS` | `4` | Total tries per call, including the first |
| `MAX_TOTAL_RETRY_S` | `120` | Wall-clock cap across all retries, per LLM call |
| `MAX_RUN_S` | `1200` | Wall-clock cap for a whole run |
| `BACKOFF_BASE_S` | `1.0` | Base for exponential backoff |
| `MAX_REPAIRS` | `2` | Times an invalid reply may be sent back to fix |
| `TEMPERATURE` | `0.2` | Sampling temperature (0 to 1) |
| `TOP_P` | `1.0` | Nucleus sampling cutoff |
| `SEED` | unset | Best-effort reproducibility (omit the line, don't leave it empty) |
| `MAX_COMPLETION_TOKENS` | `8192` | Output budget (at most 32768, our own ceiling) |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `LOG_FULL_TEXT` | `false` | Log full prompts and replies instead of truncating |

## Tests

```bash
uv run pytest            # offline: no key, no network
uv run pytest -m live    # 4 tests against the real NVIDIA API (spends tokens)
```

Model behaviour (accuracy, fabricated citations, run-to-run variation) is **not** covered by automated tests; see the failure catalog.

## Layout

```
src/research_assistant/
  cli.py  pipeline.py        v1 pipeline: plan -> answer -> synthesize
  structured.py              ask for JSON, validate, repair
  llm_client.py  retry.py    one NVIDIA call, bounded retries
  errors.py  config.py  logging_setup.py  http_util.py  checks.py  schemas.py
  web/
    search.py                Tavily behind a SearchProvider protocol
    fetch.py                 SSRF-guarded fetcher
    urls.py                  canonical URLs, domains, redaction
    extract.py  pdf.py       page or PDF -> one clean document (or a reason there is none)
    chunk.py                 document -> passages, each an exact slice
  prompts/*.txt              system prompts as plain files
tests/                       offline suite, live tests, real-output fixtures
labs/                        standalone experiments
docs/NVIDIA_NOTES.md         what the NVIDIA API and models actually do (observed)
docs/FAILURES.md             every failure reproduced, with status
blueprint.md                 Part 1: the original plan. Part 2: this project's plan
RepairBlueprints.md          the fix plan from the v1 read-through
```

## Labs

Run from the repo root (they read `.env` from the current directory).

| Script | What it shows |
|---|---|
| `labs/nvidia_probe.py plan\|all\|<check> [--go]` | What the NVIDIA models, the NVIDIA reranker and Tavily really do. Sends nothing without `--go` |
| `labs/nvidia_cases.py` | The 12 answer + 12 verification cases used as a regression set (`nvidia_probe.py bakeoff --go`) |
| `labs/params_lab.py`, `instructions_lab.py`, `structured_lab.py`, `failures_lab.py` | Parameters, prompts and injection, JSON modes, deliberate failures |
| `labs/retry_demo.py`, `labs/retry_live.py`, `labs/logging_demo.py` | Retry policy, rate limits, structured logging |
| `labs/raw_http.py` | **Legacy (Groq).** Raw HTTP against Groq |

## Known limitations

- Web mode is not built yet; current reports are model knowledge only.
- A rate limit has never been observed on the NVIDIA API, so the 429 path is tested against scripted replies only.
- The hosted reranker's documented limits were not enforced in testing, and its quality on plain web text is unproven; Phase E decides between it and a local model.
- A repetition loop that ends before the token limit is not detected.
- Not production software: no authentication, queueing, streaming or caching.

## Further reading

[`docs/NVIDIA_NOTES.md`](docs/NVIDIA_NOTES.md) · [`docs/FAILURES.md`](docs/FAILURES.md) · [`blueprint.md`](blueprint.md)
