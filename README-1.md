# Research Assistant

A small command-line research assistant, built as a **learning project** to understand how an application talks to a large language model: what goes over the wire, how instructions are passed, how sampling parameters change the output, and how things fail.

You give it a research question. It plans a few sub-questions, answers each one, and combines the answers into a validated JSON report. It calls NVIDIA's hosted Nemotron models (default `nvidia/nemotron-3.5-super-vl-120b-a12b`) through the OpenAI-compatible API at `integrate.api.nvidia.com`, using plain `httpx` (no SDK). It started on Groq; that history is kept in `docs/FAILURES.md`.

> **Read this first:** the model answers from its own training knowledge. There is no web search and no sources. In our own testing, when asked directly for citations it invented DOIs that do not exist. The report's structure is checked automatically; **its facts are not.** Treat it as a demonstration of an LLM application, not as a research tool you can trust.

## What it demonstrates

- **Raw requests and responses**: the same call made with plain HTTP and with the SDK (`labs/raw_http.py`).
- **Config from `.env`**, validated at startup so a bad value fails immediately.
- **Structured JSON logs** with a per-run request ID, token counts, timings and rate-limit headers. API keys are redacted and long text is truncated.
- **An error taxonomy** that turns every API failure into "retry this" or "never retry this".
- **Hand-written, bounded retries**: exponential backoff with jitter, a wall-clock budget, and respect for the server's `Retry-After`. The SDK's own hidden retries are switched off.
- **Structured output**: the model is asked for JSON matching a schema, the reply is validated, and invalid replies are sent back to the model to repair, within a separate bounded budget.
- **Truncation handled by cause**: a model that runs out of tokens while "thinking" gets more room; one stuck in a repetition loop does not.
- **Prompts as files**, and a look at prompt injection.
- **Tests**: an offline suite using scripted fakes and saved real model output, plus live tests against the real API.

## Quick start

You need [uv](https://docs.astral.sh/uv/) (it installs Python 3.14 for you) and an NVIDIA API key from <https://build.nvidia.com> (open a model page and use **Generate API Key**; the key itself starts with `nvapi-`, it is not the code sample next to it). NVIDIA describes this free API as a trial for evaluation and prototyping, with limits it does not publish.

```bash
git clone https://github.com/MekalaAkul/Research-Assistant.git && cd Research-Assistant
uv sync
cp .env.example .env        # then edit .env and set NVIDIA_API_KEY=...
uv run research "Why did the Bronze Age collapse?"
```

`.env` is gitignored. Never commit your key.

## Usage

```bash
uv run research "your question"                         # readable report
uv run research --json "your question" | jq .           # JSON only on stdout, logs on stderr
uv run research --temperature 0 --seed 7 "your question"
uv run research --model nvidia/nemotron-3-ultra-550b-a55b "your question"
```

Flags: `--model`, `--temperature`, `--top-p`, `--seed`, `--max-tokens`, `--json`. They override `.env` and are validated the same way.

The report contains a summary, key findings (each with a claim and support), an overall confidence (`low`/`medium`/`high`), open questions, and caveats. A run prints a short summary to stderr: calls made, tokens used, time taken, and per-stage numbers.

**Exit codes:** `0` success · `2` bad config, flag or question · `3` API failure (bad key, rate limit that outlasted the retry budget, network) · `4` the model never produced a valid report, or the run exceeded `MAX_RUN_S`.

**Limits:** NVIDIA does not publish rate limits for this API, and in testing (10 requests, 3 at a time) none was hit, so the exact behaviour of a 429 is still unknown. The retry logic honours a `Retry-After` header if one ever arrives and otherwise backs off with jitter. Reasoning models think before answering, so a single call can take from about one second to well over half a minute.

## Configuration

Only `NVIDIA_API_KEY` is required. Everything else is optional and set in `.env` or the environment (the environment wins).

| Variable | Default | Meaning |
|---|---|---|
| `NVIDIA_API_KEY` | (required) | Your NVIDIA key |
| `NVIDIA_BASE_URL` | `https://integrate.api.nvidia.com/v1` | https only |
| `MODEL` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Model id. `nvidia/nemotron-3-ultra-550b-a55b` also has a profile; any other id gets the most conservative request. `uv run python labs/nvidia_probe.py models --go` lists what your key can use |
| `REASONING_EFFORT` | `high` | `none` or `high` (the two values both known models list) |
| `STRUCTURED_MODE` | `auto` | `auto`: the API enforces the JSON schema; `prompt`: the schema is written into the prompt |
| `LLM_CONCURRENCY` | `3` | Parallel LLM calls (1 to 8); used by the web pipeline, not yet by this one |
| `TAVILY_API_KEY` | unset | For web search (<https://app.tavily.com>, the key starts with `tvly-`). Blank counts as missing. Not used yet by `research`; the search and fetch pieces exist and are tested |
| `SEARCH_DEPTH` | `basic` | `basic` costs 1 Tavily credit per search, `advanced` 2 |
| `SEARCH_RESULTS` | `8` | Results per search (1 to 20) |
| `FETCH_TIMEOUT_S` | `10` | Time limit for fetching one page, redirects included |
| `TIMEOUT_S` | `120` | Per-request timeout |
| `MAX_ATTEMPTS` | `4` | Total tries per call, including the first |
| `MAX_TOTAL_RETRY_S` | `120` | Wall-clock cap across all retries, per LLM call |
| `MAX_RUN_S` | `1200` | Wall-clock cap for a whole run; past it the run aborts (exit code 4) |
| `BACKOFF_BASE_S` | `1.0` | Base for exponential backoff |
| `MAX_REPAIRS` | `2` | Times an invalid reply may be sent back to the model to fix |
| `TEMPERATURE` | `0.2` | Sampling temperature (0 to 1) |
| `TOP_P` | `1.0` | Nucleus sampling cutoff |
| `SEED` | unset | Best-effort reproducibility (leave the line out, don't leave it empty) |
| `MAX_COMPLETION_TOKENS` | `8192` | Output budget (at most 32768, our own ceiling: the API accepted a million); reasoning models spend part of it thinking |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `LOG_FULL_TEXT` | `false` | Log full prompts and replies instead of truncating |

## Tests

```bash
uv run pytest            # offline: no key, no network, runs in about a second
uv run pytest -m live    # 4 tests against the real NVIDIA API (spends a few thousand tokens)
```

The offline suite covers config validation, error mapping, retry behaviour, the JSON repair loop, truncation handling, logging and redaction, the pipeline's failure rules and CLI exit codes. It was also checked by deliberately breaking the code to confirm the tests notice (27 ways originally, 25 more when the NVIDIA client was added, 50 more for web search and page fetching). The model's own behaviour (accuracy, fabricated citations, run-to-run variation) is **not** covered by automated tests; see the failure catalog.

## How it fits together

```
cli.py  ->  pipeline.py   plan -> answer each sub-question -> synthesize
                |
        structured.py     ask for JSON matching a schema, validate, repair
                |
        llm_client.py     one call to the NVIDIA API; logs it; maps errors to our own types
                |
         retry.py         bounded retries around that one call
```

```
src/research_assistant/   the application
  prompts/*.txt           system prompts, as plain files
tests/                    offline suite, live tests, real-output fixtures
labs/                     standalone experiments (see below)
docs/FAILURES.md          catalog of every failure we reproduced
blueprint.md              the original step-by-step plan
```

## Labs

Standalone scripts for exploring one idea at a time. Run them from the repo root (they read `.env` from the current directory):

| Script | What it shows |
|---|---|
| `labs/nvidia_probe.py plan\|all\|<check> [--go]` | What the hosted NVIDIA models, the NVIDIA reranker and Tavily really do (Phase 0 of the web-research upgrade). Sends nothing without `--go` |
| `labs/raw_http.py chat\|stream\|models` | **Legacy (Groq).** The raw HTTP request and response against Groq; still runs only while `GROQ_API_KEY` is in `.env` |
| `labs/params_lab.py temp\|topp\|seed\|tokens\|effort\|models` | One parameter at a time, several samples, measured |
| `labs/instructions_lab.py system\|memory\|injection` | System prompts, the model's lack of memory, prompt injection |
| `labs/structured_lab.py modes\|repair\|report` | Ways of asking for JSON, the repair loop, a live report |
| `labs/failures_lab.py api\|net\|llm` | Failures reproduced on purpose |
| `labs/retry_demo.py`, `labs/retry_live.py` | Retry policy offline, and against a real rate limit |
| `labs/logging_demo.py` | The structured logger, including deliberately leaking a key |
| `labs/nvidia_probe.py plan\|all\|<check> [--go]` | Phase 0 of the web-research upgrade: checks what the hosted NVIDIA models, the NVIDIA reranker and Tavily really do. Sends nothing without `--go` |

## The failure catalog

[`docs/FAILURES.md`](docs/FAILURES.md) lists each failure we hit, with what was observed, the cause, how the code handles it, and whether it was reproduced against the live API, locally, only simulated, or not at all. It also lists open issues. Sample sizes are small, and the document says so.

## Limitations

- Answers come from model knowledge only; nothing is verified against a source.
- One provider (NVIDIA) and mostly one model; results will differ on other models. A rate limit has never been observed, so that code path is tested only against scripted replies.
- Free-tier rate limits make it slow to run repeatedly.
- Two known gaps: a repetition loop that ends before the token limit is not detected, and nothing checks citations or whether a finding's "support" merely repeats its claim.
- Not production software: no authentication, no queueing, no caching, no streaming.
