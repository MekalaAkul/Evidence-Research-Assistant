# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A **learning project**: a research assistant that calls open-weight models (default `openai/gpt-oss-20b`) through Groq's native `groq` SDK. The user wants to understand how an app talks to an LLM (wire format, instructions, parameters, and every API-side and model-side failure). `blueprint.md` is the original plan; `docs/FAILURES.md` is the failure catalog and the best record of what was actually observed.

Work step by step: explain concepts, demonstrate a real failure, then pause for the user. Groq only; Ollama/local models and a multi-provider adapter were considered and rejected. The machine has no GPU.

## Commands

- `uv run research "question" [--json] [--temperature F --model ID --seed N --max-tokens N]`: run the pipeline. With `--json`, stdout is *only* the report, so it pipes into `jq`. Exit codes: 0 ok, 2 bad config/flags/question, 3 API failure, 4 no valid report.
- `uv run pytest`: offline suite (no key, no network, ~0.5s). `uv run pytest -m live`: 4 live tests against Groq (spends tokens; skipped without a key). Single test: `uv run pytest tests/test_retry.py::test_name`.
- `uv run python labs/<script>.py ...`: standalone experiments (`raw_http`, `params_lab`, `failures_lab api|net|llm`, `structured_lab modes|repair|report`, `instructions_lab`, `retry_demo`, `retry_live`). Run from the repo root: they read `.env` from the current directory.
- Logs: `logs/*.jsonl` (gitignored), one JSON object per line; query with `jq`.

## Architecture (the parts that span files)

- **Pipeline** (`pipeline.py`): plan -> answer each sub-question -> synthesize a `ResearchReport`, stages sequential (the free tier allows 8000 tokens/min). A failed sub-question is skipped and disclosed in the report's caveats; more than half failing aborts; a `PermanentError` aborts at once. The pipeline overwrites the model's echoed `question` and `sub_question` fields rather than trusting them.
- **Layering:** `pipeline` -> `structured.generate_structured` -> `GroqClient.chat_retrying` -> `retry.retry_call` -> `GroqClient.chat` (exactly one attempt). `llm_client.map_exception` is the only place Groq/httpx exceptions are translated into our taxonomy (`errors.py`); everything above it branches on `retryable` and on type.
- **Two separate retry budgets:** transport retries (`MAX_ATTEMPTS`, network/429/5xx, with jitter and `Retry-After`) and repair retries (`MAX_REPAIRS`, invalid JSON or schema violations, which send the model its own mistake). The SDK's own retries are disabled (`max_retries=0`; the SDK default is 2 and hides failures).
- **Truncation is handled by cause** (`structured.py`): a runaway repetition loop (`checks.looks_repetitive`, threshold 0.8) keeps the token budget and gets a "be short" nudge; anything else doubles it (cap 8000). Reasoning models can spend the entire budget on hidden reasoning and return an empty answer with HTTP 200, so `finish_reason == "length"` raises `TruncatedError`.
- **Prompts are data** in `src/research_assistant/prompts/*.txt`, loaded with `load_prompt` (`$placeholders`). Untrusted text goes inside `<question>`/`<findings>` tags and the prompts say to treat it as data.
- **Logging** (`logging_setup.py`): structlog JSON to **stderr** and a file, never stdout. Redaction and truncation processors run on every event, last in the chain.
- **Config** (`config.py`): pydantic-settings, fail-fast, exit 2. Env vars beat `.env` beat defaults; CLI flags go through `with_overrides`, which re-validates. `hide_input_in_errors=True` is load-bearing: pydantic otherwise prints the head and tail of a bad key.

## Testing notes

- Tests never read the real `.env` or environment (`tests/conftest.py` autouse fixtures); `tests/helpers.py` has `ScriptedLLM`, `FakeSDK`, `FakeTime` and canned valid outputs. `tests/fixtures/` holds real model output (a repetition loop, an honest refusal, a generated report).
- **When mutation-testing, set `PYTHONDONTWRITEBYTECODE=1` and delete `__pycache__` between runs.** A same-size source edit (e.g. `0.8` -> `0.3`) can leave stale bytecode that makes a restored file still run the mutated code; this produced false results once.
- A test that asserts a secret is absent must use a secret that survives pydantic's abbreviation (marker strings at both ends), or it passes vacuously.

## Model facts that matter (Groq free tier, Nov 2026)

`llama-3.1-8b-instant` is retired (404). `openai/gpt-oss-20b` is a reasoning model: reasoning tokens ranged 6 to 1998 for similar prompts. Limits: 8000 tokens/min, 1000 requests/day. `response_format` `json_object` requires the word "json" in the messages; `json_schema` works.

## Secrets

`.env` holds the Groq key and is gitignored; commit only `.env.example`. 429 error messages contain the organization ID, so scrub logs before sharing them.
