# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A command-line research assistant that demonstrates how an application talks to an LLM. Given a question, it plans 3 to 5 sub-questions, answers each, and synthesizes a schema-validated JSON report. It calls open-weight models (default `openai/gpt-oss-20b`) through Groq's free API using the native `groq` Python SDK. The code is deliberately explicit (hand-written retries, visible error taxonomy, structured logs) so each mechanism can be read and tested.

Stack: Python 3.14, `uv`, `groq`, `httpx`, `pydantic` + `pydantic-settings`, `structlog`, `pytest`. `blueprint.md` is the original plan; `docs/FAILURES.md` is the failure catalog and the best record of what was observed; `README.md` is the user-facing doc.

The generated report comes from model knowledge only (no web, no sources). Its structure is validated; its facts are not.

## Commands

- `uv run research "question" [--json] [--model ID --temperature F --top-p F --seed N --max-tokens N]`. With `--json`, stdout is only the report (pipes into `jq`); logs and the run summary go to stderr. Exit codes: 0 ok, 2 bad config/flag/question, 3 API failure, 4 no valid report.
- `uv run pytest`: offline suite (245 tests, no key, no network, under a second). `uv run pytest -m live`: 4 tests against the real API (spend tokens; skip without a key). One test: `uv run pytest tests/test_retry.py::test_name`.
- `uv run python labs/<script>.py ...` from the repo root (they read `.env` from the current directory): `raw_http.py chat|stream|models`, `params_lab.py temp|topp|seed|tokens|effort|models`, `instructions_lab.py system|memory|injection`, `structured_lab.py modes|repair|report`, `failures_lab.py api|net|llm`, `retry_demo.py`, `retry_live.py badkey|unreachable|burst`, `logging_demo.py`.
- Logs: `logs/*.jsonl` (gitignored), one JSON object per line; query with `jq`.

## Layout

`src/research_assistant/`
- `config.py`: `Settings` (pydantic-settings), `get_settings()` (cached, exits 2 on bad config), `with_overrides()` (re-validates CLI flags), `exit_invalid()`.
- `errors.py`: taxonomy with a `retryable` flag. `TransientError` (> `RateLimitedError` with `retry_after`); `PermanentError` (> `AuthError`, `ModelNotFoundError`, `BadRequestError`); `ModelOutputError` (> `TruncatedError`, `EmptyOutputError`).
- `llm_client.py`: `GroqClient.chat()` (exactly one attempt), `chat_retrying()`, `LLMResult`, `map_exception()` (the only place SDK/httpx exceptions are translated), `parse_duration()`.
- `retry.py`: `retry_call()` and `backoff_delay()`; `sleep`/`clock`/`rng` are injectable.
- `structured.py`: `generate_structured()`, `response_format_for()`, `StructuredOutputError`.
- `schemas.py`: `SubQuestions`, `Answer`, `Finding`, `ResearchReport` (all `extra="forbid"`).
- `pipeline.py`: `run_research()`, `Metered` (per-stage token/call accounting), `RunResult`, `PipelineError` (subclasses `InvalidQuestionError`, exit 2, and `RunDeadlineError`, exit 4). `StageStats` also counts HTTP `attempts` and `unmetered_calls` (output Groq rejected without usage, so token totals are a lower bound).
- `checks.py`: `repetition_ratio()` / `looks_repetitive()`.
- `logging_setup.py`: `configure_logging()`, `new_request_id()`, `get_logger()`.
- `cli.py`: argument parsing, rendering, exit codes. `prompts/`: `load_prompt()` plus `plan_system`, `answer_system`, `synthesize_system`, `researcher_system`, `researcher_system_hardened` (`.txt`).

`tests/`: one `test_*.py` per module, plus `test_output_quality.py` and `test_live.py`; `helpers.py` (`ScriptedLLM`, `FakeSDK`, `FakeTime`, canned valid outputs, `trunc()`), `conftest.py` (autouse fixtures), `fixtures/` (real model output: a repetition loop, an honest refusal, a generated report).

## Architecture and behavior rules

- **Call chain:** `cli` -> `pipeline.run_research` -> `structured.generate_structured` -> `GroqClient.chat_retrying` -> `retry.retry_call` -> `GroqClient.chat`. Everything above `map_exception` branches on our error types and `retryable`, never on SDK exceptions.
- **Pipeline:** plan -> answer each sub-question -> synthesize; stages run sequentially (parallel calls would hit the token-per-minute limit sooner). A sub-question failing with a non-permanent `LLMError` is skipped and disclosed in the report's caveats; more than half failing raises `PipelineError`; any `PermanentError` aborts immediately. The pipeline overwrites the model's echoed `question` and `sub_question`. Questions must be 1 to 1000 characters (checked before any LLM call). Untrusted text is wrapped by `prompts.wrap_untrusted` in `<question>` / `<findings>` tags (our own tag names inside it are escaped to `&lt;`) and the prompts say to treat it as data. `MAX_RUN_S` bounds the whole run: it is checked between calls, caps retry waits and shortens each request's timeout, but cannot interrupt a request in flight.
- **Two separate retry budgets.** Transport retries (`MAX_ATTEMPTS`, `MAX_TOTAL_RETRY_S`): only `retryable` errors; full-jitter exponential backoff capped at 30s; a server `Retry-After` wins, unless it exceeds the remaining wall-clock budget, in which case give up at once. Repair retries (`MAX_REPAIRS`): invalid JSON, schema violations, or Groq's `json_validate_failed`; the model is shown its own bad reply plus a list of violations (field location and message only, never the offending values). The SDK client is built with `max_retries=0` (its default of 2 hides failures).
- **200 OK is not success.** `GroqClient.chat` raises `TruncatedError` on `finish_reason == "length"` (carrying the partial result) and `EmptyOutputError` on blank text.
- **Truncation is handled by cause** (`structured.py`): if the partial text is repetitive (ratio > 0.8) it is a runaway loop, so keep the token budget, do not echo the garbage, and send a short "be brief, don't repeat" nudge; otherwise double the budget (cap 8000, never below the current budget). Worst-case repair cost is `(MAX_REPAIRS + 1) x budget`.
- **Logging:** structlog JSON to **stderr and a file**, never stdout. Processor order matters: context -> level -> timestamp -> exception formatting -> redaction -> truncation -> JSON. Redaction replaces the exact configured key plus anything shaped like `gsk_...` and any field named exactly `api_key`, `groq_api_key` or `authorization` (lowercase; other casings are caught only by the value-based rules). Strings over 200 characters are truncated unless `LOG_FULL_TEXT`; the `exception` field is exempt (the error line is last in a traceback). Every line carries a `request_id` bound once per run.
- **Config:** env vars beat `.env` beat defaults; only `GROQ_API_KEY` is required (a `SecretStr`). `hide_input_in_errors=True` is load-bearing: pydantic otherwise prints roughly the first 11 and last 12 characters of a bad input, i.e. part of a key. `SEED=` left empty is an error (omit the line).

Defaults: `MODEL=openai/gpt-oss-20b`, `TIMEOUT_S=30`, `MAX_ATTEMPTS=4`, `MAX_TOTAL_RETRY_S=60`, `MAX_RUN_S=300`, `BACKOFF_BASE_S=1.0`, `MAX_REPAIRS=2`, `TEMPERATURE=0.2`, `TOP_P=1.0`, `SEED` unset, `MAX_COMPLETION_TOKENS=2000`, `LOG_LEVEL=INFO`, `LOG_FULL_TEXT=false`.

## Observed API and model facts (Groq free tier, Nov 2026, `openai/gpt-oss-20b`)

- Models available to the key included `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`. `llama-3.1-8b-instant` is retired (404 `model_not_found`).
- Limits seen in headers: 8000 tokens/min, 1000 requests. 429s also reported "RPM: Limit 30" (requests per minute) on `openai/gpt-oss-20b`. A real 429 said "Limit 8000, Used 6037, Requested 3250" with `retry-after: 10`. A full pipeline run uses about 5000 tokens, so back-to-back runs can wait 10s or more.
- A 413 whose error code is `rate_limit_exceeded` means one request exceeds the per-minute limit; waiting never helps, so it is `BadRequestError` (permanent).
- `gpt-oss` is a reasoning model: reasoning tokens ranged from 6 to 1998 for similar prompts and count against `max_completion_tokens`; a small budget gives HTTP 200, empty text, `finish_reason: length`. `reasoning_effort` (low/medium/high) is accepted and scaled reasoning tokens roughly 6 / 122 / 261 on one prompt.
- `response_format` `json_object` returns 400 unless the word "json" appears in the messages. `json_schema` (with and without `strict`) works with pydantic-generated schemas including `$defs`. Prompt-only JSON requests produced markdown, and in one case a reply that closed an array with `}`.
- Temperature 0 gave identical text in every sample; `seed` at temperature 1.0 gave 2 distinct outputs of 4 (best effort); `top_p=0.05` matched temperature 0. Temperature 2.0 once produced a garbled "CEK" for "BCE". Small samples throughout.
- Failures reproduced live: fabricated DOIs (3 of 3 not found on doi.org/Crossref), a runaway repetition loop (`K. K. K.` x498), reasoning exhausting the whole budget, valid JSON with the wrong key (`sub_questions`), indirect prompt injection succeeding (2/2 plain prompt, 1/2 with the hardened prompt). Overconfidence and unprompted refusals were not reproduced. See `docs/FAILURES.md` for the full table with status per entry.
- A 50ms *read* timeout produced `APITimeoutError` (a subclass of `APIConnectionError`), but a 1ms *total* timeout produced a plain connection error (`Network is unreachable`): you get the first thing that fails, not the one you aimed for.

## Testing

- Tests never read the real `.env` or environment (autouse fixtures clear every config variable and route logs to a tmp file). `ScriptedLLM` replaces the client in structured/pipeline tests; `FakeSDK` replaces the SDK in client tests; `FakeTime` makes retry tests instant.
- The offline suite was validated by mutation: 27 distinct deliberate breakages (redaction off, `Retry-After` ignored, hidden SDK retries on, threshold changes, and so on); 26 caught and 1 equivalent (two redundant loop guards; removing both is caught).
- **When mutation-testing, set `PYTHONDONTWRITEBYTECODE=1` and delete `__pycache__` between runs.** A same-size edit (e.g. `0.8` to `0.3`) can leave stale bytecode that keeps running the mutated code after the file is restored; this produced false results once.
- A test asserting a secret is absent must use a value that survives pydantic's abbreviation (marker strings at both ends), or it passes vacuously.
- Tests should not depend on path length or the developer's environment: one test passed only because the project path was short (see below).
- Live tests cost tokens and are excluded by default (`addopts = "-m 'not live'"`; a later `-m live` overrides it).

## Decisions and rejected alternatives

- Groq only. Local Ollama was rejected (no GPU, and the goal was hosted-API experience); a Gemma/Google path and a two-provider adapter layer were considered and dropped. A Google AI Pro plan does not include Gemini API access.
- Hand-written retries instead of the SDK's or a library's, so the mechanics are visible.
- `json_schema` response format plus our own pydantic validation, not trusting the API's promise.
- Prompts are files; schemas double as the API schema and the validator.
- Scope v1 excludes web search, tool calling, document reading and streaming.

## Bugs found while building (fixed)

- Logs went to stdout, so `research --json | jq` never worked; now stderr.
- `load_prompt(name, **vars)` could not fill a `$name` placeholder; `name` is positional-only.
- Log truncation cut tracebacks, deleting the final error line; found only in a fresh clone at a longer path. `exception` is now exempt and a path-independent regression test exists.
- The first repetition detector threshold (0.5) flagged templated but legitimate text; raised to 0.8 (loop scored 0.99, prose about 0.02).
- A similarity metric using `difflib.SequenceMatcher` on long strings was badly wrong (`autojunk` discards common characters); use word-level comparison with `autojunk=False`.
- Truncation used to double the token budget for every cause, which just paid for more repetition on loops.

## Known gaps

- A repetition loop that ends before the token limit, and partial loops, are not detected (`looks_repetitive` is only consulted after `finish_reason: length`).
- Fabricated citations and circular "support" text (support restating the claim; seen in one of two generated reports) are not detected.
- Model-side behavior (accuracy, variation, fabrication) has no automated tests; the live suite is 4 tests.
- Single provider, no streaming, no caching, no concurrency.

## Secrets and safety

`.env` holds the Groq key and is gitignored; only `.env.example` is committed. 429 error messages contain the Groq organization ID, so scrub logs before sharing them. `tests/fixtures/` and `docs/` contain no key-shaped strings.
