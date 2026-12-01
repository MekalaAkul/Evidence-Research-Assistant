# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A command-line research assistant that demonstrates how an application talks to an LLM. Given a question, it plans 3 to 5 sub-questions, answers each, and synthesizes a schema-validated JSON report. It calls NVIDIA's hosted Nemotron models (default `nvidia/nemotron-3.5-super-vl-120b-a12b`) through the OpenAI-compatible API using plain `httpx`; it started on Groq (history below). The code is deliberately explicit (hand-written retries, visible error taxonomy, structured logs) so each mechanism can be read and tested.

Stack: Python 3.14, `uv`, `httpx`, `pydantic` + `pydantic-settings`, `structlog`, `pytest`. `blueprint.md` is the plan (Part 1 the original Groq project, Part 2 the web-research upgrade being built phase by phase; Phases 0, A, B and C are done); `docs/NVIDIA_NOTES.md` is what we observed from the NVIDIA API; `docs/FAILURES.md` is the failure catalog and the best record of what was observed; `README.md` is the user-facing doc.

The generated report comes from model knowledge only (no web, no sources). Its structure is validated; its facts are not.

## Commands

- `uv run research "question" [--json] [--model ID --temperature F --top-p F --seed N --max-tokens N]`. With `--json`, stdout is only the report (pipes into `jq`); logs and the run summary go to stderr. Exit codes: 0 ok, 2 bad config/flag/question, 3 API failure, 4 no valid report.
- `uv run pytest`: offline suite (953 tests, no key, no network, under a second). `uv run pytest -m live`: 4 tests against the real API (spend tokens; skip without a key). One test: `uv run pytest tests/test_retry.py::test_name`.
- `uv run python labs/<script>.py ...` from the repo root (they read `.env` from the current directory): `raw_http.py chat|stream|models`, `params_lab.py temp|topp|seed|tokens|effort|models`, `instructions_lab.py system|memory|injection`, `structured_lab.py modes|repair|report`, `failures_lab.py api|net|llm`, `retry_demo.py`, `retry_live.py badkey|unreachable|burst`, `logging_demo.py`, `nvidia_probe.py plan|all|models|minimal|reasoning|structured|errors|concurrency|rerank|tavily|bakeoff` (Phase 0 of blueprint.md Part 2: sends nothing without `--go`; needs `NVIDIA_API_KEY`, and `TAVILY_API_KEY` for the Tavily check).
- Logs: `logs/*.jsonl` (gitignored), one JSON object per line; query with `jq`.

## Layout

`src/research_assistant/`
- `config.py`: `Settings` (pydantic-settings; includes the optional `tavily_api_key`, `search_depth`, `search_results`, `fetch_timeout_s`), `get_settings()` (cached, exits 2 on bad config), `with_overrides()` (re-validates CLI flags), `exit_invalid()`.
- `http_util.py`: `message_from()` / `code_from()` / `clip()`: one readable line from any error body (JSON in several shapes, or plain text). Shared by the LLM and search clients.
- `web/urls.py`: `canonical_url()`, `dedupe_key()`, `registrable_domain()` (public-suffix list bundled, no network), `redact_url()`, `is_ip_literal_host()`.
- `web/search.py`: `TavilySearch` (implements the `SearchProvider` protocol), `SearchHit`, `SearchResponse`. Search results are leads, not evidence.
- `web/fetch.py`: `SafeFetcher.fetch()` / `fetch_many()`, `FetchResult`, `FetchFailure` (failures are values with a stable `reason`), and the network guard (`ip_allowed`, `GuardedBackend`, `GuardedTransport`).
- `web/extract.py`: `extract_document(fetched, hit) -> ExtractedDoc | ExtractionFailure` (never raises), `normalize_text()`, `clean_markup()`, `prune_hidden()`, `score_quality()`, `choose()`. `web/pdf.py`: `extract_pdf()` (child process) and `reflow()`. `web/chunk.py`: `chunk_document(doc, canonical_url, source_id) -> list[Passage]`, `split_sentences()`, `count_words()`; `Passage.context()` is what a ranker or model should see.
- `errors.py`: taxonomy with a `retryable` flag. `ServiceError` is the root; `LLMError` is one branch and `SearchError` (`SearchTransientError` > `SearchRateLimitedError`, `SearchAuthError`, `SearchQuotaError`, `SearchRequestError`) and `RankerUnavailableError` are others, deliberately NOT LLMErrors so the pipeline cannot skip them like a failed sub-question. LLM branch: `TransientError` (> `RateLimitedError` with `retry_after`); `PermanentError` (> `AuthError`, `ModelNotFoundError`, `BadRequestError`); `ModelOutputError` (> `TruncatedError`, `EmptyOutputError`).
- `llm_client.py`: `NvidiaClient(settings, model=...)`: `chat()` (exactly one HTTP request), `chat_retrying()`, `LLMResult`, `map_response()` / `map_transport()` (the only places HTTP replies and httpx exceptions are translated), `PROFILES` / `profile_for()` (what each known model accepts; unknown models get the conservative request).
- `retry.py`: `retry_call()`, `backoff_delay()` and `parse_retry_after()` (seconds or HTTP date; negative, NaN, infinite or junk counts as absent); `sleep`/`clock`/`rng` are injectable.
- `structured.py`: `generate_structured(llm, settings, messages, cls, check=None)`, `response_format_for()`, `extract_json()`, `StructuredOutputError` (has `history` and `last_obj`).
- `schemas.py`: `SubQuestions`, `Answer`, `Finding`, `ResearchReport` (all `extra="forbid"`).
- `pipeline.py`: `run_research()`, `Metered` (per-stage token/call accounting), `RunResult`, `PipelineError` (subclasses `InvalidQuestionError`, exit 2, and `RunDeadlineError`, exit 4). `StageStats` also counts HTTP `attempts` and `unmetered_calls` (replies that came back without usage, so token totals are a lower bound).
- `checks.py`: `repetition_ratio()` / `visible_ratio()` / `looks_repetitive()`.
- `logging_setup.py`: `configure_logging()`, `new_request_id()`, `get_logger()`.
- `cli.py`: argument parsing, rendering, exit codes. `prompts/`: `load_prompt()` plus `plan_system`, `answer_system`, `synthesize_system`, `researcher_system`, `researcher_system_hardened` (`.txt`).

`tests/`: one `test_*.py` per module, plus `test_output_quality.py`, `test_live.py` and `test_nvidia_probe.py` (the Phase 0 lab); `web_fixtures.py` (an invented river-delta article as HTML and markdown, and `make_pdf()` which builds real PDFs, including encrypted ones, with no copyrighted text); `helpers.py` (`ScriptedLLM`, `FakeServer` + `client_for()` for the NVIDIA client, `FakeTime`, canned valid outputs, `trunc()`), `conftest.py` (autouse fixtures), `fixtures/` (real model output: a repetition loop, an honest refusal, a generated report).

## Architecture and behavior rules

- **Call chain:** `cli` -> `pipeline.run_research` -> `structured.generate_structured` -> `NvidiaClient.chat_retrying` -> `retry.retry_call` -> `NvidiaClient.chat`. Everything above `map_response`/`map_transport` branches on our error types and `retryable`, never on HTTP statuses or httpx exceptions.
- **Pipeline:** plan -> answer each sub-question -> synthesize; stages run sequentially (parallel calls would hit the token-per-minute limit sooner). A sub-question failing with a non-permanent `LLMError` is skipped and disclosed in the report's caveats; more than half failing raises `PipelineError`; any `PermanentError` aborts immediately. The pipeline overwrites the model's echoed `question` and `sub_question`. Questions must be 1 to 1000 characters (checked before any LLM call). Untrusted text is wrapped by `prompts.wrap_untrusted` in `<question>` / `<findings>` tags (our own tag names inside it are escaped to `&lt;`) and the prompts say to treat it as data. `MAX_RUN_S` bounds the whole run: it is checked between calls, caps retry waits and shortens each request's timeout, but cannot interrupt a request in flight.
- **Two separate retry budgets.** Transport retries (`MAX_ATTEMPTS`, `MAX_TOTAL_RETRY_S`): only `retryable` errors; full-jitter exponential backoff capped at 30s; a server `Retry-After` wins, unless it exceeds the remaining wall-clock budget, in which case give up at once. Repair retries (`MAX_REPAIRS`): invalid JSON, schema violations, a failed caller `check`, or an output the API refused; the model is shown its own bad reply plus a list of violations (field location and message only, never the offending values). The HTTP client has no retries, no redirects and ignores proxy environment variables, so nothing happens behind our back.
- **200 OK is not success.** `NvidiaClient.chat` raises `TruncatedError` on `finish_reason == "length"` (carrying the partial result) and `EmptyOutputError` on blank text, a body that is not JSON, or no usable choice (`content` can be `null`).
- **Structured output:** `STRUCTURED_MODE=auto` sends `response_format` json_schema (observed enforced on both known models) and falls back once to prompt mode (schema written into the system message) if the API answers 400/422, without using a repair; a model with no profile starts in prompt mode. We accept the whole reply or exactly one fenced block as JSON, never "the first `{`". We validate with pydantic regardless.
- **Truncation is handled by cause** (`structured.py`): if the partial text is repetitive (word ratio > 0.8, or 200+ characters that are under half visible: Super VL once emitted ~1,950 invisible direction marks, which `split()` sees as one word) it is a runaway loop, so keep the token budget, do not echo the garbage, and send a short "be brief, don't repeat" nudge; otherwise double the budget (our ceiling 32768, never below the current budget). Worst-case repair cost is `(MAX_REPAIRS + 1) x budget`.
- **Logging:** structlog JSON to **stderr and a file**, never stdout. Processor order matters: context -> level -> timestamp -> exception formatting -> redaction -> truncation -> JSON. Redaction replaces the exact configured key plus anything shaped like `gsk_...`, `nvapi-...` or `tvly-...`, and any field named exactly `api_key`, `groq_api_key`, `nvidia_api_key`, `tavily_api_key` or `authorization` (lowercase; other casings are caught only by the value-based rules). Strings over 200 characters are truncated unless `LOG_FULL_TEXT`; the `exception` field is exempt (the error line is last in a traceback). Every line carries a `request_id` bound once per run.
- **Config:** env vars beat `.env` beat defaults; only `NVIDIA_API_KEY` is required (a `SecretStr`); `NVIDIA_BASE_URL` must be https; a leftover `GROQ_API_KEY` is ignored. `hide_input_in_errors=True` is load-bearing: pydantic otherwise prints roughly the first 11 and last 12 characters of a bad input, i.e. part of a key. `SEED=` left empty is an error (omit the line).

- **Web fetching (`web/fetch.py`) assumes every URL is hostile.** Only http/https, ports 80/443, no credentials, and no IP address as a host in any spelling (`127.1`, `2130706433`, `0x7f.0.0.1`...). A name is resolved ONCE per connection by `GuardedBackend`, EVERY answer must pass `ip_allowed` (public unicast only: multicast, NAT64, 6to4, Teredo and IPv4-mapped addresses are refused, though Python's `is_global` accepts some of them), and the connection then goes to that checked address, so DNS rebinding cannot redirect it. No keep-alive, so every request is re-resolved. Redirects are followed by us (max 5, each hop re-checked, https never down to http). Bodies are streamed with caps on DECODED bytes (5 MB html, 15 MB pdf), a wall-clock limit per fetch (`FETCH_TIMEOUT_S`), a content-type check that also reads the first bytes, and robots.txt is obeyed. `GuardedTransport` replaces httpx's private `HTTPTransport._pool`; real-socket tests pin that. Passing `transport=` to `SafeFetcher` REPLACES the guard and exists only for tests.
- **Web search (`web/search.py`):** Tavily with `include_raw_content="markdown"`, `include_answer=false` (its answer is unsourced model text) and `include_usage=true`. A search error is a `SearchError`, never an `LLMError`.
- **Extraction (`web/extract.py`) decides what text may ever be quoted.** The document text is the ONLY thing passages slice, citations point into and a verifier checks, so it must not contain what a reader cannot see: hidden elements (`prune_hidden` removes the `hidden` attribute, font-size:0, opacity:0 and more; raw trafilatura keeps three of those), comments, scripts, zero-width, bidi and tag characters (all Unicode Cf/Cc). Reference lists, "related articles", comments and similar sections are dropped by heading (whole-heading match, so "Related work" survives) and citation-shaped runs of 3+ lines are dropped even without a heading. Challenge screens, paywalls and near-empty pages are refused with a reason; quality below 0.4 is refused. Our fetched text and the provider's `raw_content` are BOTH processed and the better wins (a tie goes to ours); what lost is recorded in `attempts`. Dates come from markup only and are labelled "estimated" (never guessed from body text, never scored); the title must match a real `<title>`, `og:title` or `<h1>`. Numeric superscripts become `^N` (exponents keep their meaning), ligatures become letters. PDFs are parsed in a child process with an empty environment, a timeout and a memory limit; a hyphen at a line end is kept, never deleted (no dictionary to tell a split word from a compound).
- **Chunking (`web/chunk.py`):** every passage is an exact slice of the document text (I6) and never crosses a heading. A paragraph of up to 220 words is one unit; only a longer one is cut at sentence boundaries, and only then do neighbours share one sentence. Sizes: aim 120 to 180 words, never over 220, leftovers under 25 merge within the section (a whole section under 25 is kept). A table that fits is one unit; a bigger one is cut between rows with its header shown (`Passage.header`) but not quoted. Words are counted without table pipes (`count_words`).

Defaults: `MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b`, `REASONING_EFFORT=high`, `STRUCTURED_MODE=auto`, `LLM_CONCURRENCY=3`, `TIMEOUT_S=120`, `MAX_ATTEMPTS=4`, `MAX_TOTAL_RETRY_S=120`, `MAX_RUN_S=1200`, `BACKOFF_BASE_S=1.0`, `MAX_REPAIRS=2`, `TEMPERATURE=0.2` (0 to 1), `TOP_P=1.0`, `SEED` unset, `MAX_COMPLETION_TOKENS=8192`, `LOG_LEVEL=INFO`, `LOG_FULL_TEXT=false`.

## Observed API and model facts (NVIDIA, 2026-12-01; full table in `docs/NVIDIA_NOTES.md`)

- `integrate.api.nvidia.com/v1/chat/completions`, bearer key. `stream` defaults to TRUE, so we always send `stream:false`. Wire name for the budget is `max_tokens`.
- `nvidia/nemotron-3.5-super-vl-120b-a12b` (answers) and `nvidia/nemotron-3-ultra-550b-a55b` (verifies) both enforce `response_format` json_schema (a schema with field names the prompt never mentioned was followed), accept `reasoning_effort`, return reasoning in `message.reasoning_content`, report `completion_tokens_details.reasoning_tokens`, and never leaked `<think>` text into `content`. `content` can be `null` when `finish_reason` is `length`.
- NVIDIA's docs were wrong in four ways: `temperature: 0` is accepted; `max_tokens: 1000000` is accepted (so caps are ours to enforce); the reranker's 10,240-token pair limit is not enforced; Ultra's schema support is not documented but works.
- Errors: a bad key is **403** (`Authorization failed`), an unknown model is a plain-text **404** (`404 page not found`). No rate-limit headers, no 429 and no 202 were ever seen (10 requests, 3 at a time all succeeded), so limits and the 429 shape are unknown.
- Super VL once answered a `maxItems` schema with ~1,950 invisible U+200E/U+200F marks until the token limit (70 s). Guarded by `checks.visible_ratio`.
- Bake-off, 12 answer cases and 12 verification cases per model (`labs/nvidia_cases.py`): both models 12/12 on both jobs, so the split (Super VL answers, Ultra verifies) rests on speed (3.5 s vs 8.8 s per answer), reliability and independence, not on a quality gap.

## Observed API and model facts (Groq free tier, Nov 2026, `openai/gpt-oss-20b`): history, kept as evidence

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
- Web search and fetching were validated the same way: 50 deliberate breakages, 48 caught and 2 equivalent (Python 3.14's `RobotFileParser.parse()` already marks itself read; httpx ignores proxy environment variables when a transport is supplied, which is pinned by an attribute test).
- Extraction, PDF reading and chunking: 71 deliberate breakages, all caught after the tests were tightened (6 were first missed, which exposed a paywall test whose phrase sat in a dropped section, a table test that counted pipes as words, and three redundant defences that raw trafilatura also covers).
- **In this environment, `\uXXXX` typed in a command or edit is converted to the real character before it runs** (this once put a literal U+FFFD and invisible characters into source files). Write such characters with `chr()` or `bytes.fromhex`, and check with a scan for non-ASCII characters in the files you touched.
- The offline suite was validated by mutation: 27 distinct deliberate breakages (redaction off, `Retry-After` ignored, hidden SDK retries on, threshold changes, and so on); 26 caught and 1 equivalent (two redundant loop guards; removing both is caught).
- **When mutation-testing, set `PYTHONDONTWRITEBYTECODE=1` and delete `__pycache__` between runs.** A same-size edit (e.g. `0.8` to `0.3`) can leave stale bytecode that keeps running the mutated code after the file is restored; this produced false results once.
- A test asserting a secret is absent must use a value that survives pydantic's abbreviation (marker strings at both ends), or it passes vacuously.
- Tests should not depend on path length or the developer's environment: one test passed only because the project path was short (see below).
- Live tests cost tokens and are excluded by default (`addopts = "-m 'not live'"`; a later `-m live` overrides it).

## Decisions and rejected alternatives

- One provider at a time, no adapter layer. v1 used Groq; on 2026-11-30 the owner switched to NVIDIA Nemotron (hosted) and Groq was removed in Phase A. Local Ollama was rejected (no GPU, and the goal was hosted-API experience). A Google AI Pro plan does not include Gemini API access.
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

`.env` holds the NVIDIA key (and, from Phase B, the Tavily key) and is gitignored; only `.env.example` is committed. Groq's 429 messages contained the Groq organization ID, so scrub old logs before sharing them. NVIDIA's error bodies have not been checked for account identifiers. `tests/fixtures/` and `docs/` contain no key-shaped strings.
