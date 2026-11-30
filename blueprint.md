# Plan: Groq-powered Research Assistant (learning project)

## Context
You want to learn how an app talks to a hosted LLM over an API: what goes over the wire, how instructions (system/user messages) are passed, how sampling parameters change the output, and every way it fails, both on the app/API side and on the model side. We build it together, one module at a time. For each step I explain the idea, run the code, show a real failure, and then wait for you to say "next".

Decisions made:
- **Provider: Groq.** We call open-weight models (Llama, gpt-oss, Qwen) through Groq's native Python SDK, `groq`. It's free with an API key from console.groq.com. We aren't running a local model: there's no GPU, and a hosted API is the API-learning goal.
- **Model** is set in `.env`. The default is `openai/gpt-oss-20b`, which supports strict JSON-schema output. `llama-3.1-8b-instant` is the alternative, with higher free-tier limits. In step 0 we confirm the current model list with `client.models.list()`, because Groq retires models.
- **Scope v1:** you ask a research question. The app plans 3–5 sub-questions, answers each one, and then combines the answers into a **validated JSON report**: summary, key findings, confidence, open questions, and caveats. No web access or documents yet.
- **Stack:**
  - Python 3.14 with `uv`
  - `groq`
  - `pydantic` and `pydantic-settings` for the `.env` config
  - `structlog` for JSON logs
  - pytest
- **Retries are hand-written.** We turn off the SDK's own retries with `max_retries=0` so you can see the retry mechanics yourself.

`/home/akul/Projects/agu` is empty, so there's no existing code to reuse.

## Layout
```
agu/
  pyproject.toml  .env.example  .gitignore (.env ignored!)
  src/research_assistant/
    config.py        # Settings from .env (GROQ_API_KEY as SecretStr), validated, fail-fast
    logging_setup.py # structlog JSON → stdout + logs/app.jsonl, request_id binding, key redaction
    errors.py        # our taxonomy: Transient / RateLimited(retry_after) / Permanent / ModelOutputError / Truncated
    retry.py         # bounded retry: max_attempts + max_total_s, exp backoff + full jitter, honors Retry-After
    llm_client.py    # wraps Groq(...).chat.completions.with_raw_response.create(...): logs request,
                     #   response, usage, timings, rate-limit headers; maps groq exceptions → our errors
    schemas.py       # pydantic: SubQuestions, Answer, ResearchReport
    prompts/*.txt    # system + task prompts as files
    pipeline.py      # plan → answer → synthesize
    cli.py           # `uv run research "question"` with --model/--temperature/--seed overrides
  labs/
    raw_http.py      # same call via raw httpx POST /openai/v1/chat/completions — what the SDK hides
    params_lab.py    # same prompt across temperature/top_p/seed/max_completion_tokens/model → table
    failures_lab.py  # reproduces each failure on purpose
  docs/FAILURES.md   # catalog: symptom → cause → detection → handling
  tests/ (unit with FakeClient, failure-injection, integration marked `@pytest.mark.live`, output-quality)
  logs/
```

## Steps (we pause after each)
0. **Setup and the wire.**
   - `git init`, `uv init`, get a Groq key, and put it in `.env`. The key is never committed or logged.
   - `curl` the API by hand, then do the same call from `labs/raw_http.py`.
   - Read the raw request: auth header, model, messages[role/content], temperature, max_completion_tokens, response_format, stream.
   - Read the raw response: choices[].message, finish_reason, usage (prompt/completion tokens, queue_time, total_time), and the `x-ratelimit-*` headers.
   - Make one streaming call so you see the SSE chunks.
   - List the available models.
1. **Config.** `.env` holds:
   - GROQ_API_KEY, MODEL
   - TIMEOUT_S, MAX_ATTEMPTS, MAX_TOTAL_RETRY_S, BACKOFF_BASE_S
   - TEMPERATURE, TOP_P, SEED, MAX_COMPLETION_TOKENS
   - LOG_LEVEL, LOG_FULL_TEXT

   A missing key or a bad value (e.g. temperature=5) fails at startup, not in the middle of a request.
2. **Structured logs.** Each log line is JSON with:
   - timestamp, level, event, request_id, attempt
   - model and params
   - token usage, Groq timings, rate-limit remaining/reset
   - finish_reason, error_type

   The API key is always redacted. Prompt and response text are truncated unless LOG_FULL_TEXT is on.
3. **LLM client and error taxonomy.** Groq exceptions map to our error types like this:

   | Groq exception | Our error |
   |---|---|
   | `APIConnectionError` | Transient |
   | `APITimeoutError` | Transient |
   | `RateLimitError` (429) | RateLimited, carrying Retry-After |
   | `InternalServerError` (5xx/503 over capacity) | Transient |
   | `AuthenticationError` (401) | Permanent |
   | `PermissionDeniedError` (403) | Permanent |
   | `NotFoundError` (404, model retired) | Permanent |
   | `BadRequestError` (400: context too long, bad param, json_validate_failed) | Permanent or ModelOutputError |
   | `finish_reason == "length"` | Truncated |
4. **Bounded retries.** Only transient errors and rate limits are retried. On a rate limit we wait for the Retry-After value, capped. Every attempt is logged.
   - Demos: turn off wifi and watch the retries until they give up; burst requests to hit a real 429; use a bad key and see no retry.
5. **Instructions.** We cover system vs. user vs. assistant roles, prompt templates loaded from files, and multi-turn history. We show how the system prompt changes behavior, and try a prompt injection through the user's question.
6. **Structured output.** We send `response_format` with a strict JSON schema (or `json_object` mode, depending on the model) and validate the result with pydantic.
   - On invalid or mismatched JSON we do a *repair retry*: we send the validation error back to the model.
   - Repair retries have their own bounded budget, separate from the transport retries.
7. **Pipeline and CLI.** The pipeline runs plan → answer → synthesize to produce a ResearchReport. Each run gets a request_id, and we log tokens and latency per stage and in total.
8. **Parameter lab.** We vary one setting at a time, compare the outputs side by side, and check the token counts in the logs:
   - temperature 0 / 0.7 / 1.5
   - top_p
   - seed: does the same seed give the same output, and how far can we trust that?
   - max_completion_tokens set low to force truncation
   - an 8B model vs. a 20B model
9. **Failure lab and FAILURES.md.** For every failure in the catalog below: reproduce it, log it, and write it up.
10. **Tests.** See Verification.

## Failure catalog we'll reproduce
- **App, network and API side:**
  - no network or DNS failure
  - timeout
  - missing or invalid key (401)
  - model retired or misspelled (404)
  - 429 rate limits: per-minute requests, tokens per minute, and daily caps
  - 503 over capacity
  - context length exceeded (400)
  - invalid parameter values
  - a stream that cuts off mid-response
  - invalid `.env`
  - the API key leaking into logs or git, which we prevent
  - the SDK's hidden retries hiding failures from us
- **LLM side:**
  - invalid or partial JSON
  - JSON that is valid but violates the schema
  - output cut off by `finish_reason=length`
  - empty or degenerate answers and repetition loops
  - ignoring the system prompt
  - prompt injection
  - hallucinated facts or made-up citations
  - overconfidence
  - different answers on every run
  - format drift
  - refusals
  - reasoning models (gpt-oss) using up output tokens on reasoning

## Verification
- `uv run pytest` runs fast offline unit tests using a `FakeClient` that raises scripted Groq exceptions or returns scripted outputs. They cover:
  - config validation
  - retry counts, backoff bounds, and Retry-After handling
  - no retries on permanent errors
  - error mapping
  - the JSON repair loop
  - truncation detection
  - log event shape and key redaction
- `uv run pytest -m live` runs integration tests against the real Groq API. They are skipped if there's no key. They check:
  - an end-to-end report validates against `ResearchReport`
  - final-output invariants: 3–5 sub-questions, non-empty findings, confidence in range, not truncated
  - a bad key causes no retries
  - a nonexistent model gives a Permanent error
- Manual: run `uv run research "Why did the Bronze Age collapse?"`, then inspect `logs/app.jsonl` with `jq`.
