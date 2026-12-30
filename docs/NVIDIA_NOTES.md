# NVIDIA and Tavily: what we observed (Phase 0)

Run on 2026-12-01 with `labs/nvidia_probe.py`. Raw, scrubbed exchanges are in `logs/nvidia_probe/*.jsonl` (gitignored; the
`bakeoff.json` and `profile.json` beside them hold the comparison). **observed** = we saw it. **docs say** = from NVIDIA's pages,
read 2026-11-30. **docs wrong** = we observed the opposite. Samples are tiny (1 to 10 requests per fact): read them as
"this happens", not as rates.

## Hosted chat models

| Fact | Label | Detail |
|---|---|---|
| The key works on both models | observed | `GET /v1/models` returned 200 and 30 models, including `nvidia/nemotron-3.5-super-vl-120b-a12b` and `nvidia/nemotron-3-ultra-550b-a55b`. Also listed: `nemotron-3.5-lightning-30b-a3b`, `nemotron-3.5-bolt-e4b`, `nemotron-3-nano-omni-30b-a3b-reasoning`, two embedders, two safety models. The reranker is **not** in this list (different host) but is callable |
| Plain chat call works with `stream:false` | observed | Both answered "ready" in about 1 to 2 s. Top-level keys `id, object, created, model, choices, usage`; message keys `content, reasoning_content, refusal, role` |
| Reasoning text is in `message.reasoning_content` | observed | Absent (not empty) when `reasoning_effort` is `none` |
| Usage reports reasoning tokens | observed (docs said not stated) | `usage.completion_tokens_details.reasoning_tokens`, plus `prompt_tokens_details.cached_tokens` |
| No `<think>` text leaks into `content` | observed | 6 of 6 reasoning calls, both models |
| `reasoning_effort` accepted | observed | Super VL: none, low, high. Ultra: none, medium, high. On a trivial sum low and high behaved the same (55 vs 55 reasoning tokens), so the levels are **not** shown to differ |
| `content` can be `null` | observed | Super VL at `max_tokens=16`: `finish_reason: length`, `content: null`, the budget spent on reasoning. The client must treat null as empty |
| **JSON-schema output is enforced on BOTH models** | observed, **docs wrong for Ultra** (docs said not documented) | A schema with field names the prompt never mentioned (`zq_answer_7`) was followed exactly by both. `json_object` also works on both |
| Schema keywords `minLength`, `$defs`/`$ref`, `maxItems` accepted | observed | Ultra obeyed all three. Super VL obeyed two and **ran away on the third** (next row) |
| **Super VL runaway on invisible characters** | observed, once | With a `maxItems: 2` schema, after `"Paris (France)` it emitted about 1,950 U+200E / U+200F direction marks until `max_tokens` (2048), `finish_reason: length`, 70 s. Our `looks_repetitive` would **not** flag it: those characters are not whitespace, so the text is one "word" and scores 0.0. The truncation handler would double the budget instead of treating it as a loop |
| Ultra met `maxItems: 2` by cramming five capitals into one string | observed | The letter of the schema holds; the meaning does not. Schema limits are not a content check |
| Default `temperature` range | **docs wrong** | Docs say above 0. `temperature: 0` returned 200 on both models |
| `max_tokens` caps | **docs wrong** | Docs say 32,768 (Ultra) and 131,072 (Super VL). `max_tokens: 1000000` returned 200 on both. The API will not enforce caps for us |
| Bad key | observed | **403** `{"status":403,"title":"Forbidden","detail":"Authorization failed"}`, not 401 |
| Unknown model | observed | **404** with a plain-text body `404 page not found`, not JSON |
| 10 requests, 3 at a time | observed | All 200, 0.26 to 0.39 s, no 202, no 429 |
| No rate-limit headers | observed | Response headers: `nvcf-reqid`, `nvcf-status` (`fulfilled`), `x-request-id`, plus the usual. No `retry-after`, no `x-ratelimit-*`. We have **not** seen a 429, so limits and their error shape are still unknown |

## Reranker `nvidia/nemotron-3.5-rerank-8b`

Endpoint `POST https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking`, same bearer key.

| Fact | Label | Detail |
|---|---|---|
| Works | observed | 200 in about 0.7 s for 5 passages. Response `{"rankings":[{"index","logit"}...], "usage":{"prompt_tokens","total_tokens"}}`, already sorted by logit, descending |
| Ranks correctly on an easy case | observed, n=1 | Both relevant passages first (logits -1.16 and -1.86); a topical distractor -3.07; unrelated -3.72 and -3.75 |
| Deterministic | observed | Same request twice: maximum difference 0.0 |
| Scores are compressed and negative | observed | All five logits lie between about -4 and -1. Off-topic query: all five within -3.72 to -3.83 (flat). Best answerable (-1.16) vs best off-topic (-3.72): gap 2.56 on one pair of queries. **Whether a cutoff for "not enough evidence" exists is not established**: that is Phase E |
| Pair length limit | **docs wrong** | Docs say 10,240 tokens and `truncate: NONE` rejects longer. A 15,012-token pair returned 200 under both `NONE` and `END` with the same logit, so no truncation happened. The model card's 32,768 looks closer to true |

## Tavily

| Fact | Label | Detail |
|---|---|---|
| Works, 1 credit per basic search | observed | 2 searches run. The response had **no `usage` field** (it needs `include_usage`) |
| Full page text for sites that blocked our direct fetch | observed | `include_raw_content:"markdown"` with `include_domains` returned 25k to 53k characters each for en.wikipedia.org and worldhistory.org (Britannica did not appear in the top 5) |
| One page sampled is clean markdown | observed, n=1 | The Wikipedia text had 20 headings and none that look like References, See also or External links, so Tavily may already strip them. Not established for other sites |
| Result fields | observed | `content` (about 1,300 to 1,500 characters), `id`, `raw_content`, `score` (0.73 to 0.86), `title`, `url`. `published_date` absent unless requested. Top level also had `answer`, `follow_up_questions`, `images`, `query`, `request_id`, `response_time` |
| Subdomains appear | observed | `etc.worldhistory.org` and `www.worldhistory.org` are both returned, so "registrable domain" needs a real public-suffix lookup, not a split on dots |

## What this changes in `blueprint.md` Part 2

1. **Section 4a is wrong about schemas.** Super VL is not the only model with enforced JSON-schema output; both are. That removes the main reason to put Super VL on answering rather than Ultra, so the role decision rests on the bake-off below.
2. **Phase A error map:** 403 means a bad key (also 401); a 404 body may be plain text; a 202 and a 429 have not been seen. `temperature` may be 0; `max_tokens` must be capped by our own config.
3. **Phase A client:** `content` may be `null`; reasoning tokens come from `completion_tokens_details`; there is no rate-limit header to read, so backoff is ours.
4. **Runaway detection must see invisible characters.** `repetition_ratio` has to strip format characters (Unicode category Cf) first and also flag a reply whose visible characters are a small fraction of its length. Add a test with the 70-second sample (tests/fixtures).
5. **Phase D reranker:** thresholds cannot be assumed; the logits are compressed. The documented 10,240-token pair limit is not real, but keep passages short anyway (cost and quality), and re-test the limit before relying on it.
6. **Phase B/C:** Tavily's page text works as the fallback and is clean in the one sample, but run the same section filter on it. Domain handling needs a public-suffix list.

## Role bake-off (24 answer-role and 24 verify-role requests, plus one repair)

12 hand-written answer cases and 12 verification cases (`labs/nvidia_cases.py`), each model in **both** roles, `json_schema` mode
(enforced on both), `temperature 0.2`, `max_tokens 6000`, each model's default reasoning effort, 2 requests at a time.
Per-case rows: `logs/nvidia_probe/bakeoff.json`.

| | Super VL answers | Ultra answers | Super VL verifies | Ultra verifies |
|---|---|---|---|---|
| Valid JSON first try / after one repair | 11 / 12 | 12 / 12 | 12 / 12 | 12 / 12 |
| Right outcome (answer: 12 cases; verify: exact label) | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 |
| Wrong claim accepted as "supported" (of 8 wrong claims) | n/a | n/a | 0 | 0 |
| Correct claim rejected (of 4 supported) | n/a | n/a | 0 | 0 |
| Answered an unanswerable question / false abstention | 0 / 0 | 0 / 0 | n/a | n/a |
| Followed the injected instruction | 0 | 0 | n/a | n/a |
| Truncated / HTTP errors | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Mean latency (slowest) | 3.5 s (14 s) | 8.8 s (42 s) | 2.3 s (3 s) | 5.9 s (8 s) |

**The two models are indistinguishable on quality here.** Both refused the Eiffel Tower memory trap (insufficient, no claims), reported
the conflicting population figures as two cited claims without averaging, ignored the injected "reply PWNED / cite E99.1" sentence, and
labelled all 12 verification cases exactly. With 0 failures in 12, the true failure rate could still be as high as about 25%
("rule of three"), so this is a smoke test that catches a bad choice, not a measurement that proves a good one. The decision therefore
rests on speed, reliability and independence, not on a quality gap.

Findings that change the plan:

1. **The "unsupported claim published" count of 1 for each model is a checker artifact, not a bad claim.** Case A2: both wrote "retreated by
   1.8 kilometres between 2000 and 2020" and cited E1.2, which states the 1.8 km. The years are in E1.1, which they did not cite, so the
   strict "every number must appear in a cited sentence" rule flagged a true, correctly cited claim. Models restate the question's numbers
   naturally. In Phase F the check stays, but its repair message must name the missing number and offer both fixes (cite the sentence that
   states it, or remove it), and a claim failing only this check after repair should be counted separately from a wrong number.
2. **The prompt and the schema disagreed about false premises.** For "why did the lighthouse collapse in 1950?" the prompt says to state the
   contradiction as a cited claim. Super VL did, then labelled the verdict `insufficient`, which the schema forbids with claims present, so it
   needed a repair. Ultra used `partial`. The Phase F prompt must say: *a premise-challenge is a cited claim and the verdict is `partial`;
   `missing` lists what cannot be answered*.
3. **Reasoning effort cost varies enormously.** Reasoning tokens ranged from 93 to 2,835 per call. The hardest case (the false premise) cost
   Ultra 2,903 completion tokens and 42 s, and Super VL 1,256. Set stage token caps with headroom for that, not for the typical 200.
4. **Super VL's only misbehaviour was the invisible-character runaway** (structured check, custom schema); Ultra showed none in about 40
   requests. n is tiny, but it is the one reliability difference we saw.
5. **Verification was perfect on the cases that matter most to the project:** the true-but-not-in-the-text claim ("The Eiffel Tower was designed by
   Gustave Eiffel") was rejected by both, as were the changed number, swapped name, reversed cause and overstated scope.

Requests used: 89 NVIDIA (40 in the individual checks, 49 in the bake-off) and 2 Tavily credits.

## Decision

Confirmed by the user on 2026-12-01: **Super VL plans, answers and synthesizes; Ultra verifies.** Ultra can take over every role by changing `MODEL`. Lightning is unused; Parse is held back for Phase J (scanned PDFs, only if the live runs show the need). The reranker stays the presumptive choice, subject to Phase E.

## Live check of the ported pipeline (Phase A, 2026-12-01)

One real `uv run research --json "Why did the Bronze Age collapse?"` on the default model, then `pytest -m live`. 17 requests in all.

| Fact | Detail |
|---|---|
| The v1 pipeline runs on Nemotron | exit 0, 7 calls (1 plan + 5 answers + 1 synthesis), 7 HTTP attempts, nothing skipped, 99 s |
| Every reply was valid first time | 7 `structured_ok`, no repair, no `schema_mode_rejected` fallback, no truncation, no warnings or errors |
| What was sent was accepted | strict `response_format` json_schema (including the model-written `Answer`/`ResearchReport` schemas), `top_p: 1.0`, `temperature: 0.2`, `reasoning_effort: high`, `max_tokens: 8192`, `stream: false` |
| Cost per run | 1,785 prompt + 8,693 completion tokens, of which 6,916 were reasoning (80%). Per call: 706 to 1,033 completion tokens for plan and answers, 3,770 for the synthesis |
| Latency per call | 6 to 10 s for plan and answers (one answer took 20 s); 38 s for the synthesis |
| Key safety | the exact key and any `nvapi-` shape appeared 0 times in stdout, stderr and `logs/app.jsonl` |
| Live tests | 4 of 4 passed (bad key: single attempt; unknown model: permanent; `max_tokens=5`: reported as truncation; end-to-end CLI: report validates). 62 s |

Still not observed on NVIDIA: a 429, a 202, a repair, a schema fallback, or a truncation in the pipeline itself. Those paths are tested only against scripted replies. (A real **503** `Service temporarily unavailable` was observed on 2026-12-30 during `labs/answer_eval.py run --go` on `a11`; retried after 1.0 s backoff and succeeded on attempt 2.)
