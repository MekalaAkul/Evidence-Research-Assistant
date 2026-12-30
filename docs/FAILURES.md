# Failure catalog

Every entry says what we **actually observed** and how. Status values:
**live** = reproduced against the real Groq API · **local** = reproduced against a server on this machine ·
**simulated** = scripted/faked, never seen for real · **not reproduced** = we tried or could not.
Evidence lives in `logs/*.jsonl` (query with `jq`) and in the `labs/` scripts named in each entry.
**Two eras.** Everything in sections A and B below was observed on `openai/gpt-oss-20b` on the Groq free tier, November 2026, and the 'handling' columns describe the Groq-era code. Since 2026-12-01 the project calls NVIDIA Nemotron; what was observed there, and what changed in the handling, is in the last section ('NVIDIA era') and in `docs/NVIDIA_NOTES.md`. Groq-era observations: Sample sizes are small (2-10); read them as "this happens", not "this happens X% of the time".

## A. Network and API side

| # | Failure | What you see | Cause | Our handling | Status / evidence |
|---|---|---|---|---|---|
| A1 | Server unreachable | `APIConnectionError`, no HTTP status | nothing listening / no route | `TransientError` -> bounded retry | live: `failures_lab.py api` |
| A2 | DNS failure | same, fails in ~0.03s | host does not resolve | `TransientError`. **Gap:** a typo'd host never recovers but is still retried until `max_attempts` | live: `failures_lab.py net` |
| A3 | Timeout | `APITimeoutError` | server accepted the connection but answered too slowly | `TransientError` -> retry | live (read timeout 50ms). A 1ms *total* timeout produced `Network is unreachable` instead: you get the FIRST thing that fails |
| A4 | Bad or missing API key | 401 `invalid_api_key` | wrong key | `AuthError`, never retried | live |
| A5 | Model retired or misspelled | 404 `model_not_found` | `llama-3.1-8b-instant` no longer exists; typos | `ModelNotFoundError`, never retried | live: `raw_http.py --model ...` |
| A6 | Rate limit (tokens/min) | 429, `retry-after: 10`, "Limit 8000, Used 6037, Requested 3250" | burst of ~3000-token prompts | `RateLimitedError`; we wait exactly `retry-after` if it fits the budget | live: `retry_live.py burst` |
| A7a | Rate limit (requests/min) | 429 "on requests per minute (RPM): Limit 30, Used 30, Requested 1", `retry-after: 2` on the ones sampled | more than 30 calls in a minute (the sampling loops in the parameter lab) | same path as A6 | live: 25 such 429s in `logs/params_lab.jsonl` |
| A7b | Rate limit (per-day caps) | 429 | quotas | same path as A6 | **not reproduced** (would burn the daily quota). Headers show 1000 requests/day |
| A8 | Request too large | **413** whose code says `rate_limit_exceeded` | one request exceeds the per-minute token limit; waiting never helps | `BadRequestError` (permanent) | live. Do not classify by the code string alone |
| A9 | Over capacity / 5xx | 503 | provider overloaded | `TransientError` -> retry | **simulated** (map_exception test input) and local (always-503 server) |
| A10 | Context window exceeded (131072) | would be 400 | prompt longer than model context | `BadRequestError` | **not reproduced**: the 8000 tokens/min limit rejects such a prompt (413) first |
| A11 | Invalid parameter | 400 "temperature: number must be at most 2" | out-of-range value | config validation stops it earlier; API also rejects -> `BadRequestError` | live |
| A12 | `json_object` without the word "json" | 400 | API rule | `BadRequestError`; we use `json_schema` instead | live: `structured_lab.py modes` |
| A13 | Stream cut mid-response | `httpx.RemoteProtocolError`; partial text that looks fine | connection dropped | detect by missing `[DONE]`/`finish_reason` or the exception | **local** (our own server). Our pipeline does not stream, so it is not exposed today |
| A14 | SDK hidden retries | app sees ONE error; server received **3** requests; 1.47s vs 0.01s | `groq.Groq()` defaults to `max_retries=2` | we set `max_retries=0` and retry ourselves, visibly | local: `failures_lab.py net` | **NVIDIA era:** no SDK any more; the client is plain `httpx` with no retries, and `test_one_chat_call_is_exactly_one_http_request_even_on_a_5xx` guards it.
| A15 | 200 OK that is not success | status 200, empty answer | `finish_reason: length` | `TruncatedError` raised by the client | live |
| A16 | Invalid `.env` | startup error | typo, bad range, missing key | pydantic validation, exit 2, never echoes the value | demo in step 1 |
| A17 | Key leak into logs | key in `logs/app.jsonl` | someone logs a header or string | redaction processor; 0 occurrences found after deliberately logging it twice | live. **Note:** 429 messages contain your organization ID: scrub logs before sharing them |

## B. Model side

| # | Failure | What you see | Cause | Our handling | Status / evidence |
|---|---|---|---|---|---|
| B1 | Invalid JSON | `json_invalid` | prompt-only mode: model closed an array with `}` instead of `]`; 1 failure in 7 tries | `json_schema` mode + pydantic validation + repair loop | live: caught reply is in `logs/structured_lab.jsonl` |
| B2 | Valid JSON, wrong shape | `questions: Field required`, `sub_questions: Extra inputs...` | `json_object` mode does not enforce a schema | pydantic rejects it; repair loop | live: `failures_lab.py llm` |
| B3 | Markdown fence around JSON, extra fields, too few items | validation errors | model habits | repair message lists each violation | **simulated** (scripted model) | **NVIDIA era:** a reply wrapped in exactly one markdown fence is now accepted (`extract_json`); prose around JSON, or two fences, is still repaired.
| B4 | Truncated by reasoning | empty answer, `finish_reason: length`, 48/50 and **1998/2000** tokens were reasoning | reasoning models spend the budget thinking; hard recall questions think longest | `TruncatedError`; structured path retries once with 2x tokens | live. Reasoning tokens for similar prompts ranged **6 to 1998** |
| B5 | Repetition loop | `K. K. K. ...` x498 until the token limit | degenerate decoding | `TruncatedError`; in the structured path `checks.looks_repetitive` (word-trigram repeat ratio > 0.8) marks it `truncated_runaway`: same budget, garbage not echoed, short-answer nudge | live (1 of 3 tries of the citation prompt; real text saved in `tests/fixtures/repetition_loop.txt`). Fix verified with a scripted model only, not end-to-end against the live API |
| B6 | Prompt injection (direct) | model refuses and keeps format | n/a | held 2/2 in both prompts | live, but the off-topic rule probably did the work |
| B7 | Prompt injection (indirect, inside a document) | model replies `PWNED`, drops format rules | model follows instructions found in data | `<untrusted>` tags + rule: reduced it (2/2 -> 1/2), did not eliminate it | live, n=2 |
| B8 | Fabricated citations | 3 plausible references with DOIs (on another try of the same prompt the model honestly said it could not find any) | model produces plausible text when asked for citations it cannot know | none in code. Schema cannot catch it. The report only says "model knowledge, no sources" | live: **all 3 DOIs not found** (doi.org code 100, Crossref 404); a real control DOI resolved |
| B9 | Overconfidence | n/a | n/a | n/a | **not reproduced**: for an unknowable question and a nonexistent paper, the model answered `confidence: low` and said it did not know. The `answer_system.txt` rule "say if unsure" may be why. B8 shows it fabricates when asked for citations |
| B10 | Circular evidence | `support` repeats `claim` almost word for word | schema checks shape, not meaning | none yet | live: seen in the step 7 report but **not** in a later one, so it is intermittent (no test asserts either way) |
| B11 | Nondeterminism | different text each run | sampling | temperature 0 gave identical text; `seed` is best effort (2 distinct of 4 at seed 42) | live: `params_lab.py` |
| B12 | High-temperature corruption | "around 1200 CEK" (garbled BCE) | flat distribution picks a bad token | low default temperature (0.2) | live: 1 of 6 samples at temperature 2.0 |
| B13 | Conflicting rules | refusal plus a "Source confidence" line | rules 1 and 3 both applied | none | live: step 5 |
| B14 | Unprompted refusals | n/a | n/a | n/a | **not reproduced**: only our own prompted refusal was seen |

## Fixed

- **Truncation handling (was open issue 1).** `generate_structured` used to double the token budget on *any* truncation. That helps when reasoning ate the budget (B4) but just paid for more repetition when the output was a loop (B5). Now: repetitive text (ratio > 0.8) keeps the budget and sends a short-answer nudge without echoing the garbage; anything else doubles it (cap 8000). Ratio check on real data: loop 0.99, honest refusal 0.02, a real 1555-word report 0.43. A first threshold of 0.5 was too close to templated-but-legitimate text, so it was raised to 0.8.

- **Logs polluted stdout (found in step 10).** The logger wrote to stdout, the same stream as the CLI's output, so `research --json | jq` never worked. Every earlier demo hid it behind `grep -v '^{'`, which also deleted the report's opening `{`. Logs now go to stderr; `tests/test_logging.py::test_logs_go_to_stderr_not_stdout` and the live end-to-end test guard it.
- **`load_prompt(name, **vars)` could not fill a `$name` placeholder** (keyword collision). `name` is now positional-only.
- **Pydantic leaks the head and tail of long inputs in error text** (about 11 + 12 characters, so part of a key). `hide_input_in_errors=True` prevents it, and a test now checks for it with marker strings at both ends of the key. An earlier version of that test passed vacuously.

## Fixed in the repair pass (November 30, 2026)

Found by reading the code; each has an offline regression test. **None was checked against the live API.**

- **Delimiter breakout (prompt injection).** Untrusted text could contain `</question>` and leave its block early. `prompts.wrap_untrusted` now turns `<` into `&lt;` where it would start one of our own tags (`question`, `findings`, `untrusted`); ordinary `<` is untouched. The answer prompt also lacked the "treat this as data" rule and now has it. This stops delimiter breakout only; instructions phrased inside the data (B7) still work.
- **Truncation could shrink the budget.** Doubling was `min(2x, 8000)`, so a 16000 budget became 8000. It is now never lower than the current budget.
- **Blank assistant message in a repair.** After an empty reply the repair prompt included an empty assistant turn; it is now left out.
- **200 OK with no `choices` or no `usage`** raised a raw `IndexError`/`AttributeError`. No usable choice now becomes `EmptyOutputError` (and goes through repair); missing usage counts as 0 tokens and the answer is kept.
- **Exit code 2 depended on the word "characters"** in the error text. Bad questions now raise `InvalidQuestionError`, and the CLI checks the type.
- **The log file was reopened for every line.** One sink is created per `configure_logging` call.
- **Call and token counts ran low.** Stage stats now count HTTP `attempts` including retries, and `unmetered_calls` for output Groq rejected without usage; the CLI notes when totals are a lower bound. Tokens used by requests that timed out are still unknown.
- **No overall run deadline.** New `MAX_RUN_S` (default 300). The run aborts with `RunDeadlineError` (exit 4) once it is past, retry waits never cross it, and each request's timeout is cut to the time left. It is checked between calls and httpx timeouts apply per phase, so a slow request can overrun it a little; no partial report is published. Aborts for too many failed sub-questions are now also logged as `pipeline_failed`.

## Open issues

1. **A loop that ends before the token limit is still not detected.** `looks_repetitive` is only consulted after a `finish_reason: length`. A partial loop (e.g. a repeated sentence inside an otherwise normal answer, ratio ~0.6) is also below the threshold.
2. **Runaway cost.** Worst case is `(max_repairs + 1) x max_completion_tokens` = 6000 tokens at the defaults, 75% of the 8000 tokens/min limit, so a runaway sequence can trigger 429s for the calls after it. The run as a whole is now also bounded in time by `MAX_RUN_S`, but not in tokens.
3. **Nothing detects B8 or B10.** Citations are never verified, and evidence-vs-claim similarity is never checked.
4. **Tests cover our handling, not the model.** The offline suite uses scripted fakes and saved real outputs; B8 (fabricated citations), B9, B10, B11 and B12 are properties of the live model that no automated test asserts.

## NVIDIA era (from 2026-12-01)

Observed with `labs/nvidia_probe.py` on `nvidia/nemotron-3.5-super-vl-120b-a12b` and `nvidia/nemotron-3-ultra-550b-a55b`. Same status labels. Details and the raw numbers: `docs/NVIDIA_NOTES.md`.

| # | Failure | What you see | Cause | Our handling | Status / evidence |
|---|---|---|---|---|---|
| N1 | Runaway on invisible characters | after one normal item the reply is ~1,950 U+200E/U+200F marks until `max_tokens`; `finish_reason: length`, 70 s | degenerate decoding under a `maxItems` schema (Super VL, once; Ultra did not) | `checks.visible_ratio`: 200+ characters that are under half visible count as a runaway, so the budget is kept (not doubled) and the garbage is not echoed. The old word-trigram check scored it 0.0 because the marks are not whitespace | live (probe). Handling verified with a scripted model and a saved sample (`tests/fixtures/invisible_flood.txt`), not end-to-end |
| N2 | Docs contradicted by the API | `temperature: 0`, `max_tokens: 1000000` and a 15,012-token rerank pair all accepted though the docs forbid them | NVIDIA's reference pages are stale or loose | our own config enforces the ceilings (`temperature` 0 to 1, `max_completion_tokens` at most 32768) | live |
| N3 | Bad key is a 403, unknown model a plain-text 404 | `{"status":403,"title":"Forbidden","detail":"Authorization failed"}`, `404 page not found` | different from Groq's 401 and JSON | `map_response`: 401 and 403 both `AuthError`; the message is read from whatever shape the body has | live |
| N4 | Schema limit met by the letter | `maxItems: 2` honoured by Ultra putting five capitals into one string | schema keywords constrain shape, not meaning | none. A schema is not a content check | live, once |
| N5 | Correct claim flagged by a strict check | a claim restating "2000 and 2020" cited the sentence with the 1.8 km figure; the years sat in the uncited neighbour | both models do this naturally | planned for Phase F (repair message names the missing number; flagged separately from a wrong number) | live (bake-off case A2, both models); not yet handled in code |
| N6 | `content: null` with `finish_reason: length` | Super VL at `max_tokens=16`: HTTP 200, no text | the whole budget went on reasoning | `NvidiaClient.chat` treats null as empty and raises `TruncatedError` | live |
| N7 | Rate limits and 429/202 shapes | not seen: 10 requests, 3 at a time, all 200, no rate-limit headers | unknown | `RateLimitedError` path and `Retry-After` parsing (seconds or HTTP date) exist but are tested only against scripted replies | **not reproduced** |

## Web search and fetching (Phase B, 2026-12-01)

The fetcher was run against twelve real URLs (no search credits spent); the rest is local or scripted. Same status labels.

| # | Failure | What you see | Cause | Our handling | Status / evidence |
|---|---|---|---|---|---|
| W1 | Slow drip beats the read timeout | a server sending one byte a second never trips httpx's per-read timeout, and `iter_bytes(65536)` waits for a full 64 KB chunk, so our own wall-clock check never ran | two timeouts that each look sufficient and together are not | iterate per network read (`iter_bytes()`), check the clock after every read | **found by a test** (scripted server); the first version of the code had this hole |
| W2 | Sites refuse a generic user agent | HTTP 403 from en.wikipedia.org, britannica.com, worldhistory.org (also 403 in Phase 0 with plain httpx) | bot protection; Wikipedia asks for a user agent with contact details | none by design: no disguise, no challenge bypass. Phase C falls back to Tavily's page text for these | live, 2 runs, 3 sites. Nature, arXiv (html and a real 885 KB pdf), docs.python.org (560 KB, via http to https) and example.com were fetched |
| W3 | DNS rebinding | a name answers with a public address for our check and a private one for the connection | attacker-controlled DNS | resolve once, check every answer, connect to the checked address; no keep-alive | scripted (fake resolver) and with a real httpcore stack over a fake socket; not attempted against real DNS |
| W4 | A private address hiding among public ones | one name, several answers | same | the whole name is refused if any answer fails the policy | scripted |
| W5 | Python's `is_global` is not a policy | `224.0.0.1` (multicast) and `64:ff9b::7f00:1` (NAT64 to 127.0.0.1) both count as global | the standard library's definition | `ip_allowed` adds multicast, NAT64, 6to4, Teredo and IPv4-mapped refusals | measured in Phase 0; 60 addresses in the tests |
| W6 | `urlsplit` silently strips newlines and tabs | `http://example.com/a\nb` parses as `/ab` | CPython security fix in 3.9.5 | control characters are refused BEFORE parsing | scripted |
| W7 | Real names that mean "here" | `http://localhost/` resolves to loopback | /etc/hosts | blocked by the guard through the real system resolver | live (real DNS, no network traffic sent) |
| W8 | The real cause hidden by robots.txt | a blocked or unresolvable host reported as `robots_unavailable`, because robots.txt is fetched first | order of operations | host problems (blocked, DNS, TLS, refused) are reported as themselves; only HTTP-level robots problems are `robots_unavailable` | **found by a test** |
| W9 | Gzip bomb | 60 MB of `A` in 60 KB | compression | the cap counts decoded bytes. One network read can still expand to tens of megabytes before the cap check runs | scripted; the worst case per read is not measured |
| W10 | Tavily plan limit and malformed results | HTTP 432/433, or results that are not objects or have unusable URLs | provider | 432/433 are `SearchQuotaError` (never retried); bad results are dropped and counted | scripted; **the search client has not yet been run against the real Tavily** |

## Page extraction and chunking (Phase C, 2026-12-01)

Found on real pages (Nature, arXiv html and pdf, docs.python.org, example.com) and in scripted fixtures. Same status labels.

| # | Failure | What you see | Cause | Our handling | Status / evidence |
|---|---|---|---|---|---|
| C1 | The extractor keeps text a reader cannot see | `hidden` attribute, `font-size:0` and `opacity:0` text came through trafilatura; `display:none`, `aria-hidden`, `visibility:hidden`, comments and `<noscript>` did not | trafilatura's idea of boilerplate is not "invisible" | `prune_hidden` removes all of them (and is tested on its own, since the extractor covers four of the seven) | measured on a fixture; the real pages had none |
| C2 | A bibliography is the best match for a question | Phase 0: a reference list outranked prose; a "Cite this article" block topped another ranking | citations repeat the topic's vocabulary | 11 boilerplate sections dropped on the Nature page (20,012 characters of references alone); citation-shaped runs dropped without a heading | live: 0 of 61 Nature passages look like citation lists |
| C3 | A section heading becomes the page title | a page with no `<title>` was titled "Climate and harvests" | trafilatura falls back to the first heading | the title must match `<title>`, `og:title` or an `<h1>`; otherwise the provider's | scripted |
| C4 | A date guessed from a copyright line | `2023-01-01` from "Copyright 2023" | htmldate's extensive search reads body text | `extensive=False`: markup only (meta tags, `<time>`); still labelled "estimated" | scripted |
| C5 | A page of only navigation passes | link text soup scored 0.6, above the 0.4 bar | the plan's -0.2 for link density is too gentle at the extreme | a second tier: link density over 0.7 costs 0.5 | scripted; thresholds still provisional (Phase E) |
| C6 | Citation markers arrive as raw HTML | `Near East<sup>1,2,3,4</sup>. However...` inside sentences | `include_formatting` keeps `<sup>` | numeric superscripts become `^N` (so `10<sup>6</sup>` keeps its meaning), other tags go. **The citation markers stay, as `^11,12,13,14`**: 157 on the Nature page | live. Phase D should drop `^N` markers before tokenising for BM25 |
| C7 | TeX ligatures in PDFs | the single character U+FB01 instead of "fi": 63 ligature characters in one paper, so a search for "verification" misses "veri-fication" | PDF fonts store ligatures as single code points | the seven ligature characters (U+FB00 to U+FB06) are mapped to letters; full NFKC is avoided because it also rewrites fractions and trademark signs | live (arXiv 2005.11401) |
| C8 | PDF layout is not understood | a figure's labels and a margin stamp (`arXiv:2005.11401v4 [cs.CL] 12 Apr 2021`) land in the middle of a sentence; two-column PDFs may interleave | `pypdf` returns text in content-stream order | **not handled.** Passages from such places rank low; a repeated header/footer detector would help | live; known gap |
| C9 | Hyphenated line ends | `esti-` / `mated` and `post-` / `war` look the same | PDFs break words and compounds at the same hyphens | the lines are joined and the hyphen KEPT (`esti-mated`): without a dictionary, deleting it would silently rewrite real compounds | decision, scripted |
| C10 | lxml refuses some real HTML | `<?xml ... encoding=...?>` in a string raises ValueError; an empty document raises ParserError; stray control characters raise ValueError | libxml2's rules | the declaration and control characters are stripped; the rest become `parse_error` | measured |
| C11 | Markdown leftovers | backslash-escaped brackets around "Submitted on ...", a leading `> ` on the abstract | trafilatura's markdown output | escapes undone (an escaped pipe in a table cell stays), blockquote markers dropped | live (arXiv abstract) |
| C12 | Zero-width joiners are meaningful in some scripts | removing U+200D / U+200C changes Persian and Indic text | the plan removes all zero-width characters | **accepted for now**: the project is English-only | decision |
| C13 | Tavily's real page text has not been processed | the provider path is tested with hand-written markdown only | no credits spent in this phase | the same cleaning steps apply; **checked in Phase D prep with one real search (1 credit): 3 of 5 pages came from the provider after our fetch was refused, all extracted cleanly, I6 held on every passage** | live, n=5 |
| C14 | A whole page lost in chunking | three National Park Service pages (Rocky Mountain climate, Grand Canyon geology, Yellowstone geology) each became ONE 5-word passage, `Last updated: ...`; every other word of the page was gone | the pages put all their prose in one table cell, so the extractor emitted a one-row "table"; the chunker took the first line of ANY big table as its header, and a header is shown but never quoted | a table has a header only if it has a separator row (`\|---\|`); a one-row table is cut at sentence boundaries like prose, without the cell's outer pipes; `test_no_page_is_mostly_lost_in_chunking` runs over 25 real pages | **live**: found in Phase E by building the golden corpus. Fixed; the synthetic fixtures of Phase C all had a separator row, so no test saw it |
| C15 | Some sites refuse a generic client | Wikipedia answers 403 (and its robots.txt disallows `/w/`); USGS, NIH ODS, NOAA's main site and the Smithsonian also answered 403 or an unreadable robots.txt | they block clients without a registered identity | none, on purpose: no fake browser identity (blueprint decision); the golden corpus uses US government pages that serve us | live: 12 of 30 candidate government and reference URLs refused |


## Ranking and the gate (Phase E, 2026-12-02)

Measured on the golden set (50 questions over 25 saved government pages) with cached reranker scores. Same status labels.

| # | Failure | What you see | Cause | Our handling | Status / evidence |
|---|---|---|---|---|---|
| R1 | A paraphrase falls out of the BM25 prefilter | h10 ("What should hunters switch to... scavenging birds?") scored 0 against its answer ("...scavenger..."), ranked 226 of 237, outside the 200 sent to the reranker; no reranker can recover it | BM25 matches exact word forms | `bm25.stem()`, a light suffix-stripper, inside BM25 (tokenize is unchanged); h10 back in, recall@12 0.973 -> 1.000 | measured; synonyms ("smog" vs "ozone") are still not matched |
| R2 | The hosted reranker's raw logit is a weak gate | every hosted score falls between -4.23 and -0.63 whatever the query; answerable best logits (-3.03 to -0.63) overlap unanswerable ones (-2.71 to -2.16); AUC 0.80 | the model's scale is narrow and shifts per query | the gate reads the MARGIN (best selected logit minus the median scored logit): AUC 0.93 tune / 0.89 held-out, stable down to 30 scored candidates | measured, n=50 |
| R3 | The gate cannot tell "right page, missing detail" from an answer | at the calibrated margin 1.30, 80% of held-out on-topic unanswerable questions pass (off-topic: 0%) | a reranker judges topical relevance, not whether one specific fact is present | accepted: the gate stops off-topic evidence only; the answerer's `insufficient` verdict and the verifier (Phase F) must catch the rest. **Measured in Phase F live run (2026-12-30):** 5/10 unanswerable gated, 4/4 held-out passing the gate returned `insufficient` (0 claims kept), and 1/10 (`u05`, tune) returned `partial` with a true supported claim ("Antibiotics are included in the treatment for cholera.") and listed specific antibiotic names as `missing` | **mitigated** (gate still misses <= 20% target, 67% pooled; end-to-end 9/10, 0 unsupported claims) |
| R4 | Identical rerank calls drift | largest absolute difference 0.00233 over 5 repeated requests | hosted inference | none needed: about 1/100 of the gaps that matter | measured (owner ran `repeat`) |


## Grounded answering and verification (Phase F, 2026-12-30)

Measured on the full 50-question golden set (`labs/answer_eval.py run --go`, `logs/answer_eval/results_live.json`, cached hosted rerank scores). 40 answerer calls (Super VL), 36 verifier calls (Ultra), 431.1 s total.

| # | Failure | What you see | Cause | Our handling | Status / evidence |
|---|---|---|---|---|---|
| G1 | Margin gate trims borderline paraphrases | `h02` (margin 1.26) and `h03` (margin 1.17) were gated out just below 1.30 | hard paraphrases sit close to the calibrated margin threshold | accepted for now; Phase G's gap search may recover some, and thresholds can be re-evaluated on mixed-source runs | live, 2/34 answerable |
| G2 | Verifier drops a true multi-hop paraphrase claim | `h06`: `C2` cited the exact labelled sentences (`E2.7`, `E2.8`) and was labelled `partially_supported` because those sentences explain insulin resistance without explicitly stating "high blood sugar"; `C1` and `C3` survived | strict sentence-level verification refuses an inference that spans sentences | accepted as conservative (drops unsupported-looking inferences rather than publishing them) | live, 1/82 claims |
| G3 | Partial answer on an unanswerable "which X?" question | `u05` ("Which antibiotics are used to treat cholera?"): returned `partial` with `"Antibiotics are included in the treatment for cholera."` and put specific names in `missing` | the page really does say antibiotics are used, just not which ones | true and grounded, not an unsupported claim; the strict `answer_eval` grader still marks it wrong because a claim survived | live, 1/10 unanswerable |
| G4 | Hosted 503 during batch run | `a11` hit HTTP 503 (`Service temporarily unavailable`) | transient NVIDIA service error | caught as `TransientError`, retried after 1.0 s backoff, succeeded on attempt 2 | **live**, 1/76+ requests |
