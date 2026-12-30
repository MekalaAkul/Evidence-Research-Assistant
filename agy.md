# agy.md — Work Log

Running log of changes, checks, and notes made by Antigravity in this repository.

## Conventions followed
- Per `blueprint.md` Part 2 section 2: never commit or push (user handles git), never read or print `.env`, never spend API/Tavily credits without asking first.
- Keep `README.md`, `CLAUDE.md`, `.env.example`, and `tests/conftest.py::ENV_VARS` in sync with code changes.

---

## 2026-12-30 — Project catch-up & loose ends

### Baseline found
- `main` is at `6aec0cc` (`Phase C Page Extraction and Chunking`), with **Phases D, E, and F uncommitted** in the working tree.
- Phase status:
  - Phases **0, A, B, C** committed and done.
  - Phases **D, E** done (uncommitted).
  - Phase **F** in progress (uncommitted): code and offline tests done, free fake run saved at `logs/answer_eval/results_fake.json`; live golden-set run (`labs/answer_eval.py run --go`) not yet run.
- Baseline offline test run: `uv run pytest -q` → **1,223 passed, 4 deselected** (`-m live`) in 24.05s.
- `uv run python labs/answer_eval.py plan` (no calls sent): 50 questions, **40 pass the gate**, ~80 LLM calls plus up to `MAX_REPAIRS` (2) per call using `nvidia/nemotron-3.5-super-vl-120b-a12b` (answer) and `nvidia/nemotron-3-ultra-550b-a55b` (verify), cached rerank scores (0 rerank requests).

### Changes made
1. **`tests/conftest.py`**: added `VERIFIER_MODEL` to `ENV_VARS` so tests cannot leak the developer's `VERIFIER_MODEL` environment variable.
2. **`tests/test_config.py`**: added `test_conftest_clears_every_setting_from_env()` to guard against future `Settings` fields missing from `conftest.ENV_VARS` (matching the existing `.env.example` drift guard).
3. **`README.md`**: synced with the actual repo state:
   - Status banner and phase table updated (0, A–E done; F in progress, code done / live run pending).
   - Added "What exists today" bullets for ranking & gate, golden-set evaluation, and grounded answering.
   - Updated offline test count to **1,224** and listed mutation counts from Phases D (46), E (24), and F (20).
   - Added `VERIFIER_MODEL` to the Configuration table.
   - Added `bm25.py`, `sources.py`, `rerank.py`, `rank.py`, `sufficiency.py`, `evaluate.py`, `evidence.py`, `ground.py` to Layout.
   - Added `labs/golden_build.py`, `labs/rank_eval.py`, and `labs/answer_eval.py` to Labs.
   - Updated Known limitations to reflect Phase E results (hosted reranker selected, R3 gate limitation on on-topic unanswerable questions, provisional blend/floor/caps).
4. **`CLAUDE.md`**:
   - Updated offline test count from 1223 to 1224 and dropped the stale "under a second" note.
   - Updated the `prompts/` line to include `neutralise()`, `wrap_untrusted()`, `web_answer_system`, and `web_verify_system`.
5. **`agy.md`**: created this log file.

### Verification
- `uv run pytest tests/test_config.py -q` → **54 passed in 0.16s** (includes the new `test_conftest_clears_every_setting_from_env`).
- `uv run pytest --collect-only -q` → **1,224/1,228 tests collected (4 deselected)**.

### Not done (waiting on user)
- **Git commit:** Phases D, E, F (and these loose-end fixes) remain uncommitted on `main` per `blueprint.md` rule 3.
- **Phase F live run:** `uv run python labs/answer_eval.py run --go` (~80+ LLM calls, 0 rerank calls) awaits go-ahead; needed to close Phase F and measure open issue **R3** (how well answering + verifying catches the 10 on-topic unanswerable questions).
- **Next phases after F:** G (end-to-end web pipeline), H (CLI, trace, cache, docs), I (mutation checks + ~12 live acceptance runs), J (conditional scanned-PDF OCR).

---

## 2026-12-30 — Phase F live evaluation (`labs/answer_eval.py run --go`)

- Finished `uv run python labs/answer_eval.py run --go` (exit 0, saved 50 results to `logs/answer_eval/results_live.json`).
  - Calls: **40 answerer** (`nvidia/nemotron-3.5-super-vl-120b-a12b`) + **36 verifier** (`nvidia/nemotron-3-ultra-550b-a55b`).
  - Wall time across 40 gated-pass questions: **431.1 s** (avg 10.8 s, max 53.9 s on `a11`).
  - Live transient error: `a11` hit HTTP **503** (`Service temporarily unavailable`), caught as `TransientError`, retried after 1.0 s backoff, succeeded on attempt 2.
- `uv run python labs/answer_eval.py report` results (**46/50** graded correct):
  - `answerable` (tune): 16/17 (`h03` gated, margin 1.17)
  - `answerable` (heldout): 15/17 (`h02` gated, margin 1.26; `h06` verifier dropped `C2` as `partially_supported`, kept `C1`/`C3`)
  - `false_premise` (tune/heldout): 2/2 and 1/1 (`partial`, contradiction cited)
  - `unanswerable` (tune): 4/5 (`u05` returned `partial` with true claim "Antibiotics are included in the treatment for cholera." and listed specific names in `missing`)
  - `unanswerable` (heldout): 5/5 (1 gated, 4/4 passing the gate returned `insufficient`)
  - `off_topic` (tune/heldout): 2/2 and 1/1 (gated)
  - Claims: 82 written — **81 `supported`**, **1 `partially_supported`** (dropped), **0 grounding rejections**, **0 verifier failures**, **0 answer errors**, **0 unsupported claims published**.
- **R3 status:** mitigated end-to-end by answering + verifying.

### Docs updated to close Phase F
- `blueprint.md`: marked Phase F **DONE** with live numbers and findings.
- `docs/FAILURES.md`: updated `R3` to mitigated; added Phase F section (`G1`–`G4`, including the live 503 retry).
- `docs/NVIDIA_NOTES.md`: noted the first live HTTP 503 observed and retried.
- `CLAUDE.md` and `README.md`: marked Phase F done and summarised live results.

### Not done (waiting on user)
- **Git commit:** Phases D, E, F and these updates remain uncommitted on `main` (per `blueprint.md` rule 3).
- **Next phase:** **Phase G** (end-to-end web pipeline: `web_pipeline.py`, plan/synthesize, thread-safe `Metered`, I1–I9 tests).
