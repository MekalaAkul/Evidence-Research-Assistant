"""Step 7: plan -> answer each sub-question -> synthesize.  Three kinds of LLM call, one request_id.

Failure policy (decisions you can argue with):
  * PermanentError anywhere (bad key, retired model, oversized request) -> abort immediately.
  * A sub-question that fails for other reasons (output never valid, transport retries exhausted) is SKIPPED
    and listed in the report's caveats; if MORE THAN HALF fail we abort instead of publishing a thin report.
  * Stages run sequentially: parallel calls would just hit the tokens-per-minute limit faster.
"""
import time
from collections import defaultdict
from dataclasses import dataclass, field

from research_assistant.config import Settings
from research_assistant.errors import LLMError, ModelOutputError, PermanentError
from research_assistant.llm_client import GroqClient
from research_assistant.logging_setup import get_logger, new_request_id
from research_assistant.prompts import load_prompt
from research_assistant.schemas import Answer, ResearchReport, SubQuestions
from research_assistant.structured import generate_structured

log = get_logger("pipeline")
MAX_QUESTION_CHARS = 1000


class PipelineError(Exception):
    def __init__(self, message: str, request_id: str | None = None):
        super().__init__(message)
        self.request_id = request_id


@dataclass
class StageStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    seconds: float = 0.0


class Metered:
    """Wraps the LLM client and adds up calls/tokens per pipeline stage (failed calls still cost tokens)."""

    def __init__(self, llm):
        self.llm, self.stage, self.stats = llm, "-", defaultdict(StageStats)

    def _add(self, res):
        st = self.stats[self.stage]
        st.prompt_tokens += res.prompt_tokens
        st.completion_tokens += res.completion_tokens
        st.reasoning_tokens += res.reasoning_tokens

    def chat_retrying(self, messages, **ov):
        self.stats[self.stage].calls += 1
        try:
            res = self.llm.chat_retrying(messages, **ov)
        except ModelOutputError as e:
            if e.result:
                self._add(e.result)
            raise
        self._add(res)
        return res


@dataclass
class RunResult:
    request_id: str
    report: ResearchReport
    answers: list[Answer]
    skipped: list[str]
    stats: dict[str, StageStats]
    total_s: float = 0.0

    def totals(self) -> StageStats:
        t = StageStats()
        for s in self.stats.values():
            t.calls += s.calls; t.prompt_tokens += s.prompt_tokens
            t.completion_tokens += s.completion_tokens; t.reasoning_tokens += s.reasoning_tokens
        t.seconds = self.total_s
        return t


def _user(tag: str, text: str) -> dict:
    return {"role": "user", "content": f"<{tag}>\n{text}\n</{tag}>"}


def run_research(question: str, settings: Settings, llm=None) -> RunResult:
    question = question.strip()
    rid = new_request_id()
    if not (1 <= len(question) <= MAX_QUESTION_CHARS):
        raise PipelineError(f"question must be 1-{MAX_QUESTION_CHARS} characters (got {len(question)})", rid)
    m = Metered(llm or GroqClient(settings))
    t_run = time.perf_counter()
    log.info("pipeline_start", question=question, model=settings.model)

    def stage(name):
        m.stage = name
        return time.perf_counter()

    def end(name, t0):
        m.stats[name].seconds = round(time.perf_counter() - t0, 2)
        log.info("stage_end", stage=name, **vars(m.stats[name]))

    try:
        # 1. PLAN -----------------------------------------------------------------
        t0 = stage("plan")
        subs = generate_structured(m, settings, [
            {"role": "system", "content": load_prompt("plan_system")}, _user("question", question)], SubQuestions)
        end("plan", t0)

        # 2. ANSWER each sub-question ------------------------------------------------
        t0 = stage("answer")
        answers: list[Answer] = []
        skipped: list[str] = []
        for sq in subs.questions:
            try:
                a = generate_structured(m, settings, [
                    {"role": "system", "content": load_prompt("answer_system")},
                    _user("question", f"Overall research question: {question}\nSub-question: {sq}")], Answer)
                answers.append(a.model_copy(update={"sub_question": sq}))  # don't trust the model to echo it
            except PermanentError:
                raise
            except LLMError as e:
                skipped.append(sq)
                log.warning("sub_question_skipped", sub_question=sq, error_type=type(e).__name__, message=e.message)
                if len(skipped) > len(subs.questions) // 2:
                    raise PipelineError(f"{len(skipped)} of {len(subs.questions)} sub-questions failed; aborting", rid) from e
        end("answer", t0)

        # 3. SYNTHESIZE ---------------------------------------------------------------
        t0 = stage("synthesize")
        findings = "\n\n".join(f"Sub-question: {a.sub_question}\nAnswer: {a.answer}\nConfidence: {a.confidence}" for a in answers)
        report = generate_structured(m, settings, [
            {"role": "system", "content": load_prompt("synthesize_system")},
            {"role": "user", "content": f"<question>\n{question}\n</question>\n<findings>\n{findings}\n</findings>"}],
            ResearchReport)
        end("synthesize", t0)
    except PipelineError:
        raise
    except LLMError as e:
        log.error("pipeline_failed", stage=m.stage, error_type=type(e).__name__, message=e.message)
        raise

    update = {"question": question}  # never trust the model to echo the question either
    if skipped:
        update["caveats"] = report.caveats + [f"Not answered because of errors: {sq}" for sq in skipped]
    report = report.model_copy(update=update)
    res = RunResult(rid, report, answers, skipped, dict(m.stats), round(time.perf_counter() - t_run, 2))
    log.info("pipeline_end", total_s=res.total_s, skipped=len(skipped), **vars(res.totals()))
    return res
