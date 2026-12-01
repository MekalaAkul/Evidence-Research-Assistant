"""Step 6: ask for JSON matching a pydantic model; validate; if bad, REPAIR within a bounded budget.

Two kinds of retry now exist, with separate budgets:
  transport retries (retry.py)   same request again: network/429/5xx            -> settings.max_attempts
  repair retries    (this file)  NEW request that shows the model its mistake   -> settings.max_repairs
Failures handled here:
  * text that isn't JSON                       -> repair message quoting the parse error
  * JSON that violates the schema/validators   -> repair message listing each violation
  * Groq itself rejecting the JSON (400 json_validate_failed) -> repair using its failed_generation
  * truncation (finish_reason=length), two different causes:
      - reasoning/long-but-sane output  -> same request with a DOUBLED token budget
      - runaway repetition loop         -> doubling would only buy more repetition, so keep the budget, do NOT
                                           echo the garbage back, and ask for a short non-repeating answer
    Worst-case token cost of repairs is (max_repairs + 1) x the token budget (bigger after a doubling).
"""
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from research_assistant.checks import looks_repetitive
from research_assistant.config import Settings
from research_assistant.errors import ModelOutputError, TruncatedError
from research_assistant.logging_setup import get_logger

M = TypeVar("M", bound=BaseModel)
log = get_logger("structured")
MAX_TOKEN_CEILING = 8000


class StructuredOutputError(ModelOutputError):
    def __init__(self, message: str, *, history: list[dict]):
        super().__init__(message)
        self.history = history  # one dict per attempt: what went wrong each time


def response_format_for(model_cls: type[BaseModel], strict: bool = True) -> dict[str, Any]:
    return {"type": "json_schema",
            "json_schema": {"name": model_cls.__name__, "schema": model_cls.model_json_schema(), "strict": strict}}


def _violations(ve: ValidationError) -> list[str]:
    # location + message only: never echo the offending value back (it may be huge or sensitive)
    return [f"{'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}" for e in ve.errors()]


def generate_structured(llm, settings: Settings, messages: list[dict], model_cls: type[M], **overrides) -> M:
    msgs = list(messages)
    ov = {"response_format": response_format_for(model_cls), **overrides}
    ov.setdefault("max_completion_tokens", settings.max_completion_tokens)
    history: list[dict] = []

    for n in range(settings.max_repairs + 1):
        bad_text, problems = "", []
        try:
            res = llm.chat_retrying(msgs, **ov)
            bad_text = res.text
            try:
                obj = model_cls.model_validate_json(res.text)
                log.info("structured_ok", schema=model_cls.__name__, attempts=n + 1, repairs_used=n)
                return obj
            except ValidationError as ve:
                problems = _violations(ve)
                kind = "invalid_json" if any(e["type"] == "json_invalid" for e in ve.errors()) else "schema_violation"
        except TruncatedError as e:
            partial = e.result.text if e.result else ""
            if looks_repetitive(partial):
                kind, problems = "truncated_runaway", ["output was cut off while repeating itself"]
            else:  # empty text (reasoning ate the budget) or long-but-sane text: more room can help
                kind, problems = "truncated", [e.message]
                ov["max_completion_tokens"] = max(
                    ov["max_completion_tokens"], min(ov["max_completion_tokens"] * 2, MAX_TOKEN_CEILING))  # never shrink
        except ModelOutputError as e:
            kind, problems = "api_rejected_output", [e.message]
            bad_text = getattr(e, "failed_generation", None) or (e.result.text if e.result else "")

        history.append({"attempt": n + 1, "kind": kind, "problems": problems})
        log.warning("structured_failed", schema=model_cls.__name__, attempt=n + 1, kind=kind,
                    problems=problems, raw_output=bad_text,
                    next="repair" if n < settings.max_repairs else "give_up",
                    next_max_tokens=ov["max_completion_tokens"])
        if n == settings.max_repairs:
            break
        if kind == "truncated_runaway":  # don't resend the garbage; just ask for something short
            msgs = msgs + [{"role": "user", "content": "Your previous reply was cut off because it kept repeating "
                            "itself. Reply again with ONLY a SHORT, complete JSON object that satisfies the schema. "
                            "Do not repeat yourself."}]
        elif kind != "truncated":  # plain truncation has no usable text to show the model; just retry bigger
            shown = [{"role": "assistant", "content": bad_text}] if bad_text.strip() else []  # nothing to show if blank
            msgs = msgs + shown + [
                {"role": "user", "content": "Your previous reply was invalid:\n- " + "\n- ".join(problems[:8])
                 + "\nReply again with ONLY corrected JSON that satisfies the schema."},
            ]
    raise StructuredOutputError(f"no valid {model_cls.__name__} after {len(history)} attempts: {history[-1]['kind']}",
                                history=history)
