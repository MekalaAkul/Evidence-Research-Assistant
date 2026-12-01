"""Step 6: ask for JSON matching a pydantic model; validate; if bad, REPAIR within a bounded budget.

Two kinds of retry exist, with separate budgets:
  transport retries (retry.py)   same request again: network/429/5xx            -> settings.max_attempts
  repair retries    (this file)  NEW request that shows the model its mistake   -> settings.max_repairs

How the schema reaches the model (settings.structured_mode):
  auto    send response_format=json_schema and let the API enforce it. Phase 0 observed both Nemotron models obeying it,
          even for field names the prompt never mentioned. A model we have no profile for gets prompt mode instead.
  prompt  write the JSON Schema into the system message and ask for one JSON object. Also the one-time fallback when the
          API refuses a schema (HTTP 400/422); that fallback does not use up a repair.
We still validate every reply with pydantic: enforcement is the API's promise, validation is ours.

Failures handled here:
  * text that isn't JSON (we accept the whole reply, or exactly ONE fenced block; we never hunt for the first "{")
  * JSON that violates the schema/validators   -> repair message listing each violation
  * JSON that is valid but fails the caller's semantic `check` -> same repair, kind "grounding_violation"
  * the API refusing the output (ModelOutputError) -> repair, showing the text it carried, if any
  * truncation (finish_reason=length), two different causes:
      - reasoning/long-but-sane output  -> same request with a DOUBLED token budget
      - runaway repetition loop (including a flood of invisible characters, which checks.py now sees)
                                        -> doubling would only buy more garbage, so keep the budget, do NOT echo it back,
                                           and ask for a short non-repeating answer
    Worst-case token cost of repairs is (max_repairs + 1) x the token budget (bigger after a doubling).
"""
import json
import re
from typing import Any, Callable, TypeVar

from pydantic import BaseModel, ValidationError

from research_assistant.checks import looks_repetitive
from research_assistant.config import Settings
from research_assistant.errors import BadRequestError, ModelOutputError, TruncatedError
from research_assistant.logging_setup import get_logger

M = TypeVar("M", bound=BaseModel)
log = get_logger("structured")
MAX_TOKEN_CEILING = 32768  # OUR ceiling: the API accepted max_tokens=1,000,000 in Phase 0, so it will not stop us


class StructuredOutputError(ModelOutputError):
    def __init__(self, message: str, *, history: list[dict], last_obj: BaseModel | None = None):
        super().__init__(message)
        self.history = history    # one dict per attempt: what went wrong each time
        self.last_obj = last_obj  # the last schema-valid object that failed the caller's check, for salvage; else None


def response_format_for(model_cls: type[BaseModel], strict: bool = True) -> dict[str, Any]:
    return {"type": "json_schema",
            "json_schema": {"name": model_cls.__name__, "schema": model_cls.model_json_schema(), "strict": strict}}


def extract_json(text: str) -> Any:
    """The whole reply, or one markdown-fenced block. Raises ValueError otherwise. Deliberately NOT 'find the first {':
    that would accept 'Sure! {...} Hope that helps' and quietly pick up whatever braces appear in prose."""
    t = (text or "").strip()
    try:
        return json.loads(t)
    except ValueError:
        pass
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", t, re.S)
    if m:
        return json.loads(m.group(1))
    raise ValueError("reply is not a single JSON object (expected the whole reply, or exactly one fenced block)")


def with_schema_in_prompt(messages: list[dict], model_cls: type[BaseModel]) -> list[dict]:
    """A copy of `messages` whose system message tells the model to reply with one JSON object matching the schema."""
    schema = json.dumps(model_cls.model_json_schema(), separators=(",", ":"))
    note = f"Reply with one JSON object and nothing else. It must match this JSON Schema:\n{schema}"
    if messages and messages[0].get("role") == "system":
        return [{**messages[0], "content": messages[0]["content"] + "\n\n" + note}] + list(messages[1:])
    return [{"role": "system", "content": note}] + list(messages)


def _violations(ve: ValidationError) -> list[str]:
    # location + message only: never echo the offending value back (it may be huge or sensitive)
    return [f"{'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}" for e in ve.errors()]


def generate_structured(llm, settings: Settings, messages: list[dict], model_cls: type[M], *,
                        check: Callable[[M], list[str]] | None = None, **overrides) -> M:
    """`check`, if given, receives each schema-valid object and returns a list of problems (empty = fine). It is ours:
    it is never sent to the API."""
    supports_schema = getattr(getattr(llm, "profile", None), "response_format", True)  # test doubles have no profile
    schema_active = settings.structured_mode == "auto" and supports_schema and "response_format" not in overrides
    ov = dict(overrides)
    ov.setdefault("max_completion_tokens", settings.max_completion_tokens)
    if schema_active:
        ov["response_format"] = response_format_for(model_cls)
    msgs = list(messages) if schema_active or "response_format" in overrides else with_schema_in_prompt(messages, model_cls)
    history: list[dict] = []
    last_obj: BaseModel | None = None

    n = 0
    while n <= settings.max_repairs:
        bad_text, problems = "", []
        try:
            res = llm.chat_retrying(msgs, **ov)
            bad_text = res.text
            try:
                obj = model_cls.model_validate(extract_json(res.text))
            except ValueError as e:  # includes pydantic's ValidationError, which is a ValueError subclass
                if isinstance(e, ValidationError):
                    problems, kind = _violations(e), "schema_violation"
                else:
                    problems, kind = [f"(root): Invalid JSON: {e}"], "invalid_json"
            else:
                found = check(obj) if check else []
                if not found:
                    log.info("structured_ok", schema=model_cls.__name__, attempts=n + 1, repairs_used=n)
                    return obj
                last_obj, problems, kind = obj, found, "grounding_violation"
        except BadRequestError as e:
            if schema_active and e.status in (400, 422):  # the API refused response_format: ask for the same thing in the prompt
                log.warning("schema_mode_rejected", schema=model_cls.__name__, status=e.status, message=e.message)
                schema_active = False
                ov.pop("response_format", None)
                msgs = with_schema_in_prompt(msgs, model_cls)
                continue                                   # same attempt number: a fallback is not a failed attempt
            raise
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
            bad_text = e.result.text if e.result else ""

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
        n += 1
    raise StructuredOutputError(f"no valid {model_cls.__name__} after {len(history)} attempts: {history[-1]['kind']}",
                                history=history, last_obj=last_obj)
