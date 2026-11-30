"""Shared test doubles. Nothing here touches the network."""
import json
from pathlib import Path
from types import SimpleNamespace

import groq
import httpx

from research_assistant.config import Settings
from research_assistant.llm_client import LLMResult

FIXTURES = Path(__file__).parent / "fixtures"
KEY = "gsk_" + "t" * 52


def make_settings(**kw) -> Settings:
    """Settings that ignore .env and the real environment."""
    return Settings(_env_file=None, **{"groq_api_key": KEY, **kw})


def make_result(text="ok", finish="stop", reasoning=5, completion=20, prompt=10) -> LLMResult:
    return LLMResult(text=text, reasoning=None, finish_reason=finish, prompt_tokens=prompt,
                     completion_tokens=completion, reasoning_tokens=reasoning, latency_s=0.01, request_id="req_t")


class ScriptedLLM:
    """Stands in for GroqClient in structured/pipeline tests: returns or raises the next scripted item."""

    def __init__(self, script):
        self.script, self.calls = list(script), []

    def chat_retrying(self, messages, **ov):
        self.calls.append({"messages": [dict(m) for m in messages], "ov": dict(ov)})
        if not self.script:
            raise AssertionError("ScriptedLLM ran out of scripted responses")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, LLMResult) else make_result(item if isinstance(item, str) else json.dumps(item))


class FakeTime:
    """Fake sleep/clock so retry tests run instantly."""

    def __init__(self):
        self.t, self.slept = 0.0, []

    def sleep(self, s):
        self.slept.append(s)
        self.t += s

    def clock(self):
        return self.t


def status_error(cls, status, *, code=None, message="boom", headers=None, extra=None):
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(status, headers=headers or {}, request=req)
    err = {"message": message, **({"code": code} if code else {}), **(extra or {})}
    return cls(message, response=resp, body={"error": err})


def conn_error(timeout=False):
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return groq.APITimeoutError(request=req) if timeout else groq.APIConnectionError(request=req)


def raw_response(text="hi", finish="stop", reasoning=3, completion=10, prompt=7, headers=None):
    msg = SimpleNamespace(content=text, reasoning=None)
    usage = SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion,
                            completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning))
    resp = SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=finish)], usage=usage)
    return SimpleNamespace(parse=lambda: resp,
                           headers=headers or {"x-request-id": "req_1", "x-ratelimit-remaining-tokens": "7000"})


class FakeSDK:
    """Mimics sdk.chat.completions.with_raw_response.create(...)."""

    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(
            with_raw_response=SimpleNamespace(create=self._create)))

    def _create(self, **kw):
        self.calls.append(kw)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


# ---- canned valid model outputs -------------------------------------------------------------
from research_assistant.errors import TruncatedError  # noqa: E402

GOOD_SQ = {"questions": ["What caused the collapse?", "Who were the Sea Peoples?", "What happened to trade?",
                         "What came afterwards?"]}


def good_answer(q="x"):
    return {"sub_question": q, "answer": "A reasonably long answer sentence here.", "confidence": "medium"}


GOOD_REPORT = {"question": "?", "summary": "S" * 50,
               "key_findings": [{"claim": "c" * 12, "support": "s" * 12}],
               "confidence": "low", "open_questions": ["why?"], "caveats": ["model knowledge only"]}


def trunc(text="", reasoning=0, completion=1000):
    """A TruncatedError carrying the partial result, as the real client raises it."""
    return TruncatedError("hit max_completion_tokens",
                          result=make_result(text, finish="length", reasoning=reasoning, completion=completion))
