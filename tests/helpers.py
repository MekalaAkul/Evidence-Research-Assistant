"""Shared test doubles. Nothing here touches the network."""
import json
from pathlib import Path

import httpx

from research_assistant.config import Settings
from research_assistant.llm_client import LLMResult, NvidiaClient

FIXTURES = Path(__file__).parent / "fixtures"
KEY = "nvapi-" + "t" * 48


def make_settings(**kw) -> Settings:
    """Settings that ignore .env and the real environment."""
    return Settings(_env_file=None, **{"nvidia_api_key": KEY, **kw})


def make_result(text="ok", finish="stop", reasoning=5, completion=20, prompt=10) -> LLMResult:
    return LLMResult(text=text, reasoning=None, finish_reason=finish, prompt_tokens=prompt,
                     completion_tokens=completion, reasoning_tokens=reasoning, latency_s=0.01, request_id="req_t")


class ScriptedLLM:
    """Stands in for NvidiaClient in structured/pipeline tests: returns or raises the next scripted item."""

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


# ---- a fake HTTP server for client tests: the real client, real httpx, scripted replies ---------------------------
class FakeServer:
    """Behind httpx.MockTransport. Each scripted item is an httpx.Response (returned), an Exception (raised, as a
    transport failure would be) or a callable(request) -> Response. Every request is kept for inspection."""

    def __init__(self, script):
        self.script, self.requests = list(script), []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if not self.script:
            raise AssertionError("FakeServer ran out of scripted responses")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item(request) if callable(item) else item

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    @property
    def bodies(self) -> list[dict]:
        return [json.loads(r.content) for r in self.requests]


def completion(text="hi", finish="stop", reasoning=3, completion_tokens=10, prompt=7, reasoning_text=None) -> dict:
    """The body of a 200 reply, in the shape observed from integrate.api.nvidia.com in Phase 0."""
    message = {"role": "assistant", "content": text, "refusal": None}
    if reasoning_text is not None:
        message["reasoning_content"] = reasoning_text
    return {"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion_tokens,
                      "total_tokens": prompt + completion_tokens,
                      "completion_tokens_details": {"reasoning_tokens": reasoning}}}


def ok(text="hi", headers=None, **kw) -> httpx.Response:
    return httpx.Response(200, json=completion(text, **kw), headers={"x-request-id": "req_1", **(headers or {})})


def http_error(status, *, json_body=None, text=None, headers=None) -> httpx.Response:
    if text is not None:
        return httpx.Response(status, content=text.encode(), headers=headers)
    return httpx.Response(status, json=json_body if json_body is not None else {}, headers=headers)


def conn_error(timeout=False) -> Exception:
    return httpx.ReadTimeout("read timed out") if timeout else httpx.ConnectError("connection refused")


def client_for(script, settings=None, **kw) -> tuple[NvidiaClient, FakeServer]:
    server = FakeServer(script)
    return NvidiaClient(settings or make_settings(), transport=server.transport, **kw), server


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
