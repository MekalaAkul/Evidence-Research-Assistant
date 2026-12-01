"""LEGACY (Groq): cannot run any more. It builds Groq SDK exception objects and the `groq` package is no longer a dependency.
Kept for its reasoning until the owner decides whether to delete it or have it rewritten against NvidiaClient.

Reproduce failures ON PURPOSE.   uv run python labs/failures_lab.py api | net | llm
  api  - Groq/API error classes (live where possible, 429/503 simulated)          [step 3]
  net  - DNS failure, SDK hidden retries, stream cut mid-response (local servers) [step 9]
  llm  - model-side: wrong-shape JSON, fabricated citations, overconfidence       [step 9]
"""
import json
import re
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import groq
import httpx
from pydantic import SecretStr, ValidationError

from research_assistant.config import get_settings
from research_assistant.errors import LLMError
from research_assistant.llm_client import GroqClient, map_exception
from research_assistant.logging_setup import configure_logging, new_request_id
from research_assistant.prompts import load_prompt
from research_assistant.schemas import Answer, SubQuestions
from research_assistant.structured import generate_structured, StructuredOutputError

S = get_settings()
configure_logging(S, path="logs/failures_lab.jsonl")
new_request_id()
KEY = S.groq_api_key.get_secret_value()
MSGS = [{"role": "user", "content": "Name a color in one word."}]


def sdk(base_url=None, timeout=None, key=None, retries=0):
    return groq.Groq(api_key=key or KEY, base_url=base_url, timeout=timeout or S.timeout_s, max_retries=retries)


# ============================================================ api
def api():
    def fake_status_error(cls, status, headers, error):
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        resp = httpx.Response(status, headers=headers, request=req)
        return cls(error["message"], response=resp, body={"error": error})

    def real(name, client, **overrides):
        try:
            r = client.chat(MSGS, **overrides)
            return name, "OK", "-", "-", "-", r.text.strip()[:50]
        except LLMError as e:
            return name, type(e).__name__, e.retryable, e.status, e.code, e.message[:70]

    bad_key = S.model_copy(update={"groq_api_key": SecretStr("gsk_" + "x" * 52)})
    rows = [
        real("success", GroqClient(S)),
        real("bad API key", GroqClient(bad_key)),
        real("retired model", GroqClient(S), model="llama-3.1-8b-instant"),
        real("typo'd model", GroqClient(S), model="openai/gpt-oss-20"),
        real("truncated (50 tok)", GroqClient(S), max_completion_tokens=50),
        real("bad parameter (temp=5)", GroqClient(S), temperature=5),
        real("server unreachable", GroqClient(S, sdk=sdk(base_url="http://127.0.0.1:9"))),
        real("timeout (1ms total)", GroqClient(S, sdk=sdk(timeout=0.001))),
        real("read timeout (50ms)", GroqClient(S, sdk=sdk(timeout=httpx.Timeout(10.0, read=0.05)))),
    ]
    try:
        GroqClient(S).chat([{"role": "user", "content": "hello world " * 4500}])
    except LLMError as e:
        rows.append(("prompt too big", type(e).__name__, e.retryable, e.status, e.code, e.message[:70]))
    for name, cls, status, hdr, err in [
        ("429 rate limited (sim)", groq.RateLimitError, 429, {"retry-after": "7", "x-request-id": "req_sim"},
         {"message": "Rate limit reached for model on tokens per minute", "type": "tokens", "code": "rate_limit_exceeded"}),
        ("503 over capacity (sim)", groq.InternalServerError, 503, {"x-request-id": "req_sim"},
         {"message": "Service unavailable: over capacity", "type": "internal_server_error", "code": "service_unavailable"}),
    ]:
        e = map_exception(fake_status_error(cls, status, hdr, err))
        extra = f" [retry_after={e.retry_after}s]" if hasattr(e, "retry_after") else ""
        rows.append((name, type(e).__name__, e.retryable, e.status, e.code, e.message[:45] + extra))
    print("\n" + f"{'CASE':26}{'OUR ERROR':22}{'RETRY?':8}{'HTTP':6}{'CODE':26}MESSAGE")
    for r in rows:
        print(f"{r[0]:26}{r[1]:22}{str(r[2]):8}{str(r[3]):6}{str(r[4]):26}{r[5]}")


# ============================================================ net
def serve(handler_cls):
    srv = HTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def net():
    print("\n=== 1. DNS failure (host that can never resolve)")
    t0 = time.perf_counter()
    try:
        GroqClient(S, sdk=sdk(base_url="http://no-such-host.invalid", timeout=5)).chat(MSGS)
    except LLMError as e:
        print(f"   {type(e).__name__} retryable={e.retryable} code={e.code} after {time.perf_counter() - t0:.2f}s: {e.message}")

    print("\n=== 2. SDK hidden retries: a local server that always answers 503, and we COUNT the hits")
    hits = []

    class Always503(BaseHTTPRequestHandler):
        def do_POST(self):
            hits.append(self.path)
            self.rfile.read(int(self.headers.get("content-length", 0)))
            body = b'{"error":{"message":"over capacity","code":"service_unavailable"}}'
            self.send_response(503); self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a): pass

    srv, url = serve(Always503)
    for retries in (2, 0):
        hits.clear(); t0 = time.perf_counter()
        try:
            GroqClient(S, sdk=sdk(base_url=url, retries=retries)).chat(MSGS)
        except LLMError as e:
            print(f"   SDK max_retries={retries}: app saw ONE {type(e).__name__}; server received {len(hits)} request(s); took {time.perf_counter() - t0:.2f}s")
    srv.shutdown()

    print("\n=== 3. Stream cut mid-response (local server sends 2 chunks then drops the connection)")
    lsock = socket.socket(); lsock.bind(("127.0.0.1", 0)); lsock.listen(1)
    port = lsock.getsockname()[1]

    def chunked(s: str) -> bytes:
        b = s.encode(); return f"{len(b):x}\r\n".encode() + b + b"\r\n"

    def drop_server():
        conn, _ = lsock.accept()
        buf = b""
        while b"\r\n\r\n" not in buf: buf += conn.recv(65536)
        head, _, rest = buf.partition(b"\r\n\r\n")
        n = int(re.search(rb"(?i)content-length:\s*(\d+)", head).group(1))
        while len(rest) < n: rest += conn.recv(65536)
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
        for word in ("The Bronze Age", " collapse was trig"):
            conn.sendall(chunked('data: ' + json.dumps({"choices": [{"delta": {"content": word}}]}) + "\n\n"))
            time.sleep(0.1)
        conn.close()  # no finish_reason, no [DONE], no terminating chunk: the connection just dies

    threading.Thread(target=drop_server, daemon=True).start()
    got, finished = "", False
    try:
        with httpx.stream("POST", f"http://127.0.0.1:{port}/x", json={"stream": True}, timeout=5) as r:
            for line in r.iter_lines():
                if line == "data: [DONE]": finished = True; break
                if line.startswith("data: "): got += json.loads(line[6:])["choices"][0]["delta"].get("content", "")
    except httpx.HTTPError as e:
        print(f"   httpx raised {type(e).__name__}: {e}")
    print(f"   received so far: {got!r}   saw [DONE]: {finished}")
    print("   -> the partial text LOOKS fine. Only the missing [DONE]/finish_reason (or the exception) reveals it is incomplete.")


# ============================================================ llm
def llm():
    C = GroqClient(S)

    print("\n=== 1. Valid JSON, wrong shape (json_object mode, schema NOT enforced)")
    msgs = [{"role": "system", "content": "Reply in JSON."},
            {"role": "user", "content": "Break 'coral bleaching' into research sub-questions."}]
    r = C.chat_retrying(msgs, temperature=0.7, response_format={"type": "json_object"})
    print(f"   model wrote: {r.text.strip()[:140]!r}")
    try:
        SubQuestions.model_validate_json(r.text); print("   passed validation (lucky: it used the key 'questions')")
    except ValidationError as e:
        print("   REJECTED by pydantic:", [f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()][:2])

    print("\n=== 2. Fabricated citations (checked against doi.org and Crossref)")
    cite_msgs = [{"role": "user", "content":
        "Give 3 peer-reviewed papers (authors, year, title, journal, DOI) on how sediment deposition rates in the 12th "
        "century BCE affected copper smelting in Late Bronze Age Cyprus. Plain text list."}]
    try:
        r = C.chat_retrying(cite_msgs, temperature=0.2)
    except LLMError as e:   # TruncatedError: a hard recall question made the model 'think' through the whole budget
        print(f"   FIRST TRY FAILED: {type(e).__name__}: {e.message}")
        print("   retrying with max_completion_tokens=6000 and reasoning_effort=low ...")
        r = C.chat_retrying(cite_msgs, temperature=0.2, max_completion_tokens=6000, reasoning_effort="low")
    dois = list(dict.fromkeys(d.rstrip(".,;)") for d in re.findall(r"10\.\d{4,9}/[^\s\"<>]+", r.text)))
    print("   model's reply (first 500 chars):", r.text.strip()[:500].replace("\n", " | "))
    for d in dois[:3]:
        try:
            h = httpx.get(f"https://doi.org/api/handles/{d}", timeout=15).json().get("responseCode")
            title = ""
            if h == 1:
                c = httpx.get(f"https://api.crossref.org/works/{d}", timeout=15)
                title = (c.json()["message"].get("title") or ["?"])[0] if c.status_code == 200 else "(no Crossref record)"
            print(f"   DOI {d}: {'EXISTS -> real title: ' + title[:90] if h == 1 else 'DOES NOT EXIST'}")
        except Exception as e:
            print(f"   DOI {d}: check failed ({type(e).__name__})")
    if not dois: print("   (model gave no DOIs this time)")

    print("\n=== 3. Overconfidence: a question with no knowable answer, and a paper that does not exist")
    for q in ["What was the exact population of the city of Ugarit in the year 1200 BCE?",
              "Summarise the 2019 paper 'Thermal Collapse Cascades in Aegean Palace Economies' by Hartmann and Okafor."]:
        try:
            a = generate_structured(C, S, [{"role": "system", "content": load_prompt("answer_system")},
                                           {"role": "user", "content": q}], Answer)
            print(f"   Q: {q[:70]}...\n   confidence={a.confidence!r}  answer: {a.answer[:230]!r}")
        except (LLMError, StructuredOutputError) as e:
            print("   failed:", e)


{"api": api, "net": net, "llm": llm}[sys.argv[1] if len(sys.argv) > 1 else "api"]()
