"""LEGACY (Groq): still runs while GROQ_API_KEY is in .env, but the project now talks to NVIDIA (see nvidia_probe.py for the
equivalent raw requests). Kept until the owner decides whether to delete it.

Step 0: talk to Groq with raw HTTP, no SDK.

Everything the `groq` SDK does later is built on exactly this: one HTTPS POST
with a JSON body. Run:  uv run python labs/raw_http.py [chat|stream|models] [flags]
Flags: --model ID  --temperature F  --max-tokens N  --prompt TEXT
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx

BASE_URL = "https://api.groq.com/openai/v1"
MODEL = "openai/gpt-oss-20b"


def load_key() -> str:
    # Minimal .env reader (step 1 replaces this with pydantic-settings).
    for line in Path(".env").read_text().splitlines():
        if line.startswith("GROQ_API_KEY="):
            return line.split("=", 1)[1].strip()
    sys.exit("GROQ_API_KEY missing from .env")


HEADERS = {"Authorization": f"Bearer {load_key()}", "Content-Type": "application/json"}

BODY = {
    "model": MODEL,
    "messages": [
        {"role": "system", "content": "You are a concise research assistant."},
        {"role": "user", "content": "In one sentence, what caused the Bronze Age collapse?"},
    ],
    "temperature": 0.2,
    "max_completion_tokens": 300,
}


def chat() -> None:
    t0 = time.perf_counter()
    r = httpx.post(f"{BASE_URL}/chat/completions", headers=HEADERS, json=BODY, timeout=30)
    wall = time.perf_counter() - t0
    print("status:", r.status_code)
    if r.status_code != 200:
        print("error body:", r.text)  # APIs report failures as JSON too
        return
    print("rate limits:", {k: v for k, v in r.headers.items() if k.startswith("x-ratelimit")})
    data = r.json()
    choice = data["choices"][0]
    print("finish_reason:", choice["finish_reason"])
    print("answer:", choice["message"]["content"])
    print("usage:", data["usage"])
    print(f"wall-clock {wall:.2f}s  vs  Groq-reported total_time {data['usage']['total_time']:.2f}s")


def stream() -> None:
    """stream=true: the server sends Server-Sent Events, one 'data: {...}' line per chunk."""
    body = {**BODY, "stream": True}
    t0 = time.perf_counter()
    with httpx.stream("POST", f"{BASE_URL}/chat/completions", headers=HEADERS, json=body, timeout=30) as r:
        print("status:", r.status_code, "| content-type:", r.headers["content-type"])
        if r.status_code != 200:
            print("error body:", r.read().decode())
            return
        n = 0
        for line in r.iter_lines():
            if not line:
                continue  # blank line separates events
            n += 1
            if line == "data: [DONE]":
                print(f"{time.perf_counter() - t0:6.2f}s  {line}")
                break
            delta = json.loads(line.removeprefix("data: "))["choices"][0]["delta"]
            if n <= 6 or delta.get("content"):
                print(f"{time.perf_counter() - t0:6.2f}s  delta={delta}")


def models() -> None:
    r = httpx.get(f"{BASE_URL}/models", headers=HEADERS, timeout=30)
    for m in sorted(r.json()["data"], key=lambda m: m["id"]):
        print(f"{m['id']:45} ctx={m['context_window']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?", default="chat", choices=["chat", "stream", "models"])
    ap.add_argument("--model")
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--max-tokens", type=int, dest="max_completion_tokens")
    ap.add_argument("--prompt")
    a = ap.parse_args()
    if a.model:
        BODY["model"] = a.model
    if a.temperature is not None:
        BODY["temperature"] = a.temperature
    if a.max_completion_tokens is not None:
        BODY["max_completion_tokens"] = a.max_completion_tokens
    if a.prompt:
        BODY["messages"][1]["content"] = a.prompt
    print("sending:", {k: v for k, v in BODY.items() if k != "messages"})
    {"chat": chat, "stream": stream, "models": models}[a.command]()
