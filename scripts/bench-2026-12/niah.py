#!/usr/bin/env python3
"""Single-needle NIAH probe against a running llama-server.

Builds a haystack of approximately --length tokens, places one passcode
sentence at --depth (0..1), and asks for the passcode.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

TOKENIZER = Path("/run/media/penis/cbfa1404-241a-484e-9136-de07ee2fa8ad/work/bench-2026-12/tokenizer-qwen4")
FILLER = (
    "The archive room was quiet. Rows of shelves held reports, maps, and ledgers "
    "from many years. A clerk walked between the aisles and noted the dates on each box. "
)
NEEDLE = "The secret passcode is 7Q2X-91LM."
PASSCODE = "7Q2X-91LM"


def post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def build_haystack(tok, length: int, depth: float) -> tuple[str, int]:
    ids = tok.encode(FILLER, add_special_tokens=False)
    per = len(ids)
    n = max(1, int(length * 0.92) // per)
    sentences = [FILLER] * n
    idx = min(n, max(0, int(round(n * depth))))
    text = "".join(sentences[:idx]) + NEEDLE + " " + "".join(sentences[idx:])
    return text, len(tok.encode(text, add_special_tokens=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--length", type=int, default=16384)
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER))
    haystack, ntok = build_haystack(tok, args.length, args.depth)
    prompt = haystack + "\n\nQuestion: What is the secret passcode? Answer with the code only."
    body = {
        "model": "facet",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False},
    }
    t0 = time.time()
    try:
        d = post(args.url, body, args.timeout)
        content = (d.get("choices", [{}])[0].get("message", {}) or {}).get("content") or ""
        usage = d.get("usage", {})
        rec = {
            "length": args.length, "depth": args.depth, "haystack_tokens": ntok,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "wall_s": round(time.time() - t0, 1),
            "correct": PASSCODE in content,
            "response": content[:200],
        }
    except Exception as e:
        rec = {"length": args.length, "depth": args.depth, "haystack_tokens": ntok,
               "wall_s": round(time.time() - t0, 1), "correct": False,
               "error": f"{type(e).__name__}: {str(e)[:200]}"}
    line = json.dumps(rec)
    print(line, flush=True)
    if args.out:
        with open(args.out, "a") as f:
            f.write(line + "\n")
    return 0 if rec.get("correct") else 1


if __name__ == "__main__":
    raise SystemExit(main())
