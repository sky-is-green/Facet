#!/usr/bin/env python3
"""Three-needle NIAH: three passcodes at 10/50/90% of the haystack."""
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
NEEDLES = [
    "The first secret passcode is AAA-111.",
    "The second secret passcode is BBB-222.",
    "The third secret passcode is CCC-333.",
]
CODES = ["AAA-111", "BBB-222", "CCC-333"]


def post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--length", type=int, default=262144)
    ap.add_argument("--depth", type=float, default=0.5)  # ignored; kept for the cell driver
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER))
    per = len(tok.encode(FILLER, add_special_tokens=False))
    n = max(3, int(args.length * 0.9) // per)
    sentences = [FILLER] * n
    marks = [0.1, 0.5, 0.9]
    for needle, m in zip(NEEDLES, marks):
        idx = min(n, max(0, int(round(n * m))))
        sentences[idx] = sentences[idx] + " " + needle
    haystack = "".join(sentences)
    ntok = len(tok.encode(haystack, add_special_tokens=False))
    prompt = haystack + "\n\nQuestion: List the three secret passcodes, separated by commas. Answer with the codes only."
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
            "length": args.length, "haystack_tokens": ntok,
            "prompt_tokens": usage.get("prompt_tokens"),
            "wall_s": round(time.time() - t0, 1),
            "found": {c: (c in content) for c in CODES},
            "all_correct": all(c in content for c in CODES),
            "response": content[:300],
        }
    except Exception as e:
        rec = {"length": args.length, "haystack_tokens": ntok,
               "wall_s": round(time.time() - t0, 1), "all_correct": False,
               "error": f"{type(e).__name__}: {str(e)[:200]}"}
    line = json.dumps(rec)
    print(line, flush=True)
    if args.out:
        with open(args.out, "a") as f:
            f.write(line + "\n")
    return 0 if rec.get("all_correct") else 1


if __name__ == "__main__":
    raise SystemExit(main())
