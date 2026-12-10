#!/usr/bin/env python3
"""Concurrency serving probe: TTFT and aggregate tok/s with streaming."""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

FILLER = "The archive room was quiet. Rows of shelves held reports, maps, and ledgers from many years. "
TOKENIZER = "/run/media/penis/cbfa1404-241a-484e-9136-de07ee2fa8ad/work/bench-2026-12/tokenizer-qwen4"


def one(url: str, prompt: str, max_tokens: int, timeout: float, idx: int = 0) -> dict:
    body = {
        "model": "facet",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "cache_prompt": False,
        "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False},
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft = None
    chunks = 0
    text = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode(errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            try:
                d = json.loads(data)
            except Exception:
                continue
            delta = (d.get("choices", [{}])[0].get("delta", {}) or {}).get("content") or ""
            if delta:
                if ttft is None:
                    ttft = time.time() - t0
                chunks += 1
                text.append(delta)
    wall = time.time() - t0
    decode_s = max(wall - (ttft or 0), 0.001)
    return {"ttft_s": round(ttft, 3) if ttft else None, "wall_s": round(wall, 2), "chunks": chunks,
            "decode_tps": round(chunks / decode_s, 1), "text": "".join(text)[:80]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--prompt-tokens", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    ids = tok.encode(FILLER * max(1, args.prompt_tokens // 22), add_special_tokens=False)[: int(args.prompt_tokens * 0.8)]
    prompt = tok.decode(ids)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        rows = list(ex.map(lambda i: one(args.url, f"Request {i}. " + prompt, args.max_tokens, args.timeout, i), range(args.concurrency)))
    wall = time.time() - t0
    total_chunks = sum(r["chunks"] for r in rows)
    rec = {
        "concurrency": args.concurrency,
        "prompt_tokens_target": args.prompt_tokens,
        "max_tokens": args.max_tokens,
        "wall_s": round(wall, 2),
        "aggregate_chunks_per_s": round(total_chunks / wall, 2),
        "ttft_s": [r["ttft_s"] for r in rows],
        "rows": rows,
    }
    line = json.dumps(rec)
    print(line, flush=True)
    if args.out:
        with open(args.out, "a") as f:
            f.write(line + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
