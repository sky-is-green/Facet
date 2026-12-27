#!/usr/bin/env python3
"""Rerun selected hard-eval items against a resident llama-server.

Same request protocol as scripts/qwen4-hard-eval.py for reasoning/coding, but:
- selection is an explicit JSONL file (typically capped items only)
- grading is intentionally NOT done here; grade afterwards offline/sequentially
  because math-verify 0.9.0 refuses to parse in worker threads.
Resumable: skips ids already present (without error) in --out.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--family", default="reasoning", choices=["reasoning", "coding"])
    ap.add_argument("--max-tokens", type=int, required=True)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--effort", default="xhigh", choices=["high", "xhigh", "low", "off"])
    ap.add_argument("--thinking", default="on", choices=["on", "off"])
    ap.add_argument("--logit-bias-file", default=None, help="JSON list of [token_id,bias]")
    ap.add_argument("--timeout", type=float, default=24 * 3600)
    args = ap.parse_args()
    logit_bias = None
    if args.logit_bias_file:
        logit_bias = json.loads(Path(args.logit_bias_file).read_text())

    rows = [json.loads(l) for l in Path(args.items).open() if l.strip()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.open():
            try:
                rec = json.loads(line)
                if "error" not in rec:
                    done.add(rec["id"])
            except Exception:
                pass
    todo = [it for it in rows if it["id"] not in done]
    print(f"rerun: {len(rows)} items, {len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return 0

    lock = threading.Lock()
    fh = out.open("a")
    t0 = time.time()
    finished = 0

    def one(it: dict) -> dict:
        body = {
            "model": "qwen4",
            "messages": [{"role": "user", "content": it["prompt"]}],
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "stream": False,
            "chat_template_kwargs": {
                "reasoning_effort": args.effort,
                "enable_thinking": args.thinking == "on",
            },
        }
        if logit_bias is not None:
            body["logit_bias"] = logit_bias
        started = time.time()
        settings = {
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "effort": args.effort,
            "thinking": args.thinking,
            "logit_bias_file": args.logit_bias_file,
        }
        try:
            data = post(args.url, body, args.timeout)
            choice = data["choices"][0]
            msg = choice.get("message", {})
            return {
                "id": it["id"],
                "family": args.family,
                "source": it.get("source"),
                "prompt": it["prompt"],
                "answer": it.get("answer"),
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or "",
                "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage", {}),
                "wall_s": time.time() - started,
                "settings": settings,
            }
        except Exception as e:
            return {
                "id": it["id"],
                "family": args.family,
                "error": f"{type(e).__name__}: {e}",
                "wall_s": time.time() - started,
                "settings": settings,
            }

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(one, it): it for it in todo}
        for fut in as_completed(futs):
            rec = fut.result()
            with lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                finished += 1
                u = rec.get("usage") or {}
                print(
                    f"[{finished}/{len(todo)}] {rec['id']} "
                    f"{'ERR' if 'error' in rec else 'ok'} "
                    f"{u.get('completion_tokens', '?')} tok "
                    f"{rec.get('wall_s', 0):.0f}s"
                    + (f" {rec['error']}" if "error" in rec else ""),
                    flush=True,
                )
                if finished % 5 == 0:
                    print(f"  elapsed {time.time() - t0:.0f}s", flush=True)
    fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
