#!/usr/bin/env python3
"""Run a frozen qwen4-hard-v1 family against a resident llama-server.

Resumable: one JSON line per finished item.  The server is assumed to be an
OpenAI-compatible llama-server with the model already loaded.

  python3 qwen4-hard-eval.py --family reasoning --max-tokens 16384 --concurrency 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval"
sys.path.insert(0, str(EVAL / "graders"))


def post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def grade_reasoning(item: dict, text: str) -> dict:
    import grade_math
    return grade_math.grade(item, text)


def grade_coding(item: dict, text: str) -> dict:
    import run_code
    return run_code.grade(item, text)


def grade_tools(item: dict, calls: list[dict]) -> dict:
    import grade_tools
    return grade_tools.grade(item, calls)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:1241/v1/chat/completions")
    ap.add_argument("--items", default=None)
    ap.add_argument("--family", default="reasoning", choices=["reasoning", "coding", "tools"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--effort", default="high", choices=["high", "xhigh", "low", "off"])
    ap.add_argument("--thinking", default="on", choices=["on", "off"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=24 * 3600)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    items_path = Path(args.items) if args.items else EVAL / "qwen4-hard-v1" / f"{args.family}.jsonl"
    if not items_path.exists() and items_path.with_suffix(".jsonl.gz").exists():
        items_path = items_path.with_suffix(".jsonl.gz")
    if items_path.suffix == ".gz":
        import gzip
        rows = [json.loads(l) for l in gzip.open(items_path, "rt")]
    else:
        rows = [json.loads(l) for l in items_path.open()]
    rows = rows[args.offset:]
    if args.limit:
        rows = rows[:args.limit]

    out = Path(args.out) if args.out else ROOT / "results" / f"{args.family}-{args.tag or 'candidate'}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.open():
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    todo = [it for it in rows if it["id"] not in done]
    print(f"{args.family}: {len(rows)} items, {len(done)} done, {len(todo)} to run", flush=True)

    lock = threading.Lock()
    fh = out.open("a")
    t0 = time.time()
    finished = 0

    def one(it: dict) -> dict:
        if args.family == "tools":
            return one_tools(it)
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
        started = time.time()
        try:
            data = post(args.url, body, args.timeout)
            choice = data["choices"][0]
            msg = choice.get("message", {})
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            finish = choice.get("finish_reason")
            text = content if content.strip() else (reasoning if finish != "length" else "")
            rec = {
                "id": it["id"],
                "family": args.family,
                "source": it.get("source"),
                "prompt": it["prompt"],
                "answer": it.get("answer"),
                "content": content,
                "reasoning": reasoning,
                "finish_reason": finish,
                "usage": data.get("usage", {}),
                "wall_s": time.time() - started,
                "settings": {
                    "max_tokens": args.max_tokens,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "effort": args.effort,
                    "thinking": args.thinking,
                },
            }
            if args.family == "reasoning":
                rec["grade"] = grade_reasoning(it, text)
            elif args.family == "coding":
                rec["grade"] = grade_coding(it, text)
            return rec
        except Exception as e:
            return {
                "id": it["id"],
                "family": args.family,
                "source": it.get("source"),
                "prompt": it["prompt"],
                "answer": it.get("answer"),
                "error": f"{type(e).__name__}: {e}",
                "wall_s": time.time() - started,
                "settings": {
                    "max_tokens": args.max_tokens,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "effort": args.effort,
                    "thinking": args.thinking,
                },
            }

    def one_tools(it: dict) -> dict:
        import tool_envs

        started = time.time()
        settings = {
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "effort": args.effort,
            "thinking": args.thinking,
        }
        try:
            env = tool_envs.make_env(it["env"], it["init"])
            messages = [{"role": "user", "content": it["prompt"]}]
            calls = []
            last = None
            content = ""
            reasoning = ""
            turns = 0
            for turns in range(1, 9):
                body = {
                    "model": "qwen4",
                    "messages": messages,
                    "tools": it["tools"],
                    "tool_choice": "auto",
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
                last = post(args.url, body, args.timeout)
                choice = last["choices"][0]
                msg = choice.get("message", {})
                tcs = msg.get("tool_calls") or []
                if not tcs:
                    content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or ""
                    break
                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or "",
                        "tool_calls": tcs,
                    }
                )
                for tc in tcs:
                    fn = tc.get("function") or {}
                    name = fn.get("name") or ""
                    try:
                        call_args = json.loads(fn.get("arguments") or "{}")
                    except Exception:
                        call_args = {}
                    calls.append({"name": name, "args": call_args})
                    try:
                        result = env.call(name, call_args)
                    except Exception as e:
                        result = {"error": f"{type(e).__name__}: {e}"}
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id") or "",
                            "content": json.dumps(result),
                        }
                    )
            rec = {
                "id": it["id"],
                "family": args.family,
                "source": it.get("source"),
                "prompt": it["prompt"],
                "answer": it.get("answer"),
                "content": content,
                "reasoning": reasoning,
                "calls": calls,
                "turns": turns,
                "finish_reason": (last or {}).get("choices", [{}])[0].get(
                    "finish_reason"
                ),
                "usage": (last or {}).get("usage", {}),
                "wall_s": time.time() - started,
                "settings": settings,
            }
            rec["grade"] = grade_tools(it, calls)
            return rec
        except Exception as e:
            return {
                "id": it["id"],
                "family": args.family,
                "source": it.get("source"),
                "prompt": it["prompt"],
                "answer": it.get("answer"),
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
                ok = bool(rec.get("grade", {}).get("correct"))
                u = rec.get("usage") or {}
                err = rec.get("error")
                print(
                    f"[{finished}/{len(todo)}] {rec['id']} "
                    f"{'ERR' if err else ('OK' if ok else 'no')} "
                    f"{u.get('completion_tokens', '?')} tok "
                    f"{rec.get('wall_s', 0):.0f}s"
                    + (f" {err}" if err else ""),
                    flush=True,
                )
                if finished % 10 == 0:
                    print(f"  elapsed {time.time()-t0:.0f}s", flush=True)
    fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
