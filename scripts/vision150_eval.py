#!/usr/bin/env python3
"""Run the frozen qwen4-vision150 set against a llama-server with --mmproj.

The harness sends one image + prompt per request, grades with the frozen
grader, and writes one JSONL record per item plus a summary JSON.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval" / "graders"))

from grade_vision import grade  # noqa: E402


def post(url: str, body: dict, timeout: int) -> dict:
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:1243/v1/chat/completions")
    ap.add_argument(
        "--items",
        default=str(ROOT / "eval" / "vision150" / "items.jsonl"),
        help="frozen items.jsonl",
    )
    ap.add_argument(
        "--images",
        default="",
        help="image root; defaults to the directory next to items.jsonl",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument(
        "--reasoning-effort",
        default="",
        choices=["", "xhigh", "high", "low", "off"],
        help="passed as chat_template_kwargs.reasoning_effort",
    )
    ap.add_argument(
        "--enable-thinking",
        default="",
        choices=["", "true", "false"],
        help="passed as chat_template_kwargs.enable_thinking",
    )
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args()

    items_path = Path(args.items)
    images_root = Path(args.images) if args.images else items_path.parent
    items = [json.loads(line) for line in items_path.read_text().splitlines() if line]
    if args.subset:
        items = [it for it in items if it["subset"] == args.subset]
    if args.limit:
        items = items[: args.limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for i, item in enumerate(items, 1):
        content = []
        for rel in item["images"]:
            img_path = images_root / rel
            mime = mimetypes.guess_type(str(img_path))[0] or "image/png"
            b64 = base64.b64encode(img_path.read_bytes()).decode()
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                }
            )
        content.append({"type": "text", "text": item["prompt"]})
        body = {
            "messages": [{"role": "user", "content": content}],
            "max_tokens": args.max_tokens or int(item.get("cap", 1024)),
            "temperature": 0.0,
            "top_p": 0.95,
        }
        if args.reasoning_effort:
            body.setdefault("chat_template_kwargs", {})[
                "reasoning_effort"
            ] = args.reasoning_effort
        if args.enable_thinking:
            body.setdefault("chat_template_kwargs", {})[
                "enable_thinking"
            ] = args.enable_thinking == "true"
        last_err = None
        for attempt in range(args.retries + 1):
            try:
                resp = post(args.url, body, args.timeout)
                break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                last_err = e
                if attempt < args.retries:
                    time.sleep(2)
        else:
            print(f"[{i}/{len(items)}] {item['id']} ERROR {last_err}", file=sys.stderr)
            rows.append(
                {"id": item["id"], "subset": item["subset"], "error": str(last_err)}
            )
            continue

        msg = resp["choices"][0]["message"]
        answer = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        g = grade(item, answer)
        row = {
            "id": item["id"],
            "subset": item["subset"],
            "prompt": item["prompt"],
            "images": item["images"],
            "answer": answer,
            "reasoning": reasoning,
            "grade": g,
            "finish_reason": resp["choices"][0].get("finish_reason"),
            "usage": resp.get("usage", {}),
            "timings": resp.get("timings", {}),
        }
        rows.append(row)
        status = "OK" if g["correct"] else "MISS"
        print(
            f"[{i}/{len(items)}] {item['id']} {status} "
            f"{g.get('score', '')} {answer[:60]!r}",
            flush=True,
        )
        with out_path.open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ok = sum(1 for r in rows if r.get("grade", {}).get("correct"))
    subsets = {}
    for r in rows:
        s = r["subset"]
        subsets.setdefault(s, [0, 0])
        subsets[s][1] += 1
        if r.get("grade", {}).get("correct"):
            subsets[s][0] += 1
    summary = {
        "n": len(rows),
        "correct": ok,
        "accuracy": round(ok / len(rows), 4) if rows else 0.0,
        "subsets": {
            k: {"correct": v[0], "n": v[1], "accuracy": round(v[0] / v[1], 4)}
            for k, v in sorted(subsets.items())
        },
        "seconds": round(time.time() - t0, 1),
    }
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    print(f"wrote {out_path} and {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
