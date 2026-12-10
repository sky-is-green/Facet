#!/usr/bin/env python3
"""Phase 2 context-fit sweep for Facet Qwen4 / Loom v1.0.1.

For each cell: start llama-server at the requested context/KV/GPU/MTP config,
wait for health, send a ~85%-of-context prompt, record prefill/decode and VRAM,
then stop the server. A failed load or prefill is a recorded result, not a stop.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

WORK = Path("/run/media/penis/cbfa1404-241a-484e-9136-de07ee2fa8ad/work")
ENG = WORK / "loom-v1.0.1/build-hip-test"
MODEL = WORK / "models-qwen4/Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf"
TABLE = WORK / "models-qwen4/Facet-Qwen4-35B-A4B-table-PLE.gguf"
OUT = WORK / "bench-2026-12/phase2-context-fit"
PORT = 8080
BASE = f"http://127.0.0.1:{PORT}"
PROMPT_UNIT = "The quick brown fox jumps over the lazy dog. "


def vram() -> str:
    try:
        r = subprocess.run(["/opt/rocm/bin/amd-smi", "metric", "--mem-usage"], capture_output=True, text=True, timeout=30)
        vals = []
        for line in r.stdout.splitlines():
            if "USED_VRAM" in line:
                vals.append(line.split(":")[-1].strip())
        return "/".join(vals)
    except Exception as e:
        return f"err:{e}"


def wait_health(proc: subprocess.Popen, timeout: float) -> tuple[bool, str]:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False, "process_exit"
        try:
            with urllib.request.urlopen(f"{BASE}/health", timeout=2) as r:
                if r.status == 200:
                    return True, "ok"
        except Exception:
            pass
        time.sleep(1)
    return False, "timeout"


def post(path: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(path: str, timeout: float) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read())


def run_cell(length: int, kv: str, gpus: int, mtp: str, tag: str) -> dict:
    log = OUT / f"server-{tag}.log"
    cmd = [
        str(ENG / "bin/llama-server"),
        "-m", str(MODEL), "--ple", str(TABLE),
        "-c", str(length), "-np", "1", "-ngl", "99", "-fa", "on", "-t", "8",
        "--jinja", "--reasoning", "off",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    cmd += ["--cache-type-k", kv, "--cache-type-v", kv]
    if gpus == 2:
        cmd += ["--device", "ROCm0,ROCm1", "--split-mode", "layer"]
    if mtp == "mtp":
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
    else:
        cmd += ["--spec-type", "none"]

    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = "1" if gpus == 1 else "0,1"

    before = vram()
    t0 = time.time()
    with log.open("w") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    ok, why = wait_health(proc, 900)
    load_s = time.time() - t0
    row = {
        "length": length, "kv": kv, "gpus": gpus, "mtp": mtp,
        "load": "ok" if ok else why, "load_s": round(load_s, 1),
        "vram_before": before, "vram_loaded": vram() if ok else "",
        "prompt_n": "", "prompt_ms": "", "predicted_n": "", "predicted_ms": "",
        "prefill_tps": "", "decode_tps": "", "result": "",
    }
    if not ok:
        row["result"] = "load_fail"
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
        return row

    try:
        props = get("/props", 30)
        row["n_ctx"] = props.get("default_generation_settings", {}).get("n_ctx", "")
    except Exception:
        row["n_ctx"] = ""

    target = int(length * 0.85)
    prompt = PROMPT_UNIT * max(1, target // 9)
    body = {"prompt": prompt, "n_predict": 16, "temperature": 0.0, "cache_prompt": False, "timings_per_token": False}
    t1 = time.time()
    try:
        d = post("/completion", body, 3600)
        t = d.get("timings", {})
        row["prompt_n"] = t.get("prompt_n", "")
        row["prompt_ms"] = round(t.get("prompt_ms", 0), 1)
        row["predicted_n"] = t.get("predicted_n", "")
        row["predicted_ms"] = round(t.get("predicted_ms", 0), 1)
        if t.get("prompt_n"):
            row["prefill_tps"] = round(t["prompt_n"] / (t["prompt_ms"] / 1000), 2)
        if t.get("predicted_n") and t.get("predicted_ms"):
            row["decode_tps"] = round(t["predicted_n"] / (t["predicted_ms"] / 1000), 2)
        row["result"] = "ok" if d.get("tokens_predicted") else "no_tokens"
        row["wall_s"] = round(time.time() - t1, 1)
    except Exception as e:
        row["result"] = f"prefill_fail:{type(e).__name__}:{str(e)[:160]}"
        row["wall_s"] = round(time.time() - t1, 1)

    try:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
    except Exception:
        pass
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="16384,32768,65536,131072,262144,524288,1048576")
    ap.add_argument("--kvs", default="f16,q8_0,q4_0")
    ap.add_argument("--gpus", default="1,2")
    ap.add_argument("--mtp", default="none")
    ap.add_argument("--out", default="sweep.csv")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / args.out
    done = set()
    if args.resume and out.exists():
        for r in csv.DictReader(out.open()):
            done.add((int(r["length"]), r["kv"], int(r["gpus"]), r["mtp"]))
    fields = ["length", "kv", "gpus", "mtp", "load", "load_s", "vram_before", "vram_loaded", "n_ctx", "prompt_n", "prompt_ms", "predicted_n", "predicted_ms", "prefill_tps", "decode_tps", "wall_s", "result"]
    write_header = not out.exists() or not args.resume
    with out.open("a" if args.resume else "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if write_header:
            w.writeheader()
        for length in [int(x) for x in args.lengths.split(",") if x]:
            for gpus in [int(x) for x in args.gpus.split(",") if x]:
                for kv in args.kvs.split(","):
                    for mtp in args.mtp.split(","):
                        key = (length, kv, gpus, mtp)
                        if key in done:
                            continue
                        tag = f"{length}-{kv}-g{gpus}-{mtp}"
                        print(f"=== {tag}", flush=True)
                        row = run_cell(length, kv, gpus, mtp, tag)
                        row.update({"length": length, "kv": kv, "gpus": gpus, "mtp": mtp})
                        w.writerow(row)
                        fh.flush()
                        print(json.dumps(row, sort_keys=True), flush=True)
                        time.sleep(3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
