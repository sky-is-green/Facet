#!/usr/bin/env python3
"""Run the frozen strong-gate battery for small-tail20 through Strata on GPU1.

Sequential, resumable: each task runs against a freshly started Strata server
with its config; results are written under strata-small/results/raw/.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/penis/Desktop/work/facet-capability")
D3 = ROOT / "strata-small"
PY = "/home/penis/Desktop/work/.envs/scion-rocm/bin/python"
SERVER = "/home/penis/Desktop/work/strata/terminal/serve/server.py"
RUNNER = ROOT / "scripts" / "strata_hard_eval.py"
FACET = Path("/home/penis/Desktop/qwen4-35b/facet-repo")
SG = Path("/home/penis/Desktop/work/facet-finish/strong-gate")
LMEVAL = "/home/penis/Desktop/work/bench-2026-12/.venv-lm-eval/bin/lm-eval"
TOKENIZER = "/home/penis/Desktop/work/bench-2026-12/tokenizer-qwen4"
LMWRAP = "/home/penis/Desktop/work/bench-2026-12"
IMAGES = "/home/penis/Desktop/work/scion/qwen 4/eval/vision150"
VITEMS = str(FACET / "eval/vision150/items.jsonl")
VIDEOS = None

CFG_64 = D3 / "config-small-fast-64kctx.json"
CFG_96 = D3 / "config-small-fast-96kctx.json"
CFG_IFE = D3 / "config-small-ifeval.json"
CFG_VIS = D3 / "config-small-vision.json"

RAW = D3 / "results" / "raw"
LOGS = D3 / "logs"
STATUS = D3 / "battery-status.txt"


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


def wait_health(port: int, proc: subprocess.Popen, timeout: float) -> None:
    deadline = time.time() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server died rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if json.loads(r.read().decode()).get("status") == "ok":
                    return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("server health timeout")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        pass
    try:
        proc.wait(timeout=20)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
        try:
            proc.wait(timeout=10)
        except Exception:
            pass


def run_with_server(task: str, cfg_path: Path, port: int, cmd: list[str], log_path: Path,
                    timeout: float) -> int:
    base = json.loads(cfg_path.read_text())
    base["log"] = str(LOGS / f"task-{task}-server.log")
    cfg = D3 / f"task-config-{task}.json"
    cfg.write_text(json.dumps(base, indent=2) + "\n")
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = "1"
    env["LD_LIBRARY_PATH"] = "/opt/rocm/lib" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    sp_out = LOGS / f"task-{task}-server.out"
    with sp_out.open("w") as so:
        proc = subprocess.Popen(
            [PY, SERVER, "--engine", "strata", "--config", str(cfg), "--port", str(port)],
            cwd=str(D3), env=env, stdout=so, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        wait_health(port, proc, timeout=300)
        log(f"{task}: server ready")
        with log_path.open("w") as lo:
            cp = subprocess.run(cmd, cwd=str(D3), env=env, stdout=lo, stderr=subprocess.STDOUT,
                                timeout=timeout)
        log(f"{task}: client rc={cp.returncode}")
        return cp.returncode
    finally:
        stop_server(proc)


def have_done(task: str) -> bool:
    return (D3 / "results" / f".done-{task}").exists()


def mark_done(task: str, rc: int, elapsed: float) -> None:
    (D3 / "results" / f".done-{task}").write_text(
        json.dumps({"task": task, "rc": rc, "elapsed_s": round(elapsed, 1), "finished": now()}) + "\n")


def tasks() -> dict:
    return {
        "aime30": lambda: run_with_server(
            "aime30", CFG_64, 8140,
            [PY, str(RUNNER), "--url", "http://127.0.0.1:8140/v1/chat/completions",
             "--model", "facet-small-tail20-strata",
             "--items", str(FACET / "eval/qwen4-hard-v1/reasoning.jsonl"),
             "--family", "reasoning", "--limit", "30", "--max-tokens", "32768",
             "--temperature", "1.0", "--top-p", "0.95", "--top-k", "20",
             "--effort", "xhigh", "--thinking", "on",
             "--out", str(RAW / "aime30-32k-xhigh.jsonl"), "--tag", "small-tail20-strata"],
            LOGS / "aime30.eval.log", timeout=3 * 3600),
        "math500": lambda: run_with_server(
            "math500", CFG_64, 8141,
            [PY, str(RUNNER), "--url", "http://127.0.0.1:8141/v1/chat/completions",
             "--model", "facet-small-tail20-strata",
             "--items", str(SG / "items/math500-100.jsonl"),
             "--family", "reasoning", "--max-tokens", "32768",
             "--temperature", "1.0", "--top-p", "0.95", "--top-k", "20",
             "--effort", "xhigh", "--thinking", "on",
             "--out", str(RAW / "math500-100-32k-xhigh.jsonl"), "--tag", "small-tail20-strata"],
            LOGS / "math500.eval.log", timeout=3 * 3600),
        "tools100": lambda: run_with_server(
            "tools100", CFG_64, 8142,
            [PY, str(RUNNER), "--url", "http://127.0.0.1:8142/v1/chat/completions",
             "--model", "facet-small-tail20-strata",
             "--items", str(FACET / "eval/qwen4-hard-v1/tools.jsonl"),
             "--family", "tools", "--limit", "100", "--max-tokens", "16384",
             "--temperature", "1.0", "--top-p", "0.95", "--top-k", "20",
             "--effort", "high", "--thinking", "on",
             "--out", str(RAW / "tools100.jsonl"), "--tag", "small-tail20-strata"],
            LOGS / "tools100.eval.log", timeout=3 * 3600),
        "ifeval": lambda: run_with_server(
            "ifeval", CFG_IFE, 8143,
            [LMEVAL, "run", "--model", "local-chat-completions",
             "--model_args", f"base_url=http://127.0.0.1:8143/v1/chat/completions,model=facet,tokenizer={TOKENIZER},tokenizer_backend=huggingface,num_concurrent=1,max_retries=3,timeout=7200",
             "--tasks", "ifeval", "--apply_chat_template", "--batch_size", "1",
             "--include_path", LMWRAP + "/tasks",
             "--gen_kwargs", "max_gen_toks=1024,temperature=0,do_sample=false",
             "--output_path", str(RAW / "lm-eval-ifeval"), "--log_samples"],
            LOGS / "ifeval.lm-eval.log", timeout=3 * 3600),
        "vision150": lambda: run_with_server(
            "vision150", CFG_VIS, 8144,
            [PY, str(FACET / "scripts/vision150_eval.py"),
             "--url", "http://127.0.0.1:8144/v1/chat/completions",
             "--items", VITEMS, "--images", IMAGES,
             "--out", str(RAW / "vision150-f16.jsonl"), "--max-tokens", "1024",
             "--timeout", "900"],
            LOGS / "vision150.eval.log", timeout=3 * 3600),
        "coding25": lambda: run_with_server(
            "coding25", CFG_64, 8145,
            [PY, str(RUNNER), "--url", "http://127.0.0.1:8145/v1/chat/completions",
             "--model", "facet-small-tail20-strata",
             "--items", str(SG / "items/coding-25.jsonl"),
             "--family", "coding", "--max-tokens", "32768",
             "--temperature", "1.0", "--top-p", "0.95", "--top-k", "20",
             "--effort", "high", "--thinking", "on",
             "--out", str(RAW / "coding25-32k-high.jsonl"), "--tag", "small-tail20-strata"],
            LOGS / "coding25.eval.log", timeout=6 * 3600),
        "gpqa": lambda: run_with_server(
            "gpqa", CFG_64, 8146,
            [PY, str(RUNNER), "--url", "http://127.0.0.1:8146/v1/chat/completions",
             "--model", "facet-small-tail20-strata",
             "--items", str(SG / "items/gpqa-diamond.jsonl"),
             "--family", "reasoning", "--max-tokens", "32768",
             "--temperature", "1.0", "--top-p", "0.95", "--top-k", "20",
             "--effort", "xhigh", "--thinking", "on",
             "--out", str(RAW / "gpqa-diamond-32k-xhigh.jsonl"), "--tag", "small-tail20-strata"],
            LOGS / "gpqa.eval.log", timeout=12 * 3600),
        "reasoning100": lambda: run_with_server(
            "reasoning100", CFG_96, 8147,
            [PY, str(RUNNER), "--url", "http://127.0.0.1:8147/v1/chat/completions",
             "--model", "facet-small-tail20-strata-96k",
             "--items", str(FACET / "eval/qwen4-hard-v1/reasoning.jsonl"),
             "--family", "reasoning", "--limit", "100", "--max-tokens", "65536",
             "--temperature", "1.0", "--top-p", "0.95", "--top-k", "20",
             "--effort", "xhigh", "--thinking", "on",
             "--out", str(RAW / "reasoning100-64k-xhigh.jsonl"), "--tag", "small-tail20-strata"],
            LOGS / "reasoning100.eval.log", timeout=16 * 3600),
    }


DEFAULT_ORDER = ["aime30", "math500", "tools100", "ifeval", "vision150",
                 "coding25", "gpqa", "reasoning100"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    ts = tasks()
    order = args.tasks if args.tasks else DEFAULT_ORDER
    for name in order:
        if name not in ts:
            print(f"unknown task {name}", flush=True)
            return 2
        if have_done(name) and not args.force:
            log(f"{name}: already done, skipping")
            continue
        if args.force:
            for p in (D3 / "results" / f".done-{name}",):
                p.unlink(missing_ok=True)
            # wipe partial outputs for a clean forced rerun
            if name == "aime30":
                (RAW / "aime30-32k-xhigh.jsonl").unlink(missing_ok=True)
            elif name == "math500":
                (RAW / "math500-100-32k-xhigh.jsonl").unlink(missing_ok=True)
            elif name == "tools100":
                (RAW / "tools100.jsonl").unlink(missing_ok=True)
            elif name == "vision150":
                (RAW / "vision150-f16.jsonl").unlink(missing_ok=True)
            elif name == "coding25":
                (RAW / "coding25-32k-high.jsonl").unlink(missing_ok=True)
            elif name == "gpqa":
                (RAW / "gpqa-diamond-32k-xhigh.jsonl").unlink(missing_ok=True)
            elif name == "reasoning100":
                (RAW / "reasoning100-64k-xhigh.jsonl").unlink(missing_ok=True)
            elif name == "ifeval":
                shutil.rmtree(RAW / "lm-eval-ifeval", ignore_errors=True)
        log(f"{name}: START")
        t0 = time.time()
        rc = 1
        try:
            rc = ts[name]()
        except Exception as e:
            log(f"{name}: EXCEPTION {type(e).__name__}: {e}")
        elapsed = time.time() - t0
        log(f"{name}: END rc={rc} elapsed={elapsed/60:.1f}m")
        with STATUS.open("a") as f:
            f.write(f"{now()} {name} rc={rc} elapsed_min={elapsed/60:.1f}\n")
        if rc == 0:
            mark_done(name, rc, elapsed)
    log("ALL_REQUESTED_TASKS_FINISHED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
