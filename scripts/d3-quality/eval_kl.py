#!/usr/bin/env python3
"""Evaluate a candidate GGUF body against the teacher KLD dump with Loom
llama-perplexity (GPU1 only) and parse the summary metrics."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

BIN = "/home/penis/Desktop/work/loom-scion-absorb/build-hip-release/bin/llama-perplexity"
TABLE = "/home/penis/Desktop/work/facet-finish/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf"


def parse_log(txt: str) -> dict:
    out = {}
    def grab(pat, cast=float):
        m = re.search(pat, txt)
        if not m:
            return None
        try:
            return cast(m.group(1))
        except Exception:
            return m.group(1)
    out["ppl_q"] = grab(r"Mean PPL\(Q\)\s*:\s*([0-9.]+)")
    out["ppl_q_se"] = grab(r"Mean PPL\(Q\)\s*:\s*[0-9.]+\s*±\s*([0-9.]+)")
    out["ppl_base"] = grab(r"Mean PPL\(base\)\s*:\s*([0-9.]+)")
    out["ln_ratio"] = grab(r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*([-0-9.]+)")
    out["ppl_ratio"] = grab(r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*([0-9.]+)")
    out["ppl_ratio_se"] = grab(r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*[0-9.]+\s*±\s*([0-9.]+)")
    # Mean KLD: mean ± se; multiple occurrences? final stats has spacing
    m = re.findall(r"Mean\s+KLD:\s*([0-9.]+)\s*±\s*([0-9.]+)", txt)
    if m:
        out["kld"] = float(m[-1][0]); out["kld_se"] = float(m[-1][1])
    out["kld_median"] = grab(r"Median\s+KLD:\s*([0-9.]+)")
    out["kld_p95"] = grab(r"95\.0%\s+KLD:\s*([0-9.]+)")
    out["kld_p99"] = grab(r"99\.0%\s+KLD:\s*([0-9.]+)")
    out["same_top_p"] = grab(r"Same top p:\s*([0-9.]+)")
    out["same_top_p_se"] = grab(r"Same top p:\s*[0-9.]+\s*±\s*([0-9.]+)")
    out["rms_dp"] = grab(r"RMS\s+Δp\s*:\s*([0-9.]+)")
    out["mean_dp"] = grab(r"Mean\s+Δp:\s*([-0-9.]+)")
    m = re.search(r"computing over (\d+) chunks, n_ctx=(\d+), batch_size=(\d+)", txt)
    if m:
        out["chunks"], out["n_ctx"], out["batch"] = map(int, m.groups())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kld", default="/home/penis/Desktop/work/facet-capability/data/teacher-eval-8x512.kld")
    ap.add_argument("--out", default="")
    ap.add_argument("--log", default="")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()
    model = Path(args.model)
    out_path = Path(args.out) if args.out else model.with_suffix(".kl.json")
    log_path = Path(args.log) if args.log else model.with_suffix(".kl.log")
    cmd = [
        BIN, "-m", str(model),
        "--ple", TABLE, "--lazy-mode", "auto",
        "-ngl", "99", "-fa", "on", "-c", "512", "-b", "512",
        "--kl-divergence", "--kl-divergence-base", args.kld,
    ] + list(args.extra)
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = "1"
    env["LD_LIBRARY_PATH"] = "/opt/rocm/lib"
    t0 = time.time()
    with open(log_path, "w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env,
                            timeout=args.timeout).returncode
    elapsed = time.time() - t0
    txt = log_path.read_text(errors="replace")
    res = parse_log(txt)
    res.update({
        "model": str(model), "model_bytes": model.stat().st_size,
        "kld_file": args.kld, "returncode": rc, "seconds": elapsed,
        "log": str(log_path),
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if rc != 0 or res.get("kld") is None:
        print(txt[-2000:])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
