#!/usr/bin/env python3
"""Score 512-token PPL chunks through one resident Strata serve engine using
--short-read + STRATA_LOGPOS teacher-forced target log-probabilities.

Each chunk is read as a prompt (all tokens through the verify windows) with
`GEN 1 <512 ids>`.  Rows are `pos target_id logp(target) ...`; row pos scores
token ids[pos+1].  The strong-gate/llama.cpp PPL protocol scores logits at
positions 256..510 -> target tokens 257..511 (255 per chunk).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import time

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--first", type=int, default=256)
    ap.add_argument("--config", default="/home/penis/Desktop/work/facet-capability/strata-D3/config-D3-ppl-score.json")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="/home/penis/Desktop/work/facet-capability/strata-D3/results/ppl")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    out = pathlib.Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tsv = out / f"logpos-{args.tag}.tsv"
    jsonl = out / f"chunks-{args.tag}.jsonl"
    eng_log = out / f"engine-{args.tag}.log"
    ids = np.load(args.ids).astype(np.int64)
    done = {}
    if jsonl.exists():
        for line in jsonl.open():
            try:
                r = json.loads(line)
                done[r["chunk"]] = r
            except Exception:
                pass
    # restart engine fresh for this invocation (rows append to tsv)
    env = dict(os.environ)
    env.update(cfg.get("env") or {})
    env["HIP_VISIBLE_DEVICES"] = "1"
    env["LD_LIBRARY_PATH"] = "/opt/rocm/lib" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["STRATA_LOGPOS"] = str(tsv)
    env["STRATA_LOGPOS_TOPK"] = "0"
    env.pop("STRATA_LOGPOS_EXTRA", None)
    argv = [cfg["exe"], "--serve", *cfg["args"]]
    if tsv.exists():
        tsv.unlink()
    errf = eng_log.open("w")
    t_start = time.time()
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf,
                         text=True, cwd=cfg.get("cwd"), env=env, bufsize=1)
    try:
        for line in p.stdout:
            if line.startswith("READY"):
                break
        else:
            raise RuntimeError(f"engine ended before READY; see {eng_log}")
        print(f"[{args.tag}] engine ready in {time.time()-t_start:.1f}s", flush=True)
        byte_pos = 0

        total_nll = sum(r["nll"] for r in done.values())
        total_tok = sum(r["n"] for r in done.values())
        with jsonl.open("a") as jf:
            for ci in range(args.start, args.start + args.chunks):
                if ci in done:
                    print(f"[{args.tag}] chunk {ci}: cached PPL {done[ci]['ppl']:.4f}", flush=True)
                    continue
                chunk = ids[ci * args.ctx:(ci + 1) * args.ctx]
                if len(chunk) != args.ctx:
                    raise RuntimeError(f"chunk {ci}: only {len(chunk)} ids")
                t0 = time.time()
                p.stdin.write("GEN 1 " + ",".join(map(str, chunk.tolist())) + "\n")
                p.stdin.flush()
                done_line = None
                for line in p.stdout:
                    if line.startswith(("DONE", "ERR")):
                        done_line = line.strip()
                        break
                wall = time.time() - t0
                if done_line is None or not done_line.startswith("DONE"):
                    raise RuntimeError(f"chunk {ci}: engine answered {done_line!r}")
                if tsv.exists():
                    with tsv.open("rb") as f:
                        f.seek(byte_pos)
                        data = f.read()
                        byte_pos = f.tell()
                    rows = data.decode().splitlines()
                else:
                    rows = []
                vals = {}
                for ln in rows:
                    f = ln.split("\t")
                    if len(f) < 8:
                        continue
                    row_pos = int(f[0])
                    tgt = int(f[1])
                    logp = float(f[2])
                    if row_pos in vals and vals[row_pos][0] != tgt:
                        raise RuntimeError(f"chunk {ci}: conflicting rows at pos {row_pos}")
                    vals[row_pos] = (tgt, logp)
                need = list(range(args.first, args.ctx - 1))   # 256..510
                missing = [q for q in need if q not in vals]
                if missing:
                    raise RuntimeError(f"chunk {ci}: missing positions {missing[:8]} n={len(missing)} rows={len(rows)}")
                nll = 0.0
                n = 0
                for q in need:
                    tgt, logp = vals[q]
                    if int(chunk[q + 1]) != tgt:
                        raise RuntimeError(f"chunk {ci}: row {q} target {tgt} != token {int(chunk[q+1])}")
                    nll -= logp
                    n += 1
                ppl = math.exp(nll / n)
                rec = {"chunk": ci, "nll": nll, "n": n, "ppl": ppl, "wall": wall,
                       "tag": args.tag, "ids": args.ids, "rows": len(rows)}
                jf.write(json.dumps(rec) + "\n")
                jf.flush()
                done[ci] = rec
                total_nll += nll
                total_tok += n
                print(f"[{args.tag}] chunk {ci}: PPL {ppl:.4f} nll {nll:.3f} n={n} rows={len(rows)} wall={wall:.2f}s", flush=True)
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
    finally:
        errf.close()
        if p.poll() is None:
            p.kill()
    if total_tok:
        summary = {
            "tag": args.tag, "ids": args.ids, "chunks_done": len(done), "ctx": args.ctx,
            "first": args.first, "ppl": math.exp(total_nll / total_tok),
            "nll": total_nll, "n": total_tok,
            "per_chunk": [done[k] for k in sorted(done)],
        }
        (out / f"summary-{args.tag}.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({k: summary[k] for k in ("tag", "chunks_done", "ppl", "nll", "n")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
