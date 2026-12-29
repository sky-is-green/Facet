#!/usr/bin/env python3
"""Pair chunk-level KL/PPL/log-ratio/top1 statistics vs baseline for all result logs."""
from __future__ import annotations
import json, re, glob, os
from pathlib import Path
import numpy as np

ROOT = Path("/home/penis/Desktop/work/facet-capability")
PAT = re.compile(r"^\s*(\d+)\s+([0-9.]+)\s*±\s*[0-9.]+\s+([-0-9.]+)\s*±\s*[0-9.]+\s+([0-9.]+)\s*±\s*[0-9.]+\s+([0-9.]+)\s*±\s*[0-9.]+\s*%\s+([0-9.]+)\s*±")
DOMS = [("hold",1,16),("c4",17,20),("code",21,24),("gsm",25,28),("wiki",29,32)]

def parse(path):
    rows = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        m = PAT.match(line)
        if m:
            i = int(m.group(1))
            rows[i] = {
                "ppl": float(m.group(2)), "ln": float(m.group(3)),
                "kld": float(m.group(4)), "rmsdp": float(m.group(5)),
                "top1": float(m.group(6)),
            }
    return rows

def de_cumulate(rows):
    """Loom prints cumulative averages per chunk; convert to per-chunk values.
    For a cumulative mean m_i over i equal-size chunks, chunk i mean =
    i*m_i - (i-1)*m_{i-1}."""
    keys = ["kld", "ln", "top1", "ppl", "rmsdp"]
    out = {}
    prev = {k: 0.0 for k in keys}
    for i in sorted(rows):
        rec = {}
        for k in keys:
            # table values are cumulative means over chunks 1..i
            # (rmsdp printed as mean squared diff RMS; use as-is cumulative)
            rec[k] = i * rows[i][k] - (i - 1) * prev[k]
            prev[k] = rows[i][k]
        out[i] = rec
    return out


def main():
    base_raw = parse(ROOT / "results/kl-base-teacherim-32.log")
    if not base_raw:
        raise SystemExit("no baseline log")
    base = de_cumulate(base_raw)
    print(f"baseline chunks {len(base)} kld={np.mean([v['kld'] for v in base.values()]):.6f}")
    rows = []
    for p in sorted((ROOT / "results").glob("*.kl.log")):
        tag = p.name[:-len(".kl.log")]
        if tag.startswith("kl-") or tag in ("base-teacherim",):
            continue
        cur = de_cumulate(parse(p))
        common = sorted(set(cur) & set(base))
        if not common:
            continue
        dk = np.array([cur[i]["kld"] - base[i]["kld"] for i in common])
        dn = np.array([cur[i]["ln"] - base[i]["ln"] for i in common])
        dt = np.array([cur[i]["top1"] - base[i]["top1"] for i in common])
        def se(x): return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
        # metadata
        meta = {}
        jp = ROOT / "results" / f"{tag}.json"
        if jp.exists():
            meta = json.loads(jp.read_text())
        dbytes = meta.get("model_bytes", 0) - json.loads((ROOT / "results/kl-base-teacherim-32.json").read_text())["model_bytes"] if meta.get("model_bytes") else 0
        rows.append((dk.mean(), tag, dk.mean(), se(dk), dn.mean(), se(dn), dt.mean(), se(dt), dbytes))
    print(f"{'tag':28s} {'dGB':>7s} {'dKLD':>10s} {'se':>9s} {'t':>7s} {'dlnRatio':>10s} {'dTop1%':>8s}")
    for _, tag, m, s, ln, lns, t1, t1s, db in sorted(rows):
        t = m / s if s > 0 else 0
        print(f"{tag:28s} {db/1e9:+7.3f} {m:+10.6f} {s:9.6f} {t:7.2f} {ln:+10.6f} {t1:+8.3f}")
    print("\nBy domain (chunk-weighted paired):")
    for _, tag, m, s, ln, lns, t1, t1s, db in sorted(rows):
        cur = de_cumulate(parse(ROOT / f"results/{tag}.kl.log"))
        parts = []
        for nm, lo, hi in DOMS:
            ks = [i for i in range(lo, hi + 1) if i in cur and i in base]
            if not ks: continue
            dk = np.array([cur[i]["kld"] - base[i]["kld"] for i in ks])
            parts.append(f"{nm}:{dk.mean():+.4f}")
        print(f"{tag:28s} " + " ".join(parts))

if __name__ == "__main__":
    main()
