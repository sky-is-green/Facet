#!/usr/bin/env python3
"""Build a donor GGUF holding selected F16-body tensors quantized with a
chosen type + imatrix (via partial GGUF + Loom llama-quantize).

Reuses candtool functions. Example:
  build_donor.py --name gateup-iq3xxs --pattern 'blk\\.\\d+\\.ffn_(gate|up)_exps\\.weight' \
      --qtype iq3_xxs --out donors/gateup-iq3xxs.gguf
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/penis/Desktop/work/loom-scion-absorb/gguf-py")
import gguf  # noqa: E402
import candtool  # noqa: E402

F16_BODY = "/home/penis/Desktop/work/models-qwen4/qwen4-35b-f16-body.gguf"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--src", default=F16_BODY)
    ap.add_argument("--pattern", action="append", default=[])
    ap.add_argument("--tensor", action="append", default=[])
    ap.add_argument("--qtype", required=True, help="e.g. iq3_xxs / q8_0 / q6_k / f16")
    ap.add_argument("--imatrix", default="/home/penis/Desktop/work/facet-capability/data/imatrix-teacher.gguf")
    ap.add_argument("--out", default="")
    ap.add_argument("--tmp-dir", default="/home/penis/Desktop/work/facet-capability/tmp")
    ap.add_argument("--log", default="")
    args = ap.parse_args()
    out = Path(args.out or f"/home/penis/Desktop/work/facet-capability/donors/{args.name}.gguf")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"donor exists, skipping: {out}")
        return
    # select names from source header
    r = gguf.GGUFReader(args.src)
    names = []
    pats = [re.compile(p) for p in args.pattern]
    wanted = set(args.tensor)
    for t in r.tensors:
        if t.name in wanted or any(p.fullmatch(t.name) for p in pats):
            names.append(t.name)
    if not names:
        raise SystemExit("no tensors matched")
    print(f"donor {args.name}: {len(names)} tensors -> {args.qtype}", flush=True)
    partial = tmp_dir / f"donor-{args.name}-f16.gguf"
    if partial.exists():
        partial.unlink()
    class A: pass
    a = A(); a.src = args.src; a.out = str(partial); a.tensors = names
    candtool.cmd_make_partial(a)
    log = Path(args.log or f"/home/penis/Desktop/work/facet-capability/logs/donor-{args.name}.log")
    q = A()
    q.model = str(partial); q.out = str(out); q.imatrix = args.imatrix
    q.recipe = ""; q.tensor_type = [f"{n}={args.qtype}" for n in names]
    q.default_type = "q6_k"; q.router_type = ""; q.token_embedding_type = ""
    q.output_tensor_type = ""; q.only_present = False; q.log = str(log)
    candtool.cmd_quantize(q)
    # verify donor
    rr = gguf.GGUFReader(str(out))
    got = {t.name: t.tensor_type.name.lower() for t in rr.tensors}
    bad = [(n, got.get(n)) for n in names if got.get(n) != args.qtype.lower()]
    if bad:
        raise SystemExit(f"donor verification failed: {bad[:5]}")
    print(f"donor ok: {out} ({out.stat().st_size/1e9:.3f} GB, {len(names)} tensors)", flush=True)
    partial.unlink()
    meta = {"name": args.name, "qtype": args.qtype, "n_tensors": len(names),
            "bytes": out.stat().st_size, "patterns": args.pattern,
            "tensors": names}
    (out.with_suffix(".meta.json")).write_text(__import__("json").dumps(meta, indent=1))


if __name__ == "__main__":
    main()
