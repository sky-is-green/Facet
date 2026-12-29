#!/usr/bin/env python3
"""Build merged candidate GGUF bodies from base + donor tensors and evaluate
them against a teacher KLD dump with Loom llama-perplexity (GPU1)."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/penis/Desktop/work/loom-scion-absorb/gguf-py")
import gguf  # noqa: E402
import candtool  # noqa: E402

BASE = "/home/penis/Desktop/work/facet-capability/cands/quality-teacherim.gguf"


def resolve_swaps(base_names: set[str], swaps: list[str]) -> dict[str, tuple[str, str]]:
    """swap spec: 'donor.gguf:regex' -> {tensor: (donor_path, name)}."""
    out = {}
    for spec in swaps:
        donor, pat = spec.split(":", 1)
        rx = re.compile(pat)
        r = gguf.GGUFReader(donor)
        names = [t.name for t in r.tensors if rx.fullmatch(t.name)]
        if not names:
            raise SystemExit(f"swap pattern matched nothing: {spec}")
        missing = [n for n in names if n not in base_names]
        if missing:
            raise SystemExit(f"base missing swap tensors: {missing[:5]}")
        for n in names:
            if n in out:
                raise SystemExit(f"duplicate swap for {n}")
            out[n] = (donor, n)
    return out


def merge_multi(base_path: str, out_path: str, swaps: dict[str, tuple[str, str]],
                name: str = "", extra_swaps: dict[str, str] | None = None):
    """extra_swaps: tensor name -> donor path (whole donor tensor)."""
    base = gguf.GGUFReader(base_path)
    donors: dict[str, dict] = {}
    plans: dict[str, object] = {}
    for tname, (dpath, dname) in swaps.items():
        if dpath not in donors:
            donors[dpath] = {t.name: t for t in gguf.GGUFReader(dpath).tensors}
        plans[tname] = donors[dpath][dname]
    for tname, dpath in (extra_swaps or {}).items():
        if dpath not in donors:
            donors[dpath] = {t.name: t for t in gguf.GGUFReader(dpath).tensors}
        if tname not in donors[dpath]:
            raise SystemExit(f"donor {dpath} missing {tname}")
        plans[tname] = donors[dpath][tname]
    base_names = {t.name for t in base.tensors}
    if set(plans) - base_names:
        raise SystemExit(f"base missing tensors: {sorted(set(plans) - base_names)[:5]}")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    w = gguf.GGUFWriter(str(out), "qwen4exp", use_temp_file=True)
    candtool.copy_metadata(base, w)
    if name:
        w.add_key_value("general.name", name, gguf.GGUFValueType.STRING)
    nrep = ncopy = 0
    for t in base.tensors:
        if t.name in plans:
            d = plans[t.name]
            # donor tensor raw bytes + type
            candtool.add_raw_tensor(w, t.name, d)
            nrep += 1
        else:
            candtool.add_raw_tensor(w, t.name, t)
            ncopy += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return {"replaced": nrep, "copied": ncopy, "bytes": out.stat().st_size}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--swap", action="append", default=[], help="donor.gguf:tensor-regex")
    ap.add_argument("--name", default="")
    ap.add_argument("--out-model", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--kld", default="/home/penis/Desktop/work/facet-capability/data/teacher-eval-32x512.kld")
    ap.add_argument("--results-dir", default="/home/penis/Desktop/work/facet-capability/results")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()
    if not args.swap:
        raise SystemExit("need --swap donor:regex")
    base_names = {t.name for t in gguf.GGUFReader(args.base).tensors}
    swaps = resolve_swaps(base_names, args.swap)
    # group changed tensors summary
    by_donor = {}
    for tname, (dpath, _) in swaps.items():
        by_donor.setdefault(Path(dpath).name, []).append(tname)
    tag = args.tag or ("cand-" + time.strftime("%H%M%S"))
    out_model = Path(args.out_model or f"/home/penis/Desktop/work/facet-capability/cands/{tag}.gguf")
    res_dir = Path(args.results_dir); res_dir.mkdir(parents=True, exist_ok=True)
    tmpdir = "/home/penis/Desktop/work/tmp"
    os.environ["TMPDIR"] = tmpdir
    print(f"[{tag}] merging {len(swaps)} tensors from {list(by_donor)}", flush=True)
    t0 = time.time()
    m = merge_multi(args.base, str(out_model), swaps, name=args.name or tag)
    print(f"[{tag}] built {out_model} ({m['bytes']/1e9:.3f} GB) in {time.time()-t0:.1f}s", flush=True)
    record = {
        "tag": tag, "base": args.base, "out_model": str(out_model),
        "model_bytes": m["bytes"], "replaced": m["replaced"],
        "swaps": [s for s in args.swap],
        "changed_by_donor": {k: len(v) for k, v in by_donor.items()},
        "base_bytes": Path(args.base).stat().st_size,
        "delta_bytes": m["bytes"] - Path(args.base).stat().st_size,
    }
    if args.build_only:
        (res_dir / f"{tag}.build.json").write_text(json.dumps(record, indent=1))
        return
    logp = res_dir / f"{tag}.kl.log"
    outp = res_dir / f"{tag}.kl.json"
    cmd = [sys.executable, str(HERE / "eval_kl.py"), "--model", str(out_model),
           "--kld", args.kld, "--out", str(outp), "--log", str(logp),
           "--timeout", str(args.timeout)]
    rc = subprocess.run(cmd).returncode
    if outp.exists():
        r = json.loads(outp.read_text())
        record.update(r)
        record["eval_rc"] = rc
    else:
        record["eval_rc"] = rc
    (res_dir / f"{tag}.json").write_text(json.dumps(record, indent=1))
    if not args.keep:
        try:
            out_model.unlink()
        except FileNotFoundError:
            pass
    print(f"[{tag}] DONE kld={record.get('kld')} se={record.get('kld_se')} "
          f"ppl_ratio={record.get('ppl_ratio')} top1={record.get('same_top_p')} "
          f"bytes={record['model_bytes']}", flush=True)
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
