#!/usr/bin/env python3
"""Fast tensor-level candidate builder for Facet experiments.

  make-partial  : copy selected F16 tensors + metadata from F16 body into a
                  small GGUF that llama-quantize can quantize in seconds.
  merge         : copy a base GGUF, replacing selected tensors with donor
                  tensors (raw bytes + type preserved).
  quantize      : run llama-quantize on a (partial or full) F16 GGUF with a
                  tensor-type map and optional imatrix.

All writes use TMPDIR for GGUFWriter's spool file (set TMPDIR to a disk with
enough space before invoking).
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/home/penis/Desktop/work/loom-scion-absorb/gguf-py")
import gguf  # noqa: E402

LOOM_QUANTIZE = "/home/penis/Desktop/work/loom-scion-absorb/build-hip-release/bin/llama-quantize"


def copy_metadata(base: gguf.GGUFReader, w: gguf.GGUFWriter, skip=("general.architecture",)):
    for key, f in base.fields.items():
        if key.startswith("GGUF.") or key in skip:
            continue
        val = f.contents()
        sub = f.types[1] if len(f.types) > 1 else None
        w.add_key_value(key, val, f.types[0], sub)


def add_raw_tensor(w: gguf.GGUFWriter, name: str, t):
    qt = gguf.GGMLQuantizationType(t.tensor_type)
    if qt in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
        w.add_tensor(name, t.data)
    else:
        w.add_tensor(name, t.data, raw_dtype=qt)


def cmd_make_partial(args):
    src = gguf.GGUFReader(args.src)
    want = set(args.tensors)
    names = {t.name for t in src.tensors}
    missing = want - names
    if missing:
        raise SystemExit(f"missing source tensors: {sorted(missing)[:10]}")
    w = gguf.GGUFWriter(args.out, "qwen4exp", use_temp_file=True)
    copy_metadata(src, w)
    n = 0
    for t in src.tensors:
        if t.name not in want:
            continue
        if t.tensor_type not in (gguf.GGMLQuantizationType.F16,
                                 gguf.GGMLQuantizationType.F32):
            raise SystemExit(f"{t.name}: partial source is not F16/F32 "
                             f"({t.tensor_type})")
        w.add_tensor(t.name, t.data)
        n += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"partial: {n} tensors, {Path(args.out).stat().st_size/1e6:.1f} MB -> {args.out}")


def cmd_quantize(args):
    types = {}
    if args.recipe:
        for line in Path(args.recipe).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            k, v = line.split("=", 1)
            types[k.strip()] = v.strip()
    for spec in args.tensor_type or []:
        k, v = spec.split("=", 1)
        types[k] = v
    # For partial models, drop recipe entries not present in source (optional)
    if args.only_present:
        r = gguf.GGUFReader(args.model)
        present = {t.name for t in r.tensors}
        # keep recipe entries present; allow regex? only exact names here
        types = {k: v for k, v in types.items() if k in present}
    if not types:
        raise SystemExit("no tensor-type entries for quantize")
    rec_path = Path(args.out).with_suffix(".types.txt")
    rec_path.write_text("".join(f"{k}={v}\n" for k, v in sorted(types.items())))
    cmd = [LOOM_QUANTIZE]
    if args.imatrix:
        cmd += ["--imatrix", args.imatrix]
    cmd += ["--tensor-type-file", str(rec_path)]
    if args.router_type:
        cmd += ["--tensor-type", f"ffn_gate_inp={args.router_type}"]
    if args.token_embedding_type:
        cmd += ["--token-embedding-type", args.token_embedding_type]
    if args.output_tensor_type:
        cmd += ["--output-tensor-type", args.output_tensor_type]
    cmd += [args.model, args.out, args.default_type]
    print("RUN:", " ".join(cmd), flush=True)
    env = dict(os.environ)
    env.setdefault("HIP_VISIBLE_DEVICES", "1")
    env.setdefault("LD_LIBRARY_PATH", "/opt/rocm/lib")
    env.setdefault("TMPDIR", "/home/penis/Desktop/work/tmp")
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log) if args.log else None
    with open(log_path, "w") if log_path else open(os.devnull, "w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
    if rc != 0:
        if log_path:
            print(Path(log_path).read_text()[-3000:])
        raise SystemExit(f"llama-quantize failed rc={rc}")
    print("quantized:", args.out, f"{Path(args.out).stat().st_size/1e6:.1f} MB")
    if log_path:
        txt = Path(log_path).read_text()
        for line in txt.splitlines():
            if ("importance matrix" in line or "did not find imatrix" in line
                    or "quantize time" in line or "model size" in line
                    or "quant size" in line):
                print("  ", line)


def cmd_merge(args):
    base = gguf.GGUFReader(args.base)
    donor = {t.name: t for t in gguf.GGUFReader(args.donor).tensors}
    names = set(args.tensors) if args.tensors else set(donor)
    # Keep only donor names actually present in base
    base_names = {t.name for t in base.tensors}
    missing = names - base_names
    if missing:
        raise SystemExit(f"tensors missing from base: {sorted(missing)[:10]}")
    w = gguf.GGUFWriter(args.out, "qwen4exp", use_temp_file=True)
    copy_metadata(base, w)
    if args.name:
        w.add_key_value("general.name", args.name, gguf.GGUFValueType.STRING)
    nrep = ncopy = 0
    for t in base.tensors:
        if t.name in names:
            d = donor.get(t.name)
            if d is None:
                raise SystemExit(f"donor missing {t.name}")
            add_raw_tensor(w, t.name, d)
            nrep += 1
        else:
            add_raw_tensor(w, t.name, t)
            ncopy += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"merged: {nrep} replaced, {ncopy} copied -> {args.out} "
          f"({Path(args.out).stat().st_size} bytes)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make-partial")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tensors", nargs="+", required=True)
    p.set_defaults(func=cmd_make_partial)

    p = sub.add_parser("quantize")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--imatrix", default="")
    p.add_argument("--recipe", default="")
    p.add_argument("--tensor-type", action="append", default=[])
    p.add_argument("--default-type", default="q6_k")
    p.add_argument("--router-type", default="")
    p.add_argument("--token-embedding-type", default="")
    p.add_argument("--output-tensor-type", default="")
    p.add_argument("--only-present", action="store_true")
    p.add_argument("--log", default="")
    p.set_defaults(func=cmd_quantize)

    p = sub.add_parser("merge")
    p.add_argument("--base", required=True)
    p.add_argument("--donor", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tensors", nargs="*", default=None)
    p.add_argument("--name", default="")
    p.set_defaults(func=cmd_merge)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
