#!/usr/bin/env python3
"""Copy a Qwen4 GGUF and replace expert_used_count with a per-layer array."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_compat import load_gguf  # noqa: E402

gguf = load_gguf()


def parse_spec(spec: str, n: int) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        k, count = part.split(":")
        out.extend([int(k)] * int(count))
    if len(out) != n:
        raise SystemExit(f"spec has {len(out)} layers, model has {n}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", required=True, help="K:layers,K:layers,...")
    ap.add_argument("--name", default=None, help="override general.name")
    args = ap.parse_args()

    src = gguf.GGUFReader(args.base)
    n_layer = int(src.fields["qwen4exp.block_count"].contents())
    ks = parse_spec(args.k, n_layer)

    w = gguf.GGUFWriter(args.out, "qwen4exp", use_temp_file=True)
    for key, f in src.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        if key == "qwen4exp.expert_used_count":
            continue
        if key == "general.name" and args.name:
            continue
        sub = f.types[1] if len(f.types) > 1 else None
        w.add_key_value(key, f.contents(), f.types[0], sub)
    if args.name:
        w.add_key_value("general.name", args.name, gguf.GGUFValueType.STRING)
    w.add_key_value("qwen4exp.expert_used_count", ks, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
    for t in src.tensors:
        if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            w.add_tensor(t.name, t.data)
        else:
            w.add_tensor(t.name, t.data, raw_dtype=gguf.GGMLQuantizationType(t.tensor_type))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out} k={args.k} ({Path(args.out).stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
