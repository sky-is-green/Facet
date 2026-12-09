#!/usr/bin/env python3
"""Splice the latest split-layout F16 MTP head into an older fused-layout Qwen4 model.

The old converter fuses hc_*_down (out 256) + hc_*_inject (out 4) into
hc_*_down_inject (out 260); the graph reads the first 256 rows as down and the
last 4 as inject.  Everything else matches name-for-name.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scion-llama.cpp-qwen4" / "gguf-py"))
import gguf  # noqa: E402
import numpy as np  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--mtp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = gguf.GGUFReader(args.base)
    donor = {t.name: t for t in gguf.GGUFReader(args.mtp).tensors}
    fuse = {
        "blk.40.hc_attn_down_inject.weight": ("blk.40.hc_attn_down.weight", "blk.40.hc_attn_inject.weight"),
        "blk.40.hc_ffn_down_inject.weight": ("blk.40.hc_ffn_down.weight", "blk.40.hc_ffn_inject.weight"),
    }

    w = gguf.GGUFWriter(args.out, "qwen4exp", use_temp_file=True)
    for key, f in base.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        sub = f.types[1] if len(f.types) > 1 else None
        w.add_key_value(key, f.contents(), f.types[0], sub)

    n_mtp = 0
    for t in base.tensors:
        if t.name in fuse:
            d, i = (np.array(donor[n].data).astype(np.float32) for n in fuse[t.name])
            fused = np.concatenate([d, i], axis=0)
            print("fused", t.name, tuple(fused.shape))
            w.add_tensor(t.name, fused.astype(np.float16))
            n_mtp += 1
        elif t.name.startswith("blk.40."):
            if t.name not in donor:
                raise SystemExit(f"donor lacks {t.name}")
            d = donor[t.name]
            if d.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
                w.add_tensor(t.name, np.array(d.data))
            else:
                w.add_tensor(t.name, d.data, raw_dtype=gguf.GGMLQuantizationType(d.tensor_type))
            n_mtp += 1
        elif t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            w.add_tensor(t.name, t.data)
        else:
            w.add_tensor(t.name, t.data, raw_dtype=gguf.GGMLQuantizationType(t.tensor_type))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e9:.2f} GB, {n_mtp} blk.40 tensors)")


if __name__ == "__main__":
    main()
