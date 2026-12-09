#!/usr/bin/env python3
"""Add a head-only MTP GGUF (split hc layout) to a Qwen4 base GGUF."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_compat import load_gguf  # noqa: E402

gguf = load_gguf()
import numpy as np  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--qtype", default="f16", choices=["f16", "q8_0"])
    ap.add_argument("--meta-donor", help="block_count+1 package with per-layer metadata")
    args = ap.parse_args()

    base = gguf.GGUFReader(args.base)
    head = {t.name: t for t in gguf.GGUFReader(args.head).tensors}
    meta = gguf.GGUFReader(args.meta_donor).fields if args.meta_donor else {}
    block_count = int(base.fields["qwen4exp.block_count"].contents())
    prefix = f"blk.{block_count}."
    if not head:
        raise SystemExit("head has no tensors")
    bad = [n for n in head if not n.startswith(prefix)]
    if bad:
        raise SystemExit(f"head tensors outside {prefix}: {bad[:3]}")
    clash = [n for n in head if n in {t.name for t in base.tensors}]
    if clash:
        raise SystemExit(f"base already has {clash[:3]}")

    q8 = args.qtype == "q8_0"
    w = gguf.GGUFWriter(args.out, "qwen4exp", use_temp_file=True)
    for key, f in base.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        if key in ("qwen4exp.block_count", "qwen4exp.nextn_predict_layers"):
            continue
        sub = f.types[1] if len(f.types) > 1 else None
        val = f.contents()
        if key in meta:
            dv = meta[key].contents()
            if isinstance(val, (list, tuple, np.ndarray)) and len(val) == block_count and len(dv) == block_count + 1:
                if list(dv[:block_count]) != list(val):
                    raise SystemExit(f"meta donor prefix mismatch on {key}")
                val = dv
        w.add_key_value(key, val, f.types[0], sub)
    w.add_key_value("qwen4exp.block_count", block_count + 1, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.nextn_predict_layers", 1, gguf.GGUFValueType.UINT32)

    for t in base.tensors:
        if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            w.add_tensor(t.name, t.data)
        else:
            w.add_tensor(t.name, t.data, raw_dtype=gguf.GGMLQuantizationType(t.tensor_type))

    n_q8 = 0
    for name, t in head.items():
        a = np.array(t.data)
        qtype = gguf.GGMLQuantizationType(t.tensor_type)
        if q8 and a.ndim >= 2 and a.shape[-1] % 32 == 0:
            q = gguf.quants.quantize(a.astype(np.float32), gguf.GGMLQuantizationType.Q8_0)
            w.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            n_q8 += 1
        elif qtype in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            w.add_tensor(name, a if a.dtype in (np.float32, np.float16) else a.astype(np.float32))
        else:
            w.add_tensor(name, a, raw_dtype=qtype)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e9:.2f} GB), "
          f"block_count {block_count + 1}, {len(head)} head tensors, {n_q8} q8_0")


if __name__ == "__main__":
    main()
