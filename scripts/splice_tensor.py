#!/usr/bin/env python3
"""Replace selected tensors in a Qwen4 GGUF with re-quantized donor tensors.

  python3 splice_tensor.py --base pkg.gguf --donor f16-body.gguf \
      --spec token_embd.weight=q8_0,output.weight=q6_k --out new.gguf
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scion-llama.cpp-qwen4" / "gguf-py"))
import gguf  # noqa: E402
import numpy as np  # noqa: E402

TYPES = {name.lower(): t for name, t in gguf.GGMLQuantizationType.__members__.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--donor", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    spec = {}
    for item in args.spec.split(","):
        name, typ = item.rsplit("=", 1)
        spec[name.strip()] = TYPES[typ.strip().lower()]
    base = gguf.GGUFReader(args.base)
    donor = {t.name: t for t in gguf.GGUFReader(args.donor).tensors}
    for name in spec:
        if name not in donor:
            raise SystemExit(f"donor lacks {name}")

    w = gguf.GGUFWriter(args.out, "qwen4exp", use_temp_file=True)
    for key, f in base.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        sub = f.types[1] if len(f.types) > 1 else None
        w.add_key_value(key, f.contents(), f.types[0], sub)
    for t in base.tensors:
        if t.name in spec:
            qtype = spec[t.name]
            a = np.array(donor[t.name].data).astype(np.float32)
            if qtype == gguf.GGMLQuantizationType.F16:
                w.add_tensor(t.name, a.astype(np.float16))
            else:
                q = gguf.quants.quantize(a, qtype)
                w.add_tensor(t.name, q, raw_dtype=qtype)
            print(f"replaced {t.name}: {gguf.GGMLQuantizationType(t.tensor_type).name} -> {qtype.name}")
        elif t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            w.add_tensor(t.name, t.data)
        else:
            w.add_tensor(t.name, t.data, raw_dtype=gguf.GGMLQuantizationType(t.tensor_type))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
