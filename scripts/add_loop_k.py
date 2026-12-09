#!/usr/bin/env python3
"""Copy a loop adapter GGUF and add a per-pass expert-count tensor."""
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
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", required=True, help="comma-separated experts per pass")
    args = ap.parse_args()

    ks = [int(x) for x in args.k.split(",")]
    if not 1 <= len(ks) <= 8:
        raise SystemExit("1 to 8 pass counts")

    src = gguf.GGUFReader(args.src)
    w = gguf.GGUFWriter(args.out, "qwen4exp", use_temp_file=True)
    for key, f in src.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        sub = f.types[1] if len(f.types) > 1 else None
        w.add_key_value(key, f.contents(), f.types[0], sub)
    for t in src.tensors:
        if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            w.add_tensor(t.name, t.data)
        else:
            w.add_tensor(t.name, t.data, raw_dtype=gguf.GGMLQuantizationType(t.tensor_type))
    w.add_tensor("loop.k.weight", np.asarray(ks, dtype=np.int32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out} k={ks} ({Path(args.out).stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
