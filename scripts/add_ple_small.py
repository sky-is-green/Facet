#!/usr/bin/env python3
"""Copy the per-layer PLE small tensors + PLE metadata into a Qwen4 package.

The F16 body export used for quantization lacks the 6 small PLE tensors
(ple_key/value/conv + norms); they are precision-independent and are spliced
from an existing package.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scion-llama.cpp-qwen4" / "gguf-py"))
import gguf  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--donor", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = gguf.GGUFReader(args.base)
    donor = gguf.GGUFReader(args.donor)
    have = {t.name for t in base.tensors}
    ple = [t for t in donor.tensors if "ple_" in t.name and t.name not in have]
    if not ple:
        raise SystemExit("donor has no new PLE tensors")

    w = gguf.GGUFWriter(args.out, "qwen4exp", use_temp_file=True)
    for key, f in base.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        sub = f.types[1] if len(f.types) > 1 else None
        w.add_key_value(key, f.contents(), f.types[0], sub)
    for key, f in donor.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        if key in base.fields:
            continue
        sub = f.types[1] if len(f.types) > 1 else None
        w.add_key_value(key, f.contents(), f.types[0], sub)

    for t in base.tensors:
        if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            w.add_tensor(t.name, t.data)
        else:
            w.add_tensor(t.name, t.data, raw_dtype=gguf.GGMLQuantizationType(t.tensor_type))
    for t in ple:
        if t.tensor_type not in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            raise SystemExit(f"unexpected PLE tensor type {t.name}")
        w.add_tensor(t.name, t.data)
        print("added", t.name)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
