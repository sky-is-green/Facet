#!/usr/bin/env python3
"""Build a Loom-compatible imatrix GGUF from teacher_stream per-layer stats.

Layout mirrors tools/imatrix/imatrix.cpp:
  <base>.in_sum2 : F32, per-expert expert-major [n_experts, ne0] for routed
                   experts (flat bytes are expert 0 row, expert 1 row, ...),
                   dense [ne0] for linears.
  <base>.counts  : F32, per-expert counts [n_experts] or dense [1].
Loom's quantizer divides sums by counts internally, so we write raw sums.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/penis/Desktop/work/loom-scion-absorb/gguf-py")
import gguf  # noqa: E402

SUFFIX_MAP = {
    "linear_attn.in_proj_qkv": "attn_qkv.weight",
    "linear_attn.in_proj_z": "attn_gate.weight",
    "linear_attn.in_proj_a": "ssm_alpha.weight",
    "linear_attn.in_proj_b": "ssm_beta.weight",
    "linear_attn.out_proj": "ssm_out.weight",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj": "ffn_up_shexp.weight",
    "mlp.shared_expert.down_proj": "ffn_down_shexp.weight",
    "mlp.shared_expert_gate": "ffn_gate_inp_shexp.weight",
    "attn_hyper_connection.input_mix_weight_down": "hc_attn_down.weight",
    "attn_hyper_connection.input_mix_weight_up": "hc_attn_up.weight",
    "attn_hyper_connection.block_inject_weight": "hc_attn_inject.weight",
    "mlp_hyper_connection.input_mix_weight_down": "hc_ffn_down.weight",
    "mlp_hyper_connection.input_mix_weight_up": "hc_ffn_up.weight",
    "mlp_hyper_connection.block_inject_weight": "hc_ffn_inject.weight",
    "ple.key_proj": "ple_key.weight",
    "ple.value_proj": "ple_value.weight",
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    # fused indexer projection feeds both split GGUF projections
    "self_attn.indexer.index_qk_proj": ["indexer.q_proj.weight", "indexer.k_proj.weight"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats-dir", default="/home/penis/Desktop/work/facet-capability/calib/stats")
    ap.add_argument("--out", default="/home/penis/Desktop/work/facet-capability/data/imatrix-teacher.gguf")
    ap.add_argument("--f16-body", default="/home/penis/Desktop/work/models-qwen4/qwen4-35b-f16-body.gguf")
    args = ap.parse_args()
    stats_dir = Path(args.stats_dir)
    files = sorted(stats_dir.glob("layer_*.pt"))
    print(f"loading {len(files)} layer stats files from {stats_dir}", flush=True)
    entries: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def put(name, sums, counts):
        if name in entries:
            raise KeyError(f"duplicate imatrix entry {name}")
        a = np.ascontiguousarray(sums, dtype=np.float32)
        c = np.ascontiguousarray(counts, dtype=np.float32)
        if a.size % c.size:
            raise ValueError(f"{name}: sums {a.size} not divisible by counts {c.size}")
        entries[name] = (a, c)

    for f in files:
        st = torch.load(f, map_location="cpu", weights_only=False)
        il = int(st["layer"])
        ntok = int(st["tokens"])
        counts_dense = np.array([ntok], dtype=np.float32)
        for hf, arr in st["linear_in_sum2"].items():
            gg = SUFFIX_MAP.get(hf)
            if gg is None:
                continue
            arr = np.asarray(arr, dtype=np.float32).reshape(-1)
            names = gg if isinstance(gg, list) else [gg]
            for n in names:
                put(f"blk.{il}.{n}", arr, counts_dense)

        rc = np.asarray(st["router_counts"], dtype=np.int64).astype(np.float32)
        gu = np.asarray(st["experts_gate_up_in_sum2"], dtype=np.float32)   # [E, h]
        dn = np.asarray(st["experts_down_in_sum2"], dtype=np.float32)      # [E, ff]
        if gu.shape[0] != rc.shape[0] or dn.shape[0] != rc.shape[0]:
            raise ValueError(f"layer {il}: expert dim mismatch")
        # expert-major flattened data; shape metadata [E, ne0]
        put(f"blk.{il}.ffn_gate_exps.weight", gu.reshape(-1), rc)
        put(f"blk.{il}.ffn_up_exps.weight", gu.reshape(-1), rc)
        put(f"blk.{il}.ffn_down_exps.weight", dn.reshape(-1), rc)
        print(f"  layer {il:02d}: {len(st['linear_in_sum2'])} linear entries, "
              f"experts active {int((rc > 0).sum())}/{len(rc)}", flush=True)

    # Validate against the F16 body tensor input dims where possible.
    r = gguf.GGUFReader(args.f16_body)
    body_dims = {}
    for t in r.tensors:
        body_dims[t.name] = (tuple(int(x) for x in t.shape), t.tensor_type.name)
    missing, mismatch = [], []
    for name, (a, c) in entries.items():
        if name not in body_dims:
            # indexer names / PLE could differ; record
            missing.append(name)
            continue
        shp, typ = body_dims[name]
        # GGUF shape is [in_dim, ...] in ggml order (reader order); compare nelements of one expert row
        in_dim = shp[0] if len(shp) >= 2 else shp[0]
        n_experts = int(c.size)
        if a.size != in_dim * n_experts:
            mismatch.append((name, a.size, in_dim, n_experts, shp))
    if missing:
        print(f"note: {len(missing)} entries not in F16 body (e.g. {missing[:5]})")
    if mismatch:
        print(f"WARNING: {len(mismatch)} dimension mismatches, e.g. {mismatch[:5]}")
        raise SystemExit(1)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(out), "imatrix")
    w.add_key_value("general.type", "imatrix", gguf.GGUFValueType.STRING)
    w.add_array("imatrix.datasets", ["corpus-mixed.txt (eval-disjoint; teacher_stream top-12)"])
    w.add_uint32("imatrix.chunk_count", 256)
    w.add_uint32("imatrix.chunk_size", 512)
    w.add_array("imatrix.stats_schema", [
        "sum_sq", "mean", "elements", "std_deviation", "skewness",
        "kurtosis", "gain", "h_norm", "l2_dist", "cossim", "pearson",
        "covariance"])
    for name in sorted(entries):
        a, c = entries[name]
        # reshape as [n_experts, ne0] for metadata readability; raw bytes are expert-major
        n_exp = int(c.size)
        w.add_tensor(name + ".in_sum2", a.reshape(n_exp, -1))
        w.add_tensor(name + ".counts", c.reshape(n_exp))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    meta = {
        "out": str(out), "bytes": out.stat().st_size,
        "entries": len(entries),
        "tensors": 2 * len(entries),
        "chunks": 256, "chunk_size": 512,
        "total_expert_layers": len(files),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()
