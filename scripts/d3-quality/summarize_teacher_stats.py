#!/usr/bin/env python3
"""Summarise teacher_stream calibration statistics (coverage, activation energy)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

GROUPS = [
    ("routed_experts_gate_up", None),
    ("routed_experts_down", None),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats-dir", default="/home/penis/Desktop/work/facet-capability/calib/stats")
    ap.add_argument("--out", default="/home/penis/Desktop/work/facet-capability/calib/teacher_stats_summary.json")
    args = ap.parse_args()
    files = sorted(Path(args.stats_dir).glob("layer_*.pt"))
    per_layer = []
    for f in files:
        st = torch.load(f, map_location="cpu", weights_only=False)
        il = int(st["layer"])
        rc = np.asarray(st["router_counts"], dtype=np.int64)
        wsum = np.asarray(st["router_wsum"], dtype=np.float64)
        psum = np.asarray(st["router_prob_sum"], dtype=np.float64)
        lsum = np.asarray(st["router_logit_sum"], dtype=np.float64)
        lsq = np.asarray(st["router_logit_sq"], dtype=np.float64)
        gu = np.asarray(st["experts_gate_up_in_sum2"], dtype=np.float32)  # [E, h]
        dn = np.asarray(st["experts_down_in_sum2"], dtype=np.float32)     # [E, ff]
        gu_w = np.asarray(st["experts_gate_up_in_sum2_w"], dtype=np.float32)
        dn_w = np.asarray(st["experts_down_in_sum2_w"], dtype=np.float32)
        ntok = int(st["tokens"])
        active = rc > 0
        entry = {
            "layer": il,
            "tokens": ntok,
            "router_tokens": int(st["router_tokens"]),
            "experts": int(rc.size),
            "active": int(active.sum()),
            "dead": int((rc == 0).sum()),
            "min_count": int(rc.min()),
            "p1_count": float(np.percentile(rc, 1)),
            "median_count": float(np.median(rc)),
            "max_count": int(rc.max()),
            "top12_share": float(rc.sum() / max(ntok * 12, 1)),
            "router_mass_covered_prob_sum": float(psum.sum()),
            "router_entropy_mean": float(st["router_entropy_mean"] * 512),
            "count_mean": float(rc.mean()),
            "count_cv": float(rc.std() / max(rc.mean(), 1e-9)),
            "gu_energy_per_token": float(gu.sum() / max(rc.sum(), 1)),  # mean ||x||^2 per routed token
            "dn_energy_per_token": float(dn.sum() / max(rc.sum(), 1)),
            "gu_energy_weighted": float(gu_w.sum()),
            "dn_energy_weighted": float(dn_w.sum()),
            "gu_expert_energy_sum": [float(x) for x in gu.sum(1)[:0]],  # placeholder omitted
        }
        # per-expert totals stored compactly (256 floats each)
        entry["gu_expert_energy"] = [float(x) for x in gu.sum(1)]
        entry["dn_expert_energy"] = [float(x) for x in dn.sum(1)]
        # dense linear group energies: sum of in_sum2 / ntok (mean squared input L2 norm)
        lin = {}
        for k, v in st["linear_in_sum2"].items():
            arr = np.asarray(v, dtype=np.float32)
            lin[k] = {
                "sum2": float(arr.sum()),
                "mean_sq_per_token": float(arr.sum() / max(ntok, 1)),
                "dim": int(arr.size),
            }
        entry["linear"] = lin
        per_layer.append(entry)
        print(f"L{il:02d}: active {entry['active']}/{entry['experts']} "
              f"min {entry['min_count']} med {entry['median_count']:.0f} "
              f"max {entry['max_count']} gu_E/tok {entry['gu_energy_per_token']:.1f} "
              f"dn_E/tok {entry['dn_energy_per_token']:.1f} "
              f"H(router) {entry['router_entropy_mean']:.3f}", flush=True)
    summary = {
        "layers": per_layer,
        "totals": {
            "layers": len(per_layer),
            "min_active": min(e["active"] for e in per_layer),
            "max_dead": max(e["dead"] for e in per_layer),
            "max_count_cv": max(e["count_cv"] for e in per_layer),
        },
        "notes": [
            "gu_energy_per_token: mean over routed token-expert assignments of ||x_in||^2 for gate_up",
            "dn_energy_per_token: mean over routed token-expert assignments of ||act||^2 for down",
            "linear[*].mean_sq_per_token: sum_i sum_t x_{t,i}^2 / n_tokens",
        ],
    }
    out = Path(args.out)
    out.write_text(json.dumps(summary, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
