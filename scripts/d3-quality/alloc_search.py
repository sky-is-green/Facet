#!/usr/bin/env python3
"""RCO/AutoQuant-style exact-budget format search over measured sensitivity
coefficients (additive surrogate). Uses real swap byte costs and measured
teacher-KL deltas on the 32x512 eval slice; the resulting allocation is then
verified by full-model teacher KL and capability gates."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path("/home/penis/Desktop/work/facet-capability")
MB = 1 << 20

def kld(tag):
    return float(json.loads((ROOT / "results" / f"{tag}.json").read_text())["kld"])

BASE = kld("kl-base-teacherim-32")
def dk(tag):
    return kld(tag) - BASE

coef = {
    "gu_xxs_q0": dk("gateup-q0-9") / 20.0,
    "gu_xxs_q1": dk("gateup-q10-19") / 20.0,
    "gu_xxs_q2": dk("gateup-q20-29") / 20.0,
    "gu_xxs_q3": dk("gateup-q30-39") / 20.0,
    "gu_iq3s_q2": dk("gateup-20-29-iq3s") / 20.0,
    "gu_iq3s_q3": dk("gateup-30-39-iq3s") / 20.0,
    "down_iq3s_early": dk("down-iq3s-early20") / 20.0,
    "down_iq3s_late": dk("down-iq3s-late20") / 20.0,
    "down_iq4xs_early": dk("down-iq4xs-early20") / 20.0,
    "down_iq4xs_late": dk("down-iq4xs-late20") / 20.0,
    "shared_q6": dk("shared-q6k-all"),
    "dense_q8": dk("dense-q8-all"),
    "dense_q5": dk("dense-q5k-all"),
    "emb_q6": dk("embhead-q6-all"),
    "hc_q6": dk("hc-q6-all"),
}

S_XXS = 16_777_216
S_S = 29_360_128
S_DOWN_S = 12_582_912
S_DOWN_XS = 39_845_888
S_SHARED = -30_474_272
S_DENSE_Q8 = 311_900_000
S_DENSE_Q5 = -170_233_600
S_EMB = 135_000_000
S_HC = -82_740_000

TARGET = 15_000_906_080
BASE_BYTES = 13_366_498_592
MTP_TENSOR_BYTES = 485_739_520
BUDGET = TARGET - BASE_BYTES - MTP_TENSOR_BYTES

items = []
for layer in range(40):
    q = layer // 10
    for proj in ("gate", "up"):
        opts = [("IQ2_S", 0, 0.0), ("IQ3_XXS", S_XXS, coef[f"gu_xxs_q{q}"])]
        if layer >= 20:
            total = coef["gu_iq3s_q2"] if q == 2 else coef["gu_iq3s_q3"]
            opts.append(("IQ3_S", S_S, total))
        items.append((f"L{layer:02d}_{proj}", opts))
for layer in range(40):
    ce = coef["down_iq3s_early"] if layer < 20 else coef["down_iq3s_late"]
    cx = coef["down_iq4xs_early"] if layer < 20 else coef["down_iq4xs_late"]
    items.append((f"L{layer:02d}_down", [
        ("IQ3_XXS", 0, 0.0), ("IQ3_S", S_DOWN_S, ce), ("IQ4_XS", S_DOWN_XS, cx)]))
items.append(("shared_exps", [("Q8_0", 0, 0.0), ("Q6_K", S_SHARED, coef["shared_q6"])]))
items.append(("dense_attn", [("Q6_K", 0, 0.0), ("Q8_0", S_DENSE_Q8, coef["dense_q8"]),
                             ("Q5_K", S_DENSE_Q5, coef["dense_q5"])]))
items.append(("emb_head", [("Q5_K", 0, 0.0), ("Q6_K", S_EMB, coef["emb_q6"])]))
items.append(("hc", [("Q8_0", 0, 0.0)]))  # keep Q8 floor: Q6 disables fused mixer (runtime)


def main():
    unit = MB
    off = 400  # allow up to 400 MiB of savings before final budget check
    cap = BUDGET // unit
    hi = cap + 500  # intermediate states may overspend before savings items apply
    n = off + hi + 1
    INF = 1e9
    dp = [INF] * n
    dp[off] = 0.0  # index = used_mib + off
    parents = []
    for name, opts in items:
        ndp = [INF] * n
        par = [(-1, -1)] * n
        for idx, val in enumerate(dp):
            if val >= INF / 2:
                continue
            used = idx - off
            for j, (typ, db, dkl) in enumerate(opts):
                nu = used + int(round(db / unit))
                ni = nu + off
                if 0 <= ni < n:
                    nv = val + dkl
                    if nv < ndp[ni]:
                        ndp[ni] = nv
                        par[ni] = (idx, j)
        dp = ndp
        parents.append(par)
    # choose best state with used <= cap (all states in range; allow only <= budget)
    best_i, best_v = -1, INF
    for idx, val in enumerate(dp):
        if 0 <= idx - off <= cap and val < best_v:
            best_i, best_v = idx, val
    used = best_i - off
    picks = {}
    cur = best_i
    for idx in range(len(items) - 1, -1, -1):
        prev, j = parents[idx][cur]
        picks[items[idx][0]] = items[idx][1][j][0]
        cur = prev
    print(f"budget {BUDGET} B ({cap} MiB); used {used} MiB ({used*unit} B); "
          f"slack {(cap-used)*unit} B")
    print(f"predicted delta KLD {best_v:+.6f}; predicted KLD {BASE+best_v:.6f} "
          f"(baseline {BASE:.6f})")
    cnt = Counter()
    for name, typ in picks.items():
        if name.startswith("L") and "_" in name:
            layer = int(name[1:3]); proj = name.split("_", 1)[1]
            base_t = {"gate": "IQ2_S", "up": "IQ2_S", "down": "IQ3_XXS"}[proj]
            if typ != base_t:
                cnt[(layer // 10 * 10, layer // 10 * 10 + 9, proj, typ)] += 1
        elif typ not in ("Q8_0", "Q6_K", "Q5_K"):
            pass
        else:
            cnt[(name, "", typ)] += 1
    # also print all non-base grouped including shared etc
    for name, typ in picks.items():
        if not name.startswith("L"):
            if name == "shared_exps" and typ == "Q6_K":
                cnt[(name, typ)] += 1
            elif name == "dense_attn" and typ != "Q6_K":
                cnt[(name, typ)] += 1
            elif name == "emb_head" and typ != "Q5_K":
                cnt[(name, typ)] += 1
            elif name == "hc" and typ != "Q8_0":
                cnt[(name, typ)] += 1
    # simplify print: recompute cleanly
    print("Selected non-baseline choices:")
    for l in range(0, 40, 10):
        for proj in ("gate", "up", "down"):
            c = Counter(picks[f"L{ll:02d}_{proj}"] for ll in range(l, l + 10))
            print(f"  layers {l:02d}-{l+9:02d} {proj:4s}: {dict(c)}")
    for name in ("shared_exps", "dense_attn", "emb_head", "hc"):
        print(f"  {name}: {picks[name]}")
    out = {
        "budget_bytes": BUDGET, "used_bytes": used * unit,
        "predicted_delta_kld": best_v, "predicted_final_kld": BASE + best_v,
        "base_kld": BASE, "coefficients": coef, "picks": picks,
    }
    (ROOT / "results/alloc_search.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
