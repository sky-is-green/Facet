#!/usr/bin/env python3
"""Tokenise the eval-disjoint calibration corpus and build fixed windows."""
import argparse, json, numpy as np
from pathlib import Path
from transformers import AutoTokenizer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/home/penis/Desktop/qwen4-35b/facet-repo/results/calibration-allocation/corpus-mixed.txt")
    ap.add_argument("--model-dir", default="/home/penis/Desktop/work/models-qwen4/qwen4-35b-fp8")
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--n-calib", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="/home/penis/Desktop/work/facet-capability/data/calib_windows.npz")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    text = Path(args.corpus).read_text()
    ids = tok(text, add_special_tokens=False)["input_ids"]
    ids = np.asarray(ids, dtype=np.int64)
    n_win = len(ids) // args.seq
    wins = ids[:n_win * args.seq].reshape(n_win, args.seq)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_win)
    assert args.n_calib + args.n_eval <= n_win, (args.n_calib, args.n_eval, n_win)
    calib = wins[perm[:args.n_calib]].astype(np.int32)
    holdout = wins[perm[args.n_calib:]].astype(np.int32)
    extra = holdout[:args.n_eval]
    meta = {
        "corpus": args.corpus, "corpus_tokens": int(len(ids)),
        "seq": args.seq, "total_windows": int(n_win), "seed": args.seed,
        "n_calib": int(len(calib)), "calib_tokens": int(calib.size),
        "n_holdout": int(len(holdout)), "holdout_tokens": int(holdout.size),
        "n_extra": int(len(extra)), "extra_tokens": int(extra.size),
        "split": "random window permutation; calib first, holdout rest; extra=holdout[:n-eval]",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, calib_ids=calib, holdout_ids=holdout, extra_ids=extra,
             meta=np.array(json.dumps(meta)))
    print(json.dumps(meta, indent=1))
    print("wrote", args.out)

if __name__ == "__main__":
    main()
