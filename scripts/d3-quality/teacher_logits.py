#!/usr/bin/env python3
"""Turn saved teacher final-hidden windows into a Loom/llama.cpp `_logits_`
KLD base file (second-half layout, n_ctx=512, 255 rows/chunk).

The writer mirrors tools/perplexity/perplexity.cpp:
  header: "_logits_" | u32 n_ctx | i32 n_vocab | i32 n_chunk
  tokens: i32[n_chunk, n_ctx]
  rows per chunk: n_ctx - 1 - n_ctx/2, each:
    f32 scale | f32 min_log_prob | u16 codes[n_vocab]
  where min_logit = max(min(logits), max(logits) - 16) and
  log_prob = scale*code + min_log_prob.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch


def quantize_rows(logits: torch.Tensor):
    """logits fp32 [B, V] -> (hdr_f32 [B,2], codes u16 [B, V], nll_sum per-token proxy)."""
    max_l = logits.max(dim=-1).values
    min_l = logits.min(dim=-1).values
    min_l = torch.maximum(min_l, max_l - 16.0)
    lse = torch.logsumexp(logits - max_l[:, None], dim=-1)
    min_lp = min_l - max_l - lse
    scale = (max_l - min_l) / 65535.0
    positive = scale > 0
    safe = torch.where(positive, scale, torch.ones_like(scale))
    qf = (logits - min_l[:, None]) / safe[:, None]
    q = torch.where((logits > min_l[:, None]) & positive[:, None],
                    torch.round(qf), torch.zeros_like(logits))
    q = q.clamp(0, 65535).to(torch.uint16)
    hdr = torch.stack([scale, min_lp], dim=-1).to(torch.float32).contiguous()
    log_z = max_l + lse
    return hdr, q, log_z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/penis/Desktop/work/models-qwen4/qwen4-35b-fp8")
    ap.add_argument("--hidden", default="/home/penis/Desktop/work/facet-capability/calib/final_hidden_extra.pt")
    ap.add_argument("--ids", default="/home/penis/Desktop/work/facet-capability/calib/boundaries/extra_ids.npy")
    ap.add_argument("--out", default="/home/penis/Desktop/work/facet-capability/data/teacher-eval-8x512.kld")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--row-chunk", type=int, default=32)
    ap.add_argument("--meta", default="")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    device = torch.device(args.device)
    model_dir = Path(args.model_dir)
    hidden = torch.load(args.hidden, map_location="cpu")
    if hidden.dim() != 3:
        raise SystemExit(f"hidden shape {tuple(hidden.shape)} is not [W,S,H]")
    n_chunk, n_ctx, hdim = map(int, hidden.shape)
    ids = np.load(args.ids).astype(np.int64)
    if ids.shape != (n_chunk, n_ctx):
        raise SystemExit(f"ids shape {ids.shape} != hidden {(n_chunk, n_ctx)}")
    first = n_ctx // 2
    rows_per_chunk = n_ctx - 1 - first

    # lm_head weight (bf16, no scale_inv)
    wm = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    from safetensors import safe_open
    key = "lm_head.weight"
    with safe_open(str(model_dir / "shards" / wm[key]), framework="pt", device="cpu") as f:
        head = f.get_tensor(key).to(torch.bfloat16)
    n_vocab = int(head.shape[0])
    nv = 2 * ((n_vocab + 1) // 2) + 4
    print(f"teacher logits: {n_chunk} windows x {rows_per_chunk} rows "
          f"({n_chunk * rows_per_chunk} positions), vocab {n_vocab}, nv {nv}", flush=True)

    W = head.to(device=device, dtype=torch.float32)
    del head
    # [n_chunk, rows_per_chunk, H] -> [R, H]
    x = hidden[:, first:n_ctx - 1, :].reshape(-1, hdim).to(device=device).float()
    n_rows = int(x.shape[0])
    assert n_rows == n_chunk * rows_per_chunk
    targets = torch.from_numpy(ids[:, first + 1:].reshape(-1)).to(device)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    nll_sum = 0.0
    nll2_sum = 0.0
    with open(out_path, "wb") as f:
        f.write(b"_logits_")
        f.write(struct.pack("<I", n_ctx))
        f.write(struct.pack("<i", n_vocab))
        f.write(struct.pack("<i", n_chunk))
        np.asarray(ids, dtype="<i4").tofile(f)
        for a in range(0, n_rows, args.row_chunk):
            b = min(a + args.row_chunk, n_rows)
            logits = x[a:b] @ W.T  # fp32 [B, V]
            hdr, q, log_z = quantize_rows(logits)
            # NLL against the actual target token
            tgt_logit = logits.gather(1, targets[a:b, None]).squeeze(1)
            nll = log_z - tgt_logit
            nll_sum += float(nll.sum().item())
            nll2_sum += float((nll * nll).sum().item())
            hdr_u16 = hdr.view(torch.uint16)  # [B, 4]
            row = torch.cat([hdr_u16, q], dim=-1).contiguous()
            assert row.shape == (b - a, nv), row.shape
            f.write(row.cpu().numpy().astype("<u2", copy=False).tobytes())
            del logits, hdr, q, row, nll
            if (a // args.row_chunk) % 16 == 0:
                print(f"  rows {b}/{n_rows} ({time.time() - t0:.1f}s)", flush=True)
    mean_nll = nll_sum / n_rows
    import math
    meta = {
        "file": str(out_path), "bytes": out_path.stat().st_size,
        "n_ctx": n_ctx, "n_vocab": n_vocab, "n_chunk": n_chunk,
        "rows_per_chunk": rows_per_chunk, "first": first,
        "scored_positions": n_rows,
        "teacher_ppl_half": math.exp(mean_nll),
        "teacher_nll_half": mean_nll,
        "teacher_nll_se": math.sqrt(max(nll2_sum / n_rows - mean_nll ** 2, 0) / max(n_rows - 1, 1)),
        "device": str(device), "seconds": time.time() - t0,
    }
    print(json.dumps(meta, indent=1), flush=True)
    mp = Path(args.meta) if args.meta else out_path.with_suffix(".meta.json")
    mp.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
