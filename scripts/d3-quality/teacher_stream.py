#!/usr/bin/env python3
"""Layer-wise streaming teacher pass for Qwen4-35B-A3B (FP8 checkpoint -> BF16).

Runs every transformer layer once over all calibration windows, keeping only
the resident layer (and the 8192-wide hyper-connection hidden state) on GPU.
Accumulates per-tensor input activation second moments (imatrix-style,
including per-expert routed input second moments), router coverage, and can
park layer-boundary hidden states for later offline diagnostics/refinement.

Key properties
--------------
* Teacher weights come straight from the official FP8 checkpoint, dequantised
  block-wise to BF16 on CPU -> GPU (no approximation beyond the FP8 base).
* Facet top-12 routing is used (``config.num_experts_per_tok``), matching the
  deployed models.
* PLE rows are gathered on demand from the released Q4_G128 table GGUF, so the
  PLE table is identical to the release package.
* Windows are independent (batch=1, position 0..S-1, pure causal mask).
  Extra windows (held-out eval slice) can be appended; their forward is
  identical but they are skipped in calibration accumulators.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SCION_MOE = Path("/home/penis/Desktop/work/scion/qwen 3.8/moe")
sys.path.insert(0, str(SCION_MOE))
sys.path.insert(0, str(HERE))

import qwen4exp_proxy as q4  # noqa: E402
from q4_0_g128 import decode_np as decode_g128_np  # noqa: E402
from transformers import Qwen4ExpTextConfig  # noqa: E402
from transformers.models.qwen4_exp.modeling_qwen4_exp import (  # noqa: E402
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextRotaryEmbedding,
)
from transformers.masking_utils import (  # noqa: E402
    create_causal_mask,
    create_recurrent_attention_mask,
)
from transformers.integrations.moe import _grouped_linear  # noqa: E402


# --------------------------------------------------------------------------
# FP8 shard reader + layer loader
# --------------------------------------------------------------------------
class ShardReader:
    def __init__(self, shard_dir: Path, weight_map: dict):
        self.shard_dir = Path(shard_dir)
        self.weight_map = weight_map
        self.handles: dict[str, object] = {}

    def get(self, key: str):
        shard = self.weight_map[key]
        h = self.handles.get(shard)
        if h is None:
            from safetensors import safe_open
            h = self.handles[shard] = safe_open(
                str(self.shard_dir / shard), framework="pt", device="cpu")
        return h.get_tensor(key)

    def dequant(self, key: str, dtype=torch.bfloat16):
        """Return a (dequantised) tensor in ``dtype``."""
        t = self.get(key)
        si_key = key + "_scale_inv"
        if si_key in self.weight_map:
            si = self.get(si_key)
            t = q4.dequant_fp8_block(t, si).to(dtype)
        elif t.is_floating_point() and t.dtype != dtype:
            t = t.to(dtype)
        return t


class PLELoader:
    def __init__(self, table_path: str, dtype=torch.bfloat16):
        self.path = str(table_path)
        self.dtype = dtype
        self.data_start, self.tensors = q4._gguf_tensor_table(self.path)
        info = self.tensors.get("per_layer_token_embd.weight")
        if info is None:
            raise KeyError(f"{self.path}: per_layer_token_embd.weight missing")
        if info["type"] != 147:
            raise ValueError(f"{self.path}: PLE table type {info['type']} != 147")
        self.width = int(info["dims"][0])
        self.n_rows = int(info["dims"][1])
        self.row_bytes = (self.width // 128) * 66
        if self.width != 128:
            raise ValueError(f"unexpected PLE width {self.width}")
        self.row_offset = self.data_start + int(info["offset"])

    def load_rows(self, needed_ids: torch.Tensor):
        ids = torch.unique(needed_ids.long().cpu())
        if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= self.n_rows):
            raise IndexError(
                f"PLE id range [{int(ids.min())}, {int(ids.max())}] outside "
                f"[0, {self.n_rows})")
        mm = np.memmap(self.path, dtype=np.uint8, mode="r",
                       offset=self.row_offset,
                       shape=(self.n_rows, self.row_bytes))
        out = torch.empty((ids.numel(), self.width), dtype=self.dtype)
        step = 65536
        ids_np = ids.numpy()
        for a in range(0, ids.numel(), step):
            b = min(a + step, ids.numel())
            blocks = np.asarray(mm[ids_np[a:b]]).reshape(-1, 1, self.row_bytes)
            dec = decode_g128_np(blocks).reshape(-1, self.width)  # float32
            out[a:b] = torch.from_numpy(dec).to(self.dtype)
        del mm
        return ids, out


def make_tcfg(model_dir: Path, top_k: int):
    raw = json.loads((model_dir / "config.json").read_text())
    tcfg = Qwen4ExpTextConfig(**raw.get("text_config", raw))
    tcfg._attn_implementation = "sdpa"
    tcfg._experts_implementation = "grouped_mm"
    tcfg.num_experts_per_tok = int(top_k)
    if hasattr(tcfg, "mtp_num_hidden_layers"):
        tcfg.mtp_num_hidden_layers = 0
    return tcfg


def layer_nonexpert_keys(weight_map: dict, il: int, expected_layers: int = 40):
    prefix = f"model.language_model.layers.{il}."
    keys = []
    for k in weight_map:
        if not k.startswith(prefix):
            continue
        suf = k[len(prefix):]
        if suf.startswith("mlp.experts."):
            continue
        if suf.endswith("_scale_inv"):
            continue
        if suf.startswith("ple.ple_embedding."):
            continue  # sparse PLE wrapper recomputes the tiny index buffers
        keys.append((k, suf))
    return keys


def load_layer(il: int, tcfg, reader: ShardReader, weight_map: dict,
               device: torch.device, ple_loader: PLELoader | None,
               all_ids_gpu: torch.Tensor | None = None,
               verbose: bool = True):
    """Construct one HF decoder layer, load its real weights, move to GPU."""
    t0 = time.time()
    prefix = f"model.language_model.layers.{il}."
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with q4.sparse_ple_construction():
            layer = Qwen4ExpTextDecoderLayer(tcfg, il)
    finally:
        torch.set_default_dtype(prev_dtype)

    state = {}
    for key, suf in layer_nonexpert_keys(weight_map, il):
        state[suf] = reader.dequant(key, torch.bfloat16)
    missing, unexpected = layer.load_state_dict(state, strict=False, assign=True)
    del state
    allowed_missing = {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}
    bad_missing = [k for k in missing
                   if k not in allowed_missing and "ple_embedding" not in k]
    if unexpected or bad_missing:
        raise RuntimeError(
            f"layer {il} non-expert state mismatch: missing={bad_missing[:5]} "
            f"unexpected={unexpected[:5]}")
    t1 = time.time()

    E = int(tcfg.num_experts)
    ff = int(tcfg.moe_intermediate_size)
    h = int(tcfg.hidden_size)
    gu = torch.empty((E, 2 * ff, h), dtype=torch.bfloat16)
    dn = torch.empty((E, h, ff), dtype=torch.bfloat16)
    eprefix = f"{prefix}mlp.experts."
    for e in range(E):
        gk = f"{eprefix}{e}.gate_proj.weight"
        uk = f"{eprefix}{e}.up_proj.weight"
        dk = f"{eprefix}{e}.down_proj.weight"
        gu[e, :ff] = reader.dequant(gk, torch.bfloat16)
        gu[e, ff:] = reader.dequant(uk, torch.bfloat16)
        dn[e] = reader.dequant(dk, torch.bfloat16)
    _m, u = layer.load_state_dict(
        {"mlp.experts.gate_up_proj": gu, "mlp.experts.down_proj": dn},
        strict=False, assign=True)
    if u:
        raise RuntimeError(f"layer {il} expert state unexpected={u[:5]}")
    del gu, dn
    t2 = time.time()

    layer = layer.to(device=device)
    layer.eval()
    for p in layer.parameters():
        p.requires_grad_(False)

    # Verify no meta parameters remain.
    bad = [n for n, p in layer.named_parameters() if p.is_meta]
    if bad:
        raise RuntimeError(f"layer {il} has meta params: {bad[:5]}")

    if layer.ple is not None:
        if ple_loader is None:
            raise RuntimeError("PLE layer needs --ple-gguf")
        if all_ids_gpu is None:
            raise RuntimeError("PLE layer needs all_ids_gpu")
        t3 = time.time()
        tab = layer.ple.ple_embedding.ngram_embedding
        tab.start_recording()
        with torch.no_grad():
            for i in range(all_ids_gpu.shape[0]):
                layer.ple.ple_embedding(all_ids_gpu[i:i + 1], None)
        needed = tab.stop_recording()
        ids_sorted, rows = ple_loader.load_rows(needed)
        tab.set_rows(ids_sorted.to(device), rows.to(device))
        if verbose:
            print(f"  L{il:02d} PLE rows: {rows.shape[0]} unique ids "
                  f"({rows.numel() * rows.element_size() / 1e6:.1f} MB) "
                  f"loaded in {time.time() - t3:.1f}s", flush=True)
        del needed, ids_sorted, rows
    if verbose:
        print(f"  L{il:02d} loaded in {time.time() - t0:.1f}s "
              f"(nonexpert {t1 - t0:.1f}s, experts {t2 - t1:.1f}s, "
              f"to-gpu {time.time() - t2:.1f}s)", flush=True)
    return layer


# --------------------------------------------------------------------------
# Capture hooks and expert path
# --------------------------------------------------------------------------
class LayerCapture:
    def __init__(self, layer, tcfg, device):
        E = int(tcfg.num_experts)
        h = int(tcfg.hidden_size)
        ff = int(tcfg.moe_intermediate_size)
        self.E, self.h, self.ff = E, h, ff
        self.capture = True
        self.tokens = 0
        self.linear_sum2: dict[str, torch.Tensor] = {}
        self.conv_sum2: dict[str, torch.Tensor] = {}
        self.router_counts = torch.zeros(E, dtype=torch.int64, device="cpu")
        self.router_wsum = torch.zeros(E, dtype=torch.float64, device=device)
        self.router_prob_sum = torch.zeros(E, dtype=torch.float64, device=device)
        self.router_logit_sum = torch.zeros(E, dtype=torch.float64, device=device)
        self.router_logit_sq = torch.zeros(E, dtype=torch.float64, device=device)
        self.router_entropy_sum = 0.0
        self.router_windows = 0
        self.exp_gu = torch.zeros(E, h, dtype=torch.float32, device=device)
        self.exp_gu_w = torch.zeros(E, h, dtype=torch.float32, device=device)
        self.exp_dn = torch.zeros(E, ff, dtype=torch.float32, device=device)
        self.exp_dn_w = torch.zeros(E, ff, dtype=torch.float32, device=device)
        self.handles = []
        self._install(layer, device)

    def _install(self, layer, device):
        cap = self
        for name, mod in layer.named_modules():
            if name == "" or name.startswith("mlp.experts"):
                continue
            if isinstance(mod, torch.nn.Linear):
                def lhook(m, inp, name=name, cap=cap):
                    if not cap.capture or not inp or inp[0] is None:
                        return
                    x = inp[0].detach()
                    flat = x.reshape(-1, x.shape[-1]).float()
                    s = flat.pow(2).sum(0)
                    prev = cap.linear_sum2.get(name)
                    cap.linear_sum2[name] = s if prev is None else prev + s
                self.handles.append(mod.register_forward_pre_hook(lhook))
            elif isinstance(mod, torch.nn.Conv1d):
                def chook(m, inp, name=name, cap=cap):
                    if not cap.capture or not inp or inp[0] is None:
                        return
                    x = inp[0].detach().float()
                    # [B, C, L] -> sum over batch and length
                    s = x.pow(2).sum(dim=(0, 2))
                    prev = cap.conv_sum2.get(name)
                    cap.conv_sum2[name] = s if prev is None else prev + s
                self.handles.append(mod.register_forward_pre_hook(chook))
        # router output hook
        gate = layer.mlp.gate
        E = self.E

        def rhook(mod, inp, out):
            if not cap.capture:
                return
            logits, scores, indices = out
            flat_idx = indices.reshape(-1)
            cap.router_counts += torch.bincount(
                flat_idx.cpu().long(), minlength=E)
            cap.router_wsum.index_add_(
                0, flat_idx, scores.reshape(-1).double())
            logf = logits.float()
            probs = torch.softmax(logf, dim=-1)
            cap.router_prob_sum += probs.double().sum(0)
            cap.router_logit_sum += logf.double().sum(0)
            cap.router_logit_sq += logf.double().pow(2).sum(0)
            ent = -(probs * torch.log(probs.clamp_min(1e-30))).sum(-1)
            cap.router_entropy_sum += float(ent.mean().item())
            cap.router_windows += 1
            cap.tokens += int(indices.shape[0])
        self.handles.append(gate.register_forward_hook(rhook))

        # custom experts forward: exact copy of the default grouped_mm path
        # (transformers.integrations.moe.grouped_mm_experts_forward) plus
        # routed activation-energy accumulators. The numerical path is the
        # same grouped GEMMs, so hidden states match the reference forward.
        experts = layer.mlp.experts

        def experts_forward(self_mod, hidden_states, top_k_index, top_k_weights):
            device = hidden_states.device
            num_top_k = top_k_index.size(-1)
            num_tokens = hidden_states.size(0)
            hidden_dim = hidden_states.size(-1)
            sample_weights = top_k_weights.reshape(-1)
            expert_ids = top_k_index.reshape(-1)
            expert_ids_g, perm = torch.sort(expert_ids)
            selected_hidden_states_g = hidden_states[perm // num_top_k]
            sample_weights_g = sample_weights[perm]
            histc_input = (expert_ids_g.float()
                           if device.type in ("cpu", "mps")
                           else expert_ids_g.int())
            tokens_per_expert = torch.histc(
                histc_input, bins=self_mod.num_experts, min=0,
                max=self_mod.num_experts - 1)
            offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
            sentinel_mask = (expert_ids_g >= self_mod.num_experts).unsqueeze(-1)
            expert_ids_g.clamp_(max=self_mod.num_experts - 1)
            if self_mod.has_gate:
                selected_weights = self_mod.gate_up_proj
                selected_biases = (self_mod.gate_up_proj_bias[expert_ids_g]
                                   if self_mod.has_bias else None)
            else:
                selected_weights = self_mod.up_proj
                selected_biases = (self_mod.up_proj_bias[expert_ids_g]
                                   if self_mod.has_bias else None)
            selected_hidden_states_g.masked_fill_(sentinel_mask, 0.0)
            if cap.capture:
                ids = expert_ids_g.long()
                w2 = sample_weights_g.float().pow(2)
                x2 = selected_hidden_states_g.float().pow(2)
                cap.exp_gu.index_add_(0, ids, x2)
                cap.exp_gu_w.index_add_(0, ids, x2 * w2[:, None])
                del x2
            proj_out = _grouped_linear(
                selected_hidden_states_g, selected_weights, offsets,
                bias=selected_biases, is_transposed=self_mod.is_transposed)
            proj_out = proj_out.masked_fill(sentinel_mask, 0.0)
            if self_mod.has_gate:
                proj_out = self_mod._apply_gate(proj_out)
            else:
                proj_out = self_mod.act_fn(proj_out)
            if cap.capture:
                a2 = proj_out.float().pow(2)
                cap.exp_dn.index_add_(0, ids, a2)
                cap.exp_dn_w.index_add_(0, ids, a2 * w2[:, None])
                del a2
            selected_weights = self_mod.down_proj
            selected_biases = (self_mod.down_proj_bias[expert_ids_g]
                               if self_mod.has_bias else None)
            proj_out = _grouped_linear(
                proj_out, selected_weights, offsets, bias=selected_biases,
                is_transposed=self_mod.is_transposed)
            proj_out = proj_out.masked_fill(sentinel_mask, 0.0)
            weighted_out = proj_out * sample_weights_g.unsqueeze(-1)
            inv_perm = torch.empty_like(perm)
            inv_perm[perm] = torch.arange(perm.size(0), device=device)
            weighted_out = weighted_out[inv_perm]
            final_hidden_states = weighted_out.view(
                num_tokens, num_top_k, hidden_dim).sum(dim=1)
            return final_hidden_states.to(hidden_states.dtype)

        experts.forward = types.MethodType(experts_forward, experts)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def to_cpu_stats(self, il: int, n_tokens: int):
        return {
            "layer": il,
            "tokens": n_tokens,
            "router_tokens": self.tokens,
            "router_counts": self.router_counts.numpy(),
            "router_wsum": self.router_wsum.cpu().numpy(),
            "router_prob_sum": self.router_prob_sum.cpu().numpy(),
            "router_logit_sum": self.router_logit_sum.cpu().numpy(),
            "router_logit_sq": self.router_logit_sq.cpu().numpy(),
            "router_entropy_mean": self.router_entropy_sum / max(self.router_windows, 1),
            "linear_in_sum2": {
                k: v.detach().cpu().numpy()
                for k, v in self.linear_sum2.items()},
            "conv_in_sum2": {
                k: v.detach().cpu().numpy()
                for k, v in self.conv_sum2.items()},
            "experts_gate_up_in_sum2": self.exp_gu.cpu().numpy(),
            "experts_gate_up_in_sum2_w": self.exp_gu_w.cpu().numpy(),
            "experts_down_in_sum2": self.exp_dn.cpu().numpy(),
            "experts_down_in_sum2_w": self.exp_dn_w.cpu().numpy(),
        }


# --------------------------------------------------------------------------
# Main streaming pass
# --------------------------------------------------------------------------
def build_masks(tcfg, device, seq):
    dummy = torch.zeros(1, seq, tcfg.hidden_size, dtype=torch.bfloat16,
                        device=device)
    pos = torch.arange(seq, device=device).view(1, 1, -1).expand(4, 1, -1)
    text_pos = pos[0]
    pos3 = pos[1:]
    mk = dict(config=tcfg, inputs_embeds=dummy, attention_mask=None,
              past_key_values=None, position_ids=text_pos,
              allow_is_causal_skip=False)
    attention_mask = create_causal_mask(**mk)
    conv_mask = create_recurrent_attention_mask(**mk)
    rotary = Qwen4ExpTextRotaryEmbedding(config=tcfg).to(device)
    position_embeddings = rotary(dummy, pos3)
    if attention_mask is None:
        raise RuntimeError("causal mask unexpectedly None")
    del dummy, pos
    return attention_mask, conv_mask, position_embeddings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/penis/Desktop/work/models-qwen4/qwen4-35b-fp8")
    ap.add_argument("--ple-gguf", default="/home/penis/Desktop/work/facet-finish/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf")
    ap.add_argument("--windows", default="/home/penis/Desktop/work/facet-capability/data/calib_windows.npz")
    ap.add_argument("--out-dir", default="/home/penis/Desktop/work/facet-capability/calib")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--n-calib", type=int, default=0, help="0=all calib in npz")
    ap.add_argument("--n-extra", type=int, default=0, help="0=all extra in npz")
    ap.add_argument("--layers", default="0:40", help="start:end or comma list")
    ap.add_argument("--no-stats", action="store_true")
    ap.add_argument("--boundary-dir", default="", help="save calib layer-input hidden states (uint16 memmap, big)")
    ap.add_argument("--save-final", action="store_true")
    ap.add_argument("--sleep", type=float, default=0.0)
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    q4.patch_indexer(fast=True)
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_dir = out_dir / "stats"
    stats_dir.mkdir(exist_ok=True)
    device = torch.device(args.device)

    tcfg = make_tcfg(model_dir, args.top_k)
    weight_map = json.loads(
        (model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    reader = ShardReader(model_dir / "shards", weight_map)

    z = np.load(args.windows)
    calib = z["calib_ids"]
    extra = z["extra_ids"] if "extra_ids" in z.files else np.zeros((0, calib.shape[1]), np.int32)
    if args.n_calib > 0:
        calib = calib[:args.n_calib]
    if args.n_extra >= 0 and "extra_ids" in z.files:
        extra = extra[:args.n_extra]
    n_calib, n_extra = int(len(calib)), int(len(extra))
    seq = int(calib.shape[1])
    all_ids = np.concatenate([calib, extra], axis=0).astype(np.int64)
    n_total = int(len(all_ids))
    print(f"teacher pass: {n_calib} calib + {n_extra} extra windows "
          f"(seq {seq}, {n_calib * seq} calib tokens), top-{args.top_k}, "
          f"device {device}", flush=True)

    # Resolve layer range
    if ":" in args.layers and "," not in args.layers:
        a, b = args.layers.split(":")
        layer_ids = list(range(int(a) if a else 0, int(b) if b else 40))
    else:
        layer_ids = [int(x) for x in args.layers.split(",") if x.strip()]
    start_layer = layer_ids[0]
    if start_layer != 0:
        raise SystemExit("start layer > 0 resume not implemented in this pass")

    all_ids_gpu = torch.from_numpy(all_ids).to(device=device, dtype=torch.long)
    attention_mask, conv_mask, pe = build_masks(tcfg, device, seq)
    print(f"mask {tuple(attention_mask.shape)} {attention_mask.dtype}; "
          f"conv_mask={'None' if conv_mask is None else tuple(conv_mask.shape)}; "
          f"pe {[tuple(p.shape) for p in pe]}", flush=True)

    # Embedding lookup -> repeat across hc streams
    t0 = time.time()
    emb_w = reader.dequant("model.language_model.embed_tokens.weight",
                           torch.bfloat16).to(device)
    hidden = F.embedding(all_ids_gpu, emb_w).repeat(1, 1, int(tcfg.hc_count))
    del emb_w
    gc.collect()
    torch.cuda.empty_cache()
    print(f"embeddings initialized in {time.time() - t0:.1f}s: hidden "
          f"{tuple(hidden.shape)} {hidden.dtype} "
          f"({hidden.numel() * hidden.element_size() / 1e9:.2f} GB GPU)", flush=True)

    boundary_dir = Path(args.boundary_dir) if args.boundary_dir else None
    if boundary_dir is not None:
        boundary_dir.mkdir(parents=True, exist_ok=True)
        # remove stale boundary files from an earlier run
        for old in boundary_dir.glob("layer_*_in.bin"):
            old.unlink()

    def save_boundary(il, tensor):
        if boundary_dir is None:
            return
        path = boundary_dir / f"layer_{il:02d}_in.bin"
        arr = np.memmap(path, dtype=np.uint16, mode="w+",
                        shape=(n_calib, seq, int(tcfg.hc_count * tcfg.hidden_size)))
        # tensor is bf16 on device; view as uint16 for exact copy
        t = tensor[:n_calib].view(torch.uint16).cpu().numpy()
        arr[:] = t
        arr.flush()
        del arr

    ple_loader = None
    if any(i + 1 in getattr(tcfg, "ple_layer_ids", []) for i in layer_ids):
        ple_loader = PLELoader(args.ple_gguf)

    layer_times = {}
    for pos, il in enumerate(layer_ids):
        tl = time.time()
        print(f"[layer {il:02d}] loading...", flush=True)
        save_boundary(il, hidden)
        layer = load_layer(il, tcfg, reader, weight_map, device, ple_loader,
                           all_ids_gpu=all_ids_gpu)
        cap = LayerCapture(layer, tcfg, device) if not args.no_stats else None
        t_fwd = time.time()
        for i in range(n_total):
            if cap is not None:
                cap.capture = i < n_calib
            x = hidden[i:i + 1]
            ids_w = all_ids_gpu[i:i + 1]
            out = layer(
                x,
                position_embeddings=pe,
                attention_mask=attention_mask,
                conv_mask=conv_mask,
                past_key_values=None,
                ple_input_ids=ids_w,
            )
            hidden[i:i + 1].copy_(out)
            del out
            if (i + 1) % 64 == 0 or i + 1 == n_total:
                torch.cuda.synchronize()
                print(f"  L{il:02d} window {i + 1}/{n_total} "
                      f"({(time.time() - t_fwd) / (i + 1):.3f}s/w)", flush=True)
        torch.cuda.synchronize()
        if cap is not None:
            st = cap.to_cpu_stats(il, n_calib * seq)
            cap.remove()
            torch.save(st, stats_dir / f"layer_{il:02d}.pt")
            nz = int((st["router_counts"] > 0).sum())
            print(f"  L{il:02d} stats: routers {nz}/{cap.E} active; "
                  f"linear hooks {len(st['linear_in_sum2'])}; "
                  f"conv hooks {len(st['conv_in_sum2'])}", flush=True)
        del layer, cap
        gc.collect()
        torch.cuda.empty_cache()
        layer_times[str(il)] = time.time() - tl
        print(f"[layer {il:02d}] done in {layer_times[str(il)]:.1f}s", flush=True)
        if args.sleep:
            time.sleep(args.sleep)

    # Save boundary after the last processed layer
    if layer_ids:
        save_boundary(layer_ids[-1] + 1, hidden)

    # Final hyper-connection mixer -> [N, S, hidden]
    mixer = Qwen4ExpTextGatedResidual(tcfg, use_combine=False)
    mx_prefix = "model.language_model.hyper_connection_mixer."
    mx_state = {}
    for k in ("hc_norm.weight", "input_mix_weight_down.weight",
              "input_mix_weight_up.weight"):
        mx_state[k] = reader.dequant(mx_prefix + k, torch.bfloat16)
    m, u = mixer.load_state_dict(mx_state, strict=False, assign=True)
    if m or u:
        raise RuntimeError(f"mixer load mismatch m={m} u={u}")
    mixer = mixer.to(device=device)
    mixer.eval()
    for p in mixer.parameters():
        p.requires_grad_(False)
    final_h = torch.empty(n_total, seq, int(tcfg.hidden_size),
                          dtype=torch.bfloat16, device=device)
    tm = time.time()
    for i in range(n_total):
        final_h[i:i + 1] = mixer(hidden[i:i + 1])
    torch.cuda.synchronize()
    print(f"mixer done in {time.time() - tm:.1f}s: final {tuple(final_h.shape)}",
          flush=True)
    if args.save_final:
        torch.save(final_h[:n_calib].cpu(), out_dir / "final_hidden_calib.pt")
        if n_extra:
            torch.save(final_h[n_calib:].cpu(), out_dir / "final_hidden_extra.pt")
        print(f"saved final hidden: calib {n_calib} + extra {n_extra} windows "
              f"to {out_dir}", flush=True)
    if args.boundary_dir:
        # save token ids for boundary directory
        np.save(boundary_dir / "calib_ids.npy", calib.astype(np.int32))
        np.save(boundary_dir / "extra_ids.npy", extra.astype(np.int32))
    meta = {
        "model_dir": str(model_dir), "ple_gguf": args.ple_gguf,
        "top_k": args.top_k, "seq": seq, "n_calib": n_calib,
        "n_extra": n_extra, "layers": layer_ids,
        "layer_times_s": layer_times,
        "layer_total_s": sum(layer_times.values()),
    }
    (out_dir / "teacher_pass_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"teacher pass complete: {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
