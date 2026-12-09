# Scripts

Helper scripts used to build and evaluate the Facet packages.

## Prerequisites

```bash
pip install -r ../requirements.txt
```

`gguf` comes from PyPI. If you already have a llama.cpp checkout, the scripts
also accept it explicitly:

```bash
export GGUF_PY=/path/to/llama.cpp/gguf-py
```

Without either, the GGUF scripts exit with a short message. The old local
`scion-llama.cpp-qwen4/gguf-py` layout is still tried as a fallback, but it is
not part of this repository.

## GGUF tools

- `set_layer_k.py` — copy a Qwen4 GGUF and bake a per-layer (or uniform)
  `expert_used_count` array. The release bodies use `--k 12:41`.
- `add_ple_small.py` — splice the six small PLE tensors from a donor.
- `extract_ple_shard.py` — extract the full Qwen4 PLE table as a standalone
  shard.
- `fuse_mtp_head.py` / `splice_mtp_fused.py` — attach the official MTP head.
- `splice_tensor.py` — replace selected tensors with re-quantized donors.
- `add_loop_k.py` — add the optional `loop.k` per-pass tensor.

## Evaluation

- `qwen4-hard-eval.py` — run the frozen reasoning/coding/tools family against
  an OpenAI-compatible server.
- `vision150_eval.py` — run the frozen DocVQA/ChartQA/MMMU set against a
  `llama-server` with `--mmproj`; writes per-item JSONL and a summary.
- `spec_bench.sh` — fixed-prompt MTP A/B. The local defaults point at the
  development tree; on a clean checkout set the paths explicitly:

```bash
BIN=/path/to/llama-server \
TABLE=/path/to/ple-table.gguf \
bash scripts/spec_bench.sh /path/to/body.gguf quality-a4b 2 512
```
