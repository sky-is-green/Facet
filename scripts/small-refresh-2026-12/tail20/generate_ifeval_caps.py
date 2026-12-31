#!/usr/bin/env python3
"""Build the strict-failure capped IFEval rerun list from lm-eval samples.

Uses the Strata tokenizer on the candidate trunk view. A response is treated as
capped when the decoded text accounts for the 1024-token generation budget
(>=1023 tokens after decode) and lm-eval marked prompt-level strict false.
"""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
sys.path.insert(0, "/home/penis/Desktop/work/strata/terminal/tools")
import strata_tokenizer as ST

ROOT = Path("/home/penis/Desktop/work/facet-capability")
W = ROOT / "strata-small"
GGUF = W / "prep/small-tail20-trunk40.gguf"
OUT = W / "results/ifeval-capped-strictfail-items.jsonl"

tok = ST.Tokenizer.from_gguf(str(GGUF))
samples = sorted(glob.glob(str(W / "results/raw/lm-eval-ifeval/facet/samples_ifeval_*.jsonl")))
if not samples:
    raise SystemExit("no lm-eval ifeval samples found")
rows = [json.loads(l) for l in open(samples[-1]) if l.strip()]
caps = []
all_caps = 0
for r in rows:
    resp = r["resps"][0][0]
    n = len(tok.encode(resp))
    if n >= 1023:
        all_caps += 1
        if not bool(r["prompt_level_strict_acc"]):
            doc_id = int(r["doc_id"])
            caps.append({
                "id": f"ifeval:{doc_id}",
                "doc_id": r["doc_id"],
                "doc": r["doc"],
                "messages": [{"role": "user", "content": r["doc"]["prompt"]}],
                "old_response": resp,
                "old_tokens": 1024,
                "old_strict": bool(r["prompt_level_strict_acc"]),
                "old_loose": bool(r["prompt_level_loose_acc"]),
            })
OUT.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in caps))
print(f"samples={len(rows)} capped_like={all_caps} strict_fail_caps={len(caps)} -> {OUT}")
