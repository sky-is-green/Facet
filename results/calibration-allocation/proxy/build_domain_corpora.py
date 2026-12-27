#!/usr/bin/env python3
"""Build calibration-only domain corpora for stability check of group energy."""
from __future__ import annotations
import json
from pathlib import Path
from collections import defaultdict
from transformers import AutoTokenizer
ROOT=Path('/home/penis/Desktop/work/facet-finish')
CAL=ROOT/'calibration'
OUT=CAL/'proxy'
tok=AutoTokenizer.from_pretrained('/home/penis/Desktop/work/bench-2026-12/tokenizer-qwen4')
rows=[]
for fn in ['self_traces.jsonl','self_traces2.jsonl']:
    for l in open(CAL/fn):
        if l.strip(): rows.append(json.loads(l))
by=defaultdict(list)
for r in rows:
    if 'error' in r: continue
    txt=(r.get('prompt','')+'\n\n'+(r.get('reasoning') or '')+'\n\n'+(r.get('content') or '')).strip()
    by[r['category']].append(txt)
for k,v in by.items(): print(k,len(v),'items',sum(len(tok(x,add_special_tokens=False).input_ids) for x in v),'tokens')
reason=[]
for cat in ['math','logic','general']:
    reason += by.get(cat,[])
reason_text='\n\n'.join(reason)+'\n'
(OUT/'corpus-reasoning.txt').write_text(reason_text)
nt_r=len(tok(reason_text,add_special_tokens=False).input_ids)
code_text=(CAL/'code_text.txt').read_text(errors='ignore')
codeinst=[]
for cat in ['code','instruction']:
    codeinst += by.get(cat,[])
ci_text=code_text+'\n\n'+'\n\n'.join(codeinst)+'\n'
(OUT/'corpus-codeinst.txt').write_text(ci_text)
nt_c=len(tok(ci_text,add_special_tokens=False).input_ids)
print('reasoning tokens',nt_r,'chunks',nt_r//512)
print('codeinst tokens',nt_c,'chunks',nt_c//512)
