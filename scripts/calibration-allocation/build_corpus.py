#!/usr/bin/env python3
"""Build a mixed self-trace / general / code calibration corpus for imatrix.
Evaluation sets are excluded; WikiText-2 train is used only for general prose."""
import json, random, re
from pathlib import Path
from transformers import AutoTokenizer
random.seed(26012)
TOK=AutoTokenizer.from_pretrained('/home/penis/Desktop/work/bench-2026-12/tokenizer-qwen4')
def ntok(s): return len(TOK(s, add_special_tokens=False).input_ids)
traces=[]
for fn in ['calibration/self_traces.jsonl','calibration/self_traces2.jsonl']:
    if Path(fn).exists(): traces += [json.loads(l) for l in open(fn) if l.strip()]
units_self=[]
cat_toks={}
for r in traces:
    if 'error' in r: continue
    txt=(r.get('prompt','')+'\n\n'+(r.get('reasoning') or '')+'\n\n'+(r.get('content') or '')).strip()
    n=ntok(txt); units_self.append((r['id'],r['category'],txt,n)); cat_toks[r['category']]=cat_toks.get(r['category'],0)+n
print('self traces',len(units_self),'tokens',sum(x[3] for x in units_self),cat_toks)
wiki=Path('eval/corpus/wikitext2-train.txt').read_text(errors='ignore')
# use a later section to avoid duplicating the old WikiText imatrix prefix
wiki=wiki[len(wiki)//2:]
paras=[p.strip() for p in re.split(r'\n\s*\n', wiki) if len(p.strip())>200]
units_wiki=[]
for i,p in enumerate(paras):
    n=ntok(p)
    if 60<=n<=700: units_wiki.append((f'wiki:{i}','general',p,n))
print('wiki units',len(units_wiki),'tokens',sum(x[3] for x in units_wiki))
code=Path('calibration/code_text.txt').read_text(errors='ignore')
# split with overlap by chunks of ~1600 chars at line boundaries
lines=code.splitlines(keepends=True); chunks=[]; cur=[]
for ln in lines:
    cur.append(ln)
    if sum(len(x) for x in cur)>=1400:
        chunks.append(''.join(cur)); cur=[]
if cur: chunks.append(''.join(cur))
units_code=[(f'code:{i}','code',c.strip(),ntok(c)) for i,c in enumerate(chunks) if ntok(c)>60]
print('code units',len(units_code),'tokens',sum(x[3] for x in units_code))

TARGET=160000
SELF_TARGET=int(TARGET*0.60)
self_all=units_self[:]
random.shuffle(self_all)
chosen=[]; total=0
for u in self_all:
    if total+u[3] <= SELF_TARGET or total < int(TARGET*0.35):
        chosen.append(u); total+=u[3]
    if total>=SELF_TARGET: break
print('chosen self',len(chosen),'tokens',total)
remaining=TARGET-total
# remaining split wiki 60%, code 40% (but cap available)
wiki_target=int(remaining*0.60)
wc=[]; wt=0
for u in random.sample(units_wiki,len(units_wiki)):
    if wt+u[3] <= wiki_target: wc.append(u); wt+=u[3]
cc=[]; ct=0
for u in random.sample(units_code,len(units_code)):
    if ct+u[3] <= remaining-wt: cc.append(u); ct+=u[3]
chosen += wc + cc
random.shuffle(chosen)
text='\n\n'.join(u[2] for u in chosen)+'\n'
Path('calibration/corpus-mixed.txt').write_text(text)
from collections import Counter
cnt=Counter()
for _,cat,_,_ in chosen: cnt[cat]+=1
# token stats by category
tc=Counter()
for _,cat,_,n in chosen: tc[cat]+=n
manifest={'source_items':len(chosen),'estimated_tokens':sum(x[3] for x in chosen),'by_category':dict(tc),'by_source':dict(cnt),
          'self_trace_total_available':sum(x[3] for x in units_self),'self_trace_used':total,'wiki_used':wt,'code_used':ct}
Path('calibration/corpus-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2))
