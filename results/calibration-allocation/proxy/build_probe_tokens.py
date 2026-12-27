#!/usr/bin/env python3
"""Build chat-formatted prompt token ids for proxy probe: calibration + 167 text failure items (excl. vision)."""
from __future__ import annotations
import json, random
from pathlib import Path
from transformers import AutoTokenizer

ROOT=Path('/home/penis/Desktop/work/facet-finish')
CAL=ROOT/'calibration'; SG=ROOT/'strong-gate'
OUT=CAL/'proxy/probe_tokens.jsonl'
tok=AutoTokenizer.from_pretrained('/home/penis/Desktop/work/bench-2026-12/tokenizer-qwen4')

def load(p): return [json.loads(l) for l in open(p) if l.strip()]

def templ(messages, enable_thinking=True, effort='high', tools=None):
    kw=dict(tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking)
    if enable_thinking:
        kw['reasoning_effort']=effort
    if tools:
        kw['tools']=tools
    enc=tok.apply_chat_template(messages, **kw)
    return list(enc['input_ids'])

rows=[]
# calibration: 126 synthetic prompts from our disjoint bank
ncal=0
for fn in ['prompts.jsonl','prompts2.jsonl']:
    for r in load(CAL/fn):
        ids=templ([{'role':'user','content':r['prompt']}], enable_thinking=True, effort='high')
        rows.append({'id':'cal:'+r['id'],'kind':'calib','category':r.get('category'),'tokens':ids})
        ncal+=1
print('calib',ncal)

# items: exclude vision (images not representable in text probe); 167 labeled items
labels=[r for r in load(CAL/'proxy/labels.jsonl') if r['domain']!='vision']
ifile={r['id']:r for r in load(SG/'items/quality-plus-fail/ifeval-fails.jsonl')}
tfile={r['id']:r for r in load(SG/'items/quality-plus-fail/tools-fails.jsonl')}
cfile={r['id']:r for r in load(SG/'items/quality-plus-fail/coding25-fails.jsonl')}
afile={r['id']:r for r in load(SG/'items/quality-plus-fail/aime-gpqa-fails.jsonl')}
n=0; skipped=[]
for r in labels:
    iid=r['id']; dom=r['domain']
    try:
        if dom=='ifeval':
            it=ifile[iid]
            msgs=it.get('messages') or [{'role':'user','content':it['doc']['prompt']}]
            ids=templ(msgs, enable_thinking=False)
        elif dom=='tools':
            it=tfile[iid]
            ids=templ([{'role':'user','content':it['prompt']}], enable_thinking=True, effort='high', tools=it.get('tools'))
        elif dom=='coding':
            it=cfile[iid]
            ids=templ([{'role':'user','content':it['prompt']}], enable_thinking=True, effort='high')
        elif dom=='aime_gpqa':
            it=afile[iid]
            ids=templ([{'role':'user','content':it['prompt']}], enable_thinking=True, effort='xhigh')
        else:
            skipped.append((iid,'domain')); continue
    except Exception as e:
        skipped.append((iid, f'{type(e).__name__}: {e}')); continue
    if len(ids)>16000:
        skipped.append((iid, f'len {len(ids)}')); continue
    rows.append({'id':iid,'kind':'item','domain':dom,'tokens':ids})
    n+=1
print('items',n,'skipped',len(skipped),skipped[:10])
OUT.write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+'\n')
from collections import Counter
lens=[len(r['tokens']) for r in rows if r['kind']=='item']
print('item token lens min/med/max/sum',min(lens),sorted(lens)[len(lens)//2],max(lens),sum(lens))
print('calib token sum',sum(len(r['tokens']) for r in rows if r['kind']=='calib'))
print('wrote',OUT)
