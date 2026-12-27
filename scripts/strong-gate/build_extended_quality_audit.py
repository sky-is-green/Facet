#!/usr/bin/env python3
import json
from pathlib import Path
from collections import Counter

SG = Path('/home/penis/Desktop/work/facet-finish/strong-gate')
OUT = SG / 'results/quality-audit'
def load(p): return [json.loads(l) for l in open(p) if l.strip()]
def dump(p, rows): p.write_text('\n'.join(json.dumps(x, ensure_ascii=False) for x in rows) + '\n')

# coding
cod = []
cod_diag = {x['id']: x for x in load(OUT / 'coding25-language-aware.jsonl')}
for r in load(SG / 'results/quality/coding25-32k-high.jsonl'):
    d = cod_diag[r['id']]
    if d['diagnostic_correct'] and r['finish_reason'] != 'length':
        continue
    if r['finish_reason'] == 'length':
        status = 'CAP'
        cat = 'CODING_CAP_32K'
    elif d['diagnostic_correct'] and not r['grade']['correct']:
        status = 'SALVAGE'
        cat = 'CODING_HARNESS_LANGUAGE_OR_REGEX'
    else:
        status = 'WRONG'
        cat = 'CODING_WRONG_CODE'
    cod.append({'task': 'coding25', 'id': r['id'], 'status': status,
                'stored_correct': bool(r['grade']['correct']),
                'diagnostic_correct': d['diagnostic_correct'],
                'category': cat, 'attempts': d['attempts'],
                'frozen_grade': r['grade']})
print('coding failure/cap records', len(cod), Counter(x['category'] for x in cod))
dump(OUT / 'coding-quality-failures.jsonl', cod)

# tools already extracted
tools = load(OUT / 'tools-quality-failures.jsonl')
print('tools records', len(tools), Counter(x['category'] for x in tools))
for x in tools:
    if isinstance(x.get('errors'), list): x['errors'] = x['errors']
dump(OUT / 'tools-quality-failures.jsonl', tools)

# ifeval
ifr = json.load(open(OUT / 'ifeval-quality-items.json'))
ife = []
for x in ifr:
    if x['strict']:
        continue
    if x['tokens'] >= 1000:
        cat = 'IFEVAL_CAP_1024'
    elif not x['loose']:
        cat = 'IFEVAL_LOOSE_FAIL'
    else:
        cat = 'IFEVAL_STRICT_FORMAT_ONLY'
    ife.append({'task': 'ifeval', 'id': f"ifeval:{x['doc_id']}", 'status': 'CAP' if cat == 'IFEVAL_CAP_1024' else 'WRONG',
                'category': cat, 'tokens': x['tokens'], 'chars': x['chars'],
                'strict': x['strict'], 'loose': x['loose'],
                'instruction_id_list': x['instruction_id_list'],
                'tail': x['response_tail']})
print('ifeval failure records', len(ife), Counter(x['category'] for x in ife))
dump(OUT / 'ifeval-quality-failures.jsonl', ife)

# vision (baseline, before cap rerun)
vit = {x['id']: x for x in load('/home/penis/Desktop/qwen4-35b/facet-repo/eval/vision150/items.jsonl')}
vis = []
for r in load(SG / 'results/quality/vision150-f16.jsonl'):
    if r['grade']['correct']:
        continue
    it = vit[r['id']]
    if r['finish_reason'] == 'length':
        status, cat = 'CAP', 'VISION_MMMU_CAP_1024'
    else:
        status = 'WRONG'
        if r['subset'] == 'chartqa':
            cat = 'VISION_CHARTQA_MISREAD_OR_AMBIG'
        else:
            cat = 'VISION_MMMU_WRONG_OPTION'
    vis.append({'task': 'vision150', 'id': r['id'], 'subset': r['subset'], 'status': status,
                'category': cat, 'finish_reason': r['finish_reason'],
                'tokens': (r.get('usage') or {}).get('completion_tokens'),
                'gold': str(it.get('answer') or it.get('answers'))[:120],
                'model_answer': (r.get('answer') or '')[:200],
                'grade': r['grade']})
print('vision failure/cap records', len(vis), Counter(x['category'] for x in vis))
dump(OUT / 'vision-quality-failures.jsonl', vis)
