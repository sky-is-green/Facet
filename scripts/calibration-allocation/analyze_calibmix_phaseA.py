#!/usr/bin/env python3
"""Summarize calibration phase-A outputs and compare with released quality baseline."""
from __future__ import annotations
import json, re, sys
from pathlib import Path
from collections import Counter

ROOT = Path('/home/penis/Desktop/work/facet-finish')
CAL = ROOT / 'calibration'
SG = ROOT / 'strong-gate'
sys.path.insert(0, '/home/penis/Desktop/qwen4-35b/facet-repo/eval/graders')
import grade_math  # noqa: E402  (sequential main thread only)

BASELINE = {
    'ppl': {
        'wikitext2-test': (7.4728, 0.08832),
        'c4-val': (12.7687, 0.33150),
        'gsm8k-train': (1.6153, 0.02157),
        'code-eval': (1.6229, 0.01939),
    },
    'aime30_stored_correct': 21,
    'aime30_caps': 6,
    'aime30_effective_correct': 23,
    'ifeval_strict': (446, 541),
    'ifeval_loose': (465, 541),
}

def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]

def text_for(r):
    con = (r.get('content') or '').strip()
    rea = r.get('reasoning') or ''
    return con if con.strip() else (rea if r.get('finish_reason') != 'length' else '')

def ppl_summary():
    out = {}
    rx = re.compile(r'Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)')
    for name in BASELINE['ppl']:
        p = CAL / 'results' / f'ppl-{name}.log'
        m = rx.search(p.read_text(errors='ignore')) if p.exists() else None
        if m:
            val, se = float(m.group(1)), float(m.group(2))
            bv, bse = BASELINE['ppl'][name]
            out[name] = {'ppl': val, 'se': se, 'baseline': bv, 'baseline_se': bse,
                         'delta': round(val - bv, 4), 'present': True}
        else:
            out[name] = {'present': False}
    return out

def aime_summary():
    p = CAL / 'results' / 'aime30-full-32k-xhigh.jsonl'
    if not p.exists():
        return {'present': False}
    items = {x['id']: x for x in load(SG / 'items/overthinking/aime30-full.jsonl')}
    rows = load(p)
    errs = [r for r in rows if 'error' in r]
    caps = 0; correct = 0; wrong = []; details = []
    for r in rows:
        if 'error' in r:
            continue
        cap = r.get('finish_reason') == 'length'
        caps += int(cap)
        g = grade_math.grade(items[r['id']], text_for(r))
        ok = bool(g['correct'])
        correct += int(ok)
        rec = {'id': r['id'], 'correct': ok, 'cap': cap,
               'stored_grade': (r.get('grade') or {}).get('correct'),
               'finish_reason': r.get('finish_reason'),
               'completion_tokens': (r.get('usage') or {}).get('completion_tokens'),
               'pred': g.get('prediction'), 'gold': g.get('gold')}
        details.append(rec)
        if not ok and not cap:
            wrong.append(rec)
    return {'present': True, 'n': len(rows), 'errors': len(errs), 'correct': correct,
            'caps': caps, 'wrong_noncap': len(wrong),
            'baseline_stored_correct': BASELINE['aime30_stored_correct'],
            'baseline_caps': BASELINE['aime30_caps'],
            'baseline_effective_correct': BASELINE['aime30_effective_correct'],
            'wrong_items': wrong, 'details': details}

def ifeval_summary():
    p = CAL / 'results' / 'ifeval-full-1024.jsonl'
    if not p.exists():
        return {'present': False}
    rows = load(p)
    errs = [r for r in rows if 'error' in r]
    ok = [r for r in rows if 'error' not in r]
    strict = sum(int(bool(r['grade']['prompt_level_strict_acc'])) for r in ok)
    loose = sum(int(bool(r['grade']['prompt_level_loose_acc'])) for r in ok)
    caps = sum(int(r.get('finish_reason') == 'length') for r in ok)
    return {'present': True, 'n': len(rows), 'errors': len(errs), 'graded': len(ok),
            'strict': strict, 'loose': loose,
            'strict_pct': round(100 * strict / len(ok), 2) if ok else None,
            'loose_pct': round(100 * loose / len(ok), 2) if ok else None,
            'caps': caps,
            'baseline_strict': BASELINE['ifeval_strict'][0],
            'baseline_loose': BASELINE['ifeval_loose'][0]}

def main():
    summary = {'ppl': ppl_summary(), 'aime30': aime_summary(), 'ifeval': ifeval_summary()}
    out = CAL / 'results' / 'phaseA-summary.json'
    out.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: (v if k != 'aime30' or not v.get('present') else
                          {kk: vv for kk, vv in v.items() if kk != 'details'})
                      for k, v in summary.items()}, indent=2))

if __name__ == '__main__':
    main()
