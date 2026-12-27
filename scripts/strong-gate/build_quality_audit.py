#!/usr/bin/env python3
"""Build quality failure/cap audit from raw strong-gate results.

Sequential regrade fixes an eval-harness bug: math-verify 0.9.0 parse() refuses
to run in worker threads, so the concurrent qwen4-hard-eval runs silently fell
back to exact string equality for symbolic answers.  This script re-grades on
the main thread with the frozen grader, then records manually audited salvage
answers (correct final answer present in text but missed by the extractor) and
cap classifications.
"""
from __future__ import annotations
import json, math, re, sys, subprocess, tempfile
from pathlib import Path
from collections import Counter, defaultdict
from math_verify import parse, verify

SG = Path('/home/penis/Desktop/work/facet-finish/strong-gate')
EVAL = Path('/home/penis/Desktop/qwen4-35b/facet-repo/eval')
sys.path.insert(0, str(EVAL / 'graders'))
import grade_math  # noqa: E402

ARMS = ['small', 'quality']

def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]

def text_for(r):
    con = (r.get('content') or '').strip()
    rea = (r.get('reasoning') or '')
    return con if con.strip() else (rea if r.get('finish_reason') != 'length' else '')

def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)

ITEM_PATHS = {
    'aime30-32k-xhigh.jsonl': EVAL / 'qwen4-hard-v1/reasoning.jsonl',
    'reasoning100-64k-xhigh.jsonl': EVAL / 'qwen4-hard-v1/reasoning.jsonl',
    'math500-100-32k-xhigh.jsonl': SG / 'items/math500-100.jsonl',
    'gpqa-diamond-32k-xhigh.jsonl': SG / 'items/gpqa-diamond.jsonl',
}

# Items whose final text contains the correct answer but frozen extraction/math_verify misses it.
SALVAGE = {
    'math500-100-32k-xhigh.jsonl': {
        'math500:test/algebra/109.json': 'no \\boxed; prose states b=0 and point (4,0); extractor took trailing sentence',
        'math500:test/intermediate_algebra/860.json': 'prose concludes ellipse; extractor took trailing parenthetical',
        'math500:test/prealgebra/1233.json': 'prose states area decreases 10%; extractor took trailing check sentence',
        'math500:test/prealgebra/1784.json': 'final bold 326.5; markdown broke parser',
        'math500:test/prealgebra/1973.json': 'prose states 4 inches per second; extractor took trailing check sentence',
        'math500:test/precalculus/452.json': 'final (E); trailing ** broke parser',
        'math500:test/precalculus/695.json': 'boxed "y<=0, i.e. y in (-infty,0]"; math_verify cannot simplify the compound statement',
    },
    'reasoning100-64k-xhigh.jsonl': {
        'reasoning:hmmt2024:9': 'boxed set {0, i sqrt6, -i sqrt6}; math_verify cannot match set expression',
        'reasoning:hmmt2024:27': 'prose concludes perimeter 8 sqrt11; extractor took an earlier equation',
        'reasoning:hmmt2025:24': 'boxed 2r^2 earlier, final prose concludes 2r^2=20; gold 20',
        'reasoning:hmmt2025:18': 'boxed intermediate P=1/101, final section answers E=2025/101; gold 2025/101',
        'reasoning:hmmt2025:9': 'boxed intermediate c_{p-2} identity, final section answers r=1037; gold 1037',
    },
}

# Manual cap classification. Default from repetition heuristic, with explicit overrides.
CAP_CLASS = {
    # GPQA
    ('gpqa-diamond-32k-xhigh.jsonl', 'gpqa_diamond:147'): 'LOOP',
    ('gpqa-diamond-32k-xhigh.jsonl', 'gpqa_diamond:79'): 'MEANDER',
    ('gpqa-diamond-32k-xhigh.jsonl', 'gpqa_diamond:78'): 'ANSWER_IN_REASONING_CONTENT_CAP',
    # reasoning100
    ('reasoning100-64k-xhigh.jsonl', 'reasoning:hmmt2025:14'): 'MEANDER',
    # coding
    ('coding25-32k-high.jsonl', 'coding:cf:1604_E._Extreme_Extension'): 'LOOP',
}

def cap_class(fn, r, m):
    key = (fn, r['id'])
    if key in CAP_CLASS:
        return CAP_CLASS[key]
    if m['rep8'] > 0.25 or m['unique_line'] < 0.35 or m['top_line'] > 0.25:
        return 'LOOP'
    if m['rep8'] > 0.12 or m['unique_line'] < 0.65:
        return 'MEANDER'
    return 'COHERENT'

def text_metrics(t):
    t = t or ''
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    c = Counter(lines)
    top_line = (c.most_common(1)[0][1] / len(lines)) if lines else 0
    unique_line = (len(c) / len(lines)) if lines else 1.0
    words = re.findall(r'\S+', t)
    ng = [tuple(words[i:i+8]) for i in range(max(0, len(words) - 7))]
    rep8 = (1 - len(set(ng)) / len(ng)) if ng else 0
    return {'chars': len(t), 'lines': len(lines), 'unique_line': round(unique_line, 3),
            'top_line': round(top_line, 3), 'rep8': round(rep8, 3)}

def main():
    outdir = SG / 'results/quality-audit'
    outdir.mkdir(parents=True, exist_ok=True)
    summary = {'regraded': {}, 'paired': {}, 'quality': {}}
    regraded = {}
    for fn, ipath in ITEM_PATHS.items():
        items = {r['id']: r for r in load(ipath)}
        summary['regraded'][fn] = {}
        for arm in ARMS:
            rows = load(SG / f'results/{arm}/{fn}')
            d = {}
            old = new = caps = 0
            for r in rows:
                it = items[r['id']]
                g = grade_math.grade(it, text_for(r))
                ok = bool(g['correct'])
                old += bool(r['grade']['correct'])
                new += ok
                caps += r.get('finish_reason') == 'length'
                d[r['id']] = {'correct': ok, 'cap': r.get('finish_reason') == 'length',
                              'stored_correct': bool(r['grade']['correct'])}
            regraded[(fn, arm)] = d
            summary['regraded'][fn][arm] = {'n': len(rows), 'stored': old, 'regraded': new,
                                             'caps': caps, 'diff': new - old}
        for a, b in [('quality', 'small')]:
            da, db = regraded[(fn, a)], regraded[(fn, b)]
            ids = set(da) & set(db)
            n01 = sum(da[i]['correct'] and not db[i]['correct'] for i in ids)
            n10 = sum(not da[i]['correct'] and db[i]['correct'] for i in ids)
            summary['paired'][f'{fn}: {a} vs {b}'] = {
                'a_only': n01, 'b_only': n10,
                'diff_pt': round((n01 - n10) / len(ids) * 100, 1),
                'p': round(binom_two_sided(n01, n01 + n10), 4)}
    # quality audit records
    records = []
    qsum = {}
    for fn in ['aime30-32k-xhigh.jsonl', 'math500-100-32k-xhigh.jsonl',
               'gpqa-diamond-32k-xhigh.jsonl', 'reasoning100-64k-xhigh.jsonl']:
        for r in load(SG / f'results/quality/{fn}'):
            rec = {k: r.get(k) for k in ['id', 'source', 'finish_reason']}
            rec['task'] = fn
            rec['tokens'] = (r.get('usage') or {}).get('completion_tokens')
            rec['stored_correct'] = bool(r['grade']['correct'])
            rec['regraded_correct'] = regraded[(fn, 'quality')][r['id']]['correct']
            rec['gold'] = r['grade'].get('gold')
            rec['pred'] = r['grade'].get('prediction')
            cap = r.get('finish_reason') == 'length'
            if cap:
                m = text_metrics(r.get('reasoning') or r.get('content') or '')
                rec['status'] = 'CAP'
                rec['cap_class'] = cap_class(fn, r, m)
                rec['metrics'] = m
                rec['tail'] = (r.get('reasoning') or r.get('content') or '')[-300:].replace('\n', ' ')
            elif rec['regraded_correct']:
                continue
            elif r['id'] in SALVAGE.get(fn, {}):
                rec['status'] = 'SALVAGE'
                rec['note'] = SALVAGE[fn][r['id']]
                rec['tail'] = ((r.get('content') or '') or (r.get('reasoning') or ''))[-300:].replace('\n', ' ')
            else:
                rec['status'] = 'WRONG'
                rec['tail'] = ((r.get('content') or '') or (r.get('reasoning') or ''))[-300:].replace('\n', ' ')
            records.append(rec)
        qrecs = [x for x in records if x['task'] == fn]
        qsum[fn] = {
            'n': len(load(SG / f'results/quality/{fn}')),
            'stored_correct': sum(x['stored_correct'] for x in qrecs) if False else None,
        }
    # summaries by task
    for fn in ['aime30-32k-xhigh.jsonl', 'math500-100-32k-xhigh.jsonl',
               'gpqa-diamond-32k-xhigh.jsonl', 'reasoning100-64k-xhigh.jsonl']:
        rows = load(SG / f'results/quality/{fn}')
        stored = sum(bool(r['grade']['correct']) for r in rows)
        reg = sum(regraded[(fn, 'quality')][r['id']]['correct'] for r in rows)
        salvage = sum(1 for r in rows if r['finish_reason'] != 'length'
                      and not regraded[(fn, 'quality')][r['id']]['correct']
                      and r['id'] in SALVAGE.get(fn, {}))
        caps = sum(r['finish_reason'] == 'length' for r in rows)
        qsum[fn] = {'n': len(rows), 'stored_correct': stored, 'regraded_correct': reg,
                    'salvage': salvage, 'effective_correct': reg + salvage, 'caps': caps,
                    'wrong_noncap': len(rows) - reg - caps - salvage}
    summary['quality'] = qsum
    (outdir / 'regraded-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (outdir / 'quality-failure-audit-v2.jsonl').write_text(
        '\n'.join(json.dumps(x, ensure_ascii=False) for x in records) + '\n')
    print(json.dumps(summary, indent=2))
    print('audit records', len(records), '->', outdir)

if __name__ == '__main__':
    main()
