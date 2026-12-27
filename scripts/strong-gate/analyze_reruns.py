#!/usr/bin/env python3
"""Summarize cap continuation/re-run outputs (diagnostic)."""
from __future__ import annotations
import json, re, subprocess, sys, tempfile
from pathlib import Path
from math_verify import parse, verify

SG = Path('/home/penis/Desktop/work/facet-finish/strong-gate')
sys.path.insert(0, '/home/penis/Desktop/qwen4-35b/facet-repo/eval/graders')
import grade_math  # noqa: E402

def load(p): return [json.loads(l) for l in open(p) if l.strip()]

def text_for(r):
    con = (r.get('content') or '').strip()
    rea = r.get('reasoning') or ''
    return con if con.strip() else (rea if r.get('finish_reason') != 'length' else '')

def reason_items():
    d = {}
    for p in [Path('/home/penis/Desktop/qwen4-35b/facet-repo/eval/qwen4-hard-v1/reasoning.jsonl'), SG / 'items/math500-100.jsonl', SG / 'items/gpqa-diamond.jsonl']:
        for x in load(p): d[x['id']] = x
    return d

def summarize_reason(path, items, salvage=()):
    out = []
    if not Path(path).exists():
        return out
    for r in load(path):
        if 'error' in r:
            out.append({'id': r['id'], 'status': 'ERROR', 'error': r['error']}); continue
        if r.get('finish_reason') == 'length':
            out.append({'id': r['id'], 'status': 'STILL_CAP', 'extra_tokens': (r.get('usage') or {}).get('completion_tokens'),
                        'tail': (r.get('reasoning') or '')[-200:].replace('\n', ' ')})
            continue
        g = grade_math.grade(items[r['id']], text_for(r))
        if g['correct'] or r['id'] in salvage:
            out.append({'id': r['id'], 'status': 'SOLVED', 'correct': True, 'salvage': r['id'] in salvage,
                        'pred': g['prediction'], 'gold': g['gold'],
                        'extra_tokens': (r.get('usage') or {}).get('completion_tokens')})
        else:
            out.append({'id': r['id'], 'status': 'WRONG', 'correct': False,
                        'pred': g['prediction'], 'gold': g['gold'],
                        'extra_tokens': (r.get('usage') or {}).get('completion_tokens'),
                        'tail': ((r.get('content') or '') or (r.get('reasoning') or ''))[-240:].replace('\n', ' ')})
    return out

def evaluate_code(item, content):
    fences = [(l.lower(), c) for l, c in re.findall(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", content or '', re.S)]
    cand = [(l, c) for l, c in fences if l in ('python', 'py', 'cpp', 'c++')]
    if not cand:
        return False, 'no supported code fence'
    def norm(s): return '\n'.join(x.rstrip() for x in s.replace('\r\n', '\n').split('\n')).strip()
    for lang, code in cand[-2:]:
        if lang in ('python', 'py'):
            with tempfile.TemporaryDirectory() as td:
                src = Path(td)/'m.py'; src.write_text(code)
                ok = True
                for t in item['tests']:
                    try: p = subprocess.run([sys.executable, '-I', str(src)], input=t['input'].encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=float(item.get('time_limit_s', 10)))
                    except subprocess.TimeoutExpired: ok = False; break
                    if p.returncode != 0 or norm(p.stdout.decode()) != norm(t['output']): ok = False; break
                if ok: return True, 'python pass'
        else:
            with tempfile.TemporaryDirectory() as td:
                src = Path(td)/'m.cpp'; exe = Path(td)/'m'; src.write_text(code)
                cp = subprocess.run(['g++', '-O2', '-std=c++17', str(src), '-o', str(exe)], capture_output=True, text=True)
                if cp.returncode: continue
                ok = True
                for t in item['tests']:
                    try: p = subprocess.run([str(exe)], input=t['input'].encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=float(item.get('time_limit_s', 10)))
                    except subprocess.TimeoutExpired: ok = False; break
                    if p.returncode != 0 or norm(p.stdout.decode()) != norm(t['output']): ok = False; break
                if ok: return True, 'cpp pass'
    return False, 'code tests failed: ' + ','.join(l for l, _ in fences)

def main():
    summary = {}
    items = reason_items()
    for tag, fn, salvage in [
        ('aime30-math100', 'cont-aime30-math100-64k-xhigh.jsonl', {'math500:test/geometry/880.json'}),
        ('gpqa', 'cont-gpqa-64k-xhigh.jsonl', set()),
        ('reasoning100', 'cont-reasoning100-96k-xhigh.jsonl', set()),
    ]:
        rows = summarize_reason(SG / 'results/quality-caps' / fn, items, salvage)
        summary[tag] = rows
        print('\n===', tag, 'n', len(rows), 'statuses', {k: sum(x['status'] == k for x in rows) for k in ['SOLVED', 'STILL_CAP', 'WRONG', 'ERROR']})
        for x in rows:
            print(' ', x['status'], x['id'], x.get('pred', '')[:50] if x['status'] != 'STILL_CAP' else '', x.get('extra_tokens', ''))
    # coding
    cpath = SG / 'results/quality-caps/cont-coding25-64k-high.jsonl'
    coding = []
    if cpath.exists():
        citems = {x['id']: x for x in load(SG / 'items/coding-25.jsonl')}
        for r in load(cpath):
            if 'error' in r:
                coding.append({'id': r['id'], 'status': 'ERROR', 'error': r['error']}); continue
            if r.get('finish_reason') == 'length' and not (r.get('content') or '').strip():
                coding.append({'id': r['id'], 'status': 'STILL_CAP', 'extra_tokens': (r.get('usage') or {}).get('completion_tokens')}); continue
            ok, why = evaluate_code(citems[r['id']], r.get('content') or '')
            coding.append({'id': r['id'], 'status': 'SOLVED' if ok else 'WRONG', 'detail': why,
                           'finish_reason': r.get('finish_reason'), 'extra_tokens': (r.get('usage') or {}).get('completion_tokens')})
    summary['coding25'] = coding
    print('\n=== coding25 n', len(coding), {k: sum(x['status'] == k for x in coding) for k in ['SOLVED', 'STILL_CAP', 'WRONG', 'ERROR']})
    for x in coding: print(' ', x['status'], x['id'][:60], x.get('detail', ''))
    # ifeval
    ipath = SG / 'results/quality-caps/ifeval-capped18-4096.jsonl'
    ife = []
    if ipath.exists():
        for r in load(ipath):
            if 'error' in r: ife.append({'id': r['id'], 'status': 'ERROR', 'error': r['error']}); continue
            ife.append({'id': r['id'], 'status': 'SOLVED_STRICT' if r['grade']['prompt_level_strict_acc'] else 'STILL_STRICT_FAIL',
                        'strict': r['grade']['prompt_level_strict_acc'], 'loose': r['grade']['prompt_level_loose_acc'],
                        'tokens': (r.get('usage') or {}).get('completion_tokens'),
                        'finish_reason': r.get('finish_reason')})
    summary['ifeval'] = ife
    print('\n=== ifeval n', len(ife), {k: sum(x['status'] == k for x in ife) for k in ['SOLVED_STRICT', 'STILL_STRICT_FAIL', 'ERROR']})
    for x in ife: print(' ', x['status'], x['id'], x.get('strict'), x.get('loose'), x.get('tokens'), x.get('finish_reason'))
    (SG / 'results/quality-caps/rerun-summary.json').write_text(json.dumps(summary, indent=2) + '\n')

if __name__ == '__main__':
    main()
