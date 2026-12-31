#!/usr/bin/env python3
"""Diagnostic language-aware audit of quality coding25 (not the frozen grader).

The frozen run_code.py only accepts Python fences and its regex is confused by
prose between fences / info strings like ```cpp. This audit evaluates all
fenced solutions the model actually emitted (Python or C++), reusing the frozen
30 tests per item; it records which language passed. Raw frozen scores are
left untouched.
"""
from __future__ import annotations
import json, re, subprocess, sys, tempfile
from pathlib import Path
from collections import Counter

SG = Path('/home/penis/Desktop/work/facet-finish/strong-gate')
D3 = Path('/home/penis/Desktop/work/facet-capability/strata-small-d1')
items = {r['id']: r for r in (json.loads(l) for l in open(SG / 'items/coding-25.jsonl'))}
rows = [json.loads(l) for l in open(D3 / 'results/raw/coding25-32k-high.jsonl')]
FENCE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.S)

def norm(s: str) -> str:
    return "\n".join(line.rstrip() for line in s.replace("\r\n", "\n").split("\n")).strip()

def run_py(code, tests, limit):
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / 'main.py'; src.write_text(code)
        for i, t in enumerate(tests):
            try:
                p = subprocess.run([sys.executable, '-I', str(src)], input=t['input'].encode(),
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=limit)
            except subprocess.TimeoutExpired:
                return False, i, 'timeout'
            if p.returncode != 0:
                return False, i, f'rc={p.returncode} err={p.stderr.decode()[:120]!r}'
            if norm(p.stdout.decode()) != norm(t['output']):
                return False, i, f'got={p.stdout.decode()[:100]!r}'
    return True, None, 'ok'

def run_cpp(code, tests, limit):
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / 'main.cpp'; exe = Path(td) / 'main'; src.write_text(code)
        cp = subprocess.run(['g++', '-O2', '-std=c++17', str(src), '-o', str(exe)],
                            capture_output=True, text=True)
        if cp.returncode:
            return False, None, 'compile: ' + cp.stderr[:120]
        for i, t in enumerate(tests):
            try:
                p = subprocess.run([str(exe)], input=t['input'].encode(), stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, timeout=limit)
            except subprocess.TimeoutExpired:
                return False, i, 'timeout'
            if p.returncode != 0:
                return False, i, f'rc={p.returncode}'
            if norm(p.stdout.decode()) != norm(t['output']):
                return False, i, f'got={p.stdout.decode()[:100]!r}'
    return True, None, 'ok'

out = []
for r in rows:
    it = items[r['id']]
    fences = [(lang.lower(), code) for lang, code in FENCE.findall(r.get('content') or '')]
    attempts = []
    # Prefer actual code fences; plain/unknown blocks are only tried as Python
    # when no Python/C++ fence exists, matching the frozen fallback.
    cand = [(l, c) for l, c in fences if l in ('python', 'py', 'cpp', 'c++')]
    if not cand:
        cand = [('python', r.get('content') or '')]
    for lang, code in cand[-4:]:
        if lang in ('python', 'py'):
            ok, idx, why = run_py(code, it['tests'], float(it.get('time_limit_s', 10)))
            attempts.append({'lang': 'python', 'passed': ok, 'first_fail': idx, 'why': why})
        elif lang in ('cpp', 'c++'):
            ok, idx, why = run_cpp(code, it['tests'], float(it.get('time_limit_s', 10)))
            attempts.append({'lang': 'cpp', 'passed': ok, 'first_fail': idx, 'why': why})
    any_ok = any(a['passed'] for a in attempts)
    out.append({'id': r['id'], 'finish_reason': r.get('finish_reason'),
                'stored_correct': bool(r['grade']['correct']),
                'frozen_failure': r['grade'].get('failure'),
                'fences': [l for l, _ in fences],
                'attempts': attempts, 'diagnostic_correct': any_ok})

(D3 / 'results/caps/coding25-language-aware.jsonl').write_text(
    '\n'.join(json.dumps(x, ensure_ascii=False) for x in out) + '\n')
print('stored correct', sum(x['stored_correct'] for x in out))
print('diagnostic correct', sum(x['diagnostic_correct'] for x in out))
print('caps', sum(x['finish_reason'] == 'length' for x in out))
for x in out:
    if x['diagnostic_correct'] != x['stored_correct'] or (not x['diagnostic_correct'] and x['finish_reason'] != 'length'):
        print(x['id'], x['finish_reason'], 'stored', x['stored_correct'], 'diag', x['diagnostic_correct'])
        for a in x['attempts']:
            print('   ', a)
