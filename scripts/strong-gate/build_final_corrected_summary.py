#!/usr/bin/env python3
"""Build the final cap-corrected, harness-audited cross-arm summary for all 3 arms.
Uses existing arm-corrected-summary base counts (regrade + salvage) and adds cap
continuation / rerun outcomes from results/{arm}-caps/ (or quality-caps/)."""
from __future__ import annotations
import glob, json, math, re, subprocess, sys, tempfile
from pathlib import Path
from collections import Counter
sys.path.insert(0, '/home/penis/Desktop/qwen4-35b/facet-repo/eval/graders')
import grade_math

ROOT = Path('/home/penis/Desktop/work/facet-finish')
SG = ROOT / 'strong-gate'; RES = SG / 'results'; OUT = RES / 'quality-audit'
FROZEN = Path('/home/penis/Desktop/qwen4-35b/facet-repo/eval')
ARMS = ['small', 'quality']

def load(p): return [json.loads(l) for l in open(p) if l.strip()] if Path(p).exists() else []
def load_json(p): return json.load(open(p))
def text_for(r):
    con = (r.get('content') or '').strip(); rea = r.get('reasoning') or ''
    return con if con.strip() else (rea if r.get('finish_reason') != 'length' else '')

def binom_two_sided(k, n):
    if n == 0: return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)

def evaluate_code(item, content):
    fences = [(l.lower(), c) for l, c in re.findall(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", content or '', re.S)]
    cand = [(l, c) for l, c in fences if l in ('python', 'py', 'cpp', 'c++')]
    if not cand:
        return False, 'no supported code fence'
    def norm(s): return '\n'.join(x.rstrip() for x in s.replace('\r\n', '\n').split('\n')).strip()
    for lang, code in cand[-2:]:
        if lang in ('python', 'py'):
            with tempfile.TemporaryDirectory() as td:
                src = Path(td) / 'm.py'; src.write_text(code); ok = True
                for t in item['tests']:
                    try:
                        p = subprocess.run([sys.executable, '-I', str(src)], input=t['input'].encode(),
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                           timeout=float(item.get('time_limit_s', 10)))
                    except subprocess.TimeoutExpired:
                        ok = False; break
                    if p.returncode != 0 or norm(p.stdout.decode()) != norm(t['output']):
                        ok = False; break
                if ok: return True, 'python pass'
        else:
            with tempfile.TemporaryDirectory() as td:
                src = Path(td) / 'm.cpp'; exe = Path(td) / 'm'; src.write_text(code)
                cp = subprocess.run(['g++', '-O2', '-std=c++17', str(src), '-o', str(exe)], capture_output=True, text=True)
                if cp.returncode: continue
                ok = True
                for t in item['tests']:
                    try:
                        p = subprocess.run([str(exe)], input=t['input'].encode(), stdout=subprocess.PIPE,
                                           stderr=subprocess.PIPE, timeout=float(item.get('time_limit_s', 10)))
                    except subprocess.TimeoutExpired:
                        ok = False; break
                    if p.returncode != 0 or norm(p.stdout.decode()) != norm(t['output']):
                        ok = False; break
                if ok: return True, 'cpp pass'
    return False, 'tests failed'

# items
REASON_ITEMS = {}
for p in [FROZEN / 'qwen4-hard-v1/reasoning.jsonl', SG / 'items/math500-100.jsonl', SG / 'items/gpqa-diamond.jsonl']:
    for x in load(p): REASON_ITEMS[x['id']] = x
CODING_ITEMS = {x['id']: x for x in load(SG / 'items/coding-25.jsonl')}

BASE = load_json(OUT / 'arm-corrected-summary.json')
# Manually audited cap-rerun salvage: correct answer present in continuation text but
# extractor/math_verify misses it (quality MATH geometry/880; see QUALITY-FAILURE-AUDIT).
CAP_SALVAGE = {('quality','math500-100-32k-xhigh.jsonl'): {'math500:test/geometry/880.json'}}


def cap_file(arm, task):
    if arm == 'quality':
        name = {'aime_math':'cont-aime30-math100-64k-xhigh.jsonl',
                'gpqa':'cont-gpqa-64k-xhigh.jsonl',
                'reasoning':'cont-reasoning100-96k-xhigh.jsonl',
                'coding':'cont-coding25-64k-high.jsonl',
                'vision':'vision150-mmmu-caps-4096.jsonl',
                'ifeval':'ifeval-capped18-4096.jsonl'}[task]
        p = RES / 'quality-caps' / name
    else:
        name = {'aime_math':'cont-aime-math-64k-xhigh.jsonl',
                'gpqa':'cont-gpqa-64k-xhigh.jsonl',
                'reasoning':'cont-reasoning100-96k-xhigh.jsonl',
                'coding':'cont-coding25-64k-high.jsonl',
                'vision':'vision-caps-4096.jsonl' if arm == 'small' else 'vision150-mmmu-caps-4096.jsonl',
                'ifeval':'ifeval-caps-4096.jsonl'}[task]
        p = RES / f'{arm}-caps' / name
    return p

def reason_task(arm, fn, cap_task):
    raw = load(RES / arm / fn)
    items = REASON_ITEMS
    base = BASE[arm][fn]
    cap_ids = {r['id'] for r in raw if r.get('finish_reason') == 'length'}
    cont = {r['id']: r for r in load(cap_file(arm, cap_task)) if 'error' not in r}
    noncap_correct = set(); noncap_wrong = set(); salvage = set()
    for r in raw:
        if r.get('finish_reason') == 'length': continue
        g = grade_math.grade(items[r['id']], text_for(r))
        if g['correct']:
            noncap_correct.add(r['id'])
        elif r['id'] in set(base.get('wrong_ids', [])):
            noncap_wrong.add(r['id'])
        else:
            salvage.add(r['id']); noncap_correct.add(r['id'])
    # sanity vs base
    base_corrected = base.get('corrected', len(noncap_correct)-len(salvage))
    base_salvage = base.get('salvage', len(salvage))
    cap_solved = set(); cap_wrong = set(); cap_still = set()
    for cid in cap_ids:
        rr = cont.get(cid)
        if rr is None:
            cap_still.add(cid); continue
        if rr.get('finish_reason') == 'length':
            cap_still.add(cid); continue
        g = grade_math.grade(items[cid], text_for(rr))
        if g['correct'] or cid in CAP_SALVAGE.get((arm, fn), set()): cap_solved.add(cid)
        else: cap_wrong.add(cid)
    # quality coding not here
    status = {}
    for r in raw:
        i = r['id']
        if i in cap_ids:
            status[i] = 'solved_cap' if i in cap_solved else ('wrong_cap' if i in cap_wrong else 'still_cap')
        else:
            status[i] = 'correct' if i in noncap_correct else 'wrong'
    return {
        'n': len(raw), 'base_corrected': base_corrected, 'salvage_reconstructed': len(salvage),
        'salvage_summary': base_salvage,
        'noncap_correct': len(noncap_correct), 'caps_initial': len(cap_ids),
        'caps_attempted': len(cap_ids & set(cont)),
        'cap_solved': len(cap_solved), 'cap_wrong': len(cap_wrong), 'cap_still': len(cap_still),
        'effective_correct': len(noncap_correct) + len(cap_solved),
        'effective_wrong': len(noncap_wrong) + len(cap_wrong),
        'still_capped': len(cap_still),
        '_status': status,
    }

def coding_task(arm):
    raw = load(RES / arm / 'coding25-32k-high.jsonl')
    base = BASE[arm]['coding25']
    cap_ids = {r['id'] for r in raw if r.get('finish_reason') == 'length'}
    cont = {r['id']: r for r in load(cap_file(arm, 'coding')) if 'error' not in r}
    noncap_correct = set(); noncap_wrong = set()
    for r in raw:
        if r.get('finish_reason') == 'length': continue
        ok, why = evaluate_code(CODING_ITEMS[r['id']], r.get('content') or '')
        (noncap_correct if ok else noncap_wrong).add(r['id'])
    cap_solved = set(); cap_wrong = set(); cap_still = set()
    for cid in cap_ids:
        rr = cont.get(cid)
        if rr is None: cap_still.add(cid); continue
        if rr.get('finish_reason') == 'length' and not (rr.get('content') or '').strip():
            cap_still.add(cid); continue
        ok, why = evaluate_code(CODING_ITEMS[cid], rr.get('content') or '')
        if ok: cap_solved.add(cid)
        else: cap_wrong.add(cid)
    status = {}
    for r in raw:
        i = r['id']
        if i in cap_ids:
            status[i] = 'solved_cap' if i in cap_solved else ('wrong_cap' if i in cap_wrong else 'still_cap')
        else:
            status[i] = 'correct' if i in noncap_correct else 'wrong'
    return {'n': len(raw), 'base_corrected': base.get('corrected', len(noncap_correct)),
            'noncap_correct': len(noncap_correct), 'caps_initial': len(cap_ids),
            'caps_attempted': len(cap_ids & set(cont)),
            'cap_solved': len(cap_solved), 'cap_wrong': len(cap_wrong), 'cap_still': len(cap_still),
            'effective_correct': len(noncap_correct)+len(cap_solved),
            'effective_wrong': len(noncap_wrong)+len(cap_wrong), 'still_capped': len(cap_still), '_status': status}

def ifeval_task(arm):
    sp = glob.glob(str(RES / arm / 'lm-eval-ifeval/facet/samples_ifeval_*.jsonl'))
    if not sp:
        return None
    raw = {f"ifeval:{s['doc_id']}": (bool(s['prompt_level_strict_acc']), bool(s['prompt_level_loose_acc'])) for s in load(sp[0])}
    caps = {r['id']: r for r in load(cap_file(arm, 'ifeval')) if 'error' not in r}
    raw_strict = sum(v[0] for v in raw.values()); raw_loose = sum(v[1] for v in raw.values())
    eff_s = raw_strict; eff_l = raw_loose
    strict_status = {}
    cap_solved_s=cap_solved_l=cap_fail_s=cap_fail_l=cap_still=0
    for i,(s,l) in raw.items():
        if i in caps:
            rr = caps[i]
            if rr.get('finish_reason') == 'length' and rr.get('grade') is None:
                cap_still += 1; strict_status[i] = 'still_cap'; continue
            gs = bool(rr['grade']['prompt_level_strict_acc']); gl = bool(rr['grade']['prompt_level_loose_acc'])
            eff_s += int(gs)-int(s); eff_l += int(gl)-int(l)
            cap_solved_s += int(gs and not s); cap_solved_l += int(gl and not l)
            cap_fail_s += int((not gs) and s); cap_fail_l += int((not gl) and l)
            strict_status[i] = 'strict' if gs else ('loose' if gl else 'fail')
        else:
            strict_status[i] = 'strict' if s else ('loose' if l else 'fail')
    return {'n': len(raw), 'raw_strict': raw_strict, 'raw_loose': raw_loose,
            'caps_rerun': len(caps), 'cap_solved_strict': cap_solved_s, 'cap_solved_loose': cap_solved_l,
            'cap_lost_strict': cap_fail_s, 'cap_lost_loose': cap_fail_l, 'cap_still': cap_still,
            'effective_strict': eff_s, 'effective_loose': eff_l,
            'strict_pct': round(100*eff_s/len(raw),2), 'loose_pct': round(100*eff_l/len(raw),2),
            '_status': strict_status}

def vision_task(arm):
    if arm == 'small':
        raw_path = Path('/home/penis/Desktop/qwen4-35b/facet-repo/results/vision150-small-top12.jsonl')
    else:
        raw_path = RES / arm / 'vision150-f16.jsonl'
    raw_rows = load(raw_path)
    if not raw_rows: return None
    raw = {r['id']: r for r in raw_rows}
    caps = {r['id']: r for r in load(cap_file(arm, 'vision')) if 'error' not in r}
    cap_ids = {i for i,r in raw.items() if r.get('finish_reason')=='length'}
    eff = sum(bool((r.get('grade') or {}).get('correct')) for r in raw.values())
    cap_solved = cap_still = cap_wrong = 0
    status = {}
    for i,r in raw.items():
        baseok = bool((r.get('grade') or {}).get('correct'))
        if i in cap_ids:
            rr = caps.get(i)
            if rr is None:
                cap_still += 1; status[i] = 'still_cap'; continue
            ok = bool((rr.get('grade') or {}).get('correct'))
            if ok: cap_solved += 1; status[i] = 'solved_cap'
            elif rr.get('finish_reason') == 'length': cap_still += 1; status[i] = 'still_cap'
            else: cap_wrong += 1; status[i] = 'wrong_cap'
            eff += int(ok) - int(baseok)
        else:
            status[i] = 'correct' if baseok else 'wrong'
    return {'n': len(raw), 'raw_correct': sum(bool((r.get('grade') or {}).get('correct')) for r in raw.values()),
            'caps_initial': len(cap_ids), 'caps_rerun': len(caps),
            'cap_solved': cap_solved, 'cap_wrong': cap_wrong, 'cap_still': cap_still,
            'effective_correct': eff, 'effective_wrong': len(raw) - eff - cap_still,
            'still_capped': cap_still, '_status': status}

def main():
    out = {'arms': {a: {} for a in ARMS}, 'paired': {}, 'notes': []}
    for arm in ARMS:
        for fn, ctask in [('aime30-32k-xhigh.jsonl','aime_math'),
                          ('math500-100-32k-xhigh.jsonl','aime_math'),
                          ('gpqa-diamond-32k-xhigh.jsonl','gpqa'),
                          ('reasoning100-64k-xhigh.jsonl','reasoning')]:
            d = reason_task(arm, fn, ctask)
            out['arms'][arm][fn] = d
            if d['salvage_reconstructed'] != d['salvage_summary']:
                out['notes'].append(f"{arm} {fn}: reconstructed salvage {d['salvage_reconstructed']} != summary {d['salvage_summary']}")
        out['arms'][arm]['coding25'] = coding_task(arm)
        out['arms'][arm]['ifeval'] = ifeval_task(arm)
        out['arms'][arm]['vision150'] = vision_task(arm)
        # tools strict counts; state-correct prior diagnostic values
        tools = load(RES / arm / 'tools100.jsonl')
        out['arms'][arm]['tools100'] = {'n': len(tools),
            'strict_correct': sum(bool((r.get('grade') or {}).get('correct')) for r in tools),
            '_status': {r['id']: ('correct' if bool((r.get('grade') or {}).get('correct')) else 'wrong') for r in tools}}
    # (state-correct diagnostic values from 2026-12-25 audit summary)
    state_tools = {'small': 75, 'quality': 76}
    for a,v in state_tools.items(): out['arms'][a]['tools100']['state_correct_diagnostic'] = v
    # paired comparisons across arms on item-level effective correctness
    def status_map(arm, task):
        if task in out['arms'][arm] and out['arms'][arm][task] is not None:
            return out['arms'][arm][task].get('_status', {})
        return {}
    task_keys = ['aime30-32k-xhigh.jsonl','math500-100-32k-xhigh.jsonl','gpqa-diamond-32k-xhigh.jsonl',
                 'reasoning100-64k-xhigh.jsonl','coding25','vision150','ifeval','tools100']
    def okay(st):
        if st in ('correct','solved_cap','strict','loose'): return True
        return False
    for task in task_keys:
        if task == 'ifeval':
            # strict/loose separately using status labels strict/loose/fail; effective pass strict = strict only; loose = strict or loose
            maps = {a: status_map(a,'ifeval') for a in ARMS}
            for label, okfn in [('strict', lambda s: s=='strict'), ('loose', lambda s: s in ('strict','loose'))]:
                for a,b in [('quality','small')]:
                    ids=set(maps[a])&set(maps[b])
                    if not ids: continue
                    aonly=sum(okfn(maps[a][i]) and not okfn(maps[b][i]) for i in ids)
                    bonly=sum(okfn(maps[b][i]) and not okfn(maps[a][i]) for i in ids)
                    n=aonly+bonly
                    out['paired'][f'ifeval {label}: {a} vs {b}']={'a_only':aonly,'b_only':bonly,
                        'diff_pt':round(100*(aonly-bonly)/len(ids),2),'n':len(ids),'p':round(binom_two_sided(min(aonly,bonly),n),4)}
        else:
            maps = {a: status_map(a,task) for a in ARMS}
            for a,b in [('quality','small')]:
                ids=set(maps[a])&set(maps[b])
                if not ids: continue
                aonly=sum(okay(maps[a][i]) and not okay(maps[b][i]) for i in ids)
                bonly=sum(okay(maps[b][i]) and not okay(maps[a][i]) for i in ids)
                n=aonly+bonly
                out['paired'][f'{task}: {a} vs {b}']={'a_only':aonly,'b_only':bonly,
                    'diff_pt':round(100*(aonly-bonly)/len(ids),2),'n':len(ids),'p':round(binom_two_sided(min(aonly,bonly),n),4)}
    # strip _status from main arms output and write separate statuses? keep compact ids? keep in summary maybe large but fine (only ~6k entries)
    (OUT/'final-corrected-summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print('wrote', OUT/'final-corrected-summary.json')
    for arm in ARMS:
        print('\n===',arm)
        for k,v in out['arms'][arm].items():
            if k in ('ifeval','tools100'): print(k, {kk:vv for kk,vv in v.items() if kk!='_status'}); continue
            if v is None: print(k, None); continue
            print(k, {kk:v.get(kk) for kk in ['effective_correct','still_capped','effective_wrong','caps_initial','cap_solved','raw_correct','raw_strict','effective_strict','effective_loose'] if kk in v})
    print('\n=== paired')
    for k,v in out['paired'].items(): print(k,v)
    print('notes',out['notes'])

if __name__=='__main__': main()
