#!/usr/bin/env python3
"""Analyze quality-plus on the quality failure set."""
from __future__ import annotations
import json, re, subprocess, sys, tempfile
from pathlib import Path
from math_verify import parse, verify
SG=Path('/home/penis/Desktop/work/facet-finish/strong-gate')
OUT=SG/'results/quality-plus-fail'
sys.path.insert(0,'/home/penis/Desktop/qwen4-35b/facet-repo/eval/graders')
import grade_math
def load(p): return [json.loads(l) for l in open(p) if l.strip()] if Path(p).exists() else []
def tf(r):
    con=(r.get('content') or '').strip(); rea=r.get('reasoning') or ''
    return con if con.strip() else (rea if r.get('finish_reason')!='length' else '')
items={}
for p in ['/home/penis/Desktop/qwen4-35b/facet-repo/eval/qwen4-hard-v1/reasoning.jsonl', SG/'items/math500-100.jsonl', SG/'items/gpqa-diamond.jsonl']:
    for r in load(p): items[r['id']]=r
res={}
# reasoning phases
for tag,fn in [('aime-gpqa','aime-gpqa-fails-64k-xhigh.jsonl'),('reasoning','reasoning-fails-96k-xhigh.jsonl')]:
    rows=load(OUT/fn); rec=[]
    for r in rows:
        if 'error' in r: rec.append({'id':r['id'],'status':'ERROR','error':r['error']}); continue
        if r.get('finish_reason')=='length':
            rec.append({'id':r['id'],'status':'STILL_CAP','tok':(r.get('usage') or {}).get('completion_tokens')}); continue
        g=grade_math.grade(items[r['id']],tf(r))
        rec.append({'id':r['id'],'status':'SOLVED' if g['correct'] else 'WRONG','pred':g.get('prediction'),'gold':g.get('gold'),
                    'tok':(r.get('usage') or {}).get('completion_tokens')})
    res[tag]=rec
    print('\n',tag,len(rec),{k:sum(x['status']==k for x in rec) for k in ['SOLVED','STILL_CAP','WRONG','ERROR']})
    for x in rec:
        if x['status']=='SOLVED': print('  SOLVED',x['id'],x.get('pred'),'gold',x.get('gold'))
# ifeval
ife=load(OUT/'ifeval-fails-4096.jsonl'); res['ifeval']=[]
print('\nifeval n',len(ife))
for r in ife:
    if 'error' in r: res['ifeval'].append({'id':r['id'],'status':'ERROR','error':r['error']}); continue
    st=r['grade']['prompt_level_strict_acc']; lo=r['grade']['prompt_level_loose_acc']
    res['ifeval'].append({'id':r['id'],'status':'SOLVED_STRICT' if st else ('SOLVED_LOOSE_ONLY' if lo else 'STILL_FAIL'),'strict':st,'loose':lo,'tok':(r.get('usage') or {}).get('completion_tokens')})
    if st: print('  SOLVED_STRICT',r['id'])
print('  statuses',{k:sum(x['status']==k for x in res['ifeval']) for k in ['SOLVED_STRICT','SOLVED_LOOSE_ONLY','STILL_FAIL','ERROR']})
# vision
vis=load(OUT/'vision-fails-4096.jsonl'); res['vision']=[]
print('\nvision n',len(vis))
for r in vis:
    ok=r.get('grade',{}).get('correct')
    res['vision'].append({'id':r['id'],'status':'SOLVED' if ok else 'STILL_FAIL','finish':r.get('finish_reason'),'answer':r.get('answer'),'grade':r.get('grade')})
    if ok: print('  SOLVED',r['id'],r.get('answer'))
print('  statuses',{k:sum(x['status']==k for x in res['vision']) for k in ['SOLVED','STILL_FAIL']})
# tools
tools=load(OUT/'tools-fails.jsonl'); res['tools']=[]
print('\ntools n',len(tools))
for r in tools:
    ok=bool((r.get('grade') or {}).get('correct'))
    res['tools'].append({'id':r['id'],'status':'SOLVED' if ok else 'STILL_FAIL','grade':r.get('grade'),'finish':r.get('finish_reason')})
    if ok: print('  SOLVED',r['id'],r.get('grade'))
print('  statuses',{k:sum(x['status']==k for x in res['tools']) for k in ['SOLVED','STILL_FAIL']})
# coding (language-aware diagnostic)
def evaluate_code(item, content):
    fences=[(l.lower(),c) for l,c in re.findall(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```",content or '',re.S)]
    cand=[(l,c) for l,c in fences if l in ('python','py','cpp','c++')]
    if not cand: return False,'no supported fence'
    def norm(s): return '\n'.join(x.rstrip() for x in s.replace('\r\n','\n').split('\n')).strip()
    for lang,code in cand[-2:]:
        if lang in ('python','py'):
            with tempfile.TemporaryDirectory() as td:
                src=Path(td)/'m.py'; src.write_text(code); ok=True
                for t in item['tests']:
                    try: p=subprocess.run([sys.executable,'-I',str(src)],input=t['input'].encode(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=float(item.get('time_limit_s',10)))
                    except subprocess.TimeoutExpired: ok=False; break
                    if p.returncode!=0 or norm(p.stdout.decode())!=norm(t['output']): ok=False; break
                if ok: return True,'python pass'
        else:
            with tempfile.TemporaryDirectory() as td:
                src=Path(td)/'m.cpp'; exe=Path(td)/'m'; src.write_text(code)
                cp=subprocess.run(['g++','-O2','-std=c++17',str(src),'-o',str(exe)],capture_output=True,text=True)
                if cp.returncode: continue
                ok=True
                for t in item['tests']:
                    try: p=subprocess.run([str(exe)],input=t['input'].encode(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=float(item.get('time_limit_s',10)))
                    except subprocess.TimeoutExpired: ok=False; break
                    if p.returncode!=0 or norm(p.stdout.decode())!=norm(t['output']): ok=False; break
                if ok: return True,'cpp pass'
    return False,'tests failed'
cite={r['id']:r for r in load(SG/'items/coding-25.jsonl')}
crows=load(OUT/'coding25-fails-32k-high.jsonl'); res['coding']=[]
print('\ncoding n',len(crows))
for r in crows:
    if 'error' in r: res['coding'].append({'id':r['id'],'status':'ERROR','error':r['error']}); continue
    if r.get('finish_reason')=='length' and not (r.get('content') or '').strip():
        res['coding'].append({'id':r['id'],'status':'STILL_CAP','tok':(r.get('usage') or {}).get('completion_tokens')}); continue
    ok,why=evaluate_code(cite[r['id']],r.get('content') or '')
    res['coding'].append({'id':r['id'],'status':'SOLVED' if ok else 'WRONG','detail':why,'finish':r.get('finish_reason')})
    if ok: print('  SOLVED',r['id'],why)
print('  statuses',{k:sum(x['status']==k for x in res['coding']) for k in ['SOLVED','STILL_CAP','WRONG','ERROR']})
(OUT/'quality-plus-fail-summary.json').write_text(json.dumps(res,indent=2)+'\n')
print('\nwrote',OUT/'quality-plus-fail-summary.json')
