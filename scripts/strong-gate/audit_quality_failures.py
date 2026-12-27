#!/usr/bin/env python3
import json,re,glob,statistics
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path('/home/penis/Desktop/work/facet-finish/strong-gate')
RES=ROOT/'results/quality'

def text_metrics(t):
    t=t or ''
    lines=[l.strip() for l in t.splitlines() if l.strip()]
    c=Counter(lines)
    top_line_share=(c.most_common(1)[0][1]/len(lines)) if lines else 0
    unique_line=(len(c)/len(lines)) if lines else 1.0
    words=re.findall(r'\S+',t)
    ng=[tuple(words[i:i+8]) for i in range(max(0,len(words)-7))]
    rep8=(1-len(set(ng))/len(ng)) if ng else 0
    return dict(chars=len(t),lines=len(lines),unique_line=round(unique_line,3),top_line=round(top_line_share,3),rep8=round(rep8,3))

def classify_cap(m):
    if m['rep8']>0.25 or m['unique_line']<0.35 or m['top_line']>0.25:
        return 'LOOPING'
    if m['rep8']>0.12 or m['unique_line']<0.65:
        return 'MIXED/MEANDER'
    return 'COHERENT_TRUNC'

def audit_jsonl(fn):
    rows=[json.loads(l) for l in open(RES/fn)]
    out=[]; caps=Counter(); wrong_classes=Counter()
    for r in rows:
        corr=bool((r.get('grade') or {}).get('correct'))
        cap=r.get('finish_reason')=='length'
        if corr and not cap: continue
        rea=r.get('reasoning') or ''; con=r.get('content') or ''
        m=text_metrics(rea if rea.strip() else con)
        if cap:
            cls=classify_cap(m); caps[cls]+=1
            tail=(rea or con)[-260:].replace('\n',' ')
            out.append(dict(id=r['id'],file=fn,cap=True,correct=corr,tok=(r.get('usage') or {}).get('completion_tokens'),
                            **m,cls=cls,pred=(r.get('grade') or {}).get('prediction',''),tail=tail))
        else:
            # wrong complete
            g=r.get('grade') or {}
            why=''
            if fn=='coding25-32k-high.jsonl':
                fails=g.get('failure') or []
                why=(fails[0].get('why') if fails else '')[:180]
                cls='CODING_FAIL'
            elif fn=='tools100.jsonl':
                cls='TOOLS_FAIL'; why='calls='+str(g.get('calls'))+' category='+':'.join(r['id'].split(':')[:2])
            else:
                pred=str(g.get('prediction','')); gold=str(g.get('answer',''))
                if not con.strip(): cls='EMPTY_CONTENT'
                else: cls='WRONG_ANSWER'
                why=('pred='+pred[:100]+' gold='+str(r.get('answer',''))[:60])
            wrong_classes[cls]+=1
            out.append(dict(id=r['id'],file=fn,cap=False,correct=False,tok=(r.get('usage') or {}).get('completion_tokens'),
                            **m,cls=cls,pred=str(g.get('prediction',''))[:120],tail=(con or rea)[-200:].replace('\n',' '),why=why))
    return rows,caps,wrong_classes,out

allout=[]
for fn in ['aime30-32k-xhigh.jsonl','reasoning100-64k-xhigh.jsonl','gpqa-diamond-32k-xhigh.jsonl','math500-100-32k-xhigh.jsonl','coding25-32k-high.jsonl','tools100.jsonl','vision150-f16.jsonl']:
    rows,caps,wrong,out=audit_jsonl(fn)
    allout+=out
    print('\n===',fn,'rows',len(rows))
    print('  CAPS',dict(caps),'total',sum(caps.values()))
    print('  WRONG',dict(wrong),'total',sum(wrong.values()))
    # cap metrics summary by class
    for cls in sorted(caps):
        sub=[x for x in out if x['file']==fn and x['cap'] and x['cls']==cls]
        print(f'   {cls:15s} n={len(sub):2d} tok_med={statistics.median([x["tok"] or 0 for x in sub]):.0f} rep8_med={statistics.median([x["rep8"] for x in sub]):.3f} tail={sub[0]["tail"][-100:]!r}' if sub else '')
(ROOT/'results/quality/quality-failure-audit.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in allout)+'\n')
print('\nwrote',len(allout),'failure/cap records')

# IFEval failures by instruction kind
samples=glob.glob(str(RES/'lm-eval-ifeval/facet/samples_ifeval_*.jsonl'))
if samples:
    srows=[json.loads(l) for l in open(samples[0])]
    fail=[r for r in srows if not r.get('prompt_level_strict_acc')]
    cnt=Counter()
    for r in fail:
        ids=(r.get('doc') or {}).get('instruction_id_list') or []
        for i in ids: cnt[i.split(':')[0]]+=1
    print('\n=== IFEval strict failures',len(fail),'/',len(srows),'instruction categories in failed prompts ===')
    print(cnt.most_common(20))
    # length of responses vs maybe 1024
    lens=[len((r.get('resps') or [''])[0]) for r in srows]
    print(' response char len max',max(lens),'n>=4000 chars',sum(1 for x in lens if x>=4000))
