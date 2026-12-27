#!/usr/bin/env python3
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

CAL=Path('/home/penis/Desktop/work/facet-finish/calibration/proxy')
rows=[json.loads(l) for l in open(CAL/'labels.jsonl') if l.strip()]
features=['marker_rate_per_1k','marker_rate_comp_per_1k','marker_count','completion_tokens','text_tokens',
          'cap','rep8','unique_line','top_line','chars','lines']
# orient all as higher = more likely flip; report raw AUC and abs direction
print('n',len(rows),'pos',sum(r['y_strict'] for r in rows))
by_dom=defaultdict(list)
for r in rows: by_dom[r['domain']].append(r)
print('domains', {k:(len(v),sum(x['y_strict'] for x in v)) for k,v in by_dom.items()})
print('\nPooled univariate AUC / AP:')
res={}
for f in features:
    y=[r['y_strict'] for r in rows]
    x=[r[f] if r[f] is not None else 0 for r in rows]
    auc=roc_auc_score(y,x); ap=average_precision_score(y,x)
    dir_auc=auc if auc>=0.5 else 1-auc
    res[f]={'auc_raw':round(auc,4),'auc_best_dir':round(dir_auc,4),'direction':'+' if auc>=0.5 else '-','ap':round(ap,4)}
    print(f'  {f:26s} auc={auc:.3f} (best {dir_auc:.3f} {res[f]["direction"]}) ap={ap:.3f}')
print('\nWithin-domain AUC (only domains with both classes):')
for dom in ['ifeval','tools','vision','aime_gpqa']:
    d=by_dom[dom]; y=[r['y_strict'] for r in d]
    print(f'-- {dom} n={len(d)} pos={sum(y)}')
    for f in features:
        x=[r[f] if r[f] is not None else 0 for r in d]
        if len(set(x))<2: continue
        try: auc=roc_auc_score(y,x)
        except Exception: continue
        print(f'   {f:26s} auc={auc:.3f} best={max(auc,1-auc):.3f} {"+" if auc>=.5 else "-"}')
# simple composite hand-defined termination risk score: rank avg of cap, marker_rate, rep8, log tokens
from scipy.stats import rankdata
idx=[i for i in range(len(rows))]
def rank(v): 
    a=np.asarray(v,dtype=float); return rankdata(a)/len(a)
marker=rank([r['marker_rate_per_1k'] for r in rows])
rep=rank([r['rep8'] for r in rows])
cap=rank([r['cap'] for r in rows])
toks=rank([r['completion_tokens'] or r['text_tokens'] for r in rows])
comp=(marker+rep+cap+toks)/4
y=[r['y_strict'] for r in rows]
print('\ncomposite rank avg (marker_rate+rep8+cap+tokens): pooled AUC',round(roc_auc_score(y,comp),3),'AP',round(average_precision_score(y,comp),3))
for dom,d in by_dom.items():
    yy=[r['y_strict'] for r in d]
    if len(set(yy))<2: continue
    cc=(rank([r['marker_rate_per_1k'] for r in d])+rank([r['rep8'] for r in d])+rank([r['cap'] for r in d])+rank([r['completion_tokens'] or r['text_tokens'] for r in d]))/4
    print(' ',dom,'n',len(d),'pos',sum(yy),'AUC',round(roc_auc_score(yy,cc),3),'AP',round(average_precision_score(yy,cc),3))
(CAL/'behavioral_auc.json').write_text(json.dumps({'pooled':res},indent=2)+'\n')
