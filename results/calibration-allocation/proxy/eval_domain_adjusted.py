#!/usr/bin/env python3
import json, numpy as np
from pathlib import Path
from collections import defaultdict
from sklearn.metrics import roc_auc_score, average_precision_score

P=Path('/home/penis/Desktop/work/facet-finish/calibration/proxy')
rows=[json.loads(l) for l in open(P/'features_merged.jsonl') if l.strip()]
by_dom=defaultdict(list)
for r in rows: by_dom[r['domain']].append(r)
auc_doms=['ifeval','tools','aime_gpqa']
groups={
 'behavioral_termination': ['marker_rate_per_1k','marker_rate_comp_per_1k','marker_count','cap','completion_tokens','text_tokens','rep8','unique_line','top_line','chars','lines'],
 'output_distribution': ['next_entropy','next_margin','next_max_prob'],
 'router': ['router_entropy_mean','router_entropy_last','router_max_prob_mean','router_max_prob_last','router_top12_mass_mean','router_top12_mass_last'],
 'calibration_routing': ['rarity_wiki_mean','rarity_wiki_last','rarity_mixed_mean','rarity_mixed_last','energy_wiki_mean','energy_wiki_last','energy_mixed_mean','energy_mixed_last'],
 'forward_geometry': ['llmgd_diag_maha_mean','llmgd_diag_maha_final','llmgd_pca_maha_mean','llmgd_pca_maha_final','llmgd_pca_resid_mean','llmgd_pca_resid_final','geom_cos_mean','geom_cos_final','hidden_norm_mean','hidden_norm_final'],
}
y=np.array([r['y_strict'] for r in rows],dtype=int)
def dom_std_auc(f):
    vals={}
    for d,drows in by_dom.items():
        arr=np.array([r.get(f,0) or 0 for r in drows],dtype=float)
        m=arr.mean(); s=arr.std()
        if s<1e-12: vals[d]=np.zeros_like(arr)
        else: vals[d]=(arr-m)/s
    # pooled standardized values equal weighted contributions
    x=np.concatenate([vals[d] for d in [r['domain'] for r in rows]])
    # better build in row order
    x=np.zeros(len(rows))
    for i,r in enumerate(rows): x[i]=vals[r['domain']][sum(1 for rr in rows[:i] if rr['domain']==r['domain'])]
    auc=roc_auc_score(y,x)
    return float(auc), x
def boot_auc(y,x,n=1000,seed=0):
    rng=np.random.RandomState(seed); vals=[]
    idx=np.arange(len(y))
    for _ in range(n):
        ii=rng.choice(idx,size=len(idx),replace=True)
        if len(set(y[ii]))<2: continue
        vals.append(roc_auc_score(y[ii],x[ii]))
    return float(np.percentile(vals,2.5)), float(np.percentile(vals,97.5))

res={}
print('Feature'.ljust(30),'pooled','dir','withinDomAUC','domAUC(ifeval/tools/aime)')
for g,fl in groups.items():
    for f in fl:
        x=np.array([r.get(f,0) or 0 for r in rows],dtype=float)
        auc=roc_auc_score(y,x)
        wda, wz = dom_std_auc(f)
        # orientation of wda report best direction too
        wbest=max(wda,1-wda)
        per={d:float(roc_auc_score([r['y_strict'] for r in by_dom[d]],[r.get(f,0) or 0 for r in by_dom[d]])) for d in auc_doms}
        # choose best consistent domain direction: pooled orientation
        sign=1 if auc>=.5 else -1
        res[f]={'group':g,'pooled_auc':round(float(auc),4),'pooled_best':round(float(max(auc,1-auc)),4),'dir':'+' if sign>0 else '-',
                'within_domain_auc':round(wda,4),'within_domain_best':round(float(wbest),4),
                'ap':round(float(average_precision_score(y,x)),4),
                'per_domain':{k:round(v,4) for k,v in per.items()},
                'per_domain_oriented':{k:round(v if sign>0 else 1-v,4) for k,v in per.items()}}
        print(f"{f:30s} {auc:.3f} {res[f]['dir']:>2s} {wbest:.3f} "+"/".join(f"{per[d]:.3f}" for d in auc_doms))
# top by |pooled auc| and top within-domain best
top=sorted(res.items(), key=lambda kv:-kv[1]['pooled_best'])[:12]
print('\nBootstrap 95% CIs:')
for f,v in top:
    x=np.array([r.get(f,0) or 0 for r in rows],dtype=float)
    wda,wz=dom_std_auc(f)
    ci=boot_auc(y,x); cif=boot_auc(y,wz)
    v['boot_ci_pooled']=[round(ci[0],4),round(ci[1],4)]
    v['boot_ci_within_domain_std']=[round(cif[0],4),round(cif[1],4)]
    print(f"{f:30s} pooled {v['dir']} AUC {v['pooled_auc']:.3f} CI {ci[0]:.3f}-{ci[1]:.3f} | within-dom std AUC {wda:.3f} CI {cif[0]:.3f}-{cif[1]:.3f}")
(P/'bakeoff_domain_adjusted.json').write_text(json.dumps({'n':len(rows),'pos':int(y.sum()),'features':res},indent=2)+'\n')
