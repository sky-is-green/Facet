#!/usr/bin/env python3
"""Proxy bake-off on 175 quality-plus failure labels (167 text items in model probe)."""
from __future__ import annotations
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT=Path('/home/penis/Desktop/work/facet-finish')
CAL=ROOT/'calibration'; PROXY=CAL/'proxy'
NL=40; HID=2048; DIM=(NL+1)*HID

def load(p): return [json.loads(l) for l in open(p) if l.strip()]

labels={r['id']:r for r in load(PROXY/'labels.jsonl')}
feats=load(PROXY/'probe_features.jsonl')
# hidden geometry
cal=np.fromfile(PROXY/'probe_hidden_calib.f32',dtype=np.float32)
items=np.fromfile(PROXY/'probe_hidden_items.f32',dtype=np.float32)
cf=[f for f in feats if f['kind']=='calib']
itf=[f for f in feats if f['kind']=='item']
cal=cal.reshape(-1,DIM); items=items.reshape(-1,DIM)
print('cal',cal.shape,'items',items.shape,'cal feats',len(cf),'item feats',len(itf))
# align items by hidden_idx
item_by_hidx={f['hidden_idx']:f for f in itf}
assert len(item_by_hidx)==items.shape[0]
Hcal=cal.reshape(-1,NL+1,HID)
Hitem=items.reshape(-1,NL+1,HID)
# per-layer calibration stats, diag Mahalanobis and PCA Mahalanobis + residual
mu=Hcal.mean(axis=0)  # [L,HID]
var=Hcal.var(axis=0)+1e-6
# diag
zcal_diag=((Hcal-mu)**2/var).mean(axis=2)  # [Ncal,L]
diag_mu=zcal_diag.mean(axis=0); diag_sd=zcal_diag.std(axis=0)+1e-6
zitem_diag=((Hitem-mu)**2/var).mean(axis=2)  # [Nitem,L]
diag_item=(zitem_diag-diag_mu)/diag_sd  # [Nitem,L]

K=32
pca_maha=np.zeros((Hitem.shape[0],NL+1),dtype=np.float64)
pca_resid=np.zeros_like(pca_maha)
cal_pca_mean=np.zeros(NL+1); cal_pca_var=np.zeros(NL+1)
cal_res_mean=np.zeros(NL+1); cal_res_var=np.zeros(NL+1)
for l in range(NL+1):
    X=Hcal[:,l,:].astype(np.float64)
    Xc=X-mu[l]
    U,S,Vt=np.linalg.svd(Xc,full_matrices=False)
    k=min(K,Vt.shape[0])
    V=Vt[:k]
    eig=(S[:k]**2)/(X.shape[0]-1)
    ridge=max(eig.mean()*0.1,1e-6)
    Z=Xc@V.T
    dcal=(Z**2/(eig+ridge)).mean(axis=1)
    cal_pca_mean[l]=dcal.mean(); cal_pca_var[l]=dcal.var()+1e-6
    # residual
    rescal=np.maximum(0.0,(Xc**2).sum(axis=1)-(Z**2).sum(axis=1))
    cal_res_mean[l]=rescal.mean(); cal_res_var[l]=rescal.var()+1e-8
    Y=Hitem[:,l,:].astype(np.float64)-mu[l]
    Zi=Y@V.T
    di=(Zi**2/(eig+ridge)).mean(axis=1)
    pca_maha[:,l]=(di-cal_pca_mean[l])/np.sqrt(cal_pca_var[l])
    resi=np.maximum(0.0,(Y**2).sum(axis=1)-(Zi**2).sum(axis=1))
    pca_resid[:,l]=(resi-cal_res_mean[l])/np.sqrt(cal_res_var[l])

# aggregate geometry over layers 0..39 (exclude final layer 40) and include final separately
geom_by_id={}
for idx,f in enumerate(itf):
    h=items[idx].reshape(NL+1,HID)
    # cosine to cal mean per layer
    num=(h*mu).sum(axis=1); den=np.linalg.norm(h,axis=1)*np.linalg.norm(mu,axis=1)+1e-9
    cos=(num/den)
    norms=np.linalg.norm(h,axis=1)
    geom_by_id[f['id']]={
        'llmgd_diag_maha_mean': float(diag_item[idx,:NL].mean()),
        'llmgd_diag_maha_final': float(diag_item[idx,-1]),
        'llmgd_pca_maha_mean': float(pca_maha[idx,:NL].mean()),
        'llmgd_pca_maha_final': float(pca_maha[idx,-1]),
        'llmgd_pca_resid_mean': float(pca_resid[idx,:NL].mean()),
        'llmgd_pca_resid_final': float(pca_resid[idx,-1]),
        'geom_cos_mean': float(cos[:NL].mean()),
        'geom_cos_final': float(cos[-1]),
        'hidden_norm_mean': float(norms[:NL].mean()),
        'hidden_norm_final': float(norms[-1]),
    }
# combine features by item id
probe_by_id={f['id']:f for f in itf}
# verification: probe items match labels text domains
missing=[r['id'] for r in labels.values() if r['domain']!='vision' and r['id'] not in probe_by_id]
print('missing probe items',missing[:5],len(missing))
rows=[]
for r in labels.values():
    if r['domain']=='vision': continue
    f=probe_by_id[r['id']]
    rec={**r, **geom_by_id[r['id']]}
    for k,v in f.items():
        if k not in ('id','kind','domain','hidden_idx'):
            rec[k]=v
    rows.append(rec)
print('eval rows',len(rows),'pos',sum(r['y_strict'] for r in rows))
(PROXY/'features_merged.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+'\n')

groups={
 'behavioral_termination': ['marker_rate_per_1k','marker_rate_comp_per_1k','marker_count','cap','completion_tokens','text_tokens','rep8','unique_line','top_line','chars','lines'],
 'output_distribution': ['next_entropy','next_margin','next_max_prob'],
 'router': ['router_entropy_mean','router_entropy_last','router_max_prob_mean','router_max_prob_last','router_top12_mass_mean','router_top12_mass_last'],
 'calibration_routing': ['rarity_wiki_mean','rarity_wiki_last','rarity_mixed_mean','rarity_mixed_last','energy_wiki_mean','energy_wiki_last','energy_mixed_mean','energy_mixed_last'],
 'forward_geometry': ['llmgd_diag_maha_mean','llmgd_diag_maha_final','llmgd_pca_maha_mean','llmgd_pca_maha_final','llmgd_pca_resid_mean','llmgd_pca_resid_final','geom_cos_mean','geom_cos_final','hidden_norm_mean','hidden_norm_final'],
}
by_dom=defaultdict(list)
for r in rows: by_dom[r['domain']].append(r)
domains=[d for d in ['ifeval','tools','aime_gpqa','vision','coding'] if len(by_dom.get(d,[]))>0 and sum(x['y_strict'] for x in by_dom[d])>0 and sum(x['y_strict'] for x in by_dom[d])<len(by_dom[d])]
print('eval domains',[(d,len(by_dom[d]),sum(x['y_strict'] for x in by_dom[d])) for d in by_dom], 'auc domains',domains)

out={}
y=np.array([r['y_strict'] for r in rows])
for gname,fl in groups.items():
    out[gname]={}
    for f in fl:
        x=np.array([r[f] if r.get(f) is not None else 0.0 for r in rows],dtype=float)
        if len(set(x))<2: continue
        auc=roc_auc_score(y,x); ap=average_precision_score(y,x)
        dirn='+' if auc>=0.5 else '-'
        best=max(auc,1-auc)
        # within-domain best-directions (use direction from pooled? report per-domain raw with same direction? report signed AUC)
        dom_auc={}
        for d in domains:
            dd=by_dom[d]; yy=[r['y_strict'] for r in dd]
            xx=[r[f] if r.get(f) is not None else 0.0 for r in dd]
            dom_auc[d]=round(float(roc_auc_score(yy,xx)),3)
        # orientation-consistent macro average within-domain AUC
        macro=[]
        for d in domains:
            a=dom_auc[d]; macro.append(a if dirn=='+' else 1-a)
        out[gname][f]={'auc':round(float(auc),4),'best':round(float(best),4),'dir':dirn,
                       'ap':round(float(ap),4),'macro_domain_auc':round(float(np.mean(macro)),4),
                       'domain_auc':dom_auc}
print('\n=== Proxy bake-off (pooled n=167, pos=53)')
for gname in groups:
    print('\n#',gname)
    for f,v in sorted(out[gname].items(), key=lambda kv:-kv[1]['best']):
        print(f"  {f:28s} AUC={v['auc']:.3f} (dir {v['dir']}, best={v['best']:.3f}) AP={v['ap']:.3f} macroDomainBest={v['macro_domain_auc']:.3f} dom={v['domain_auc']}")
(PROXY/'bakeoff_results.json').write_text(json.dumps({'n':len(rows),'pos':int(y.sum()),'domains':domains,'groups':out},indent=2)+'\n')
