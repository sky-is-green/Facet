#!/usr/bin/env python3
"""Expert-level and recipe-alignment checks for the group activation-energy proxy."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0,'/home/penis/Desktop/work/loom-scion-absorb/gguf-py')
import gguf
ROOT=Path('/home/penis/Desktop/work/facet-finish'); CAL=ROOT/'calibration'; PROXY=CAL/'proxy'
SOURCES={'wiki':ROOT/'sweep/inputs/imatrix.gguf','mixed':CAL/'imatrix-mixed.gguf',
         'reasoning':PROXY/'imatrix-reasoning.gguf','codeinst':PROXY/'imatrix-codeinst.gguf'}
ROLES=['gate','up','down']
KEYS=[(l,role) for l in range(40) for role in ROLES]

def load(path):
    r=gguf.GGUFReader(str(path)); T={t.name:t for t in r.tensors}
    energy={}; counts={}
    for l,role in KEYS:
        base=f'blk.{l}.ffn_{role}_exps.weight'
        a=np.asarray(T[base+'.in_sum2'].data,dtype=np.float64)
        c=np.asarray(T[base+'.counts'].data,dtype=np.float64).reshape(-1)
        if a.shape[0]!=256: a=a.T
        energy[(l,role)]=a.sum(axis=1)  # [256]
        counts[(l,role)]=c
    return energy, counts

def main():
    rep={}
    loaded={}
    for n,p in SOURCES.items():
        if p.exists() and p.stat().st_size>1e6:
            loaded[n]=load(p); print('loaded',n)
    if 'mixed' in loaded:
        em,cm=loaded['mixed']
        # gate vs up per-expert equality
        diffs=[np.max(np.abs(em[(l,'gate')]-em[(l,'up')])) for l in range(40)]
        print('gate vs up per-expert energy max diff across layers:',max(diffs))
        # counts equality across roles
        cd=[np.max(np.abs(cm[(l,'gate')]-cm[(l,'up')])) for l in range(40)]
        cd2=[np.max(np.abs(cm[(l,'gate')]-cm[(l,'down')])) for l in range(40)]
        print('counts gate-up maxdiff',max(cd),'gate-down maxdiff',max(cd2))
        # expert count stats
        allc=np.concatenate([cm[(l,'gate')] for l in range(40)])
        print('expert count stats min/med/max/CV',allc.min(),np.median(allc),allc.max(),allc.std()/allc.mean())
        # relation per-expert energy vs count (per tensor)
        rhos=[]
        for l in range(40):
            for role in ROLES:
                rho=spearmanr(em[(l,role)],cm[(l,role)])[0]
                if np.isfinite(rho): rhos.append(rho)
        print('per-expert total energy vs count Spearman mean/median/range',np.mean(rhos),np.median(rhos),min(rhos),max(rhos))
        # normalized per-event energy vs count
        rhoe=[]
        for l in range(40):
            for role in ROLES:
                e=em[(l,role)]/np.maximum(cm[(l,role)],1.0)
                rho=spearmanr(e,cm[(l,role)])[0]
                if np.isfinite(rho): rhoe.append(rho)
        print('per-event energy vs count Spearman mean/median',np.mean(rhoe),np.median(rhoe))
        rep['expert']={'gate_up_maxdiff':max(diffs),'counts_gate_up_maxdiff':max(cd),'counts_gate_down_maxdiff':max(cd2),
                       'count_min':float(allc.min()),'count_median':float(np.median(allc)),'count_max':float(allc.max()),
                       'count_cv':float(allc.std()/allc.mean()),
                       'energy_vs_count_rho_mean':float(np.mean(rhos)),'energy_vs_count_rho_median':float(np.median(rhos)),
                       'eper_event_vs_count_rho_mean':float(np.mean(rhoe))}
    # compare mixed vs wiki expert-level across all 30,720 expert-role-layer entries
    for n1,n2 in [('wiki','mixed'),('reasoning','codeinst'),('mixed','reasoning'),('mixed','codeinst')]:
        if n1 in loaded and n2 in loaded:
            e1,_=loaded[n1]; e2,_=loaded[n2]
            a=np.concatenate([e1[k] for k in KEYS]); b=np.concatenate([e2[k] for k in KEYS])
            rho=spearmanr(a,b)[0]
            top1=set(np.argsort(-a)[:200]); top2=set(np.argsort(-b)[:200])
            print(f'expert-level {n1} vs {n2}: rho={rho:.4f} top200_overlap={len(top1&top2)}/200')
            rep[f'expert_{n1}_vs_{n2}']={'spearman':float(rho),'top200_overlap':len(top1&top2)}
    # recipe alignment: quality vs small bpw per group
    types={}
    for label,p in [('quality','models/Facet/Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf'),
                    ('small','models/Facet/Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf')]:
        r=gguf.GGUFReader(str(ROOT/p)) if False else gguf.GGUFReader(str(ROOT/p))
        T={t.name:t for t in r.tensors}; bpws=[]
        for l,role in KEYS:
            t=T[f'blk.{l}.ffn_{role}_exps.weight']
            numel=int(np.prod([int(x) for x in t.shape]))
            bpws.append(t.n_bytes*8.0/numel)
        types[label]=np.array(bpws)
        role_bpw={role:float(np.mean([bpws[i] for i,k in enumerate(KEYS) if k[1]==role])) for role in ROLES}
        print(label,'role bpw',role_bpw)
        rep[label+'_role_bpw']=role_bpw
    if 'mixed' in loaded:
        # energy per group (total and rms) from mixed via gguf again? derive from loaded arrays: sum expert energy / count
        em,cm=loaded['mixed']
        tot=np.array([em[k].sum() for k in KEYS])
        rms=np.array([np.sqrt(em[k].sum()/(cm[k].sum()*({'gate':2048,'up':2048,'down':512}[k[1]]))) for k in KEYS])
        # rms dimension: gate/up 2048, down 512 (from earlier dims; confirm)
        for label in types:
            rho_t=spearmanr(tot,types[label])[0]; rho_r=spearmanr(rms,types[label])[0]
            print(f'mixed energy vs {label} bpw: total rho={rho_t:.3f}, rms rho={rho_r:.3f}')
            rep[f'mixed_energy_vs_{label}_bpw']={'total_rho':float(rho_t),'rms_rho':float(rho_r)}
    (PROXY/'group_energy_extra.json').write_text(json.dumps(rep,indent=2)+'\n')
if __name__=='__main__': main()
