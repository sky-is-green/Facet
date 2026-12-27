#!/usr/bin/env python3
"""Group-level activation-energy sensitivity matrix for the 120 routed-expert tensors."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, kendalltau
sys.path.insert(0,'/home/penis/Desktop/work/loom-scion-absorb/gguf-py')
import gguf

ROOT=Path('/home/penis/Desktop/work/facet-finish')
CAL=ROOT/'calibration'; PROXY=CAL/'proxy'
SOURCES={
 'wiki': ROOT/'sweep/inputs/imatrix.gguf',
 'mixed': CAL/'imatrix-mixed.gguf',
 'reasoning': PROXY/'imatrix-reasoning.gguf',
 'codeinst': PROXY/'imatrix-codeinst.gguf',
}
ROLES=['gate','up','down']

def load_source(path):
    r=gguf.GGUFReader(str(path)); T={t.name:t for t in r.tensors}
    out=[]
    for l in range(40):
        for role in ROLES:
            base=f'blk.{l}.ffn_{role}_exps.weight'
            t2=T[base+'.in_sum2']; tc=T[base+'.counts']
            a=np.asarray(t2.data,dtype=np.float64)
            c=np.asarray(tc.data,dtype=np.float64).reshape(-1)
            if a.shape[0]==256: # experts x dim
                D=a.shape[1]
            elif a.shape[1]==256:
                a=a.T; D=a.shape[0]
            else:
                raise RuntimeError(f'{base} shape {a.shape}')
            ctot=float(c.sum())
            etot=float(a.sum())
            # per-expert energy summed across dims
            per_exp=a.sum(axis=1)
            # normalize per-event RMS activation
            rms=float(np.sqrt(etot/max(ctot*D,1e-30)))
            e_per_event=etot/max(ctot,1.0)
            out.append({'layer':l,'role':role,'tensor':base,'dim':D,
                        'energy_total':etot,'count_total':ctot,
                        'energy_per_event':e_per_event,'rms_activation':rms,
                        'per_expert_energy':per_exp.tolist()})
    return out

def rank(v):
    # average ranks 1..n
    order=np.argsort(v,kind='mergesort')
    ranks=np.empty(len(v),dtype=float)
    sorted_v=v[order]
    i=0
    while i<len(v):
        j=i+1
        while j<len(v) and sorted_v[j]==sorted_v[i]: j+=1
        ranks[order[i:j]]=(i+j-1)/2.0+1.0
        i=j
    return ranks

def top_overlap(a,b,k):
    topa=set(np.argsort(-a)[:k]); topb=set(np.argsort(-b)[:k])
    return len(topa&topb), k

def main():
    sources={}
    for name,path in SOURCES.items():
        if path.exists() and path.stat().st_size>1e6:
            try:
                sources[name]=load_source(path)
                print(f'loaded {name}: {path} ({path.stat().st_size} bytes)')
            except Exception as e:
                print(f'FAILED load {name}: {e}')
        else:
            print(f'skipped {name} (missing)')
    if not sources: raise SystemExit('no sources')
    names=list(sources)
    # build arrays keyed by (layer,role)
    keys=[(l,role) for l in range(40) for role in ROLES]
    arrays={}
    for name,rows in sources.items():
        d={r['tensor']:r for r in rows}
        arrays[name]={
            'energy_total':np.array([d[f'blk.{l}.ffn_{role}_exps.weight']['energy_total'] for l,role in keys]),
            'energy_per_event':np.array([d[f'blk.{l}.ffn_{role}_exps.weight']['energy_per_event'] for l,role in keys]),
            'rms_activation':np.array([d[f'blk.{l}.ffn_{role}_exps.weight']['rms_activation'] for l,role in keys]),
            'count_total':np.array([d[f'blk.{l}.ffn_{role}_exps.weight']['count_total'] for l,role in keys]),
        }
        # normalized shares
        for m in ['energy_total','energy_per_event','rms_activation']:
            a=arrays[name][m]
            arrays[name]['share_'+m]=a/a.sum()
        # role-normalized shares
        for m in ['energy_total','energy_per_event','rms_activation']:
            a=arrays[name][m]
            sh=np.zeros_like(a)
            for role in ROLES:
                idx=[i for i,(l,r) in enumerate(keys) if r==role]
                sh[idx]=a[idx]/a[idx].sum()
            arrays[name]['role_share_'+m]=sh
    # persistence
    report={'sources':names,'n_groups':120,'metrics':{}}
    metrics=['energy_total','energy_per_event','rms_activation']
    for m in metrics:
        report['metrics'][m]={}
        print('\n=== metric',m)
        for i,n1 in enumerate(names):
            for n2 in names[i+1:]:
                a=arrays[n1][m]; b=arrays[n2][m]
                rho,p=spearmanr(a,b); tau,_=kendalltau(a,b)
                ov12=top_overlap(a,b,12); ov24=top_overlap(a,b,24); ov40=top_overlap(a,b,40)
                # per-role correlations
                pr={}
                for role in ROLES:
                    idx=[j for j,(l,r) in enumerate(keys) if r==role]
                    pr[role]=round(float(spearmanr(a[idx],b[idx])[0]),4)
                # normalized rank shift > 20 positions
                ra=rank(a); rb=rank(b); shift=np.abs(ra-rb)
                big=int((shift>20).sum())
                res={'spearman':round(float(rho),4),'kendall':round(float(tau),4),
                     'top12_overlap':ov12[0],'top24_overlap':ov24[0],'top40_overlap':ov40[0],
                     'role_spearman':pr,'n_rank_shift_gt20':big,'max_rank_shift':round(float(shift.max()),1)}
                report['metrics'][m][f'{n1}_vs_{n2}']=res
                print(f"{n1:9s} vs {n2:9s}: rho={rho:.3f} tau={tau:.3f} top12={ov12[0]}/12 top24={ov24[0]}/24 top40={ov40[0]}/40 roles={pr} shift>20={big} max={shift.max():.0f}")
                if n1=='mixed' and n2=='wiki':
                    # biggest movers mixed up vs wiki
                    up=np.argsort(rb-ra)[-10:][::-1]; down=np.argsort(rb-ra)[:10]
                    res['mixed_rank_up']=[{'layer':keys[j][0],'role':keys[j][1],'rank_wiki':float(rb[j]),'rank_mixed':float(ra[j])} for j in up]
                    res['mixed_rank_down']=[{'layer':keys[j][0],'role':keys[j][1],'rank_wiki':float(rb[j]),'rank_mixed':float(ra[j])} for j in down]
                    print('  mixed rank up (vs wiki):',[(keys[j][0],keys[j][1],int(rb[j]),int(ra[j])) for j in up[:6]])
                    print('  mixed rank down:',[(keys[j][0],keys[j][1],int(rb[j]),int(ra[j])) for j in down[:6]])
    # frequency comparison for mixed
    if 'mixed' in arrays:
        print('\n=== mixed energy vs routing frequency')
        freq=arrays['mixed']['count_total']
        report['mixed_vs_frequency']={}
        for m in metrics:
            rho,p=spearmanr(arrays['mixed'][m],freq)
            # top overlaps
            ov12=top_overlap(arrays['mixed'][m],freq,12)[0]
            pr={}
            for role in ROLES:
                idx=[j for j,(l,r) in enumerate(keys) if r==role]
                pr[role]=round(float(spearmanr(arrays['mixed'][m][idx],freq[idx])[0]),4)
            report['mixed_vs_frequency'][m]={'spearman':round(float(rho),4),'top12_overlap':ov12,'role_spearman':pr}
            print(f" mixed {m:17s} vs count_total: rho={rho:.3f} top12={ov12}/12 roles={pr}")
        # frequency varies across layers? show min/max
        print(' frequency per group min/max',freq.min(),freq.max(),'unique layers/roles count',len(set(freq)))
    # role summaries and uniformity
    print('\n=== role summaries (mixed)')
    report['role_summary']={}
    for name in names:
        report['role_summary'][name]={}
        for role in ROLES:
            idx=[j for j,(l,r) in enumerate(keys) if r==role]
            vals={m:float(arrays[name][m][idx].mean()) for m in metrics}
            cv={m:float(arrays[name][m][idx].std()/max(arrays[name][m][idx].mean(),1e-30)) for m in metrics}
            report['role_summary'][name][role]={'mean':vals,'cv':cv}
            print(f" {name:9s} {role:4s} mean_total={vals['energy_total']:.3e} mean_eper={vals['energy_per_event']:.2f} mean_rms={vals['rms_activation']:.3f} CV_total={cv['energy_total']:.3f} CV_rms={cv['rms_activation']:.3f}")
    # top groups by mixed rms and total
    if 'mixed' in arrays:
        print('\nTop 12 groups mixed rms_activation:')
        for j in np.argsort(-arrays['mixed']['rms_activation'])[:12]:
            print(f"  L{keys[j][0]:02d} {keys[j][1]:4s} rms={arrays['mixed']['rms_activation'][j]:.3f} total_share={arrays['mixed']['energy_total'][j]/arrays['mixed']['energy_total'].sum():.4f} freq={freq[j]:.0f}")
        print('\nTop 12 groups mixed energy_total:')
        for j in np.argsort(-arrays['mixed']['energy_total'])[:12]:
            print(f"  L{keys[j][0]:02d} {keys[j][1]:4s} rms={arrays['mixed']['rms_activation'][j]:.3f} total_share={arrays['mixed']['energy_total'][j]/arrays['mixed']['energy_total'].sum():.4f} freq={freq[j]:.0f}")
        # save per-group table
        lines=['layer\trole\ttensor\t'+'\t'.join(f'{n}_{m}' for n in names for m in metrics)]
        for j,(l,role) in enumerate(keys):
            row=[str(l),role,f'blk.{l}.ffn_{role}_exps.weight']
            for n in names:
                for m in metrics: row.append(f'{arrays[n][m][j]:.8g}')
            lines.append('\t'.join(row))
        (PROXY/'group_energy_matrix.tsv').write_text('\n'.join(lines)+'\n')
    (PROXY/'group_energy_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('\nwrote group_energy_matrix.tsv group_energy_report.json')

if __name__=='__main__': main()
