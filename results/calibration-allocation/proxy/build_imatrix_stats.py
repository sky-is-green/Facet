#!/usr/bin/env python3
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,'/home/penis/Desktop/work/loom-scion-absorb/gguf-py')
import gguf

ROOT=Path('/home/penis/Desktop/work/facet-finish')
def load_stats(path):
    r=gguf.GGUFReader(str(path))
    T={t.name:t for t in r.tensors}
    out={}
    for key,path_im in [('wiki',ROOT/'sweep/inputs/imatrix.gguf'),('mixed',ROOT/'calibration/imatrix-mixed.gguf')]:
        pass
    return T

def extract(path):
    r=gguf.GGUFReader(str(path)); T={t.name:t for t in r.tensors}
    counts=[]; energy=[]
    for l in range(40):
        tc=T[f'blk.{l}.ffn_gate_exps.weight.counts']
        ti=T[f'blk.{l}.ffn_gate_exps.weight.in_sum2']
        c=np.asarray(tc.data,dtype=np.float32).reshape(-1)  # [256]
        # in_sum2 shape [2048, 256] -> sum dim0
        a=np.asarray(ti.data,dtype=np.float32)
        if a.shape[0]==256:
            s=a.sum(axis=1)
        elif a.shape[1]==256:
            s=a.sum(axis=0)
        else:
            s=a.reshape(256,-1).sum(axis=1)
        e=s/np.maximum(c,1.0)
        counts.append(c.tolist()); energy.append(e.tolist())
    return counts, energy

stats={}
for key,path in [('wiki',ROOT/'sweep/inputs/imatrix.gguf'),('mixed',ROOT/'calibration/imatrix-mixed.gguf')]:
    c,e=extract(path)
    stats[key]={'counts':c,'energy':e}
    print(key,'counts layer0 sum',sum(c[0]),'energy mean',np.mean(e).round(3))
(ROOT/'calibration/proxy/imatrix_stats.json').write_text(json.dumps(stats))
print('wrote imatrix_stats.json')
