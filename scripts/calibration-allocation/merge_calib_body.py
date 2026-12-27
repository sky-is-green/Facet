#!/usr/bin/env python3
"""Replace release-quality tensors with same-named/same-type tensors from a
new core quantized with the mixed calibration imatrix. MTP and differing HC
tensors are kept from release quality."""
import sys, re
from pathlib import Path
sys.path.insert(0, '/home/penis/Desktop/work/loom-scion-absorb/gguf-py')
import gguf
release=Path('/home/penis/Desktop/work/facet-finish/models/Facet/Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf')
core=Path('/home/penis/Desktop/work/facet-finish/calibration/newqual-core.gguf')
out=Path('/home/penis/Desktop/work/facet-finish/calibration/quality-calibmix.gguf')
rb=gguf.GGUFReader(str(release)); rc={t.name:t for t in gguf.GGUFReader(str(core)).tensors}
w=gguf.GGUFWriter(str(out),'qwen4exp',use_temp_file=True)
for key,f in rb.fields.items():
    if key.startswith('GGUF.') or key=='general.architecture': continue
    val=f.contents(); sub=f.types[1] if len(f.types)>1 else None
    if key=='general.name': val='Facet-Qwen4-35B-A4B quality-calibmix (IQ2_S/IQ3_XXS, mixed imatrix)'
    w.add_key_value(key,val,f.types[0],sub)
nrep=nskip=0
for t in rb.tensors:
    d=rc.get(t.name)
    if d is not None and int(d.tensor_type)==int(t.tensor_type) and tuple(d.shape)==tuple(t.shape) and int(d.n_bytes)==int(t.n_bytes) and not t.name.startswith('blk.40.'):
        w.add_tensor(t.name,d.data,raw_dtype=gguf.GGMLQuantizationType(d.tensor_type))
        nrep+=1
    else:
        if t.name.startswith('blk.40.'): nskip+=1
        elif d is not None: nskip+=1
        if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            w.add_tensor(t.name,t.data)
        else:
            w.add_tensor(t.name,t.data,raw_dtype=gguf.GGMLQuantizationType(t.tensor_type))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print('wrote',out,'replaced',nrep,'kept_release',nskip)
