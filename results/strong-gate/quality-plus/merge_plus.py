#!/usr/bin/env python3
"""Create quality-plus: release quality body with gate/up routed experts
replaced by IQ3_XXS tensors from the F16-body quantization. All other fields
and tensors (including MTP and HC) are copied byte-for-byte from release quality."""
import os, sys, re
from pathlib import Path
sys.path.insert(0, '/home/penis/Desktop/work/loom-scion-absorb/gguf-py')
import gguf

release = Path('/home/penis/Desktop/work/facet-finish/models/Facet/Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf')
core = Path('/home/penis/Desktop/work/facet-finish/strong-gate/quality-plus/plus-core.gguf')
out = Path('/home/penis/Desktop/work/facet-finish/strong-gate/quality-plus/quality-plus-IQ3_XXS-gateup-down.gguf')
if out.exists():
    raise SystemExit(f'{out} already exists')
base = gguf.GGUFReader(str(release))
donor = {t.name: t for t in gguf.GGUFReader(str(core)).tensors}
pat = re.compile(r'^blk\.(?:[0-9]|[1-3][0-9])\.ffn_(gate|up)_exps\.weight$')  # trunk 0..39 only
w = gguf.GGUFWriter(str(out), 'qwen4exp', use_temp_file=True)
for key, f in base.fields.items():
    if key.startswith('GGUF.') or key == 'general.architecture':
        continue
    val = f.contents()
    if key == 'general.name':
        val = 'Facet-Qwen4-35B-A4B quality-plus (IQ3_XXS gate/up+down, Q6, F16 MTP, top-12)'
    sub = f.types[1] if len(f.types) > 1 else None
    w.add_key_value(key, val, f.types[0], sub)
nrep = 0; ncopy = 0
for t in base.tensors:
    if pat.match(t.name):
        d = donor.get(t.name)
        if d is None:
            raise SystemExit('donor missing ' + t.name)
        if gguf.GGMLQuantizationType(d.tensor_type) != gguf.GGMLQuantizationType.IQ3_XXS:
            raise SystemExit(f'unexpected donor type for {t.name}: {d.tensor_type}')
        w.add_tensor(t.name, d.data, raw_dtype=gguf.GGMLQuantizationType(d.tensor_type))
        nrep += 1
    else:
        if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            w.add_tensor(t.name, t.data)
        else:
            w.add_tensor(t.name, t.data, raw_dtype=gguf.GGMLQuantizationType(t.tensor_type))
        ncopy += 1
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print('wrote', out, 'size', out.stat().st_size, 'replaced', nrep, 'copied', ncopy)
