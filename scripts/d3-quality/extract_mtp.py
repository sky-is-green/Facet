#!/usr/bin/env python3
"""Extract official blk.40.* MTP head (F16) from the previous-quality release
body into a metadata-complete GGUF; D3's pure Q4_K head was quantized from
this extraction (see docs/method.md section 5)."""
import sys
from pathlib import Path
sys.path.insert(0, '/home/penis/Desktop/work/loom-scion-absorb/gguf-py')
import gguf
src = gguf.GGUFReader('/home/penis/Desktop/work/facet-finish/models/Facet/Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf')
out = '/home/penis/Desktop/work/facet-capability/mtp/mtp-head-f16.gguf'
w = gguf.GGUFWriter(out, 'qwen4exp', use_temp_file=True)
for key, f in src.fields.items():
    if key.startswith('GGUF.') or key == 'general.architecture':
        continue
    sub = f.types[1] if len(f.types) > 1 else None
    w.add_key_value(key, f.contents(), f.types[0], sub)
n = 0
for t in src.tensors:
    if not t.name.startswith('blk.40.'):
        continue
    qt = gguf.GGMLQuantizationType(t.tensor_type)
    if qt in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
        w.add_tensor(t.name, t.data)
    else:
        w.add_tensor(t.name, t.data, raw_dtype=qt)
    n += 1
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print('wrote', out, 'tensors', n, 'bytes', Path(out).stat().st_size)
