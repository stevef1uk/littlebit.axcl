#!/usr/bin/env python3
import argparse,json
from pathlib import Path
from safetensors import safe_open
import torch
p=argparse.ArgumentParser(); p.add_argument('source',type=Path); p.add_argument('output',type=Path); a=p.parse_args(); n='model.embed_tokens.weight'; s=a.source
f=json.loads((s/'model.safetensors.index.json').read_text())['weight_map'][n] if (s/'model.safetensors.index.json').exists() else 'model.safetensors'
with safe_open(str(s/f),framework='pt',device='cpu') as r: w=r.get_tensor(n)
assert w.dtype==torch.bfloat16 and tuple(w.shape) in ((152064,3584),(151936,896))
with a.output.open('xb') as o: o.write(w.contiguous().view(torch.uint16).numpy().tobytes())
print(a.output,a.output.stat().st_size)
