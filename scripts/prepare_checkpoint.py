#!/usr/bin/env python3
"""M31 RTN conversion; run inside the PyTorch build container."""
import argparse,json,shutil,re
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file
p=argparse.ArgumentParser(); p.add_argument('source',type=Path); p.add_argument('destination',type=Path); a=p.parse_args()
src,dst=a.source,a.destination
assert not dst.exists(), 'Destination already exists'
c=json.loads((src/'config.json').read_text()); assert (c['num_hidden_layers'],c['hidden_size'],c['vocab_size'])==(28,3584,152064)
idx=json.loads((src/'model.safetensors.index.json').read_text())['weight_map']; torch.set_num_threads(8)
def pack(x):
    x=x.to(torch.int64).contiguous().reshape(*x.shape[:-1],-1,8)
    return ((x&15) << (torch.arange(8)*4)).sum(-1).int()
out={}
for name in sorted(idx):
    layer=re.match(r'model\.layers\.(\d+)\.',name)
    if not layer and name not in ('model.embed_tokens.weight','model.norm.weight','lm_head.weight'): continue
    with safe_open(str(src/idx[name]),framework='pt',device='cpu') as f: w=f.get_tensor(name)
    if layer and w.ndim==2 and name.endswith('.weight'):
        n,k=w.shape; assert k%128==0 and n%8==0
        x=w.float().reshape(n,k//128,128); scales=(x.abs().amax(-1)/7).clamp_min(1e-7).half()
        q=(torch.round(x/scales.float().unsqueeze(-1)).clamp(-8,7).int()+8).reshape(n,k)
        qw=pack(q).T.contiguous(); assert torch.equal(((qw.T.long().unsqueeze(-1)>>(torch.arange(8)*4))&15).reshape(n,k),q.long())
        prefix=name[:-7]; out.update({prefix+'.'+s:t for s,t in dict(qweight=qw,qzeros=pack(torch.full((k//128,n),7,dtype=torch.int32)),scales=scales.T.contiguous(),g_idx=torch.arange(k,dtype=torch.int32)//128).items()})
    else: out[name]=w.half().contiguous()
    print(name,flush=True)
c.update(torch_dtype='float16',max_window_layers=28,quantization_config=dict(bits=4,group_size=128,desc_act=False,sym=True,quant_method='gptq'))
dst.mkdir(); save_file(out,str(dst/'model.safetensors'),metadata={'format':'pt'}); (dst/'config.json').write_text(json.dumps(c,indent=2))
for n in ('tokenizer.json','tokenizer_config.json','generation_config.json','vocab.json','merges.txt','LICENSE'):
    if (src/n).exists(): shutil.copy2(src/n,dst/n)
print('PASS: packed round trips; quality not established')
