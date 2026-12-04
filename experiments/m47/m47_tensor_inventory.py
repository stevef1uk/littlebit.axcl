#!/usr/bin/env python3
"""Read remote safetensors headers only; never download full shards."""
import json, struct, urllib.request, re
BASE='https://huggingface.co/wizardeur/Qwen3.5-9B-GPTQ-marlin/resolve/main/'
def fetch_range(url,start,end):
    req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
    with urllib.request.urlopen(req,timeout=60) as r:
        expected=f'bytes {start}-{end}/'
        if r.status!=206 or not r.headers.get('Content-Range','').startswith(expected):
            raise RuntimeError(f'Range not honoured: {r.status} {r.headers.get("Content-Range")}')
        data=r.read(end-start+2)
        if len(data)!=end-start+1: raise RuntimeError('Incorrect range length')
        return data
with urllib.request.urlopen(BASE+'model.safetensors.index.json',timeout=60) as r:
    index=json.load(r)['weight_map']
rows=[]
for shard in sorted(set(index.values())):
    url=BASE+shard
    n=struct.unpack('<Q',fetch_range(url,0,7))[0]
    if not 0<n<=16*1024*1024: raise RuntimeError(f'Unexpected header size {n}')
    header=json.loads(fetch_range(url,8,7+n))
    print('HEADER PASS',shard,n,flush=True)
    for name,t in header.items():
        if name=='__metadata__': continue
        a,b=t['data_offsets']
        rows.append(dict(name=name,shard=shard,dtype=t['dtype'],shape=t['shape'],offset=8+n+a,bytes=b-a))
assert set(index)=={r['name'] for r in rows}, 'Index/header mismatch'
groups={}
for r in rows:
    name=r['name']; m=re.match(r'model\.language_model\.layers\.(\d+)\.',name)
    group=('layer_'+m[1]) if m else ('vision' if name.startswith('model.visual.') else 'mtp' if name.startswith('mtp.') else name)
    groups[group]=groups.get(group,0)+r['bytes']
for k,v in sorted(groups.items()): print(f'{k:60s} {v/2**20:10.3f} MiB')
print('\nRepresentative tensors:')
for r in rows:
    if re.match(r'model\.language_model\.layers\.(0|3)\.',r['name']): print(r['name'],r['dtype'],r['shape'])
with open('m47_tensor_inventory.json','w') as f: json.dump(rows,f,indent=2)
print('Saved m47_tensor_inventory.json; no weight payload downloaded.')
