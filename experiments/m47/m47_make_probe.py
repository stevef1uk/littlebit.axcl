#!/usr/bin/env python3
"""Extract a four-layer Qwen3.5 probe, preserving original tensor bytes."""
import json, struct, re, shutil, hashlib, os
from pathlib import Path

src=Path('checkpoints/Qwen3.5-9B-GPTQ-marlin')
dst=Path('checkpoints/m47_qwen35_9b_4layer_probe')
assert not dst.exists(), f'Output already exists: {dst}'
c=json.loads((src/'config.json').read_text())
t=c['text_config']
assert c['model_type']=='qwen3_5' and t['num_hidden_layers']==32
assert t['hidden_size']==4096 and t['vocab_size']==248320
assert t['layer_types'][:4]==['linear_attention']*3+['full_attention']
idx=json.loads((src/'model.safetensors.index.json').read_text())['weight_map']
headers={}
for shard in sorted(set(idx.values())):
    with (src/shard).open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]
        headers[shard]=(8+n,json.loads(f.read(n)))
keep={}
for name,shard in idx.items():
    m=re.match(r'model\.language_model\.layers\.(\d+)\.',name)
    if m and int(m[1])>=4: continue
    keep[name]=shard
assert {int(m[1]) for name in keep if (m:=re.match(r'model\.language_model\.layers\.(\d+)\.',name))}==set(range(4))
# Preserve both head names and all vision/MTP tensors for compiler compatibility.
# Safetensors cannot alias two tensor names to the same byte range.
t['num_hidden_layers']=4
t['layer_types']=t['layer_types'][:4]
if 'num_hidden_layers' in c: c['num_hidden_layers']=4
if 'layer_types' in c: c['layer_types']=c['layer_types'][:4]
if 'max_window_layers' in t: t['max_window_layers']=min(4,t['max_window_layers'])
total=sum(headers[s][1][k]['data_offsets'][1]-headers[s][1][k]['data_offsets'][0] for k,s in keep.items())
print(f'Probe tensor payload: {total/2**30:.3f} GiB',flush=True)
assert shutil.disk_usage(src).free>total+2*2**30, 'Insufficient free space for extraction plus 2 GiB reserve'
tmp=dst.with_name(dst.name+'.partial')
assert not tmp.exists(), f'Inspect existing partial output: {tmp}'
tmp.mkdir()
newmap={}; manifest={}
for shard in sorted(set(keep.values())):
    names=[k for k,s in keep.items() if s==shard]
    base,header=headers[shard]
    names.sort(key=lambda k:header[k]['data_offsets'][0])
    outhead={'__metadata__':{'format':'pt'}}; offset=0
    for k in names:
        v=header[k]; a,b=v['data_offsets']; size=b-a
        outhead[k]={'dtype':v['dtype'],'shape':v['shape'],'data_offsets':[offset,offset+size]}
        offset+=size; newmap[k]=shard
    raw=json.dumps(outhead,separators=(',',':')).encode(); raw+=b' '*((-len(raw))%8)
    with (src/shard).open('rb') as fi,(tmp/shard).open('wb') as fo:
        fo.write(struct.pack('<Q',len(raw))); fo.write(raw)
        for k in names:
            a,b=header[k]['data_offsets']; fi.seek(base+a); remaining=b-a; h=hashlib.sha256()
            while remaining:
                chunk=fi.read(min(8*1024**2,remaining))
                if not chunk: raise EOFError(k)
                fo.write(chunk); h.update(chunk); remaining-=len(chunk)
            manifest[k]=h.hexdigest()
    print('Copied',shard,len(names),'tensors',flush=True)
    with (tmp/shard).open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]; hh=json.loads(f.read(n))
        for k in names:
            a,b=hh[k]['data_offsets']; f.seek(8+n+a); remaining=b-a; h=hashlib.sha256()
            while remaining:
                chunk=f.read(min(8*1024**2,remaining))
                if not chunk: raise EOFError(k)
                h.update(chunk); remaining-=len(chunk)
            assert h.hexdigest()==manifest[k],k
    print('Verified',shard,flush=True)
for p in src.iterdir():
    if p.is_file() and p.suffix!='.safetensors' and p.name not in ('config.json','model.safetensors.index.json'):
        shutil.copy2(p,tmp/p.name)
(tmp/'config.json').write_text(json.dumps(c,indent=2)+'\n')
(tmp/'model.safetensors.index.json').write_text(json.dumps({'metadata':{'total_size':total},'weight_map':newmap},indent=2)+'\n')
(tmp/'probe_tensor_sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
(tmp/'PROBE_ONLY.txt').write_text('Four-layer structural probe, not a usable language model. Original vocabulary, vision, MTP and both head names retained. Compiler compatibility unverified.\n')
os.rename(tmp,dst)
print('PASS',dst,flush=True)
