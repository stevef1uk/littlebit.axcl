import argparse, json, math, time, zlib, bz2, lzma
from pathlib import Path
import numpy as np
from safetensors import safe_open

p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--output',default='weight_compression_results.json'); a=p.parse_args()
root=Path(a.checkpoint); index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
codecs={'DEFLATE-1':(lambda b:zlib.compress(b,1),zlib.decompress),'DEFLATE-6':(zlib.compress,zlib.decompress),'BZIP2':(bz2.compress,bz2.decompress),'LZMA-1':(lambda b:lzma.compress(b,preset=1),lzma.decompress)}
try:
 import lz4.frame as lz4
 codecs['LZ4']=(lz4.compress,lz4.decompress)
except ImportError: pass
try:
 import zstandard as zstd
 codecs['Zstd-1']=(zstd.ZstdCompressor(level=1).compress,zstd.ZstdDecompressor().decompress)
 codecs['Zstd-3']=(zstd.ZstdCompressor(level=3).compress,zstd.ZstdDecompressor().decompress)
except ImportError: pass

def pack(q):
 u=(q.astype(np.int16)&15).astype(np.uint8).ravel(); return (u[::2]|(u[1::2]<<4)).tobytes()
def planes(q):
 u=(q.astype(np.int16)&15).astype(np.uint8).ravel(); return b''.join(np.packbits((u>>k)&1,bitorder='little').tobytes() for k in range(4))
def unplanes(b,n):
 s=n//8; u=np.zeros(n,np.uint8)
 for k in range(4): u|=np.unpackbits(np.frombuffer(b[k*s:(k+1)*s],np.uint8),bitorder='little')<<k
 return (u[::2]|(u[1::2]<<4)).tobytes()
def rle(b):
 x=np.frombuffer(b,np.uint8); starts=np.r_[0,np.flatnonzero(x[1:]!=x[:-1])+1]; lengths=np.diff(np.r_[starts,len(x)]); out=bytearray()
 for start,length in zip(starts,lengths):
  while length>255: out.extend((255,int(x[start]))); length-=255
  out.extend((int(length),int(x[start])))
 return bytes(out)
def unrle(b):
 x=np.frombuffer(b,np.uint8); return np.repeat(x[1::2],x[::2]).tobytes()
codecs['RLE-byte']=(rle,unrle)
results=[]
for layer in (0,14,27):
 for proj in ('gate_proj','up_proj','down_proj','q_proj'):
  name=f'model.layers.{layer}.'+('self_attn.' if proj=='q_proj' else 'mlp.')+proj+'.weight'
  with safe_open(str(root/index[name]),framework='pt',device='cpu') as f:
   t=f.get_slice(name); shape=t.get_shape(); rows=min(512,shape[0]); start=(shape[0]-rows)//2; w=t[start:start+rows,:].float().numpy()
  g=w.reshape(-1,128); scale=np.maximum(np.max(np.abs(g),axis=1,keepdims=True)/7,1e-12); q=np.clip(np.rint(g/scale),-7,7).astype(np.int8); raw=pack(q); n=q.size; counts=np.bincount(q.ravel().astype(np.int16)+8,minlength=16); probs=counts[counts>0]/n; entropy=float(-np.sum(probs*np.log2(probs))); scale_bytes=scale.astype(np.float16).nbytes
  print(f'\n{name}: {n:,} weights, entropy {entropy:.3f} bits/weight',flush=True)
  for layout,data in [('packed',raw),('bitplanes',planes(q))]:
   for codec,(enc,dec) in codecs.items():
    if codec=='RLE-byte' and layout=='bitplanes': continue
    t0=time.perf_counter(); compressed=enc(data); ct=time.perf_counter()-t0
    times=[]
    for _ in range(3):
     t0=time.perf_counter(); restored=dec(compressed); restored=unplanes(restored,n) if layout=='bitplanes' else restored; times.append(time.perf_counter()-t0); assert restored==raw
    dt=float(np.median(times)); row=dict(tensor=name,shape=shape,sampled_rows=[start,start+rows],weights=n,counts=counts.tolist(),entropy_bits=entropy,layout=layout,codec=codec,raw_bytes=len(raw),compressed_bytes=len(compressed),scale_bytes=scale_bytes,ratio=len(raw)/len(compressed),ratio_including_scales=(len(raw)+scale_bytes)/(len(compressed)+scale_bytes),compression_seconds=ct,decompression_MBps=len(raw)/dt/1e6); results.append(row)
    print(f'{layout:10} {codec:12} {row["ratio"]:6.3f}x  decode {row["decompression_MBps"]:8.1f} MB/s',flush=True)
  Path(a.output).write_text(json.dumps(results,indent=2))
print('\nAggregate (weighted by bytes):')
for layout,codec in sorted(set((r['layout'],r['codec']) for r in results)):
 rs=[r for r in results if (r['layout'],r['codec'])==(layout,codec)]; raw=sum(r['raw_bytes'] for r in rs); comp=sum(r['compressed_bytes'] for r in rs); scales=sum(r['scale_bytes'] for r in rs); print(f'{layout:10} {codec:12} {raw/comp:.3f}x packed, {(raw+scales)/(comp+scales):.3f}x including scales')
