"""M50D: randomized truncated SVD screening, no training or model export."""
import argparse, json, time, sys
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors import safe_open

def q4(w):
    assert w.shape[1]%128==0
    g=w.reshape(w.shape[0],-1,128)
    s=(g.abs().amax(-1,keepdim=True)/7).clamp_min(1e-7).half().float()
    return ((g/s).round().clamp(-7,7)*s).reshape_as(w)

def activation(obj):
    if isinstance(obj,torch.Tensor):
        if obj.ndim==2 and obj.shape[1]==5120: return obj
    if isinstance(obj,dict):
        matches=[(k,v) for k,v in obj.items() if isinstance(v,torch.Tensor) and v.ndim==2 and v.shape[1]==5120]
        if len(matches)==1: return matches[0][1]
        raise ValueError(f'Ambiguous activation dictionary: {[(k,getattr(v,"shape",type(v))) for k,v in obj.items()]}')
    raise ValueError(f'Unsupported activation format: {type(obj)}')

def mlp(x,ws):
    return F.linear(F.silu(F.linear(x,ws[0]))*F.linear(x,ws[1]),ws[2])

def fact_mlp(x,fs):
    def p(x,f): return F.linear(F.linear(x,f[1]),f[0])
    return p(F.silu(p(x,fs[0]))*p(x,fs[1]),fs[2])

def metrics(y,ref):
    assert y.shape==ref.shape and torch.isfinite(y).all() and torch.isfinite(ref).all()
    return {'relative_l2':float((y-ref).norm()/ref.norm()),'cosine':float(F.cosine_similarity(y.flatten(),ref.flatten(),dim=0)), 'mean_token_relative_l2':float(((y-ref).norm(dim=1)/ref.norm(dim=1).clamp_min(1e-12)).mean())}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--layers',nargs='+',type=int,default=[4,6,27,42]); p.add_argument('--output',default='experiments/m50/results.json'); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    torch.manual_seed(42); torch.backends.cuda.matmul.allow_tf32=False
    if a.self_test:
        w=torch.randn(128,128); assert q4(w).shape==w.shape; assert torch.equal(q4(torch.zeros_like(w)),torch.zeros_like(w)); x=torch.randn(4,128); ws=[w,w,w]; fs=[(w,torch.eye(128))]*3; assert torch.allclose(mlp(x,ws),fact_mlp(x,fs)); assert metrics(x,x)['relative_l2']==0; print('SELF TEST PASS'); return
    sys.path.insert(0,str(Path.cwd())); from runtime.compact_mlp import CompactMLP
    root=Path('checkpoints/Qwen2.5-Coder-14B-Instruct'); index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']; out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists(): raise FileExistsError(out)
    results=[]; device='cuda'; ranks=[1024,1536,2048]
    for layer in a.layers:
        start=time.monotonic(); print(f'Layer {layer}: loading',flush=True)
        x=activation(torch.load(f'training/activations/layer_{layer:02d}/real_coding_v1/test.pt',map_location='cpu',weights_only=True)).float().to(device); assert x.shape==(4096,5120)
        ws=[]
        for branch in ['gate','up','down']:
            name=f'model.layers.{layer}.mlp.{branch}_proj.weight'
            with safe_open(root/index[name],framework='pt',device='cpu') as f: ws.append(f.get_tensor(name).to(device=device,dtype=torch.float32))
        def batched(fn): return torch.cat([fn(t) for t in x.split(128)])
        ref=batched(lambda t:mlp(t,ws)); row={'layer':layer,'tokens':len(x),'reference':'FP32 arithmetic on original BF16 weights'}
        qs=[q4(w) for w in ws]; row['dense_int4']=metrics(batched(lambda t:mlp(t,qs)),ref); del qs
        compact=CompactMLP(f'models/littlebit_compact_v1/layer_{layer:02d}',device=device); row['littlebit_v1']=metrics(batched(compact.forward_fp32),ref); del compact
        print('Baselines',row,flush=True)
        decomps=[]
        for branch,w in zip(['gate','up','down'],ws):
            print(f'Layer {layer}: randomized SVD {branch}',flush=True)
            u,s,v=torch.svd_lowrank(w,q=2176,niter=2); decomps.append((u,s,v))
        row['ranks']={}
        for r in ranks:
            fs=[]
            for u,s,v in decomps:
                scale=s[:r].sqrt(); fs.append((q4((u[:,:r]*scale).contiguous()),q4((v[:,:r]*scale).T.contiguous())))
            m=metrics(batched(lambda t:fact_mlp(t,fs)),ref); m['mlp_payload_bytes']=3*r*(5120+13824)* (128//2+2)//128; row['ranks'][str(r)]=m; del fs
            print(f'Layer {layer} rank {r}: {m}',flush=True)
        row['seconds']=time.monotonic()-start; results.append(row); tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(results,indent=2)); tmp.replace(out)
        del x,ws,ref,decomps,u,s,v,w; torch.cuda.empty_cache()
        print(f'Layer {layer} saved in {row["seconds"]:.1f}s',flush=True)
if __name__=='__main__':
    with torch.inference_mode(): main()
