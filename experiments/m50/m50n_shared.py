"""M50N-A: shared right bases vs equal-budget independent bases; GPU screen."""
import argparse,json,time
from pathlib import Path
import torch
import torch.nn.functional as F
from m50d_screen import activation,mlp,metrics,q4,safe_open

ROOT=Path('checkpoints/Qwen2.5-Coder-14B-Instruct')

def basis(ws,r,seed):
    # Randomized range finder on vertically stacked W, without materializing stack.
    g=torch.Generator(device=ws[0].device).manual_seed(seed)
    n=ws[0].shape[1]; k=min(n,r+64)
    z=sum((w.T @ torch.randn(w.shape[0],k,device=w.device,generator=g) for w in ws))
    q=torch.linalg.qr(z,mode='reduced').Q
    # One power iteration; orthogonalize before small eigensolve.
    q=torch.linalg.qr(sum(w.T@(w@q) for w in ws),mode='reduced').Q
    cov=sum((w@q).T@(w@q) for w in ws)
    _,v=torch.linalg.eigh(cov)
    return (q@v[:,-r:]).T.contiguous()

def factors(ws,r,shared,seed):
    b=basis(ws,r,seed) if shared else None
    result=[]
    for i,w in enumerate(ws):
        bi=b if shared else basis([w],r,seed+i)
        result.append((w@bi.T,bi))
    return result

def count(m,n,r,g,shared):
    return (g*m*r+(1 if shared else g)*r*n)*33//64

def run(x,fs):
    def proj(t,p): return F.linear(F.linear(t,p[1]),p[0])
    return torch.cat([proj(F.silu(proj(t,fs[0]))*proj(t,fs[1]),fs[2]) for t in x.split(128)])

def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--rank',type=int,default=2048); p.add_argument('--pairs',nargs='+',default=['4,5','26,27','41,42']); p.add_argument('--output',default='experiments/m50/m50n.json'); a=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    if a.self_test:
        torch.manual_seed(42); b=torch.randn(8,32); ws=[torch.randn(16,8)@b for _ in range(2)]
        fs=factors(ws,8,True,42)
        assert fs[0][1] is fs[1][1]
        assert all(torch.linalg.norm(w-u@v)/torch.linalg.norm(w)<1e-4 for w,(u,v) in zip(ws,fs))
        assert count(13824,5120,2048,2,True)<count(13824,5120,2048,2,False)
        print('SELF TEST PASS'); return
    assert a.rank%128==0 and 128<=a.rank<=5120
    pairs=[tuple(map(int,s.split(','))) for s in a.pairs]; assert all(len(s)==2 and len(set(s))==2 for s in pairs)
    out=Path(a.output); assert not out.exists(),out
    paths={l:Path(f'training/activations/layer_{l:02d}/real_coding_v1/test.pt') for pair in pairs for l in pair}
    for path in paths.values():
        if not path.is_file(): raise FileNotFoundError(path)
    idx=json.loads((ROOT/'model.safetensors.index.json').read_text())['weight_map']; rows=[]
    for pair in pairs:
        start=time.monotonic(); print('Pair',pair,flush=True)
        ws=[[],[]]; xs=[]
        for i,l in enumerate(pair):
            x=activation(torch.load(paths[l],map_location='cpu',weights_only=True)); assert x.shape==(4096,5120); xs.append(x[2048:].float().cuda())
            for branch in ('gate','up','down'):
                name=f'model.layers.{l}.mlp.{branch}_proj.weight'
                with safe_open(ROOT/idx[name],framework='pt',device='cpu') as f: ws[i].append(f.get_tensor(name).to(device='cuda',dtype=torch.float32))
        refs=[torch.cat([mlp(t,w) for t in x.split(128)]) for x,w in zip(xs,ws)]
        row={'layers':pair,'dense_int4':[],'configs':{}}
        for x,w,y in zip(xs,ws,refs):
            qw=[q4(v) for v in w]; row['dense_int4'].append(metrics(torch.cat([mlp(t,qw) for t in x.split(128)]),y)); del qw
        for shared in (True,False):
            fs=[[],[]]; ranks=[]; total=0
            for j in range(3):
                w=[v[j] for v in ws]; m,n=w[0].shape
                r=a.rank if shared else (a.rank*(2*m+n)//(2*(m+n))//128)*128
                ranks.append(r); total+=count(m,n,r,2,shared)
                for i,f in enumerate(factors(w,r,shared,42+j*10)): fs[i].append(f)
            result={'ranks':ranks,'payload_bytes':total,'layers':[]}
            for x,f,y in zip(xs,fs,refs):
                qf=[(q4(u),q4(v)) for u,v in f]
                result['layers'].append({'fp32':metrics(run(x,f),y),'int4':metrics(run(x,qf),y)}); del qf
            row['configs']['shared' if shared else 'independent']=result; print(result,flush=True); del fs
        row['seconds']=time.monotonic()-start; rows.append(row); tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(rows,indent=2)); tmp.replace(out); del ws,xs,refs; torch.cuda.empty_cache()
if __name__=='__main__':
    with torch.inference_mode(): main()
