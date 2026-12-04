"""M52A: static within-layer shared gate/up encoder, matched payload controls."""
import argparse,json,time
from pathlib import Path
import torch
import torch.nn.functional as F
from m50d_screen import activation,mlp,metrics,q4,safe_open
from m50n_shared import basis

ROOT=Path('checkpoints/Qwen2.5-Coder-14B-Instruct')

def factors(ws,r,shared,scale,seed=42):
    weighted=[w*scale for w in ws]
    common=basis(weighted,r,seed) if shared else None
    result=[]
    for i,w in enumerate(weighted):
        b=common if shared else basis([w],r,seed+i)
        result.append(((w@b.T).contiguous(),(b/scale).contiguous()))
    return result

def payload(r,shared,m=13824,n=5120):
    return (2*m*r+(1 if shared else 2)*n*r)*33//64

def evaluate(x,fs,down,shared):
    def chunk(t):
        z=F.linear(t,fs[0][1]); g=F.linear(z,fs[0][0]); u=F.linear(z if shared else F.linear(t,fs[1][1]),fs[1][0]); return F.linear(F.silu(g)*u,down)
    return torch.cat([chunk(t) for t in x.split(128)])

def self_test():
    torch.manual_seed(42); b=torch.randn(8,32); ws=[torch.randn(16,8)@b for _ in range(2)]; x=torch.randn(64,32); d=torch.randn(32,16); s=torch.rand(32)+0.1
    fs=factors(ws,8,True,s)
    assert torch.allclose(fs[0][1],fs[1][1]); assert all((w-a@v).norm()/w.norm()<1e-4 for w,(a,v) in zip(ws,fs))
    assert torch.allclose(evaluate(x,fs,d,True),F.linear(F.silu(F.linear(x,ws[0]))*F.linear(x,ws[1]),d),rtol=0.002,atol=0.02)
    assert payload(2048,True)<payload(2048,False)
    print('SELF TEST PASS')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--layers',nargs='+',type=int,default=[4,6,27,42]); p.add_argument('--ranks',nargs='+',type=int,default=[1024,1536,2048]); p.add_argument('--output',default='experiments/m52/m52a.json'); a=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    if a.self_test: self_test(); return
    assert all(128<=r<=5120 and r%128==0 for r in a.ranks)
    out=Path(a.output); assert not out.exists(),out; out.parent.mkdir(parents=True,exist_ok=True)
    paths={l:Path(f'training/activations/layer_{l:02d}/real_coding_v1/test.pt') for l in a.layers}
    for path in paths.values():
        if not path.is_file(): raise FileNotFoundError(path)
    idx=json.loads((ROOT/'model.safetensors.index.json').read_text())['weight_map']; rows=[]
    for l,path in paths.items():
        start=time.monotonic(); x=activation(torch.load(path,map_location='cpu',weights_only=True)); assert x.shape==(4096,5120); x=x.float().cuda(); cal,ev=x[:2048],x[2048:]; scale=cal.square().mean(0).sqrt(); scale=scale.clamp_min(scale.mean()*0.01)
        ws=[]
        for branch in ('gate','up','down'):
            name=f'model.layers.{l}.mlp.{branch}_proj.weight'
            with safe_open(ROOT/idx[name],framework='pt',device='cpu') as f: ws.append(f.get_tensor(name).to(device='cuda',dtype=torch.float32))
        y=torch.cat([mlp(t,ws) for t in ev.split(128)]); qw=[q4(w) for w in ws]; dense=metrics(torch.cat([mlp(t,qw) for t in ev.split(128)]),y); qd=qw[2]; del qw
        row={'layer':l,'dense_int4':dense,'configs':[]}; print('Layer',l,'dense',dense,flush=True)
        for r in a.ranks:
            for shared in (True,False):
                rank=r if shared else (r*(2*13824+5120)//(2*(13824+5120))//128)*128
                if rank==0: continue
                fs=factors(ws[:2],rank,shared,scale); qfs=[(q4(u),q4(v)) for u,v in fs]; size=payload(rank,shared)+13824*5120*33//64
                result={'shared':shared,'rank':rank,'target_shared_rank':r,'mlp_payload_bytes':size,'mlp_reduction':1-size/109486080,'fp32':metrics(evaluate(ev,fs,ws[2],shared),y),'int4':metrics(evaluate(ev,qfs,qd,shared),y)}
                row['configs'].append(result); print(result,flush=True); del fs,qfs
        row['seconds']=time.monotonic()-start; rows.append(row); tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(rows,indent=2)); tmp.replace(out); del ws,x,cal,ev,y,qd,scale; torch.cuda.empty_cache()
if __name__=='__main__':
    with torch.inference_mode(): main()
