"""Bounded GPU encoder-only retry; original checkpoint read-only."""
import argparse,json,time,resource
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors import safe_open

def metrics(y,r):
    return dict(relative_l2=((y-r).norm()/r.norm().clamp_min(1e-12)).item(),mean_token_relative_l2=((y-r).norm(dim=1)/r.norm(dim=1).clamp_min(1e-12)).mean().item(),mean_cosine=F.cosine_similarity(y,r,dim=1).mean().item())
def predict(x,b,g,u,d):
    z=x@b.T; return (F.silu(z@g.T)*(z@u.T))@d.T
@torch.no_grad()
def evaluate(x,b,g,u,d): return torch.cat([predict(t,b,g,u,d) for t in x.split(64)])
def quant(w,mode):
    n=w.shape[1] if mode=='row' else 128
    out=torch.empty_like(w)
    for i in range(0,len(w),128):
        t=w[i:i+128].reshape(-1,n); s=t.abs().amax(1,keepdim=True)/7
        if mode=='g128': s=s.half().float()
        s=torch.where(s==0,1.,s); out[i:i+128]=(torch.round(t/s).clamp(-7,7)*s).reshape_as(w[i:i+128])
    return out
@torch.no_grad()
def init(ws,s,r):
    weighted=[w*s for w in ws]; k=min(s.numel(),r+64)
    rng=torch.Generator(device=s.device).manual_seed(42)
    z=sum(w.T@torch.randn(w.shape[0],k,device=s.device,generator=rng) for w in weighted)
    q=torch.linalg.qr(z).Q; q=torch.linalg.qr(sum(w.T@(w@q) for w in weighted)).Q
    cov=sum((w@q).T@(w@q) for w in weighted); _,v=torch.linalg.eigh(cov)
    basis=(q@v[:,-r:]).T.contiguous()
    return basis/s,weighted[0]@basis.T,weighted[1]@basis.T

def trial(b0,g,u,d,x,y,v,vy,rate,steps):
    b=b0.clone().requires_grad_(); best=b0.clone(); base=metrics(evaluate(v,b,g,u,d),vy)['relative_l2']; score=base; history=[]
    rng=torch.Generator(device=x.device).manual_seed(53)
    for i in range(steps):
        ix=torch.randperm(len(x),device=x.device,generator=rng)[:32]
        loss=(predict(x[ix],b,g,u,d)-y[ix]).square().sum()/y[ix].square().sum().clamp_min(1e-12)
        grad,=torch.autograd.grad(loss,b)
        with torch.no_grad():
            if not torch.isfinite(grad).all(): break
            b.add_(grad,alpha=-rate*b0.norm().item()/grad.norm().clamp_min(1e-20).item())
            if (i+1)%4==0 or i+1==steps:
                val=metrics(evaluate(v,b,g,u,d),vy)['relative_l2']; history.append([i+1,val]); print('trial',rate,i+1,val,flush=True)
                if val<score: score=val; best.copy_(b)
                if not torch.isfinite(torch.tensor(val)) or val>base*1.25: break
    return best,score,history

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,default=Path('checkpoints/Qwen2.5-Coder-14B-Instruct')); p.add_argument('--activations',type=Path,default=Path('training/activations/layer_27/real_coding_v1/test.pt')); p.add_argument('--output',type=Path,default=Path('training/logs/m52b_r1.json')); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    torch.set_num_threads(2); torch.manual_seed(52)
    if a.self_test:
        b=torch.randn(8,16); g=torch.randn(24,8); u=torch.randn(24,8); d=torch.randn(16,24); x=torch.randn(64,16); y=predict(x,b*.98,g,u,d); _,score,_=trial(b,g,u,d,x[:32],y[:32],x[32:],y[32:],.001,16); assert score<metrics(predict(x[32:],b,g,u,d),y[32:])['relative_l2']; print('SELF TEST PASS'); return
    if a.output.exists(): raise FileExistsError(a.output)
    avail=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))/1024
    if avail<8192 or not torch.cuda.is_available(): raise RuntimeError('Need 8 GiB available host RAM and CUDA')
    free,total=torch.cuda.mem_get_info(); print('GPU free MiB',free//2**20,flush=True)
    if free<8*2**30: raise RuntimeError('Need 8 GiB free VRAM')
    torch.cuda.set_per_process_memory_fraction(min(.75,(free-2*2**30)/total)); torch.backends.cuda.matmul.allow_tf32=False
    start=time.monotonic(); dev='cuda'; x=torch.load(a.activations,map_location='cpu',weights_only=True).float().to(dev); assert x.shape==(4096,5120)
    index=json.loads((a.checkpoint/'model.safetensors.index.json').read_text())['weight_map']; ws=[]
    for name in ('gate','up','down'):
        key=f'model.layers.27.mlp.{name}_proj.weight'
        with safe_open(str(a.checkpoint/index[key]),framework='pt',device='cpu') as f: ws.append(f.get_tensor(key).to(device=dev,dtype=torch.float32))
    assert [tuple(w.shape) for w in ws]==[(13824,5120),(13824,5120),(5120,13824)]
    fit,val,ev=x[:1536],x[1536:2048],x[2048:]; d=ws[2]
    with torch.no_grad():
        y=torch.cat([(F.silu(t@ws[0].T)*(t@ws[1].T))@d.T for t in x.split(64)])
        s=fit.square().mean(0).sqrt(); s=s.clamp_min(s.mean()*.01); b,g,u=init(ws[:2],s,2048)
    yf,yv,ye=y[:1536],y[1536:2048],y[2048:]; base=metrics(evaluate(val,b,g,u,d),yv)['relative_l2']; print('initial validation',base,flush=True)
    best=b; score=base; chosen=None; histories={}
    for rate in (1e-5,1e-4,1e-3):
        candidate,sc,h=trial(b,g,u,d,fit,yf,val,yv,rate,32); histories[str(rate)]=h
        if sc<score: best,score,chosen=candidate,sc,rate
    results={}
    with torch.no_grad():
        for mode in ('g128','row'):
            q=[quant(w,mode) for w in ws]; results['dense_'+mode]=metrics(torch.cat([(F.silu(t@q[0].T)*(t@q[1].T))@q[2].T for t in ev.split(64)]),ye); del q
        for label,bb in [('initial',b),('selected',best)]:
            results[label+'_fp32']=metrics(evaluate(ev,bb,g,u,d),ye)
            for mode in ('g128','row'):
                q=[quant(w,mode) for w in (bb,g,u,d)]; results[label+'_'+mode]=metrics(evaluate(ev,*q),ye); del q
    for k,v in results.items(): print(k,json.dumps(v),flush=True)
    result=dict(complete=True,initial_validation=base,selected_validation=score,selected_rate=chosen,histories=histories,results=results,seconds=time.monotonic()-start,peak_cuda_reserved_mib=torch.cuda.max_memory_reserved()/2**20,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    with a.output.open('x') as f: json.dump(result,f,indent=2)
    print('COMPLETE',a.output,flush=True)
if __name__=='__main__': main()
