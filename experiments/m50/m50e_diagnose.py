"""M50E exploratory diagnostic. Requires unchanged m50d_screen.py beside it."""
import argparse,json,time
from pathlib import Path
import torch
import torch.nn.functional as F
from m50d_screen import q4,activation,metrics,mlp
from safetensors import safe_open

def factors(w,r,weight=None):
    z=w if weight is None else w*weight
    u,s,v=torch.svd_lowrank(z,q=r+128,niter=2)
    a=(u[:,:r]*s[:r].sqrt()).contiguous()
    b=(v[:,:r]*s[:r].sqrt()).T.contiguous()
    if weight is not None: b=b/weight
    return a,b

def forward(x,ws,fs):
    def p(x,i):
        if fs[i] is None: return F.linear(x,ws[i])
        a,b=fs[i]; return F.linear(F.linear(x,b),a)
    return p(F.silu(p(x,0))*p(x,1),2)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--layers',nargs='+',type=int,default=[4,6,27,42]); p.add_argument('--output',default='experiments/m50/m50e.json'); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    torch.manual_seed(42); torch.backends.cuda.matmul.allow_tf32=False
    if a.self_test:
        w=torch.randn(128,128); x=torch.randn(8,128); f=(w,torch.eye(128)); assert torch.allclose(forward(x,[w]*3,[f]*3),mlp(x,[w]*3)); assert torch.allclose(forward(x,[w]*3,[None]*3),mlp(x,[w]*3)); print('SELF TEST PASS'); return
    root=Path('checkpoints/Qwen2.5-Coder-14B-Instruct'); idx=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']; out=Path(a.output)
    if out.exists(): raise FileExistsError(out)
    results=[]
    for layer in a.layers:
        start=time.monotonic(); torch.manual_seed(42+layer)
        x=activation(torch.load(f'training/activations/layer_{layer:02d}/real_coding_v1/test.pt',map_location='cpu',weights_only=True)).float().cuda(); assert x.shape==(4096,5120)
        # Exploratory split, not an independent final test corpus.
        cal,x=x[:2048],x[2048:]; ws=[]
        for branch in ['gate','up','down']:
            name=f'model.layers.{layer}.mlp.{branch}_proj.weight'
            with safe_open(root/idx[name],framework='pt',device='cpu') as f: ws.append(f.get_tensor(name).cuda().float())
        def batch(fn): return torch.cat([fn(t) for t in x.split(128)])
        ref=batch(lambda t:mlp(t,ws)); row={'layer':layer,'rank':1536,'calibration_tokens':2048,'evaluation_tokens':2048,'cases':{}}
        def record(name,fs):
            m=metrics(batch(lambda t:forward(t,ws,fs)),ref); row['cases'][name]=m; print(layer,name,m,flush=True)
        dense=[q4(w) for w in ws]; row['dense_int4']=metrics(batch(lambda t:mlp(t,dense)),ref); del dense
        hidden=torch.cat([F.silu(F.linear(t,ws[0]))*F.linear(t,ws[1]) for t in cal.split(128)])
        def rms(t):
            s=t.square().mean(0).sqrt(); return (s/s.mean().clamp_min(1e-12)).clamp_min(1e-3)
        weights=[rms(cal),rms(cal),rms(hidden)]; del hidden,cal
        for mode in ['ordinary','activation_rms']:
            fs=[factors(w,1536,None if mode=='ordinary' else d) for w,d in zip(ws,weights)]
            qs=[(q4(u),q4(v)) for u,v in fs]
            for i,branch in enumerate(['gate','up','down']):
                for label,ff in [('fp32',fs),('int4',qs)]:
                    single=[None]*3; single[i]=ff[i]; record(f'{mode}_{branch}_{label}',single)
            record(mode+'_all_fp32',fs); record(mode+'_all_int4',qs)
            del fs,qs,single,ff
        row['seconds']=time.monotonic()-start; results.append(row); tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(results,indent=2)); tmp.replace(out); print('Saved',layer,row['seconds'],flush=True)
        del x,ws,ref,weights; torch.cuda.empty_cache()
if __name__=='__main__':
    with torch.inference_mode(): main()
