"""M50K: prior-centred ridge compensation, with calibration-only selection."""
import argparse, json, time
from pathlib import Path
import torch
import torch.nn.functional as F
from m50d_screen import activation, mlp, metrics, q4, safe_open
from m50i_prune import scores, sliced, payload

RATIOS=(1e-4,1e-3,1e-2,1e-1,1.0,10.0)

def hidden(x,w):
    return torch.cat([F.silu(F.linear(t,w[0]))*F.linear(t,w[1]) for t in x.split(128)])

def run(x,w):
    return torch.cat([mlp(t,w) for t in x.split(128)])

def prepare(h,y,w):
    g=h@h.T
    scale=g.diagonal().mean().item()
    assert scale>0 and torch.isfinite(g).all()
    return g, y-h@w.T, scale

def fit(h,w,prepared,ratio):
    g,r,scale=prepared
    a=g.clone(); a.diagonal().add_(ratio*scale)
    c=torch.linalg.cholesky(a)
    d=torch.cholesky_solve(r,c)
    result=w+(h.T@d).T
    assert torch.isfinite(result).all()
    return result.contiguous()

def select(h,y,w,hv,yv,quant):
    prepared=prepare(h,y,w)
    trials=[]
    # Include unchanged prior as a no-compensation option.
    best=None
    for ratio in (None,)+RATIOS:
        candidate=w if ratio is None else fit(h,w,prepared,ratio)
        effective=q4(candidate) if quant else candidate
        m=metrics(hv@effective.T,yv)
        trials.append({'ratio':ratio,'metrics':m})
        # Equal weight to relative changes in aggregate and mean-token error.
        base=trials[0]['metrics']
        objective=sum(m[k]/max(base[k],1e-12) for k in ('relative_l2','mean_token_relative_l2'))
        if best is None or objective<best[0]: best=(objective,ratio)
        del candidate,effective
    return best[1],trials

def self_test():
    torch.manual_seed(42)
    h=torch.randn(64,128); w=torch.randn(32,128); truth=w+0.1*torch.randn_like(w); y=h@truth.T
    p=prepare(h,y,w); z=fit(h,w,p,0.01)
    lam=p[2]*0.01
    direct=torch.linalg.solve(h.T@h+lam*torch.eye(128),h.T@(y-h@w.T)).T+w
    assert torch.allclose(z,direct,atol=2e-4,rtol=2e-4)
    assert (h@z.T-y).norm()<(h@w.T-y).norm()
    print('SELF TEST PASS')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--layers',nargs='+',type=int,default=[4,6,27,42]); p.add_argument('--output',default='experiments/m50/m50k.json'); a=p.parse_args()
    torch.manual_seed(42); torch.backends.cuda.matmul.allow_tf32=False
    if a.self_test: self_test(); return
    root=Path('checkpoints/Qwen2.5-Coder-14B-Instruct'); index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']; out=Path(a.output)
    if out.exists(): raise FileExistsError(out)
    results=[]
    for layer in a.layers:
        start=time.monotonic(); print('Loading layer',layer,flush=True)
        x=activation(torch.load(f'training/activations/layer_{layer:02d}/real_coding_v1/test.pt',map_location='cpu',weights_only=True)).float().cuda(); assert x.shape==(4096,5120)
        ws=[]
        for branch in ('gate','up','down'):
            name=f'model.layers.{layer}.mlp.{branch}_proj.weight'
            with safe_open(root/index[name],framework='pt',device='cpu') as f: ws.append(f.get_tensor(name).to(device='cuda',dtype=torch.float32))
        assert [tuple(w.shape) for w in ws]==[(13824,5120),(13824,5120),(5120,13824)]
        y=run(x,ws); ye=y[2048:]; row={'layer':layer,'split':{'fit':1536,'selection':512,'evaluation':2048},'dense_int4':metrics(run(x[2048:],[q4(w) for w in ws]),ye),'configs':{}}
        # Channel selection uses fit subset only, not validation or evaluation.
        for method,s in scores(x[:1536],ws).items():
            for n in (10368,6912,5120):
                z=sliced(ws,s,n); q=[q4(w) for w in z]; m={'width':n,'mlp_payload_bytes':payload(z),'pruned_fp32':metrics(run(x[2048:],z),ye),'pruned_int4':metrics(run(x[2048:],q),ye)}
                for name,gu,prior,quant in [('fp32_fit',z[:2],z[2],False),('quant_aware_fit',q[:2],z[2],True)]:
                    h=hidden(x[:2048],gu)
                    ratio,trials=select(h[:1536],y[:1536],prior,h[1536:],y[1536:2048],quant)
                    # Refit on all calibration rows after selecting lambda.
                    w=prior if ratio is None else fit(h,prior,prepare(h,y[:2048],prior),ratio)
                    m[name]={'ratio':ratio,'selection_trials':trials,'unquantized_down':metrics(run(x[2048:],gu+[w]),ye),'all_int4':metrics(run(x[2048:],q[:2]+[q4(w)]),ye)}
                    del h,w
                key=f'{method}_{n}'; row['configs'][key]=m
                print(layer,key,'control',m['pruned_int4'],'fp32_fit',m['fp32_fit']['all_int4'],'quant_aware',m['quant_aware_fit']['all_int4'],flush=True)
                del z,q
        row['seconds']=time.monotonic()-start; results.append(row); tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(results,indent=2,allow_nan=False)); tmp.replace(out); print('Saved',layer,row['seconds'],flush=True)
        del x,ws,y,ye; torch.cuda.empty_cache()
if __name__=='__main__':
    with torch.inference_mode(): main()
