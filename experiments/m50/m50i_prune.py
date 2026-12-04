"""M50I: physically sliced SwiGLU channels; exploratory calibration/evaluation."""
import argparse,json,time
from pathlib import Path
import torch
import torch.nn.functional as F
from m50d_screen import activation,mlp,metrics,q4,safe_open

def scores(x,ws):
    e=torch.zeros(ws[0].shape[0],device=x.device)
    for t in x.split(128):
        h=F.silu(F.linear(t,ws[0]))*F.linear(t,ws[1]); e+=h.square().sum(0)
    return {'energy':e,'weighted_energy':e*ws[2].square().sum(0)}

def sliced(ws,score,n):
    ids=score.argsort(descending=True,stable=True)[:n].sort().values
    return [ws[0][ids].contiguous(),ws[1][ids].contiguous(),ws[2][:,ids].contiguous()]

def payload(ws):
    return sum(w.numel()//2+w.numel()//128*2 for w in ws)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--layers',nargs='+',type=int,default=[4,6,27,42]); p.add_argument('--output',default='experiments/m50/m50i.json'); a=p.parse_args()
    torch.manual_seed(42); torch.backends.cuda.matmul.allow_tf32=False
    if a.self_test:
        x=torch.randn(8,128); ws=[torch.randn(256,128),torch.randn(256,128),torch.randn(128,256)]
        for s in scores(x,ws).values():
            assert all(torch.equal(w,v) for w,v in zip(ws,sliced(ws,s,256)))
            z=sliced(ws,s,128); assert z[0].shape==(128,128) and z[2].shape==(128,128)
            ids=s.argsort(descending=True,stable=True)[:128].sort().values
            h=F.silu(F.linear(x,ws[0]))*F.linear(x,ws[1]); assert torch.allclose(mlp(x,z),F.linear(h[:,ids],ws[2][:,ids]),rtol=1e-4,atol=.01)
            assert payload(z)*2==payload(ws); assert torch.isfinite(mlp(x,[q4(w) for w in z])).all()
        print('SELF TEST PASS'); return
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
        def run(w): return torch.cat([mlp(t,w) for t in x[2048:].split(128)])
        ref=run(ws); row={'layer':layer,'calibration':2048,'evaluation':2048,'configs':{}}
        row['dense_int4']=metrics(run([q4(w) for w in ws]),ref); print('Dense INT4',row['dense_int4'],flush=True)
        for method,s in scores(x[:2048],ws).items():
            for n in (10368,6912,5120):
                # widths aligned to 128 for down projection G128; 5120 is 62.96% removal.
                z=sliced(ws,s,n); m={'width':n,'removed_fraction':1-n/13824,'mlp_payload_bytes':payload(z),'fp32':metrics(run(z),ref),'int4':metrics(run([q4(w) for w in z]),ref)}
                key=f'{method}_{n}'; row['configs'][key]=m; print(layer,key,m,flush=True); del z
        row['seconds']=time.monotonic()-start; results.append(row); tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(results,indent=2)); tmp.replace(out); print('Saved',layer,row['seconds'],flush=True)
        del x,ws,ref; torch.cuda.empty_cache()
if __name__=='__main__':
    with torch.inference_mode(): main()
