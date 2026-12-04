"""M50J: physically sliced SwiGLU channels; exploratory calibration/evaluation."""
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

def allocation(rows):
    # Independent per-layer caps, not a bound on end-to-end model error.
    dense_bytes=13824*5120*3*33//64
    attention_bytes=48*(2*5120*5120+2*5120*1024)*33//64
    plans=[]
    for cap in (0.05,0.10,0.20,0.30,0.50):
        chosen=[]
        for row in rows:
            base=row['dense_int4']
            keys=('relative_l2','mean_token_relative_l2')
            options=[('dense',{'width':13824,'mlp_payload_bytes':dense_bytes,'int4':base})]
            for name,c in row['configs'].items():
                if all(0 <= c['int4'][k] <= base[k]*(1+cap) for k in keys):
                    options.append((name,c))
            name,c=min(options,key=lambda pair:(pair[1]['mlp_payload_bytes'],pair[1]['int4']['relative_l2'],pair[1]['int4']['mean_token_relative_l2']))
            chosen.append({'layer':row['layer'],'config':name,'width':c['width'],'bytes':c['mlp_payload_bytes'],'metrics':c['int4']})
        total=sum(c['bytes'] for c in chosen)
        full={r['layer'] for r in rows}==set(range(48)) and len(rows)==48
        # Optimistic raw payload: attention projections only, no norms/biases/compiler overhead.
        projected=(total+attention_bytes)/2**20 if full else None
        plans.append({'relative_error_increase_cap':cap,'layers':chosen,'mlp_mib':total/2**20,'saved_mib':(len(rows)*dense_bytes-total)/2**20,'transformer_payload_mib':projected,'excess_over_3921_mib':projected-3921 if full else None})
    return plans

def save(out,rows):
    tmp=out.with_suffix(out.suffix+'.tmp')
    tmp.write_text(json.dumps({'complete':len(rows)==48,'rows':rows,'allocations':allocation(rows)},indent=2,allow_nan=False))
    tmp.replace(out)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--layers',nargs='+',type=int,default=list(range(48))); p.add_argument('--output',default='experiments/m50/m50j.json'); a=p.parse_args()
    torch.manual_seed(42); torch.backends.cuda.matmul.allow_tf32=False
    if a.self_test:
        x=torch.randn(8,128); ws=[torch.randn(256,128),torch.randn(256,128),torch.randn(128,256)]
        for s in scores(x,ws).values():
            assert all(torch.equal(w,v) for w,v in zip(ws,sliced(ws,s,256)))
            z=sliced(ws,s,128); assert z[0].shape==(128,128) and z[2].shape==(128,128)
            ids=s.argsort(descending=True,stable=True)[:128].sort().values
            h=F.silu(F.linear(x,ws[0]))*F.linear(x,ws[1]); assert torch.allclose(mlp(x,z),F.linear(h[:,ids],ws[2][:,ids]),rtol=1e-4,atol=.01)
            assert payload(z)*2==payload(ws); assert torch.isfinite(mlp(x,[q4(w) for w in z])).all()
        base={'relative_l2':.1,'mean_token_relative_l2':.2}
        rows=[{'layer':0,'dense_int4':base,'configs':{'ok':{'width':6912,'mlp_payload_bytes':54743040,'int4':base},'bad':{'width':5120,'mlp_payload_bytes':40550400,'int4':{'relative_l2':.1,'mean_token_relative_l2':.4}}}}]
        assert allocation(rows)[0]['layers'][0]['config']=='ok'
        assert allocation(rows)[0]['saved_mib']==54743040/2**20
        print('SELF TEST PASS'); return
    root=Path('checkpoints/Qwen2.5-Coder-14B-Instruct'); index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']; out=Path(a.output)
    if out.exists(): raise FileExistsError(out)
    if len(set(a.layers))!=len(a.layers) or any(not 0<=l<48 for l in a.layers): raise ValueError('Invalid or duplicate layer')
    missing=[l for l in a.layers if not Path(f'training/activations/layer_{l:02d}/real_coding_v1/test.pt').is_file()]
    if missing: raise FileNotFoundError(f'Missing activation files for layers {missing}; no screening started')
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
            for n in (12032,10368,8576,6912,5120):
                # G128 aligned; approximate 12.5/25/37.5/50/63% removal.
                z=sliced(ws,s,n); m={'width':n,'removed_fraction':1-n/13824,'mlp_payload_bytes':payload(z),'fp32':metrics(run(z),ref),'int4':metrics(run([q4(w) for w in z]),ref)}
                key=f'{method}_{n}'; row['configs'][key]=m; print(layer,key,m,flush=True); del z
        row['seconds']=time.monotonic()-start; results.append(row); save(out,results); print('Saved',layer,row['seconds'],flush=True)
        del x,ws,ref; torch.cuda.empty_cache()
    print('\nALLOCATION SUMMARY (raw payload, not CMM)')
    for plan in allocation(results):
        print({k:v for k,v in plan.items() if k!='layers'},flush=True)
if __name__=='__main__':
    with torch.inference_mode(): main()
