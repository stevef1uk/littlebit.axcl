"""M50F: software-only symmetric RTN dense quantisation screening."""
import argparse, json, time
from pathlib import Path
import torch
from m50d_screen import activation, mlp, metrics, q4, safe_open

def quant(w,bits,group):
    assert w.ndim==2 and w.shape[1]%group==0
    g=w.reshape(w.shape[0],-1,group)
    limit=2**(bits-1)-1
    s=(g.abs().amax(-1,keepdim=True)/limit).clamp_min(1e-7).half().float()
    return ((g/s).round().clamp(-limit,limit)*s).reshape_as(w)

def payload(ws,bits,group):
    return sum(w.numel()*bits//8+w.numel()//group*2 for w in ws)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--layers',nargs='+',type=int,default=[4,6,27,42]); p.add_argument('--output',default='experiments/m50/m50f.json'); a=p.parse_args()
    torch.manual_seed(42); torch.backends.cuda.matmul.allow_tf32=False
    if a.self_test:
        w=torch.randn(128,128)
        assert torch.equal(quant(w,4,128),q4(w))
        for b in (2,3,4):
            for g in (32,128):
                assert torch.equal(quant(torch.zeros_like(w),b,g),torch.zeros_like(w))
                z=torch.ones(1,g); z[0,0]=-1
                assert (quant(z,b,g)-z).abs().max()<0.001
                assert payload([w],b,g)==128*128*b//8+128*128//g*2
        print('SELF TEST PASS'); return
    root=Path('checkpoints/Qwen2.5-Coder-14B-Instruct'); index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']; out=Path(a.output)
    if out.exists(): raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True); results=[]
    for layer in a.layers:
        start=time.monotonic(); print('Loading layer',layer,flush=True)
        x=activation(torch.load(f'training/activations/layer_{layer:02d}/real_coding_v1/test.pt',map_location='cpu',weights_only=True)).float().cuda(); assert x.shape==(4096,5120)
        ws=[]
        for branch in ('gate','up','down'):
            name=f'model.layers.{layer}.mlp.{branch}_proj.weight'
            with safe_open(root/index[name],framework='pt',device='cpu') as f: ws.append(f.get_tensor(name).to(device='cuda',dtype=torch.float32))
        def run(weights): return torch.cat([mlp(t,weights) for t in x.split(128)])
        ref=run(ws); row={'layer':layer,'tokens':len(x),'method':'symmetric RTN, FP16 scales, FP32 dequantized arithmetic','configs':{}}
        for b in (4,3,2):
            for g in (128,32):
                qs=[quant(w,b,g) for w in ws]; key=f'int{b}_g{g}'
                m=metrics(run(qs),ref); m['mlp_payload_bytes']=payload(ws,b,g); row['configs'][key]=m
                print(layer,key,m,flush=True); del qs
        row['seconds']=time.monotonic()-start; results.append(row); tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(results,indent=2)); tmp.replace(out)
        del x,ws,ref; torch.cuda.empty_cache(); print('Saved',layer,row['seconds'],flush=True)
if __name__=='__main__':
    with torch.inference_mode(): main()
