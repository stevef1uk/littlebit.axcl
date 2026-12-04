import json, time, argparse
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM

class PackedLinear(nn.Module):
    def __init__(self, q, z, s, g, shape):
        super().__init__()
        self.out_features, self.in_features = shape
        k,n=self.in_features,self.out_features
        assert q.shape==(k//8,n) and z.shape==(k//128,n//8)
        assert s.shape==(k//128,n) and g.shape==(k,)
        assert torch.equal(g.cpu().long(),torch.arange(k)//128)
        for name,t in [('qweight',q),('qzeros',z),('scales',s),('g_idx',g)]:
            self.register_buffer(name,t.cuda())
    def forward(self,x):
        shifts=torch.arange(8,device=x.device,dtype=torch.int32)*4
        # Legacy GPTQ stores zero point minus one.
        z=((self.qzeros.unsqueeze(-1)>>shifts)&15).reshape(self.scales.shape)+1
        # Bound temporary allocation by unpacking output columns in blocks.
        pieces=[]
        for start in range(0,self.out_features,1024):
            end=min(start+1024,self.out_features)
            q=((self.qweight[:,None,start:end]>>shifts[None,:,None])&15).reshape(self.in_features,-1)
            w=(q.reshape(-1,128,end-start)-z[:,None,start:end]).float()
            w=(w*self.scales[:,None,start:end].float()).reshape(self.in_features,-1).to(x.dtype)
            pieces.append(F.linear(x,w.T.contiguous()))
        return torch.cat(pieces,dim=-1)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',default='/workspace/checkpoints/Qwen3.5-9B-GPTQ-marlin'); p.add_argument('--max-new-tokens',type=int,default=64); a=p.parse_args()
    path=Path(a.checkpoint)
    config=AutoConfig.from_pretrained(path,local_files_only=True).text_config
    config._attn_implementation='eager'
    with torch.device('meta'):
        model=Qwen3_5ForCausalLM(config)
    index=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
    def get(key):
        with safe_open(str(path/index[key]),framework='pt',device='cpu') as f: return f.get_tensor(key)
    def source(name):
        candidates=[name, name.replace('model.','model.language_model.',1)] if name.startswith('model.') else [name,'model.language_model.'+name]
        for k in candidates:
            if k in index or k.removesuffix('.weight')+'.qweight' in index: return k
        raise KeyError(name)
    params=list(model.named_parameters()); packed=0; dense=0
    for name,param in params:
        key=source(name); parent,attr=name.rsplit('.',1); mod=model.get_submodule(parent)
        base=key.removesuffix('.weight')
        if base+'.qweight' in index:
            assert attr=='weight' and isinstance(mod,nn.Linear)
            new=PackedLinear(*(get(base+'.'+s) for s in ('qweight','qzeros','scales','g_idx')),tuple(param.shape))
            grand,child=parent.rsplit('.',1); setattr(model.get_submodule(grand),child,new); packed+=1
        else:
            t=get(key); assert t.shape==param.shape,(name,t.shape,param.shape)
            setattr(mod,attr,nn.Parameter(t.to(device='cuda',dtype=torch.bfloat16),requires_grad=False)); dense+=1
        if name.endswith('post_attention_layernorm.weight'): print('Loaded',name,flush=True)
    # Recreate nonpersistent rotary buffers using a real CPU constructor.
    # Only instantiate the small rotary module, not a second dense model.
    for name,b in list(model.named_buffers()):
        if b.is_meta:
            parent,attr=name.rsplit('.',1); mod=model.get_submodule(parent)
            if 'rotary' not in parent: raise RuntimeError('Unexpected meta buffer '+name)
            with torch.device('cpu'):
                fresh=type(mod)(config,device='cpu')
            for bn,bv in fresh.named_buffers(recurse=False): setattr(mod,bn,bv.cuda())
            if hasattr(fresh,'original_inv_freq'): mod.original_inv_freq=fresh.original_inv_freq.cuda()
    assert not any(t.is_meta for t in list(model.parameters())+list(model.buffers()))
    model.eval(); print('Loaded packed/dense:',packed,dense,'GPU GiB:',torch.cuda.memory_allocated()/2**30,flush=True)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    for prompt in ['What is the capital of France? Answer in one sentence.','Write a Python function add_numbers(a, b) that returns their sum. Output only code.']:
        text=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        ids=tok(text,return_tensors='pt',add_special_tokens=False).to('cuda'); start=time.monotonic()
        with torch.inference_mode():
            out=model.generate(**ids,max_new_tokens=a.max_new_tokens,do_sample=False,pad_token_id=tok.eos_token_id)
        print('PROMPT:',prompt,'\nOUTPUT:',tok.decode(out[0,ids.input_ids.shape[1]:],skip_special_tokens=True),'\nSeconds:',time.monotonic()-start,flush=True)
if __name__=='__main__': main()
