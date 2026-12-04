"""M49 generation only. Never executes generated code."""
import argparse, json, os, time, urllib.request
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prompts',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--backend',choices=['hf','api'],required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--url',default='http://rpi8c:8000/v1')
    p.add_argument('--max-new-tokens',type=int,default=512)
    a=p.parse_args()
    prompts=json.loads(a.prompts.read_text())
    assert len(prompts)==12 and len({r['id'] for r in prompts})==12
    if a.output.exists(): p.error('Output exists; choose a new filename')
    if a.backend=='hf':
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        torch.manual_seed(42); torch.set_num_threads(8)
        tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
        print('Loading model once...',flush=True)
        model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,torch_dtype=torch.bfloat16,device_map='auto',max_memory={0:'10GiB','cpu':'23GiB'},low_cpu_mem_usage=True,attn_implementation='eager').eval()
        print('Device map:',model.hf_device_map,flush=True)
    rows=[]
    for r in prompts:
        start=time.monotonic()
        row={'id':r['id'],'prompt':r['prompt'],'model':a.model,'backend':a.backend,'max_new_tokens':a.max_new_tokens,'greedy':True}
        messages=[{'role':'user','content':r['prompt']}]
        try:
            if a.backend=='hf':
                rendered=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
                encoded=tok(rendered,add_special_tokens=False,return_tensors='pt')
                ids=encoded['input_ids'].to(model.get_input_embeddings().weight.device)
                mask=encoded['attention_mask'].to(ids.device)
                with torch.inference_mode():
                    out=model.generate(input_ids=ids,attention_mask=mask,do_sample=False,max_new_tokens=a.max_new_tokens,use_cache=True,pad_token_id=tok.eos_token_id)
                new=out[0,ids.shape[1]:].tolist()
                row.update(answer=tok.decode(new,skip_special_tokens=True),token_ids=new,prompt_token_ids=ids[0].tolist(),completion_tokens=len(new),hit_token_limit=len(new)==a.max_new_tokens)
            else:
                payload=json.dumps({'model':a.model,'messages':messages,'temperature':0,'max_tokens':a.max_new_tokens,'stream':False}).encode()
                headers={'Content-Type':'application/json'}
                if os.environ.get('M44C_API_KEY'): headers['Authorization']='Bearer '+os.environ['M44C_API_KEY']
                req=urllib.request.Request(a.url.rstrip('/')+'/chat/completions',data=payload,headers=headers)
                with urllib.request.urlopen(req,timeout=900) as response: raw=json.load(response)
                choice=raw['choices'][0]
                row.update(answer=choice['message']['content'],finish_reason=choice.get('finish_reason'),usage=raw.get('usage'),raw_response=raw)
                if not isinstance(row['answer'],str): raise ValueError('Non-text response')
        except Exception as e:
            row.update(answer='',error=type(e).__name__+': '+str(e))
        row['seconds']=time.monotonic()-start
        rows.append(row)
        tmp=a.output.with_suffix(a.output.suffix+'.tmp'); tmp.write_text(json.dumps(rows,indent=2)); tmp.replace(a.output)
        print(r['id'],round(row['seconds'],2),'s',row.get('error','generated'),flush=True)
        if row.get('error'): raise SystemExit('Stopped on infrastructure failure; partial results preserved')
if __name__=='__main__': main()
