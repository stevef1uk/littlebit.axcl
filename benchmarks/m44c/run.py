#!/usr/bin/env python3
"""One resident native worker; validate against archived M31 token IDs, then use it."""
import argparse, json, pathlib, subprocess, tempfile, time
from transformers import AutoTokenizer
ROOT=pathlib.Path(__file__).resolve().parents[2]
HERE=pathlib.Path(__file__).resolve().parent
TARGET=ROOT/'models/m31_qwen7b_m4_ctx2048'
DRAFT=ROOT/'models/qwen_coder_05b_s4_ctx1024'
def tokenizer(p):
    return AutoTokenizer.from_pretrained(p/'tokenizer' if (p/'tokenizer').exists() else p,local_files_only=True)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--max-new-tokens',type=int,default=256); ap.add_argument('--validate-only',action='store_true'); ap.add_argument('--draft-model',choices=['qwen_coder_05b_s4_ctx1024','m45_qwen05b_s4_ctx1024'],default=DRAFT.name); a=ap.parse_args(); draft=DRAFT.parent/a.draft_model
    if a.max_new_tokens<1: ap.error('positive token limit required')
    tok=tokenizer(TARGET); dt=tokenizer(draft)
    if tok.get_vocab()!=dt.get_vocab(): raise RuntimeError('tokenizer mismatch')
    with tempfile.TemporaryDirectory() as tmp:
        files=[]
        for n,v in [('target',152064),('draft',151936)]:
            p=pathlib.Path(tmp)/n; p.write_text('\n'.join(map(str,sorted({i for i in tok.get_vocab().values() if 0<=i<v})))+'\n'); files.append(str(p))
        proc=subprocess.Popen([str(HERE/'native'),str(TARGET),str(draft),*files],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        def line():
            s=proc.stdout.readline()
            if not s: raise RuntimeError(f'native worker exited: {proc.poll()}')
            return s.strip()
        def generate(ids,limit,stream=False):
            if not 0<len(ids)<2047: raise ValueError('prompt must fit target context')
            proc.stdin.write('1 '+str(limit)+' '+' '.join(map(str,ids))+'\n'); proc.stdin.flush(); out=[]; started=time.monotonic(); printed=''
            while True:
                s=line(); parts=s.split()
                if parts[0]=='TOKEN':
                    out.append(int(parts[1]))
                    if stream:
                        text=tok.decode(out,skip_special_tokens=True)
                        # Keep a small suffix buffered to avoid incomplete UTF-8 fragments.
                        stable=text[:-8] if len(text)>8 else ''
                        if stable.startswith(printed): print(stable[len(printed):],end='',flush=True); printed=stable
                elif parts[0]=='DONE':
                    if int(parts[1])!=len(out): raise RuntimeError('token count mismatch')
                    sec=float(parts[2]);
                    if stream:
                        text=tok.decode(out,skip_special_tokens=True); print(text[len(printed):] if text.startswith(printed) else '\n'+text)
                    print(f'{len(out)} tokens, {len(out)/max(sec,1e-9):.3f} decode t/s, {time.monotonic()-started:.2f}s total',flush=True)
                    return out,sec
                else: raise RuntimeError('unexpected worker response '+s)
        try:
            if line()!='READY': raise RuntimeError('worker did not become ready')
            subprocess.run(['axcl-smi'],check=True)
            refs=json.loads((HERE/'reference.json').read_text()); total=0; seconds=0
            for name,r in refs.items():
                print('Validating',name,flush=True); ids,sec=generate(r['prompt_ids'],80)
                if ids!=r['expected']: raise RuntimeError(f'{name}: token mismatch\nexpected {r["expected"]}\nactual {ids}')
                total+=len(ids); seconds+=sec; print(name,'PASS',flush=True)
            print(f'VALIDATION PASS: {total} tokens, {total/seconds:.3f} decode t/s',flush=True)
            if not a.validate_only:
                while True:
                    try: prompt=input('\nCoding prompt (empty to quit): ')
                    except EOFError: break
                    if not prompt.strip(): break
                    text=tok.apply_chat_template([{'role':'system','content':'You are a Python coding assistant.'},{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
                    ids=tok.encode(text,add_special_tokens=False); generate(ids,min(a.max_new_tokens,2047-len(ids)),True)
        finally:
            if proc.poll() is None:
                try: proc.stdin.write('QUIT\n'); proc.stdin.flush(); proc.wait(timeout=120)
                except (BrokenPipeError,subprocess.TimeoutExpired): print('Worker did not exit normally; inspect process before restarting.',flush=True)
            subprocess.run(['axcl-smi'],check=False)
if __name__=='__main__': main()
