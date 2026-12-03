#!/usr/bin/env python3
"""OpenAI-compatible subset for the resident M44C worker."""
import argparse, json, os, hmac, time, uuid, threading, tempfile, subprocess, pathlib, logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from run import tokenizer, TARGET, DRAFT, HERE
from tool_protocol import prepare, parse
MODEL='qwen2.5-coder-7b'
class Worker:
    def __init__(self, draft=DRAFT):
        self.lock=threading.Lock(); self.tok=tokenizer(TARGET)
        if self.tok.get_vocab()!=tokenizer(draft).get_vocab(): raise RuntimeError('tokenizer mismatch')
        self.tmp=tempfile.TemporaryDirectory(); paths=[]
        for name,v in [('target',152064),('draft',151936)]:
            p=pathlib.Path(self.tmp.name)/name; p.write_text('\n'.join(map(str,sorted({i for i in self.tok.get_vocab().values() if 0<=i<v})))+'\n'); paths.append(str(p))
        self.p=subprocess.Popen([str(HERE/'native'),str(TARGET),str(draft),*paths],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        if self.p.stdout.readline().strip()!='READY': raise RuntimeError('worker failed to start')
    def close(self):
        if self.p.poll() is None:
            self.p.stdin.write('QUIT\n'); self.p.stdin.flush(); self.p.wait(timeout=120)
        self.tmp.cleanup()
    def generate(self,ids,limit,emit):
        start=time.monotonic(); first=None; out=[]; printed=''; self.p.stdin.write('1 '+str(limit)+' '+' '.join(map(str,ids))+'\n'); self.p.stdin.flush()
        while True:
            line=self.p.stdout.readline().split()
            if not line: raise RuntimeError('native worker exited')
            if line[0]=='TOKEN':
                if first is None: first=time.monotonic()-start
                out.append(int(line[1])); text=self.tok.decode(out,skip_special_tokens=True); stable=text[:-8] if len(text)>8 else ''
                if stable.startswith(printed): emit(stable[len(printed):]); printed=stable
            elif line[0]=='DONE':
                if int(line[1])!=len(out): raise RuntimeError('worker count mismatch')
                text=self.tok.decode(out,skip_special_tokens=True)
                if not text.startswith(printed): raise RuntimeError('stream decoding mismatch')
                emit(text[len(printed):]); sec=float(line[2]); reason=line[6] if len(line)==7 else ('token_limit' if len(out)==limit else 'EOS')
                stats={'decode_seconds':sec,'decode_tokens_per_second':len(out)/max(sec,1e-9),'total_seconds':time.monotonic()-start,'time_to_first_token':first,'stop_reason':reason}
                if len(line)==7:
                    pre=float(line[3]); accepted=int(line[4]); proposed=int(line[5])
                    stats.update(prefill_seconds=pre,prefill_tokens_per_second=len(ids)/max(pre,1e-9),prefill_measurement='native_target_and_draft',accepted=accepted,proposed=proposed,acceptance_rate=accepted/proposed if proposed else None)
                else:
                    pre=max(0.0,stats['total_seconds']-sec)
                    stats.update(prefill_seconds=pre,prefill_tokens_per_second=len(ids)/pre if pre else None,prefill_measurement='estimated_includes_host_overhead')
                return text,len(out),('stop' if reason=='EOS' else 'length'),stats
            else: raise RuntimeError('unexpected worker response')
class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.0'
    def send_json(self,status,obj):
        b=json.dumps(obj).encode(); self.send_response(status); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
    def error(self,status,msg): self.send_json(status,{'error':{'message':msg,'type':'invalid_request_error' if status<500 else 'server_error'}})
    def auth(self):
        if self.server.key and not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+self.server.key): self.error(401,'Invalid API key'); return False
        return True
    def do_GET(self):
        if not self.auth(): return
        if self.path=='/v1/models': self.send_json(200,{'object':'list','data':[{'id':MODEL,'object':'model','created':0,'owned_by':'local'}]})
        elif self.path=='/health': self.send_json(200 if self.server.worker.p.poll() is None else 503,{'status':'ready' if self.server.worker.p.poll() is None else 'failed'})
        else: self.error(404,'Unknown endpoint')
    def do_POST(self):
        if not self.auth(): return
        if self.path!='/v1/chat/completions': return self.error(404,'Unknown endpoint')
        try:
            n=int(self.headers.get('Content-Length','0')); assert 0<n<=1048576,'Invalid body size'
            r=json.loads(self.rfile.read(n)); assert isinstance(r,dict),'Expected object'; assert r.get('model',MODEL)==MODEL,'Unknown model'
            assert r.get('n',1)==1 and not r.get('functions') and not r.get('stop') and not r.get('logprobs'),'Unsupported generation option'
            messages=r['messages']; assert isinstance(messages,list) and messages,'Messages required'
            messages,allowed,required=prepare(r)
            limit=r.get('max_completion_tokens',r.get('max_tokens',1024)); assert type(limit)==int and limit>0,'Invalid token limit'
            stream=r.get('stream',False); assert type(stream)==bool,'Invalid stream flag'
            w=self.server.worker
            with w.lock:
                ids=w.tok.encode(w.tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True),add_special_tokens=False)
                if not 0<len(ids)<2047: return self.error(400,'Prompt exceeds 2047-token context')
                limit=min(limit,2047-len(ids)); self.complete(w,ids,limit,stream,r,allowed,required)
        except (ValueError,TypeError,KeyError,AssertionError) as e: self.error(400,str(e))
        except (BrokenPipeError,ConnectionResetError): pass
        except Exception as e: logging.exception('request failed'); self.close_connection=True
    def complete(self,w,ids,limit,stream,r,allowed,required):
        base={'id':'chatcmpl-'+uuid.uuid4().hex,'created':int(time.time()),'model':MODEL}; disconnected=False
        def event(obj):
            nonlocal disconnected
            if disconnected:return
            try:self.wfile.write(('data: '+(obj if isinstance(obj,str) else json.dumps(obj))+'\n\n').encode()); self.wfile.flush()
            except (BrokenPipeError,ConnectionResetError): disconnected=True
        def chunk(delta,finish=None):event(dict(base,object='chat.completion.chunk',choices=[{'index':0,'delta':delta,'finish_reason':finish}]))
        if stream:
            self.send_response(200); self.send_header('Content-Type','text/event-stream'); self.send_header('Cache-Control','no-cache'); self.end_headers(); chunk({'role':'assistant','content':''})
        try:
            text,n,finish,stats=w.generate(ids,limit,lambda s:chunk({'content':s}) if stream and s and not allowed else None)
            call=parse(text,allowed,required,finish)
            if call: finish='tool_calls'
        except Exception as e:
            if stream:event({'error':{'message':str(e),'type':'server_error'}}); event('[DONE]')
            else:self.error(503,str(e))
            return
        usage={'prompt_tokens':len(ids),'completion_tokens':n,'total_tokens':len(ids)+n}; logging.info('%s %s',base['id'],json.dumps(dict(stats,**usage)))
        rate=stats['prefill_tokens_per_second']
        logging.info('\nPrompt processing: %d tokens | %.3f s | %s t/s (%s)\nGeneration: %d tokens | %.3f s | %.3f t/s\nTotal: %.3f s | Stop: %s',len(ids),stats['prefill_seconds'],f'{rate:.3f}' if rate is not None else 'N/A',stats['prefill_measurement'],n,stats['decode_seconds'],stats['decode_tokens_per_second'],stats['total_seconds'],stats['stop_reason'])
        if stream:
            if call: chunk({'tool_calls':[dict(call,index=0)]})
            elif allowed and text: chunk({'content':text})
            chunk({},finish)
            if (r.get('stream_options') or {}).get('include_usage'):event(dict(base,object='chat.completion.chunk',choices=[],usage=usage))
            event('[DONE]')
        else:self.send_json(200,dict(base,object='chat.completion',choices=[{'index':0,'message':({'role':'assistant','content':None,'tool_calls':[call]} if call else {'role':'assistant','content':text}),'finish_reason':finish}],usage=usage,timings=stats))
def main():
    p=argparse.ArgumentParser(); p.add_argument('--host',default='127.0.0.1'); p.add_argument('--port',type=int,default=8000); p.add_argument('--draft-model',choices=['qwen_coder_05b_s4_ctx1024','m45_qwen05b_s4_ctx1024'],default=DRAFT.name); a=p.parse_args(); key=os.environ.get('M44C_API_KEY','')
    if a.host not in ('127.0.0.1','localhost','::1') and not key:p.error('Set M44C_API_KEY before exposing on LAN')
    logging.basicConfig(level=logging.INFO); server=ThreadingHTTPServer((a.host,a.port),Handler); server.daemon_threads=False; server.worker=Worker(DRAFT.parent/a.draft_model); server.key=key
    print(f'Draft model: {a.draft_model}',flush=True)
    print(f'API ready: http://{a.host}:{a.port}/v1',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close(); server.worker.close()
if __name__=='__main__':main()
