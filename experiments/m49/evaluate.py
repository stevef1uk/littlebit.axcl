"""Offline scorer. Run only inside the restricted container documented in README."""
import argparse, ast, copy, json, re, subprocess, sys, tempfile
from pathlib import Path
from tasks import TASKS

def extract(s):
    s=s.strip()
    m=re.fullmatch(r'```(?:python|py)?\s*\n(.*?)\n```',s,re.S|re.I)
    return m.group(1) if m else s

def score(task, answer):
    ident,prompt,fn,cases,reference=task
    if fn is None:
        return 'pass' if answer.strip()==reference else 'incorrect'
    code=extract(answer)
    try: ast.parse(code)
    except SyntaxError: return 'malformed'
    # Separate interpreter, resource limits set before executing candidate.
    payload=repr((code,fn,cases,ident))
    worker='''import resource, ast, sys, copy
resource.setrlimit(resource.RLIMIT_CPU,(2,2))
resource.setrlimit(resource.RLIMIT_AS,(512*1024**2,512*1024**2))
resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
code,fn,cases,ident=ast.literal_eval(sys.stdin.read())
ns={}
try:
 exec(compile(code,'candidate','exec'),ns)
 if not callable(ns.get(fn)): sys.exit(11)
 for args,expected in cases:
  before=copy.deepcopy(args)
  actual=ns[fn](*args)
  if type(actual)!=type(expected) or actual!=expected: sys.exit(10)
  if ident=='D3' and args!=before: sys.exit(10)
  if ident=="D2" and len(args)==2 and actual is not args[1]: sys.exit(10)
  if ident=="D3" and actual is args[0]: sys.exit(10)
except Exception: sys.exit(12)
sys.exit(0)
'''
    try:
        p=subprocess.run([sys.executable,'-I','-c',worker],input=payload,text=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=4)
    except subprocess.TimeoutExpired: return 'timeout'
    return {0:'pass',10:'incorrect',11:'malformed',12:'runtime_error',-9:'resource_limit',-24:'resource_limit'}.get(p.returncode,'worker_failure')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--prompts',action='store_true'); p.add_argument('--responses',type=Path); a=p.parse_args()
    if a.prompts:
        print(json.dumps([{'id':t[0],'prompt':t[1]+ ('\nReturn only Python code defining the requested function.' if t[2] else '')} for t in TASKS],indent=2)); return
    if a.self_test:
        for t in TASKS: assert score(t,t[4])=='pass',t[0]
        t=TASKS[0]
        for s,want in [('def merge_intervals(x): return None','incorrect'),('not valid python!','malformed'),('def wrong(x): return x','malformed'),('def merge_intervals(x): raise ValueError()','runtime_error'),('def merge_intervals(x):\n while True: pass','resource_limit')]:
            got=score(t,s); assert got==want or (want=='resource_limit' and got=='timeout'),(got,want)
        assert score(t,'```python\n'+t[4]+'\n```')=='pass'
        print('PASS: 12 reference answers and 6 scorer checks'); return
    if not a.responses: p.error('choose --self-test, --prompts or --responses')
    rows=json.loads(a.responses.read_text()); ids=[r['id'] for r in rows]
    if len(ids)!=len(set(ids)) or set(ids)!={t[0] for t in TASKS}: raise ValueError('Expected exactly one response per task')
    byid={r['id']:r for r in rows}; results=[]
    for t in TASKS:
        r=byid[t[0]]; status=score(t,r['answer']) if not r.get('error') else 'infrastructure_failure'
        results.append({'id':t[0],'status':status})
    print(json.dumps({'results':results,'passed':sum(r['status']=='pass' for r in results),'total':len(TASKS)},indent=2))
if __name__=='__main__': main()
