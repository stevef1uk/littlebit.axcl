#!/usr/bin/env python3
"""M50O theoretical payload screen; no model loading or third-party dependencies."""
import argparse, itertools, json
from pathlib import Path

MLP=5011.875
ATTN=1485.0
SAVINGS={0:0,5:198.193359375,10:262.001953125,20:302.607421875,30:369.31640625,50:420.556640625}

def ratio(bits):
    return (bits+16/128)/(4+16/128)

def screen():
    for ctx,cap,kv,head,attn,low in itertools.product((8192,16384),SAVINGS,(16,8),(815,415),(4,3,2),(4,3,2)):
        m=MLP-SAVINGS[cap]
        k=48*2*1024*ctx*kv/8/2**20
        a=ATTN*ratio(attn)
        budget=7040-k-head-512-256-a
        minimum=m*ratio(low)
        slack=budget-minimum
        # Fraction of surviving MLP weights that may remain INT4, assuming
        # identical group scale overhead and no mixed-format metadata.
        fraction=(min(1,max(0,slack/(m-minimum))) if low<4 else float(slack>=0))
        yield dict(context=ctx,pruning_error_cap_pct=cap,kv_bits=kv,head_mib=head,attention_bits=attn,mlp_low_bits=low,minimum_total_mib=7040-slack,slack_mib=slack,feasible=slack>=0,max_int4_fraction=fraction if slack>=0 else None,hypothetical=(kv!=16 or head!=815 or attn!=4 or low!=4))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',default='experiments/m50/m50o.json'); p.add_argument('--self-test',action='store_true'); args=p.parse_args()
    rows=list(screen())
    assert len(rows)==432
    base=next(r for r in rows if r['context']==8192 and r['pruning_error_cap_pct']==0 and r['kv_bits']==16 and r['head_mib']==815 and r['attention_bits']==4 and r['mlp_low_bits']==2)
    assert abs(base['slack_mib']+145.875)<1e-8
    if args.self_test: print('PASS'); return
    print('8K, FP16 KV, S8 head reserve, INT4 attention:')
    for r in rows:
        if r['context']==8192 and r['kv_bits']==16 and r['head_mib']==815 and r['attention_bits']==4:
            print('cap=%2d%% MLP=%d bit total=%8.2f MiB slack=%8.2f MiB INT4 share=%s' %(r['pruning_error_cap_pct'],r['mlp_low_bits'],r['minimum_total_mib'],r['slack_mib'], 'infeasible' if not r['feasible'] else '%.2f%%'%(100*r['max_int4_fraction'])))
    path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f: json.dump({'assumptions':{'cmm_mib':7040,'draft_mib':512,'overhead_mib':256,'head_415_mib':'hypothetical reduced head reserve','group_size':128,'scale_bits':16,'pruning_savings_mib':SAVINGS,'limitations':'No physical residency, quality, mixed-format metadata or execution support established. INT4 share is a continuous ideal upper bound.'},'rows':rows},f,indent=2)
    print('Saved',path,'scenarios',len(rows),'feasible',sum(r['feasible'] for r in rows))
if __name__=='__main__': main()
