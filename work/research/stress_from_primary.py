"""Controlled calibration-freshness stress test.

Freeze every source-selected setting from the session-prefix experiment. Replace
only the target calibration set/reference with the earlier T-session prefix.
Evaluate EXACTLY the same E suffixes. No stress-test-specific retuning.
"""
import json,time,copy
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from pilot import ROOT,features,support
from benchmark import data_record,standalone,evaluate_metrics,BUDGETS
from collaborative import Bank
from session_benchmark import tasks,core_weights,CORE
from consensus_prior import DiscriminantBank,NAMES as PRIOR_NAMES
from adaptive_risk import calibration_statistics,coordinate,METHOD,TAUS

def wait_for(p):
    while not p.exists():time.sleep(15)

def run_classical(letter):
    dest=ROOT/'results'/'primary_stress_v1'/letter;dest.mkdir(parents=True,exist_ok=True)
    tr={s:data_record(letter,s,'T') for s in range(1,10)}
    al={s:(features(d['cov'].astype(float),d['cov'].mean(0).astype(float)),d['y']) for s,d in tr.items()}
    rows=[]
    for target in tr:
        psel=ROOT/'results'/'session_v1'/letter/f'subject_{target:02d}_selection.json'
        asel=ROOT/'results'/'adaptive_risk_v1'/letter/f'subject_{target:02d}_selection.json'
        wait_for(psel);wait_for(asel);old=json.loads(psel.read_text());adaptive=json.loads(asel.read_text())
        domains=[al[s] for s in tr if s!=target];d=tr[target]
        for task in tasks(letter,target):
            e=task['test']
            for q in BUDGETS:
                ix=support(d['y'],q);cc=d['cov'][ix].astype(float);yc=d['y'][ix]
                xc=features(cc,cc.mean(0));xt=features(e['cov'].astype(float),cc.mean(0));preds={}
                independent=standalone(cc,yc,e['cov'].astype(float))
                methods=sorted({k.split('|',1)[1] for k in old if k.startswith(f'{q}|')})
                for name in methods:
                    conf=old[f'{q}|{name}']
                    if name in ['Target FB-TS ridge','Target TS-LDA','FB-CSP-LDA']:pred=independent[(name,conf[0])]
                    else:
                        a,reg,third=conf;bank=DiscriminantBank(domains,a) if name in PRIOR_NAMES else Bank(domains,a)
                        W=bank.adapt_weights(xc,yc,reg,third,name) if name in PRIOR_NAMES else core_weights(bank,xc,yc,name,reg,third)
                        pred=(bank.transform(xt)@W+1/bank.k).argmax(1)
                    preds[name]=pred
                    rows.append(dict(dataset=letter,subject=target,session=task['session'],q=q,method=name,
                                     n_cal=len(ix),n_test=len(pred),config=json.dumps(conf),**evaluate_metrics(e['y'],pred)))
                for name in [METHOD]+[f'CARA tau={t:g}' for t in TAUS]:
                    conf=adaptive[f'session|{q}|{name}'];a,reg,gamma,tau=conf;bank=Bank(domains,a)
                    full,Y,fitted,hdiag=calibration_statistics(bank,xc,yc,reg)
                    W,w=coordinate(full,Y,fitted,hdiag,tau,gamma);pred=(bank.transform(xt)@W+1/bank.k).argmax(1);preds[name]=pred
                    rows.append(dict(dataset=letter,subject=target,session=task['session'],q=q,method=name,
                                     n_cal=len(ix),n_test=len(pred),config=json.dumps(conf),**evaluate_metrics(e['y'],pred)))
                np.savez_compressed(dest/f'subject_{target:02d}_session{task["session"]}_q{q:02d}_predictions.npz',
                                    y=e['y'],artifacts=e['artifacts'],test_indices=task['test_indices'],**preds)
        pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False)
        print('MATCHED STRESS',letter,target,'classical complete',flush=True)

def run_neural(letter):
    import torch
    from eegnet_benchmark import EEGNet,record,prepare,adaptation_path,CONFIG
    torch.set_num_threads(2)
    dest=ROOT/'results'/'eegnet_primary_stress_v1'/letter;dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    for target in range(1,10):
        psel=ROOT/'results'/'eegnet_session_v1'/letter/f'subject_{target:02d}_selection.json';wait_for(psel)
        selected=json.loads(psel.read_text());d=record(letter,target,'T')
        c,t=d['eeg'].shape[-2:];k=len(np.unique(d['y']));src=ROOT/'results'/'eegnet_v1'/letter
        for task in tasks(letter,target,include_eeg=True):
            e=task['test'];preds={q:[] for q in BUDGETS}
            for seed in CONFIG['seeds']:
                ck=src/f'subject_{target:02d}_seed{seed}_source.pt';wait_for(ck)
                m=EEGNet(c,t,k);m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
                for q in BUDGETS:
                    ids=support(d['y'],q);ref=d['cov'][ids,-1].mean(0);sub={key:v[ids] for key,v in d.items()}
                    n=selected['adapt_epochs'][str(q)]
                    path,_=adaptation_path(m,prepare(sub,ref),sub['y'],prepare(e,ref),[n],seed)
                    preds[q].append(path[n])
            for q,pp in preds.items():
                probs=np.stack(pp);pred=probs.mean(0).argmax(1)
                rows.append(dict(dataset=letter,subject=target,session=task['session'],q=q,method='EEGNet-8,2',
                                 n_test=len(pred),**evaluate_metrics(e['y'],pred)))
                np.savez_compressed(dest/f'subject_{target:02d}_session{task["session"]}_q{q:02d}.npz',
                                    probabilities=probs,y=e['y'],test_indices=task['test_indices'],artifacts=e['artifacts'])
        pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False)
        print('MATCHED STRESS',letter,target,'EEGNet complete',flush=True)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--neural',action='store_true');args=ap.parse_args()
    if args.neural:
        for letter in ['A','B']:run_neural(letter)
    else:
        with threadpool_limits(limits=2):
            for letter in ['A','B']:run_classical(letter)
