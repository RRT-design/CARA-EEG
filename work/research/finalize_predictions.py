"""Canonical source-validation tie handling and paired final predictions.

Validation means within 1e-12 are tied; choose numeric grid order. Adaptive CARA
prefers tau=1 on a tie, as declared. This removes floating summation artifacts
without consulting outer test outcomes. Neural fits are reused unless the
source-only tie rule changes their adaptation duration.
"""
import json,time,copy
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from pilot import ROOT,features,support
from benchmark import data_record,standalone,evaluate_metrics,BUDGETS
from collaborative import Bank
from session_benchmark import tasks,core_weights
from consensus_prior import DiscriminantBank,NAMES as PRIOR_NAMES
from adaptive_risk import calibration_statistics,coordinate,METHOD,TAUS

def pick(df,q,name=None,tau=None):
    p=df[df.q==q]
    if name is not None:p=p[p.method==name]
    if tau is not None:p=p[p.tau==tau]
    scores=p.groupby('config').accuracy.mean();best=scores.max()
    candidates=[json.loads(v) for v in scores.index[scores>=best-1e-12]]
    return sorted(candidates,key=lambda v:((-v[3],*v[:3]) if len(v)==4 else tuple(v)))[0]

def run_classical(letter):
    dest=ROOT/'results'/'final_v1'/letter;dest.mkdir(parents=True,exist_ok=True)
    tr={s:data_record(letter,s,'T') for s in range(1,10)}
    al={s:(features(d['cov'].astype(float),d['cov'].mean(0).astype(float)),d['y']) for s,d in tr.items()}
    rows=[]
    for target in tr:
        original=pd.read_csv(ROOT/'results'/'session_v1'/letter/f'subject_{target:02d}_inner.csv')
        risk=pd.read_csv(ROOT/'results'/'adaptive_risk_v1'/letter/f'subject_{target:02d}_inner.csv');risk=risk[risk.protocol=='session']
        methods=sorted(original.method.unique());selection={}
        for q in BUDGETS:
            for name in methods:selection[f'{q}|{name}']=pick(original,q,name)
            selection[f'{q}|{METHOD}']=pick(risk,q)
            for tau in TAUS:selection[f'{q}|CARA tau={tau:g}']=pick(risk,q,tau=tau)
        (dest/f'subject_{target:02d}_selection.json').write_text(json.dumps(selection,indent=2))
        domains=[al[s] for s in tr if s!=target];banks={};priors={}
        for conf in selection.values():
            a=conf[0]
            if a in [.001,.01,.1] and a not in banks:banks[a]=Bank(domains,a)
        for task in tasks(letter,target):
            test=task['test']
            for protocol in ['session','reuse']:
                pool=task['pool'] if protocol=='session' else tr[target]
                for q in BUDGETS:
                    ix=support(pool['y'],q);cc=pool['cov'][ix].astype(float);yc=pool['y'][ix]
                    xc=features(cc,cc.mean(0));xt=features(test['cov'].astype(float),cc.mean(0))
                    independent=standalone(cc,yc,test['cov'].astype(float));predictions={}
                    for name in methods+[METHOD]+[f'CARA tau={t:g}' for t in TAUS]:
                        conf=selection[f'{q}|{name}']
                        if name in ['Target FB-TS ridge','Target TS-LDA','FB-CSP-LDA']:
                            pred=independent[(name,conf[0])]
                        else:
                            a,reg,third=conf[:3]
                            if name in PRIOR_NAMES:
                                if a not in priors:priors[a]=DiscriminantBank(domains,a)
                                bank=priors[a];W=bank.adapt_weights(xc,yc,reg,third,name);w=[]
                            elif len(conf)==4:
                                bank=banks[a];full,Y,fitted,hdiag=calibration_statistics(bank,xc,yc,reg)
                                W,w=coordinate(full,Y,fitted,hdiag,conf[3],third)
                            else:
                                bank=banks[a];W=core_weights(bank,xc,yc,name,reg,third);w=[]
                            pred=(bank.transform(xt)@W+1/bank.k).argmax(1)
                            if name in [METHOD,'Pooled residual','Uniform residual']:
                                np.savez_compressed(dest/f'subject_{target:02d}_{protocol}_session{task["session"]}_q{q:02d}_{name.replace(" ","_")}_model.npz',
                                    W=W,weights=w,mu=bank.mu,scale=bank.scale,reference=cc.mean(0),config=conf)
                        predictions[name]=pred
                        rows.append(dict(dataset=letter,subject=target,session=task['session'],q=q,protocol=protocol,method=name,
                                         config=json.dumps(conf),n_cal=len(ix),n_test=len(pred),**evaluate_metrics(test['y'],pred)))
                    np.savez_compressed(dest/f'subject_{target:02d}_{protocol}_session{task["session"]}_q{q:02d}_predictions.npz',
                          y=test['y'],artifacts=test['artifacts'],test_indices=task['test_indices'],**predictions)
        pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False)
        print('FINAL',letter,target,'canonical classical',flush=True)

def run_neural(letter):
    import torch
    from eegnet_benchmark import EEGNet,record,prepare,adaptation_path,CONFIG
    torch.set_num_threads(2)
    dest=ROOT/'results'/'final_neural_v1'/letter;dest.mkdir(parents=True,exist_ok=True);rows=[]
    for target in range(1,10):
        srcsel=ROOT/'results'/'eegnet_session_v1'/letter/f'subject_{target:02d}_selection.json'
        old=json.loads(srcsel.read_text());epochs={}
        for q in BUDGETS:
            scores={int(n):np.mean(v) for n,v in old['source_validation_scores'][str(q)].items()};best=max(scores.values())
            epochs[q]=min(n for n,v in scores.items() if v>=best-1e-12)
        (dest/f'subject_{target:02d}_selection.json').write_text(json.dumps(dict(adapt_epochs=epochs,source_epochs=old['source_epochs'],tie='1e-12; fewer epochs'),indent=2))
        tr=record(letter,target,'T');c,t=tr['eeg'].shape[-2:];k=len(np.unique(tr['y']))
        for task in tasks(letter,target,include_eeg=True):
            for protocol in ['session','reuse']:
                p=task['pool'] if protocol=='session' else tr;e=task['test']
                for q in BUDGETS:
                    old_epoch=old['adapt_epochs'][str(q)]
                    if epochs[q]==old_epoch:
                        family='eegnet_session_v1' if protocol=='session' else 'eegnet_primary_stress_v1'
                        path=ROOT/'results'/family/letter/f'subject_{target:02d}_session{task["session"]}_q{q:02d}.npz'
                        with np.load(path) as z:probs=z['probabilities']
                    else:
                        ids=support(p['y'],q);ref=p['cov'][ids,-1].mean(0);sub={key:v[ids] for key,v in p.items()};pp=[]
                        for seed in CONFIG['seeds']:
                            ck=ROOT/'results'/'eegnet_v1'/letter/f'subject_{target:02d}_seed{seed}_source.pt'
                            m=EEGNet(c,t,k);m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
                            path,_=adaptation_path(m,prepare(sub,ref),sub['y'],prepare(e,ref),[epochs[q]],seed);pp.append(path[epochs[q]])
                        probs=np.stack(pp)
                    pred=probs.mean(0).argmax(1)
                    np.savez_compressed(dest/f'subject_{target:02d}_{protocol}_session{task["session"]}_q{q:02d}.npz',
                        probabilities=probs,y=e['y'],artifacts=e['artifacts'],test_indices=task['test_indices'])
                    rows.append(dict(dataset=letter,subject=target,session=task['session'],q=q,protocol=protocol,
                                     method='EEGNet-8,2',n_test=len(pred),adapt_epochs=epochs[q],**evaluate_metrics(e['y'],pred)))
        pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False)
        print('FINAL',letter,target,'canonical neural',flush=True)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--neural',action='store_true');args=ap.parse_args()
    if args.neural:
        for letter in ['A','B']:run_neural(letter)
    else:
        with threadpool_limits(limits=2):
            for letter in ['A','B']:run_classical(letter)
