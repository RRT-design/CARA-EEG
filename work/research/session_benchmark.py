"""Session-initial calibration followed by a fixed chronological test suffix.

The user originally asked for calibration followed by later trials. This
deployment protocol complements, and never replaces or deletes, the completed
cross-day stress test. It is an exploratory public-data analysis.
"""
import json,time,hashlib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from pilot import ROOT,features,support
from benchmark import data_record,standalone,evaluate_metrics,ALPHAS,REGS,STACK_REGS,BUDGETS
from collaborative import Bank
from ablations import configure,NAMES as ABLATIONS,grid
from consensus_prior import DiscriminantBank,RHOS,NAMES as PRIOR_NAMES

def tasks(letter,subject,include_eeg=False):
    if include_eeg:
        from eegnet_benchmark import record
        e=record(letter,subject,'E')
    else:e=data_record(letter,subject,'E')
    out=[]
    if letter=='A':
        sessions=[(0,np.arange(len(e['y'])),96)]
        # First two runs each contain 12/class; remaining four runs are a fixed test suffix.
        assert np.all(np.bincount(e['y'][:96])>=20)
    else:sessions=[(int(run),np.flatnonzero(e['run']==run),80) for run in np.unique(e['run'])]
    for session,all_ix,prefix in sessions:
        assert len(all_ix)>prefix and np.all(np.bincount(e['y'][all_ix[:prefix]])>=20)
        cal_ix=all_ix[:prefix];test_ix=all_ix[prefix:]
        out.append(dict(session=session,pool={k:v[cal_ix] for k,v in e.items()},
                        test={k:v[test_ix] for k,v in e.items()},pool_indices=cal_ix,test_indices=test_ix))
    return out

def core_configs(name):
    if name in ABLATIONS:return grid(name)
    return [(a,r,g) for a in ALPHAS for r in REGS for g in STACK_REGS]

def core_weights(bank,xc,yc,name,reg,gamma):
    if name in ABLATIONS:return configure(bank,xc,yc,name,reg,gamma)
    bank.fit_calibration(xc,yc,reg,gamma)
    if name=='EA pooled':return bank.pool
    if name=='Uniform experts':return bank.experts.mean(0)
    full=bank.weights+bank.delta
    if name=='Target ridge':return full[-1]
    if name=='Pooled residual':return full[0]
    if name=='Uniform residual':return full[1:-1].mean(0)
    if name=='Best LOO residual':return full[bank.loo_loss.argmin()]
    if name=='Calibration aggregation':return np.einsum('e,edk->dk',bank.mixture,full)
    raise KeyError(name)

CORE=['EA pooled','Uniform experts','Target ridge','Pooled residual','Uniform residual',
      'Best LOO residual','Calibration aggregation']+ABLATIONS

def score_record(rows,method,q,config,y,pred):
    rows.append(dict(method=method,q=q,config=json.dumps(config),accuracy=float((y==pred).mean())))

def run(letter):
    dest=ROOT/'results'/'session_v1'/letter;dest.mkdir(parents=True,exist_ok=True)
    tr={s:data_record(letter,s,'T') for s in range(1,10)}
    al={s:(features(d['cov'].astype(float),d['cov'].mean(0).astype(float)),d['y']) for s,d in tr.items()}
    cases={s:tasks(letter,s) for s in tr};results=[]
    for target in tr:
        others=[s for s in tr if s!=target];rows=[];start=time.perf_counter()
        for h in others:
            domains=[al[s] for s in others if s!=h]
            pre=[]
            for task in cases[h]:
                p=task['pool'];test=task['test']
                for q in BUDGETS:
                    ids=support(p['y'],q);cc=p['cov'][ids].astype(float);yc=p['y'][ids]
                    xc=features(cc,cc.mean(0));xt=features(test['cov'].astype(float),cc.mean(0))
                    pre.append((q,xc,yc,xt,test['y']))
                    for (name,param),pred in standalone(cc,yc,test['cov'].astype(float)).items():
                        score_record(rows,name,q,[param],test['y'],pred)
            for alpha in ALPHAS:
                bank=Bank(domains,alpha);prior=DiscriminantBank(domains,alpha)
                for q,xc,yc,xt,yt in pre:
                    zt=bank.transform(xt)
                    # Avoid duplicate raw-source endpoints across irrelevant correction/weight parameters.
                    for name in CORE:
                        configs=core_configs(name)
                        if name in ['EA pooled','Uniform experts']:configs=[(alpha,.1,.01)]
                        elif name in ['Target ridge','Pooled residual','Uniform residual','Best LOO residual']:
                            configs=[(alpha,r,.01) for r in REGS]
                        for a,reg,gamma in configs:
                            if a!=alpha:continue
                            W=core_weights(bank,xc,yc,name,reg,gamma)
                            score_record(rows,name,q,[a,reg,gamma],yt,(zt@W+1/bank.k).argmax(1))
                    for name in PRIOR_NAMES:
                        for reg in REGS:
                            for rho in ([1.] if name=='Discriminant subspace only' else RHOS):
                                W=prior.adapt_weights(xc,yc,reg,rho,name)
                                score_record(rows,name,q,[alpha,reg,rho],yt,(prior.transform(xt)@W+1/prior.k).argmax(1))
        cv=pd.DataFrame(rows);cv.to_csv(dest/f'subject_{target:02d}_inner.csv',index=False)
        methods=sorted(cv.method.unique());chosen={}
        for q in BUDGETS:
            for name in methods:
                m=cv[(cv.method==name)&(cv.q==q)].groupby('config').accuracy.mean()
                chosen[f'{q}|{name}']=json.loads(m.idxmax())
        (dest/f'subject_{target:02d}_selection.json').write_text(json.dumps(chosen,indent=2))
        domains=[al[s] for s in others]
        for task in cases[target]:
            p=task['pool'];test=task['test']
            for q in BUDGETS:
                ids=support(p['y'],q);cc=p['cov'][ids].astype(float);yc=p['y'][ids]
                xc=features(cc,cc.mean(0));xt=features(test['cov'].astype(float),cc.mean(0));predictions={}
                independent=standalone(cc,yc,test['cov'].astype(float))
                for name in methods:
                    config=chosen[f'{q}|{name}']
                    if name in ['Target FB-TS ridge','Target TS-LDA','FB-CSP-LDA']:
                        pred=independent[(name,config[0])]
                    else:
                        a,reg,third=config
                        bank=DiscriminantBank(domains,a) if name in PRIOR_NAMES else Bank(domains,a)
                        W=bank.adapt_weights(xc,yc,reg,third,name) if name in PRIOR_NAMES else core_weights(bank,xc,yc,name,reg,third)
                        pred=(bank.transform(xt)@W+1/bank.k).argmax(1)
                        if name in ['Calibration aggregation','Reliable discriminant prior','Uniform residual','Pooled residual']:
                            np.savez_compressed(dest/f'subject_{target:02d}_session{task["session"]}_q{q:02d}_{name.replace(" ","_")}_model.npz',
                                W=W,mu=bank.mu,scale=bank.scale,reference=cc.mean(0),config=config)
                    predictions[name]=pred
                    results.append(dict(dataset=letter,subject=target,session=task['session'],q=q,method=name,
                                        n_cal=len(ids),n_test=len(test['y']),config=json.dumps(config),**evaluate_metrics(test['y'],pred)))
                np.savez_compressed(dest/f'subject_{target:02d}_session{task["session"]}_q{q:02d}_predictions.npz',
                                    y=test['y'],artifacts=test['artifacts'],calibration_indices=task['pool_indices'][ids],
                                    test_indices=task['test_indices'],**predictions)
        pd.DataFrame(results).to_csv(dest/'metrics.csv',index=False)
        print('SESSION',letter,target,'done seconds',round(time.perf_counter()-start,1),flush=True)

if __name__=='__main__':
    dest=ROOT/'results'/'session_v1';dest.mkdir(parents=True,exist_ok=True)
    (dest/'frozen_config.json').write_text(json.dumps(dict(status='exploratory protocol aligned with user calibration-then-decode workflow',
        calibration='A E first 96 trials; B each E session first 80 trials; select first q/class only',
        test='fixed chronological suffix; same trials for all calibration budgets',
        source='other-user T only; inner pseudo-target E-prefix to E-suffix; average sessions within subject',
        alpha=ALPHAS,residual=REGS,gamma=STACK_REGS,rho=RHOS,methods=CORE+PRIOR_NAMES,
        sha256=hashlib.sha256(open(__file__,'rb').read()).hexdigest()),indent=2))
    with threadpool_limits(limits=2):
        for letter in ['A','B']:run(letter)
