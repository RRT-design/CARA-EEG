"""Source-only nested ablations. Keep all variants regardless of their ranking."""
import json,time,hashlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from collaborative import Bank
from pilot import ROOT,features,support
from benchmark import data_record,evaluate_metrics,ALPHAS,REGS,STACK_REGS,BUDGETS

NAMES=['Unregularized aggregation','Raw calibrated stacking','Pooled-target blend','Training-risk aggregation']

def training_risk_weights(bank,xc,yc,gamma):
    z=bank.transform(xc);Y=np.eye(bank.k)[yc]
    p=(np.einsum('nd,edk->enk',z,bank.weights+bank.delta)+1/bank.k).reshape(len(bank.weights),-1).T
    v=Y.reshape(-1);prior=np.zeros(len(bank.weights));prior[0]=1
    f=lambda w:np.mean((p@w-v)**2)+gamma*np.sum((w-prior)**2)
    g=lambda w:2*p.T@(p@w-v)/len(v)+2*gamma*(w-prior)
    r=minimize(f,prior,jac=g,method='SLSQP',bounds=[(0,1)]*len(prior),
               constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones_like(w))],
               options=dict(ftol=1e-10,maxiter=100))
    if not r.success:raise RuntimeError(r.message)
    bank.mixture=r.x

def configure(bank,xc,yc,name,reg,gamma):
    if name=='Raw calibrated stacking':reg=1e10
    if name=='Unregularized aggregation':gamma=0
    original=bank.weights
    if name=='Pooled-target blend':bank.weights=original[[0,-1]]
    bank.fit_calibration(xc,yc,reg,gamma)
    if name=='Training-risk aggregation':training_risk_weights(bank,xc,yc,gamma)
    w=np.einsum('e,edk->dk',bank.mixture,bank.weights+bank.delta)
    bank.weights=original
    return w

def grid(name):
    regs=[0] if name=='Raw calibrated stacking' else REGS
    gammas=[0] if name=='Unregularized aggregation' else STACK_REGS
    return [(a,r,g) for a in ALPHAS for r in regs for g in gammas]

def run(letter):
    dest=ROOT/'results'/'ablations_v1'/letter;dest.mkdir(parents=True,exist_ok=True)
    tr={s:data_record(letter,s,'T') for s in range(1,10)}
    aligned={s:(features(d['cov'].astype(float),d['cov'].mean(0).astype(float)),d['y']) for s,d in tr.items()}
    ev={s:data_record(letter,s,'E') for s in tr}
    results=[]
    for target in tr:
        others=[s for s in tr if s!=target];rows=[];start=time.perf_counter()
        for h in others:
            domains=[aligned[s] for s in others if s!=h];d=tr[h];e=ev[h]
            pre={}
            for q in BUDGETS:
                ix=support(d['y'],q);c=d['cov'][ix].astype(float)
                pre[q]=(features(c,c.mean(0)),d['y'][ix],features(e['cov'].astype(float),c.mean(0)))
            for alpha in ALPHAS:
                bank=Bank(domains,alpha)
                for q,(xc,yc,xt) in pre.items():
                    zt=bank.transform(xt)
                    for name in NAMES:
                        for a,reg,gamma in grid(name):
                            if a!=alpha:continue
                            w=configure(bank,xc,yc,name,reg,gamma)
                            pred=(zt@w+1/bank.k).argmax(1)
                            rows.append(dict(method=name,q=q,config=json.dumps([a,reg,gamma]),
                                             accuracy=float((pred==e['y']).mean())))
        df=pd.DataFrame(rows);df.to_csv(dest/f'subject_{target:02d}_inner.csv',index=False)
        selection={}
        d=tr[target];e=ev[target];domains=[aligned[s] for s in others]
        for q in BUDGETS:
            ix=support(d['y'],q);cc=d['cov'][ix].astype(float);xc=features(cc,cc.mean(0));yc=d['y'][ix]
            xt=features(e['cov'].astype(float),cc.mean(0));preds={}
            for name in NAMES:
                m=df[(df.method==name)&(df.q==q)].groupby('config').accuracy.mean()
                chosen=json.loads(m.idxmax());a,reg,gamma=chosen;selection[f'{q}|{name}']=chosen
                bank=Bank(domains,a);w=configure(bank,xc,yc,name,reg,gamma)
                pred=(bank.transform(xt)@w+1/bank.k).argmax(1);preds[name]=pred
                for session in np.unique(e['run']):
                    si=e['run']==session
                    results.append(dict(dataset=letter,subject=target,q=q,method=name,session=int(session),
                                        **evaluate_metrics(e['y'][si],pred[si])))
            np.savez_compressed(dest/f'subject_{target:02d}_q{q:02d}.npz',y=e['y'],session=e['run'],**preds)
        (dest/f'subject_{target:02d}_selection.json').write_text(json.dumps(selection,indent=2))
        pd.DataFrame(results).to_csv(dest/'metrics.csv',index=False)
        print('ABLATION',letter,target,'done seconds',round(time.perf_counter()-start,1),flush=True)

if __name__=='__main__':
    dest=ROOT/'results'/'ablations_v1';dest.mkdir(parents=True,exist_ok=True)
    (dest/'frozen_config.json').write_text(json.dumps(dict(methods=NAMES,alpha=ALPHAS,residual=REGS,gamma=STACK_REGS,
                                                        sha256=hashlib.sha256(open(__file__,'rb').read()).hexdigest()),indent=2))
    with threadpool_limits(limits=2):
        for letter in ['A','B']:run(letter)
