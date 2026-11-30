"""Exploratory CARA risk adjustment, selected entirely with source users.

tau=0 uses fitted calibration predictions; tau=1 is conditional PRESS; tau=.5
shrinks the leverage correction. These are prediction-risk surrogates, not
unbiased estimates of future session error. All variants are retained.
"""
import json,time,hashlib
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from pilot import ROOT,features,support
from collaborative import Bank
from benchmark import data_record,evaluate_metrics,ALPHAS,REGS,STACK_REGS,BUDGETS
from session_benchmark import tasks

TAUS=[0.,.5,1.]
METHOD='Adaptive CARA'

def calibration_statistics(bank,x,y,reg):
    z=bank.transform(x);Y=np.eye(bank.k)[y]
    A=z@z.T+reg*len(z)*np.eye(len(z))
    H=solve(A,z@z.T,assume_a='pos')
    raw=np.einsum('nd,edk->enk',z,bank.weights)+1/bank.k
    residual=Y[None]-raw
    tmp=solve(A,residual.transpose(1,0,2).reshape(len(z),-1),assume_a='pos')
    delta=np.einsum('dn,enk->edk',z.T,tmp.reshape(len(z),len(raw),bank.k).transpose(1,0,2))
    fitted=raw+np.einsum('nm,emk->enk',H,residual)
    return bank.weights+delta,Y,fitted,np.diag(H)

def coordinate(full,Y,fitted,h,tau,gamma):
    L=Y[None]-(Y[None]-fitted)/np.maximum(1-tau*h[None,:,None],1e-8)
    p=L.reshape(len(full),-1);v=Y.reshape(-1);prior=np.zeros(len(full));prior[0]=1
    Q=p@p.T/len(v)+gamma*np.eye(len(full));b=p@v/len(v)+gamma*prior
    opt=minimize(lambda w:w@Q@w-2*b@w,prior,jac=lambda w:2*(Q@w-b),method='SLSQP',
        bounds=[(0,1)]*len(full),constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones_like(w))],
        options=dict(ftol=1e-10,maxiter=100))
    if not opt.success:raise RuntimeError(opt.message)
    return np.einsum('e,edk->dk',opt.x,full),opt.x

def select(df,q,fixed_tau=None):
    sub=df[df.q==q]
    if fixed_tau is not None:sub=sub[sub.tau==fixed_tau]
    m=sub.groupby('config').accuracy.mean();best=m.max();ties=list(m.index[m>=best-1e-12])
    # Preserve conditional PRESS as the default when source validation cannot
    # distinguish risk adjustments. Other ties keep the original tuple ordering.
    chosen=sorted(ties,key=lambda s:(-json.loads(s)[3],s))[0]
    return json.loads(chosen)

def run(letter):
    base=ROOT/'results'/'adaptive_risk_v1'/letter;base.mkdir(parents=True,exist_ok=True)
    tr={s:data_record(letter,s,'T') for s in range(1,10)}
    al={s:(features(d['cov'].astype(float),d['cov'].mean(0).astype(float)),d['y']) for s,d in tr.items()}
    cases={s:tasks(letter,s) for s in tr};rows_out=[]
    for target in tr:
        others=[s for s in tr if s!=target];start=time.perf_counter();cv=[]
        for h in others:
            domains=[al[s] for s in others if s!=h];pre=[]
            for task in cases[h]:
                for q in BUDGETS:
                    for protocol in ['session','reuse']:
                        pool=task['pool'] if protocol=='session' else tr[h]
                        ix=support(pool['y'],q);cc=pool['cov'][ix].astype(float)
                        pre.append((protocol,q,features(cc,cc.mean(0)),pool['y'][ix],
                                    features(task['test']['cov'].astype(float),cc.mean(0)),task['test']['y']))
            for alpha in ALPHAS:
                bank=Bank(domains,alpha)
                for protocol,q,xc,yc,xt,yt in pre:
                    zt=bank.transform(xt)
                    for reg in REGS:
                        full,Y,fitted,hdiag=calibration_statistics(bank,xc,yc,reg)
                        for tau in TAUS:
                            for gamma in STACK_REGS:
                                W,w=coordinate(full,Y,fitted,hdiag,tau,gamma)
                                pred=(zt@W+1/bank.k).argmax(1)
                                cv.append(dict(protocol=protocol,q=q,tau=tau,config=json.dumps([alpha,reg,gamma,tau]),
                                               accuracy=float((pred==yt).mean())))
        df=pd.DataFrame(cv);df.to_csv(base/f'subject_{target:02d}_inner.csv',index=False)
        selection={}
        domains=[al[s] for s in others]
        for protocol in ['session','reuse']:
            part=df[df.protocol==protocol]
            for q in BUDGETS:
                selection[f'{protocol}|{q}|{METHOD}']=select(part,q)
                for tau in TAUS:selection[f'{protocol}|{q}|CARA tau={tau:g}']=select(part,q,tau)
        (base/f'subject_{target:02d}_selection.json').write_text(json.dumps(selection,indent=2))
        for task in cases[target]:
            for protocol in ['session','reuse']:
                pool=task['pool'] if protocol=='session' else tr[target]
                for q in BUDGETS:
                    ix=support(pool['y'],q);cc=pool['cov'][ix].astype(float)
                    xc=features(cc,cc.mean(0));yc=pool['y'][ix]
                    xt=features(task['test']['cov'].astype(float),cc.mean(0));predictions={}
                    for name in [METHOD]+[f'CARA tau={t:g}' for t in TAUS]:
                        a,reg,gamma,tau=selection[f'{protocol}|{q}|{name}'];bank=Bank(domains,a)
                        full,Y,fitted,hdiag=calibration_statistics(bank,xc,yc,reg)
                        W,w=coordinate(full,Y,fitted,hdiag,tau,gamma)
                        pred=(bank.transform(xt)@W+1/bank.k).argmax(1);predictions[name]=pred
                        rows_out.append(dict(dataset=letter,subject=target,session=task['session'],protocol=protocol,q=q,
                                             method=name,config=json.dumps([a,reg,gamma,tau]),n_cal=len(ix),n_test=len(pred),
                                             **evaluate_metrics(task['test']['y'],pred)))
                        if name==METHOD:
                            np.savez_compressed(base/f'subject_{target:02d}_{protocol}_session{task["session"]}_q{q:02d}_model.npz',
                               W=W,weights=w,mu=bank.mu,scale=bank.scale,reference=cc.mean(0),config=[a,reg,gamma,tau])
                    np.savez_compressed(base/f'subject_{target:02d}_{protocol}_session{task["session"]}_q{q:02d}_predictions.npz',
                                        y=task['test']['y'],artifacts=task['test']['artifacts'],test_indices=task['test_indices'],**predictions)
        pd.DataFrame(rows_out).to_csv(base/'metrics.csv',index=False)
        print('ADAPTIVE RISK',letter,target,'done seconds',round(time.perf_counter()-start,1),flush=True)

if __name__=='__main__':
    base=ROOT/'results'/'adaptive_risk_v1';base.mkdir(parents=True,exist_ok=True)
    (base/'frozen_config.json').write_text(json.dumps(dict(alpha=ALPHAS,residual=REGS,gamma=STACK_REGS,tau=TAUS,
          status='exploratory extension; public benchmark method development, source-only fitted hyperparameters',
          protocols='session prefix and reuse of T calibration; identical E suffix test trials',
          tie='prefer tau=1 when validation means tie, then lexical tuple',
          sha256=hashlib.sha256(open(__file__,'rb').read()).hexdigest()),indent=2))
    with threadpool_limits(limits=2):
        for letter in ['A','B']:run(letter)
