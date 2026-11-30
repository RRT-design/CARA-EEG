"""Exploratory source-discriminant prior, with temporal-block reliability.

Unlike a covariance of inter-user parameter deviations, this prior represents
task-discriminative directions themselves. All labels used for source models
and their reliability are from source T recordings.
"""
import json,time,hashlib
import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits
from collaborative import Bank,ridge_weights
from pilot import ROOT,features,support
from benchmark import data_record,evaluate_metrics,ALPHAS,REGS,BUDGETS

RHOS=[0,.25,.5,.75,.9,1.]
NAMES=['Reliable discriminant prior','Uniform discriminant prior','Discriminant subspace only']

class DiscriminantBank(Bank):
    def __init__(self,domains,alpha):
        super().__init__(domains,alpha)
        reliability=[]
        for x,y in domains:
            n=len(y)//2;z=self.transform(x)
            w0=ridge_weights(z[:n],y[:n],self.k,alpha)
            w1=ridge_weights(z[n:],y[n:],self.k,alpha)
            a=balanced_accuracy_score(y[n:],(z[n:]@w0+1/self.k).argmax(1))
            b=balanced_accuracy_score(y[:n],(z[:n]@w1+1/self.k).argmax(1))
            reliability.append(max((a+b)/2-1/self.k,0))
        self.reliability=np.asarray(reliability)
        d=self.pool.shape[0]
        self.factors={}
        for name,r in [('Reliable discriminant prior',np.maximum(self.reliability,1e-3)),
                       ('Uniform discriminant prior',np.ones(len(domains))),
                       ('Discriminant subspace only',np.maximum(self.reliability,1e-3))]:
            L=(self.experts*np.sqrt(r)[:,None,None]).transpose(1,0,2).reshape(d,-1)
            self.factors[name]=L*np.sqrt(d/max((L*L).sum(),1e-15))
    def adapt_weights(self,xc,y,reg,rho,name):
        if name=='Discriminant subspace only':rho=1.
        z=self.transform(xc);E=np.eye(self.k)[y]-1/self.k-z@self.pool
        L=self.factors[name];a=z@L
        G=(1-rho)*(z@z.T)+rho*(a@a.T)+reg*len(z)*np.eye(len(z))
        v=solve(G,E,assume_a='pos')
        return self.pool+(1-rho)*z.T@v+rho*L@(a.T@v)

def run(letter):
    dest=ROOT/'results'/'consensus_v1'/letter;dest.mkdir(parents=True,exist_ok=True)
    tr={s:data_record(letter,s,'T') for s in range(1,10)}
    al={s:(features(d['cov'].astype(float),d['cov'].mean(0).astype(float)),d['y']) for s,d in tr.items()}
    ev={s:data_record(letter,s,'E') for s in tr};results=[]
    for target in tr:
        others=[s for s in tr if s!=target];rows=[];start=time.perf_counter()
        for h in others:
            domains=[al[s] for s in others if s!=h];d=tr[h];e=ev[h];pre={}
            for q in BUDGETS:
                ix=support(d['y'],q);cc=d['cov'][ix].astype(float)
                pre[q]=(features(cc,cc.mean(0)),d['y'][ix],features(e['cov'].astype(float),cc.mean(0)))
            for alpha in ALPHAS:
                bank=DiscriminantBank(domains,alpha)
                for q,(xc,yc,xt) in pre.items():
                    zt=bank.transform(xt)
                    for reg in REGS:
                        for name in NAMES:
                            rhos=[1.] if name=='Discriminant subspace only' else RHOS
                            for rho in rhos:
                                W=bank.adapt_weights(xc,yc,reg,rho,name)
                                pred=(zt@W+1/bank.k).argmax(1)
                                rows.append(dict(method=name,q=q,config=json.dumps([alpha,reg,rho]),
                                                 accuracy=float((pred==e['y']).mean())))
        cv=pd.DataFrame(rows);cv.to_csv(dest/f'subject_{target:02d}_inner.csv',index=False)
        chosen={};d=tr[target];e=ev[target];domains=[al[s] for s in others]
        for q in BUDGETS:
            ix=support(d['y'],q);cc=d['cov'][ix].astype(float);xc=features(cc,cc.mean(0));yc=d['y'][ix]
            xt=features(e['cov'].astype(float),cc.mean(0));preds={}
            for name in NAMES:
                m=cv[(cv.method==name)&(cv.q==q)].groupby('config').accuracy.mean()
                config=json.loads(m.idxmax());chosen[f'{q}|{name}']=config
                a,reg,rho=config;source_start=time.perf_counter();bank=DiscriminantBank(domains,a)
                source_seconds=time.perf_counter()-source_start
                cal_start=time.perf_counter();W=bank.adapt_weights(xc,yc,reg,rho,name)
                cal_seconds=time.perf_counter()-cal_start;pred=(bank.transform(xt)@W+1/bank.k).argmax(1);preds[name]=pred
                np.savez_compressed(dest/f'subject_{target:02d}_q{q:02d}_{name.replace(" ","_")}_model.npz',
                                    W=W,mu=bank.mu,scale=bank.scale,reliability=bank.reliability,
                                    config=config,reference=cc.mean(0),calibration_indices=ix)
                for session in np.unique(e['run']):
                    si=e['run']==session
                    results.append(dict(dataset=letter,subject=target,q=q,method=name,session=int(session),
                                        source_seconds=source_seconds,calibration_seconds=cal_seconds,
                                        config=json.dumps(config),**evaluate_metrics(e['y'][si],pred[si])))
            np.savez_compressed(dest/f'subject_{target:02d}_q{q:02d}_predictions.npz',y=e['y'],session=e['run'],artifacts=e['artifacts'],**preds)
        (dest/f'subject_{target:02d}_selection.json').write_text(json.dumps(chosen,indent=2))
        pd.DataFrame(results).to_csv(dest/'metrics.csv',index=False)
        print('CONSENSUS',letter,target,'done seconds',round(time.perf_counter()-start,1),flush=True)

if __name__=='__main__':
    dest=ROOT/'results'/'consensus_v1';dest.mkdir(parents=True,exist_ok=True)
    (dest/'frozen_config.json').write_text(json.dumps(dict(methods=NAMES,alpha=ALPHAS,residual=REGS,rho=RHOS,
                        status='exploratory extension following v1 and variance-prior experiments',
                        source_labels='T only; temporal halves; reliability=max(block balanced accuracy-chance,0.001)',
                        sha256=hashlib.sha256(open(__file__,'rb').read()).hexdigest()),indent=2))
    with threadpool_limits(limits=2):
        for letter in ['A','B']:run(letter)
