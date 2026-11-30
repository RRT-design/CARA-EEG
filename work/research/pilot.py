"""Training-session-only development. Evaluation recordings are not opened.

This script is exploratory. It does not generate the final paper's test table.
"""
from pathlib import Path
import os, json, time
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
from scipy.special import softmax
from scipy.linalg import solve
from sklearn.metrics import accuracy_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]

def symfun(a, f):
    val,vec=np.linalg.eigh(a)
    return (vec*f(np.maximum(val,1e-10))[...,None,:])@vec.swapaxes(-1,-2)

def features(cov, reference):
    w=symfun(reference,lambda x:1/np.sqrt(x))
    z=w[None]@cov@w[None]
    z=symfun(z,np.log)
    p=z.shape[-1]; i,j=np.triu_indices(p)
    z=z[...,i,j]*np.where(i==j,1,np.sqrt(2))
    return z.reshape(len(z),-1)

def support(y,q):
    return np.sort(np.concatenate([np.flatnonzero(y==c)[:q] for c in np.unique(y)]))

def get_data(letter,subject):
    with np.load(ROOT/'cache'/f'{letter}{subject:02d}T.npz') as d:
        ix=np.ones(len(d['y']),bool) if letter=='A' else d['run']==2
        return d['cov'][ix].astype(float),d['y'][ix]

class Ridge:
    def __init__(self,alpha=0.1):self.alpha=alpha
    def fit(self,x,y,k):
        self.mu=x.mean(0); self.scale=np.maximum(x.std(0),0.05)
        z=(x-self.mu)/self.scale/np.sqrt(x.shape[1])
        Y=np.eye(k)[y];self.bias=Y.mean(0);Y-=self.bias
        a=self.alpha*len(x)
        if z.shape[0]<z.shape[1]:
            self.W=z.T@solve(z@z.T+a*np.eye(len(z)),Y,assume_a='pos')
        else:self.W=solve(z.T@z+a*np.eye(z.shape[1]),z.T@Y,assume_a='pos')
        return self
    def decision(self,x):return ((x-self.mu)/self.scale/np.sqrt(x.shape[1]))@self.W+self.bias

def adapt(prior,x,y,test,alpha=0.1):
    # Convex ridge residual adaptation in the prior's source feature coordinates.
    z=(x-prior.mu)/prior.scale/np.sqrt(x.shape[1])
    zt=(test-prior.mu)/prior.scale/np.sqrt(test.shape[1])
    residual=np.eye(prior.W.shape[1])[y]-prior.decision(x)
    correction=z.T@solve(z@z.T+alpha*len(x)*np.eye(len(x)),residual,assume_a='pos')
    return prior.decision(test)+zt@correction

def run(letter):
    data={s:get_data(letter,s) for s in range(1,10)}
    aligned={s:(features(c,c.mean(0)),y) for s,(c,y) in data.items()}
    rows=[]
    # Development uses only first-session T data, with chronological suffixes.
    for target in range(1,10):
        sources=[s for s in data if s!=target]
        xs=np.concatenate([aligned[s][0] for s in sources]);ys=np.concatenate([aligned[s][1] for s in sources])
        k=len(np.unique(ys)); c,y=data[target]
        for q in [5,10,20]:
            ids=support(y,q); remaining=np.setdiff1d(np.arange(len(y)),ids)
            # Test trials strictly follow the final selected calibration trial.
            remaining=remaining[remaining>ids.max()]
            if len(remaining)<20:continue
            x=features(c,c[ids].mean(0));xc=x[ids];xt=x[remaining];yc=y[ids];yt=y[remaining]
            for alpha in [.001,.01,.1,1.]:
                start=time.perf_counter();prior=Ridge(alpha).fit(xs,ys,k)
                scores={'EA pooled':prior.decision(xt),'Target ridge':Ridge(alpha).fit(xc,yc,k).decision(xt)}
                experts=[Ridge(alpha).fit(*aligned[s],k) for s in sources]
                scores['Uniform experts']=np.mean([m.decision(xt) for m in experts],axis=0)
                for reg in [.001,.01,.1,1.]:scores[f'Residual {reg}']=adapt(prior,xc,yc,xt,reg)
                for name,pred in scores.items():
                    rows.append(dict(dataset=letter,target=target,q=q,alpha=alpha,method=name,
                                     accuracy=accuracy_score(yt,pred.argmax(1)),n_test=len(yt)))
                print(letter,target,q,alpha,'done',round(time.perf_counter()-start,2),flush=True)
        (ROOT/'research'/f'pilot_{letter}.json').write_text(json.dumps(rows,indent=2))
    import pandas as pd
    df=pd.DataFrame(rows)
    print(df.groupby(['q','method','alpha']).accuracy.mean().unstack('alpha').round(4).to_string(),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2):
        for letter in ['A','B']:run(letter)
