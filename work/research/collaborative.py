"""Calibration-anchored residual aggregation and explicitly matched baselines.

Novelty is a research question; these routines are not evidence of novelty.
All candidate experts use one source-fitted coordinate scaling.
"""
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
from pilot import features, support, get_data, ROOT

def ridge_weights(z,y,k,alpha):
    yc=np.eye(k)[y]-1/k
    if len(z)<z.shape[1]:
        return z.T@solve(z@z.T+alpha*len(z)*np.eye(len(z)),yc,assume_a='pos')
    return solve(z.T@z+alpha*len(z)*np.eye(z.shape[1]),z.T@yc,assume_a='pos')

class Bank:
    def __init__(self,domains,alpha):
        self.k=len(np.unique(domains[0][1]));self.alpha=alpha
        x=np.concatenate([d[0] for d in domains]);y=np.concatenate([d[1] for d in domains])
        self.mu=x.mean(0);self.scale=np.maximum(x.std(0),0.05)*np.sqrt(x.shape[1])
        self.pool=ridge_weights(self.transform(x),y,self.k,alpha)
        self.experts=np.stack([ridge_weights(self.transform(a),b,self.k,alpha) for a,b in domains])
        self.weights=np.concatenate([self.pool[None],self.experts,np.zeros_like(self.pool)[None]])
    def transform(self,x):return (x-self.mu)/self.scale
    def fit_calibration(self,x,y,reg,stack_reg):
        z=self.transform(x);Y=np.eye(self.k)[y]
        A=z@z.T+reg*len(z)*np.eye(len(z))
        H=solve(A,z@z.T,assume_a='pos')
        raw=np.einsum('nd,edk->enk',z,self.weights)+1/self.k
        resid=Y[None]-raw
        corrected=raw+np.einsum('nm,emk->enk',H,resid)
        loo=Y[None]-(Y[None]-corrected)/np.maximum(1-np.diag(H)[None,:,None],1e-8)
        self.delta=np.einsum('dn,enk->edk',z.T,solve(A,resid.transpose(1,0,2).reshape(len(z),-1),assume_a='pos').reshape(len(z),len(raw),self.k).transpose(1,0,2))
        n_experts=len(raw)
        prior=np.zeros(n_experts);prior[0]=1.0
        p=loo.reshape(n_experts,-1).T;v=Y.reshape(-1)
        def obj(w):
            e=p@w-v
            return np.mean(e**2)+stack_reg*np.sum((w-prior)**2)
        def grad(w):return 2*p.T@(p@w-v)/len(v)+2*stack_reg*(w-prior)
        result=minimize(obj,prior,jac=grad,method='SLSQP',bounds=[(0,1)]*n_experts,
                        constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones_like(w))],
                        options=dict(ftol=1e-10,maxiter=100))
        if not result.success:raise RuntimeError(result.message)
        self.mixture=result.x
        self.loo_loss=((loo-Y[None])**2).mean(axis=(1,2))
        return self
    def scores(self,x):
        z=self.transform(x)
        raw=np.einsum('nd,edk->enk',z,self.weights)+1/self.k
        corrected=raw+np.einsum('nd,edk->enk',z,self.delta)
        return {'EA pooled':raw[0], 'Target ridge':corrected[-1],
                'Uniform experts':raw[1:-1].mean(0), 'Pooled residual':corrected[0],
                'Uniform residual':corrected[1:-1].mean(0),
                'Best LOO residual':corrected[self.loo_loss.argmin()],
                'Calibration aggregation':np.einsum('e,enk->nk',self.mixture,corrected)}

if __name__=='__main__':
    import pandas as pd,json,time
    from sklearn.metrics import accuracy_score
    from threadpoolctl import threadpool_limits
    rows=[]
    with threadpool_limits(limits=2):
        for letter in ['A','B']:
            data={s:get_data(letter,s) for s in range(1,10)}
            aligned={s:(features(c,c.mean(0)),y) for s,(c,y) in data.items()}
            for target in range(1,10):
                domains=[aligned[s] for s in data if s!=target]
                c,y=data[target]
                for alpha in [.001,.01,.1]:
                    bank=Bank(domains,alpha)
                    for q in [5,10,20]:
                        ids=support(y,q);test=np.arange(ids.max()+1,len(y));x=features(c,c[ids].mean(0))
                        for reg in [.03,.1,.3,1.]:
                            for stack_reg in [.001,.01,.1]:
                                bank.fit_calibration(x[ids],y[ids],reg,stack_reg)
                                for name,score in bank.scores(x[test]).items():
                                    rows.append(dict(dataset=letter,target=target,q=q,alpha=alpha,reg=reg,stack_reg=stack_reg,method=name,
                                                     accuracy=accuracy_score(y[test],score.argmax(1))))
                print(letter,target,'done',flush=True)
                (ROOT/'research'/'pilot_collaborative.json').write_text(json.dumps(rows))
    df=pd.DataFrame(rows)
    for letter in ['A','B']:
        for q in [5,10,20]:
            m=df[(df.dataset==letter)&(df.q==q)].groupby(['method','alpha','reg','stack_reg']).accuracy.mean()
            print(letter,q,m.groupby(level=0).max().round(4).to_string(),flush=True)
