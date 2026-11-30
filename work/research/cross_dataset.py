"""A<->B transfer with no other target-dataset users in model selection.

Harmonizes nominal C3/Cz/C4 and left/right imagery only. A is monopolar and B
is bipolar: channel names do not make their recording montages equivalent.
"""
import json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter,sosfilt
from threadpoolctl import threadpool_limits
from preprocess import oas_batch,BANDS
from pilot import ROOT,features,support
from benchmark import data_record,standalone,evaluate_metrics,ALPHAS,REGS,STACK_REGS,BUDGETS
from collaborative import Bank
from adaptive_risk import calibration_statistics,coordinate,TAUS,METHOD

def three_record(letter,s,split):
    if letter=='B':return data_record(letter,s,split)
    path=ROOT/'cache3'/f'A{s:02d}{split}.npz'
    if not path.exists():
        cells=loadmat(ROOT/'data'/'001-2014'/f'A{s:02d}{split}.mat',simplify_cells=True)['data']
        covs=[];ys=[];runs=[];flags=[]
        for rid,run in enumerate(cells):
            yy=np.atleast_1d(run['y']).astype(int)-1
            if len(yy)==0:continue
            x=run['X'][:,[7,9,11]].astype(float) # Nominal C3, Cz, C4 in the official montage.
            starts=np.atleast_1d(run['trial']).astype(int)-1
            ix=starts[:,None]+np.arange(625,1500)
            bands=[]
            for low,high in BANDS:
                xx=sosfilt(butter(4,[low,high],btype='bandpass',fs=250,output='sos'),x,axis=0)
                bands.append(oas_batch(xx[ix].transpose(0,2,1)))
            covs.append(np.stack(bands,axis=1));ys.append(yy);runs.append(np.full(len(yy),rid));flags.append(np.asarray(run['artifacts']).reshape(-1))
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,cov=np.concatenate(covs).astype(np.float32),y=np.concatenate(ys),run=np.concatenate(runs),artifacts=np.concatenate(flags))
    with np.load(path) as p:return {key:p[key] for key in ['cov','y','run','artifacts']}

def cases(letter,s):
    d=three_record(letter,s,'E')
    ss=[(0,np.arange(len(d['y'])),96)] if letter=='A' else [(int(r),np.flatnonzero(d['run']==r),80) for r in np.unique(d['run'])]
    out=[]
    for session,ix,n in ss:
        p=ix[:n];t=ix[n:]
        if letter=='A':p=p[d['y'][p]<2];t=t[d['y'][t]<2]
        out.append(dict(session=session,pool={k:v[p] for k,v in d.items()},test={k:v[t] for k,v in d.items()},test_indices=t,pool_indices=p))
    return out

def select(df,q,method):
    sub=df[(df.q==q)&(df.method==method)];m=sub.groupby('config').accuracy.mean();best=m.max()
    ties=list(m.index[m>=best-1e-12]);pick=sorted(ties,key=lambda s:(-json.loads(s)[3],s))[0]
    return json.loads(pick)

def run(source,target):
    dest=ROOT/'results'/'cross_dataset_v1'/f'{source}_to_{target}';dest.mkdir(parents=True,exist_ok=True)
    tr={s:three_record(source,s,'T') for s in range(1,10)}
    for s,d in list(tr.items()):
        ix=d['y']<2;tr[s]={k:v[ix] for k,v in d.items()}
    al={s:(features(d['cov'].astype(float),d['cov'].mean(0).astype(float)),d['y']) for s,d in tr.items()}
    cv=[]
    for h in tr:
        domains=[al[s] for s in tr if s!=h];pre=[]
        for task in cases(source,h):
            for q in BUDGETS:
                p=task['pool'];e=task['test'];ids=support(p['y'],q);cc=p['cov'][ids].astype(float);yc=p['y'][ids]
                xc=features(cc,cc.mean(0));xt=features(e['cov'].astype(float),cc.mean(0));pre.append((q,xc,yc,xt,e['y']))
                for (name,param),pred in standalone(cc,yc,e['cov'].astype(float)).items():
                    cv.append(dict(q=q,method=name,config=json.dumps([param,0,0,1]),accuracy=float((pred==e['y']).mean())))
        for a in ALPHAS:
            bank=Bank(domains,a)
            for q,xc,yc,xt,yt in pre:
                zt=bank.transform(xt)
                for reg in REGS:
                    full,Y,fitted,hdiag=calibration_statistics(bank,xc,yc,reg)
                    for name,W in [('Pooled residual',full[0]),('Uniform residual',full[1:-1].mean(0)),('EA pooled',bank.pool)]:
                        cv.append(dict(q=q,method=name,config=json.dumps([a,reg,.01,1]),accuracy=float(((zt@W+1/bank.k).argmax(1)==yt).mean())))
                    for tau in TAUS:
                        for gamma in STACK_REGS:
                            W,w=coordinate(full,Y,fitted,hdiag,tau,gamma);acc=float(((zt@W+1/bank.k).argmax(1)==yt).mean())
                            cv.append(dict(q=q,method=METHOD,config=json.dumps([a,reg,gamma,tau]),accuracy=acc))
                            if tau==1:cv.append(dict(q=q,method='CARA tau=1',config=json.dumps([a,reg,gamma,tau]),accuracy=acc))
        print('CROSS',source,target,'source validation',h,'done',flush=True)
    df=pd.DataFrame(cv);df.to_csv(dest/'source_validation.csv',index=False)
    methods=sorted(df.method.unique());chosen={f'{q}|{m}':select(df,q,m) for q in BUDGETS for m in methods}
    (dest/'selection.json').write_text(json.dumps(chosen,indent=2))
    # No recordings from other target users enter this selection or source bank.
    domains=[al[s] for s in tr];rows=[]
    for user in range(1,10):
        for task in cases(target,user):
            for q in BUDGETS:
                p=task['pool'];e=task['test'];ids=support(p['y'],q);cc=p['cov'][ids].astype(float);yc=p['y'][ids]
                xc=features(cc,cc.mean(0));xt=features(e['cov'].astype(float),cc.mean(0));independent=standalone(cc,yc,e['cov'].astype(float));predictions={}
                for name in methods:
                    a,reg,gamma,tau=chosen[f'{q}|{name}']
                    if name in ['Target FB-TS ridge','Target TS-LDA','FB-CSP-LDA']:pred=independent[(name,a)]
                    else:
                        bank=Bank(domains,a);full,Y,fitted,hdiag=calibration_statistics(bank,xc,yc,reg)
                        if name=='Pooled residual':W=full[0]
                        elif name=='Uniform residual':W=full[1:-1].mean(0)
                        elif name=='EA pooled':W=bank.pool
                        else:W,_=coordinate(full,Y,fitted,hdiag,tau,gamma)
                        pred=(bank.transform(xt)@W+1/bank.k).argmax(1)
                    predictions[name]=pred
                    rows.append(dict(source_dataset=source,dataset=target,subject=user,session=task['session'],q=q,method=name,n_test=len(pred),
                                     **evaluate_metrics(e['y'],pred)))
                np.savez_compressed(dest/f'subject_{user:02d}_session{task["session"]}_q{q:02d}.npz',y=e['y'],test_indices=task['test_indices'],**predictions)
    pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False)
    print('CROSS',source,'TO',target,'COMPLETE',flush=True)

if __name__=='__main__':
    base=ROOT/'results'/'cross_dataset_v1';base.mkdir(parents=True,exist_ok=True)
    (base/'frozen_config.json').write_text(json.dumps(dict(channels=['C3','Cz','C4'],classes=['left hand','right hand'],
         montage_caveat='A monopolar, B bipolar; nominal channels, no asserted montage equivalence',
         selection='source dataset users only; target dataset contributes only q calibration labels per evaluated session',
         alpha=ALPHAS,residual=REGS,gamma=STACK_REGS,tau=TAUS,
         sha256=hashlib.sha256(open(__file__,'rb').read()).hexdigest()),indent=2))
    with threadpool_limits(limits=2):
        run('A','B');run('B','A')
