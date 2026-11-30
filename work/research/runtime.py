"""Dedicated two-thread CPU timing, after all accuracy experiments.

Update includes alignment/features after cached calibration covariances exist.
Trial latency includes causal filtering, covariance/log features or neural
encoding, and classification. Signal acquisition and historical filter state
accumulation are excluded. Source timing is a reference fold, not a nine-user
median, and excludes hyperparameter selection.
"""
import json,time,copy
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter,sosfilt
from scipy.linalg import eigh,solve
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import f_classif
from threadpoolctl import threadpool_limits
from pilot import ROOT,features,support,symfun,Ridge
from preprocess import BANDS,oas_batch
from benchmark import data_record
from session_benchmark import tasks
from collaborative import Bank
from adaptive_risk import calibration_statistics,coordinate,METHOD

OUT=ROOT.parent/'outputs'/'cscwd2027'
METHODS=[METHOD,'Pooled residual','Uniform residual','Target FB-TS ridge','FB-CSP-LDA','EEGNet-8,2']

def raw_trial(letter,s,global_index):
    ds='001-2014' if letter=='A' else '004-2014';c=22 if letter=='A' else 3
    cells=loadmat(ROOT/'data'/ds/f'{letter}{s:02d}E.mat',simplify_cells=True)['data']
    index=int(global_index)
    for run in cells:
        n=len(np.atleast_1d(run['y']))
        if n==0:continue
        if index>=n:index-=n;continue
        x=run['X'][:,:c].astype(float);start=int(run['trial'][index])-1
        begin,end=(625,1500) if letter=='A' else (875,1875)
        filters=[];states=[]
        for low,high in BANDS:
            sos=butter(4,[low,high],btype='bandpass',fs=250,output='sos')
            zi=np.zeros((len(sos),2,c));_,zf=sosfilt(sos,x[:start],axis=0,zi=zi)
            filters.append(sos);states.append(zf)
        return x[start:start+end],begin,filters,states
    raise IndexError(global_index)

def filtered(raw,begin,filters,states,broad_only=False):
    out=[]
    for b in ([-1] if broad_only else range(len(filters))):
        xx,_=sosfilt(filters[b],raw,axis=0,zi=states[b].copy())
        out.append(xx[begin:].T)
    return out

def trial_cov(raw,begin,filters,states):
    return np.stack([oas_batch(x[None])[0] for x in filtered(raw,begin,filters,states)])[None]

def phi(cov,whitener):
    a=symfun(whitener[None]@cov@whitener[None],np.log)
    i,j=np.triu_indices(a.shape[-1]);return (a[...,i,j]*np.where(i==j,1,np.sqrt(2))).reshape(len(cov),-1)

def fit_csp(c,y,nf):
    k=len(np.unique(y));p=c.shape[-1];ws=[]
    for b in range(6):
        cols=[]
        for cls in range(k if k>2 else 1):
            A=c[y==cls,b].mean(0);B=c[y!=cls,b].mean(0);_,v=eigh(A,A+B)
            cols.append(v[:,[0,p-1] if p<=3 else [0,1,p-2,p-1]])
        ws.append(np.concatenate(cols,axis=1))
    def transform(c):
        out=[]
        for b,w in enumerate(ws):
            power=np.einsum('ci,ncd,di->ni',w,c[:,b],w)
            out.append(np.log(np.maximum(power/power.sum(1,keepdims=True),1e-12)))
        return np.concatenate(out,axis=1)
    x=transform(c);F,_=f_classif(x,y);ix=np.argsort(np.nan_to_num(F,nan=-np.inf))[-min(nf,len(F)):]
    m=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto').fit(x[:,ix],y)
    return lambda cov:m.predict(transform(cov)[:,ix]),sum(w.size for w in ws)+m.coef_.size+m.intercept_.size

def run(letter):
    import torch
    from eegnet_benchmark import EEGNet,record,prepare,train_epoch,loader,train_source,CONFIG
    torch.set_num_threads(2)
    tr={s:data_record(letter,s,'T') for s in range(1,10)}
    al={s:(features(d['cov'].astype(float),d['cov'].mean(0).astype(float)),d['y']) for s,d in tr.items()}
    rows=[];source_rows=[]
    for target in tr:
        cases=tasks(letter,target,include_eeg=True);task=cases[0];p=task['pool'];q=10;ix=support(p['y'],q)
        cc=p['cov'][ix].astype(float);yc=p['y'][ix];raw,begin,filters,states=raw_trial(letter,target,task['test_indices'][0])
        # Accuracy of the timing representation must match the actual cached covariance.
        recomputed=trial_cov(raw,begin,filters,states)
        assert np.allclose(recomputed[0],task['test']['cov'][0],rtol=2e-5,atol=2e-5)
        selection=json.loads((ROOT/'results'/'final_v1'/letter/f'subject_{target:02d}_selection.json').read_text())
        neural=json.loads((ROOT/'results'/'final_neural_v1'/letter/f'subject_{target:02d}_selection.json').read_text())
        domains=[al[s] for s in tr if s!=target];banks={}
        for name in METHODS:
            if name=='EEGNet-8,2':
                continue
            conf=selection[f'10|{name}'];source_seconds=0
            if name in [METHOD,'Pooled residual','Uniform residual']:
                a=conf[0]
                if a not in banks:
                    start=time.perf_counter();banks[a]=Bank(domains,a);banks[a]._timing=time.perf_counter()-start
                bank=banks[a];source_seconds=bank._timing
            update=[];infer=None;count=None
            for rep in range(4):
                start=time.perf_counter()
                if name=='FB-CSP-LDA':
                    classify,count=fit_csp(cc,yc,conf[0])
                    infer=lambda:classify(trial_cov(raw,begin,filters,states))
                else:
                    ref=cc.mean(0);whitener=symfun(ref,lambda x:1/np.sqrt(x));xc=phi(cc,whitener)
                    if name=='Target FB-TS ridge':
                        m=Ridge(conf[0]).fit(xc,yc,len(np.unique(yc)))
                        infer=lambda:m.decision(phi(trial_cov(raw,begin,filters,states),whitener)).argmax(1)
                        count=m.W.size
                    else:
                        if name==METHOD:
                            a,reg,gamma,tau=conf;full,Y,fitted,hdiag=calibration_statistics(bank,xc,yc,reg);W,_=coordinate(full,Y,fitted,hdiag,tau,gamma)
                        else:
                            a,reg,_=conf;prior=bank.pool if name=='Pooled residual' else bank.experts.mean(0)
                            z=bank.transform(xc);E=np.eye(bank.k)[yc]-1/bank.k-z@prior
                            W=prior+z.T@solve(z@z.T+reg*len(z)*np.eye(len(z)),E,assume_a='pos')
                        infer=lambda:(bank.transform(phi(trial_cov(raw,begin,filters,states),whitener))@W+1/bank.k).argmax(1)
                        count=W.size
                elapsed=time.perf_counter()-start
                if rep:update.append(elapsed)
            # Closure captures are stable until this block finishes.
            for _ in range(3):infer()
            lat=[]
            for _ in range(21):
                st=time.perf_counter();infer();lat.append(time.perf_counter()-st)
            rows.append(dict(dataset=letter,subject=target,method=name,q=10,calibration_seconds=float(np.median(update)),
                             trial_seconds=float(np.median(lat)),trainable_coefficients=int(count),source_seconds=source_seconds))
        # Neural update from the same prepared calibration observations; no test predictions inside timing.
        ref=cc[:,-1].mean(0);sub={key:v[ix] for key,v in p.items()};xc=prepare(sub,ref)
        c,t=p['eeg'].shape[-2:];k=len(np.unique(yc));models=[];adapt_epochs=neural['adapt_epochs']['10']
        bases=[]
        for seed in CONFIG['seeds']:
            m=EEGNet(c,t,k);ck=ROOT/'results'/'eegnet_v1'/letter/f'subject_{target:02d}_seed{seed}_source.pt'
            m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True));bases.append(m)
        st=time.perf_counter()
        for seed,base in zip(CONFIG['seeds'],bases):
            m=copy.deepcopy(base);torch.manual_seed(seed);dl=loader(xc,yc,seed);opt=torch.optim.Adam(m.parameters(),lr=.0001)
            for _ in range(adapt_epochs):train_epoch(m,dl,opt)
            m.eval();models.append(m)
        update_seconds=time.perf_counter()-st
        wh=symfun(ref.astype(float),lambda x:1/np.sqrt(x))
        def infer_neural():
            eeg=filtered(raw,begin,filters,states,broad_only=True)[0][:,::2]
            x=torch.tensor((wh@eeg).astype(np.float32))[None,None]
            with torch.inference_mode():return torch.stack([m(x).softmax(1) for m in models]).mean(0).argmax(1)
        for _ in range(3):infer_neural()
        lat=[]
        for _ in range(21):
            st=time.perf_counter();infer_neural();lat.append(time.perf_counter()-st)
        rows.append(dict(dataset=letter,subject=target,method='EEGNet-8,2',q=10,calibration_seconds=update_seconds,
                         trial_seconds=float(np.median(lat)),trainable_coefficients=sum(p.numel() for m in models for p in m.parameters()),
                         source_seconds=np.nan,adapt_epochs=adapt_epochs))
        print('TIMING',letter,target,'done',flush=True)
    # Measure final source fitting for reference fold 1, including all 3 seeds, not validation/tuning.
    target=1;others=list(range(2,10));data={s:record(letter,s,'T') for s in others}
    st=time.perf_counter();xx=torch.cat([prepare(d,d['cov'][:,-1].mean(0)) for d in data.values()]);yy=np.concatenate([d['y'] for d in data.values()])
    epochs=json.loads((ROOT/'results'/'eegnet_v1'/letter/'subject_01_selection.json').read_text())['source_epochs']
    for seed in CONFIG['seeds']:train_source(xx,yy,[],c,t,k,seed,fixed_epochs=epochs)
    neural_source=time.perf_counter()-st
    (OUT/f'source_timing_{letter}.json').write_text(json.dumps(dict(reference_heldout_subject=1,neural_source_seconds=neural_source,
       source_epochs=epochs,seeds=CONFIG['seeds'],threads=2,scope='final fitting from cached filtered training recordings, excludes model selection'),indent=2))
    return rows

if __name__=='__main__':
    import torch
    with threadpool_limits(limits=2):
        rows=[]
        for letter in ['A','B']:
            rows.extend(run(letter));pd.DataFrame(rows).to_csv(OUT/'timing_subjects.csv',index=False)
    d=pd.DataFrame(rows);summary=d.groupby(['dataset','method'],as_index=False)[['calibration_seconds','trial_seconds','trainable_coefficients']].median()
    summary.to_csv(OUT/'timing_summary.csv',index=False)
    print('DEDICATED TIMING COMPLETE',flush=True)
