"""Nested subject-independent model selection and later-session evaluation.

Run once after freezing the candidate set. All models and all subjects are kept.
"""
from pathlib import Path
import os, json, time, hashlib
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, balanced_accuracy_score
from pyriemann.utils.mean import mean_riemann
from threadpoolctl import threadpool_limits
from pilot import features, support, get_data, Ridge, ROOT
from collaborative import Bank

ALPHAS=[.001,.01,.1]
REGS=[.03,.1,.3,1.]
STACK_REGS=[.001,.01,.1]
BUDGETS=[5,10,20]
SEEDS=[0]  # Primary calibration is deterministic chronological selection.
CFG=dict(alpha=ALPHAS,residual=REGS,weight_penalty=STACK_REGS,budgets=BUDGETS,
         calibration='first q per class in A T / B third session',
         test='A E / B E sessions 4 and 5, retained separately',
         inner='other users only, T prefix calibration to E evaluation',
         source_classifier='other users T; for B use third session only',
         selection='mean subject accuracy; deterministic smallest tuple breaks ties',
         score_endpoints=['accuracy','macro_f1','kappa','balanced_accuracy'])

def data_record(letter,s,split):
    with np.load(ROOT/'cache'/f'{letter}{s:02d}{split}.npz') as d:
        ix=(d['run']==2) if letter=='B' and split=='T' else np.ones(len(d['y']),bool)
        return {key:d[key][ix] for key in ['cov','y','run','artifacts']}

def fbcsp(c,y,test,n_features):
    blocks=[];tests=[];k=len(np.unique(y));p=c.shape[-1]
    for b in range(c.shape[1]):
        filters=[]
        for cls in range(k if k>2 else 1):
            a=c[y==cls,b].mean(0);bb=c[y!=cls,b].mean(0)
            _,v=eigh(a,a+bb)
            inds=[0,p-1] if p<=3 else [0,1,p-2,p-1]
            filters.append(v[:,inds])
        w=np.concatenate(filters,axis=1)
        def transform(x):
            power=np.einsum('ci,ncd,di->ni',w,x[:,b],w)
            return np.log(np.maximum(power/power.sum(1,keepdims=True),1e-12))
        blocks.append(transform(c));tests.append(transform(test))
    x=np.concatenate(blocks,axis=1);xt=np.concatenate(tests,axis=1)
    f,_=f_classif(x,y);ix=np.argsort(np.nan_to_num(f,nan=-np.inf))[-min(n_features,len(f)):]
    clf=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto').fit(x[:,ix],y)
    return clf.predict(xt[:,ix])

def standalone(c,y,ct):
    k=len(np.unique(y));out={}
    ref=c.mean(0);x=features(c,ref);xt=features(ct,ref)
    for alpha in ALPHAS:
        m=Ridge(alpha).fit(x,y,k)
        out[('Target FB-TS ridge',alpha)]=m.decision(xt).argmax(1)
    ref_ra=mean_riemann(c[:,-1].astype(float))[None]
    a=features(c[:,[-1]].astype(float),ref_ra);b=features(ct[:,[-1]].astype(float),ref_ra)
    out[('Target TS-LDA',0)]=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto').fit(a,y).predict(b)
    for nf in [8,16,32]:out[('FB-CSP-LDA',nf)]=fbcsp(c,y,ct,nf)
    return out

def choose(table,method,q):
    vals=table[(table.method==method)&(table.q==q)].groupby('config',sort=True).accuracy.mean()
    # Every inner subject contributes once per candidate. Ties use lexical tuple order.
    return json.loads(vals.idxmax())

def add_inner(rows,method,q,config,truth,pred):
    rows.append(dict(method=method,q=q,config=json.dumps(config),accuracy=accuracy_score(truth,pred)))

def evaluate_metrics(y,p):
    return dict(accuracy=float(accuracy_score(y,p)),macro_f1=float(f1_score(y,p,average='macro')),
                kappa=float(cohen_kappa_score(y,p)),balanced_accuracy=float(balanced_accuracy_score(y,p)))

def run(letter):
    train={s:data_record(letter,s,'T') for s in range(1,10)}
    # Covariance transformation of each source uses only its own training data.
    aligned={s:(features(v['cov'].astype(float),v['cov'].mean(0).astype(float)),v['y']) for s,v in train.items()}
    evaluation={}  # Read a recording only when an inner or outer evaluation needs it.
    def get_eval(s):
        if s not in evaluation:evaluation[s]=data_record(letter,s,'E')
        return evaluation[s]
    results=[]
    outdir=ROOT/'results'/'benchmark_v1'/letter;outdir.mkdir(parents=True,exist_ok=True)
    for target in range(1,10):
        fold_start=time.perf_counter();others=[s for s in train if s!=target]
        rows=[]
        for inner in others:
            d=train[inner];e=get_eval(inner);domains=[aligned[s] for s in others if s!=inner]
            pre={}
            for q in BUDGETS:
                ix=support(d['y'],q);cc=d['cov'][ix].astype(float);yc=d['y'][ix]
                # One fixed calibration reference is reused on the later session.
                pre[q]=(features(cc,cc.mean(0)),features(e['cov'].astype(float),cc.mean(0)),yc)
                for (name,param),pred in standalone(cc,yc,e['cov'].astype(float)).items():
                    add_inner(rows,name,q,[param],e['y'],pred)
            for alpha in ALPHAS:
                bank=Bank(domains,alpha)
                for q,(xc,xt,yc) in pre.items():
                    for reg in REGS:
                        for gamma in STACK_REGS:
                            bank.fit_calibration(xc,yc,reg,gamma)
                            for name,score in bank.scores(xt).items():
                                add_inner(rows,name,q,[alpha,reg,gamma],e['y'],score.argmax(1))
            print(letter,'outer',target,'inner',inner,'done',flush=True)
        cv=pd.DataFrame(rows);cv.to_csv(outdir/f'subject_{target:02d}_inner.csv',index=False)
        methods=sorted(cv.method.unique());chosen={}
        for q in BUDGETS:
            for method in methods:chosen[f'{q}|{method}']=choose(cv,method,q)
        (outdir/f'subject_{target:02d}_selection.json').write_text(json.dumps(chosen,indent=2))
        # Selection is now complete. Only this point evaluates the outer target.
        d=train[target];e=get_eval(target);domains=[aligned[s] for s in others]
        for q in BUDGETS:
            ix=support(d['y'],q);cc=d['cov'][ix].astype(float);yc=d['y'][ix]
            xc=features(cc,cc.mean(0));xt=features(e['cov'].astype(float),cc.mean(0))
            independent=standalone(cc,yc,e['cov'].astype(float))
            predictions={}
            for method in methods:
                config=chosen[f'{q}|{method}'];start=time.perf_counter()
                if method in ['Target FB-TS ridge','Target TS-LDA','FB-CSP-LDA']:
                    pred=independent[(method,config[0])]
                    cal_seconds=np.nan  # Timed separately; no misleading cache-hit timing.
                    weights=[]
                else:
                    alpha,reg,gamma=config
                    bank=Bank(domains,alpha)
                    source_seconds=time.perf_counter()-start
                    cal_start=time.perf_counter();bank.fit_calibration(xc,yc,reg,gamma)
                    cal_seconds=time.perf_counter()-cal_start
                    pred=bank.scores(xt)[method].argmax(1)
                    weights=bank.mixture.tolist()
                predictions[method]=pred
                for sess in np.unique(e['run']):
                    si=e['run']==sess
                    row=dict(dataset=letter,subject=target,q=q,session=int(sess),method=method,
                             config=json.dumps(config),n_cal=len(ix),n_test=int(si.sum()),
                             calibration_seconds=cal_seconds,**evaluate_metrics(e['y'][si],pred[si]))
                    results.append(row)
                (outdir/f'subject_{target:02d}_q{q:02d}_{method.replace(" ","_")}_weights.json').write_text(json.dumps(weights))
            np.savez_compressed(outdir/f'subject_{target:02d}_q{q:02d}_predictions.npz',
                                y=e['y'],session=e['run'],artifacts=e['artifacts'],calibration_indices=ix,**predictions)
        pd.DataFrame(results).to_csv(outdir/'metrics.csv',index=False)
        print(letter,'outer',target,'FINISHED seconds',round(time.perf_counter()-fold_start,1),flush=True)
    return results

if __name__=='__main__':
    dest=ROOT/'results'/'benchmark_v1';dest.mkdir(parents=True,exist_ok=True)
    CFG['code_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('collaborative.py'),Path(__file__).with_name('preprocess.py')]}
    config_path=dest/'frozen_config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=CFG:
        raise RuntimeError('Code/config changed after freeze. Use a new version directory.')
    config_path.write_text(json.dumps(CFG,indent=2))
    with threadpool_limits(limits=2):
        all_results=[]
        for letter in ['A','B']:all_results.extend(run(letter))
    pd.DataFrame(all_results).to_csv(dest/'metrics.csv',index=False)
    print('BENCHMARK COMPLETE',flush=True)
