"""CPU EEGNet-8,2 comparator with source-only validation and few-trial tuning.

Architecture follows Lawhern et al. Training and adaptation are implementations
for this protocol, not claimed reproductions of their reported accuracies.
"""
from pathlib import Path
import os, copy, json, time
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import log_loss
from pilot import ROOT,support,symfun
from benchmark import evaluate_metrics

torch.set_num_threads(6)
torch.set_num_interop_threads(2)
CONFIG=dict(seeds=[17,29,43],source_lr=.001,source_max_epochs=120,patience=20,
            adapt_lr=.0001,adapt_candidates=[0,5,20,50],batch_size=32,
            source_validation='two highest other subject IDs, source E; other six T train',
            validation_reference='first 20/class source T for pretraining selection; q/class for adaptation',
            epoch_selection='source validation NLL; adaptation mean source validation accuracy',
            channels='EEG only',input='8-30 Hz causal filter, EA using available training/calibration covariance, 125 Hz',
            architecture='EEGNet F1=8 D=2 F2=16, kernels 64 and 16, pools 4 and 8, dropout 0.5',
            source_training='retrain on all eight source T domains for selected epoch count',
            inference='average probabilities across three seeds; no target test adaptation')

class EEGNet(nn.Module):
    def __init__(self,c,t,k):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(1,8,(1,64),padding='same',bias=False),nn.BatchNorm2d(8),
            nn.Conv2d(8,16,(c,1),groups=8,bias=False),nn.BatchNorm2d(16),nn.ELU(),
            nn.AvgPool2d((1,4)),nn.Dropout(.5),
            nn.Conv2d(16,16,(1,16),groups=16,padding='same',bias=False),
            nn.Conv2d(16,16,1,bias=False),nn.BatchNorm2d(16),nn.ELU(),
            nn.AvgPool2d((1,8)),nn.Dropout(.5),nn.Flatten())
        self.classifier=nn.Linear(16*(t//4//8),k)
    def forward(self,x):return self.classifier(self.features(x))
    def constrain(self):
        with torch.no_grad():
            w=self.features[2].weight
            norms=w.flatten(1).norm(dim=1).clamp(min=1e-8)
            w.mul_((1/norms).clamp(max=1)[:,None,None,None])
            w=self.classifier.weight
            norms=w.norm(dim=1).clamp(min=1e-8)
            w.mul_((.25/norms).clamp(max=1)[:,None])

def record(letter,s,split):
    with np.load(ROOT/'cache'/f'{letter}{s:02d}{split}.npz') as d:
        ix=(d['run']==2) if letter=='B' and split=='T' else np.ones(len(d['y']),bool)
        return {key:d[key][ix] for key in ['eeg','cov','y','run','artifacts']}

def prepare(d,ref):
    w=symfun(ref.astype(float),lambda x:1/np.sqrt(x))
    return torch.tensor(np.einsum('cd,ndt->nct',w,d['eeg']).astype(np.float32))[:,None]

def loader(x,y,seed):
    gen=torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(x,torch.tensor(y,dtype=torch.long)),batch_size=32,
                      shuffle=True,generator=gen,num_workers=0)

def train_epoch(m,dl,opt):
    m.train();lossfn=nn.CrossEntropyLoss()
    for x,y in dl:
        opt.zero_grad(set_to_none=True);loss=lossfn(m(x),y);loss.backward();opt.step();m.constrain()

def predict(m,x):
    m.eval()
    with torch.inference_mode():return torch.cat([m(b).softmax(1) for b in x.split(64)]).numpy()

def train_source(x,y,val,c,t,k,seed,fixed_epochs=None):
    torch.manual_seed(seed);np.random.seed(seed)
    m=EEGNet(c,t,k);opt=torch.optim.Adam(m.parameters(),lr=.001);dl=loader(x,y,seed)
    best=float('inf');best_epoch=0;best_state=None
    n=fixed_epochs if fixed_epochs is not None else 120
    start=time.perf_counter()
    for epoch in range(1,n+1):
        train_epoch(m,dl,opt)
        if fixed_epochs is None:
            v=np.mean([log_loss(yy,predict(m,xx),labels=np.arange(k)) for xx,yy in val])
            if v<best-1e-4:best=v;best_epoch=epoch;best_state=copy.deepcopy(m.state_dict())
            if epoch-best_epoch>=20:break
        if epoch%10==0:print('source seed',seed,'epoch',epoch,'seconds',round(time.perf_counter()-start,1),flush=True)
    if fixed_epochs is None:m.load_state_dict(best_state)
    return m,(best_epoch if fixed_epochs is None else fixed_epochs),time.perf_counter()-start

def adaptation_path(initial,xc,yc,xe,epochs,seed):
    m=copy.deepcopy(initial);torch.manual_seed(seed)
    dl=loader(xc,yc,seed);opt=torch.optim.Adam(m.parameters(),lr=.0001)
    out={0:predict(m,xe)};states={0:copy.deepcopy(m.state_dict())}
    for epoch in range(1,max(epochs)+1):
        train_epoch(m,dl,opt)
        if epoch in epochs:out[epoch]=predict(m,xe);states[epoch]=copy.deepcopy(m.state_dict())
    return out,states

def run(letter):
    dest=ROOT/'results'/'eegnet_v1'/letter;dest.mkdir(parents=True,exist_ok=True)
    data={s:record(letter,s,'T') for s in range(1,10)}
    # All source transforms depend only on source T data.
    sourcex={s:prepare(d,d['cov'][:,-1].mean(0)) for s,d in data.items()}
    rows=[]
    for target in range(1,10):
        others=[s for s in data if s!=target];val_ids=others[-2:];fit_ids=others[:-2]
        c,t=sourcex[fit_ids[0]].shape[-2:];k=len(np.unique(data[target]['y']))
        xv=torch.cat([sourcex[s] for s in fit_ids]);yv=np.concatenate([data[s]['y'] for s in fit_ids])
        valdata={s:record(letter,s,'E') for s in val_ids}
        val=[]
        for s in val_ids:
            ids=support(data[s]['y'],20);ref=data[s]['cov'][ids,-1].mean(0)
            val.append((prepare(valdata[s],ref),valdata[s]['y']))
        init,epochs,val_seconds=train_source(xv,yv,val,c,t,k,17)
        adapt_scores={q:{n:[] for n in CONFIG['adapt_candidates']} for q in [5,10,20]}
        for q in [5,10,20]:
            for s in val_ids:
                ids=support(data[s]['y'],q);ref=data[s]['cov'][ids,-1].mean(0)
                sub={key:v[ids] for key,v in data[s].items()}
                path,_=adaptation_path(init,prepare(sub,ref),sub['y'],prepare(valdata[s],ref),CONFIG['adapt_candidates'],17)
                for n,p in path.items():adapt_scores[q][n].append(float((p.argmax(1)==valdata[s]['y']).mean()))
        adapt_epochs={q:max(CONFIG['adapt_candidates'],key=lambda n:(np.mean(adapt_scores[q][n]),-n)) for q in [5,10,20]}
        selected=dict(source_epochs=epochs,adapt_epochs=adapt_epochs,validation_subjects=val_ids,
                      adaptation_scores=adapt_scores,validation_training_seconds=val_seconds)
        (dest/f'subject_{target:02d}_selection.json').write_text(json.dumps(selected,indent=2))
        xs=torch.cat([sourcex[s] for s in others]);ys=np.concatenate([data[s]['y'] for s in others])
        # Target E is opened only after source-only hyperparameter selection.
        e=record(letter,target,'E');preds={q:[] for q in [5,10,20]};cal_times={q:[] for q in preds}
        for seed in CONFIG['seeds']:
            m,_,secs=train_source(xs,ys,[],c,t,k,seed,fixed_epochs=epochs)
            torch.save(m.state_dict(),dest/f'subject_{target:02d}_seed{seed}_source.pt')
            for q in preds:
                ids=support(data[target]['y'],q);ref=data[target]['cov'][ids,-1].mean(0)
                sub={key:v[ids] for key,v in data[target].items()}
                xc=prepare(sub,ref);xe=prepare(e,ref);start=time.perf_counter()
                path,_=adaptation_path(m,xc,sub['y'],xe,[adapt_epochs[q]],seed)
                cal_times[q].append(time.perf_counter()-start);preds[q].append(path[adapt_epochs[q]])
        for q in preds:
            probabilities=np.stack(preds[q]);pred=probabilities.mean(0).argmax(1)
            np.savez_compressed(dest/f'subject_{target:02d}_q{q:02d}.npz',probabilities=probabilities,y=e['y'],session=e['run'],artifacts=e['artifacts'])
            for session in np.unique(e['run']):
                ix=e['run']==session
                rows.append(dict(dataset=letter,subject=target,q=q,session=int(session),method='EEGNet-8,2',
                                 n_test=int(ix.sum()),calibration_seconds=float(np.sum(cal_times[q])),
                                 source_epochs=epochs,adapt_epochs=adapt_epochs[q],**evaluate_metrics(e['y'][ix],pred[ix])))
        pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False)
        print('EEGNET',letter,'TARGET',target,'FINISHED',flush=True)

if __name__=='__main__':
    dest=ROOT/'results'/'eegnet_v1';dest.mkdir(parents=True,exist_ok=True)
    (dest/'frozen_config.json').write_text(json.dumps(CONFIG,indent=2))
    for letter in ['A','B']:run(letter)
