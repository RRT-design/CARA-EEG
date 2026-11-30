"""EEGNet comparison for session-prefix calibration and a fixed test suffix.

Reuses only the source-trained encoders from the cross-day experiment. Adaptation
duration is selected again using source users' prefixes and suffixes. No encoder
trained with the outer target's T recording is allowed.
"""
import json,time,copy
import numpy as np
import pandas as pd
import torch
from eegnet_benchmark import EEGNet,record,prepare,train_source,adaptation_path,CONFIG
from session_benchmark import tasks
from pilot import ROOT,support
from benchmark import evaluate_metrics
torch.set_num_threads(4)

def wait_for(path):
    reported=False
    while not path.exists():
        if not reported:print('Waiting for source-only checkpoint',path.name,flush=True);reported=True
        time.sleep(20)

def run(letter):
    dest=ROOT/'results'/'eegnet_session_v1'/letter;dest.mkdir(parents=True,exist_ok=True)
    src=ROOT/'results'/'eegnet_v1'/letter
    data={s:record(letter,s,'T') for s in range(1,10)}
    sourcex={s:prepare(d,d['cov'][:,-1].mean(0)) for s,d in data.items()}
    cases={s:tasks(letter,s,include_eeg=True) for s in data}
    rows=[]
    for target in range(1,10):
        selection_path=src/f'subject_{target:02d}_selection.json';wait_for(selection_path)
        old=json.loads(selection_path.read_text());epochs=old['source_epochs']
        others=[s for s in data if s!=target];val_ids=others[-2:];fit_ids=others[:-2]
        c,t=sourcex[fit_ids[0]].shape[-2:];k=len(np.unique(data[target]['y']))
        xv=torch.cat([sourcex[s] for s in fit_ids]);yv=np.concatenate([data[s]['y'] for s in fit_ids])
        init,_,seconds=train_source(xv,yv,[],c,t,k,17,fixed_epochs=epochs)
        adapt_scores={q:{n:[] for n in CONFIG['adapt_candidates']} for q in [5,10,20]}
        for q in [5,10,20]:
            for s in val_ids:
                by_subject={n:[] for n in CONFIG['adapt_candidates']}
                for task in cases[s]:
                    p=task['pool'];e=task['test'];ids=support(p['y'],q);ref=p['cov'][ids,-1].mean(0)
                    sub={key:v[ids] for key,v in p.items()}
                    path,_=adaptation_path(init,prepare(sub,ref),sub['y'],prepare(e,ref),CONFIG['adapt_candidates'],17)
                    for n,prob in path.items():by_subject[n].append(float((prob.argmax(1)==e['y']).mean()))
                for n in by_subject:adapt_scores[q][n].append(float(np.mean(by_subject[n])))
        adapt_epochs={q:max(CONFIG['adapt_candidates'],key=lambda n:(np.mean(adapt_scores[q][n]),-n)) for q in [5,10,20]}
        (dest/f'subject_{target:02d}_selection.json').write_text(json.dumps(dict(source_epochs=epochs,
             adapt_epochs=adapt_epochs,source_validation_subjects=val_ids,source_validation_scores=adapt_scores,
             source_model='reused outer-target-excluding source T encoders; never target T'),indent=2))
        for task in cases[target]:
            p=task['pool'];e=task['test'];preds={q:[] for q in [5,10,20]}
            for seed in CONFIG['seeds']:
                checkpoint=src/f'subject_{target:02d}_seed{seed}_source.pt';wait_for(checkpoint)
                m=EEGNet(c,t,k);m.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
                for q in preds:
                    ids=support(p['y'],q);ref=p['cov'][ids,-1].mean(0);sub={key:v[ids] for key,v in p.items()}
                    path,_=adaptation_path(m,prepare(sub,ref),sub['y'],prepare(e,ref),[adapt_epochs[q]],seed)
                    preds[q].append(path[adapt_epochs[q]])
            for q,pp in preds.items():
                probabilities=np.stack(pp);pred=probabilities.mean(0).argmax(1)
                np.savez_compressed(dest/f'subject_{target:02d}_session{task["session"]}_q{q:02d}.npz',
                                    probabilities=probabilities,y=e['y'],artifacts=e['artifacts'],
                                    calibration_indices=task['pool_indices'][support(p['y'],q)],test_indices=task['test_indices'])
                rows.append(dict(dataset=letter,subject=target,session=task['session'],q=q,method='EEGNet-8,2',
                                 source_epochs=epochs,adapt_epochs=adapt_epochs[q],n_test=len(e['y']),**evaluate_metrics(e['y'],pred)))
        pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False)
        print('EEGNET SESSION',letter,target,'FINISHED',flush=True)

if __name__=='__main__':
    dest=ROOT/'results'/'eegnet_session_v1';dest.mkdir(parents=True,exist_ok=True)
    cfg=copy.deepcopy(CONFIG);cfg.update(protocol='session prefix to fixed suffix',encoder_reuse='same outer-target-excluding source T weights',
                                        adapt_validation='two source users; per-session prefix to suffix, average within source user')
    (dest/'frozen_config.json').write_text(json.dumps(cfg,indent=2))
    for letter in ['A','B']:run(letter)
