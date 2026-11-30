"""EEGNet comparator for the cross-dataset protocol (left/right hand, nominal C3, Cz, C4).

Same recipe as eegnet_benchmark.py / eegnet_session.py: Euclidean alignment of every user, source pre-training
with early stopping on two held-out source users, fine-tuning length chosen on those source users only, three
seeds averaged. Both datasets use 0.5 to 4.0 s after the cue (2a: cached window, 2b: first 438 of 500 samples).
Run on the original Windows environment (PyTorch). Writes results/eegnet_cross_v1/<src>_to_<tgt>/metrics.csv.
"""
import json, time, sys
import numpy as np
import pandas as pd
import torch
from eegnet_benchmark import EEGNet, train_source, adaptation_path, CONFIG
from pilot import ROOT, support, symfun
from benchmark import evaluate_metrics
torch.set_num_threads(4)
A_CH = [7, 9, 11]   # nominal C3, Cz, C4 in the 2a montage, as in cross_dataset.py
T_LEN = 438


def record3(letter, s, split):
    with np.load(ROOT / 'cache' / f'{letter}{s:02d}{split}.npz') as d:
        ix = (d['run'] == 2) if letter == 'B' and split == 'T' else np.ones(len(d['y']), bool)
        eeg = d['eeg'][ix][:, A_CH] if letter == 'A' else d['eeg'][ix]
        out = dict(eeg=eeg[..., :T_LEN].astype(np.float32), y=d['y'][ix], run=d['run'][ix])
    keep = out['y'] < 2
    return {k: v[keep] for k, v in out.items()}


def ref_of(eeg):
    x = eeg - eeg.mean(-1, keepdims=True)
    return np.einsum('nct,ndt->cd', x, x) / (x.shape[0] * x.shape[-1])


def prep(eeg, ref):
    w = symfun(ref.astype(float), lambda v: 1 / np.sqrt(v))
    return torch.tensor(np.einsum('cd,ndt->nct', w, eeg).astype(np.float32))[:, None]


def cases(letter, s):
    with np.load(ROOT / 'cache' / f'{letter}{s:02d}E.npz') as d:
        eeg = d['eeg'][:, A_CH] if letter == 'A' else d['eeg']
        e = dict(eeg=eeg[..., :T_LEN].astype(np.float32), y=d['y'], run=d['run'])
    ss = [(0, np.arange(len(e['y'])), 96)] if letter == 'A' else [(int(r), np.flatnonzero(e['run'] == r), 80) for r in np.unique(e['run'])]
    out = []
    for session, ix, n in ss:
        p, t = ix[:n], ix[n:]
        p = p[e['y'][p] < 2]; t = t[e['y'][t] < 2]
        out.append(dict(session=session, pool={k: v[p] for k, v in e.items()}, test={k: v[t] for k, v in e.items()}, test_indices=t))
    return out


def run(src, tgt):
    dest = ROOT / 'results' / 'eegnet_cross_v1' / f'{src}_to_{tgt}'; dest.mkdir(parents=True, exist_ok=True)
    data = {s: record3(src, s, 'T') for s in range(1, 10)}
    sx = {s: prep(d['eeg'], ref_of(d['eeg'])) for s, d in data.items()}
    users = list(range(1, 10)); val_ids, fit_ids = users[-2:], users[:-2]
    c, t, k = 3, T_LEN, 2
    xv = torch.cat([sx[s] for s in fit_ids]); yv = np.concatenate([data[s]['y'] for s in fit_ids])
    val = []
    for s in val_ids:
        for task in cases(src, s):
            ids = support(task['pool']['y'], 20); ref = ref_of(task['pool']['eeg'][ids])
            val.append((prep(task['test']['eeg'], ref), task['test']['y']))
    init, epochs, _ = train_source(xv, yv, val, c, t, k, 17)
    scores = {q: {n: [] for n in CONFIG['adapt_candidates']} for q in [5, 10, 20]}
    for q in [5, 10, 20]:
        for s in val_ids:
            for task in cases(src, s):
                p, e = task['pool'], task['test']; ids = support(p['y'], q); ref = ref_of(p['eeg'][ids])
                path, _ = adaptation_path(init, prep(p['eeg'][ids], ref), p['y'][ids], prep(e['eeg'], ref), CONFIG['adapt_candidates'], 17)
                for n, pr in path.items(): scores[q][n].append(float((pr.argmax(1) == e['y']).mean()))
    adapt = {q: max(CONFIG['adapt_candidates'], key=lambda n: (np.mean(scores[q][n]), -n)) for q in [5, 10, 20]}
    (dest / 'selection.json').write_text(json.dumps(dict(source_epochs=epochs, adapt_epochs=adapt, validation_users=val_ids), indent=2))
    xs = torch.cat([sx[s] for s in users]); ys = np.concatenate([data[s]['y'] for s in users])
    models = [train_source(xs, ys, [], c, t, k, seed, fixed_epochs=epochs)[0] for seed in CONFIG['seeds']]
    rows = []
    for user in range(1, 10):
        for task in cases(tgt, user):
            p, e = task['pool'], task['test']; preds = {}
            for q in [5, 10, 20]:
                ids = support(p['y'], q); ref = ref_of(p['eeg'][ids])
                probs = [adaptation_path(m, prep(p['eeg'][ids], ref), p['y'][ids], prep(e['eeg'], ref), [adapt[q]], seed)[0][adapt[q]]
                         for m, seed in zip(models, CONFIG['seeds'])]
                pred = np.mean(probs, 0).argmax(1); preds[f'q{q}'] = pred
                rows.append(dict(source_dataset=src, dataset=tgt, subject=user, session=task['session'], q=q, method='EEGNet-8,2',
                                 **evaluate_metrics(e['y'], pred)))
            np.savez_compressed(dest / f'subject_{user:02d}_session{task["session"]}.npz', y=e['y'], test_indices=task['test_indices'], **preds)
        pd.DataFrame(rows).to_csv(dest / 'metrics.csv', index=False)
        print('EEGNET CROSS', src, tgt, 'user', user, 'done', flush=True)


if __name__ == '__main__':
    for d in (sys.argv[1:] or ['A2B', 'B2A']):
        run(*d.split('2'))
    print('EEGNET CROSS COMPLETE', flush=True)
