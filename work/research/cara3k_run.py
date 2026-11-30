"""Nested evaluation of CARA with three linear views (final method candidate).

Views: (1) the CARA tangent map z(x) of the six band covariances, (2) band log-variance through filter-bank CSP
filters fitted on the pooled aligned source users, (3) the tangent map of a delay-embedded covariance (order 3,
lag 8 samples at 125 Hz, 8-30 Hz) that keeps finer spectral structure for few-channel montages. All views are
aligned with the calibration trials of the user (Euclidean alignment) and standardised with pooled-source
statistics; views 2 and 3 are scaled by omega and zeta relative to view 1. The prior bank, shared correction,
leverage risk adjustment and anchored simplex weights are those of CARA, and the ensemble collapses into one
linear classifier on the concatenated views. (alpha, lambda, gamma, tau, omega, zeta) are chosen per held-out
user on the other users only; ties prefer tau = 1, then the smallest tuple.
Usage: python cara3_run.py A | B | A2B | B2A
"""
import json, sys, time
from itertools import product
import numpy as np
import pandas as pd
from pilot import ROOT, features
from published import support, metrics
from preprocess import oas_batch
from cara2 import csp_filters, csp_view, ea, Bank3, calibration_statistics, coordinate

ALPHAS = [.001, .01, .1]; REGS = [.03, .1, .3, 1.]; GAMMAS = [.001, .01, .1]; TAUS = [0., .5, 1.]
OMEGAS = [.5, 1.]; ZETAS = [0., .5, 1.]; BUDGETS = [5, 10, 20]; ORDER, LAG = 3, 8
A_CH = [7, 9, 11]


def embed(eeg):
    x = eeg.astype(float); T = x.shape[-1] - (ORDER - 1) * LAG
    return oas_batch(np.concatenate([x[..., k * LAG:k * LAG + T] for k in range(ORDER)], 1))


def record(L, s, split, three=False):
    with np.load(ROOT / 'cache' / f'{L}{s:02d}{split}.npz') as d:
        ix = (d['run'] == 2) if L == 'B' and split == 'T' else np.ones(len(d['y']), bool)
        r = {k: d[k][ix] for k in ['y', 'run', 'artifacts']}
        eeg = d['eeg'][ix]; cov = d['cov'][ix]
    if three and L == 'A':
        with np.load(ROOT / 'cache3' / f'A{s:02d}{split}.npz') as p: cov = p['cov']
        eeg = eeg[:, A_CH]
    r['cov'] = cov.astype(float); r['emb'] = embed(eeg)
    if three:
        keep = r['y'] < 2; r = {k: v[keep] for k, v in r.items()}
    return r


def cases(L, s, three=False):
    e = record(L, s, 'E', three)
    ss = [(0, np.arange(len(e['y'])), 96 if not three else None)] if L == 'A' else [(int(r), np.flatnonzero(e['run'] == r), 80) for r in np.unique(e['run'])]
    out = []
    for sess, ix, n in ss:
        if three and L == 'A':   # same split as cross_dataset.py: first 96 trials of the session, then binary subset
            full = record(L, s, 'E', False); keep = full['y'] < 2; pos = np.flatnonzero(keep)
            p_ix = np.flatnonzero(pos < 96); t_ix = np.flatnonzero(pos >= 96)
            out.append(dict(session=0, pool={k: v[p_ix] for k, v in e.items()}, test={k: v[t_ix] for k, v in e.items()}, test_indices=pos[t_ix]))
            continue
        if three:  # 2b binary already; per-session split as in cross_dataset.py
            p, t = ix[:n], ix[n:]
        else:
            p, t = ix[:n], ix[n:]
        out.append(dict(session=sess, pool={k: v[p] for k, v in e.items()}, test={k: v[t] for k, v in e.items()}, test_indices=t))
    return out


def views(r, ref, eref, ws):
    return np.hstack([features(r['cov'], ref), csp_view(ea(r['cov'], ref), ws), features(r['emb'], eref)])


def sub(r, ix): return {k: v[ix] for k, v in r.items()}


def prepare(tr, users):
    ws = csp_filters([ea(tr[s]['cov'], tr[s]['cov'].mean(0)) for s in users], [tr[s]['y'] for s in users])
    dom = [(views(tr[s], tr[s]['cov'].mean(0), tr[s]['emb'].mean(0), ws), tr[s]['y']) for s in users]
    r0 = sub(tr[users[0]], [0]); dz = features(r0['cov'], tr[users[0]]['cov'].mean(0)).shape[1]
    dc = csp_view(ea(r0['cov'], tr[users[0]]['cov'].mean(0)), ws).shape[1]
    return ws, dom, dz, dc


def grid_scores(dom, dz, dc, ws, cs, rows):
    for a, om, ze in product(ALPHAS, OMEGAS, ZETAS):
        bank = Bank3(dom, a, dz, dc, om, ze)
        for key, cal, test in cs:
            ref, eref = cal['cov'].mean(0), cal['emb'].mean(0)
            xc = views(cal, ref, eref, ws); zt = bank.transform(views(test, ref, eref, ws))
            for reg in REGS:
                full, Y, fit, h = calibration_statistics(bank, xc, cal['y'], reg)
                for tau, g in product(TAUS, GAMMAS):
                    W, _ = coordinate(full, Y, fit, h, tau, g)
                    rows.append(dict(key=key, config=json.dumps([a, reg, g, tau, om, ze]),
                                     accuracy=float(((zt @ W + 1 / bank.k).argmax(1) == test['y']).mean())))


TOPK = 5
def pick(df):
    """The TOPK configurations with the best mean pseudo-target accuracy (ties: tau = 1 first, then tuple)."""
    m = df.groupby('config').accuracy.mean()
    order = sorted(m.index, key=lambda s: (-round(m[s], 12), -json.loads(s)[3], s))
    return [json.loads(c) for c in order[:TOPK]]


def final(dom, dz, dc, ws, cfgs, cal, test):
    """Average of the class scores of the selected linear classifiers (still one linear map of the views)."""
    ref, eref = cal['cov'].mean(0), cal['emb'].mean(0); xc = views(cal, ref, eref, ws); xt = views(test, ref, eref, ws); S = 0
    for a, reg, g, tau, om, ze in cfgs:
        bank = Bank3(dom, a, dz, dc, om, ze)
        full, Y, fit, h = calibration_statistics(bank, xc, cal['y'], reg)
        W, w = coordinate(full, Y, fit, h, tau, g); S = S + bank.transform(xt) @ W
    return S.argmax(1), W, w


def within(L):
    dest = ROOT / 'results' / 'cara3k_v1' / L; dest.mkdir(parents=True, exist_ok=True)
    tr = {s: record(L, s, 'T') for s in range(1, 10)}; cs_all = {s: cases(L, s) for s in tr}; rows = []
    for target in tr:
        t0 = time.perf_counter(); others = [s for s in tr if s != target]; cv = []
        for h in others:
            ws, dom, dz, dc = prepare(tr, [s for s in others if s != h]); cs = []
            for task in cs_all[h]:
                for prot in ['session', 'reuse']:
                    pool = task['pool'] if prot == 'session' else tr[h]
                    for q in BUDGETS:
                        cs.append(((prot, q, h), sub(pool, support(pool['y'], q)), task['test']))
            grid_scores(dom, dz, dc, ws, cs, cv)
        df = pd.DataFrame(cv); df[['prot', 'q', 'h']] = pd.DataFrame(df.key.tolist(), index=df.index)
        df = df.groupby(['prot', 'q', 'h', 'config'], as_index=False).accuracy.mean()
        sel = {f'{p}|{q}': pick(df[(df.prot == p) & (df.q == q)]) for p in ['session', 'reuse'] for q in BUDGETS}
        (dest / f'subject_{target:02d}_selection.json').write_text(json.dumps(sel, indent=2))
        ws, dom, dz, dc = prepare(tr, others)
        for task in cs_all[target]:
            for prot in ['session', 'reuse']:
                pool = task['pool'] if prot == 'session' else tr[target]
                for q in BUDGETS:
                    cfg = sel[f'{prot}|{q}']; cal = sub(pool, support(pool['y'], q))
                    pred, W, w = final(dom, dz, dc, ws, cfg, cal, task['test'])
                    rows.append(dict(dataset=L, subject=target, session=task['session'], protocol=prot, q=q, method='CARA',
                                     config=json.dumps(cfg), **metrics(task['test']['y'], pred)))
                    np.savez_compressed(dest / f'subject_{target:02d}_{prot}_session{task["session"]}_q{q:02d}.npz', y=task['test']['y'],
                                        pred=pred, test_indices=task['test_indices'], weights=w, config=cfg, W=W)
        pd.DataFrame(rows).to_csv(dest / 'metrics.csv', index=False)
        print(L, target, 'done', round(time.perf_counter() - t0, 1), flush=True)


def cross(src, tgt):
    dest = ROOT / 'results' / 'cara3k_cross_v1' / f'{src}_to_{tgt}'; dest.mkdir(parents=True, exist_ok=True)
    tr = {s: record(src, s, 'T', True) for s in range(1, 10)}; cv = []
    for h in tr:
        ws, dom, dz, dc = prepare(tr, [s for s in tr if s != h]); cs = []
        for task in cases(src, h, True):
            for q in BUDGETS:
                cs.append(((q, h), sub(task['pool'], support(task['pool']['y'], q)), task['test']))
        grid_scores(dom, dz, dc, ws, cs, cv)
    df = pd.DataFrame(cv); df[['q', 'h']] = pd.DataFrame(df.key.tolist(), index=df.index)
    df = df.groupby(['q', 'h', 'config'], as_index=False).accuracy.mean()
    sel = {str(q): pick(df[df.q == q]) for q in BUDGETS}; (dest / 'selection.json').write_text(json.dumps(sel, indent=2))
    ws, dom, dz, dc = prepare(tr, list(tr)); rows = []
    for user in range(1, 10):
        for task in cases(tgt, user, True):
            for q in BUDGETS:
                pred, W, w = final(dom, dz, dc, ws, sel[str(q)], sub(task['pool'], support(task['pool']['y'], q)), task['test'])
                rows.append(dict(source_dataset=src, dataset=tgt, subject=user, session=task['session'], q=q, method='CARA', **metrics(task['test']['y'], pred)))
    pd.DataFrame(rows).to_csv(dest / 'metrics.csv', index=False)
    print('cross', src, tgt, 'done', flush=True)


if __name__ == '__main__':
    a = sys.argv[1]
    within(a) if a in 'AB' else cross(*a.split('2'))
