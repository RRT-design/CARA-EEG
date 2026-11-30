"""Development harness: CARA with an optional fourth view, scores of every grid setting cached so that the
source-only selection rule can be studied without refitting.

For each held-out target user it stores
  sel  : mean pseudo-target accuracy of every setting (fresh-session split of the other users), per budget
  test : class scores of every setting on the target test suffix, for fresh and reused calibration
Usage: python exp4.py B spec    (view set name)
"""
import json, pickle, sys, time
from itertools import product
import numpy as np
from scipy.signal import welch
from pilot import ROOT, features
from published import support
from cara2 import csp_filters, csp_view, ea, calibration_statistics, coordinate, ridge_weights
from cara3k_run import record, cases, sub, BUDGETS

ALPHAS = [.001, .01, .1]; REGS = [.03, .1, .3, 1.]; GAMMAS = [.001, .01, .1]; TAUS = [0., .5, 1.]
OMEGAS = [.5, 1.]; ZETAS = [0., .5, 1.]


def spec(eeg):
    """Per-channel log power of the 8 to 30 Hz signal in eleven 2 Hz bins (125 Hz sampling)."""
    f, p = welch(eeg, fs=125, nperseg=125, axis=-1)
    bins = [(lo, lo + 2) for lo in range(8, 30, 2)]
    return np.log(np.stack([p[..., (f >= lo) & (f < hi)].mean(-1) for lo, hi in bins], -1) + 1e-12).reshape(len(eeg), -1)


def lemb(eeg, order=4, lag=3):
    """Log-Euclidean vector of the OAS covariance of a short-lag delay embedding (order 4, lag 3 samples)."""
    from preprocess import oas_batch
    from pilot import symfun
    x = eeg.astype(float); T = x.shape[-1] - (order - 1) * lag
    c = oas_batch(np.concatenate([x[..., k * lag:k * lag + T] for k in range(order)], 1))
    l = symfun(c, np.log); p = l.shape[-1]; i, j = np.triu_indices(p)
    return (l[..., i, j] * np.where(i == j, 1, np.sqrt(2))).reshape(len(l), -1)


EXTRA = {'none': None, 'spec': spec, 'lemb': lemb}


class BankN:
    def __init__(self, domains, alpha, dims, gains):
        self.k = len(np.unique(domains[0][1]))
        x = np.concatenate([d[0] for d in domains]); mu = x.mean(0); sd = np.maximum(x.std(0), 0.05)
        g = np.concatenate([np.full(dm, gn * np.sqrt(dims[0] / dm)) for dm, gn in zip(dims, gains)])
        self.keep = g > 0; self.mu = mu[self.keep]
        self.scale = (sd / g.clip(1e-12))[self.keep] * np.sqrt(self.keep.sum())
        pool = ridge_weights(self.transform(x), np.concatenate([d[1] for d in domains]), self.k, alpha)
        experts = np.stack([ridge_weights(self.transform(a), b, self.k, alpha) for a, b in domains])
        self.weights = np.concatenate([pool[None], experts, np.zeros_like(pool)[None]])

    def transform(self, x):
        return (x[:, self.keep] - self.mu) / self.scale


class Views:
    def __init__(self, extra):
        self.extra = EXTRA[extra]

    def __call__(self, r, ref, ws):
        """ref = (covariance reference, embedded reference, extra-view mean) taken from the user's own calibration trials."""
        v = [features(r['cov'], ref[0]), csp_view(ea(r['cov'], ref[0]), ws), features(r['emb'], ref[1])]
        if self.extra is not None: v.append(r['x4'] - ref[2])
        return np.hstack(v)

    def ref(self, r):
        return (r['cov'].mean(0), r['emb'].mean(0), r['x4'].mean(0) if self.extra is not None else None)


def attach(r, V, L=None, s=None, split=None, ix=None):
    return r


def rec(L, s, split, V, three=False):
    r = record(L, s, split, three)
    if V.extra is not None:
        with np.load(ROOT / 'cache' / f'{L}{s:02d}{split}.npz') as d:
            ix = (d['run'] == 2) if L == 'B' and split == 'T' else np.ones(len(d['y']), bool)
            eeg = d['eeg'][ix].astype(float); y = d['y'][ix]
        if three and L == 'A': eeg = eeg[:, [7, 9, 11]]
        if three: eeg = eeg[y < 2]
        r['x4'] = V.extra(eeg)
        assert len(r['x4']) == len(r['y'])
    return r


def cases_v(L, s, V, three=False):
    import cara3k_run
    orig = cara3k_run.record
    cara3k_run.record = lambda L_, s_, split, three_=False: rec(L_, s_, split, V, three_)
    try:
        return cases(L, s, three)
    finally:
        cara3k_run.record = orig


def prepare(tr, users, V):
    ws = csp_filters([ea(tr[s]['cov'], tr[s]['cov'].mean(0)) for s in users], [tr[s]['y'] for s in users])
    dom = [(V(tr[s], V.ref(tr[s]), ws), tr[s]['y']) for s in users]
    r0 = sub(tr[users[0]], [0]); ref0 = V.ref(tr[users[0]])
    dims = [features(r0['cov'], ref0[0]).shape[1], csp_view(ea(r0['cov'], ref0[0]), ws).shape[1], features(r0['emb'], ref0[1]).shape[1]]
    if V.extra is not None: dims.append(r0['x4'].shape[1])
    return ws, dom, dims


def grids(V):
    xis = [0., .5, 1.] if V.extra is not None else [0.]
    return list(product(ALPHAS, OMEGAS, ZETAS, xis))


def run_cases(dom, dims, ws, V, cs, keep_scores):
    """cs: list of (key, cal, test). Returns {key: (configs, accuracies or scores)}."""
    out = {}
    for a, om, ze, xi in grids(V):
        gains = [1., om, ze] + ([xi] if V.extra is not None else [])
        bank = BankN(dom, a, dims, gains)
        for key, cal, test in cs:
            ref = V.ref(cal); xc = V(cal, ref, ws); zt = bank.transform(V(test, ref, ws))
            for reg in REGS:
                full, Y, fit, h = calibration_statistics(bank, xc, cal['y'], reg)
                for tau, g in product(TAUS, GAMMAS):
                    W, _ = coordinate(full, Y, fit, h, tau, g); S = zt @ W
                    cfg = (a, reg, g, tau, om, ze, xi)
                    out.setdefault(key, {})[cfg] = S.astype(np.float32) if keep_scores else float((S.argmax(1) == test['y']).mean())
    return out


def within(L, extra, only=None):
    V = Views(extra); dest = ROOT / 'results' / 'exp4' / f'{L}_{extra}'; dest.mkdir(parents=True, exist_ok=True)
    tr = {s: rec(L, s, 'T', V) for s in range(1, 10)}
    cs_all = {s: cases_v(L, s, V) for s in tr}
    for target in tr:
        if (dest / f't{target}.pkl').exists() or (only and target not in only): continue
        t0 = time.perf_counter(); others = [s for s in tr if s != target]; sel = {}
        for h in others:
            ws, dom, dims = prepare(tr, [s for s in others if s != h], V)
            cs = [((q, h, i), sub(t['pool'], support(t['pool']['y'], q)), t['test']) for i, t in enumerate(cs_all[h]) for q in BUDGETS]
            for (q, hh, i), d in run_cases(dom, dims, ws, V, cs, False).items():
                for cfg, acc in d.items(): sel.setdefault(q, {}).setdefault(cfg, []).append(acc / len(cs_all[h]))
        sel = {q: {cfg: float(np.sum(v)) / len(others) for cfg, v in d.items()} for q, d in sel.items()}
        ws, dom, dims = prepare(tr, others, V); cs = []
        for t in cs_all[target]:
            for prot in ['session', 'reuse']:
                pool = t['pool'] if prot == 'session' else tr[target]
                for q in BUDGETS: cs.append(((prot, t['session'], q), sub(pool, support(pool['y'], q)), t['test']))
        test = run_cases(dom, dims, ws, V, cs, True)
        ys = {t['session']: t['test']['y'] for t in cs_all[target]}
        pickle.dump(dict(sel=sel, test=test, y=ys), open(dest / f't{target}.pkl', 'wb'))
        print(L, extra, target, round(time.perf_counter() - t0, 1), flush=True)


def cross(src, tgt, extra):
    V = Views(extra); dest = ROOT / 'results' / 'exp4' / f'{src}2{tgt}_{extra}'; dest.mkdir(parents=True, exist_ok=True)
    tr = {s: rec(src, s, 'T', V, True) for s in range(1, 10)}; sel = {}
    for h in tr:
        ws, dom, dims = prepare(tr, [s for s in tr if s != h], V); hc = cases_v(src, h, V, True)
        cs = [((q, h, i), sub(t['pool'], support(t['pool']['y'], q)), t['test']) for i, t in enumerate(hc) for q in BUDGETS]
        for (q, hh, i), d in run_cases(dom, dims, ws, V, cs, False).items():
            for cfg, acc in d.items(): sel.setdefault(q, {}).setdefault(cfg, []).append(acc / len(hc))
        print('sel', h, flush=True)
    sel = {q: {cfg: float(np.sum(v)) / len(tr) for cfg, v in d.items()} for q, d in sel.items()}
    ws, dom, dims = prepare(tr, list(tr), V)
    for user in range(1, 10):
        uc = cases_v(tgt, user, V, True); cs = []
        for t in uc:
            for q in BUDGETS: cs.append((('cross', t['session'], q), sub(t['pool'], support(t['pool']['y'], q)), t['test']))
        test = run_cases(dom, dims, ws, V, cs, True)
        pickle.dump(dict(sel=sel, test=test, y={t['session']: t['test']['y'] for t in uc}), open(dest / f't{user}.pkl', 'wb'))
        print(src, tgt, extra, user, flush=True)


if __name__ == '__main__':
    if sys.argv[1] in ('A', 'B'): within(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else None)
    else: cross(*sys.argv[1].split('2'), sys.argv[2])
