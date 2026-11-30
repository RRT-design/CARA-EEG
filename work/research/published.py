"""Published comparison methods, evaluated on exactly the CARA protocols.

Target-only (calibration trials only):
  CSP-LDA   Ramoser et al. 2000 / Blankertz et al. 2008: CSP log-variance + shrinkage LDA, 8-30 Hz.
  MDM       Barachant et al. 2012: minimum distance to Riemannian class means, 8-30 Hz.
  (FBCSP, TSLDA and EEGNet are taken from the frozen CARA result files.)
Cross-user transfer (other users' training recordings + target calibration):
  EA-CSP-LDA  He and Wu 2020: Euclidean alignment of every user, pooled CSP + shrinkage LDA.
  RA-MDM      Zanini et al. 2018: affine re-centering of every user to the identity, pooled MDM.
  RPA         Rodrigues et al. 2019: re-centre, stretch and rotate the target onto the pooled sources, MDM.
  MDWM        Khazem et al. 2021: class means on the geodesic between source and target means (trade-off lambda).
  wTL         Azab et al. 2019: logistic regression on CSP features regularised toward a KL-weighted
              average of source models.
Hyper-parameters (MDWM lambda, wTL lambda) are chosen exactly like CARA: each other user in turn is a
pseudo-target, and the value with the best mean pseudo-target accuracy is frozen for the held-out user.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import minimize
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = [5, 10, 20]
MDWM_L = [0.2, 0.4, 0.6, 0.8]
WTL_L = [0.01, 0.1, 1.0]
METHODS = ['CSP-LDA', 'MDM', 'EA-CSP-LDA', 'RA-MDM', 'RPA', 'MDWM', 'wTL']

# ------------------------------------------------------------------ data access (identical to CARA code)
def data_record(letter, s, split):
    with np.load(ROOT / 'cache' / f'{letter}{s:02d}{split}.npz') as d:
        ix = (d['run'] == 2) if letter == 'B' and split == 'T' else np.ones(len(d['y']), bool)
        return {k: d[k][ix] for k in ['cov', 'y', 'run', 'artifacts']}

def three_record(letter, s, split):
    if letter == 'B': return data_record(letter, s, split)
    with np.load(ROOT / 'cache3' / f'A{s:02d}{split}.npz') as p:
        return {k: p[k] for k in ['cov', 'y', 'run', 'artifacts']}

def support(y, q):
    return np.sort(np.concatenate([np.flatnonzero(y == c)[:q] for c in np.unique(y)]))

def tasks(letter, subject, rec=data_record, binary=False):
    e = rec(letter, subject, 'E'); out = []
    ss = [(0, np.arange(len(e['y'])), 96)] if letter == 'A' else [(int(r), np.flatnonzero(e['run'] == r), 80) for r in np.unique(e['run'])]
    for session, ix, n in ss:
        p, t = ix[:n], ix[n:]
        if binary and letter == 'A': p = p[e['y'][p] < 2]; t = t[e['y'][t] < 2]
        out.append(dict(session=session, pool={k: v[p] for k, v in e.items()}, test={k: v[t] for k, v in e.items()},
                        test_indices=t, pool_indices=p))
    return out

def metrics(y, p):
    return dict(accuracy=float(accuracy_score(y, p)), macro_f1=float(f1_score(y, p, average='macro')),
                kappa=float(cohen_kappa_score(y, p)), balanced_accuracy=float(balanced_accuracy_score(y, p)))

# ------------------------------------------------------------------ SPD tools
def _fun(a, f, spd=True):
    """Matrix function through the eigen-decomposition; spd=True floors eigenvalues (SPD inputs only)."""
    v, u = np.linalg.eigh(a)
    v = np.maximum(v, 1e-12) if spd else v
    return (u * f(v)[..., None, :]) @ np.swapaxes(u, -1, -2)

sqrtm = lambda a: _fun(a, np.sqrt)
isqrtm = lambda a: _fun(a, lambda x: 1 / np.sqrt(x))
logm = lambda a: _fun(a, np.log)
expm = lambda a: _fun(a, np.exp, spd=False)   # symmetric (not necessarily positive) argument
powm = lambda a, p: _fun(a, lambda x: x ** p)

def rmean(c, w=None, tol=1e-6, it=80, init=None):
    """Riemannian (affine-invariant) mean by the standard fixed-point iteration."""
    w = np.ones(len(c)) / len(c) if w is None else np.asarray(w) / np.sum(w)
    m = np.einsum('n,nij->ij', w, c) if init is None else init
    for _ in range(it):
        s, si = sqrtm(m), isqrtm(m)
        t = np.einsum('n,nij->ij', w, logm(si @ c @ si))
        m = s @ expm(t) @ s
        if np.linalg.norm(t) < tol: break
    return m

def rdist2(c, m):
    """Squared affine-invariant distance from each matrix in c to m."""
    si = isqrtm(m)
    return (np.log(np.maximum(np.linalg.eigvalsh(si @ c @ si), 1e-12)) ** 2).sum(-1)

def geodesic(a, b, t):
    s, si = sqrtm(a), isqrtm(a)
    return s @ powm(si @ b @ si, t) @ s

def recenter(c, ref):
    si = isqrtm(ref); return si @ c @ si

# ------------------------------------------------------------------ classifiers
class MDM:
    def fit(self, c, y, w=None, init=None):
        self.k = np.unique(y)
        self.means = [rmean(c[y == k], None if w is None else w[y == k], init=None if init is None else init[k]) for k in self.k]
        return self
    def predict(self, c):
        return self.k[np.argmin(np.stack([rdist2(c, m) for m in self.means], 1), 1)]

def csp_filters(c, y):
    k = np.unique(y); p = c.shape[-1]; fs = []
    for cls in (k if len(k) > 2 else k[:1]):
        a, b = c[y == cls].mean(0), c[y != cls].mean(0)
        _, v = eigh(a, a + b)
        fs.append(v[:, [0, p - 1] if p <= 3 else [0, 1, p - 2, p - 1]])
    return np.concatenate(fs, 1)

def csp_features(c, w):
    pw = np.einsum('ci,ncd,di->ni', w, c, w)
    return np.log(np.maximum(pw / pw.sum(1, keepdims=True), 1e-12))

def csp_lda(c, y, ct):
    w = csp_filters(c, y)
    return LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(csp_features(c, w), y).predict(csp_features(ct, w))

def rotation(src_means, tgt_means, it=300, lr=0.5):
    """Riemannian gradient descent on O(n) for min sum ||A_k - U B_k U^T||_F^2 (RPA rotation, Euclidean cost)."""
    n = src_means[0].shape[0]; U = np.eye(n)
    A = [a / np.linalg.norm(a) for a in src_means]; B = [b / np.linalg.norm(b) for b in tgt_means]
    cost = lambda U: sum(np.linalg.norm(a - U @ b @ U.T) ** 2 for a, b in zip(A, B))
    f = cost(U)
    for _ in range(it):
        G = sum(-4 * (a - U @ b @ U.T) @ U @ b for a, b in zip(A, B))
        X = U.T @ G; R = G - U @ (X + X.T) / 2
        step = lr
        while step > 1e-6:
            Q, Rr = np.linalg.qr(U - step * R); Q = Q * np.sign(np.diag(Rr))
            fn = cost(Q)
            if fn < f: U, f = Q, fn; break
            step /= 2
        else: break
    return U

def logreg(x, y, k, w0=None, lam=0.0, l2=1e-3):
    """Multinomial logistic regression, penalty lam*||W-W0||^2 (wTL) plus a small ridge."""
    n, d = x.shape; X = np.hstack([x, np.ones((n, 1))]); Y = np.eye(k)[y]
    W0 = np.zeros((d + 1, k)) if w0 is None else w0
    def f(theta):
        W = theta.reshape(d + 1, k); z = X @ W; z -= z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        loss = -np.sum(Y * np.log(p + 1e-12)) / n + lam * np.sum((W[:-1] - W0[:-1]) ** 2) + l2 * np.sum(W[:-1] ** 2)
        g = X.T @ (p - Y) / n; g[:-1] += 2 * lam * (W[:-1] - W0[:-1]) + 2 * l2 * W[:-1]
        return loss, g.ravel()
    r = minimize(f, W0.ravel(), jac=True, method='L-BFGS-B', options=dict(maxiter=500))
    return r.x.reshape(d + 1, k)

def gauss_kl(m1, s1, m0, s0):
    d = len(m1); s0i = np.linalg.inv(s0)
    return 0.5 * (np.trace(s0i @ s1) + (m0 - m1) @ s0i @ (m0 - m1) - d + np.linalg.slogdet(s0)[1] - np.linalg.slogdet(s1)[1])

# ------------------------------------------------------------------ source preparation (independent of the target)
_RC = {}
def prepare(src, keys):
    """keys identify the source users so that per-user re-centring is computed once."""
    rs = []
    for (c, y), key in zip(src, keys):
        if key not in _RC: _RC[key] = recenter(c, rmean(c))
        rs.append((_RC[key], y))
    xs = np.concatenate([c for c, _ in rs]); ys = np.concatenate([y for _, y in rs])
    xs0 = np.concatenate([c for c, _ in src])
    cls = np.unique(ys)
    return dict(xs=xs, ys=ys, ms_rc={c: rmean(xs[ys == c]) for c in cls}, ms_raw={c: rmean(xs0[ys == c]) for c in cls})

# ------------------------------------------------------------------ one fit/predict of every method
def run_methods(src, cc, yc, ct, mdwm_l=None, wtl_l=None, only=None, prep=None):
    """src: list of (cov_broad, y) per source user. cc,yc: target calibration (broad-band). ct: test covariances.
    Returns {method: {param: prediction}} for every candidate parameter."""
    out = {}; k = len(np.unique(np.concatenate([s[1] for s in src] + [yc])))
    want = lambda m: only is None or m in only
    if want('CSP-LDA'): out['CSP-LDA'] = {0: csp_lda(cc, yc, ct)}
    if want('MDM'): out['MDM'] = {0: MDM().fit(cc, yc).predict(ct)}
    if want('EA-CSP-LDA'):
        ea = lambda c, ref: recenter(c, ref)
        xs = np.concatenate([ea(c, c.mean(0)) for c, _ in src] + [ea(cc, cc.mean(0))]); ys = np.concatenate([y for _, y in src] + [yc])
        out['EA-CSP-LDA'] = {0: csp_lda(xs, ys, ea(ct, cc.mean(0)))}
    need_rc = any(want(m) for m in ['RA-MDM', 'RPA'])
    if need_rc:
        xs, ys = prep['xs'], prep['ys']
        ref_t = rmean(cc); rcc, rct = recenter(cc, ref_t), recenter(ct, ref_t)
    if want('RA-MDM'):
        out['RA-MDM'] = {0: MDM().fit(np.concatenate([xs, rcc]), np.concatenate([ys, yc]), init=prep['ms_rc']).predict(rct)}
    if want('RPA'):
        I = np.eye(cc.shape[-1])
        disp_s = np.mean(rdist2(xs, I)); disp_t = np.mean(rdist2(rcc, I)); s = np.sqrt(disp_s / max(disp_t, 1e-12))
        st = lambda c: powm(c, s)
        scc, sct = st(rcc), st(rct)
        ms = [prep['ms_rc'][c] for c in np.unique(yc)]; mt = [rmean(scc[yc == c]) for c in np.unique(yc)]
        U = rotation(ms, mt)
        rot = lambda c: U @ c @ U.T
        out['RPA'] = {0: MDM().fit(np.concatenate([xs, rot(scc)]), np.concatenate([ys, yc]), init=prep['ms_rc']).predict(rot(sct))}
    if want('MDWM'):
        ms = prep['ms_raw']; mt = {c: rmean(cc[yc == c]) for c in np.unique(yc)}
        res = {}
        for lam in (MDWM_L if mdwm_l is None else [mdwm_l]):
            m = MDM(); m.k = np.unique(yc); m.means = [geodesic(mt[c], ms[c], lam) for c in m.k]
            res[lam] = m.predict(ct)
        out['MDWM'] = res
    if want('wTL'):
        w = csp_filters(cc, yc); ft = csp_features(cc, w); fte = csp_features(ct, w)
        mu, sd = ft.mean(0), ft.std(0) + 1e-6; z = lambda f: (f - mu) / sd
        models, kl = [], []
        for c, y in src:
            fs = csp_features(c, w); models.append(logreg(z(fs), y, k))
            div = 0.0
            for cls in np.unique(yc):
                a, b = z(ft[yc == cls]), z(fs[y == cls]); d = a.shape[1]
                sa = np.cov(a.T) + 0.1 * np.eye(d) if len(a) > 1 else np.eye(d); sb = np.cov(b.T) + 0.1 * np.eye(d)
                div += gauss_kl(a.mean(0), sa, b.mean(0), sb)
            kl.append(max(div, 1e-6))
        alpha = (1 / np.array(kl)); alpha /= alpha.sum()
        wref = np.einsum('s,sij->ij', alpha, np.stack(models))
        res = {}
        for lam in (WTL_L if wtl_l is None else [wtl_l]):
            W = logreg(z(ft), yc, k, wref, lam)
            res[lam] = (np.hstack([z(fte), np.ones((len(fte), 1))]) @ W).argmax(1)
        out['wTL'] = res
    return out

# ------------------------------------------------------------------ protocols
def broad(d): return d['cov'][:, -1].astype(float)

def inner_select(letter, target, rec=data_record, binary=False, users=None, src_letter=None):
    """Pseudo-target selection of MDWM lambda and wTL lambda on the other users only."""
    users = [s for s in range(1, 10) if s != target] if users is None else users
    tr = {s: rec(letter, s, 'T') for s in users}
    if binary: tr = {s: {k: v[d['y'] < 2] for k, v in d.items()} for s, d in tr.items()}
    rows = []
    for h in users:
        src = [(broad(tr[s]), tr[s]['y']) for s in users if s != h]
        prep = prepare(src, [(letter, s, binary) for s in users if s != h])
        for task in tasks(letter, h, rec, binary):
            p, e = task['pool'], task['test']
            for q in BUDGETS:
                ids = support(p['y'], q)
                res = run_methods(src, broad(p)[ids], p['y'][ids], broad(e), only=['MDWM', 'wTL'], prep=prep)
                for m, d in res.items():
                    for par, pred in d.items(): rows.append(dict(q=q, method=m, param=par, acc=float((pred == e['y']).mean()), user=h))
    df = pd.DataFrame(rows)
    sel = {}
    for q in BUDGETS:
        for m in ['MDWM', 'wTL']:
            g = df[(df.q == q) & (df.method == m)].groupby('param').acc.mean()
            sel[f'{q}|{m}'] = float(g.idxmax())
    return sel

def within(letter):
    dest = ROOT / 'results' / 'published_v1' / letter; dest.mkdir(parents=True, exist_ok=True)
    tr = {s: data_record(letter, s, 'T') for s in range(1, 10)}; rows = []
    for target in range(1, 10):
        t0 = time.perf_counter()
        selp = dest / f'subject_{target:02d}_selection.json'
        sel = json.loads(selp.read_text()) if selp.exists() else inner_select(letter, target)
        selp.write_text(json.dumps(sel, indent=2))
        src = [(broad(tr[s]), tr[s]['y']) for s in range(1, 10) if s != target]
        prep = prepare(src, [(letter, s, False) for s in range(1, 10) if s != target])
        for protocol in ['session', 'reuse']:
            for task in tasks(letter, target):
                p, e = task['pool'], task['test']
                for q in BUDGETS:
                    if protocol == 'session': ids = support(p['y'], q); cc, yc = broad(p)[ids], p['y'][ids]
                    else: d = tr[target]; ids = support(d['y'], q); cc, yc = broad(d)[ids], d['y'][ids]
                    res = run_methods(src, cc, yc, broad(e), sel[f'{q}|MDWM'], sel[f'{q}|wTL'], prep=prep)
                    preds = {m: list(v.values())[0] for m, v in res.items()}
                    for m, pred in preds.items():
                        rows.append(dict(dataset=letter, subject=target, session=task['session'], protocol=protocol, q=q, method=m, **metrics(e['y'], pred)))
                    np.savez_compressed(dest / f'subject_{target:02d}_{protocol}_session{task["session"]}_q{q:02d}_predictions.npz',
                                        y=e['y'], test_indices=task['test_indices'], **preds)
        pd.DataFrame(rows).to_csv(dest / 'metrics.csv', index=False)
        print(letter, target, 'done', round(time.perf_counter() - t0, 1), flush=True)

def cross(source, target):
    dest = ROOT / 'results' / 'published_cross_v1' / f'{source}_to_{target}'; dest.mkdir(parents=True, exist_ok=True)
    selp = dest / 'selection.json'
    sel = json.loads(selp.read_text()) if selp.exists() else inner_select(source, None, three_record, True, users=list(range(1, 10)))
    selp.write_text(json.dumps(sel, indent=2))
    tr = {s: three_record(source, s, 'T') for s in range(1, 10)}
    tr = {s: {k: v[d['y'] < 2] for k, v in d.items()} for s, d in tr.items()}
    src = [(broad(tr[s]), tr[s]['y']) for s in range(1, 10)]; rows = []
    prep = prepare(src, [(source, s, True) for s in range(1, 10)])
    for user in range(1, 10):
        for task in tasks(target, user, three_record, True):
            p, e = task['pool'], task['test']
            for q in BUDGETS:
                ids = support(p['y'], q)
                res = run_methods(src, broad(p)[ids], p['y'][ids], broad(e), sel[f'{q}|MDWM'], sel[f'{q}|wTL'], prep=prep)
                preds = {m: list(v.values())[0] for m, v in res.items()}
                for m, pred in preds.items():
                    rows.append(dict(source_dataset=source, dataset=target, subject=user, session=task['session'], q=q, method=m, **metrics(e['y'], pred)))
                np.savez_compressed(dest / f'subject_{user:02d}_session{task["session"]}_q{q:02d}.npz', y=e['y'], test_indices=task['test_indices'], **preds)
        print('cross', source, target, user, flush=True)
    pd.DataFrame(rows).to_csv(dest / 'metrics.csv', index=False)

if __name__ == '__main__':
    what = sys.argv[1]
    if what in 'AB': within(what)
    else: cross(*what.split('2'))
