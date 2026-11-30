"""Dedicated two-thread CPU timing of CARA and all ten comparison methods on ONE machine.

Same definitions as runtime.py: 'update' is the calibration update from cached calibration covariances/EEG at
10 trials per class (median of 3 repeats after one warm-up), 'trial' is the latency from a raw trial (causal
filtering, covariance or neural encoding, classification), 'coef' counts deployed numbers, and 'source' is the
one-off source fitting for held-out user 1. Medians over nine users are written to timing_all_summary.csv.
Run on the original Windows environment: python runtime_all.py
"""
import json, time, copy
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from pilot import ROOT, features, support, symfun
from benchmark import data_record
from session_benchmark import tasks
from collaborative import Bank
from adaptive_risk import calibration_statistics, coordinate, METHOD
from runtime import raw_trial, filtered, trial_cov, phi, fit_csp
from preprocess import oas_batch
import published as P
import cara3k_run as C3
import exp4 as E4
from cara2 import Bank3, calibration_statistics as cal_stats3, coordinate as coord3

OUT = ROOT.parent / 'outputs' / 'cscwd2027'
ORDER = ['CSP-LDA', 'FBCSP', 'MDM', 'TSLDA', 'EA-CSP-LDA', 'RA-MDM', 'RPA', 'MDWM', 'wTL', 'EEGNet', 'CARA']


def broad_cov(raw, begin, filters, states):
    return oas_batch(filtered(raw, begin, filters, states, broad_only=True)[0][None])


def tri(p): return p * (p + 1) // 2


def time_it(fit, reps=4):
    out = []; res = None
    for r in range(reps):
        st = time.perf_counter(); res = fit(); el = time.perf_counter() - st
        if r: out.append(el)
    return res, float(np.median(out))


def latency(infer):
    for _ in range(3): infer()
    lat = []
    for _ in range(21):
        st = time.perf_counter(); infer(); lat.append(time.perf_counter() - st)
    return float(np.median(lat))


def run(letter):
    import torch
    from eegnet_benchmark import EEGNet, prepare, train_epoch, loader, CONFIG
    torch.set_num_threads(2)
    tr = {s: data_record(letter, s, 'T') for s in range(1, 10)}
    V4 = E4.Views('spec'); tr4 = {s: E4.rec(letter, s, 'T', V4) for s in range(1, 10)}
    rows = []
    for target in tr:
        task = tasks(letter, target, include_eeg=True)[0]; p = task['pool']; q = 10; ix = support(p['y'], q)
        cc = p['cov'][ix].astype(float); yc = p['y'][ix]; cb = cc[:, -1]; k = len(np.unique(yc)); ch = cc.shape[-1]
        raw, begin, filters, states = raw_trial(letter, target, task['test_indices'][0])
        sel = json.loads((ROOT / 'results' / 'final_v1' / letter / f'subject_{target:02d}_selection.json').read_text())
        psel = json.loads((ROOT / 'results' / 'published_v1' / letter / f'subject_{target:02d}_selection.json').read_text())
        neural = json.loads((ROOT / 'results' / 'final_neural_v1' / letter / f'subject_{target:02d}_selection.json').read_text())
        src = [(tr[s]['cov'][:, -1].astype(float), tr[s]['y']) for s in tr if s != target]
        rec = {}

        # ---- source-side fitting (one-off)
        st = time.perf_counter(); prep = P.prepare(src, [(letter, s, 'rt') for s in tr if s != target]); src_riem = time.perf_counter() - st
        st = time.perf_counter(); ea_src = [(P.recenter(c, c.mean(0)), y) for c, y in src]; src_ea = time.perf_counter() - st
        # ---- CARA (four views, average of the twenty source-selected settings)
        csel = json.loads((ROOT / 'results' / 'cara4_v1' / letter / f'subject_{target:02d}_selection.json').read_text())['10']
        st = time.perf_counter()
        ws4, dom4, dims4 = E4.prepare(tr4, [s for s in tr4 if s != target], V4)
        banks4 = {}
        for a, _, _, _, om, ze, xi in csel:
            if (a, om, ze, xi) not in banks4: banks4[(a, om, ze, xi)] = E4.BankN(dom4, a, dims4, [1., om, ze, xi])
        src_cara = time.perf_counter() - st
        cal4 = C3.sub(E4.cases_v(letter, target, V4)[0]['pool'], ix)
        def fit_cara():
            ref = V4.ref(cal4); xc = V4(cal4, ref, ws4); A = 0; b = 0; stats = {}
            for a, reg, g, tau, om, ze, xi in csel:
                bk = banks4[(a, om, ze, xi)]
                if (a, om, ze, xi, reg) not in stats: stats[(a, om, ze, xi, reg)] = cal_stats3(bk, xc, cal4['y'], reg)
                full, Y, fit, h = stats[(a, om, ze, xi, reg)]; W, _ = coord3(full, Y, fit, h, tau, g)
                Wr = np.zeros((len(bk.keep), W.shape[1])); Wr[bk.keep] = W / bk.scale[:, None]
                A = A + Wr; b = b - (bk.mu / bk.scale) @ W
            return A, b, ref
        (A3, b3, ref4), upd = time_it(fit_cara)
        def infer_cara():
            c6 = trial_cov(raw, begin, filters, states)
            eeg = filtered(raw, begin, filters, states, broad_only=True)[0][None, :, ::2]
            x = V4(dict(cov=c6, emb=C3.embed(eeg), x4=E4.spec(eeg)), ref4, ws4)
            return (x @ A3 + b3).argmax(1)
        rec['CARA'] = (upd, latency(infer_cara), A3.size + b3.size, src_cara)
        # ---- FBCSP
        (clf, cnt), upd = time_it(lambda: fit_csp(cc, yc, sel['10|FB-CSP-LDA'][0]))
        rec['FBCSP'] = (upd, latency(lambda: clf(trial_cov(raw, begin, filters, states))), cnt, 0.0)
        # ---- TSLDA
        def fit_ts():
            ref = P.rmean(cb); w = symfun(ref, lambda x: 1 / np.sqrt(x))
            m = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(phi(cb, w), yc); return m, w
        (m_ts, w_ts), upd = time_it(fit_ts)
        rec['TSLDA'] = (upd, latency(lambda: m_ts.predict(phi(broad_cov(raw, begin, filters, states), w_ts))), tri(ch) + m_ts.coef_.size + m_ts.intercept_.size, 0.0)
        # ---- CSP-LDA
        def fit_csplda():
            w = P.csp_filters(cb, yc); m = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(P.csp_features(cb, w), yc); return w, m
        (w1, m1), upd = time_it(fit_csplda)
        rec['CSP-LDA'] = (upd, latency(lambda: m1.predict(P.csp_features(broad_cov(raw, begin, filters, states), w1))), w1.size + m1.coef_.size + m1.intercept_.size, 0.0)
        # ---- MDM
        mdm, upd = time_it(lambda: P.MDM().fit(cb, yc))
        rec['MDM'] = (upd, latency(lambda: mdm.predict(broad_cov(raw, begin, filters, states))), k * tri(ch), 0.0)
        # ---- EA-CSP-LDA
        def fit_ea():
            ref = cb.mean(0); xs = np.concatenate([c for c, _ in ea_src] + [P.recenter(cb, ref)]); ys = np.concatenate([y for _, y in ea_src] + [yc])
            w = P.csp_filters(xs, ys); m = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(P.csp_features(xs, w), ys)
            return w, m, P.isqrtm(ref)
        (w2, m2, wi2), upd = time_it(fit_ea)
        rec['EA-CSP-LDA'] = (upd, latency(lambda: m2.predict(P.csp_features(wi2 @ broad_cov(raw, begin, filters, states) @ wi2, w2))),
                             tri(ch) + w2.size + m2.coef_.size + m2.intercept_.size, src_ea)
        # ---- RA-MDM
        def fit_ra():
            ref = P.rmean(cb); m = P.MDM().fit(np.concatenate([prep['xs'], P.recenter(cb, ref)]), np.concatenate([prep['ys'], yc]), init=prep['ms_rc'])
            return m, P.isqrtm(ref)
        (m3, wi3), upd = time_it(fit_ra)
        rec['RA-MDM'] = (upd, latency(lambda: m3.predict(wi3 @ broad_cov(raw, begin, filters, states) @ wi3)), tri(ch) + k * tri(ch), src_riem)
        # ---- RPA
        def fit_rpa():
            ref = P.rmean(cb); r = P.recenter(cb, ref); I = np.eye(ch)
            s = np.sqrt(np.mean(P.rdist2(prep['xs'], I)) / max(np.mean(P.rdist2(r, I)), 1e-12)); r = P.powm(r, s)
            U = P.rotation([prep['ms_rc'][c] for c in np.unique(yc)], [P.rmean(r[yc == c]) for c in np.unique(yc)])
            m = P.MDM().fit(np.concatenate([prep['xs'], U @ r @ U.T]), np.concatenate([prep['ys'], yc]), init=prep['ms_rc'])
            return m, P.isqrtm(ref), s, U
        (m4, wi4, s4, U4), upd = time_it(fit_rpa)
        rec['RPA'] = (upd, latency(lambda: m4.predict(U4 @ P.powm(wi4 @ broad_cov(raw, begin, filters, states) @ wi4, s4) @ U4.T)),
                      tri(ch) + 1 + ch * ch + k * tri(ch), src_riem)
        # ---- MDWM
        lam = psel['10|MDWM']
        def fit_mdwm():
            m = P.MDM(); m.k = np.unique(yc); m.means = [P.geodesic(P.rmean(cb[yc == c]), prep['ms_raw'][c], lam) for c in m.k]; return m
        m5, upd = time_it(fit_mdwm)
        rec['MDWM'] = (upd, latency(lambda: m5.predict(broad_cov(raw, begin, filters, states))), k * tri(ch), src_riem)
        # ---- wTL
        lw = psel['10|wTL']
        def fit_wtl():
            w = P.csp_filters(cb, yc); ft = P.csp_features(cb, w); mu, sd = ft.mean(0), ft.std(0) + 1e-6; z = lambda f: (f - mu) / sd
            models, kl = [], []
            for c, y in src:
                fs = P.csp_features(c, w); models.append(P.logreg(z(fs), y, k)); div = 0.0
                for cls in np.unique(yc):
                    a_, b_ = z(ft[yc == cls]), z(fs[y == cls]); dd = a_.shape[1]
                    div += P.gauss_kl(a_.mean(0), np.cov(a_.T) + .1 * np.eye(dd), b_.mean(0), np.cov(b_.T) + .1 * np.eye(dd))
                kl.append(max(div, 1e-6))
            al_ = 1 / np.array(kl); al_ /= al_.sum(); Wr = np.einsum('s,sij->ij', al_, np.stack(models))
            return w, P.logreg(z(ft), yc, k, Wr, lw), mu, sd
        (w6, W6, mu6, sd6), upd = time_it(fit_wtl)
        rec['wTL'] = (upd, latency(lambda: (np.hstack([(P.csp_features(broad_cov(raw, begin, filters, states), w6) - mu6) / sd6, np.ones((1, 1))]) @ W6).argmax(1)),
                      w6.size + W6.size + 2 * mu6.size, 0.0)
        # ---- EEGNet (source-pretrained, fine-tuned), as in runtime.py
        ref = cb.mean(0); sub = {key: v[ix] for key, v in p.items()}; xc = prepare(sub, ref)
        c_, t_ = p['eeg'].shape[-2:]; ae = neural['adapt_epochs']['10']; bases = []
        for seed in CONFIG['seeds']:
            m = EEGNet(c_, t_, k); m.load_state_dict(torch.load(ROOT / 'results' / 'eegnet_v1' / letter / f'subject_{target:02d}_seed{seed}_source.pt', map_location='cpu', weights_only=True)); bases.append(m)
        st = time.perf_counter(); models = []
        for seed, base in zip(CONFIG['seeds'], bases):
            m = copy.deepcopy(base); torch.manual_seed(seed); dl = loader(xc, yc, seed); opt = torch.optim.Adam(m.parameters(), lr=.0001)
            for _ in range(ae): train_epoch(m, dl, opt)
            m.eval(); models.append(m)
        upd = time.perf_counter() - st; whn = symfun(ref.astype(float), lambda x: 1 / np.sqrt(x))
        def infer_n():
            eeg = filtered(raw, begin, filters, states, broad_only=True)[0][:, ::2]; x = torch.tensor((whn @ eeg).astype(np.float32))[None, None]
            with torch.inference_mode(): return torch.stack([mm(x).softmax(1) for mm in models]).mean(0).argmax(1)
        rec['EEGNet'] = (upd, latency(infer_n), sum(pp.numel() for mm in models for pp in mm.parameters()), np.nan)
        for name in ORDER:
            u, l, cnt, s = rec[name]
            rows.append(dict(dataset=letter, subject=target, method=name, q=10, calibration_seconds=u, trial_seconds=l,
                             trainable_coefficients=int(cnt), source_seconds=s))
        print('TIMING', letter, target, 'done', flush=True)
    return rows


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        rows = []
        for letter in ['A', 'B']:
            rows.extend(run(letter)); pd.DataFrame(rows).to_csv(OUT / 'timing_all_subjects.csv', index=False)
    d = pd.DataFrame(rows)
    s = d.groupby(['dataset', 'method'], as_index=False)[['calibration_seconds', 'trial_seconds', 'trainable_coefficients']].median()
    s1 = d[d.subject == 1][['dataset', 'method', 'source_seconds']]
    s.merge(s1, on=['dataset', 'method']).to_csv(OUT / 'timing_all_summary.csv', index=False)
    print('ALL-METHOD TIMING COMPLETE', flush=True)
