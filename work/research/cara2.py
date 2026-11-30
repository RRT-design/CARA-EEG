"""CARA v2: the same coordination of corrected source priors, on a two-view feature map.

View 1 is the CARA tangent-space map z(x) (OAS, Euclidean alignment, six bands).
View 2 is the band log-variance of Euclidean-aligned trials through filter-bank CSP filters fitted once on the
pooled aligned SOURCE users (one-versus-rest, two filter pairs per class and band; one pair for 3 channels).
Both views are linear inputs to the same machinery, so the priors, the shared correction and the anchored simplex
weights are unchanged and the coordinated ensemble still collapses into one linear classifier on [z(x), c(x)].
After the pooled-source standardisation of every feature, the CSP block is multiplied by
omega * sqrt(d_z / d_c), so omega = 0 is exactly the original CARA and omega = 1 gives both views equal energy.
omega is a hyper-parameter chosen on source users only, like alpha, lambda, gamma and tau.
"""
import numpy as np
from scipy.linalg import eigh, solve
from scipy.optimize import minimize
from pilot import features, symfun

OMEGAS = [0.0, 0.5, 1.0]


def ea(c, ref):
    w = symfun(ref, lambda x: 1 / np.sqrt(x))
    return w @ c @ w


def csp_filters(covs, ys):
    """covs: list of (n, bands, p, p) EA-aligned covariances of the source users; returns per-band filters."""
    c = np.concatenate(covs); y = np.concatenate(ys); k = np.unique(y); p = c.shape[-1]; ws = []
    for b in range(c.shape[1]):
        cols = []
        for cls in (k if len(k) > 2 else k[:1]):
            a, bb = c[y == cls, b].mean(0), c[y != cls, b].mean(0)
            _, v = eigh(a, a + bb)
            cols.append(v[:, [0, p - 1] if p <= 3 else [0, 1, p - 2, p - 1]])
        ws.append(np.concatenate(cols, 1))
    return ws


def csp_view(c_aligned, ws):
    out = []
    for b, w in enumerate(ws):
        pw = np.einsum('ci,ncd,di->ni', w, c_aligned[:, b], w)
        out.append(np.log(np.maximum(pw / pw.sum(1, keepdims=True), 1e-12)))
    return np.concatenate(out, 1)


def two_view(cov, ref, ws):
    """[z(x), c(x)] with both views computed from the same alignment reference."""
    a = ea(cov, ref)
    return np.hstack([features(cov, ref), csp_view(a, ws)])


def ridge_weights(z, y, k, alpha):
    yc = np.eye(k)[y] - 1 / k
    if len(z) < z.shape[1]:
        return z.T @ solve(z @ z.T + alpha * len(z) * np.eye(len(z)), yc, assume_a='pos')
    return solve(z.T @ z + alpha * len(z) * np.eye(z.shape[1]), z.T @ yc, assume_a='pos')


class Bank2:
    """CARA prior bank on the two-view map; dz = number of tangent features, omega = CSP view weight."""
    def __init__(self, domains, alpha, dz, omega):
        self.k = len(np.unique(domains[0][1])); self.alpha = alpha
        x = np.concatenate([d[0] for d in domains])
        self.mu = x.mean(0); sd = np.maximum(x.std(0), 0.05)
        dc = x.shape[1] - dz
        g = np.ones(x.shape[1]); g[dz:] = omega * np.sqrt(dz / max(dc, 1))
        self.keep = g > 0
        self.scale = (sd / g.clip(1e-12))[self.keep] * np.sqrt(self.keep.sum())
        self.mu = self.mu[self.keep]
        self.pool = ridge_weights(self.transform(x), np.concatenate([d[1] for d in domains]), self.k, alpha)
        self.experts = np.stack([ridge_weights(self.transform(a), b, self.k, alpha) for a, b in domains])
        self.weights = np.concatenate([self.pool[None], self.experts, np.zeros_like(self.pool)[None]])

    def transform(self, x):
        return (x[:, self.keep] - self.mu) / self.scale


def calibration_statistics(bank, x, y, reg):
    z = bank.transform(x); Y = np.eye(bank.k)[y]
    A = z @ z.T + reg * len(z) * np.eye(len(z))
    H = solve(A, z @ z.T, assume_a='pos')
    raw = np.einsum('nd,edk->enk', z, bank.weights) + 1 / bank.k
    residual = Y[None] - raw
    tmp = solve(A, residual.transpose(1, 0, 2).reshape(len(z), -1), assume_a='pos')
    delta = np.einsum('dn,enk->edk', z.T, tmp.reshape(len(z), len(raw), bank.k).transpose(1, 0, 2))
    fitted = raw + np.einsum('nm,emk->enk', H, residual)
    return bank.weights + delta, Y, fitted, np.diag(H)


def coordinate(full, Y, fitted, h, tau, gamma):
    L = Y[None] - (Y[None] - fitted) / np.maximum(1 - tau * h[None, :, None], 1e-8)
    p = L.reshape(len(full), -1); v = Y.reshape(-1); prior = np.zeros(len(full)); prior[0] = 1
    Q = p @ p.T / len(v) + gamma * np.eye(len(full)); b = p @ v / len(v) + gamma * prior
    opt = minimize(lambda w: w @ Q @ w - 2 * b @ w, prior, jac=lambda w: 2 * (Q @ w - b), method='SLSQP',
                   bounds=[(0, 1)] * len(full), constraints=[dict(type='eq', fun=lambda w: w.sum() - 1, jac=lambda w: np.ones_like(w))],
                   options=dict(ftol=1e-10, maxiter=100))
    return np.einsum('e,edk->dk', opt.x, full), opt.x


# ---------------------------------------------------------------- optional third view (target-fitted CSP)
class Bank3:
    """Bank on [z, c_src, c_tgt]; c_tgt uses filter-bank CSP filters fitted on the aligned calibration trials,
    so the priors are refitted on that view at calibration time (as weighted transfer does). Weights:
    omega (source CSP view) and eta (target CSP view), both scaled to the energy of the tangent view."""
    def __init__(self, domains, alpha, dz, dc, omega, eta):
        self.k = len(np.unique(domains[0][1])); self.alpha = alpha
        x = np.concatenate([d[0] for d in domains])
        mu = x.mean(0); sd = np.maximum(x.std(0), 0.05); dt = x.shape[1] - dz - dc
        g = np.ones(x.shape[1]); g[dz:dz + dc] = omega * np.sqrt(dz / max(dc, 1)); g[dz + dc:] = eta * np.sqrt(dz / max(dt, 1))
        self.keep = g > 0; self.mu = mu[self.keep]
        self.scale = (sd / g.clip(1e-12))[self.keep] * np.sqrt(self.keep.sum())
        self.pool = ridge_weights(self.transform(x), np.concatenate([d[1] for d in domains]), self.k, alpha)
        self.experts = np.stack([ridge_weights(self.transform(a), b, self.k, alpha) for a, b in domains])
        self.weights = np.concatenate([self.pool[None], self.experts, np.zeros_like(self.pool)[None]])

    def transform(self, x):
        return (x[:, self.keep] - self.mu) / self.scale
