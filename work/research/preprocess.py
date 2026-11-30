"""Build trial covariance caches from the original BNCI MAT recordings.

Only EEG channels are used. Filtering is causal, performed independently in
each recorded run/session. Test trials are never used to estimate an alignment.
"""
from pathlib import Path
import json, time, hashlib
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfilt
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[1]
BANDS = [(8, 12), (12, 16), (16, 20), (20, 24), (24, 30), (8, 30)]
CONFIG = dict(bands=BANDS, fs=250, filter='causal Butterworth order 4 SOS',
              covariance='OAS, centered within each epoch',
              epoch_2a=[2.5, 6.0], epoch_2b=[3.5, 7.5],
              artifacts='retain all marked trials; preserve flags', eog='excluded')

def oas_batch(x):
    # x: trial, channel, time; matches sklearn.covariance.oas(assume_centered=False).
    x = x - x.mean(axis=-1, keepdims=True)
    n, p = x.shape[-1], x.shape[-2]
    emp = x @ x.swapaxes(-1, -2) / n
    mu = np.trace(emp, axis1=-2, axis2=-1) / p
    alpha = (emp ** 2).mean(axis=(-2, -1))
    den = (n + 1) * (alpha - mu ** 2 / p)
    shrink = np.minimum((alpha + mu ** 2) / np.maximum(den, 1e-30), 1)
    cov = emp * (1 - shrink[:, None, None])
    cov += (shrink * mu)[:, None, None] * np.eye(p)
    return cov

def process(path):
    start = time.perf_counter()
    dest = ROOT / 'cache' / (path.stem + '.npz')
    if dest.exists():
        return dict(file=path.name, status='cached')
    ds = '2a' if path.stem[0] == 'A' else '2b'
    channels, window = (22, (2.5, 6.0)) if ds == '2a' else (3, (3.5, 7.5))
    cells = loadmat(path, simplify_cells=True)['data']
    if isinstance(cells, dict): cells = [cells]
    covs, labels, runs, flags, broad = [], [], [], [], []
    for run_id, run in enumerate(cells):
        y = np.atleast_1d(run['y']).astype(int) - 1
        if len(y) == 0: continue
        x = run['X'][:, :channels].astype(np.float64)
        if not np.isfinite(x).all():
            raise ValueError(f'{path.name} run {run_id}: nonfinite EEG')
        starts = np.atleast_1d(run['trial']).astype(int) - 1
        assert len(starts) == len(y) and run['fs'] == 250
        samples = starts[:, None] + np.arange(round(window[0]*250), round(window[1]*250))
        assert samples.min() >= 0 and samples.max() < len(x)
        band_covs = []
        for low, high in BANDS:
            filt = sosfilt(butter(4, [low, high], btype='bandpass', fs=250, output='sos'), x, axis=0)
            epochs = filt[samples].transpose(0, 2, 1)
            band_covs.append(oas_batch(epochs))
        covs.append(np.stack(band_covs, axis=1))
        broad.append(epochs[..., ::2].astype(np.float32))  # EEGNet cache, 125 Hz after 8-30 Hz filter.
        labels.append(y)
        runs.append(np.full(len(y), run_id, dtype=np.int16))
        artifact = np.asarray(run.get('artifacts', np.zeros(len(y)))).reshape(-1)
        if len(artifact) != len(y): raise ValueError('artifact/label count mismatch')
        flags.append(artifact.astype(np.int8))
    dest.parent.mkdir(parents=True, exist_ok=True)
    kwargs = dict(cov=np.concatenate(covs).astype(np.float32), y=np.concatenate(labels),
                  run=np.concatenate(runs), artifacts=np.concatenate(flags),
                  eeg=np.concatenate(broad), config=json.dumps(CONFIG))
    assert np.linalg.eigvalsh(kwargs['cov']).min() > 0
    np.savez_compressed(dest, **kwargs)
    return dict(file=path.name, status='processed', trials=len(kwargs['y']),
                classes=np.bincount(kwargs['y']).tolist(), runs=np.unique(kwargs['run']).tolist(),
                artifacts=int(kwargs['artifacts'].sum()), seconds=round(time.perf_counter()-start,2))

if __name__ == '__main__':
    paths = sorted((ROOT/'data').glob('*/*.mat'))
    assert len(paths) == 36
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(process,p) for p in paths]):
            row = future.result(); rows.append(row)
            print(json.dumps(row), flush=True)
            (ROOT/'cache'/'manifest.json').write_text(json.dumps(dict(config=CONFIG, recordings=rows),indent=2))
