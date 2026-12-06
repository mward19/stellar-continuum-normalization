"""BOSZ NMF benchmark. See BYU_ORC_AGENTS.md for cluster guidance."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import sqlite3
import time
import warnings

import numpy as np
import scipy
from scipy import sparse
from scipy.optimize import nnls
import sklearn
from sklearn.decomposition import MiniBatchNMF, NMF
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_info

FIELDS = 'atmos teff logg metal alpha carbon micro insbroad prod'.split()
KS = (8, 16, 32)
BATCHES = (64, 256, 1024)
FORMATS = ('dense', 'sparse')
STOPS = ('fixed', '0.01', '0.001', '0.0001')
BASE = list(itertools.product(KS, BATCHES, FORMATS, STOPS))
EXTENSION = list(itertools.product((48, 64), BATCHES, ('dense',), ('0.01', '0.001')))
CHECKPOINTS = {1, 2, 5, 10, 20, 50, 100, 200, 500, 1000}


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def prepare(args):
    start = time.perf_counter()
    meta = json.loads(args.source.with_suffix('.json').read_text())
    params = meta['params']
    prep = params['preprocessing']
    if prep['optical_depth_threshold'] != 0 or prep['optical_depth_storage'] != 'dense':
        raise ValueError('Expected the unthresholded dense BOSZ cache')
    with sqlite3.connect(args.index.resolve().as_uri() + '?mode=ro', uri=True) as db:
        rows = db.execute(
            'SELECT ' + ','.join(FIELDS) + " FROM spectra WHERE atmos IN ('mp','ms')"
            " AND insbroad='rorig' AND prod='noresam'"
        ).fetchall()
    rows = sorted(row for row in rows if float(row[1][1:]) <= 8000)
    digest = hashlib.sha256()
    groups = {}
    for i, row in enumerate(rows):
        digest.update((json.dumps(dict(zip(FIELDS, row)), sort_keys=True) + '\n').encode())
        group = tuple(float(s[1:]) for s in row[1:4])
        groups.setdefault(group, []).append(i)
    if digest.hexdigest() != params['source_manifest']['ordered_ids_sha256']:
        raise ValueError('BOSZ index order does not match source matrix metadata')

    rng = np.random.default_rng(20261113)
    strata = {}
    edges = ([4000, 5500, 7000], [2, 4], [-1, 0])
    for group in sorted(groups):
        key = tuple(int(np.searchsorted(edge, v, side='right')) for edge, v in zip(edges, group))
        strata.setdefault(key, []).append(group)
    train, val = [], []
    for items in strata.values():
        if len(items) < 2:
            raise ValueError('A stratum has no room for train and validation')
        order = rng.permutation(len(items))
        n_train = min(len(items) - 1, max(1, round(len(items) / 32)))
        n_val = min(2, len(items) - n_train)
        train.extend(i for j in order[:n_train] for i in groups[items[j]])
        for j in order[n_train:n_train+n_val]:
            val.append(int(rng.choice(groups[items[j]])))
    train, val = sorted(train), sorted(val)

    source = np.load(args.source, mmap_mode='r', allow_pickle=False)
    if list(source.shape) != meta['shape'] or len(rows) != source.shape[0] or str(source.dtype) != meta['dtype']:
        raise ValueError('Source matrix shape or dtype mismatch')
    wave = np.geomspace(prep['wave_min'], prep['wave_max'], prep['D'])
    lo, hi = np.searchsorted(wave, [3800, 4200])
    lo, hi = int(lo), int(hi)
    np.save(args.out / 'wave.npy', wave[lo:hi])
    np.save(args.out / 'validation.npy', source[val, lo:hi])
    with (args.out / 'split.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['split', 'source_row', *FIELDS])
        for label, ids in [('train', train), ('validation', val)]:
            writer.writerows((label, i, *rows[i]) for i in ids)

    sample = source[sorted(rng.choice(train, min(512, len(train)), replace=False)), lo:hi]
    threshold = float(np.quantile(sample, 0.8))
    del sample
    dense = np.lib.format.open_memmap(args.out / 'dense.npy', mode='w+', dtype='float32',
                                      shape=(len(train), hi-lo))
    blocks = []
    for start_row in range(0, len(train), 256):
        values = source[train[start_row:start_row+256], lo:hi]
        values[values < threshold] = 0
        dense[start_row:start_row+len(values)] = values
        blocks.append(sparse.csr_matrix(values))
    dense.flush()
    csr = sparse.vstack(blocks, format='csr')
    sparse.save_npz(args.out / 'sparse.npz', csr, compressed=False)
    result = dict(shape=list(dense.shape), validation_rows=len(val), threshold=threshold,
                  density=csr.nnz / int(np.prod(dense.shape)), split_seed=20261113,
                  split_sha256=hashlib.sha256((args.out / 'split.csv').read_bytes()).hexdigest(),
                  dense_bytes=dense.nbytes, sparse_bytes=sum(a.nbytes for a in (csr.data, csr.indices, csr.indptr)),
                  source=str(args.source), source_params=params, preparation_seconds=time.perf_counter()-start)
    write_json(args.out / 'prepared.json', result)
    print(result, flush=True)


def evaluate(target, basis):
    # Compute the small NNLS system from a QR factorization to preserve conditioning.
    design = basis.T.astype(np.float64)
    norms = np.linalg.norm(design, axis=0)
    design /= np.where(norms > 0, norms, 1)
    q, r = np.linalg.qr(design)
    projected = np.asarray(target, dtype=np.float64) @ q
    weights = np.stack([nnls(r, row, maxiter=1000)[0] for row in projected])
    prediction = weights @ design.T
    tau2 = np.sum((prediction - target)**2, axis=1)
    flux2 = np.sum((np.exp(-prediction) - np.exp(-target.astype(np.float64)))**2, axis=1)
    norm2 = np.sum(target.astype(np.float64)**2, axis=1)
    return dict(relative_error=float(np.sqrt(tau2.sum()/norm2.sum())),
                tau_rmse=float(np.sqrt(tau2.sum()/target.size)),
                flux_rmse=float(np.sqrt(flux2.sum()/target.size)),
                per_spectrum=dict(tau_squared=tau2.tolist(), flux_squared=flux2.tolist(),
                                  target_squared=norm2.tolist()))


def fit(args):
    start = time.perf_counter()
    if args.mode == 'pilot':
        config = [(32, 64, 'dense', 'fixed'), (32, 64, 'sparse', 'fixed')][args.task]
        seed = 0
    elif args.mode == 'cd':
        config, seed = (16, 0, 'dense', 'cd'), 0
    elif args.mode == 'base':
        config, seed = BASE[args.task], 0
    elif args.mode == 'extension':
        config, seed = EXTENSION[args.task], 0
    else:
        selected = json.loads((args.out / 'repeat_selection.json').read_text())
        config, seed = BASE[selected[args.task // 3]], 1 + args.task % 3
    k, batch, fmt, stop = config
    path = args.out / 'results' / f'{args.mode}-{args.task:02}'
    if path.with_suffix('.json').exists():
        return
    meta = json.loads((args.out / 'prepared.json').read_text())
    x = (np.load(args.out / 'dense.npy') if fmt == 'dense'
         else sparse.load_npz(args.out / 'sparse.npz'))
    y = np.load(args.out / 'validation.npy')
    loading = time.perf_counter()-start
    snapshots = []
    optimizer = 0.
    n_batches = 0
    checks = 0
    if stop == 'cd':
        model = NMF(n_components=k, init='nndsvda', solver='cd', max_iter=500,
                    tol=1e-4, shuffle=True, random_state=seed)
        t = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            model.fit(x)
        optimizer = time.perf_counter()-t
        reason = 'iteration_cap' if any(issubclass(w.category, ConvergenceWarning) for w in caught) else 'converged'
        epoch = None
        snapshots.append((epoch, n_batches, optimizer, model.components_.copy()))
    else:
        # Same mini-batch estimator and cumulative update rule as src/nmf.py.
        model = MiniBatchNMF(n_components=k, init='nndsvda', forget_factor=1,
                             random_state=seed)
        rng = np.random.default_rng(seed)
        tol = None if stop == 'fixed' else float(stop)
        cap = 2 if args.mode == 'pilot' else (100 if tol is None else 1000)
        reason = 'fixed_budget' if tol is None else 'epoch_cap'
        previous = None
        consecutive = 0
        for epoch in range(1, cap+1):
            t = time.perf_counter()
            order = rng.permutation(x.shape[0])
            for i in range(0, len(order), batch):
                model.partial_fit(x[np.sort(order[i:i+batch])])
                n_batches += 1
                h = model.components_
                if previous is None:
                    previous = h.copy()
                if n_batches % 50 == 0:
                    checks += 1
                    delta = np.linalg.norm(h-previous) / max(np.linalg.norm(h), np.finfo(h.dtype).eps)
                    previous = h.copy()
                    consecutive = consecutive+1 if tol is not None and delta <= tol else 0
                    if consecutive == 3:
                        reason = 'converged'
                        break
            optimizer += time.perf_counter()-t
            if epoch in CHECKPOINTS or epoch == cap or reason == 'converged':
                snapshots.append((epoch, n_batches, optimizer, model.components_.copy()))
                print(f'epoch={epoch} batches={n_batches} optimizer_seconds={optimizer:.2f}', flush=True)
            if reason == 'converged':
                break
    t = time.perf_counter()
    scores = [dict(epoch=e, batches=b, optimizer_seconds=s, **evaluate(y, h))
              for e, b, s, h in snapshots]
    scoring = time.perf_counter()-t
    np.savez(path.with_suffix('.npz'), **{f'basis_{i}': h for i, (_, _, _, h) in enumerate(snapshots)})
    write_json(path.with_suffix('.json'), dict(
        task=args.task, mode=args.mode, k=k, batch_size=batch, format=fmt, stop=stop, seed=seed,
        reason=reason, epoch=epoch, batches=n_batches, checks=checks,
        iterations=int(model.n_iter_) if stop == 'cd' else None,
        loading_seconds=loading, scoring_seconds=scoring, total_seconds=time.perf_counter()-start,
        split_sha256=meta['split_sha256'], threshold=meta['threshold'], density=meta['density'],
        job=os.environ.get('SLURM_JOB_ID'), revision=os.environ.get('NMF_REVISION'),
        versions=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                      numpy=np.__version__, scipy=scipy.__version__),
        cpu=next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').open()
                  if line.startswith('model name')), platform.machine()), pools=threadpool_info(),
        checkpoints=scores))
    print(f'{path.name}: {reason}, {optimizer:.2f} s optimizer, validation {scores[-1]["relative_error"]:.5f}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('prepare', 'pilot', 'base', 'repeat', 'cd', 'extension'))
    p.add_argument('out', type=Path)
    p.add_argument('--source', type=Path)
    p.add_argument('--index', type=Path)
    p.add_argument('--task', type=int, default=0)
    args = p.parse_args()
    if args.mode == 'prepare':
        prepare(args)
    else:
        fit(args)


if __name__ == '__main__':
    main()
