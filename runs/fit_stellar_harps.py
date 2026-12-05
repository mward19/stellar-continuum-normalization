"""Fit the HARPS stellar NMF basis from the prepared matrix cache."""
import argparse
import os
from pathlib import Path

from threadpoolctl import threadpool_limits

from src.nmf import PreparedSpectra
from src.nmf_cache import CacheMiss
from src.preparation import prepare_bosz
from harps import (
    BASIS_CACHE,
    DEFAULT_SOLVER,
    MATRIX_FORMAT,
    ROW_STRIDE,
    NMF_THREADS as DEFAULT_NMF_THREADS,
    NMF_TOL,
    NMF_MAX_ITER,
    MINIBATCH_MAX_EPOCHS,
    SPARSE_TOL,
    load_harps_training_data,
    prepared_matrix_params,
)


parser = argparse.ArgumentParser(description="Fit the HARPS stellar NMF basis")
parser.add_argument(
    "--solver",
    choices=("cd", "minibatch"),
    default=DEFAULT_SOLVER,
    help="NMF solver: full coordinate descent or mini-batch (default: cd)",
)
parser.add_argument(
    "--matrix-format",
    choices=("dense", "sparse"),
    default=MATRIX_FORMAT,
    help="Prepared matrix representation (default: dense float32)"
)
parser.add_argument(
    "--row-stride",
    type=int,
    default=ROW_STRIDE,
    help="Keep every n-th MARCS grid spectrum; must match preprocessing (default: 1)",
)
parser.add_argument(
    "--debug-max-spectra",
    type=int,
    default=None,
    help="Limit the MARCS selection to this many spectra; must match preprocessing",
)
parser.add_argument(
    "--basis-cache",
    type=Path,
    default=BASIS_CACHE,
    help="Basis cache directory (defaults to the production cache)",
)
args = parser.parse_args()
if args.row_stride < 1:
    parser.error("--row-stride must be positive")
if args.debug_max_spectra is not None and args.debug_max_spectra < 1:
    parser.error("--debug-max-spectra must be positive")

print('[HARPS NMF] Loading training setup and selecting spectra', flush=True)
spectra, selection, stellar, matrix_cache = load_harps_training_data(
    args.matrix_format,
    row_stride=args.row_stride,
    solver=args.solver,
    debug_max_spectra=args.debug_max_spectra,
)
print(
    f'[HARPS NMF] Selected {len(selection):,} training spectra '
    f'(debug cap {args.debug_max_spectra})',
    flush=True
)
params = prepared_matrix_params(spectra, selection, stellar)
print(f'[HARPS NMF] Loading prepared {args.matrix_format} matrix', flush=True)
try:
    matrix = matrix_cache.load_matrix(params, storage=args.matrix_format)
except CacheMiss as debug_cache_miss:
    if args.debug_max_spectra is None:
        raise SystemExit(
            f"Prepared {args.matrix_format} HARPS matrix is missing from {matrix_cache.directory}. "
            "Run sbatch runs/preprocess_harps.sh first with the same --matrix-format."
        ) from debug_cache_miss

    # Avoid hashing/touching the full dense matrix just to use a debug prefix.
    # Prepare only these rows when there is no exact subset cache.
    subset = prepare_bosz(
        spectra,
        selection,
        threshold=stellar.fit_config['sparse_tol'],
        floor=stellar.config['sparse_floor'],
        matrix_format=args.matrix_format,
    )
    matrix = subset.optical_depth
    params = dict(preprocessing=subset.preprocessing, source_manifest=subset.source_manifest)
    print(
        f'[HARPS NMF] Debug matrix cache miss; prepared {len(selection):,} selected rows',
        flush=True
    )
print(
    f'[HARPS NMF] Prepared matrix loaded: shape={matrix.shape}, dtype={matrix.dtype}, '
    f'type={type(matrix).__name__}',
    flush=True
)

prepared = PreparedSpectra(
    optical_depth=matrix,
    wavelengths=spectra.wave_out,
    preprocessing=params['preprocessing'],
    source_manifest=params['source_manifest'],
)
nmf_threads = int(os.environ.get("NMF_THREADS", str(DEFAULT_NMF_THREADS)))
print(
    f"Fitting {len(selection):,} spectra (row stride {args.row_stride}) "
    f"from {matrix_cache.directory} "
    f"using {args.solver} NMF, {args.matrix_format} storage, "
    f"and {nmf_threads} numerical threads",
    flush=True
)
with threadpool_limits(limits=nmf_threads):
    print('[HARPS NMF] Entering NMF fit', flush=True)
    fit_options = dict(
        solver=args.solver,
        cache=args.basis_cache,
        tol=NMF_TOL,
        sparse_tol=SPARSE_TOL,
        verbose=1,
    )
    fit_options['max_iter' if args.solver == 'cd' else 'max_epochs'] = (
        NMF_MAX_ITER if args.solver == 'cd' else MINIBATCH_MAX_EPOCHS
    )
    stellar.fit(prepared, **fit_options)
print('[HARPS NMF] NMF fit returned', flush=True)
with open('/proc/self/status') as status_file:
    memory = {
        line.split(':', 1)[0]: line.split(':', 1)[1].strip()
        for line in status_file
        if line.startswith(('VmRSS:', 'VmHWM:'))
    }
print(f'[HARPS NMF] Process memory after fit: {memory}', flush=True)
print(stellar.cache_path)
print(stellar.diagnostics)
