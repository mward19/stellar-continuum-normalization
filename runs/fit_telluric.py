#!/usr/bin/env python3
"""Prepare the PypeIt telluric grid and fit a reusable G basis."""

import argparse
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src.load_telluric import TelluricSpectra
from src.model import TelluricNMF
from harps import (
    TELLURIC_BASIS_CACHE,
    TELLURIC_MATRIX_FORMAT,
    TELLURIC_MAX_EPOCHS,
    TELLURIC_MAX_ITER,
    TELLURIC_N_COMPONENTS,
    TELLURIC_N_PCA,
    TELLURIC_PCA_FILE,
    TELLURIC_PROCESSED_CACHE,
    TELLURIC_R_OUT,
    TELLURIC_SOLVER,
    TELLURIC_SPARSE_TOL,
    TELLURIC_TOL,
    TELLURIC_WAVE_MAX,
    TELLURIC_WAVE_MIN,
    NMF_THREADS as DEFAULT_NMF_THREADS,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pca-file", type=Path, default=TELLURIC_PCA_FILE)
    parser.add_argument("--processed-cache", type=Path, default=TELLURIC_PROCESSED_CACHE)
    parser.add_argument("--basis-cache", type=Path, default=TELLURIC_BASIS_CACHE)
    parser.add_argument("--wave-min", type=float, default=TELLURIC_WAVE_MIN)
    parser.add_argument("--wave-max", type=float, default=TELLURIC_WAVE_MAX)
    parser.add_argument("--r-out", type=float, default=TELLURIC_R_OUT)
    parser.add_argument("--n-pca", type=int, default=TELLURIC_N_PCA)
    parser.add_argument("--n-components", type=int, default=TELLURIC_N_COMPONENTS)
    parser.add_argument("--solver", choices=("cd", "minibatch"), default=TELLURIC_SOLVER)
    parser.add_argument(
        "--matrix-format", choices=("dense", "sparse"), default=TELLURIC_MATRIX_FORMAT
    )
    parser.add_argument("--max-iter", type=int, default=TELLURIC_MAX_ITER)
    parser.add_argument("--max-epochs", type=int, default=TELLURIC_MAX_EPOCHS)
    parser.add_argument("--tol", type=float, default=TELLURIC_TOL)
    parser.add_argument(
        "--max-spectra", type=int,
        help="fit only the first N telluric grid rows (for a quick experiment)",
    )
    parser.add_argument(
        "--threads", type=int,
        default=int(os.environ.get("NMF_THREADS", DEFAULT_NMF_THREADS)),
        help="numerical threads (default: NMF_THREADS env var or configured default)",
    )
    args = parser.parse_args()

    for name, value in (
        ("--wave-min", args.wave_min),
        ("--wave-max", args.wave_max),
        ("--r-out", args.r_out),
        ("--tol", args.tol),
    ):
        if not np.isfinite(value):
            parser.error(f"{name} must be finite")
    if args.wave_min >= args.wave_max:
        parser.error("--wave-min must be less than --wave-max")
    if args.n_pca < 1 or args.n_components < 1:
        parser.error("--n-pca and --n-components must be positive")
    if args.max_iter < 1 or args.max_epochs < 1 or args.threads < 1:
        parser.error("iteration limits and --threads must be positive")
    if args.max_spectra is not None and args.max_spectra < 1:
        parser.error("--max-spectra must be positive")
    if args.tol < 0:
        parser.error("--tol must be nonnegative")

    transmission = TelluricSpectra(
        pca_file=args.pca_file,
        D=None,
        wave_min=args.wave_min,
        wave_max=args.wave_max,
        R_out=args.r_out,
        n_pca=args.n_pca,
        cache_dir=args.processed_cache,
    )
    selection = None
    n_spectra = len(transmission)
    if args.max_spectra is not None:
        n_spectra = min(args.max_spectra, n_spectra)
        selection = np.arange(n_spectra)

    telluric = TelluricNMF(
        n_components=args.n_components,
        matrix_format=args.matrix_format,
    )
    fit_options = dict(
        solver=args.solver,
        selection=selection,
        cache=args.basis_cache,
        tol=args.tol,
        sparse_tol=TELLURIC_SPARSE_TOL,
        verbose=1,
    )
    fit_options["max_iter" if args.solver == "cd" else "max_epochs"] = (
        args.max_iter if args.solver == "cd" else args.max_epochs
    )

    print(
        f"Fitting G with {n_spectra:,} telluric spectra, {args.n_components} components, "
        f"{args.solver} solver, {args.wave_min:g}-{args.wave_max:g} Angstrom, "
        f"R_out={args.r_out:g}",
        flush=True,
    )
    with threadpool_limits(limits=args.threads):
        telluric.fit(transmission, **fit_options)
    print(f"Saved G basis: {telluric.cache_path}", flush=True)
    print(telluric.diagnostics, flush=True)


if __name__ == "__main__":
    main()
