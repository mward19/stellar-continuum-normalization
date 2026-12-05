"""Shared basis-training settings used by the HARPS workflow.

Edit the constants below to change the training grid or NMF fit. Data and cache paths
default to the persistent project directory under ~/nobackup/autodelete; environment
variables can override the data, cache, and HARPS input roots.
"""
import os
from pathlib import Path
import numpy as np

from src.load_spectra import BOSZSpectra
from src.model import SpectralNMF
from src.nmf_cache import NMFCache
from src.preparation import describe_bosz, select_bosz


PERSISTENT_ROOT = Path.home() / 'nobackup' / 'autodelete' / 'stellar-continuum-normalization'
DATA_ROOT = Path(os.environ.get('STELLAR_DATA_DIR', PERSISTENT_ROOT / 'data')).expanduser()
HARPS_DATA_DIR = Path(os.environ.get('HARPS_DATA_DIR', DATA_ROOT / 'harps')).expanduser()
RAW_SPECTRA = DATA_ROOT / 'bosz' / 'raw'
PROCESSED_SPECTRA = DATA_ROOT / 'bosz' / 'processed-harps'
RUN_CACHE = Path(os.environ.get('STELLAR_CACHE_DIR', PERSISTENT_ROOT / 'cache')).expanduser()
PREPARED_MATRIX = RUN_CACHE / 'harps_prepared'
BASIS_CACHE = RUN_CACHE / 'stellar'

# BOSZ grid selection and processing. These settings are shared by preprocessing
# and fitting; changing selection or preparation changes the prepared-matrix key.
R_IN = 300_000
R_OUT = 115_000
WAVE_MIN = 3000
WAVE_MAX = 7000
BOSZ_ATMOSPHERES = ('mp', 'ms')
BOSZ_TEFF_MIN = None
BOSZ_TEFF_MAX = 8000
ROW_STRIDE = 1

# NMF defaults. Change these here for both the trainer and its saved metadata.
DEFAULT_SOLVER = 'cd'
MATRIX_FORMAT = 'dense'
N_COMPONENTS = 16
NMF_TOL = 1e-4
NMF_MAX_ITER = 10_000
MINIBATCH_MAX_EPOCHS = 1_000
SPARSE_TOL = 0.0
NMF_THREADS = 16

# Telluric PCA grid and G-basis training. Its wavelength coverage should overlap
# the stellar basis and the observations being normalized.
TELLURIC_PCA_FILE = DATA_ROOT / 'telluric' / 'TellPCA_3000_10500_R120000.fits'
TELLURIC_PROCESSED_CACHE = DATA_ROOT / 'telluric' / 'processed'
TELLURIC_BASIS_CACHE = RUN_CACHE / 'telluric'
TELLURIC_WAVE_MIN = 3000
TELLURIC_WAVE_MAX = 7000
TELLURIC_R_OUT = 115_000
TELLURIC_N_PCA = 4
TELLURIC_N_COMPONENTS = 4
TELLURIC_SOLVER = 'cd'
TELLURIC_MATRIX_FORMAT = 'dense'
TELLURIC_MAX_ITER = 10_000
TELLURIC_MAX_EPOCHS = 1_000
TELLURIC_TOL = 1e-4
TELLURIC_SPARSE_TOL = 0.0


def select_harps_rows(spectra, row_stride=1):
    """Return MARCS row indices in the canonical order used by matrix caches."""
    if not isinstance(row_stride, int) or isinstance(row_stride, bool) or row_stride < 1:
        raise ValueError('row_stride must be a positive integer')
    selection = select_bosz(
        spectra,
        atmos=BOSZ_ATMOSPHERES,
        teff_min=BOSZ_TEFF_MIN,
        teff_max=BOSZ_TEFF_MAX,
    )
    return np.asarray(
        sorted(selection, key=lambda row: tuple(vars(spectra.ids[int(row)]).values())),
        dtype=np.int64,
    )[::row_stride]


def load_harps_training_data(
    matrix_format=MATRIX_FORMAT, row_stride=ROW_STRIDE,
    solver=DEFAULT_SOLVER, debug_max_spectra=None
):
    """Return the BOSZ loader, selected MARCS rows, trainer, and matrix cache."""
    if not isinstance(row_stride, int) or isinstance(row_stride, bool) or row_stride < 1:
        raise ValueError('row_stride must be a positive integer')
    spectra = BOSZSpectra(
        root=RAW_SPECTRA,
        R_in=R_IN,
        R_out=R_OUT,
        D=None,
        wave_min=WAVE_MIN,
        wave_max=WAVE_MAX,
        cache_dir=PROCESSED_SPECTRA,
    )
    # Sort before applying the debug cap so a debug run is a prefix of the full
    # prepared matrix and can reuse its first rows without copying the full grid.
    selection = select_harps_rows(spectra, row_stride)
    if debug_max_spectra is not None:
        if not isinstance(debug_max_spectra, int) or isinstance(debug_max_spectra, bool) or debug_max_spectra < 1:
            raise ValueError('debug_max_spectra must be a positive integer or None')
        selection = selection[:debug_max_spectra]
    trainer = SpectralNMF(
        n_components=N_COMPONENTS,
        matrix_format=matrix_format,
    )
    trainer.fit_config = trainer._fit_config(
        solver,
        dict(max_iter=NMF_MAX_ITER, tol=NMF_TOL, sparse_tol=SPARSE_TOL, verbose=1)
        if solver == 'cd'
        else dict(max_epochs=MINIBATCH_MAX_EPOCHS, tol=NMF_TOL,
                  sparse_tol=SPARSE_TOL, verbose=1)
    )
    return spectra, selection, trainer, NMFCache(PREPARED_MATRIX)


def prepared_matrix_params(spectra, selection, trainer):
    """Return the exact preprocessing-cache key used by prepare_bosz()."""
    _, preprocessing, source_manifest, _ = describe_bosz(
        spectra,
        selection,
        threshold=trainer.fit_config['sparse_tol'],
        floor=trainer.config['sparse_floor'],
        matrix_format=trainer.config['matrix_format'],
    )
    return dict(preprocessing=preprocessing, source_manifest=source_manifest)
