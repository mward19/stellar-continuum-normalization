"""Shared HARPS grid, selection, trainer, and prepared-matrix cache settings."""
from pathlib import Path
import numpy as np

from src.load_spectra import BOSZSpectra
from src.model import SpectralNMF
from src.nmf_cache import NMFCache
from src.preparation import describe_bosz, select_bosz


HOME = Path('/home/mward19')
REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE = Path('cache-high-res')
RAW_SPECTRA = HOME / 'nobackup/autodelete/bosz-spectra/data'
PROCESSED_SPECTRA = HOME / 'nobackup/autodelete/bosz-spectra/processed-harps' / CACHE
PREPARED_MATRIX = REPO_ROOT / CACHE / 'harps_prepared'
BASIS_CACHE = REPO_ROOT / CACHE / 'stellar'


def select_harps_rows(spectra, row_stride=1):
    """Return MARCS row indices in the canonical order used by matrix caches."""
    if not isinstance(row_stride, int) or isinstance(row_stride, bool) or row_stride < 1:
        raise ValueError('row_stride must be a positive integer')
    selection = select_bosz(spectra)
    return np.asarray(
        sorted(selection, key=lambda row: tuple(vars(spectra.ids[int(row)]).values())),
        dtype=np.int64,
    )[::row_stride]


def load_harps_training_data(
    matrix_format='dense', row_stride=1, solver='cd', debug_max_spectra=None
):
    """Return the BOSZ loader, selected MARCS rows, trainer, and matrix cache."""
    if not isinstance(row_stride, int) or isinstance(row_stride, bool) or row_stride < 1:
        raise ValueError('row_stride must be a positive integer')
    spectra = BOSZSpectra(
        root=RAW_SPECTRA,
        R_in=300_000,
        R_out=115_000,
        D=None,
        wave_min=3000,
        wave_max=7000,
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
        n_components=16,
        matrix_format=matrix_format,
    )
    trainer.fit_config = trainer._fit_config(
        solver,
        dict(max_iter=10_000, tol=1e-4, sparse_tol=0.0, verbose=1)
        if solver == 'cd'
        else dict(max_epochs=1000, sparse_tol=0.0, verbose=1)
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
