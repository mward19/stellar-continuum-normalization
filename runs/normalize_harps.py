#!/usr/bin/env python3
"""Normalize one HARPS e2ds FITS exposure with saved F and optional G bases."""

import argparse
from pathlib import Path

import numpy as np

from src.model import ContinuumNormalizer, SpectralNMF, TelluricNMF, read_harps_e2ds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spectrum", type=Path, help="path to an HARPS e2ds FITS exposure")
    parser.add_argument("--stellar-basis", required=True, type=Path, help="saved F basis .npy file")
    parser.add_argument("--telluric-basis", type=Path, help="saved G basis .npy file (optional)")
    parser.add_argument(
        "--output", type=Path,
        help="output .npz path (default: outputs/harps/<input-name>_normalized.npz)",
    )
    args = parser.parse_args()

    stellar = SpectralNMF.load(args.stellar_basis)
    telluric = TelluricNMF.load(args.telluric_basis) if args.telluric_basis else None
    wavelengths, flux, flux_errors, rv = read_harps_e2ds(args.spectrum)
    result = ContinuumNormalizer(stellar, telluric).fit(
        wavelengths, flux, flux_errors, rv=rv,
    )
    if not result.success:
        raise SystemExit(f"Continuum fit failed ({result.status}): {result.message}")

    output = args.output or Path("outputs/harps") / f"{args.spectrum.stem}_normalized.npz"
    output = output.expanduser()
    if output.suffix.lower() != ".npz":
        output = output.with_suffix(".npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        wavelengths=wavelengths,
        flux=flux,
        flux_errors=flux_errors,
        rv_kms=rv,
        continuum=result.continuum,
        rectified_flux=result.rectified_flux,
        stellar_flux=result.stellar_flux,
        telluric_transmission=result.telluric_transmission,
        model_flux=result.model_flux,
        mask=result.mask,
    )
    print(f"Saved normalized spectrum to {output.resolve()}")
    print(f"RV: {rv:.3f} km/s; retained {np.count_nonzero(result.mask):,} pixels")


if __name__ == "__main__":
    main()
