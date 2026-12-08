"""Continuum-response bases and constrained fitting of individual observations.

Training and artifact persistence live in nmf.py and nmf_cache.py. Public classes
are re-exported here so callers can import the complete API from src.model.
"""

from dataclasses import dataclass, field
import warnings

import numpy as np
from scipy import sparse

from src.least_squares import DirectLeastSquares, LeastSquaresMethod
from src.nmf import SpectralNMF, TelluricNMF
from src.nmf_cache import NMFCache, CacheMiss, CacheValidationError

C_KMS = 299792.458


class ContinuumResponseBasis:
    """Single-order response design matrix with an injectable basis function.

    basis_function(wavelength, n_modes) returns (pixels, n_modes), evaluated
    on the full order before any bad-pixel masking.
    """

    def __init__(self, n_modes=9, *, basis_function=None):
        if not isinstance(n_modes, (int, np.integer)) or n_modes < 1:
            raise ValueError('n_modes must be a positive integer')
        self.n_modes = int(n_modes)
        self.basis_function = basis_function or self.fourier_basis

    @staticmethod
    def fourier_basis(wavelength, n_basis):
        """Build n_basis Fourier columns over one wavelength order."""
        wavelength = np.asarray(wavelength, dtype=float)
        span = wavelength.max() - wavelength.min()
        # Center and scale the wavelengths
        x = np.pi * (wavelength - wavelength.mean()) / span

        columns = [np.ones_like(x)]  # constant term
        k = 1

        while len(columns) < n_basis:
            columns.append(np.sin(k * x))
            if len(columns) < n_basis:
                columns.append(np.cos(k * x))
            k += 1

        return np.column_stack(columns)
        #This function will take in the spectra as a data line and turn it into a matrix
        #The columns of the matrix it contructs are one function, all the funtions together
        # will be combined to model a continuum based on the the amount of basis vectors 
        #selected later. I am a bit concered about how the data will be converted from an image
        #to a data stream for conversion to a matrix. The when loop goes through each column
        # add the repective function neccesary. Then the function will spit out a 2D matrix 
        # that is N wavelengths and n_basis functions. 

    def design_matrix(self, wavelength):
        wave = np.asarray(wavelength, dtype=np.float64)
        if wave.ndim != 1 or len(wave) == 0:
            raise ValueError('Wavelengths must be a nonempty one-dimensional array')
        finite = wave[np.isfinite(wave)]
        if len(finite) < 2 or np.ptp(finite) <= 0:
            raise ValueError('The order requires at least two distinct finite wavelengths')
        # Invalid wavelengths are excluded from fitting, so give their unused basis rows a safe input.
        basis_wave = np.where(np.isfinite(wave), wave, finite.mean())
        block = np.asarray(self.basis_function(basis_wave, self.n_modes), dtype=np.float64)
        if block.shape != (len(wave), self.n_modes) or not np.isfinite(block).all():
            raise ValueError('Continuum basis returned an invalid matrix')
        return block


@dataclass
class ContinuumFitResult:
    alpha: np.ndarray
    beta: np.ndarray
    gamma: np.ndarray
    wavelengths: object
    continuum: object
    stellar_flux: object
    telluric_transmission: object
    model_flux: object
    rectified_flux: object
    mask: object
    solver_result: object
    least_squares_info: dict = field(default_factory=dict)

    @property
    def success(self):
        return self.solver_result.success

    @property
    def status(self):
        return self.solver_result.status

    @property
    def message(self):
        return self.solver_result.message

    def __iter__(self):
        # Retain tuple-unpacking convenience for callers interested only in coefficients.
        yield self.alpha
        yield self.beta
        yield self.gamma


class ContinuumNormalizer:
    """Assemble fitted absorption bases and solve bounded weighted least squares.

    No data loading, NMF fitting, or cache lookup occurs in this constructor.
    variance_order=1 preserves the previous weighting; 2 selects the paper's
    second-order approximation explicitly. No instrumental broadening is applied.
    """

    def __init__(self, stellar, telluric=None, response_basis=None, *, variance_order=1):
        if not isinstance(stellar, SpectralNMF):
            raise TypeError('stellar must be a fitted SpectralNMF; call fit() or load() first')
        stellar._require_fitted()
        if telluric is not None:
            if not isinstance(telluric, TelluricNMF):
                raise TypeError('telluric must be a fitted TelluricNMF or None')
            telluric._require_fitted()
            for key in ('wavelength_unit', 'wavelength_convention'):
                first, second = stellar.preprocessing.get(key), telluric.preprocessing.get(key)
                if first not in (None, 'unspecified') and second not in (None, 'unspecified') and first != second:
                    raise ValueError(f'Stellar and telluric {key} differ; convert explicitly before fitting')
        if variance_order not in (1, 2):
            raise ValueError('variance_order must be 1 or 2')
        self.stellar, self.telluric = stellar, telluric
        self.response_basis = response_basis if response_basis is not None else ContinuumResponseBasis()
        if not hasattr(self.response_basis, 'design_matrix') or not hasattr(self.response_basis, 'n_modes'):
            raise TypeError('response_basis must provide design_matrix() and n_modes')
        self.variance_order = variance_order

    @property
    def F(self):
        return self.stellar.components_

    @property
    def G(self):
        return None if self.telluric is None else self.telluric.components_

    @property
    def bosz_wave_out(self):
        return self.stellar.wavelengths

    @property
    def telluric_wave_out(self):
        return None if self.telluric is None else self.telluric.wavelengths

    def fit(
        self,
        wavelengths,
        flux=None,
        flux_errors=None,
        *,
        rv=0.,
        mask=None,
        tol=1e-10,
        lsq_solver='lsmr',
        least_squares=None,
        max_iter=None,
        verbose=False,
    ):
        """Fit one order. True in mask means retain; outputs preserve the 1-D input shape.

        Nonpositive/nonfinite flux/errors and wavelengths outside basis coverage are
        excluded. Output predictions are NaN at excluded pixels. RV is a fixed
        observed-frame stellar velocity in km/s; tellurics remain in the observer frame.
        ``least_squares`` is a method object such as ``SketchAndSolve(...)``;
        ``lsq_solver`` selects SciPy's inner LSMR or exact backend.
        """
        if flux is None and hasattr(self, '_legacy_observation'):
            flux = wavelengths
            wavelengths, flux_errors = self._legacy_observation
        if flux is None or flux_errors is None:
            raise ValueError('Provide wavelengths, flux, and flux_errors for this observation')
        if lsq_solver not in ('lsmr', 'exact'):
            raise ValueError("lsq_solver must be 'lsmr' or 'exact'")
        if least_squares is None:
            least_squares = DirectLeastSquares()
        if not isinstance(least_squares, LeastSquaresMethod):
            raise TypeError('least_squares must be a LeastSquaresMethod object or None')
        if not np.isfinite(rv) or 1 + rv / C_KMS <= 0:
            raise ValueError('Invalid observed-frame radial velocity')
        wave = np.asarray(wavelengths, dtype=np.float64)
        observed = np.asarray(flux, dtype=np.float64)
        errors = np.asarray(flux_errors, dtype=np.float64)
        if any(array.ndim != 1 for array in (wave, observed, errors)):
            raise ValueError('Wavelengths, flux and errors must be one-dimensional arrays for one order')
        if len(wave) == 0 or observed.shape != wave.shape or errors.shape != wave.shape:
            raise ValueError('Wavelengths, flux and errors must have matching nonempty shapes')

        # Stellar absorption uses rest wavelengths; tellurics stay in the observer frame.
        rest_wave = wave / (1 + rv / C_KMS)
        good = np.isfinite(wave) & np.isfinite(observed) & np.isfinite(errors) & (observed > 0) & (errors > 0)
        good &= (rest_wave >= self.stellar.wavelengths[0]) & (rest_wave <= self.stellar.wavelengths[-1])
        if self.telluric is not None:
            good &= (wave >= self.telluric.wavelengths[0]) & (wave <= self.telluric.wavelengths[-1])
        if mask is not None:
            flat_mask = np.asarray(mask)
            if flat_mask.ndim != 1 or flat_mask.shape != wave.shape:
                raise ValueError('Mask must be a one-dimensional array matching the observed order')
            if not np.isin(flat_mask, [0, 1]).all():
                raise ValueError('Mask entries must be boolean')
            good &= flat_mask.astype(bool)
        if not good.any():
            raise ValueError('No usable pixels remain after masking and coverage checks')

        # Evaluate continuum modes on the full order before applying the pixel mask.
        H = sparse.csr_matrix(self.response_basis.design_matrix(wave)[good])
        F = self.stellar.evaluate(rest_wave[good]).T
        G = self.telluric.evaluate(wave[good]).T if self.telluric is not None else np.empty((good.sum(), 0))
        ratio = (errors[good] / observed[good])**2
        weight = 1 / np.sqrt(ratio + .5 * ratio**2) if self.variance_order == 2 else observed[good] / errors[good]
        A = sparse.hstack([sparse.csr_matrix(-F), sparse.csr_matrix(-G), H], format='csr')
        weighted_A = sparse.diags(weight) @ A
        K, L = F.shape[1], G.shape[1]

        # Absorption weights are nonnegative; continuum coefficients are unbounded.
        lower = np.r_[np.zeros(K + L), np.full(H.shape[1], -np.inf)]
        target = weight * np.log(observed[good])
        solve_outcome = least_squares.solve(
            weighted_A,
            target,
            (lower, np.inf),
            solver=lsq_solver,
            tol=tol,
            max_iter=max_iter,
            verbose=verbose,
        )
        solved = solve_outcome.solver_result
        fit_info = dict(solve_outcome.info)
        full_residual = np.asarray(weighted_A @ solved.x - target).reshape(-1)
        fit_info['weighted_residual_norm'] = float(np.linalg.norm(full_residual))
        fit_info['weighted_cost'] = float(.5 * full_residual @ full_residual)
        alpha, beta, gamma = solved.x[:K], solved.x[K:K + L], solved.x[K + L:]
        stellar_flux = np.exp(-F @ alpha)
        telluric_transmission = np.exp(-G @ beta)
        continuum = np.exp(H @ gamma)

        def pack(values):
            full = np.full(wave.shape, np.nan)
            full[good] = values
            return full

        return ContinuumFitResult(
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            wavelengths=wavelengths,
            continuum=pack(continuum),
            stellar_flux=pack(stellar_flux),
            telluric_transmission=pack(telluric_transmission),
            model_flux=pack(np.exp(A @ solved.x)),
            rectified_flux=pack(observed[good] / continuum),
            mask=good,
            solver_result=solved,
            least_squares_info=fit_info,
        )

    @classmethod
    def from_cache(cls, F_path, G_path=None, flux_errors=None, order_wavelengths=None, n_modes=9):
        """Compatibility adapter for explicit legacy or versioned F/G artifact paths."""
        model = cls(SpectralNMF.load(F_path), None if G_path is None else TelluricNMF.load(G_path),
                    ContinuumResponseBasis(n_modes))
        if flux_errors is not None or order_wavelengths is not None:
            if flux_errors is None or order_wavelengths is None:
                raise ValueError('Legacy observation defaults require wavelengths and errors together')
            warnings.warn(
                'Pass wavelengths and flux_errors to fit() instead of from_cache()',
                DeprecationWarning,
                stacklevel=2
            )
            model._legacy_observation = (order_wavelengths, flux_errors)
        return model


def read_harps_e2ds(path):
    """
    Read an ESO/HARPS e2ds file. Returns (wave, flux, flux_err, rv), where wave, flux and flux_err
    have shape (n_pixels,) for a single-row file. Files with multiple orders are not yet
    supported. rv is the star's radial velocity [km/s] in the observer's frame.

    UNTESTED against a real file: the header keywords are from memory, so check them first.
    """
    from astropy.io import fits

    with fits.open(path) as hdul:
        header = hdul[0].header
        flux = np.asarray(hdul[0].data, dtype=np.float64)

    if flux.ndim == 2:
        if flux.shape[0] > 1:
            raise NotImplementedError('Fitting multiple e2ds orders is not implemented')
        if flux.shape[0] == 0:
            raise ValueError('The e2ds file contains no spectral orders')
        flux = flux[0]
    elif flux.ndim != 1:
        raise ValueError('Expected a one-dimensional spectrum or a single-row e2ds image')

    n_pixels = len(flux)
    pixel = np.arange(n_pixels)

    # Wavelength solution: a cubic polynomial in pixel number per order, with the 4 coefficients
    # of order o in HIERARCH ESO DRS CAL TH COEFF LL{4o} .. LL{4o+3}
    coeffs = [header[f"ESO DRS CAL TH COEFF LL{k}"] for k in range(4)]
    wave = np.polynomial.polynomial.polyval(pixel, coeffs)

    # e2ds has no error array; assume photon noise plus read noise, with flux in electrons
    read_noise = header.get("ESO DRS CCD SIGDET", 0.0)
    flux_err = np.sqrt(np.clip(flux, 0, None) + read_noise ** 2)

    # CCF RV is barycentric; the observed-frame velocity subtracts the barycentric Earth RV
    rv = header["ESO DRS CCF RVC"] - header["ESO DRS BERV"]
    return wave, flux, flux_err, rv


def read_harps_s1d(path, wave_min, wave_max, barycentric=False):
    """
    Read an ESO/HARPS s1d file (the pipeline's merged 1D spectrum on a uniform wavelength grid),
    keeping only wave_min <= wavelength <= wave_max [Angstrom]. Returns (wave, flux, flux_err, rv)
    with one-dimensional wave, flux and flux_err arrays. rv is the star's radial velocity [km/s]
    in the observer's frame.

    UNTESTED against a real file: the header keywords are from memory, so check them first.
    I'm also unsure whether the s1d wavelength grid is in the barycentric frame. If it is, pass
    barycentric=True: the wavelengths are then moved back to the observer's frame, so that the
    telluric lines line up with G, using the same (unchecked) sign convention as read_harps_e2ds.
    """
    from astropy.io import fits

    with fits.open(path) as hdul:
        header = hdul[0].header
        if hdul[0].data is not None:  # DRS image: wavelength grid is in the WCS keywords
            flux = np.asarray(hdul[0].data, dtype=np.float64)
            wave = header["CRVAL1"] + header["CDELT1"] * np.arange(len(flux))
            flux_err = None
        else:  # table with WAVE, FLUX and ERR columns
            table = hdul[1].data
            wave = np.asarray(table["WAVE"], dtype=np.float64).ravel()
            flux = np.asarray(table["FLUX"], dtype=np.float64).ravel()
            flux_err = np.asarray(table["ERR"], dtype=np.float64).ravel() if "ERR" in table.names else None

    # No error array in the DRS image; assume photon noise with flux in electrons (approximate,
    # since s1d is resampled and its pixels are correlated)
    if flux_err is None:
        flux_err = np.sqrt(np.clip(flux, 0, None))

    berv = header["ESO DRS BERV"]
    rv = header["ESO DRS CCF RVC"] - berv
    if barycentric:
        wave = wave * (1 - berv / C_KMS)

    keep = (wave >= wave_min) & (wave <= wave_max)
    return wave[keep], flux[keep], flux_err[keep], rv
