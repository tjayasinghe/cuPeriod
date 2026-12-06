"""The astrometric periodogram: a period search on one-dimensional astrometry.

At each trial frequency ``nu`` the along-scan abscissae are fitted with the single-star
model (position, parallax, proper motion, and any nuisance terms) *plus* a circular
photocentre orbit,

.. math::

    w_{\\rm orb} = \\cos\\phi\\,(A \\cos\\theta + B \\sin\\theta)
                 + \\sin\\phi\\,(F \\cos\\theta + G \\sin\\theta),
    \\qquad \\phi = 2\\pi\\nu t,

whose four Thiele-Innes-like constants enter linearly. The statistic is the drop in
chi-square the orbit buys, :math:`\\Delta\\chi^2(\\nu) = \\chi^2_0 - \\chi^2(\\nu)`.

**Computation.** The single-star block of the normal equations does not depend on
``nu`` and is solved once. What does depend on it -- the cross terms between the
single-star and orbit columns, the orbit-orbit block, and the orbit columns against
the single-star residual -- are all weighted sums of ``cos``/``sin`` of ``phi`` and
``2 phi`` with fixed coefficients: ``2p + 2`` complex trigonometric sums at ``nu``
and three at ``2 nu`` (``p`` single-star parameters). On a uniform frequency grid
each is a type-1 NUFFT -- the same engine as the GLS backend (finufft on the CPU,
cufinufft on the GPU) -- and the orbit's contribution follows from a 4x4 Schur
complement per frequency:

.. math::

    \\Delta\\chi^2 = r^{\\sf T} M^{-1} r,\\quad
    M = A_{11} - A_{01}^{\\sf T} A_{00}^{-1} A_{01},\\quad
    r = X_1^{\\sf T} W (w - X_0 \\hat p_0).

A direct evaluation (``backend="numpy"``) gives the same numbers to rounding, on any
grid.

A circular model is not a restriction for *finding* orbits: an eccentric orbit's
fundamental dominates its signal up to high eccentricities, as for radial-velocity
periodograms. The orbit's elements come from :func:`cuperiod.fit_astrometry` at the
peak.
"""

from __future__ import annotations

from typing import Any, Final, Literal

import numpy as np

from cuperiod.astrometry.series import AlongScanSeries
from cuperiod.core._typing import FloatArray
from cuperiod.core.backend import (
    cuda_available,
    ensure_cuda_dll_path,
    has_module,
    normalize_backend,
)
from cuperiod.core.errors import BackendUnavailableError, InsufficientDataError
from cuperiod.core.grid import GridSpec, uniform_frequency_grid
from cuperiod.core.result import Periodogram

Normalization = Literal["standard", "chi2", "f"]

#: Names of the four orbit constants, in the order of the orbit columns
#: ``cos(phi)cos(theta)``, ``cos(phi)sin(theta)``, ``sin(phi)cos(theta)``,
#: ``sin(phi)sin(theta)``.
ORBIT_PARAMETERS: Final = ("A", "B", "F", "G")

#: Default highest trial frequency (cycles/day): orbital periods down to one day.
#: Astrometric signatures shrink as ``P**(2/3)``, so shorter orbits are rarely
#: detectable; raise it (``maximum_frequency=``) for very nearby systems.
DEFAULT_MAXIMUM_FREQUENCY: Final = 1.0

#: Default oversampling: samples per resolution element ``1/baseline``.
DEFAULT_SAMPLES_PER_PEAK: Final = 10

#: NUFFT relative tolerance (as for GLS).
DEFAULT_EPS: Final = 1e-9

#: Elements of one transient ``(frequencies, points)`` complex matrix in the direct
#: evaluation (32 MB).
_DIRECT_CHUNK: Final = 1 << 21

#: An eigenvalue of the reduced orbit block below this fraction of the block's scale
#: is a direction the single-star model already spans (no orbit information).
_DEGENERATE_RTOL: Final = 1e-8


def default_astrometric_grid(
    series: AlongScanSeries,
    *,
    minimum_frequency: float | None = None,
    maximum_frequency: float = DEFAULT_MAXIMUM_FREQUENCY,
    samples_per_peak: float = DEFAULT_SAMPLES_PER_PEAK,
) -> GridSpec:
    """The uniform frequency grid :func:`astrometric_periodogram` uses by default.

    From ``minimum_frequency`` (default: one cycle over the baseline; longer periods
    are not resolved and show up as curvature the proper motion cannot absorb) to
    ``maximum_frequency`` (default 1 c/d), at ``samples_per_peak`` samples per
    ``1/baseline``.
    """
    finite = series.finite()
    baseline = finite.baseline
    if not baseline > 0.0:
        raise InsufficientDataError("astrometric periodogram: no usable time baseline")
    lowest = 1.0 / baseline if minimum_frequency is None else float(minimum_frequency)
    return uniform_frequency_grid(
        baseline,
        maximum_frequency=float(maximum_frequency),
        minimum_frequency=lowest,
        samples_per_peak=samples_per_peak,
    )


class _Prepared:
    """Everything frequency-independent: the single-star fit and the sum strengths."""

    def __init__(self, series: AlongScanSeries, reference_epoch: float) -> None:
        x0, names = series.base_design(reference_epoch)
        weights = 1.0 / (series.error * series.error)
        root = np.sqrt(weights)
        coef, _residual, rank, _sv = np.linalg.lstsq(
            x0 * root[:, None], series.abscissa * root, rcond=None
        )
        if rank < x0.shape[1]:
            raise InsufficientDataError(
                "astrometric periodogram: the single-star model is degenerate for this "
                f"sampling (rank {rank} < {x0.shape[1]} parameters); the scan angles "
                "or parallax factors do not vary enough"
            )
        residual = series.abscissa - x0 @ coef
        self.names = names
        self.n_base = x0.shape[1]
        self.chi2_0 = float(np.sum(weights * residual * residual))
        self.a00 = (x0 * weights[:, None]).T @ x0
        s, c = np.sin(series.scan_angle), np.cos(series.scan_angle)
        rows = []
        for k in range(self.n_base):
            rows.append(weights * x0[:, k] * c)
            rows.append(weights * x0[:, k] * s)
        rows.append(weights * residual * c)
        rows.append(weights * residual * s)
        self.single = np.stack(rows)  # sums at nu
        self.double = np.stack([weights * c * c, weights * c * s, weights * s * s])
        self.constants = self.double.sum(axis=1)  # sums at 0 (the "1" of cos^2 = ...)
        # Phases from the first measurement: the origin only rotates (A, F) and (B, G)
        # together, which leaves the chi-square unchanged, and it keeps the NUFFT's
        # points small.
        self.tau = series.time - float(series.time.min())


def _direct_sums(
    prep: _Prepared, frequency: FloatArray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact trigonometric sums ``(n_single, nf)`` and ``(3, nf)`` on any grid."""
    n_points = prep.tau.size
    chunk = max(1, _DIRECT_CHUNK // max(n_points, 1))
    single = np.empty((prep.single.shape[0], frequency.size), dtype=np.complex128)
    double = np.empty((3, frequency.size), dtype=np.complex128)
    for start in range(0, frequency.size, chunk):
        f = frequency[start : start + chunk]
        phase = np.exp(2j * np.pi * np.outer(f, prep.tau))
        single[:, start : start + chunk] = (phase @ prep.single.T).T
        double[:, start : start + chunk] = ((phase * phase) @ prep.double.T).T
    return single, double


def _nufft_sums(
    prep: _Prepared, f0: float, df: float, nf: int, backend: str, eps: float
) -> tuple[np.ndarray, np.ndarray]:
    """The same sums through the GLS NUFFT engine (finufft or cufinufft)."""
    from cuperiod.methods.gls import _trig_sums

    tau: Any = prep.tau
    single: Any = prep.single
    double: Any = prep.double
    if backend == "cufinufft":
        ensure_cuda_dll_path()
        import cupy as cp

        tau, single, double = cp.asarray(tau), cp.asarray(single), cp.asarray(double)
    s1 = _trig_sums(tau, single, f0, df, nf, backend, eps)  # type: ignore[arg-type]
    s2 = _trig_sums(
        tau, double, 2.0 * f0, 2.0 * df, nf, backend, eps  # type: ignore[arg-type]
    )
    if backend == "cufinufft":
        # Complex sums: copy them back as they are (the shared ``to_host`` helper
        # converts to float64, which would drop the imaginary parts).
        return s1.get(), s2.get()
    return np.asarray(s1), np.asarray(s2)


def _delta_chi2(
    prep: _Prepared, single: np.ndarray, double: np.ndarray
) -> FloatArray:
    """``Delta chi^2`` per frequency from the trigonometric sums (Schur complement)."""
    p = prep.n_base
    nf = single.shape[1]
    sc = single[0 : 2 * p : 2].T  # (nf, p): sum w x_k c e^{i phi}
    ss = single[1 : 2 * p : 2].T  # (nf, p): sum w x_k s e^{i phi}
    a01 = np.stack([sc.real, ss.real, sc.imag, ss.imag], axis=-1)  # (nf, p, 4)
    rc, rs = single[2 * p], single[2 * p + 1]
    r = np.stack([rc.real, rs.real, rc.imag, rs.imag], axis=-1)  # (nf, 4)

    kcc, kcs, kss = prep.constants
    dcc, dcs, dss = double
    a11 = np.empty((nf, 4, 4))
    a11[:, 0, 0] = 0.5 * (kcc + dcc.real)
    a11[:, 1, 1] = 0.5 * (kss + dss.real)
    a11[:, 2, 2] = 0.5 * (kcc - dcc.real)
    a11[:, 3, 3] = 0.5 * (kss - dss.real)
    a11[:, 0, 1] = a11[:, 1, 0] = 0.5 * (kcs + dcs.real)
    a11[:, 2, 3] = a11[:, 3, 2] = 0.5 * (kcs - dcs.real)
    a11[:, 0, 2] = a11[:, 2, 0] = 0.5 * dcc.imag
    a11[:, 0, 3] = a11[:, 3, 0] = 0.5 * dcs.imag
    a11[:, 1, 2] = a11[:, 2, 1] = 0.5 * dcs.imag
    a11[:, 1, 3] = a11[:, 3, 1] = 0.5 * dss.imag

    solved = np.linalg.solve(prep.a00, a01.transpose(1, 0, 2).reshape(p, -1))
    solved = solved.reshape(p, nf, 4).transpose(1, 0, 2)  # A00^-1 A01
    reduced = a11 - np.einsum("fki,fkj->fij", a01, solved)
    reduced = 0.5 * (reduced + reduced.transpose(0, 2, 1))
    eigenvalues, eigenvectors = np.linalg.eigh(reduced)
    scale = np.trace(a11, axis1=1, axis2=2)[:, None] / 4.0
    usable = eigenvalues > _DEGENERATE_RTOL * scale
    projected = np.einsum("fij,fi->fj", eigenvectors, r)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(usable, projected * projected / eigenvalues, 0.0)
    delta = terms.sum(axis=1)
    return np.asarray(
        np.clip(np.nan_to_num(delta, nan=0.0), 0.0, prep.chi2_0), dtype=np.float64
    )


def _uniform_parameters(values: FloatArray) -> tuple[float, float, int] | None:
    """``(f0, df, nf)`` if ``values`` is an arithmetic progression, else ``None``."""
    if values.size < 2:
        return None
    step = float(values[1] - values[0])
    if not step > 0.0:
        return None
    expected = values[0] + step * np.arange(values.size)
    if not np.allclose(values, expected, rtol=0.0, atol=1e-9 * abs(values[-1])):
        return None
    return float(values[0]), step, int(values.size)


def _resolve_backend(requested: str, uniform: bool) -> str:
    """The concrete backend: ``numpy``, ``finufft`` or ``cufinufft``."""
    choice = normalize_backend(requested)
    aliases = {"direct": "numpy"}
    choice = aliases.get(choice, choice)
    gpu = cuda_available() and has_module("cufinufft")
    if choice == "auto":
        if not uniform:
            return "numpy"
        if gpu:
            return "cufinufft"
        return "finufft" if has_module("finufft") else "numpy"
    if choice == "cpu":
        return "finufft" if uniform and has_module("finufft") else "numpy"
    if choice in ("gpu", "cufinufft"):
        if not gpu:
            raise BackendUnavailableError(
                "astrometric periodogram: the GPU backend needs cupy, cufinufft and a "
                "CUDA device"
            )
        if not uniform:
            raise ValueError(
                "astrometric periodogram: the GPU backend needs a uniform frequency "
                "grid; use backend='numpy' for other grids"
            )
        return "cufinufft"
    if choice == "finufft":
        if not has_module("finufft"):
            raise BackendUnavailableError("finufft is not installed")
        if not uniform:
            raise ValueError(
                "astrometric periodogram: the NUFFT backends need a uniform frequency "
                "grid; use backend='numpy' for other grids"
            )
        return "finufft"
    if choice == "numpy":
        return "numpy"
    raise ValueError(
        "astrometric periodogram: backend must be 'auto', 'cpu', 'gpu', 'numpy', "
        f"'finufft' or 'cufinufft', got {requested!r}"
    )


def astrometric_periodogram(
    series: AlongScanSeries,
    *,
    grid: GridSpec | None = None,
    minimum_frequency: float | None = None,
    maximum_frequency: float = DEFAULT_MAXIMUM_FREQUENCY,
    samples_per_peak: float = DEFAULT_SAMPLES_PER_PEAK,
    normalization: Normalization = "standard",
    backend: str = "auto",
    eps: float = DEFAULT_EPS,
) -> Periodogram:
    """Search one-dimensional astrometry for an orbiting photocentre.

    Parameters
    ----------
    series : AlongScanSeries
        The along-scan measurements (e.g. from
        :func:`cuperiod.read_gaia_epoch_astrometry`). Non-finite measurements are
        dropped.
    grid : GridSpec, optional
        Trial frequencies (or periods). Defaults to
        :func:`default_astrometric_grid` with the next three arguments.
    minimum_frequency : float, optional
        Lowest trial frequency, cycles/day; default ``1/baseline``.
    maximum_frequency : float, default 1.0
        Highest trial frequency, cycles/day.
    samples_per_peak : float, default 10
        Grid oversampling per ``1/baseline``.
    normalization : {"standard", "chi2", "f"}, default "standard"
        The reported power: ``"standard"`` is the fraction of the single-star
        chi-square the orbit removes, ``Delta chi^2 / chi^2_0`` in ``[0, 1]`` (does
        not depend on the error scale); ``"chi2"`` is ``Delta chi^2`` itself (with
        correct errors, about chi-square with 4 degrees of freedom at one frequency
        under the no-orbit hypothesis); ``"f"`` is the F statistic
        ``(Delta chi^2 / 4) / (chi^2 / (N - p - 4))``, robust to a common error
        scale. ``Delta chi^2`` is always in ``extras["delta_chi2"]``.
    backend : str, default "auto"
        ``"numpy"`` (direct sums, any grid), ``"finufft"`` (CPU NUFFT) or
        ``"cufinufft"`` (GPU NUFFT), or ``"auto"``/``"cpu"``/``"gpu"``. The NUFFT
        backends need a uniform frequency grid.
    eps : float, default 1e-9
        NUFFT relative tolerance.

    Returns
    -------
    Periodogram
        ``method="ASTROMETRIC"``; ``objective_sense="max"``. ``meta`` carries the
        single-star ``chi2_base``, the fitted single-star parameter names, the
        normalization and the series' own ``meta`` (source id, ...).

    Raises
    ------
    InsufficientDataError
        If fewer measurements than parameters remain, or the single-star model is
        degenerate.

    Notes
    -----
    Orbits longer than the baseline are not resolved: they appear as a rise towards
    the lowest frequency (curvature that a linear proper motion cannot absorb). An
    orbit with a period near one year competes with the parallax and loses power.
    """
    data = series.finite()
    reference = data.resolved_reference_epoch()
    if grid is None:
        grid = default_astrometric_grid(
            data,
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
            samples_per_peak=samples_per_peak,
        )
    values = np.asarray(grid.values, dtype=np.float64)
    frequency = values if grid.kind == "frequency" else np.sort(1.0 / values)
    n_parameters = 5 + len(data.nuisance) + len(ORBIT_PARAMETERS)
    if data.n <= n_parameters:
        raise InsufficientDataError(
            f"astrometric periodogram: {data.n} measurements cannot constrain "
            f"{n_parameters} parameters"
        )
    if normalization not in ("standard", "chi2", "f"):
        raise ValueError(
            "normalization must be 'standard', 'chi2' or 'f', got "
            f"{normalization!r}"
        )
    uniform = _uniform_parameters(frequency) if grid.kind == "frequency" else None
    resolved = _resolve_backend(backend, uniform is not None)
    prep = _Prepared(data, reference)
    if resolved == "numpy":
        single, double = _direct_sums(prep, frequency)
    else:
        assert uniform is not None
        f0, df, nf = uniform
        single, double = _nufft_sums(prep, f0, df, nf, resolved, eps)
    delta = _delta_chi2(prep, single, double)
    power = _normalise(delta, prep.chi2_0, data.n - n_parameters, normalization)
    return Periodogram.from_spectrum(
        method="ASTROMETRIC",
        backend=resolved,
        frequency=frequency,
        power=power,
        objective_sense="max",
        n_samples=data.n,
        baseline=data.baseline,
        extras={"delta_chi2": delta},
        meta={
            **dict(data.meta),
            "chi2_base": prep.chi2_0,
            "base_parameters": tuple(prep.names),
            "normalization": normalization,
            "reference_epoch": reference,
        },
    )


def _normalise(
    delta: FloatArray, chi2_0: float, dof: int, normalization: str
) -> FloatArray:
    if normalization == "chi2":
        return delta
    if normalization == "standard":
        return delta / chi2_0 if chi2_0 > 0.0 else np.zeros_like(delta)
    remaining = np.maximum(chi2_0 - delta, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f_stat = (delta / 4.0) / (remaining / dof)
    return np.where(np.isfinite(f_stat), f_stat, np.inf)


__all__ = [
    "DEFAULT_MAXIMUM_FREQUENCY",
    "DEFAULT_SAMPLES_PER_PEAK",
    "ORBIT_PARAMETERS",
    "astrometric_periodogram",
    "default_astrometric_grid",
]
