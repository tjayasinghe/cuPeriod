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

The form for ``r`` takes the single-star residual as exactly orthogonal to ``X_0``,
so the residual is refined once (solved for again) before the sums are taken. A
direct evaluation (``backend="numpy"``) takes the same sums on any grid.

Where ``M`` is nearly singular the Schur form loses precision: its small eigenvalues
are differences of much larger sums. That happens near ``nu = 0``, where the orbit
columns differ from the single-star ones only by curvature, and next to one cycle
per year, where the parallax takes up an orbit direction. Those frequencies (one to
four on the default grid of a DR4 source) are evaluated instead by orthogonalising
the orbit columns against the single-star design.

Measured at every frequency of the default grids and of grids from 0.01 to 3 cycles
over the baseline (plus spot checks down to 1e-4), on simulated data and the 12
sources of the Gaia DR4 pre-release, against full least-squares fits (in 40-digit
arithmetic, or an orthogonalised projection checked against them): the direct
evaluation agrees to 1e-12 of the largest ``Delta chi^2`` on the grid (at most
7.6e-13) and 2e-11 of the value at any frequency where it exceeds a thousandth of
the largest (at most 1.3e-11, near the top of the default grid). Its rounding also
grows with the abscissae's size over their errors, an rms of up to 4000 on those
sources: on simulated stars moving one to three arcseconds a year (an rms of 1e4 to
9e4) it reached 2.1e-11 of such a value at 0.5 to 1.2 cycles over the baseline. The
NUFFTs (default ``eps``) agree with the direct evaluation to about 5e-9 of the
largest and 2e-8 of such a value (at most 2.1e-8; 3e-10 at the median one), their
error too largest where ``M`` is nearly singular.

A circular model is not a restriction for *finding* orbits: an eccentric orbit's
fundamental dominates its signal up to high eccentricities, as for radial-velocity
periodograms. The orbit's elements come from :func:`cuperiod.fit_astrometry` at the
peak.
"""

from __future__ import annotations

from typing import Any, Final, Literal

import numpy as np

from cuperiod.astrometry.series import (
    ORBIT_PARAMETERS,
    AlongScanSeries,
    _column_norms,
)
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

#: A frequency whose reduced orbit block (the Schur complement ``M``) has an
#: eigenvalue below this fraction of the block's scale is re-evaluated by
#: :func:`_projected_delta_chi2`. ``M`` is a difference of sums, so an eigenvalue
#: ``lam`` (relative to the scale), and that direction's share of ``Delta chi^2``,
#: carry the sums' rounding amplified by ``1/lam``: about ``1e-15 / lam`` from the
#: direct sums and ``eps / (10 lam)`` from a NUFFT (both measured). The residual's
#: projection on that direction also carries the rounding of the whitened
#: abscissae ``w / sigma``: a relative error of order
#: ``1e-16 rms(w / sigma) / sqrt(lam Delta chi^2)`` once the single-star residual
#: is refined (see :class:`_Prepared`; measured errors were 0.1 to 2 times that).
#: Without that step a DR4 source with abscissae up to 3000 times their errors
#: gave 1e-10 at ``lam`` = 1e-2, and 1e-12 with it. Small
#: eigenvalues appear near ``nu = 0``, where the orbit columns differ from the
#: single-star ones only by curvature and ``lam`` falls as ``(nu T)**6`` -- to
#: about 1e-2 at half a cycle over the baseline ``T`` and 1e-8 at a twentieth on
#: DR4 data, where a fixed eigenvalue cut used to drop genuine orbit power -- and
#: next to one cycle per year, where the parallax takes up an orbit direction
#: (``lam`` of 1e-5 to 1e-4 on DR4 data). The default grid of a DR4 source has one
#: to four such frequencies, all within a few grid steps of one cycle per year.
_REFINE_RTOL: Final = 1e-2

#: Eigenvalues of ``M`` at or below this fraction of its scale are left out of the
#: Schur sum. This only keeps the sum finite on a direction with no orbit
#: information: every frequency where it matters is re-evaluated (above).
_DEGENERATE_RTOL: Final = 1e-12

#: In :func:`_projected_delta_chi2`, a singular value of the orthogonalised orbit
#: columns (each scaled to unit norm first) below this is a direction the
#: single-star design already spans: 0 at ``nu = 0``, and about 1e-15 (rounding)
#: at exactly one cycle per year on simulated data whose parallax factor is a pure
#: sinusoid. A genuine direction keeps a value far above it, and its share of
#: ``Delta chi^2`` a relative error near ``1e-15`` divided by that value.
_PROJECTED_RTOL: Final = 1e-10


def default_astrometric_grid(
    series: AlongScanSeries,
    *,
    minimum_frequency: float | None = None,
    maximum_frequency: float = DEFAULT_MAXIMUM_FREQUENCY,
    samples_per_peak: float = DEFAULT_SAMPLES_PER_PEAK,
) -> GridSpec:
    """The uniform frequency grid :func:`~cuperiod.astrometric_periodogram` uses by
    default.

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
        # The priors' pseudo-observations (target 0) follow the measurements. The
        # orbit columns vanish on them, so they enter A00 and chi2_0 but no sum.
        prior = series.prior_rows()
        design = np.concatenate([x0 * root[:, None], prior])
        target = np.concatenate([series.abscissa * root, np.zeros(prior.shape[0])])
        # Columns scaled to unit norm: a narrow prior's 1/sigma would otherwise set
        # the rank test's scale and make every other column look negligible.
        norms = _column_norms(design)
        design = design / norms
        scaled, _residual, rank, _sv = np.linalg.lstsq(design, target, rcond=None)
        coef = scaled / norms
        if rank < x0.shape[1]:
            raise InsufficientDataError(
                "astrometric periodogram: the single-star model is degenerate for this "
                f"sampling (rank {rank} < {x0.shape[1]} parameters); the scan angles "
                "or parallax factors do not vary enough"
            )
        residual = series.abscissa - x0 @ coef
        prior_residual = -(prior @ coef)
        # One step of iterative refinement. The rounding of ``coef`` leaves the
        # residual a component along the single-star columns of order the rounding
        # of the abscissae themselves (on a DR4 source, abscissae of up to 450 mas
        # against errors of 0.16 mas: 2e-11 in whitened units). The Schur sum takes
        # ``r`` as orthogonal to them, so on a nearly degenerate orbit direction
        # (eigenvalue ``lam`` of ``M``, low frequencies) that component becomes a
        # relative error in ``Delta chi^2`` of about its size over
        # ``sqrt(lam Delta chi^2)``: 1e-10 at half a cycle over the baseline on that
        # source. Solving again on the residual, whose values are small, removes it
        # down to the residual's own rounding (1e-13 there).
        correction = np.linalg.lstsq(
            design, np.concatenate([residual * root, prior_residual]), rcond=None
        )[0] / norms
        residual = residual - x0 @ correction
        prior_residual = prior_residual - prior @ correction
        self.names = names
        self.n_base = x0.shape[1]
        self.n_prior = prior.shape[0]
        self.chi2_0 = float(
            np.sum(weights * residual * residual) + np.sum(prior_residual**2)
        )
        self.a00 = (x0 * weights[:, None]).T @ x0 + prior.T @ prior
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
) -> tuple[FloatArray, FloatArray]:
    """``Delta chi^2`` per frequency from the trigonometric sums (Schur complement).

    Also returns the smallest eigenvalue of the reduced orbit block relative to its
    scale, per frequency: where it is small the Schur sum has lost precision (see
    ``_REFINE_RTOL``).
    """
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

    # Solve with A00 equilibrated by its diagonal: nuisance columns can be on any
    # scale, and a badly scaled A00 would amplify the rounding in M.
    unit = 1.0 / np.sqrt(np.diag(prep.a00))
    rhs = a01.transpose(1, 0, 2).reshape(p, -1) * unit[:, None]
    solved = np.linalg.solve(prep.a00 * np.outer(unit, unit), rhs) * unit[:, None]
    solved = solved.reshape(p, nf, 4).transpose(1, 0, 2)  # A00^-1 A01
    reduced = a11 - np.einsum("fki,fkj->fij", a01, solved)
    reduced = 0.5 * (reduced + reduced.transpose(0, 2, 1))
    eigenvalues, eigenvectors = np.linalg.eigh(reduced)
    scale = np.trace(a11, axis1=1, axis2=2)[:, None] / 4.0
    usable = eigenvalues > _DEGENERATE_RTOL * scale
    projected = np.einsum("fij,fi->fj", eigenvectors, r)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(usable, projected * projected / eigenvalues, 0.0)
        conditioning = eigenvalues[:, 0] / scale[:, 0]
    delta = terms.sum(axis=1)
    delta = np.clip(np.nan_to_num(delta, nan=0.0), 0.0, prep.chi2_0)
    # A NaN ratio (a zero scale) must also send the frequency to the re-evaluation.
    conditioning = np.nan_to_num(conditioning, nan=0.0)
    return (
        np.asarray(delta, dtype=np.float64),
        np.asarray(conditioning, dtype=np.float64),
    )


def _sin_minus_identity(x: np.ndarray) -> np.ndarray:
    """``sin(x) - x`` without the cancellation of the subtraction at small ``|x|``."""
    out: np.ndarray = np.sin(x) - x
    small = np.abs(x) < 1.0
    xs = x[small]
    x2 = xs * xs
    term = -xs * x2 / 6.0
    total = term.copy()
    # Taylor series to x**23 / 23!: at |x| < 1 the omitted terms are below 1e-24 of
    # the first.
    for k in range(2, 12):
        term = -term * x2 / ((2 * k) * (2 * k + 1))
        total += term
    out[small] = total
    return out


def _projected_delta_chi2(
    series: AlongScanSeries, reference_epoch: float, frequency: FloatArray
) -> FloatArray:
    """``Delta chi^2`` by explicit orthogonalisation, where the Schur sum is unsafe.

    The orbit columns, each scaled to unit norm, are orthogonalised against the
    whitened single-star design (QR, twice) and the single-star residual is
    projected on what remains (SVD). A direction the orbit barely adds, with
    singular value ``s``, then keeps a relative error near ``1e-15 / s``; the Schur
    form, like any normal equations, works with ``s**2`` and gives ``1e-15 / s**2``.

    Near ``nu = 0`` the orbit columns approach single-star ones -- ``cos phi`` times
    the scan terms tends to the offsets and ``sin phi`` to the proper motion -- and
    what the orbit adds is curvature of order ``phi**2`` and ``phi**3``. There the
    columns are first rewritten without the parts the single-star design spans,
    ``cos phi - 1 = -2 sin^2(phi / 2)`` and ``sin phi - phi`` (by its series), with
    ``phi`` counted from mid-baseline; that leaves the span of single-star and orbit
    columns, hence the chi-square, unchanged. At ``nu = 0`` the columns vanish and
    ``Delta chi^2`` is 0; as ``nu`` approaches 0 it tends to the drop that
    acceleration and jerk terms (``tau**2`` and ``tau**3`` along both coordinates)
    buy.
    """
    x0, _names = series.base_design(reference_epoch)
    root = 1.0 / series.error
    # The priors' pseudo-observations follow the measurements, as in _Prepared; the
    # orbit columns are 0 on them.
    prior = series.prior_rows()
    n_prior = prior.shape[0]
    x0w = np.concatenate([x0 * root[:, None], prior])
    q0, _r = np.linalg.qr(x0w / _column_norms(x0w))

    def orthogonalise(values: np.ndarray) -> np.ndarray:
        # ``values`` is (n,) or (frequencies, n, 4); matmul broadcasts over both.
        # Twice: one pass leaves the result orthogonal only to rounding of the
        # removed part, which can be most of the column.
        for _ in range(2):
            values = values - q0 @ (q0.T @ values)
        return values

    residual = orthogonalise(
        np.concatenate([series.abscissa * root, np.zeros(n_prior)])
    )
    sw = np.sin(series.scan_angle) * root
    cw = np.cos(series.scan_angle) * root
    elapsed = series.time - 0.5 * (series.time.min() + series.time.max())
    delta = np.zeros(frequency.size)
    chunk = max(1, _DIRECT_CHUNK // (4 * max(series.n, 1)))
    for start in range(0, frequency.size, chunk):
        f = frequency[start : start + chunk]
        phi = 2.0 * np.pi * np.outer(f, elapsed)
        bend = -2.0 * np.sin(0.5 * phi) ** 2
        twist = np.sin(phi)
        # Below a cycle over the baseline |phi| < pi, and sin(phi) - phi keeps the
        # jerk at full precision; above, subtracting phi would bury sin(phi).
        slow = f * series.baseline < 1.0
        twist[slow] = _sin_minus_identity(phi[slow])
        columns = np.stack([cw * bend, sw * bend, cw * twist, sw * twist], axis=-1)
        if n_prior:
            columns = np.pad(columns, ((0, 0), (0, n_prior), (0, 0)))
        norms = np.linalg.norm(columns, axis=1, keepdims=True)
        # A vanishing column (nu = 0) stays zero and is dropped below.
        columns = columns / np.where(norms > 0.0, norms, 1.0)
        left, singular, _right = np.linalg.svd(
            orthogonalise(columns), full_matrices=False
        )
        projected = np.einsum("fnj,n->fj", left, residual)
        kept = singular > _PROJECTED_RTOL
        delta[start : start + chunk] = np.sum(
            np.where(kept, projected * projected, 0.0), axis=1
        )
    return delta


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


def _gpu_ready() -> bool:
    """Whether cufinufft is installed and a CUDA device is present.

    Checks the package first: probing for a device imports cupy and starts the CUDA
    runtime (about 0.3 s per process, and on a shared machine a context on someone
    else's GPU), which a run that cannot use the GPU should not pay.
    """
    return has_module("cufinufft") and cuda_available()


def _resolve_backend(requested: str, uniform: bool) -> str:
    """The concrete backend: ``numpy``, ``finufft`` or ``cufinufft``.

    Only ``"auto"`` on a uniform grid and the GPU selectors probe for a CUDA device;
    an explicit CPU request never imports cupy (as for the other methods).
    """
    choice = normalize_backend(requested)
    aliases = {"direct": "numpy"}
    choice = aliases.get(choice, choice)
    if choice == "auto":
        if not uniform:
            return "numpy"
        if _gpu_ready():
            return "cufinufft"
        return "finufft" if has_module("finufft") else "numpy"
    if choice == "cpu":
        return "finufft" if uniform and has_module("finufft") else "numpy"
    if choice in ("gpu", "cufinufft"):
        if not _gpu_ready():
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
        :func:`~cuperiod.astrometry.default_astrometric_grid` with the next three
        arguments.
    minimum_frequency : float, optional
        Lowest trial frequency, cycles/day; default ``1/baseline``. Lower values,
        down to 0, are evaluated to the same precision (see Notes).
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
        scale, with ``chi^2`` the chi-square left with the orbit, ``p`` the
        single-star parameters and ``N`` the measurements plus one per prior of
        the series' ``nuisance_prior``. ``Delta chi^2`` is always in
        ``extras["delta_chi2"]``.
    backend : str, default "auto"
        ``"numpy"`` (direct sums, any grid), ``"finufft"`` (CPU NUFFT) or
        ``"cufinufft"`` (GPU NUFFT), or ``"auto"``/``"cpu"``/``"gpu"``. The NUFFT
        backends need a uniform frequency grid. Only ``"auto"`` (on a uniform grid)
        and the GPU names look for a CUDA device; a CPU request never imports cupy.
    eps : float, default 1e-9
        NUFFT relative tolerance. With the default, ``Delta chi^2`` agrees with the
        direct sums to about 5e-9 of its largest value on the grid (measured on
        simulated and DR4 data; see the module notes).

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
    Orbits longer than the baseline are not resolved. Their curvature, which a
    linear proper motion cannot absorb, gives a broad plateau of high power near one
    cycle per baseline that can peak just inside the longest period searched, and
    the peak moves when ``minimum_frequency`` does: a peak period on that plateau
    means nothing (on Gaia BH3's DR4 data, 1692 d on the default grid, 1643 d or
    1747 d with other lower limits, for a 4143-d orbit). Searching lower
    frequencies does not resolve it: as ``nu`` approaches 0 the circular orbit acts
    as acceleration and jerk terms (``tau**2`` and ``tau**3`` along both
    coordinates), and ``Delta chi^2`` levels off at the drop those four terms buy;
    at ``nu = 0`` exactly the orbit repeats the single star and ``Delta chi^2`` is
    0. An orbit with a period near one year competes with the parallax and loses
    power.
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
    n_prior = len(data.nuisance_prior)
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
    delta, conditioning = _delta_chi2(prep, single, double)
    refine = conditioning < _REFINE_RTOL
    if refine.any():
        delta[refine] = np.clip(
            _projected_delta_chi2(data, reference, frequency[refine]),
            0.0,
            prep.chi2_0,
        )
    power = _normalise(
        delta, prep.chi2_0, data.n + n_prior - n_parameters, normalization
    )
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
