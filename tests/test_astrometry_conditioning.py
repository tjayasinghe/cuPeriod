"""The astrometric periodogram and fit where the orbit nearly repeats the single star.

Near ``nu = 0`` the orbit columns tend to the offsets and proper motion, and next to
one cycle per year the parallax takes up an orbit direction. The trigonometric sums
then carry the orbit's contribution as a small difference of large numbers; these
tests hold the results to full least-squares fits there.
"""

from __future__ import annotations

import numpy as np
import pytest

import astrometry_fixtures as af
import cuperiod as cup
from cuperiod.astrometry import AlongScanSeries, default_astrometric_grid
from cuperiod.core.grid import GridSpec

ORBIT = {"period": 137.0, "e": 0.0, "a0": 0.8, "inc": 50.0, "omega": 40.0,
         "node": 110.0, "t_peri": 33.0}

#: An orbit much longer than the data (about three baselines), as for Gaia BH3.
LONG_ORBIT = {**ORBIT, "period": 6000.0, "e": 0.3, "a0": 5.0}


@pytest.fixture(scope="module")
def long_orbit() -> AlongScanSeries:
    return af.simulate(orbit=LONG_ORBIT, seed=11)[0]


@pytest.fixture(scope="module")
def binary() -> AlongScanSeries:
    return af.simulate(orbit=ORBIT, colour=0.02, seed=3)[0]


def _delta_chi2(series: AlongScanSeries, values, backend: str) -> np.ndarray:
    grid = GridSpec(kind="frequency", values=np.asarray(values, dtype=np.float64))
    pg = cup.astrometric_periodogram(
        series, grid=grid, backend=backend, normalization="chi2"
    )
    assert pg.backend == backend
    return np.asarray(pg.extras["delta_chi2"])


def _acceleration_delta_chi2(series: AlongScanSeries) -> float:
    """The drop in chi-square that acceleration and jerk terms buy (9 parameters)."""
    data = series.finite()
    base, _ = data.base_design(data.resolved_reference_epoch())
    tau = (data.time - data.time.mean()) / 365.25
    s, c = np.sin(data.scan_angle), np.cos(data.scan_angle)
    extra = np.stack([c * tau**2, s * tau**2, c * tau**3, s * tau**3], axis=1)
    root = 1.0 / data.error

    def chi2(design: np.ndarray) -> float:
        coef, *_ = np.linalg.lstsq(
            design * root[:, None], data.abscissa * root, rcond=None
        )
        return float(np.sum(((data.abscissa - design @ coef) * root) ** 2))

    return chi2(base) - chi2(np.concatenate([base, extra], axis=1))


def _orthogonal_delta_chi2(series: AlongScanSeries, values) -> np.ndarray:
    """``Delta chi^2`` with the orbit columns orthogonalised against the single star.

    Projects the whitened abscissae on an orthonormal basis of what the orbit adds, so
    a nearly degenerate orbit direction costs no precision. ``brute_delta_chi2`` takes
    a difference of two chi-squares instead, good to about 1e-9.
    """
    data = series.finite()
    base, _ = data.base_design(data.resolved_reference_epoch())
    root = 1.0 / data.error
    whitened = base * root[:, None]
    q0, _r = np.linalg.qr(whitened / np.linalg.norm(whitened, axis=0))

    def orthogonalise(values: np.ndarray) -> np.ndarray:
        for _ in range(2):  # twice: once leaves the rounding of the removed part
            values = values - q0 @ (q0.T @ values)
        return values

    y = orthogonalise(data.abscissa * root)
    s, c = np.sin(data.scan_angle), np.cos(data.scan_angle)
    out = []
    for nu in np.asarray(values, dtype=np.float64):
        phase = 2.0 * np.pi * nu * (data.time - data.time.mean())
        cos, sin = np.cos(phase), np.sin(phase)
        orbit = np.stack([c * cos, s * cos, c * sin, s * sin], axis=1) * root[:, None]
        q1, _r = np.linalg.qr(orthogonalise(orbit / np.linalg.norm(orbit, axis=0)))
        projected = q1.T @ y
        out.append(float(projected @ projected))
    return np.array(out)


# --- the periodogram below one cycle over the baseline ------------------------------


def test_low_frequencies_match_a_full_fit(long_orbit) -> None:
    # A fixed eigenvalue cut used to drop the curvature the orbit adds there:
    # Delta chi^2 came out 0 up to 0.005 cycles per baseline and 3-9% low up to
    # 0.03 (6008 at 0.007, 6376 at 0.01), where a full fit gives 6565.
    series = long_orbit
    cycles = np.array([1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3, 0.7, 1.0, 2.0])
    frequency = cycles / series.baseline
    reference = af.brute_delta_chi2(series, frequency)
    assert np.allclose(_delta_chi2(series, frequency, "numpy"), reference, rtol=1e-7)


def test_low_frequencies_through_the_nufft(long_orbit) -> None:
    series = long_orbit
    frequency = np.arange(1, 201) * 0.01 / series.baseline  # 0.01 to 2 cycles
    reference = af.brute_delta_chi2(series, frequency)
    fast = _delta_chi2(series, frequency, "finufft")
    assert np.allclose(fast, reference, rtol=1e-6)
    assert np.allclose(_delta_chi2(series, frequency, "numpy"), reference, rtol=1e-7)


def test_the_power_tends_to_the_acceleration_model_as_the_frequency_goes_to_zero(
    long_orbit,
) -> None:
    # A circular orbit far longer than the data acts as acceleration and jerk along
    # both coordinates; at nu = 0 exactly it repeats the single star.
    series = long_orbit
    delta = _delta_chi2(series, [0.0, 1e-5 / series.baseline], "numpy")
    assert delta[0] == 0.0
    assert delta[1] == pytest.approx(_acceleration_delta_chi2(series), rel=1e-7)
    assert delta[1] > 1000.0  # a strong, genuine signal


def test_a_fast_moving_star_keeps_full_precision_below_a_cycle_per_baseline() -> None:
    # A star moving an arcsecond a year: abscissae of thousands of mas against errors
    # of 0.1 mas. The single-star residual used to keep a component along the
    # single-star columns at the rounding of the abscissae, which the Schur sum
    # amplifies where the orbit nearly repeats the single star: Delta chi^2 was off
    # by up to 1.8e-9 at 0.5-1 cycles per baseline, just above the frequencies that
    # are re-evaluated by orthogonalisation (now about 1e-11).
    series = af.simulate(pmra=1000.0, pmdec=-600.0, offsets=(300.0, -200.0), seed=11)[0]
    frequency = np.array([0.55, 0.6, 0.7, 0.9, 1.2, 2.0]) / series.baseline
    reference = _orthogonal_delta_chi2(series, frequency)
    delta = _delta_chi2(series, frequency, "numpy")
    assert np.allclose(delta, reference, rtol=2e-10, atol=0.0)


# --- next to one cycle per year -------------------------------------------------


def test_one_cycle_per_year_matches_a_full_fit(binary) -> None:
    # The simulated parallax factor is a pure sinusoid at one cycle per year, so
    # one orbit direction is degenerate there exactly and nearly so next to it:
    # the old cut dropped it up to 1e-5 resolution elements away (245 vs 424).
    series = binary
    step = 1e-7 / series.baseline
    frequency = 1.0 / 365.25 + step * np.arange(1, 101)  # 1e-7 to 1e-5 elements
    reference = af.brute_delta_chi2(series, frequency)
    assert np.allclose(_delta_chi2(series, frequency, "numpy"), reference, rtol=1e-6)
    assert np.allclose(_delta_chi2(series, frequency, "finufft"), reference, rtol=1e-6)


def test_nufft_errors_stay_small_next_to_one_year(binary) -> None:
    # The NUFFT's rounding is amplified where the parallax nearly takes up an orbit
    # direction; those frequencies are re-evaluated, which keeps the whole default
    # grid within 5e-10 of the peak (it was 4.6e-9, at the grid point nearest 1/yr).
    series = binary
    grid = default_astrometric_grid(series)
    direct = cup.astrometric_periodogram(series, grid=grid, backend="numpy")
    fast = cup.astrometric_periodogram(series, grid=grid, backend="finufft")
    delta, fast_delta = direct.extras["delta_chi2"], fast.extras["delta_chi2"]
    assert np.max(np.abs(fast_delta - delta)) < 2e-9 * delta.max()


# --- the fit at trial periods far beyond the baseline ---------------------------


@pytest.mark.parametrize("cycles", [1e-2, 1e-3, 3e-4, 1e-4])
def test_fit_covariance_far_beyond_the_baseline(binary, cycles: float) -> None:
    # Inverting the normal matrix squared a condition number of 1e9-1e13 here: at
    # 1e-4 cycles per baseline two variances came out negative and the
    # significance 167 instead of 15.6, with no error raised.
    series = binary
    frequency = cycles / series.baseline
    fit = cup.fit_astrometry(series, frequency)
    data = series.finite()
    design, _ = data.base_design(fit.reference_epoch)
    phase = 2.0 * np.pi * frequency * (data.time - fit.reference_epoch)
    s, c = np.sin(data.scan_angle), np.cos(data.scan_angle)
    orbit = [c * np.cos(phase), s * np.cos(phase), c * np.sin(phase), s * np.sin(phase)]
    whitened = np.column_stack([design, *orbit]) / data.error[:, None]
    norms = np.linalg.norm(whitened, axis=0)
    _q, r = np.linalg.qr(whitened / norms)
    inverse = np.linalg.inv(r) / norms[:, None]
    reference = inverse @ inverse.T
    variance = np.diag(fit.covariance)
    assert np.all(variance > 0.0)
    assert np.allclose(variance, np.diag(reference), rtol=1e-5)
    # The orbit then acts as an acceleration: a0 grows without bound but its
    # significance tends to a limit.
    limit = cup.fit_astrometry(series, 1e-2 / series.baseline).significance
    assert fit.significance == pytest.approx(limit, rel=1e-4)


def test_fit_at_an_ordinary_frequency_is_unchanged(binary) -> None:
    # The SVD solution equals the normal-equation one where both are well posed.
    series = binary
    fit = cup.fit_astrometry(series, 1.0 / 137.0)
    data = series.finite()
    design, _ = data.base_design(fit.reference_epoch)
    phase = 2.0 * np.pi / 137.0 * (data.time - fit.reference_epoch)
    s, c = np.sin(data.scan_angle), np.cos(data.scan_angle)
    orbit = [c * np.cos(phase), s * np.cos(phase), c * np.sin(phase), s * np.sin(phase)]
    whitened = np.column_stack([design, *orbit]) / data.error[:, None]
    normal = whitened.T @ whitened
    values = np.linalg.solve(normal, whitened.T @ (data.abscissa / data.error))
    assert np.allclose(fit.values, values, rtol=1e-10, atol=1e-12)
    assert np.allclose(fit.covariance, np.linalg.inv(normal), rtol=1e-9, atol=0.0)
    expected = data.abscissa - np.column_stack([design, *orbit]) @ values
    assert np.allclose(fit.residuals, expected, rtol=0.0, atol=1e-10)
    assert fit.chi2 == pytest.approx(
        float(np.sum((expected / data.error) ** 2)), rel=1e-12
    )
