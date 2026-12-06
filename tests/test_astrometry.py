"""The astrometric periodogram and fit on simulated Gaia-like along-scan data."""

from __future__ import annotations

import numpy as np
import pytest

import astrometry_fixtures as af
import cuperiod as cup
from conftest import requires_gpu
from cuperiod.astrometry import (
    AlongScanSeries,
    campbell_from_thiele_innes,
    default_astrometric_grid,
)
from cuperiod.core.errors import InsufficientDataError
from cuperiod.core.grid import GridSpec

ORBIT = {"period": 137.0, "e": 0.0, "a0": 0.8, "inc": 50.0, "omega": 40.0,
         "node": 110.0, "t_peri": 33.0}


@pytest.fixture(scope="module")
def binary() -> tuple[AlongScanSeries, dict]:
    return af.simulate(orbit=ORBIT, colour=0.02, seed=3)


@pytest.fixture(scope="module")
def single() -> tuple[AlongScanSeries, dict]:
    return af.simulate(seed=4)


# --- the statistic ------------------------------------------------------------------


def test_direct_sums_match_a_full_fit_at_every_frequency(binary) -> None:
    series, _ = binary
    grid = default_astrometric_grid(series, maximum_frequency=0.1, samples_per_peak=3)
    frequency = grid.values[::7]
    reference = af.brute_delta_chi2(series, frequency)
    explicit = GridSpec(kind="frequency", values=frequency)
    pg = cup.astrometric_periodogram(
        series, grid=explicit, backend="numpy", normalization="chi2"
    )
    assert np.allclose(pg.extras["delta_chi2"], reference, rtol=1e-9, atol=1e-9)
    assert np.allclose(pg.power, reference)


def test_nufft_matches_the_direct_sums(binary) -> None:
    series, _ = binary
    grid = default_astrometric_grid(series)
    direct = cup.astrometric_periodogram(series, grid=grid, backend="numpy")
    fast = cup.astrometric_periodogram(series, grid=grid, backend="finufft")
    assert fast.backend == "finufft"
    scale = direct.extras["delta_chi2"].max()
    assert np.max(np.abs(fast.extras["delta_chi2"] - direct.extras["delta_chi2"])) < (
        1e-6 * scale
    )


@requires_gpu
def test_gpu_matches_the_direct_sums(binary) -> None:
    series, _ = binary
    grid = default_astrometric_grid(series)
    direct = cup.astrometric_periodogram(series, grid=grid, backend="numpy")
    gpu = cup.astrometric_periodogram(series, grid=grid, backend="gpu")
    assert gpu.backend == "cufinufft"
    scale = direct.extras["delta_chi2"].max()
    assert np.max(np.abs(gpu.extras["delta_chi2"] - direct.extras["delta_chi2"])) < (
        1e-6 * scale
    )


def test_normalisations(binary) -> None:
    series, _ = binary
    grid = default_astrometric_grid(series, maximum_frequency=0.05)
    standard = cup.astrometric_periodogram(series, grid=grid, backend="numpy")
    chi2 = cup.astrometric_periodogram(
        series, grid=grid, backend="numpy", normalization="chi2"
    )
    f_stat = cup.astrometric_periodogram(
        series, grid=grid, backend="numpy", normalization="f"
    )
    chi2_0 = standard.meta["chi2_base"]
    delta = standard.extras["delta_chi2"]
    assert np.all((standard.power >= 0.0) & (standard.power <= 1.0))
    assert np.allclose(standard.power, delta / chi2_0)
    assert np.allclose(chi2.power, delta)
    dof = series.n - (5 + 1 + 4)
    assert np.allclose(f_stat.power, (delta / 4.0) / ((chi2_0 - delta) / dof))
    with pytest.raises(ValueError, match="normalization"):
        cup.astrometric_periodogram(series, grid=grid, normalization="log")


def test_the_power_does_not_depend_on_the_error_scale(binary) -> None:
    series, _ = binary
    scaled = AlongScanSeries(
        series.time, series.abscissa, 3.0 * series.error, series.scan_angle,
        series.parallax_factor, nuisance=series.nuisance,
        reference_epoch=series.reference_epoch,
    )
    grid = default_astrometric_grid(series, maximum_frequency=0.05)
    a = cup.astrometric_periodogram(series, grid=grid, backend="numpy")
    b = cup.astrometric_periodogram(scaled, grid=grid, backend="numpy")
    assert np.allclose(a.power, b.power)
    assert np.allclose(a.extras["delta_chi2"], 9.0 * b.extras["delta_chi2"])


# --- finding and fitting orbits ------------------------------------------------


def test_a_circular_orbit_is_found_and_fitted(binary) -> None:
    series, truth = binary
    pg = cup.astrometric_periodogram(series)
    assert pg.method == "ASTROMETRIC"
    assert pg.frequency.min() == pytest.approx(1.0 / series.baseline, rel=1e-6)
    assert pg.frequency.max() == pytest.approx(1.0, rel=1e-3)
    best = pg.best_periods(1)[0]
    assert best.period == pytest.approx(truth["period"], rel=0.01)
    assert best.power > 0.9
    fit = cup.fit_astrometry(series, best.frequency)
    assert fit.period == pytest.approx(best.period)
    tolerance = 4 * fit.semimajor_axis_error
    assert fit.semimajor_axis == pytest.approx(truth["a0"], abs=tolerance)
    assert fit.inclination == pytest.approx(truth["inc"], abs=3.0)
    assert fit.significance > 20
    p, e = fit.parameters, fit.errors
    for name in ("parallax", "pmra", "pmdec", "colour"):
        assert abs(p[name] - truth[name]) < 5 * e[name], name
    assert fit.unit_weight_error == pytest.approx(1.0, abs=0.2)
    assert fit.names[-4:] == ("A", "B", "F", "G")


def test_an_eccentric_orbit_is_found() -> None:
    orbit = {**ORBIT, "period": 61.3, "e": 0.5, "a0": 0.5}
    series, truth = af.simulate(orbit=orbit, seed=8)
    pg = cup.astrometric_periodogram(series)
    assert pg.best_period() == pytest.approx(truth["period"], rel=0.01)


def test_no_orbit_gives_no_strong_peak_and_the_single_star_solution(single) -> None:
    series, truth = single
    pg = cup.astrometric_periodogram(series)
    assert pg.power.max() < 0.25
    fit = cup.fit_astrometry(series)
    assert fit.frequency is None and fit.semimajor_axis is None
    assert fit.significance is None and fit.period is None
    assert fit.names == ("ra_offset", "dec_offset", "parallax", "pmra", "pmdec")
    for name, value in fit.parameters.items():
        assert abs(value - truth[name]) < 5 * fit.errors[name], name
    assert fit.dof == series.n - 5
    assert fit.unit_weight_error == pytest.approx(1.0, abs=0.15)
    assert fit.residuals.shape == (series.n,)


def test_reference_epoch_moves_the_offsets(single) -> None:
    series, truth = single
    fit_ref = cup.fit_astrometry(series)  # the series' own epoch (1000)
    later = cup.fit_astrometry(series, reference_epoch=1365.25)
    # One year later the position has moved by one year of proper motion.
    assert later.parameters["ra_offset"] - fit_ref.parameters["ra_offset"] == (
        pytest.approx(fit_ref.parameters["pmra"], rel=1e-9)
    )
    assert later.parameters["parallax"] == pytest.approx(fit_ref.parameters["parallax"])


@pytest.mark.parametrize("seed", range(6))
def test_campbell_elements_round_trip(seed: int) -> None:
    rng = np.random.default_rng(seed)
    a0, inc = rng.uniform(0.1, 5.0), rng.uniform(1.0, 179.0)
    A, B, F, G = af.thiele_innes(a0, inc, rng.uniform(0, 360), rng.uniform(0, 360))
    assert campbell_from_thiele_innes(A, B, F, G) == pytest.approx((a0, inc))
    # A shifted phase origin rotates (A, F) and (B, G) together: same elements.
    phi = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(phi), np.sin(phi)
    rotated = (A * c - F * s, B * c - G * s, A * s + F * c, B * s + G * c)
    assert campbell_from_thiele_innes(*rotated) == pytest.approx((a0, inc))
    assert campbell_from_thiele_innes(0.0, 0.0, 0.0, 0.0)[0] == 0.0


# --- grids, backends, inputs ----------------------------------------------------


def test_period_grids_and_backend_rules(binary) -> None:
    series, truth = binary
    periods = GridSpec(kind="period", values=np.linspace(100.0, 180.0, 400))
    pg = cup.astrometric_periodogram(series, grid=periods)
    assert pg.backend == "numpy"  # not uniform in frequency
    assert pg.best_period() == pytest.approx(truth["period"], rel=0.01)
    with pytest.raises(ValueError, match="uniform"):
        cup.astrometric_periodogram(series, grid=periods, backend="finufft")
    assert cup.astrometric_periodogram(
        series, maximum_frequency=0.05, backend="cpu"
    ).backend == "finufft"
    with pytest.raises(ValueError, match="backend"):
        cup.astrometric_periodogram(series, backend="torch")


def test_degenerate_and_short_inputs() -> None:
    series, _ = af.simulate(seed=1)
    few = AlongScanSeries(
        series.time[:9], series.abscissa[:9], series.error[:9],
        series.scan_angle[:9], series.parallax_factor[:9],
    )
    with pytest.raises(InsufficientDataError, match="measurements"):
        cup.astrometric_periodogram(few, maximum_frequency=0.5)
    one_angle = AlongScanSeries(
        series.time, series.abscissa, series.error,
        np.full(series.n, 0.3), series.parallax_factor,
    )
    with pytest.raises(InsufficientDataError, match="degenerate"):
        cup.astrometric_periodogram(one_angle, maximum_frequency=0.5)
    with pytest.raises(ValueError, match="frequency"):
        cup.fit_astrometry(series, frequency=-1.0)


def test_series_container() -> None:
    t = np.arange(5.0)
    s = AlongScanSeries.from_arrays(
        t, [1, 2, np.nan, 4, 5], [0.1, 0.1, 0.1, 0.0, 0.1], [0, 90, 180, 270, 45],
        [0.1] * 5, nuisance={"colour": [1, 2, 3, 4, 5]}, meta={"id": 7},
    )
    assert np.allclose(s.scan_angle, np.radians([0, 90, 180, 270, 45]))
    assert s.n == 5 and s.baseline == 4.0
    kept = s.finite()
    assert kept.n == 3 and np.array_equal(kept.nuisance["colour"], [1.0, 2.0, 5.0])
    assert kept.resolved_reference_epoch() == pytest.approx(np.mean([0.0, 1.0, 4.0]))
    with pytest.raises(ValueError, match="length mismatch"):
        AlongScanSeries(t, t[:4], t, t, t)
    with pytest.raises(ValueError, match="nuisance"):
        AlongScanSeries(t, t, t, t, t, nuisance={"x": t[:3]})
    with pytest.raises(ValueError, match="finite"):
        AlongScanSeries(t, t, t, t, t, reference_epoch=float("nan"))
    radians = AlongScanSeries.from_arrays(t, t, t + 1, [0.5] * 5, t, degrees=False)
    assert np.allclose(radians.scan_angle, 0.5)
