"""The astrometric periodogram and fit on simulated Gaia-like along-scan data."""

from __future__ import annotations

import dataclasses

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


@pytest.mark.parametrize("name", ["ra_offset", "parallax", "pmdec", "A", "G"])
def test_nuisance_names_cannot_shadow_fitted_parameters(name: str) -> None:
    # A nuisance term named like a fitted parameter replaced it in the fit's
    # name-keyed results: ``parameters["parallax"]`` returned the nuisance
    # coefficient, and a nuisance "A" was lost behind the orbit's A.
    series, _ = af.simulate(seed=2)
    column = np.ones(series.n)
    with pytest.raises(ValueError, match="taken by a fitted parameter"):
        AlongScanSeries(
            series.time, series.abscissa, series.error, series.scan_angle,
            series.parallax_factor, nuisance={name: column},
        )
    with pytest.raises(ValueError, match="taken by a fitted parameter"):
        AlongScanSeries.from_arrays(
            series.time, series.abscissa, series.error, series.scan_angle,
            series.parallax_factor, degrees=False, nuisance={name: column},
        )


def test_nuisance_names_must_stay_distinct_as_strings() -> None:
    t = np.arange(12.0)
    with pytest.raises(ValueError, match="two nuisance columns are named '1'"):
        AlongScanSeries(t, t, t + 1, t, t, nuisance={1: t, "1": t})
    # Other names, including case variants of the reserved ones, are fine.
    kept = AlongScanSeries(t, t, t + 1, t, t, nuisance={"a": t, "Parallax": t})
    assert list(kept.nuisance) == ["a", "Parallax"]


@pytest.mark.parametrize("epoch", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("frequency", [None, 1.0 / 300.0])
def test_fit_rejects_a_non_finite_reference_epoch(
    single, epoch: float, frequency: float | None
) -> None:
    # It used to fail inside lstsq ("SVD did not converge").
    series, _ = single
    with pytest.raises(ValueError, match="reference_epoch must be finite"):
        cup.fit_astrometry(series, frequency, reference_epoch=epoch)


def test_cpu_requests_never_probe_for_a_gpu(binary, monkeypatch) -> None:
    # Probing imports cupy and starts the CUDA runtime (about 0.3 s per process,
    # plus a context on a possibly shared GPU), which a CPU request must not pay.
    import cuperiod.astrometry.periodogram as module

    def boom() -> bool:
        raise AssertionError("a CPU request must not probe for a CUDA device")

    monkeypatch.setattr(module, "cuda_available", boom)
    series, _ = binary
    grid = default_astrometric_grid(series, maximum_frequency=0.02)
    for backend, resolved in (
        ("numpy", "numpy"), ("direct", "numpy"), ("finufft", "finufft"),
        ("cpu", "finufft"),
    ):
        pg = cup.astrometric_periodogram(series, grid=grid, backend=backend)
        assert pg.backend == resolved
    periods = GridSpec(kind="period", values=np.linspace(100.0, 180.0, 50))
    assert cup.astrometric_periodogram(series, grid=periods).backend == "numpy"
    # "auto" on a uniform grid looks for cufinufft before it looks for a device.
    monkeypatch.setattr(module, "has_module", lambda name: name == "finufft")
    assert cup.astrometric_periodogram(series, grid=grid).backend == "finufft"


# --- priors on nuisance coefficients ------------------------------------------------


def _with_prior(series: AlongScanSeries, sigma: float) -> AlongScanSeries:
    return dataclasses.replace(series, nuisance_prior={"colour": sigma})


def test_a_nuisance_prior_is_one_pseudo_observation(binary) -> None:
    series, _ = binary
    held = _with_prior(series, 0.004)
    for frequency in (None, 1.0 / 137.0):
        fit = cup.fit_astrometry(held, frequency)
        # The same solution from the augmented system, solved directly.
        base, names = held.base_design(held.resolved_reference_epoch())
        if frequency is not None:
            phase = 2.0 * np.pi * frequency * (held.time - held.reference_epoch)
            s, c = np.sin(held.scan_angle), np.cos(held.scan_angle)
            orbit = [c * np.cos(phase), s * np.cos(phase), c * np.sin(phase),
                     s * np.sin(phase)]
            base = np.column_stack([base, *orbit])
        row = np.zeros(base.shape[1])
        row[names.index("colour")] = 1.0 / 0.004
        design = np.vstack([base / held.error[:, None], row])
        target = np.append(held.abscissa / held.error, 0.0)
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        assert np.allclose(fit.values, coef, rtol=1e-9, atol=1e-12)
        assert np.allclose(
            fit.covariance, np.linalg.inv(design.T @ design), rtol=1e-7, atol=1e-15
        )
        assert fit.chi2 == pytest.approx(float(np.sum((target - design @ coef) ** 2)))
        assert fit.n_prior == 1 and fit.n_obs == held.n
        assert fit.dof == held.n + 1 - len(fit.names)
        assert fit.residuals.shape == (held.n,)
    # The prior pulls the colour coefficient (truth 0.02) towards 0...
    orbit_frequency = 1.0 / 137.0
    free = cup.fit_astrometry(series, orbit_frequency)
    pulled = cup.fit_astrometry(held, orbit_frequency).parameters["colour"]
    assert free.parameters["colour"] == pytest.approx(
        0.02, abs=3 * free.errors["colour"]
    )
    assert 0.0 < pulled < free.parameters["colour"]
    # ...not at all when broad, and all the way when narrow: the fit then matches a
    # series without the colour column.
    broad = cup.fit_astrometry(_with_prior(series, 1e6))
    assert np.allclose(broad.values, cup.fit_astrometry(series).values, rtol=1e-9)
    narrow = cup.fit_astrometry(_with_prior(series, 1e-9))
    bare = cup.fit_astrometry(dataclasses.replace(series, nuisance={}))
    assert abs(narrow.parameters["colour"]) < 1e-6
    for name in bare.names:
        assert narrow.parameters[name] == pytest.approx(
            bare.parameters[name], abs=1e-6 * bare.errors[name]
        )


def test_the_periodogram_takes_the_prior_into_its_single_star_model(binary) -> None:
    series, _ = binary
    held = _with_prior(series, 0.004)
    # Ordinary frequencies (Schur sums) and below a cycle over the baseline
    # (orthogonalised), against full fits with the prior's row.
    cycles = np.array([1e-3, 0.1, 0.5, 1.0, 3.0, 40.0, 300.0])
    frequency = cycles / held.baseline
    reference = af.brute_delta_chi2(held, frequency)
    explicit = GridSpec(kind="frequency", values=frequency)
    pg = cup.astrometric_periodogram(
        held, grid=explicit, backend="numpy", normalization="chi2"
    )
    assert np.allclose(pg.extras["delta_chi2"], reference, rtol=1e-8, atol=1e-8)
    # The prior changes the single-star chi-square, and so the statistic.
    free = af.brute_delta_chi2(series, frequency)
    assert not np.allclose(free, reference, rtol=1e-6)
    # The NUFFT path agrees with the direct sums.
    grid = default_astrometric_grid(held, maximum_frequency=0.1)
    direct = cup.astrometric_periodogram(held, grid=grid, backend="numpy")
    fast = cup.astrometric_periodogram(held, grid=grid, backend="finufft")
    scale = direct.extras["delta_chi2"].max()
    assert np.max(
        np.abs(fast.extras["delta_chi2"] - direct.extras["delta_chi2"])
    ) < 1e-6 * scale
    # The F statistic counts the prior as an observation.
    f = cup.astrometric_periodogram(held, grid=explicit, normalization="f")
    chi2_0 = pg.meta["chi2_base"]
    dof = held.n + 1 - (5 + 1 + 4)
    expected = (reference / 4.0) / ((chi2_0 - reference) / dof)
    assert np.allclose(f.power, expected, rtol=1e-7)


def test_nuisance_priors_are_checked_and_kept() -> None:
    t = np.arange(12.0)
    kwargs = {"nuisance": {"colour": t}}
    series = AlongScanSeries(t, t, t + 1, t, t, nuisance_prior={"colour": 2}, **kwargs)
    assert series.nuisance_prior == {"colour": 2.0}
    assert np.array_equal(series.prior_rows(), [[0, 0, 0, 0, 0, 0.5]])
    assert AlongScanSeries(t, t, t + 1, t, t, **kwargs).prior_rows().shape == (0, 6)
    with pytest.raises(ValueError, match="'speed', which is not a nuisance column"):
        AlongScanSeries(t, t, t + 1, t, t, nuisance_prior={"speed": 1.0}, **kwargs)
    for bad in (0.0, -1.0, float("nan"), float("inf"), True, "1", None):
        with pytest.raises(ValueError, match="positive standard deviation"):
            AlongScanSeries(t, t, t + 1, t, t, nuisance_prior={"colour": bad}, **kwargs)
    built = AlongScanSeries.from_arrays(
        t, t, t + 1, t, t, nuisance=kwargs["nuisance"], nuisance_prior={"colour": 3}
    )
    assert built.nuisance_prior == {"colour": 3.0}
    gappy = dataclasses.replace(
        built, abscissa=np.where(t == 3.0, np.nan, t)
    ).finite()
    assert gappy.n == 11 and gappy.nuisance_prior == {"colour": 3.0}


def test_fit_astrometry_guards() -> None:
    series, _ = af.simulate(seed=1)
    five = AlongScanSeries(
        series.time[:5], series.abscissa[:5], series.error[:5],
        series.scan_angle[:5], series.parallax_factor[:5],
    )
    with pytest.raises(InsufficientDataError, match="5 measurements cannot constrain"):
        cup.fit_astrometry(five)
    nine = AlongScanSeries(
        series.time[:9], series.abscissa[:9], series.error[:9],
        series.scan_angle[:9], series.parallax_factor[:9],
    )
    assert cup.fit_astrometry(nine).n_obs == 9
    with pytest.raises(InsufficientDataError, match="cannot constrain 9 parameters"):
        cup.fit_astrometry(nine, 1.0 / 300.0)
    one_angle = AlongScanSeries(
        series.time, series.abscissa, series.error,
        np.full(series.n, 0.3), series.parallax_factor,
    )
    with pytest.raises(InsufficientDataError, match="degenerate"):
        cup.fit_astrometry(one_angle)


@pytest.mark.parametrize("sigma", [1e-20, 1e-150])
def test_a_narrow_prior_tends_to_leaving_the_column_out(binary, sigma: float) -> None:
    # The prior's row of 1/sigma used to set the rank test's scale in the
    # periodogram's single-star solve: from sigma ~ 1e-16 a well-posed model was
    # reported degenerate.
    series, _ = binary
    held = _with_prior(series, sigma)
    bare = dataclasses.replace(series, nuisance={})
    grid = GridSpec(
        kind="frequency",
        values=np.array([1e-3, 0.5, 1.0, 40.0, 300.0]) / series.baseline,
    )
    pg = cup.astrometric_periodogram(held, grid=grid, normalization="chi2")
    reference = cup.astrometric_periodogram(bare, grid=grid, normalization="chi2")
    assert np.allclose(
        pg.extras["delta_chi2"], reference.extras["delta_chi2"], rtol=1e-10
    )
    fit, bare_fit = cup.fit_astrometry(held), cup.fit_astrometry(bare)
    assert abs(fit.parameters["colour"]) < 1e-12
    for name in bare_fit.names:
        assert fit.parameters[name] == pytest.approx(
            bare_fit.parameters[name], abs=1e-9 * bare_fit.errors[name]
        )
    with pytest.raises(ValueError, match="too narrow"):
        _with_prior(series, 1e-200)
