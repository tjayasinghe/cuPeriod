"""A survey reader's search ceiling (meta) in the period-change automatic grids.

``pdot_search`` without ``period=`` seeds on a constant-period run over the
method's default grid, and ``sliding_periodogram`` without ``period=``/``grid=``
takes its shared axis from that grid. Both must build it as
:func:`cuperiod.periodogram` does: on a real Gaia G-band light curve, GLS's own
``nyquist_factor * N / (2 * baseline)`` ceiling is ~0.05-0.15 c/d (0.42 c/d on
the denser synthetic G-only fixture here), so a 0.587-d RR Lyrae was never on
the grid and the search centred on an alias instead.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

import cuperiod as cup
import gaia_fixtures as gf
from cuperiod.api import SURVEY_MAXIMUM_FREQUENCY_KEY
from cuperiod.surveys.gaia import GAIA_MAXIMUM_FREQUENCY

SLIDING = importlib.import_module("cuperiod.pdot.sliding")

#: The synthetic Gaia source: a 0.5873-d sinusoid on the scanning-law sampling.
GAIA_PERIOD = 0.5873
#: The sparse plain light curve's period, far above GLS's own ceiling (< 1 c/d).
PLAIN_PERIOD = 0.41


@pytest.fixture(scope="module")
def gaia_columns() -> dict[str, np.ndarray]:
    return gf.source_columns(42, period=GAIA_PERIOD, n_visits=80)


@pytest.fixture(scope="module")
def gaia_g(gaia_columns: dict[str, np.ndarray]) -> cup.LightCurve:
    lc = cup.read_gaia_epoch_photometry(gf.gaia_table([gaia_columns]), bands="G")
    assert isinstance(lc, cup.LightCurve)
    return lc


@pytest.fixture(scope="module")
def gaia_all(gaia_columns: dict[str, np.ndarray]) -> cup.MultiBandLightCurve:
    lc = cup.read_gaia_epoch_photometry(gf.gaia_table([gaia_columns]))
    assert isinstance(lc, cup.MultiBandLightCurve)
    return lc


def sparse_curve(meta: dict | None = None) -> cup.LightCurve:
    """Gaia-like pairs over 1500 d: GLS's own grid stops below 1 c/d."""
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0.0, 1500.0, 120))
    t = np.concatenate([t, t + 0.074])
    y = 0.2 * np.sin(2 * np.pi * t / PLAIN_PERIOD) + rng.normal(0.0, 0.01, t.size)
    return cup.LightCurve.from_arrays(t, y, np.full(t.size, 0.01), meta=meta)


def own_ceiling(lc: cup.LightCurve, method: str = "GLS") -> float:
    """The method's own automatic ceiling for ``lc`` (no survey key applied)."""
    m = cup.get_method(method)
    return float(m.default_grid(lc.finite(), m.coerce_settings(None)).frequency.max())


# --- Gaia light curves from the reader ---------------------------------------------


@pytest.mark.parametrize("which", ["gaia_g", "gaia_all"])
def test_pdot_search_seeds_on_the_gaia_period(
    which: str, request: pytest.FixtureRequest
) -> None:
    lc = request.getfixturevalue(which)
    assert lc.meta[SURVEY_MAXIMUM_FREQUENCY_KEY] == GAIA_MAXIMUM_FREQUENCY
    res = cup.pdot_search(lc, method="GLS", backend="cpu")
    assert res.meta["pdot_search"]["seeded"] is True
    assert res.meta["pdot_search"]["f_center"] == pytest.approx(
        1.0 / GAIA_PERIOD, rel=1e-4
    )
    assert res.best.period == pytest.approx(GAIA_PERIOD, rel=1e-4)
    assert res.frequency.min() < 1.0 / GAIA_PERIOD < res.frequency.max()


@pytest.mark.parametrize("which", ["gaia_g", "gaia_all"])
def test_sliding_axis_reaches_the_gaia_ceiling(
    which: str, request: pytest.FixtureRequest
) -> None:
    lc = request.getfixturevalue(which)
    res = cup.sliding_periodogram(lc, method="GLS", backend="cpu")
    step = float(res.frequency[1] - res.frequency[0])
    # The shared axis runs one window-resolution step at most past the ceiling.
    assert GAIA_MAXIMUM_FREQUENCY <= res.frequency.max() < GAIA_MAXIMUM_FREQUENCY + step
    assert res.frequency.min() < 1.0 / GAIA_PERIOD


def test_batch_pdot_blind_search_finds_the_gaia_period(
    gaia_g: cup.LightCurve,
) -> None:
    # detrend_width rebuilds the values on a copy: it must keep the reader's meta.
    for detrend_width in (None, 100.0):
        summary = cup.batch_pdot(
            [("gaia42", gaia_g)],
            backend="cpu",
            workers=1,
            profile=False,
            ltte=False,
            detrend_width=detrend_width,
        )
        assert summary.errors == []
        (row,) = summary.rows
        assert row["search_period"] == pytest.approx(GAIA_PERIOD, rel=1e-4)


def test_period_profile_reference_period_from_the_gaia_grid(
    gaia_g: cup.LightCurve,
) -> None:
    profile = cup.period_profile(gaia_g, backend="cpu")
    assert profile.reference_period == pytest.approx(GAIA_PERIOD, rel=1e-4)


# --- explicit settings still win ------------------------------------------------


def test_explicit_maximum_frequency_wins(gaia_g: cup.LightCurve) -> None:
    capped = cup.GLSSettings(maximum_frequency=1.0)
    res = cup.sliding_periodogram(
        gaia_g, method="GLS", backend="cpu", method_settings=capped
    )
    step = float(res.frequency[1] - res.frequency[0])
    assert 1.0 <= res.frequency.max() < 1.0 + step
    seed = cup.pdot_search(
        gaia_g, method="GLS", backend="cpu", method_settings=capped
    ).meta["pdot_search"]["f_center"]
    assert seed <= 1.0


def test_explicit_nyquist_factor_keeps_the_method_rule(
    gaia_g: cup.LightCurve,
) -> None:
    settings = cup.GLSSettings(nyquist_factor=5)
    m = cup.get_method("GLS")
    own = float(m.default_grid(gaia_g.finite(), settings).frequency.max())
    assert own < 1.0  # the sparse-cadence trap the survey key exists for
    res = cup.sliding_periodogram(
        gaia_g, method="GLS", backend="cpu", method_settings=settings
    )
    step = float(res.frequency[1] - res.frequency[0])
    assert own <= res.frequency.max() < own + step
    seed = cup.pdot_search(
        gaia_g, method="GLS", backend="cpu", method_settings=settings
    ).meta["pdot_search"]["f_center"]
    assert seed <= own


def test_explicit_grid_and_period_win(gaia_g: cup.LightCurve) -> None:
    values = np.linspace(0.05, 3.0, 4000)
    grid = cup.GridSpec(kind="frequency", values=values, uniform=True)
    res = cup.sliding_periodogram(gaia_g, method="GLS", backend="cpu", grid=grid)
    assert np.array_equal(res.frequency, values)
    near = cup.pdot_search(gaia_g, method="GLS", backend="cpu", period=0.37)
    assert near.meta["pdot_search"]["f_center"] == 1.0 / 0.37


# --- plain light curves: the key, or no key ------------------------------------------


@pytest.mark.parametrize(
    "meta", [{SURVEY_MAXIMUM_FREQUENCY_KEY: 10.0}, None], ids=["key", "no-key"]
)
def test_seed_is_the_periodogram_peak(meta: dict | None) -> None:
    # The seeding run is exactly the constant-period periodogram, ceiling and all.
    lc = sparse_curve(meta)
    pg = cup.periodogram(lc, "GLS", backend="cpu")
    res = cup.pdot_search(lc, method="GLS", backend="cpu")
    seed = res.meta["pdot_search"]["f_center"]
    assert seed == pytest.approx(pg.best_periods(1)[0].frequency, rel=1e-12)
    if meta is None:
        assert seed < own_ceiling(lc) < 1.0
    else:
        assert seed == pytest.approx(1.0 / PLAIN_PERIOD, rel=1e-4)


def test_plain_light_curve_with_the_key() -> None:
    lc = sparse_curve({SURVEY_MAXIMUM_FREQUENCY_KEY: 10.0})
    res = cup.sliding_periodogram(lc, method="GLS", backend="cpu", window=400.0)
    step = float(res.frequency[1] - res.frequency[0])
    assert 10.0 <= res.frequency.max() < 10.0 + step
    # A ceiling below the method's own rule lowers the axis just the same.
    dense = cup.LightCurve.from_arrays(
        np.linspace(0.0, 300.0, 3000),
        np.sin(2 * np.pi * np.linspace(0.0, 300.0, 3000) / 0.41),
        meta={SURVEY_MAXIMUM_FREQUENCY_KEY: 1.5},
    )
    assert own_ceiling(dense) > 1.5
    low = cup.sliding_periodogram(dense, method="GLS", backend="cpu", window=50.0)
    step = float(low.frequency[1] - low.frequency[0])
    assert 1.5 <= low.frequency.max() < 1.5 + step


def test_multiband_key_on_the_container() -> None:
    a, b = sparse_curve(), sparse_curve()
    mb = cup.MultiBandLightCurve.from_light_curves(
        {"a": a, "b": b}, meta={SURVEY_MAXIMUM_FREQUENCY_KEY: 8.0}
    )
    res = cup.pdot_search(mb, method="GLS", backend="cpu")
    assert res.meta["pdot_search"]["f_center"] == pytest.approx(
        1.0 / PLAIN_PERIOD, rel=1e-4
    )
    slid = cup.sliding_periodogram(mb, method="GLS", backend="cpu", window=400.0)
    step = float(slid.frequency[1] - slid.frequency[0])
    assert 8.0 <= slid.frequency.max() < 8.0 + step


def test_no_key_leaves_the_sliding_axis_unchanged() -> None:
    lc = sparse_curve()
    m = cup.get_method("GLS")
    settings = m.coerce_settings(None)
    bounds = m.default_grid(lc.finite(), settings).frequency
    expected, _ = SLIDING._shared_grid(float(bounds[0]), float(bounds[-1]), 400.0)
    res = cup.sliding_periodogram(lc, method="GLS", backend="cpu", window=400.0)
    assert np.array_equal(res.frequency, expected.frequency)
