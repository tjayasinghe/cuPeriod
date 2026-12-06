"""A survey reader's default search ceiling (meta) in the automatic grids."""

from __future__ import annotations

import numpy as np
import pytest

import cuperiod as cup
from cuperiod.api import SURVEY_MAXIMUM_FREQUENCY_KEY, grid_settings


def sparse_curve(meta: dict | None = None) -> cup.LightCurve:
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0.0, 1500.0, 120))
    t = np.concatenate([t, t + 0.074])  # pairs, as Gaia's two fields of view give
    y = 0.2 * np.sin(2 * np.pi * t / 0.41) + rng.normal(0.0, 0.01, t.size)
    return cup.LightCurve.from_arrays(t, y, np.full(t.size, 0.01), meta=meta)


def test_the_ceiling_applies_when_settings_leave_it_open() -> None:
    lc = sparse_curve({SURVEY_MAXIMUM_FREQUENCY_KEY: 10.0})
    pg = cup.periodogram(lc, "GLS", backend="cpu")
    assert pg.frequency.max() == pytest.approx(10.0, rel=1e-3)
    assert pg.best_period() == pytest.approx(0.41, rel=1e-3)
    plain = cup.periodogram(sparse_curve(), "GLS", backend="cpu")
    assert plain.frequency.max() < 1.0
    for method in ("PDM", "MHAOV", "CE"):
        assert cup.periodogram(lc, method, backend="cpu").frequency.max() == (
            pytest.approx(10.0, rel=1e-3)
        )


def test_explicit_settings_and_grids_win() -> None:
    lc = sparse_curve({SURVEY_MAXIMUM_FREQUENCY_KEY: 10.0})
    capped = cup.periodogram(
        lc, "GLS", backend="cpu", settings=cup.GLSSettings(maximum_frequency=3.0)
    )
    assert capped.frequency.max() == pytest.approx(3.0, rel=1e-3)
    factor = cup.periodogram(
        lc, "GLS", backend="cpu", settings=cup.GLSSettings(nyquist_factor=5)
    )
    assert factor.frequency.max() < 1.0
    values = np.linspace(0.1, 4.0, 2000)
    grid = cup.GridSpec(kind="frequency", values=values, uniform=True)
    explicit = cup.periodogram(lc, "GLS", backend="cpu", grid=grid)
    assert explicit.frequency.max() == pytest.approx(4.0)


def test_settings_copy_rules() -> None:
    lc = sparse_curve({SURVEY_MAXIMUM_FREQUENCY_KEY: 10.0})
    gls = cup.GLSSettings()
    copied = grid_settings(lc, gls)
    assert copied.maximum_frequency == 10.0 and gls.maximum_frequency is None
    assert grid_settings(sparse_curve(), gls) is gls
    bls = cup.BLSSettings()
    assert grid_settings(lc, bls) is bls  # BLS searches periods
    above = cup.GLSSettings(minimum_frequency=12.0)
    assert grid_settings(lc, above) is above


def test_multiband_and_batch_use_the_ceiling() -> None:
    a, b = sparse_curve(), sparse_curve()
    mb = cup.MultiBandLightCurve.from_light_curves(
        {"a": a, "b": b}, meta={SURVEY_MAXIMUM_FREQUENCY_KEY: 8.0, "id": "s1"}
    )
    pg = cup.periodogram(mb, "GLS", backend="cpu")
    assert pg.frequency.max() == pytest.approx(8.0, rel=1e-3)
    summary = cup.batch_periodograms(
        [mb, sparse_curve({SURVEY_MAXIMUM_FREQUENCY_KEY: 8.0, "id": "s2"})],
        "GLS",
        workers=0,
        backend="cpu",
        store_raw=True,
    )
    assert [row["key"] for row in summary.rows] == ["s1", "s2"]
    for row in summary.rows:
        assert row["period_1"] == pytest.approx(0.41, rel=1e-3)


@pytest.mark.parametrize(
    "hint", [0.0, -1.0, float("inf"), float("nan"), True, "fast", [25.0, 30.0]]
)
def test_a_bad_ceiling_is_refused_naming_the_meta_key(hint: object) -> None:
    lc = sparse_curve({SURVEY_MAXIMUM_FREQUENCY_KEY: hint})
    with pytest.raises(ValueError, match=r"meta\['default_maximum_frequency'\]"):
        grid_settings(lc, cup.GLSSettings())
    # Every method that would use it refuses it alike (0 used to mean "automatic" to
    # the fold methods, and inf a raw OverflowError in GLS).
    for method in ("GLS", "PDM", "MHAOV"):
        with pytest.raises(ValueError, match="default_maximum_frequency"):
            cup.periodogram(lc, method, backend="cpu")


def test_a_bad_ceiling_that_is_not_used_is_not_checked() -> None:
    lc = sparse_curve({SURVEY_MAXIMUM_FREQUENCY_KEY: 0.0})
    explicit = cup.GLSSettings(maximum_frequency=3.0)
    assert grid_settings(lc, explicit) is explicit
    bls = cup.BLSSettings()
    assert grid_settings(lc, bls) is bls  # BLS has no maximum_frequency


def test_a_numeric_ceiling_of_any_type_works() -> None:
    for hint in (10, np.float32(10.0), "10"):
        lc = sparse_curve({SURVEY_MAXIMUM_FREQUENCY_KEY: hint})
        assert grid_settings(lc, cup.GLSSettings()).maximum_frequency == 10.0
