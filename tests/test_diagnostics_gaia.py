"""Alias diagnostics on Gaia sampling: the scanning law's window, named."""

from __future__ import annotations

import numpy as np
import pytest

import cuperiod as cup
import gaia_fixtures as gf
from cuperiod.diagnostics import (
    GAIA_SPIN_CPD,
    GAIA_WINDOW_FREQUENCIES,
    _spin_harmonic,
    _window_label,
    alias_diagnostics,
)


@pytest.fixture(scope="module")
def gaia_lc() -> cup.MultiBandLightCurve:
    table = gf.gaia_table([gf.source_columns(77, seed=11, period=0.5873, n_visits=60)])
    return cup.read_gaia_epoch_photometry(table)


@pytest.fixture(scope="module")
def gaia_pg(gaia_lc: cup.MultiBandLightCurve) -> cup.Periodogram:
    return cup.periodogram(gaia_lc, "GLS", backend="cpu")


def test_gaia_light_curves_get_gaia_labels(
    gaia_lc: cup.MultiBandLightCurve, gaia_pg: cup.Periodogram
) -> None:
    report = alias_diagnostics(gaia_pg, gaia_lc, backend="cpu")
    assert report.sampling == "gaia"
    assert report.best_period == pytest.approx(0.5873, rel=1e-3)
    kinds = {c.kind.split("-alias")[0] for c in report.candidates if not c.is_harmonic}
    assert "gaia-spin" in kinds
    assert not kinds & {"sidereal-day", "solar-day", "synodic-month"}
    # The window was measured past 12 c/d, where Gaia's strongest spin lobe is.
    assert max(p.frequency for p in report.window_peaks) > 11.0
    assert "Gaia scanning law" in report.summary()


def test_one_window_peak_per_spin_lobe(
    gaia_lc: cup.MultiBandLightCurve, gaia_pg: cup.Periodogram
) -> None:
    report = alias_diagnostics(gaia_pg, gaia_lc, max_window_peaks=8, backend="cpu")
    orders = [_spin_harmonic(p.frequency) for p in report.window_peaks]
    spin = [k for k in orders if k]
    assert spin and len(spin) == len(set(spin))
    amplitudes = [p.amplitude for p in report.window_peaks]
    assert amplitudes == sorted(amplitudes, reverse=True)


def test_ground_sampling_can_be_forced(
    gaia_lc: cup.MultiBandLightCurve, gaia_pg: cup.Periodogram
) -> None:
    report = alias_diagnostics(gaia_pg, gaia_lc, sampling="ground", backend="cpu")
    assert report.sampling == "ground"
    assert all("gaia" not in c.kind for c in report.candidates)
    assert max(p.frequency for p in report.window_peaks) <= 5.5


def test_plain_light_curves_stay_ground_based(gaia_lc: cup.MultiBandLightCurve) -> None:
    g = gaia_lc.bands["G"]
    plain = cup.LightCurve(g.time, g.value, g.error)
    pg = cup.periodogram(plain, "GLS", backend="cpu")
    assert alias_diagnostics(pg, plain, backend="cpu").sampling == "ground"
    forced = alias_diagnostics(pg, plain, sampling="gaia", backend="cpu")
    assert forced.sampling == "gaia"


def test_without_data_the_gaia_suspects_stand_in(gaia_pg: cup.Periodogram) -> None:
    report = alias_diagnostics(gaia_pg, sampling="gaia", max_window_peaks=10)
    assert [p.frequency for p in report.window_peaks] == [
        f for _label, f in GAIA_WINDOW_FREQUENCIES
    ]
    assert all(np.isnan(p.amplitude) for p in report.window_peaks)
    assert alias_diagnostics(gaia_pg).sampling == "ground"


def test_labels() -> None:
    rayleigh = 1.0 / 2000.0
    assert _window_label(12.01, rayleigh, "gaia") == "gaia-spin"
    assert _window_label(15.6, rayleigh, "gaia") == "gaia-spin"
    assert _window_label(GAIA_SPIN_CPD, rayleigh, "gaia") == "gaia-spin"
    assert _window_label(7.8 / 365.25, rayleigh, "gaia") == "gaia-scan"
    assert _window_label(0.667, rayleigh, "gaia") == "gaia-scan"
    assert _window_label(1.0 / 365.25636, rayleigh, "gaia") == "year"
    assert _window_label(2.0, rayleigh, "gaia") == "window"
    assert _window_label(1.0027379, rayleigh, "ground") == "sidereal-day"
    assert _spin_harmonic(8.0) == 2 and _spin_harmonic(6.0) == 0


def test_sampling_is_validated(gaia_pg: cup.Periodogram) -> None:
    with pytest.raises(ValueError, match="sampling must be"):
        alias_diagnostics(gaia_pg, sampling="tess")
