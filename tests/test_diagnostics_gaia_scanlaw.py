"""Alias diagnostics on scanning-law sampling: spin lobes, high harmonics, defaults.

The uniform-visit fixture of ``test_diagnostics_gaia.py`` has a spin comb but not the
structure that matters here, so these tests sample a star the way Gaia's nominal
scanning law does: the spin axis 45 degrees from the Sun, precessing about it every 63
days while the Sun moves along the ecliptic, the star seen on every 6.004-hour
rotation whose scan circle passes within the field of view, once in each field 106.5
minutes apart. On real DR3 G sampling (measured on 164 sources from the varchive copy)
that pattern gives the window these tests rely on: spin lobes strongest at 12, 40, 28
and 16 c/d, each holding several near-equal peaks, and the same holds for this
sampler.
"""

from __future__ import annotations

import numpy as np
import pytest

import cuperiod as cup
from cuperiod.diagnostics import (
    GAIA_SPIN_CPD,
    GAIA_WINDOW_FREQUENCIES,
    _spin_harmonic,
    alias_diagnostics,
)

#: Gaia's rotation as DR3 sampling measures it (6.004 h).
ROTATION_DAYS = 0.250163
#: The following field of view sees a star 106.5 minutes after the preceding one.
FOV_DAYS = 106.5 / 1440.0
#: Precession of the spin axis about the Sun direction.
PRECESSION_DAYS = 63.0
#: Angle between the spin axis and the Sun.
SOLAR_ASPECT = np.radians(45.0)
#: Half the across-scan width of the field of view.
HALF_WIDTH = np.radians(0.35)
#: The Gaia periodogram ceiling (cuperiod.surveys.gaia.GAIA_MAXIMUM_FREQUENCY).
GAIA_GRID_TOP = 25.0

#: Ecliptic (longitude, latitude) in degrees of the stars sampled.
SKY = [(271.3, 4.4), (48.3, -11.2), (73.2, -28.4)]


def scan_law_times(
    lon_deg: float, lat_deg: float, *, baseline: float = 1000.0, start: float = 1700.0
) -> np.ndarray:
    """Transit times (days) of a star at ecliptic ``(lon, lat)`` under a scanning law.

    Every rotation whose scan circle passes within :data:`HALF_WIDTH` of the star
    gives a transit in each field of view. The star's position along the scan circle,
    measured from the Sun's projection on it, sets when in the rotation it transits;
    that phase drifts as the axis precesses, which is what splits each tooth of the
    spin comb into near-equal peaks.
    """
    lon, lat = np.radians(lon_deg), np.radians(lat_deg)
    star = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    t = start + np.arange(0.0, baseline, ROTATION_DAYS)
    sun_lon = 2.0 * np.pi * t / 365.25
    sun = np.stack([np.cos(sun_lon), np.sin(sun_lon), np.zeros_like(t)], axis=1)
    north = np.array([0.0, 0.0, 1.0])
    side = np.cross(sun, north)
    nu = (2.0 * np.pi * t / PRECESSION_DAYS)[:, None]
    axis = np.cos(SOLAR_ASPECT) * sun + np.sin(SOLAR_ASPECT) * (
        np.cos(nu) * north + np.sin(nu) * side
    )
    seen = np.abs(axis @ star) < np.sin(HALF_WIDTH)
    ref = sun - np.sum(sun * axis, axis=1)[:, None] * axis
    ref /= np.linalg.norm(ref, axis=1)[:, None]
    other = np.cross(axis, ref)
    phase = np.arctan2(other @ star, ref @ star) / (2.0 * np.pi) % 1.0
    first = t[seen] + phase[seen] * ROTATION_DAYS
    return np.sort(np.concatenate([first, first + FOV_DAYS]))


def gaia_light_curve(
    lon_deg: float, lat_deg: float, f_true: float
) -> tuple[cup.LightCurve, cup.Periodogram]:
    """A noise-free sinusoid on scanning-law sampling and its GLS to 25 c/d."""
    t = scan_law_times(lon_deg, lat_deg)
    mag = 15.0 + 0.3 * np.sin(2.0 * np.pi * f_true * (t - 1700.0) + 0.4)
    lc = cup.LightCurve(t, mag, np.full(t.size, 0.02), meta={"survey": "Gaia DR4"})
    settings = cup.GLSSettings(maximum_frequency=GAIA_GRID_TOP)
    return lc, cup.periodogram(lc, "GLS", settings=settings, backend="cpu")


def names(report: cup.AliasReport, frequency: float) -> bool:
    """Whether some competitor of ``report`` is matched to ``frequency``'s peak."""
    return any(
        c.matched and abs(c.matched_frequency - frequency) < report.rayleigh
        for c in report.candidates
    )


def lobe(report: cup.AliasReport, order: int) -> list[float]:
    """The window spacings of ``report`` in spin lobe ``order``, strongest first."""
    return [
        p.frequency for p in report.window_peaks if _spin_harmonic(p.frequency) == order
    ]


@pytest.mark.parametrize(("lon", "lat"), SKY)
def test_the_sampler_has_gaias_window(lon: float, lat: float) -> None:
    from cuperiod.core.grid import uniform_frequency_grid
    from cuperiod.prewhiten.spectrum import spectral_window

    t = scan_law_times(lon, lat)
    grid = uniform_frequency_grid(t.max() - t.min(), maximum_frequency=42.0)
    window = spectral_window(t, grid=grid, backend="cpu")

    def strongest(centre: float) -> float:
        near = np.abs(window.frequency - centre) <= 0.8
        return float(window.amplitude[near].max())

    # 8 and 20 c/d are suppressed by the field-of-view pair; 12, 28 and 40 are not.
    for strong in (12.0, 28.0, 40.0):
        assert strongest(strong) > 2.0 * max(strongest(8.0), strongest(20.0))


@pytest.mark.parametrize(("lon", "lat"), SKY)
def test_a_spin_lobe_keeps_its_near_equal_peaks(lon: float, lat: float) -> None:
    lc, pg = gaia_light_curve(lon, lat, 6.37)
    report = alias_diagnostics(pg, lc, backend="cpu")
    assert report.sampling == "gaia"
    assert len(report.window_peaks) == 12
    orders = [_spin_harmonic(p.frequency) for p in report.window_peaks]
    counts = [orders.count(k) for k in set(orders) if k]
    assert max(counts) == 3, counts
    amplitudes = [p.amplitude for p in report.window_peaks]
    assert amplitudes == sorted(amplitudes, reverse=True)


@pytest.mark.parametrize(("lon", "lat"), SKY)
def test_the_truth_is_named_from_a_secondary_spacing_of_its_lobe(
    lon: float, lat: float
) -> None:
    # The 12 c/d lobe's peaks are distinct alias spacings: an alias made by the
    # second one maps back onto the truth only through that second spacing. The
    # window range is held fixed so that only the per-lobe rule is under test.
    f_true = 6.37
    lc, pg = gaia_light_curve(lon, lat, f_true)
    report = alias_diagnostics(pg, lc, window_max_frequency=30.0, backend="cpu")
    assert report.best_frequency == pytest.approx(f_true, abs=report.rayleigh)
    spacings = lobe(report, 3)
    secondary = [w for w in spacings[1:] if abs(w - spacings[0]) >= 3 * report.rayleigh]
    assert secondary, f"one 12 c/d spacing only: {spacings}"
    alias = alias_diagnostics(
        pg,
        lc,
        frequency=f_true + secondary[0],
        window_max_frequency=30.0,
        backend="cpu",
    )
    assert names(alias, f_true)


@pytest.mark.parametrize(("lon", "lat"), SKY)
@pytest.mark.parametrize(("f_true", "order"), [(7.48, 7), (18.3, 10)])
def test_the_28_and_40_c_d_lobes_put_aliases_on_a_25_c_d_grid(
    lon: float, lat: float, f_true: float, order: int
) -> None:
    # |f_true - 28| and |f_true - 40| land inside the 25 c/d grid; the window must
    # reach those lobes for the report to predict them.
    lc, pg = gaia_light_curve(lon, lat, f_true)
    report = alias_diagnostics(pg, lc, backend="cpu")
    assert report.best_frequency == pytest.approx(f_true, abs=report.rayleigh)
    spacings = lobe(report, order)
    assert spacings, [p.frequency for p in report.window_peaks]
    alias = abs(f_true - spacings[0])
    assert alias < GAIA_GRID_TOP
    assert names(report, alias)


def test_the_gaia_window_reaches_as_far_as_an_alias_can() -> None:
    lc, pg = gaia_light_curve(*SKY[0], 18.3)
    report = alias_diagnostics(pg, lc, backend="cpu")
    top = float(pg.frequency[-1]) + report.best_frequency
    assert max(p.frequency for p in report.window_peaks) > 30.0
    assert max(p.frequency for p in report.window_peaks) <= top
    # An explicit limit still wins.
    capped = alias_diagnostics(pg, lc, window_max_frequency=16.5, backend="cpu")
    assert max(p.frequency for p in capped.window_peaks) <= 16.5


def test_ground_defaults_are_unchanged() -> None:
    lc, pg = gaia_light_curve(*SKY[0], 6.37)
    report = alias_diagnostics(pg, lc, sampling="ground", backend="cpu")
    assert len(report.window_peaks) == 5
    assert max(p.frequency for p in report.window_peaks) <= 5.5
    # Five peaks stay on the one line they have always had, the table right after.
    lines = report.summary().splitlines()
    assert lines[2].startswith("  window peaks: ") and lines[2].count(" c/d") == 5
    assert lines[3].split() == ["score", "predicted", "matched", "sep/R", "relation"]


def test_a_long_ground_window_list_stays_on_one_line() -> None:
    # Only Gaia reports wrap their window peaks: a ground report keeps the single line
    # 1.3.0 printed however many peaks it was asked for.
    rng = np.random.default_rng(3)
    nights = np.sort(rng.choice(600, size=200, replace=False)).astype(float)
    t = 2400.0 + nights + rng.uniform(0.3, 0.45, nights.size)
    mag = 15.0 + 0.3 * np.sin(2.0 * np.pi * 1.37 * t) + rng.normal(0, 0.02, t.size)
    lc = cup.LightCurve(t, mag, np.full(t.size, 0.02))
    pg = cup.periodogram(lc, "GLS", backend="cpu")
    report = alias_diagnostics(pg, lc, max_window_peaks=8, backend="cpu")
    assert report.sampling == "ground"
    assert len(report.window_peaks) == 8
    one_line = ", ".join(
        f"{p.frequency:.6g} c/d ({p.amplitude_ratio:.2f})" for p in report.window_peaks
    )
    lines = report.summary().splitlines()
    assert lines[2] == f"  window peaks: {one_line}"
    assert lines[3].split() == ["score", "predicted", "matched", "sep/R", "relation"]


def test_a_long_window_list_wraps_in_the_summary() -> None:
    lc, pg = gaia_light_curve(*SKY[0], 6.37)
    lines = alias_diagnostics(pg, lc, backend="cpu").summary().splitlines()
    start = lines.index("  window peaks (Gaia scanning law):")
    wrapped = lines[start + 1 : start + 4]
    assert all(ln.startswith("    ") and ln.count(" c/d") == 4 for ln in wrapped)
    assert [ln.endswith(",") for ln in wrapped] == [True, True, False]


def test_the_spin_lobe_cap_is_applied_while_walking_the_peaks() -> None:
    from cuperiod.diagnostics import _gaia_window_selection

    # Five 12 c/d peaks stronger than everything else, a 4 c/d peak, a scan peak, and
    # a second scan peak too close to the first to count.
    frequency = np.array([12.00, 12.01, 12.02, 12.03, 12.04, 4.0, 0.5, 0.501])
    amplitude = np.array([1.0, 0.99, 0.98, 0.97, 0.96, 0.5, 0.4, 0.39])
    chosen = _gaia_window_selection(
        frequency, amplitude, np.arange(frequency.size), 6, 0.005
    )
    assert frequency[chosen].tolist() == [12.00, 12.01, 12.02, 4.0, 0.5]
    assert (
        _gaia_window_selection(frequency, amplitude, np.arange(8), 0, 0.005).size == 0
    )


def test_without_data_every_gaia_suspect_stands_in() -> None:
    _lc, pg = gaia_light_curve(*SKY[0], 6.37)
    report = alias_diagnostics(pg, sampling="gaia")
    assert [p.frequency for p in report.window_peaks] == [
        f for _label, f in GAIA_WINDOW_FREQUENCIES
    ]
    spin = [f for label, f in GAIA_WINDOW_FREQUENCIES if label == "gaia-spin"]
    # Strongest first, as measured on DR3 sampling; 24 and 28 c/d sit below k * 4.002.
    assert [_spin_harmonic(f) for f in spin] == [3, 10, 7, 4, 6, 1]
    assert spin[2] < 7 * GAIA_SPIN_CPD - 0.01 and spin[4] < 6 * GAIA_SPIN_CPD - 0.01


def test_the_docstring_points_to_the_built_docs() -> None:
    doc = alias_diagnostics.__doc__ or ""
    assert "module notes" not in doc
    assert ":data:`GAIA_WINDOW_FREQUENCIES`" not in doc
    assert ":doc:`Gaia guide </guide/gaia>`" in doc
