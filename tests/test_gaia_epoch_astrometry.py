"""Gaia DR4 epoch-astrometry reader, on synthetic tables in the DataLink layout."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

import astrometry_fixtures as af
import cuperiod as cup
from cuperiod.core.errors import ColumnResolutionError, InsufficientDataError
from cuperiod.surveys.gaia import gaia_time_to_bjd
from cuperiod.surveys.gaia_astrometry import (
    J2017_5_GAIA_TIME,
    looks_like_gaia_epoch_astrometry,
)

ORBIT = {"period": 97.0, "e": 0.2, "a0": 0.6, "inc": 60.0, "omega": 30.0,
         "node": 200.0, "t_peri": 2000.0}


@pytest.fixture(scope="module")
def single():
    return af.dr4_epoch_astrometry(seed=1)


@pytest.fixture(scope="module")
def binary():
    return af.dr4_epoch_astrometry(source_id=99, orbit=ORBIT, seed=2)


def selected(table, *, ccds: str = "agis") -> int:
    """How many CCD measurements a selection keeps."""
    total = 0
    for w, used in zip(table["centroid_pos_al"], table["used_by_agis_al"], strict=True):
        keep = np.ones(len(w), dtype=bool)
        if ccds != "all":
            keep[0] = False
        if ccds == "agis":
            keep &= np.asarray(used, dtype=bool)
        total += int(keep.sum())
    return total


def test_reads_every_used_ccd_and_reproduces_the_truth(single) -> None:
    table, truth = single
    series = cup.read_gaia_epoch_astrometry(table)
    assert series.n == selected(table)
    assert series.meta["source_id"] == series.meta["id"] == 1234567890123456789
    assert series.meta["survey"] == "Gaia DR4"
    assert series.meta["n_transits"] == len(table)
    assert series.meta["ra0"] == pytest.approx(np.degrees(0.9))
    assert set(series.nuisance) == {"colour"}
    assert series.reference_epoch == pytest.approx(
        gaia_time_to_bjd([J2017_5_GAIA_TIME])[0]
    )
    assert np.all(np.diff(series.time) >= 0.0)
    fit = cup.fit_astrometry(series)
    for name in ("ra_offset", "dec_offset", "parallax", "pmra", "pmdec", "colour"):
        assert abs(fit.parameters[name] - truth[name]) < 5 * fit.errors[name], name
    assert fit.unit_weight_error == pytest.approx(1.0, abs=0.15)


def test_times_are_barycentric_and_on_the_requested_scale(single) -> None:
    table, _ = single
    row = table[0]
    keep = np.asarray(row["used_by_agis_al"], dtype=bool)
    keep[0] = False
    t_ns = np.asarray(row["obs_time_tcb"])[keep]
    expected = (t_ns + float(row["obs_time_bary_corr"])) / 86400e9
    native = cup.read_gaia_epoch_astrometry(table, time="gaia")
    assert np.allclose(np.sort(native.time)[: keep.sum()], np.sort(expected), atol=1e-9)
    tdb = cup.read_gaia_epoch_astrometry(table)
    assert np.allclose(tdb.time, gaia_time_to_bjd(native.time), atol=1e-9)
    assert native.reference_epoch == J2017_5_GAIA_TIME
    assert native.meta["time_system"] == "BJD_TCB - 2455197.5"
    with pytest.raises(ValueError, match="time must be"):
        cup.read_gaia_epoch_astrometry(table, time="utc")  # type: ignore[arg-type]


def test_ccd_selection(single) -> None:
    table, _ = single
    for ccds in ("agis", "af", "all"):
        series = cup.read_gaia_epoch_astrometry(table, ccds=ccds)
        assert series.n == selected(table, ccds=ccds), ccds
    with pytest.raises(ValueError, match="ccds"):
        cup.read_gaia_epoch_astrometry(table, ccds="sm")  # type: ignore[arg-type]
    no_flags = table.copy()
    no_flags.remove_column("used_by_agis_al")
    with pytest.raises(ColumnResolutionError, match="used_by_agis_al"):
        cup.read_gaia_epoch_astrometry(no_flags)
    assert cup.read_gaia_epoch_astrometry(no_flags, ccds="af").n == selected(
        table, ccds="af"
    )


def test_transit_averages(single) -> None:
    table, truth = single
    per_ccd = cup.read_gaia_epoch_astrometry(table)
    per_transit = cup.read_gaia_epoch_astrometry(table, combine="transit")
    assert per_transit.n == len(table)
    assert per_transit.meta["combine"] == "transit"
    # Inverse-variance means: the transit error is the combined error.
    assert np.all(per_transit.error < per_ccd.error.max())
    fit = cup.fit_astrometry(per_transit)
    for name in ("parallax", "pmra", "pmdec"):
        assert abs(fit.parameters[name] - truth[name]) < 5 * fit.errors[name], name
    with pytest.raises(ValueError, match="combine"):
        cup.read_gaia_epoch_astrometry(table, combine="visit")  # type: ignore[arg-type]


def test_source_excess_noise_and_colour_options() -> None:
    table, _ = af.dr4_epoch_astrometry(excess_noise=0.5, seed=5)
    plain = cup.read_gaia_epoch_astrometry(table)
    agis = cup.read_gaia_epoch_astrometry(table, source_excess_noise=True)
    assert np.allclose(agis.error, np.hypot(plain.error, 0.5))
    assert agis.meta["source_excess_noise_applied"] is True
    assert plain.meta["agis_source_excess_noise"] == pytest.approx(0.5)
    assert cup.read_gaia_epoch_astrometry(table, colour=False).nuisance == {}
    no_colour = table.copy()
    no_colour.remove_column("colour_factor_al")
    assert cup.read_gaia_epoch_astrometry(no_colour).nuisance == {}


def test_the_orbit_is_found_through_the_reader(binary) -> None:
    table, truth = binary
    series = cup.read_gaia_epoch_astrometry(table)
    pg = cup.astrometric_periodogram(series)
    best = pg.best_periods(1)[0]
    assert best.period == pytest.approx(truth["period"], rel=0.01)
    assert pg.meta["source_id"] == 99
    fit = cup.fit_astrometry(series, best.frequency)
    assert fit.semimajor_axis == pytest.approx(truth["a0"], rel=0.15)
    assert fit.inclination == pytest.approx(truth["inc"], abs=10.0)


def test_files_many_sources_and_selection(tmp_path: Path, single, binary) -> None:
    from astropy.table import vstack

    both = vstack([single[0], binary[0]])
    path = tmp_path / "EPOCH_ASTROMETRY_DATAMODEL_GAIA.xml"
    path.write_bytes(af.votable_bytes(both))
    ids = [s.meta["source_id"] for s in cup.iter_gaia_epoch_astrometry(path)]
    assert ids == [1234567890123456789, 99]
    with pytest.raises(ValueError, match="more than one"):
        cup.read_gaia_epoch_astrometry(path)
    picked = cup.read_gaia_epoch_astrometry(path, source_id=99)
    assert picked.n == selected(binary[0])
    with pytest.raises(InsufficientDataError, match="source_id 7"):
        cup.read_gaia_epoch_astrometry(path, source_id=7)
    archive = tmp_path / "datalink.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("EPOCH_ASTROMETRY-Gaia DR4 1.xml", af.votable_bytes(single[0]))
        zf.writestr("EPOCH_ASTROMETRY-Gaia DR4 99.xml", af.votable_bytes(binary[0]))
    assert [s.meta["id"] for s in cup.iter_gaia_epoch_astrometry(archive)] == ids
    # The flat per-CCD arrays survive a pandas round trip (list cells).
    frame = single[0].to_pandas()
    assert cup.read_gaia_epoch_astrometry(frame).n == selected(single[0])


def test_one_source_per_file_with_source_id_as_param(tmp_path: Path, single) -> None:
    from astropy.io.votable import from_table
    from astropy.io.votable.tree import Param

    table, _ = single
    without = table.copy()
    without.remove_column("source_id")
    votable = from_table(without)
    votable.get_first_table().params.append(
        Param(votable, name="source_id", datatype="long", value=42)
    )
    buffer = io.BytesIO()
    votable.to_xml(buffer)
    path = tmp_path / "EPOCH_ASTROMETRY-Gaia DR4 42.xml"
    path.write_bytes(buffer.getvalue())
    assert cup.read_gaia_epoch_astrometry(path).meta["source_id"] == 42


def test_fixed_width_arrays(single) -> None:
    """A 2-D (fixed-width) array column reads like the variable-length one."""
    from astropy.table import Table

    table, _ = single
    full = table[[len(w) == 10 for w in table["centroid_pos_al"]]]
    fixed = Table(full, copy=True)
    for name in ("obs_time_tcb", "scan_pos_angle", "colour_factor_al",
                 "centroid_pos_al", "centroid_pos_error_al", "used_by_agis_al"):
        fixed[name] = np.stack(list(full[name]))
    a = cup.read_gaia_epoch_astrometry(full)
    b = cup.read_gaia_epoch_astrometry(fixed)
    assert a.n == b.n
    assert np.allclose(a.abscissa, b.abscissa) and np.allclose(a.time, b.time)


def test_recognition_and_refusal(single) -> None:
    table, _ = single
    assert looks_like_gaia_epoch_astrometry(table.colnames)
    assert not looks_like_gaia_epoch_astrometry(["g_obs_time", "g_mag"])
    with pytest.raises(ColumnResolutionError, match="not Gaia epoch astrometry"):
        cup.read_gaia_epoch_astrometry({"time": [1.0], "mag": [2.0]})
