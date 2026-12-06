"""Gaia DR4 epoch-astrometry reader, on synthetic tables in the DataLink layout."""

from __future__ import annotations

import csv
import io
import json
import warnings
import zipfile
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import astrometry_fixtures as af
import cuperiod as cup
from cuperiod.core.errors import ColumnResolutionError, InsufficientDataError
from cuperiod.surveys.gaia import GAIA_TIME_ZERO, gaia_time_to_bjd
from cuperiod.surveys.gaia_astrometry import (
    AGIS_COLOUR_PRIOR,
    J2017_5_GAIA_TIME,
    looks_like_gaia_epoch_astrometry,
)

ORBIT = {"period": 97.0, "e": 0.2, "a0": 0.6, "inc": 60.0, "omega": 30.0,
         "node": 200.0, "t_peri": 2000.0}

#: The per-CCD (array) columns of the fixture.
PER_CCD = ("obs_time_tcb", "scan_pos_angle", "colour_factor_al", "centroid_pos_al",
           "centroid_pos_ac", "centroid_pos_error_al", "used_by_agis_al",
           "ccd_proc_flags")


@pytest.fixture(scope="module")
def single():
    return af.dr4_epoch_astrometry(seed=1)


@pytest.fixture(scope="module")
def binary():
    return af.dr4_epoch_astrometry(
        source_id=99, orbit=ORBIT, position=(2.1, 0.5), seed=2
    )


def cells(table, name: str, fill=np.nan, dtype=float) -> np.ndarray:
    """A per-CCD column as an ``(n_rows, 10)`` array, masked entries as ``fill``."""
    return np.array(
        [np.ma.filled(np.ma.asarray(cell).astype(dtype), fill) for cell in table[name]]
    )


def scalars(table, name: str) -> np.ndarray:
    return np.ma.filled(np.ma.asarray(table[name], dtype=float), np.nan)


def expected_ccds(table, *, ccds: str = "agis") -> np.ndarray:
    """``(n_rows, 10)``: the CCDs a selection keeps (before the outlier screen)."""
    w = cells(table, "centroid_pos_al")
    err = cells(table, "centroid_pos_error_al")
    keep = np.isfinite(w) & np.isfinite(err) & (err > 0.0)
    keep &= np.isfinite(scalars(table, "obs_time_bary_corr"))[:, None]
    if ccds != "all":
        keep[:, 0] = False
    if ccds == "agis":
        keep &= cells(table, "used_by_agis_al", False, bool)
    return keep


def selected(table, *, ccds: str = "agis") -> int:
    """How many CCD measurements a selection keeps."""
    return int(expected_ccds(table, ccds=ccds).sum())


def test_fixture_has_the_dr4_layout(single) -> None:
    """The fixture carries what the reader must cope with in ESA's real files."""
    table, _ = single
    assert all(len(cell) == 10 for name in PER_CCD for cell in table[name])
    present = ~np.isnan(cells(table, "centroid_pos_al"))
    row4 = ~present[:, 9] & present[:, 1:9].all(axis=1)
    empty = ~present.any(axis=1)
    rejected = present.any(axis=1) & ~cells(table, "used_by_agis_al", False, bool).any(
        axis=1
    )
    assert row4.any() and empty.any() and rejected.any()
    assert np.ma.getmaskarray(table["parallax_factor_al"])[empty].all()
    assert np.ma.getmaskarray(table["obs_time_bary_corr"])[empty].all()
    first = cells(table, "obs_time_tcb", 0, np.int64)[:, 5]
    assert np.any(np.diff(first) < 0), "rows should not be in time order"
    assert str(table["centroid_pos_al"].unit) == "mas"


def test_reads_every_used_ccd_and_reproduces_the_truth(single) -> None:
    table, truth = single
    series = cup.read_gaia_epoch_astrometry(table)
    keep = expected_ccds(table)
    assert series.n == keep.sum()
    assert series.meta["source_id"] == series.meta["id"] == 1234567890123456789
    assert series.meta["survey"] == "Gaia DR4"
    # Transits with a selected CCD: neither the fully masked nor the rejected ones.
    assert series.meta["n_transits"] == keep.any(axis=1).sum() < len(table)
    assert series.meta["n_outliers"] == 0
    assert series.meta["outlier_threshold"] is None
    assert series.meta["ra0"] == pytest.approx(np.degrees(0.9))
    assert set(series.nuisance) == {"colour"}
    assert series.reference_epoch == pytest.approx(
        gaia_time_to_bjd([J2017_5_GAIA_TIME])[0]
    )
    fit = cup.fit_astrometry(series)
    for name in ("ra_offset", "dec_offset", "parallax", "pmra", "pmdec", "colour"):
        assert abs(fit.parameters[name] - truth[name]) < 5 * fit.errors[name], name
    assert fit.unit_weight_error == pytest.approx(1.0, abs=0.15)


def test_times_are_barycentric_and_on_the_requested_scale(single) -> None:
    table, _ = single
    keep = expected_ccds(table)
    t_ns = cells(table, "obs_time_tcb", 0, np.int64)
    bary = scalars(table, "obs_time_bary_corr")
    # The corrections reach minutes: a dropped or flipped one cannot hide below the
    # tolerance (rtol=0 throughout: a relative tolerance on ~2e3 d is ~2e-2 d).
    assert np.nanmax(np.abs(bary)) > 300e9
    expected = (t_ns.astype(np.float64) + bary[:, None]) / 86400e9
    native = cup.read_gaia_epoch_astrometry(table, time="gaia")
    # Sorted by time, although the rows are not.
    assert np.all(np.diff(native.time) >= 0.0)
    np.testing.assert_allclose(native.time, np.sort(expected[keep]), rtol=0, atol=1e-9)
    assert native.reference_epoch == J2017_5_GAIA_TIME
    assert native.meta["time_system"] == "BJD_TCB - 2455197.5"
    tdb = cup.read_gaia_epoch_astrometry(table)
    np.testing.assert_allclose(
        tdb.time, gaia_time_to_bjd(native.time), rtol=0, atol=1e-8
    )
    assert tdb.meta["time_system"] == "BJD_TDB"
    tcb = cup.read_gaia_epoch_astrometry(table, time="bjd_tcb")
    np.testing.assert_allclose(
        tcb.time, native.time + GAIA_TIME_ZERO, rtol=0, atol=1e-8
    )
    assert tcb.meta["time_system"] == "BJD_TCB"
    assert tcb.reference_epoch == pytest.approx(
        J2017_5_GAIA_TIME + GAIA_TIME_ZERO, rel=0, abs=1e-8
    )
    # TCB runs ~20 s ahead of TDB over DR4: the two scales are not confused.
    assert np.all((tcb.time - tdb.time) * 86400.0 > 10.0)
    with pytest.raises(ValueError, match="time must be"):
        cup.read_gaia_epoch_astrometry(table, time="utc")  # type: ignore[arg-type]


def test_ccd_selection(single) -> None:
    table, _ = single
    for ccds in ("agis", "af", "all"):
        series = cup.read_gaia_epoch_astrometry(table, ccds=ccds)
        assert series.n == selected(table, ccds=ccds), ccds
        assert series.meta["n_outliers"] == 0, ccds
    with pytest.raises(ValueError, match="ccds"):
        cup.read_gaia_epoch_astrometry(table, ccds="sm")  # type: ignore[arg-type]
    no_flags = table.copy()
    no_flags.remove_column("used_by_agis_al")
    with pytest.raises(ColumnResolutionError, match="used_by_agis_al.*AGIS rejected"):
        cup.read_gaia_epoch_astrometry(no_flags)
    assert cup.read_gaia_epoch_astrometry(no_flags, ccds="af").n == selected(
        table, ccds="af"
    )


def test_af_and_all_screen_out_grossly_wrong_centroids() -> None:
    """AGIS rejected ESA's grossly wrong centroids; "af"/"all" must not bring them back.

    On the DR4 pre-release sample one such AF centroid (205 mas off) moved a star's
    parallax by 30 sigma under ccds="af".
    """
    table, truth = af.dr4_epoch_astrometry(gross_outliers=4, seed=11)
    assert len(truth["gross"]) == 4
    agis = cup.read_gaia_epoch_astrometry(table)
    assert agis.meta["n_outliers"] == 0 and agis.n == selected(table)
    for ccds in ("af", "all"):
        series = cup.read_gaia_epoch_astrometry(table, ccds=ccds)
        assert series.meta["n_outliers"] == 4, ccds
        assert series.meta["outlier_threshold"] == 10.0
        assert series.n == selected(table, ccds=ccds) - 4
        fit = cup.fit_astrometry(series)
        assert fit.unit_weight_error == pytest.approx(1.0, abs=0.2), ccds
        for name in ("parallax", "pmra", "pmdec"):
            assert abs(fit.parameters[name] - truth[name]) < 5 * fit.errors[name]
        raw = cup.read_gaia_epoch_astrometry(table, ccds=ccds, outlier_threshold=None)
        assert raw.n == selected(table, ccds=ccds)
        assert raw.meta["n_outliers"] == 0 and raw.meta["outlier_threshold"] is None
        assert cup.fit_astrometry(raw).unit_weight_error > 10.0
    bad_values = (0.0, -3.0, float("nan"), float("inf"), True, np.True_, "ten", "10",
                  b"10", np.array([10.0]), 1j)
    for bad in bad_values:
        with pytest.raises(ValueError, match="outlier_threshold must be a positive"):
            cup.read_gaia_epoch_astrometry(table, ccds="af", outlier_threshold=bad)  # type: ignore[arg-type]
    # Any real number will do, and the screen and meta see it as a Python float.
    for good in (10, np.int64(10), np.float32(10.0), Decimal("10"), Fraction(10)):
        series = cup.read_gaia_epoch_astrometry(
            table, ccds="af", outlier_threshold=good  # type: ignore[arg-type]
        )
        assert series.meta["n_outliers"] == 4, repr(good)
        assert type(series.meta["outlier_threshold"]) is float
        assert series.meta["outlier_threshold"] == 10.0


def test_the_outlier_screen_allows_for_source_excess_noise() -> None:
    """The screen's scale is ``hypot(error, agis_source_excess_noise)``.

    On the pre-release sample the CCDs of a transit scatter by the excess noise, far
    beyond their centroid errors (1.2 mas against 0.1 mas for one binary): measured
    against the errors alone, the screen dropped 8 CCDs AGIS used.
    """
    table, _ = af.dr4_epoch_astrometry(error=0.05, excess_noise=0.5, seed=5)
    for ccds in ("af", "all"):
        series = cup.read_gaia_epoch_astrometry(table, ccds=ccds)
        assert series.meta["n_outliers"] == 0, ccds
        assert series.n == selected(table, ccds=ccds)


def test_the_outlier_screen_measures_from_the_af_ccds_only(single) -> None:
    """The SM centroid (often tens of mas off) does not pull its transit's median.

    In a transit with one AF centroid and a far-off SM one, the AF CCD is the
    reference: the SM is dropped (with ``ccds="all"``) and the AF CCD kept.
    """
    table, _ = single
    keep = expected_ccds(table, ccds="af")
    row = int(np.flatnonzero(keep[:, 1])[0])  # AF1 selected
    edited = table.copy()
    for name in ("centroid_pos_al", "centroid_pos_error_al", "scan_pos_angle"):
        cell = np.ma.asarray(table[name][row])
        mask = np.ones(cell.size, dtype=bool)
        mask[:2] = False  # SM and AF1 only
        data = np.array(cell.data, copy=True)
        if name == "centroid_pos_al":
            data[0] = data[1] + 1000.0
        edited[name][row] = np.ma.MaskedArray(data, mask=mask)
    af_series = cup.read_gaia_epoch_astrometry(edited, ccds="af")
    assert af_series.meta["n_outliers"] == 0
    assert af_series.n == selected(edited, ccds="af")
    all_series = cup.read_gaia_epoch_astrometry(edited, ccds="all")
    assert all_series.meta["n_outliers"] == 1
    assert all_series.n == selected(edited, ccds="all") - 1


def test_the_outlier_screen_cannot_remove_an_orbit() -> None:
    """The screen compares CCDs within a transit (44 s): a 40-mas orbit is untouched."""
    orbit = {**ORBIT, "a0": 40.0}
    table, truth = af.dr4_epoch_astrometry(orbit=orbit, seed=3)
    series = cup.read_gaia_epoch_astrometry(table, ccds="af")
    assert series.meta["n_outliers"] == 0
    assert series.n == selected(table, ccds="af")
    best = cup.astrometric_periodogram(series).best_periods(1)[0]
    assert best.period == pytest.approx(truth["period"], rel=0.01)


def test_colour_coefficient_is_the_correction_added_to_nu_eff() -> None:
    """``nu_eff_used_in_astrometry + colour`` is DR4's pseudocolour.

    DR4's colour_factor_al enters ``w`` with a minus sign (verified on ESA's
    pre-release sample, where the sum reproduces the published pseudocolour to 0.00
    sigma); the reader negates the column so that the coefficient adds.
    """
    table, truth = af.dr4_epoch_astrometry(colour=0.05, nu_eff_used=1.45, seed=7)
    for combine in ("ccd", "transit"):
        series = cup.read_gaia_epoch_astrometry(table, combine=combine)
        fit = cup.fit_astrometry(series)
        colour, error = fit.parameters["colour"], fit.errors["colour"]
        assert colour > 10 * error, combine
        pseudocolour = series.meta["nu_eff_used_in_astrometry"] + colour
        assert pseudocolour == pytest.approx(truth["pseudocolour"], abs=5 * error)


def test_transit_averages(single) -> None:
    table, truth = single
    per_ccd = cup.read_gaia_epoch_astrometry(table)
    per_transit = cup.read_gaia_epoch_astrometry(table, combine="transit")
    # One point per transit with a selected CCD (not the empty or rejected ones).
    assert per_transit.n == expected_ccds(table).any(axis=1).sum() < len(table)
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


@pytest.mark.parametrize("form", ["votable", "pandas", "fixed-width"])
def test_every_table_form_reads_alike(tmp_path: Path, single, form: str) -> None:
    """A VOTable (masked object columns), pandas list cells and 2-D masked arrays give
    the same series as the in-memory table, masked entries and all."""
    from astropy.table import Table

    table, _ = single
    reference = cup.read_gaia_epoch_astrometry(table)
    if form == "votable":
        path = tmp_path / "EPOCH_ASTROMETRY-Gaia DR4 1.xml"
        path.write_bytes(af.votable_bytes(table))
        data: object = path
    elif form == "pandas":
        data = table.to_pandas()
    else:
        fixed = Table(table, copy=True)
        for name in PER_CCD:
            fixed[name] = np.ma.stack([np.ma.asarray(cell) for cell in table[name]])
        data = fixed
    series = cup.read_gaia_epoch_astrometry(data)
    assert series.n == reference.n
    # The times are integer nanoseconds, exact in text: absolute tolerance only (a
    # relative one on ~2.46e6 d would allow hours).
    np.testing.assert_allclose(series.time, reference.time, rtol=0, atol=1e-8)
    # astropy writes the float32 per-CCD arrays as text doubles ("0.12"): equal to
    # float32 precision only.
    for name in ("abscissa", "error", "scan_angle", "parallax_factor"):
        np.testing.assert_allclose(
            getattr(series, name), getattr(reference, name), rtol=1e-7, atol=0
        )
    np.testing.assert_allclose(
        series.nuisance["colour"], reference.nuisance["colour"], rtol=1e-7, atol=0
    )


def test_masked_entries_are_ignored_whatever_lies_beneath(single) -> None:
    """ESA's masked entries hold NaN, but a mask must count even over a number."""
    table, _ = single
    # "af": AGIS's flags would hide the masked entries from the default selection.
    reference = cup.read_gaia_epoch_astrometry(table, ccds="af")
    zeroed = table.copy()
    for name in ("centroid_pos_al", "centroid_pos_error_al", "scan_pos_angle"):
        column = np.empty(len(table), dtype=object)
        for i, cell in enumerate(table[name]):
            column[i] = np.ma.MaskedArray(
                np.ma.filled(cell, 1.0), mask=np.ma.getmaskarray(cell)
            )
        zeroed[name] = column
    series = cup.read_gaia_epoch_astrometry(zeroed, ccds="af")
    assert series.n == reference.n
    np.testing.assert_array_equal(series.abscissa, reference.abscissa)


def _text(cell, kind: str, brackets: str) -> str:
    masked = np.ma.asarray(cell)
    convert = {"f": float, "i": int, "b": bool}[kind]
    values, gone = masked.data.tolist(), np.ma.getmaskarray(masked).tolist()
    items = [None if g else convert(v) for v, g in zip(values, gone, strict=True)]
    text = json.dumps(items)  # null, true, false: as an archive CSV writes them
    return text if brackets == "[]" else "(" + text[1:-1] + ")"


@pytest.mark.parametrize("brackets", ["[]", "()"])
def test_array_cells_written_as_text_in_a_csv(tmp_path: Path, single, brackets) -> None:
    table, _ = single
    kinds = {"obs_time_tcb": "i", "used_by_agis_al": "b", "ccd_proc_flags": "i"}
    path = tmp_path / "EPOCH_ASTROMETRY-Gaia DR4 1.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(table.colnames)
        for row in table:
            out = []
            for name in table.colnames:
                value = row[name]
                if name in PER_CCD:
                    out.append(_text(value, kinds.get(name, "f"), brackets))
                elif value is np.ma.masked:
                    out.append("")
                else:
                    out.append(repr(value.item()) if hasattr(value, "item") else value)
            writer.writerow(out)
    series = cup.read_gaia_epoch_astrometry(path)
    reference = cup.read_gaia_epoch_astrometry(table)
    assert series.meta["source_id"] == reference.meta["source_id"]
    for name in ("time", "abscissa", "error", "scan_angle"):
        np.testing.assert_array_equal(getattr(series, name), getattr(reference, name))


def test_arrow_null_cells(single) -> None:
    pa = pytest.importorskip("pyarrow")
    table, _ = single
    keep = expected_ccds(table)
    gone = int(np.flatnonzero(keep.any(axis=1))[0])  # a row with selected CCDs
    columns: dict[str, list] = {}
    for name in table.colnames:
        if name in PER_CCD:
            columns[name] = [
                [None if m else v for v, m in zip(
                    np.ma.asarray(cell).data.tolist(),
                    np.ma.getmaskarray(np.ma.asarray(cell)).tolist(), strict=True)]
                for cell in table[name]
            ]
        else:
            columns[name] = [None if v is np.ma.masked else v.item()
                             for v in table[name]]
    columns["centroid_pos_al"][gone] = None  # a whole cell null
    # Null entries of integer and boolean lists (Arrow hands the first over as NaN in
    # a float cell, the second as None in an object cell): each loses its CCD.
    rows, ccd = np.nonzero(keep)
    others = rows != gone
    (time_row, flag_row), (time_ccd, flag_ccd) = rows[others][:2], ccd[others][:2]
    columns["obs_time_tcb"][time_row][time_ccd] = None
    columns["used_by_agis_al"][flag_row][flag_ccd] = None
    arrow = pa.table(columns)
    assert pa.types.is_boolean(arrow["used_by_agis_al"].type.value_type)
    assert pa.types.is_integer(arrow["obs_time_tcb"].type.value_type)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "invalid value encountered in cast"
        series = cup.read_gaia_epoch_astrometry(arrow)
    assert series.n == keep.sum() - keep[gone].sum() - 2


def test_list_cells_with_none_entries(single) -> None:
    """Python list cells (pandas from JSON or records) hold None where masked."""
    pd = pytest.importorskip("pandas")
    table, _ = single
    reference = cup.read_gaia_epoch_astrometry(table)
    records: dict[str, list] = {}
    for name in table.colnames:
        if name in PER_CCD:
            records[name] = [
                [None if m else v for v, m in zip(
                    np.ma.asarray(cell).data.tolist(),
                    np.ma.getmaskarray(np.ma.asarray(cell)).tolist(), strict=True)]
                for cell in table[name]
            ]
        else:
            records[name] = [None if v is np.ma.masked else v.item()
                             for v in table[name]]
    frame = pd.DataFrame(records)
    assert any(None in cell for cell in frame["centroid_pos_al"])
    series = cup.read_gaia_epoch_astrometry(frame)
    assert series.n == reference.n
    np.testing.assert_allclose(series.time, reference.time, rtol=0, atol=1e-8)
    for name in ("abscissa", "error", "scan_angle", "parallax_factor"):
        np.testing.assert_allclose(
            getattr(series, name), getattr(reference, name), rtol=1e-7, atol=0
        )


def test_variable_length_cells_keep_exact_times_and_row_masks() -> None:
    """Two guards of the vectorised per-CCD parser (``_matrix``).

    Nanosecond times (~1.6e17) exceed float64's exact integers, so int cells are
    never concatenated with float ones; and a row masked as a whole is absent
    whatever its cell holds.
    """
    from astropy.table import MaskedColumn

    from cuperiod.surveys.gaia_astrometry import _matrix

    big = 157_000_000_000_000_123
    cells = np.empty(3, dtype=object)
    cells[0] = np.array([big, big + 1, big + 7], dtype=np.int64)
    cells[1] = np.array([1.5e17, np.nan])  # a float cell (an Arrow null entry)
    cells[2] = np.ma.MaskedArray(np.array([big + 5, big + 9], dtype=">i8"),
                                 mask=[False, True])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values, present = _matrix(cells, None, "i")
    assert values.dtype == np.int64 and values.shape == (3, 3)
    assert values[0].tolist() == [big, big + 1, big + 7]
    assert present.tolist() == [[True, True, True], [True, False, False],
                                [True, False, False]]
    assert values[1, 0] == 150_000_000_000_000_000 and values[2, 0] == big + 5

    row_cells = np.empty(3, dtype=object)
    row_cells[0] = np.ma.MaskedArray([1.0, 2.0], mask=[False, True])
    row_cells[1] = np.ma.MaskedArray([3.0, 4.0, 5.0], mask=[False, False, False])
    row_cells[2] = np.ma.MaskedArray([6.0], mask=[False])
    column = MaskedColumn(row_cells, mask=[False, True, False], dtype=object)
    values, present = _matrix(column, None, "f")
    assert values.shape == (3, 2)  # the masked row's three entries do not count
    assert present.tolist() == [[True, False], [False, False], [True, False]]
    assert values[0, 0] == 1.0 and values[2, 0] == 6.0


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


def test_a_table_without_source_id_must_hold_one_source(single, binary) -> None:
    """Rows of several stars without source_id would be fitted as one star."""
    from astropy.table import vstack

    alone = single[0].copy()
    alone.remove_column("source_id")
    assert cup.read_gaia_epoch_astrometry(alone).n == selected(single[0])
    mixed = vstack([single[0], binary[0]])
    mixed.remove_column("source_id")
    with pytest.raises(ColumnResolutionError, match="several sources.*source_id"):
        list(cup.iter_gaia_epoch_astrometry(mixed))


def test_the_barycentric_correction_is_required(single) -> None:
    table, _ = single
    no_bary = table.copy()
    no_bary.remove_column("obs_time_bary_corr")
    with pytest.raises(ColumnResolutionError, match="obs_time_bary_corr"):
        cup.read_gaia_epoch_astrometry(no_bary)
    # A transit whose correction is masked is left out rather than timed at Gaia.
    keep = expected_ccds(table)
    row = int(np.flatnonzero(keep.any(axis=1))[0])
    masked = table.copy()
    masked["obs_time_bary_corr"].mask[row] = True
    series = cup.read_gaia_epoch_astrometry(masked)
    assert series.n == keep.sum() - keep[row].sum()


def _photometry_table():
    """A minimal DR4 epoch-photometry table (another DataLink product)."""
    from astropy.table import Table

    return Table({
        "source_id": np.full(3, 1234567890123456789),
        "transit_id": np.arange(3),
        "g_obs_time": np.array([1800.0, 1900.0, 2000.0]),
        "g_mag": np.array([15.0, 15.1, 15.0]),
        "g_flux": np.array([1e4, 9e3, 1e4]),
        "g_flux_error": np.array([10.0, 10.0, 10.0]),
    })


def test_mixed_datalink_downloads_skip_other_products(tmp_path: Path, single) -> None:
    table, _ = single
    photometry = _photometry_table()
    astro_name = "EPOCH_ASTROMETRY-Gaia DR4 1234567890123456789.xml"
    phot_name = "EPOCH_PHOTOMETRY-Gaia DR4 1234567890123456789.xml"
    archive = tmp_path / "datalink.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(astro_name, af.votable_bytes(table))
        zf.writestr(phot_name, af.votable_bytes(photometry))
    folder = tmp_path / "download"
    folder.mkdir()
    (folder / astro_name).write_bytes(af.votable_bytes(table))
    (folder / phot_name).write_bytes(af.votable_bytes(photometry))
    astroquery = {astro_name: [table], phot_name: [photometry]}
    listed = [folder / astro_name, folder / phot_name]
    for data in (archive, folder, str(folder / "*.xml"), astroquery, listed):
        with pytest.warns(UserWarning, match="passed over 1 table") as record:
            series = list(cup.iter_gaia_epoch_astrometry(data))
        assert [s.meta["source_id"] for s in series] == [1234567890123456789]
        notes = [str(w.message) for w in record if "passed over" in str(w.message)]
        assert len(notes) == 1
        assert phot_name in notes[0] and "(EPOCH_PHOTOMETRY)" in notes[0]
    # A container with no epoch astrometry at all is an error, not an empty result.
    only = tmp_path / "photometry.zip"
    with zipfile.ZipFile(only, "w") as zf:
        zf.writestr(phot_name, af.votable_bytes(photometry))
    for data in (only, [photometry]):
        with (
            pytest.warns(UserWarning, match="passed over"),
            pytest.raises(ColumnResolutionError, match="no Gaia epoch astrometry"),
        ):
            list(cup.iter_gaia_epoch_astrometry(data))
    # A table or file named on its own must be epoch astrometry.
    with pytest.raises(ColumnResolutionError, match="not Gaia epoch astrometry"):
        cup.read_gaia_epoch_astrometry(photometry)
    with pytest.raises(ColumnResolutionError, match="not Gaia epoch astrometry"):
        cup.read_gaia_epoch_astrometry(folder / phot_name)


def test_unrecognised_tables_in_a_container_are_errors(
    tmp_path: Path, single, binary
) -> None:
    """Only tables recognised as another Gaia product are passed over in a container.

    A malformed epoch-astrometry table (a required column lost) or a stray non-Gaia
    table must not quietly drop out of a batch: the error names what it lacks, as
    the photometry reader's does.
    """
    good, _ = single
    broken = binary[0].copy()
    broken.remove_column("scan_pos_angle")
    stray = {"a": [1.0], "b": [2.0]}
    folder = tmp_path / "stars"
    folder.mkdir()
    good.write(folder / "star_a.ecsv")
    broken.write(folder / "star_b.ecsv")
    cases = (([good, broken], None), ([broken], None), ([good, stray], None),
             (folder, "star_b.ecsv"), (str(folder / "*.ecsv"), "star_b.ecsv"))
    for data, origin in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # and nothing is "passed over"
            with pytest.raises(
                ColumnResolutionError, match="not Gaia epoch astrometry.*Columns"
            ) as error:
                list(cup.iter_gaia_epoch_astrometry(data))
        if origin is not None:
            assert origin in str(error.value)


def test_a_table_with_only_the_needed_columns(single) -> None:
    """The optional columns (tangent point, excess noise, colour) may be absent."""
    table, _ = single
    needed = ["source_id", "centroid_pos_al", "centroid_pos_error_al", "scan_pos_angle",
              "parallax_factor_al", "obs_time_tcb", "obs_time_bary_corr",
              "used_by_agis_al"]
    series = cup.read_gaia_epoch_astrometry(table[needed])
    reference = cup.read_gaia_epoch_astrometry(table)
    assert series.n == reference.n and series.nuisance == {}
    np.testing.assert_array_equal(series.abscissa, reference.abscissa)
    absent = ("ra0", "dec0", "nu_eff_used_in_astrometry", "agis_source_excess_noise")
    for name in absent:
        assert np.isnan(series.meta[name]), name


def test_recognition_and_refusal(single) -> None:
    table, _ = single
    assert looks_like_gaia_epoch_astrometry(table.colnames)
    assert not looks_like_gaia_epoch_astrometry(["g_obs_time", "g_mag"])
    with pytest.raises(ColumnResolutionError, match="not Gaia epoch astrometry"):
        cup.read_gaia_epoch_astrometry({"time": [1.0], "mag": [2.0]})


def test_the_colour_term_gets_agis_prior() -> None:
    # AGIS held the pseudocolour to 0.085 um^-1 about nu_eff_used_in_astrometry; on
    # ESA's pre-release sample that prior is what separates the free colour term's
    # solutions (0.16 sigma off DR4 on faint stars) from DR4's own (0.01 sigma).
    assert AGIS_COLOUR_PRIOR == 0.085
    table, _ = af.dr4_epoch_astrometry(colour=0.05, nu_eff_used=1.45, seed=7)
    held = cup.read_gaia_epoch_astrometry(table)
    assert held.nuisance_prior == {"colour": AGIS_COLOUR_PRIOR}
    assert held.meta["colour_prior"] == AGIS_COLOUR_PRIOR
    free = cup.read_gaia_epoch_astrometry(table, colour_prior=None)
    assert free.nuisance_prior == {} and free.meta["colour_prior"] is None
    held_colour = cup.fit_astrometry(held).parameters["colour"]
    free_colour = cup.fit_astrometry(free).parameters["colour"]
    assert 0.0 < held_colour < free_colour  # pulled towards nu_eff_used
    narrow = cup.read_gaia_epoch_astrometry(table, colour_prior=1e-9)
    assert abs(cup.fit_astrometry(narrow).parameters["colour"]) < 1e-6
    # No colour term, no prior.
    plain = cup.read_gaia_epoch_astrometry(table, colour=False)
    assert plain.nuisance_prior == {} and plain.meta["colour_prior"] is None
    for bad in (0, -0.1, "0.085", True, float("nan"), [0.085]):
        with pytest.raises(ValueError, match="colour_prior must be a positive number"):
            cup.read_gaia_epoch_astrometry(table, colour_prior=bad)


def test_on_error_passes_over_unreadable_files(tmp_path: Path, single, binary) -> None:
    archive = tmp_path / "datalink.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("EPOCH_ASTROMETRY-Gaia DR4 1.xml", af.votable_bytes(single[0]))
        zf.writestr("EPOCH_ASTROMETRY-Gaia DR4 2.xml", b"<VOTABLE><RESOURCE><TAB")
        zf.writestr("EPOCH_ASTROMETRY-Gaia DR4 99.xml", af.votable_bytes(binary[0]))
    with pytest.raises(ValueError, match="DR4 2[.]xml"):
        list(cup.iter_gaia_epoch_astrometry(archive))
    with pytest.warns(UserWarning, match="DR4 2[.]xml"):
        kept = list(cup.iter_gaia_epoch_astrometry(archive, on_error="warn"))
    assert [s.meta["source_id"] for s in kept] == [1234567890123456789, 99]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = list(cup.iter_gaia_epoch_astrometry(archive, on_error="skip"))
        one = cup.read_gaia_epoch_astrometry(archive, source_id=99, on_error="skip")
    assert len(quiet) == 2 and one.meta["source_id"] == 99
    with pytest.raises(ValueError, match="on_error must be"):
        list(cup.iter_gaia_epoch_astrometry(archive, on_error="ignore"))  # type: ignore[arg-type]


def test_a_votable_file_decodes_only_the_columns_the_reader_uses(
    tmp_path: Path, single, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cuperiod.core.votable as votable
    from cuperiod.surveys.gaia_astrometry import _USED_COLUMNS, _columns_to_decode

    table, _ = single
    assert _columns_to_decode(table.colnames) == _USED_COLUMNS
    assert len(_USED_COLUMNS) == 13 < len(table.colnames)
    # Another product is read whole: the reader recognises it by its columns.
    assert _columns_to_decode(["source_id", "g_obs_time", "g_flux"]) is None
    decoded: list[list[str]] = []
    read = votable.read_votable

    def spy(*args, **kwargs):
        tables = read(*args, **kwargs)
        decoded.extend(list(item.table.colnames) for item in tables)
        return tables

    monkeypatch.setattr(votable, "read_votable", spy)
    path = tmp_path / "EPOCH_ASTROMETRY-Gaia DR4 1.xml"
    path.write_bytes(af.votable_bytes(table))
    from_file = cup.read_gaia_epoch_astrometry(path)
    assert len(decoded) == 1
    assert {name.lower() for name in decoded[0]} == set(_USED_COLUMNS)
    # The same series as from every column of the same file.
    from cuperiod.surveys import gaia_astrometry

    monkeypatch.setattr(gaia_astrometry, "_columns_to_decode", lambda names: None)
    whole = cup.read_gaia_epoch_astrometry(path)
    assert len(decoded[1]) == len(table.colnames)
    for name in ("time", "abscissa", "error", "scan_angle", "parallax_factor"):
        np.testing.assert_array_equal(getattr(from_file, name), getattr(whole, name))
    np.testing.assert_array_equal(
        from_file.nuisance["colour"], whole.nuisance["colour"]
    )
    assert from_file.meta == whole.meta
