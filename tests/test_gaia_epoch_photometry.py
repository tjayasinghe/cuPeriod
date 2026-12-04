"""Gaia epoch photometry reader: layouts, flags, times, errors and the search grid."""

from __future__ import annotations

import gzip
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

import cuperiod as cup
import gaia_fixtures as gf
from cuperiod.core.errors import ColumnResolutionError, InsufficientDataError
from cuperiod.surveys.gaia import (
    GAIA_MAXIMUM_FREQUENCY,
    GAIA_TIME_ZERO,
    GaiaErrorRenormalisation,
    gaia_time_to_bjd,
    iter_gaia_epoch_photometry,
    looks_like_gaia_epoch_photometry,
    read_gaia_epoch_photometry,
)

SID = 4111834567779557376
MAG_PER_DEX = 2.5 / np.log(10.0)


@pytest.fixture
def one_source() -> dict[str, np.ndarray]:
    return gf.source_columns(SID, seed=3)


@pytest.fixture
def three_sources() -> list[dict[str, np.ndarray]]:
    return [
        gf.source_columns(300 + i, seed=i, period=p)
        for i, p in enumerate((0.5873, 0.3127, 2.73))
    ]


def write_standard(columns: dict[str, np.ndarray], path: Path) -> Path:
    gf.standard_votable(columns, path)
    return path


# --- time ----------------------------------------------------------------------


def test_tcb_offset_and_tdb_match_astropy() -> None:
    from astropy.time import Time

    t = np.array([1700.123456789, 1820.8582445068785, 3700.5])
    assert np.array_equal(gaia_time_to_bjd(t, scale="tcb"), t + GAIA_TIME_ZERO)
    reference = Time(GAIA_TIME_ZERO, t, format="jd", scale="tcb").tdb
    expected = reference.jd1 + reference.jd2
    assert np.allclose(gaia_time_to_bjd(t), expected, rtol=0.0, atol=2e-9)
    # TCB runs ahead of TDB by ~18.4-18.7 s over the mission, growing ~0.49 s/yr.
    shift_s = (t + GAIA_TIME_ZERO - gaia_time_to_bjd(t)) * 86400.0
    assert np.all(shift_s[:2] > 18.3) and np.all(shift_s[:2] < 18.7)
    assert np.all(np.diff(shift_s) > 0.0)


def test_tdb_conversion_matches_an_independent_pipeline() -> None:
    # A DR3 G transit as converted by a separate TCB->TDB pipeline.
    assert gaia_time_to_bjd([1820.8582445068785])[0] == pytest.approx(
        2457018.3580293893, abs=1e-8
    )


def test_time_scale_is_validated() -> None:
    with pytest.raises(ValueError, match="scale"):
        gaia_time_to_bjd([1.0], scale="utc")  # type: ignore[arg-type]


# --- DR4 files --------------------------------------------------------------------


def test_standard_votable_reads_source_id_from_its_param(
    tmp_path: Path, one_source: dict[str, np.ndarray]
) -> None:
    path = write_standard(one_source, tmp_path / f"EPOCH_PHOTOMETRY-Gaia DR4 {SID}.xml")
    lc = read_gaia_epoch_photometry(path)
    assert isinstance(lc, cup.MultiBandLightCurve)
    assert lc.band_names == ("G", "BP", "RP")
    assert lc.meta["id"] == SID and lc.meta["source_id"] == SID
    assert lc.meta["survey"] == "Gaia DR4"
    assert lc.meta["time_system"] == "BJD_TDB"
    assert lc.meta["default_maximum_frequency"] == GAIA_MAXIMUM_FREQUENCY
    assert lc.meta["source"] == str(path)
    g = lc.bands["G"]
    assert g.n == one_source["g_obs_time"].size
    assert np.allclose(g.time, gaia_time_to_bjd(one_source["g_obs_time"]))
    flux = one_source["g_flux"].astype(np.float64)
    # ESA's renormalisation (the bundled tables) is applied to DR4 by default.
    sigma = GaiaErrorRenormalisation.bundled().apply(
        "G", one_source["g_flux_error"], one_source["g_mag"]
    )
    assert np.allclose(g.value, one_source["g_mag"])
    assert np.allclose(g.error, MAG_PER_DEX * sigma / flux)
    assert lc.meta["errors_renormalised"] is True
    # Each band keeps its own observation times.
    assert np.allclose(lc.bands["BP"].time, gaia_time_to_bjd(one_source["bp_obs_time"]))


def test_compressed_votable(tmp_path: Path, one_source: dict[str, np.ndarray]) -> None:
    buffer = io.BytesIO()
    gf.standard_votable(one_source, buffer)
    path = tmp_path / "star.xml.gz"
    path.write_bytes(gzip.compress(buffer.getvalue()))
    assert read_gaia_epoch_photometry(path).meta["source_id"] == SID


def test_datamodel_gaia_holds_many_sources(
    tmp_path: Path, three_sources: list[dict[str, np.ndarray]]
) -> None:
    path = tmp_path / "EPOCH_PHOTOMETRY_DATAMODEL_GAIA.ecsv"
    table = gf.gaia_table(three_sources)
    # Shuffle the rows: sources come back in order of first appearance, each in
    # file order.
    order = np.random.default_rng(0).permutation(len(table))
    table[order].write(path)
    curves = list(iter_gaia_epoch_photometry(path))
    first_seen = list(dict.fromkeys(np.asarray(table["source_id"])[order]))
    assert [lc.meta["source_id"] for lc in curves] == first_seen
    for lc in curves:
        src = three_sources[lc.meta["source_id"] - 300]
        assert lc.bands["G"].n == src["g_obs_time"].size
    with pytest.raises(ValueError, match="more than one Gaia source"):
        read_gaia_epoch_photometry(path)
    picked = read_gaia_epoch_photometry(path, source_id=301)
    assert picked.meta["source_id"] == 301
    with pytest.raises(InsufficientDataError, match="source_id 999"):
        read_gaia_epoch_photometry(path, source_id=999)


def test_real_size_source_ids_stay_exact(tmp_path: Path) -> None:
    # Neighbouring ids this large are the same float64; they must not merge.
    ids = (4111834567779557377, 4111834567779557379, 6917528443525529599)
    assert float(ids[0]) == float(ids[1])
    sources = [gf.source_columns(sid, seed=i) for i, sid in enumerate(ids)]
    table = gf.gaia_table(sources)
    path = tmp_path / "many.ecsv"
    table.write(path)
    import pyarrow as pa

    g_columns = ("source_id", "g_obs_time", "g_mag", "g_flux", "g_flux_error")
    as_arrow = pa.table({name: np.asarray(table[name]) for name in g_columns})
    for data in (table, table.to_pandas(), as_arrow, path):
        got = [lc.meta["source_id"] for lc in iter_gaia_epoch_photometry(data)]
        assert got == list(ids)
    arrays = gf.dr3_array_table(sources)
    got = [lc.meta["source_id"] for lc in iter_gaia_epoch_photometry(arrays)]
    assert got == list(ids)
    assert read_gaia_epoch_photometry(table, source_id=ids[1]).meta["id"] == ids[1]


def test_zip_archive_folder_and_glob(
    tmp_path: Path, three_sources: list[dict[str, np.ndarray]]
) -> None:
    archive = tmp_path / "datalink.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for src in three_sources:
            buffer = io.BytesIO()
            gf.standard_votable(src, buffer)
            name = f"EPOCH_PHOTOMETRY-Gaia DR4 {src['source_id'][0]}.xml"
            zf.writestr(name, buffer.getvalue())
            zf.writestr(f"__MACOSX/._{name}", b"\x00junk")
        zf.writestr("README.txt", "not a table")
    ids = [lc.meta["id"] for lc in iter_gaia_epoch_photometry(archive)]
    assert ids == [300, 301, 302]
    assert all("!EPOCH_PHOTOMETRY" in lc.meta["source"]
               for lc in iter_gaia_epoch_photometry(archive))

    folder = tmp_path / "files"
    folder.mkdir()
    for src in three_sources:
        write_standard(src, folder / f"s{src['source_id'][0]}.xml")
    (folder / "notes.md").write_text("ignored")
    assert [lc.meta["id"] for lc in iter_gaia_epoch_photometry(folder)] == ids
    pattern = str(folder / "s30[02].xml")
    assert [lc.meta["id"] for lc in iter_gaia_epoch_photometry(pattern)] == [300, 302]
    with pytest.raises(FileNotFoundError):
        list(iter_gaia_epoch_photometry(str(tmp_path / "nothing*.xml")))


def test_table_objects_and_astroquery_dict(
    three_sources: list[dict[str, np.ndarray]]
) -> None:
    table = gf.gaia_table(three_sources)
    as_pandas = table.to_pandas()
    as_pandas["phot_ccd_proc_flags"] = [
        list(row) for row in table["phot_ccd_proc_flags"]
    ]
    import pyarrow as pa

    as_arrow = pa.table(
        {name: list(table[name]) if table[name].ndim == 2 else np.asarray(table[name])
         for name in table.colnames}
    )
    as_dict = {name: np.asarray(table[name]) for name in table.colnames}
    astroquery = {"EPOCH_PHOTOMETRY_DATAMODEL_GAIA.xml": [table]}
    for data in (table, as_pandas, as_arrow, as_dict, astroquery):
        curves = list(iter_gaia_epoch_photometry(data))
        assert [lc.meta["source_id"] for lc in curves] == [300, 301, 302]
        assert curves[0].bands["G"].n == three_sources[0]["g_obs_time"].size


def test_band_selection_and_single_band_output(
    one_source: dict[str, np.ndarray]
) -> None:
    table = gf.gaia_table([one_source])
    g = read_gaia_epoch_photometry(table, bands="g")
    assert isinstance(g, cup.LightCurve)
    assert g.meta["band"] == "G" and g.meta["source_id"] == SID
    assert g.meta["default_maximum_frequency"] == GAIA_MAXIMUM_FREQUENCY
    pair = read_gaia_epoch_photometry(table, bands=("RP", "G"))
    assert pair.band_names == ("RP", "G")
    with pytest.raises(ValueError, match="unknown Gaia band"):
        read_gaia_epoch_photometry(table, bands=("G", "V"))
    with pytest.raises(ValueError, match="twice"):
        read_gaia_epoch_photometry(table, bands=("G", "g"))
    with pytest.raises(ValueError, match="at least one"):
        read_gaia_epoch_photometry(table, bands=())


def test_flux_domain_and_time_systems(one_source: dict[str, np.ndarray]) -> None:
    table = gf.gaia_table([one_source])
    lc = read_gaia_epoch_photometry(table, domain="flux", time="gaia")
    g = lc.bands["G"]
    assert g.domain is cup.Domain.FLUX
    assert np.allclose(g.value, one_source["g_flux"])
    bundled = GaiaErrorRenormalisation.bundled()
    assert np.allclose(
        g.error, bundled.apply("G", one_source["g_flux_error"], one_source["g_mag"])
    )
    off = read_gaia_epoch_photometry(table, domain="flux", error_renormalisation=None)
    assert np.allclose(off.bands["G"].error, one_source["g_flux_error"])
    assert off.meta["errors_renormalised"] is False
    assert np.allclose(g.time, one_source["g_obs_time"])
    assert lc.meta["time_system"] == "BJD_TCB - 2455197.5"
    tcb = read_gaia_epoch_photometry(table, time="bjd_tcb")
    assert np.allclose(tcb.bands["G"].time, one_source["g_obs_time"] + GAIA_TIME_ZERO)
    with pytest.raises(ValueError, match="time must be"):
        read_gaia_epoch_photometry(table, time="mjd")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Domain"):
        read_gaia_epoch_photometry(table, domain="counts")


def test_flux_over_error_alone_gives_the_magnitude_error(
    one_source: dict[str, np.ndarray]
) -> None:
    table = gf.gaia_table([one_source])
    table.remove_columns(["g_flux_error", "g_flux"])
    # Nothing to renormalise without the flux: "auto" leaves the band as it is...
    g = read_gaia_epoch_photometry(table, bands="G")
    assert np.allclose(g.error, MAG_PER_DEX / one_source["g_flux_over_error"])
    assert g.meta["errors_renormalised"] is False
    assert read_gaia_epoch_photometry(table).meta["errors_renormalised"] is False
    # ...but asking for it explicitly is an error.
    with pytest.raises(ColumnResolutionError, match="error_renormalisation"):
        read_gaia_epoch_photometry(
            table, bands="G", error_renormalisation=GaiaErrorRenormalisation.bundled()
        )


# --- flags --------------------------------------------------------------------------


def flagged_source() -> dict[str, np.ndarray]:
    src = gf.source_columns(SID, seed=5)
    src["g_n_obs"][0] = 0  # no AF CCD contributed
    src["bp_flux"][1] = np.nan  # BP rejected or unavailable
    src["bp_mag"][1] = np.nan
    flags = src["phot_ccd_proc_flags"]
    flags[2, 10] = 1 << 6  # BP excluded by pre-filtering
    flags[3, 11] = 1 << 7  # RP rejected in source accumulation
    flags[4, 1:9] = 1 << 7  # every AF1-AF8: the G transit is rejected
    flags[5, 1:5] = 1 << 6  # only some AF CCDs: the G transit stays
    flags[6, 0] = 1 << 6  # SM only: not used by G
    return src


def test_unusable_points_are_always_dropped() -> None:
    src = flagged_source()
    lc = read_gaia_epoch_photometry(gf.gaia_table([src]), reject="none")
    n = src["g_obs_time"].size
    assert lc.bands["G"].n == n - 1  # g_n_obs == 0
    assert lc.bands["BP"].n == n - 1  # the NaN flux
    assert lc.bands["RP"].n == n
    auto = read_gaia_epoch_photometry(gf.gaia_table([src]))
    assert {b: c.n for b, c in auto.bands.items()} == {
        b: c.n for b, c in lc.bands.items()
    }


def test_photometry_rejection_uses_the_documented_bits() -> None:
    src = flagged_source()
    n = src["g_obs_time"].size
    lc = read_gaia_epoch_photometry(gf.gaia_table([src]), reject="photometry")
    g_times = gaia_time_to_bjd(src["g_obs_time"])
    assert lc.bands["G"].n == n - 2
    assert not np.isin(g_times[[0, 4]], lc.bands["G"].time).any()
    assert np.isin(g_times[[5, 6]], lc.bands["G"].time).all()
    assert lc.bands["BP"].n == n - 2  # the NaN and the pre-filtered one
    assert lc.bands["RP"].n == n - 1


def test_variability_rejection_does_not_exist_in_dr4() -> None:
    table = gf.gaia_table([flagged_source()])
    with pytest.raises(ValueError, match="vari_epoch_flags"):
        read_gaia_epoch_photometry(table, reject="variability")
    with pytest.raises(ValueError, match="reject must be"):
        read_gaia_epoch_photometry(table, reject="outliers")  # type: ignore[arg-type]


def test_photometry_rejection_needs_the_flag_column(
    one_source: dict[str, np.ndarray]
) -> None:
    table = gf.gaia_table([one_source])
    table.remove_column("phot_ccd_proc_flags")
    with pytest.raises(ColumnResolutionError, match="phot_ccd_proc_flags"):
        read_gaia_epoch_photometry(table, reject="photometry")
    assert read_gaia_epoch_photometry(table).bands["G"].n == one_source["g_mag"].size


def test_an_unobserved_band_is_left_out(one_source: dict[str, np.ndarray]) -> None:
    src = dict(one_source)
    src["bp_flux"] = np.full_like(src["bp_flux"], np.nan)
    src["bp_mag"] = np.full_like(src["bp_mag"], np.nan)
    lc = read_gaia_epoch_photometry(gf.gaia_table([src]))
    assert lc.band_names == ("G", "RP")
    for band in ("g", "rp"):
        src[f"{band}_mag"] = np.full_like(src[f"{band}_mag"], np.nan)
    empty = read_gaia_epoch_photometry(gf.gaia_table([src]))
    assert empty.band_names == ("G", "BP", "RP")
    assert all(curve.n == 0 for curve in empty.bands.values())


# --- DR3 layouts -------------------------------------------------------------------


def test_dr3_flat_table_drops_variability_rejections_by_default(
    one_source: dict[str, np.ndarray]
) -> None:
    table = gf.dr3_flat_table(one_source, reject_every=4)
    n = one_source["g_obs_time"].size
    rejected = len(range(0, n, 4))
    lc = read_gaia_epoch_photometry(table)
    assert lc.meta["survey"] == "Gaia DR3"
    assert {b: c.n for b, c in lc.bands.items()} == dict.fromkeys(
        ("G", "BP", "RP"), n - rejected
    )
    kept = read_gaia_epoch_photometry(table, reject="none")
    assert kept.bands["G"].n == n
    # Band labels as FITS byte strings.
    table["band"] = [label.encode() for label in table["band"]]
    assert read_gaia_epoch_photometry(table).bands["RP"].n == n - rejected


def test_dr3_array_rows_are_one_source_each(
    three_sources: list[dict[str, np.ndarray]]
) -> None:
    table = gf.dr3_array_table(three_sources)
    table["variability_flag_g_reject"][1][:3] = True
    curves = list(iter_gaia_epoch_photometry(table))
    assert [lc.meta["source_id"] for lc in curves] == [300, 301, 302]
    assert curves[0].meta["survey"] == "Gaia DR3"
    n1 = three_sources[1]["g_obs_time"].size
    assert curves[1].bands["G"].n == n1 - 3
    assert curves[1].bands["BP"].n == n1
    assert np.allclose(
        curves[0].bands["G"].time, gaia_time_to_bjd(three_sources[0]["g_obs_time"])
    )


def test_dr3_arrays_written_as_text_in_a_csv(
    tmp_path: Path, three_sources: list[dict[str, np.ndarray]]
) -> None:
    table = gf.dr3_array_table(three_sources[:2])
    text = {}
    for name in table.colnames:
        column = table[name]
        if column.dtype == object:
            text[name] = [
                "[" + ", ".join("null" if not np.isfinite(v) else repr(float(v))
                                for v in np.asarray(cell, dtype=float)) + "]"
                for cell in column
            ]
        else:
            text[name] = list(column)
    from astropy.table import Table

    path = tmp_path / "EpochPhotometry_000000-003111.csv"
    Table(text).write(path, format="ascii.csv")
    curves = list(iter_gaia_epoch_photometry(path))
    assert [lc.meta["source_id"] for lc in curves] == [300, 301]
    assert curves[1].bands["RP"].n == three_sources[1]["g_obs_time"].size


# --- error renormalisation ---------------------------------------------------------


def write_coefficients(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    rows = {
        "Gfov": ("gfov_mag", [(13.0, 40.0), (15.0, 20.0), (17.0, 10.0)]),
        "Bp": ("bp_mag", [(13.0, 90.0), (15.0, 60.0), (17.0, 50.0)]),
        "Rp": ("rp_mag", [(13.0, 80.0), (15.0, 55.0), (17.0, 45.0)]),
        "Gccd": ("gccd_mag", [(13.0, 1.0)]),
    }
    for name, (mag, pairs) in rows.items():
        lines = [f"{mag},AdditionalFluxError,{mag}_lo,{mag}_hi"]
        lines += [f"{m},{e},{m - 0.25},{m + 0.25}" for m, e in pairs]
        (folder / f"AdditionalErrors{name}.csv").write_text("\n".join(lines) + "\n")
    archive = folder.parent / "coefficients.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for file in folder.iterdir():
            zf.write(file, f"dr4-coefficients/{file.name}")
        zf.writestr("__MACOSX/dr4-coefficients/._AdditionalErrorsBp.csv", b"\x00")
    return archive


def test_error_renormalisation_adds_in_quadrature(
    tmp_path: Path, one_source: dict[str, np.ndarray]
) -> None:
    archive = write_coefficients(tmp_path / "coefficients")
    model = GaiaErrorRenormalisation.read(archive)
    assert set(model.tables) == {"G", "BP", "RP"}
    # Linear interpolation, ends held.
    assert np.allclose(model.extra_error("G", [12.0, 14.0, 16.0, 30.0, np.nan]),
                       [40.0, 30.0, 15.0, 10.0, 10.0])
    table = gf.gaia_table([one_source])
    plain = read_gaia_epoch_photometry(table, error_renormalisation=None)
    for source in (archive, tmp_path / "coefficients", model):
        lc = read_gaia_epoch_photometry(table, error_renormalisation=source)
        for band in ("G", "BP", "RP"):
            p = band.lower()
            flux = one_source[f"{p}_flux"].astype(float)
            sigma = np.hypot(
                one_source[f"{p}_flux_error"],
                model.extra_error(band, one_source[f"{p}_mag"]),
            )
            assert np.allclose(lc.bands[band].error, MAG_PER_DEX * sigma / flux)
            assert np.all(lc.bands[band].error > plain.bands[band].error)
    flux_lc = read_gaia_epoch_photometry(
        table, domain="flux", error_renormalisation=model
    )
    assert np.allclose(
        flux_lc.bands["RP"].error,
        np.hypot(one_source["rp_flux_error"],
                 model.extra_error("RP", one_source["rp_mag"])),
    )


def test_error_renormalisation_is_for_dr4_only(
    tmp_path: Path, one_source: dict[str, np.ndarray]
) -> None:
    archive = write_coefficients(tmp_path / "c")
    with pytest.raises(ValueError, match="Gaia DR4"):
        read_gaia_epoch_photometry(
            gf.dr3_flat_table(one_source), error_renormalisation=archive
        )
    with pytest.raises(TypeError, match="error_renormalisation"):
        read_gaia_epoch_photometry(gf.gaia_table([one_source]), error_renormalisation=3)
    # The default leaves DR3 data alone instead of refusing them.
    dr3 = read_gaia_epoch_photometry(gf.dr3_flat_table(one_source))
    assert dr3.meta["errors_renormalised"] is False
    expected = MAG_PER_DEX * one_source["g_flux_error"] / one_source["g_flux"]
    assert np.allclose(dr3.bands["G"].error, expected)


def test_bundled_tables_are_esas_unmodified() -> None:
    import hashlib
    from importlib.resources import files

    folder = files("cuperiod.surveys.data")
    digests = {
        "AdditionalErrorsGfov.csv":
            "ab1ace3f92c9f65d21ef4b0be7441d3fd6da8c5d452b4f6a5aa718004ee86bf3",
        "AdditionalErrorsBp.csv":
            "183f0ec132f6f8b8ec485e12602d3df44067b08239b1a9f73232e5ef7e691617",
        "AdditionalErrorsRp.csv":
            "32742745c74946e10ee024f07d50798f91e40cc872ae3617a6a3e8ea8ad61537",
    }
    for name, digest in digests.items():
        data = folder.joinpath(name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
        assert digest in folder.joinpath("NOTICE.md").read_text(encoding="utf-8")
    assert "ESA/Gaia/DPAC/CU5" in folder.joinpath("ESA-README.txt").read_text(
        encoding="utf-8"
    )
    bundled = GaiaErrorRenormalisation.bundled()
    assert bundled is GaiaErrorRenormalisation.bundled()  # loaded once
    sizes = {band: mag.size for band, (mag, _extra) in bundled.tables.items()}
    assert sizes == {"G": 36, "BP": 40, "RP": 39}
    # Spot values from ESA's tables (e-/s at the bin centre, held past the ends).
    assert bundled.extra_error("G", [15.25])[0] == pytest.approx(21.653834493477053)
    assert bundled.extra_error("BP", [15.25])[0] == pytest.approx(69.2228091522453)
    assert bundled.extra_error("RP", [15.25])[0] == pytest.approx(54.384011845604206)
    assert bundled.extra_error("G", [2.0])[0] == pytest.approx(9645255.810758168)


def test_incomplete_coefficient_archive(tmp_path: Path) -> None:
    folder = tmp_path / "partial"
    write_coefficients(folder)
    (folder / "AdditionalErrorsRp.csv").unlink()
    with pytest.raises(ValueError, match="RP"):
        GaiaErrorRenormalisation.read(folder)
    with pytest.raises(FileNotFoundError):
        GaiaErrorRenormalisation.read(tmp_path / "missing.zip")


# --- recognising Gaia, and what generic readers say -----------------------------------


def test_non_gaia_tables_are_refused() -> None:
    with pytest.raises(ColumnResolutionError, match="not Gaia epoch photometry"):
        read_gaia_epoch_photometry({"mjd": [1.0, 2.0], "mag": [3.0, 4.0]})
    with pytest.raises(TypeError):
        read_gaia_epoch_photometry(3.5)


def test_layout_recognition() -> None:
    assert looks_like_gaia_epoch_photometry(gf.DR4_COLUMNS)
    assert looks_like_gaia_epoch_photometry(["G_TRANSIT_TIME", "g_transit_mag"])
    assert looks_like_gaia_epoch_photometry(["time", "band", "mag", "transit_id"])
    assert not looks_like_gaia_epoch_photometry(["time", "band", "mag"])
    assert not looks_like_gaia_epoch_photometry(["mjd", "mag", "magerr"])


def test_generic_reader_points_to_the_gaia_reader(
    tmp_path: Path, one_source: dict[str, np.ndarray]
) -> None:
    path = write_standard(one_source, tmp_path / "star.xml")
    with pytest.raises(ColumnResolutionError, match="read_gaia_epoch_photometry"):
        cup.LightCurve.from_file(path)


# --- periods and batch ----------------------------------------------------------------


def test_default_search_reaches_short_periods(
    three_sources: list[dict[str, np.ndarray]]
) -> None:
    table = gf.gaia_table(three_sources)
    for lc, period in zip(iter_gaia_epoch_photometry(table), (0.5873, 0.3127, 2.73),
                          strict=True):
        pg = cup.periodogram(lc, "GLS", backend="cpu")
        assert pg.frequency.max() == pytest.approx(GAIA_MAXIMUM_FREQUENCY, rel=1e-4)
        assert pg.best_period() == pytest.approx(period, rel=1e-3)
        g = cup.LightCurve(
            lc.bands["G"].time, lc.bands["G"].value, lc.bands["G"].error
        )
        # The same data without the survey's ceiling: astropy's average-Nyquist rule
        # stops far below these frequencies.
        assert cup.periodogram(g, "GLS", backend="cpu").frequency.max() < 1.0


def test_batch_keys_are_source_ids(
    tmp_path: Path, three_sources: list[dict[str, np.ndarray]]
) -> None:
    path = tmp_path / "many.ecsv"
    gf.gaia_table(three_sources).write(path)
    summary = cup.batch_periodograms(
        iter_gaia_epoch_photometry(path), "GLS", workers=0, backend="cpu"
    )
    rows = {row["key"]: row for row in summary.rows}
    assert set(rows) == {"300", "301", "302"}
    assert rows["301"]["period_1"] == pytest.approx(0.3127, rel=1e-3)
