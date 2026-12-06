"""Wide tables (one column set per band) and VOTable files in the generic loaders."""

from __future__ import annotations

import gzip
import io
import warnings
from pathlib import Path

import numpy as np
import pytest

import cuperiod as cup
from cuperiod.batch.io import resolve_inputs
from cuperiod.core.errors import ColumnResolutionError


def wide_table() -> dict[str, np.ndarray]:
    t = np.linspace(0.0, 30.0, 8)
    return {
        "g_time": t,
        "g_mag": np.array([15.0, 15.1, np.nan, 15.3, 15.2, 15.1, 15.0, 14.9]),
        "g_err": np.full(8, 0.01),
        "r_time": t + 0.01,
        "r_mag": np.array([14.5, 14.6, 14.7, 14.8, np.nan, np.nan, 14.6, 14.5]),
        "r_err": np.full(8, 0.02),
        "err": np.full(8, 9.0),  # a generic column that belongs to no band
    }


def test_from_wide_reads_each_band_from_its_columns() -> None:
    data = wide_table()
    mb = cup.MultiBandLightCurve.from_wide(
        data,
        {
            "g": ("g_time", "g_mag", "g_err"),
            "r": cup.ColumnMap("r_time", "r_mag", "r_err"),
        },
        meta={"id": 7},
    )
    assert mb.band_names == ("g", "r")
    assert mb.meta == {"id": 7}
    g, r = mb.bands["g"], mb.bands["r"]
    # Rows missing in a band are not observations of it.
    assert g.n == 7 and r.n == 6
    assert np.array_equal(g.time, np.delete(data["g_time"], 2))
    assert np.array_equal(r.time, np.delete(data["r_time"], [4, 5]))
    assert np.allclose(r.error, 0.02)
    assert g.domain is cup.Domain.MAGNITUDE and g.meta == {"band": "g"}


def test_from_wide_without_an_error_column_is_unweighted() -> None:
    mb = cup.MultiBandLightCurve.from_wide(
        wide_table(), {"g": ("g_time", "g_mag"), "r": ("r_time", "r_mag")}
    )
    # The generic "err" column is not picked up by every band.
    assert mb.bands["g"].error is None and mb.bands["r"].error is None


def test_from_wide_domain() -> None:
    data = {"t": [1.0, 2.0], "f1": [1.0, 2.0], "m2": [3.0, 4.0]}
    flux = cup.MultiBandLightCurve.from_wide(
        {"t": [1.0, 2.0], "a_flux": [1.0, 2.0], "b_flux": [2.0, 3.0]},
        {"a": ("t", "a_flux"), "b": ("t", "b_flux")},
    )
    assert flux.bands["a"].domain is cup.Domain.FLUX
    forced = cup.MultiBandLightCurve.from_wide(
        data, {"x": ("t", "f1"), "y": ("t", "m2")}, domain="flux"
    )
    assert all(lc.domain is cup.Domain.FLUX for lc in forced.bands.values())
    with pytest.raises(ValueError, match="different brightness domains"):
        cup.MultiBandLightCurve.from_wide(
            {"t": [1.0, 2.0], "a_flux": [1.0, 2.0], "b_mag": [3.0, 4.0]},
            {"a": ("t", "a_flux"), "b": ("t", "b_mag")},
        )


def test_from_wide_refuses_incomplete_specs() -> None:
    data = wide_table()
    with pytest.raises(ValueError, match="at least one band"):
        cup.MultiBandLightCurve.from_wide(data, {})
    with pytest.raises(ValueError, match="name its time and value"):
        cup.MultiBandLightCurve.from_wide(data, {"g": cup.ColumnMap(value="g_mag")})
    with pytest.raises(ValueError, match="no band column"):
        cup.MultiBandLightCurve.from_wide(
            data, {"g": cup.ColumnMap("g_time", "g_mag", band="filter")}
        )
    with pytest.raises(TypeError, match="ColumnMap or a"):
        cup.MultiBandLightCurve.from_wide(data, {"g": ("g_time",)})
    with pytest.raises(ColumnResolutionError, match="i_mag"):
        cup.MultiBandLightCurve.from_wide(data, {"i": ("g_time", "i_mag")})


def test_from_wide_accepts_table_kinds() -> None:
    import pandas as pd
    import pyarrow as pa
    from astropy.table import Table

    data = wide_table()
    spec = {"g": ("g_time", "g_mag", "g_err"), "r": ("r_time", "r_mag", "r_err")}
    for table in (pd.DataFrame(data), Table(data), pa.table(data)):
        mb = cup.MultiBandLightCurve.from_wide(table, spec)
        assert (mb.bands["g"].n, mb.bands["r"].n) == (7, 6)


def votable_bytes() -> bytes:
    from astropy.table import Table

    t = np.linspace(2459000.0, 2459030.0, 50)
    mag = 12.0 + 0.1 * np.sin(t)
    table = Table({"hjd": t, "mag": mag, "magerr": np.full(50, 0.01)})
    buffer = io.BytesIO()
    table.write(buffer, format="votable")
    return buffer.getvalue()


@pytest.mark.parametrize(
    "name", ["star.xml", "star.vot", "star.votable", "star.xml.gz"]
)
def test_generic_loaders_read_votables(tmp_path: Path, name: str) -> None:
    data = votable_bytes()
    path = tmp_path / name
    path.write_bytes(gzip.compress(data) if name.endswith(".gz") else data)
    lc = cup.LightCurve.from_file(path)
    assert lc.n == 50 and lc.error is not None


def test_folder_scans_take_votables(tmp_path: Path) -> None:
    (tmp_path / "a.vot").write_bytes(votable_bytes())
    (tmp_path / "b.xml").write_bytes(votable_bytes())
    (tmp_path / "c.json").write_text("{}")
    keys = [key for key, _source in resolve_inputs(tmp_path)]
    assert keys == ["a", "b"]


# --- Gaia tables through the generic loaders ------------------------------------------


def _dr3_flat(tmp_path: Path, suffix: str) -> Path:
    import gaia_fixtures as gf

    table = gf.dr3_flat_table(
        gf.source_columns(42, period=0.31, n_visits=20), reject_every=7
    )
    path = tmp_path / f"EPOCH_PHOTOMETRY-Gaia DR3 42{suffix}"
    table.write(path, format="votable" if suffix == ".xml" else None)
    return path


def _messages(record: list[warnings.WarningMessage]) -> list[str]:
    return [str(w.message) for w in record if issubclass(w.category, UserWarning)]


@pytest.mark.parametrize("suffix", [".xml", ".csv", ".ecsv"])
def test_generic_loaders_warn_on_a_gaia_epoch_photometry_table(
    tmp_path: Path, suffix: str
) -> None:
    path = _dr3_flat(tmp_path, suffix)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        pooled = cup.LightCurve.from_file(path)
    (message,) = _messages(record)  # the Gaia warning replaces the pooled-band one
    assert "Gaia epoch photometry" in message
    assert "read_gaia_epoch_photometry" in message
    assert "BJD(TCB) - 2455197.5" in message and "quality flags" in message
    assert "pooled into one curve" in message
    assert record[0].filename == __file__  # attributed to the caller
    with pytest.warns(UserWarning, match="read_gaia_epoch_photometry") as split:
        mb = cup.MultiBandLightCurve.from_file(path)
    assert not any("pooled" in m for m in _messages(split.list))
    assert mb.band_names == ("G", "BP", "RP")
    # The light curves are what they were: only the warning is new.
    explicit = cup.ColumnMap(time="time", value="flux", error="flux_error")
    with warnings.catch_warnings(record=True) as quiet:
        warnings.simplefilter("always")
        same = cup.LightCurve.from_file(path, columns=explicit)
    assert not any("Gaia" in m for m in _messages(quiet))
    assert np.array_equal(same.time, pooled.time)
    assert np.array_equal(same.value, pooled.value)
    assert np.array_equal(same.error, pooled.error)


def test_gaia_warning_on_tables_and_batches(tmp_path: Path) -> None:
    import gaia_fixtures as gf

    table = gf.dr3_flat_table(gf.source_columns(7, n_visits=15))
    for read in (
        cup.LightCurve.from_dataframe,
        cup.MultiBandLightCurve.from_dataframe,
        cup.to_input,
    ):
        with pytest.warns(UserWarning, match="read_gaia_epoch_photometry"):
            read(table)
        with pytest.warns(UserWarning, match="read_gaia_epoch_photometry"):
            read(table.to_pandas())
    folder = tmp_path / "lcs"
    folder.mkdir()
    table.write(folder / "EPOCH_PHOTOMETRY-Gaia DR3 7.xml", format="votable")
    with pytest.warns(UserWarning, match="read_gaia_epoch_photometry"):
        summary = cup.batch_periodograms(folder, "GLS", workers=0, backend="cpu")
    assert len(summary.rows) == 1


def test_ordinary_tables_get_no_gaia_warning() -> None:
    data = {"time": np.arange(10.0), "band": ["g", "r"] * 5, "mag": np.ones(10)}
    with pytest.warns(UserWarning) as record:
        cup.LightCurve.from_dataframe(data)
    assert not any("Gaia" in m for m in _messages(record.list))
    assert any("holds 2 labels" in m for m in _messages(record.list))


def test_gaia_astrometry_columns_warn_when_a_generic_read_resolves() -> None:
    names = (
        "centroid_pos_al", "centroid_pos_error_al", "scan_pos_angle",
        "parallax_factor_al", "obs_time_tcb", "time", "mag",
    )
    data = {name: np.arange(5.0) + 1.0 for name in names}
    with pytest.warns(UserWarning, match="read_gaia_epoch_astrometry"):
        cup.LightCurve.from_dataframe(data)


def test_an_epoch_astrometry_file_points_to_its_reader(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    import astrometry_fixtures as af
    from cuperiod.cli.app import app

    table, _ = af.dr4_epoch_astrometry(n_visits=6)
    path = tmp_path / "EPOCH_ASTROMETRY-Gaia DR4 1.xml"
    path.write_bytes(af.votable_bytes(table))
    for read in (cup.LightCurve.from_file, cup.MultiBandLightCurve.from_file):
        with pytest.raises(ColumnResolutionError) as caught:
            read(path)
        message = str(caught.value)
        assert "Gaia epoch astrometry" in message
        assert "read_gaia_epoch_astrometry" in message
        assert "astrometric_periodogram" in message
        assert "read_gaia_epoch_photometry" not in message
    result = CliRunner().invoke(app, ["run", str(path), "--backend", "cpu"])
    assert result.exit_code == 2
    assert "read_gaia_epoch_astrometry" in " ".join(result.output.split())


def test_from_wide_points_gaia_users_to_the_reader() -> None:
    doc = cup.MultiBandLightCurve.from_wide.__doc__ or ""
    assert "read_gaia_epoch_photometry" in doc
