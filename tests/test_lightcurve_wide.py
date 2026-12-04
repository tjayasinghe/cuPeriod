"""Wide tables (one column set per band) and VOTable files in the generic loaders."""

from __future__ import annotations

import gzip
import io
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
