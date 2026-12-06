"""Gaia epoch-photometry reader: the inputs it must take, and how it refuses the rest.

Regression tests for files and tables as users and services really produce them: CSVs
(array cells and booleans as text), astroquery's dictionaries, DataLink downloads of
several products, damaged or empty files, service error documents, column-trimmed and
hand-built tables.
"""

from __future__ import annotations

import bz2
import gzip
import io
import lzma
import re
import struct
import warnings
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pytest

import cuperiod as cup
import gaia_fixtures as gf
from cuperiod.core.errors import ColumnResolutionError, InsufficientDataError
from cuperiod.surveys import gaia
from cuperiod.surveys.gaia import (
    GAIA_MAXIMUM_FREQUENCY,
    iter_gaia_epoch_photometry,
    read_gaia_epoch_photometry,
)

SID = 4111834567779557376


@pytest.fixture(autouse=True)
def no_tables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No renormalisation tables, and the once-per-session note about them given."""
    gf.isolate_renormalisation(monkeypatch, tmp_path / "cache")
    monkeypatch.setattr(gaia, "_missing_tables_warned", True)


@pytest.fixture
def three() -> list[dict[str, np.ndarray]]:
    return [gf.source_columns(300 + i, seed=i) for i in range(3)]


def standard_bytes(columns: dict[str, np.ndarray]) -> bytes:
    buffer = io.BytesIO()
    gf.standard_votable(columns, buffer)
    return buffer.getvalue()


def datalink_name(source_id: int, product: str = "EPOCH_PHOTOMETRY") -> str:
    return f"{product}-Gaia DR4 {source_id}.xml"


def write_folder(folder: Path, sources: list[dict[str, np.ndarray]]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for src in sources:
        path = folder / datalink_name(int(src["source_id"][0]))
        path.write_bytes(standard_bytes(src))
    return folder


def ids(curves) -> list[int]:
    return [lc.meta["source_id"] for lc in curves]


def as_text_cells(table, fmt=None):
    """``table`` with its array cells written as CSV text."""
    from astropy.table import Table

    def default(value: float) -> str:
        return "null" if not np.isfinite(value) else repr(float(value))

    out = {}
    for name in table.colnames:
        column = table[name]
        if column.dtype == object or column.ndim == 2:
            write = fmt or default
            out[name] = [
                "[" + ", ".join(write(v) for v in np.asarray(cell, dtype=float)) + "]"
                for cell in column
            ]
        else:
            out[name] = list(column)
    return Table(out)


# --- CSV text (findings 0, 2, 21) -----------------------------------------------------


@pytest.mark.parametrize("brackets", ["[]", "()"])
def test_dr4_csv_with_ccd_flags_as_text(tmp_path: Path, brackets: str) -> None:
    from astropy.table import Table

    src = gf.source_columns(SID, seed=5)
    src["phot_ccd_proc_flags"][2, 10] = 1 << 6  # BP excluded by pre-filtering
    table = as_text_cells(gf.gaia_table([src]), fmt=lambda v: str(int(v)))
    if brackets == "()":
        table["phot_ccd_proc_flags"] = [
            cell.replace("[", "(").replace("]", ")")
            for cell in table["phot_ccd_proc_flags"]
        ]
    path = tmp_path / "EPOCH_PHOTOMETRY_DATAMODEL_GAIA.csv"
    table.write(path, format="ascii.csv")
    n = src["g_obs_time"].size
    for data in (path, Table.read(path, format="ascii.csv")):
        lc = read_gaia_epoch_photometry(data)
        assert {b: c.n for b, c in lc.bands.items()} == {"G": n, "BP": n, "RP": n}
        flagged = read_gaia_epoch_photometry(data, reject="photometry")
        assert flagged.bands["BP"].n == n - 1


def test_dr3_flat_csv_with_booleans_as_words(tmp_path: Path) -> None:
    src = gf.source_columns(SID, seed=3)
    n = src["g_obs_time"].size
    rejected = len(range(0, n, 4))
    path = tmp_path / "dr3.csv"
    gf.dr3_flat_table(src, reject_every=4).write(path, format="ascii.csv")
    assert "True" in path.read_text()
    lower = tmp_path / "lower.csv"
    lower.write_text(path.read_text().replace("True", "true").replace("False", "false"))
    for p in (path, lower):
        lc = read_gaia_epoch_photometry(p)
        assert {b: c.n for b, c in lc.bands.items()} == dict.fromkeys(
            ("G", "BP", "RP"), n - rejected
        )
        assert read_gaia_epoch_photometry(p, reject="photometry").bands["G"].n == n
    # A cell that is no flag at all is reported with its real column name.
    bad = tmp_path / "bad.csv"
    bad.write_text(path.read_text().replace(",False,", ",maybe,", 1))
    with pytest.raises(ColumnResolutionError, match="'rejected_by_photometry'"):
        read_gaia_epoch_photometry(bad, reject="photometry")


def test_dr3_array_csv_with_python_style_tokens(
    tmp_path: Path, three: list[dict[str, np.ndarray]]
) -> None:
    # pandas writes list cells Python's way: nan, True/False.
    table = gf.dr3_array_table(three[:2])
    table["bp_flux"][0][3] = np.nan
    table["variability_flag_g_reject"][1][:2] = True

    def python(value: float) -> str:
        return "nan" if not np.isfinite(value) else repr(float(value))

    text = as_text_cells(table, fmt=python)
    for band in ("g", "bp", "rp"):
        name = f"variability_flag_{band}_reject"
        text[name] = [
            "[" + ", ".join(str(bool(v)) for v in cell) + "]" for cell in table[name]
        ]
    path = tmp_path / "arrays.csv"
    text.write(path, format="ascii.csv")
    curves = list(iter_gaia_epoch_photometry(path))
    assert ids(curves) == [300, 301]
    n0, n1 = three[0]["g_obs_time"].size, three[1]["g_obs_time"].size
    assert curves[0].bands["BP"].n == n0 - 1
    assert curves[1].bands["G"].n == n1 - 2
    # Text that is not a number names its column.
    text["g_transit_mag"] = ["[np.float64(15.2)]", "[1.0]"]
    text.write(path, format="ascii.csv", overwrite=True)
    with pytest.raises(ColumnResolutionError, match="g_transit_mag"):
        list(iter_gaia_epoch_photometry(path))


# --- null, empty and mismatched array cells (finding 21) ------------------------------


def test_null_or_empty_array_cells_mean_an_unobserved_band(
    tmp_path: Path, three: list[dict[str, np.ndarray]]
) -> None:
    import pandas as pd
    import pyarrow as pa

    table = gf.dr3_array_table(three[:2])
    bp = [name for name in table.colnames if name.startswith("bp_")]

    # pandas: every BP cell None (no source has BP), flags included.
    frame = pd.DataFrame({name: list(table[name]) for name in table.colnames})
    for name in [*bp, "variability_flag_bp_reject"]:
        frame[name] = [None] * len(frame)
    assert [lc.band_names for lc in iter_gaia_epoch_photometry(frame)] == [
        ("G", "RP"), ("G", "RP")
    ]
    # The same with G, the band the layout is recognised by.
    frame = pd.DataFrame({name: list(table[name]) for name in table.colnames})
    for name in table.colnames:
        if name.startswith(("g_transit", "variability_flag_g")):
            frame[name] = [None] * len(frame)
    curves = list(iter_gaia_epoch_photometry(frame))
    assert ids(curves) == [300, 301]
    assert [lc.band_names for lc in curves] == [("BP", "RP"), ("BP", "RP")]

    # pyarrow: source 300's BP cells null, its BP flag cell kept.
    columns = {}
    for name in table.colnames:
        if table[name].dtype == object:
            cells = [list(map(float, cell)) for cell in table[name]]
            if name in bp:
                cells[0] = None
            columns[name] = pa.array(cells, type=pa.list_(pa.float64()))
        else:
            columns[name] = pa.array(np.asarray(table[name]))
    curves = list(iter_gaia_epoch_photometry(pa.table(columns)))
    assert [lc.band_names for lc in curves] == [("G", "RP"), ("G", "BP", "RP")]

    # CSV: "[]" cells.
    text = as_text_cells(table)
    for name in bp:
        text[name][0] = "[]"
    path = tmp_path / "empty-cells.csv"
    text.write(path, format="ascii.csv")
    curves = list(iter_gaia_epoch_photometry(path))
    assert [lc.band_names for lc in curves] == [("G", "RP"), ("G", "BP", "RP")]


def test_array_cells_of_different_lengths_are_named(
    three: list[dict[str, np.ndarray]]
) -> None:
    table = gf.dr3_array_table(three[:1])
    table["bp_flux"][0] = table["bp_flux"][0][:-1]
    with pytest.raises(ColumnResolutionError, match="'bp_flux'.*source 300"):
        read_gaia_epoch_photometry(table)


# --- warnings in the caller's loop (finding 3) ----------------------------------------


def test_warnings_in_the_callers_loop_are_not_swallowed(
    tmp_path: Path, three: list[dict[str, np.ndarray]]
) -> None:
    folder = write_folder(tmp_path / "files", three[:2])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for lc in iter_gaia_epoch_photometry(folder):
            warnings.warn(
                f"in the loop: {lc.meta['source_id']}", UserWarning, stacklevel=1
            )
        paused = iter_gaia_epoch_photometry(folder)
        next(paused)
        warnings.warn("while a reader is paused", UserWarning, stacklevel=1)
        assert all(entry[0] != "ignore" for entry in warnings.filters[:1])
        del paused
    messages = {str(w.message) for w in caught}
    assert {"in the loop: 300", "in the loop: 301", "while a reader is paused"} <= (
        messages
    )


# --- service status (finding 47) ------------------------------------------------------


ERROR_DOCUMENT = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n'
    b'<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">\n'
    b'<RESOURCE type="results">\n'
    b'<INFO name="QUERY_STATUS" value="ERROR">Service unavailable</INFO>\n'
    b"</RESOURCE>\n</VOTABLE>\n"
)


def test_a_service_error_document_is_reported(
    tmp_path: Path, three: list[dict[str, np.ndarray]]
) -> None:
    doc = tmp_path / datalink_name(999)
    doc.write_bytes(ERROR_DOCUMENT)
    with pytest.raises(ValueError, match="Service unavailable"):
        read_gaia_epoch_photometry(doc)
    folder = write_folder(tmp_path / "download", three)
    (folder / datalink_name(301)).write_bytes(ERROR_DOCUMENT)
    with pytest.raises(ValueError, match=r"301\.xml.*Service unavailable"):
        list(iter_gaia_epoch_photometry(folder))
    with pytest.warns(UserWarning, match="Service unavailable"):
        assert ids(iter_gaia_epoch_photometry(folder, on_error="warn")) == [300, 302]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ids(iter_gaia_epoch_photometry(folder, on_error="skip")) == [300, 302]


def test_a_result_cut_short_is_warned_about(
    tmp_path: Path, three: list[dict[str, np.ndarray]]
) -> None:
    data = standard_bytes(three[0]).replace(
        b"</RESOURCE>", b'<INFO name="QUERY_STATUS" value="OVERFLOW"/>\n</RESOURCE>'
    )
    path = tmp_path / datalink_name(300)
    path.write_bytes(data)
    with pytest.warns(UserWarning, match="OVERFLOW"):
        assert read_gaia_epoch_photometry(path).meta["source_id"] == 300


# --- unreadable members (finding 46) --------------------------------------------------


def test_an_unreadable_file_is_named_and_can_be_passed_over(
    tmp_path: Path, three: list[dict[str, np.ndarray]]
) -> None:
    folder = write_folder(tmp_path / "download", three)
    bad = folder / datalink_name(301)
    bad.write_bytes(bad.read_bytes()[: len(bad.read_bytes()) // 2])
    with pytest.raises(ValueError, match=re.escape(bad.name)):
        list(iter_gaia_epoch_photometry(folder))
    with pytest.raises(ValueError, match=re.escape(bad.name)):
        read_gaia_epoch_photometry(folder, source_id=302)
    with pytest.warns(UserWarning, match=re.escape(bad.name) + ".*cannot be read"):
        assert ids(iter_gaia_epoch_photometry(folder, on_error="warn")) == [300, 302]
    assert read_gaia_epoch_photometry(
        folder, source_id=302, on_error="skip"
    ).meta["source_id"] == 302
    with pytest.raises(ValueError, match="on_error"):
        read_gaia_epoch_photometry(folder, on_error="ignore")  # type: ignore[arg-type]

    # A zip member whose compressed stream is cut off.
    archive = tmp_path / "datalink.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for src in three:
            name = datalink_name(int(src["source_id"][0])) + ".gz"
            data = gzip.compress(standard_bytes(src))
            zf.writestr(name, data[:40] if "301" in name else data)
    member = re.escape("datalink.zip!" + datalink_name(301))
    with pytest.raises(ValueError, match=member):
        list(iter_gaia_epoch_photometry(archive))
    with pytest.warns(UserWarning, match="cannot be read"):
        assert ids(iter_gaia_epoch_photometry(archive, on_error="warn")) == [300, 302]


def corrupt_deflate(data: bytes, start: int, end: int, read) -> bytes:
    """``data`` with bytes of its deflate body ``data[start:end]`` flipped so that
    ``read`` of the result raises ``zlib.error`` (a corrupt stream, not a cut-off one
    or a bad checksum)."""
    for offset in range(start + 20, end - 20, 7):
        damaged = bytearray(data)
        for i in range(offset, offset + 20):
            damaged[i] ^= 0xFF
        try:
            read(bytes(damaged))
        except zlib.error:
            return bytes(damaged)
        except Exception:  # noqa: BLE001 - another failure: try elsewhere
            continue
    raise AssertionError("no flip found that makes a corrupt deflate stream")


def test_a_corrupt_compressed_stream_is_named_and_can_be_passed_over(
    tmp_path: Path, three: list[dict[str, np.ndarray]]
) -> None:
    # zlib.error, what gzip and zipfile raise for a damaged (not cut-off) deflate
    # body, derives from Exception alone: on_error must cover it all the same.
    gzipped = {
        int(src["source_id"][0]): gzip.compress(standard_bytes(src)) for src in three
    }
    damaged = gzipped[301]
    damaged = corrupt_deflate(damaged, 10, len(damaged) - 8, gzip.decompress)

    def write_zip(path: Path, members: dict[str, bytes], compression: int) -> Path:
        with zipfile.ZipFile(path, "w", compression=compression) as zf:
            for member, data in members.items():
                zf.writestr(member, data)
        return path

    # A .xml.gz file in a folder.
    folder = write_folder(tmp_path / "gz", [])
    for sid, data in gzipped.items():
        (folder / (datalink_name(sid) + ".gz")).write_bytes(
            damaged if sid == 301 else data
        )
    # A stored .xml.gz zip member (cuPeriod's own gzip.decompress inflates it).
    stored = write_zip(
        tmp_path / "stored.zip",
        {
            datalink_name(sid) + ".gz": damaged if sid == 301 else data
            for sid, data in gzipped.items()
        },
        zipfile.ZIP_STORED,
    )
    # A deflated zip member (zipfile inflates it).
    name = datalink_name(301)
    deflated = write_zip(
        tmp_path / "deflated.zip",
        {datalink_name(int(s["source_id"][0])): standard_bytes(s) for s in three},
        zipfile.ZIP_DEFLATED,
    )
    raw = deflated.read_bytes()
    with zipfile.ZipFile(deflated) as zf:
        info = zf.getinfo(name)
    # The data start after the 30-byte local header, its name and its extra field.
    offset = info.header_offset
    name_length, extra_length = struct.unpack("<HH", raw[offset + 26 : offset + 30])
    start = offset + 30 + name_length + extra_length

    def read_member(archive: bytes) -> bytes:
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            return zf.read(name)

    deflated.write_bytes(
        corrupt_deflate(raw, start, start + info.compress_size, read_member)
    )

    cases = [
        (folder, re.escape(name + ".gz")),
        (stored, re.escape(f"{stored.name}!{name}.gz")),
        (deflated, re.escape(f"{deflated.name}!{name}")),
    ]
    for source, bad in cases:
        with pytest.raises(ValueError, match=bad):
            list(iter_gaia_epoch_photometry(source))
        with pytest.warns(UserWarning, match=bad + ".*cannot be read"):
            curves = list(iter_gaia_epoch_photometry(source, on_error="warn"))
        assert ids(curves) == [300, 302]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            curves = list(iter_gaia_epoch_photometry(source, on_error="skip"))
        assert ids(curves) == [300, 302]


# --- zero rows (finding 54) -----------------------------------------------------------


def test_a_table_with_no_rows_holds_no_source(
    tmp_path: Path, three: list[dict[str, np.ndarray]]
) -> None:
    empty = gf.gaia_table(three[:1])[:0]
    for table in (empty, empty[[n for n in empty.colnames if n != "source_id"]]):
        assert list(iter_gaia_epoch_photometry(table)) == []
        with pytest.raises(InsufficientDataError, match="any source"):
            read_gaia_epoch_photometry(table)
    # A DATAMODEL_STANDARD file with no rows, among others in a folder.
    folder = write_folder(tmp_path / "download", [three[0], three[2]])
    columns = {name: values[:0] for name, values in three[1].items()}
    columns["source_id"] = three[1]["source_id"][:1]
    columns["solution_id"] = three[1]["solution_id"][:1]
    gf.standard_votable(columns, folder / datalink_name(301))
    assert ids(iter_gaia_epoch_photometry(folder)) == [300, 302]


# --- astroquery and source ids (findings 13, 15) --------------------------------------


def test_astroquery_votable_dictionary_of_table_elements(
    tmp_path: Path, three: list[dict[str, np.ndarray]]
) -> None:
    # Gaia.load_data's default (format="votable") keeps astropy's TableElement objects:
    # {file name: list(votable.parse(file).iter_tables())}.
    from astropy.io.votable import parse

    folder = write_folder(tmp_path / "download", three)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        files = {
            p.name: list(parse(str(p)).iter_tables()) for p in sorted(folder.iterdir())
        }
        element = parse(str(folder / datalink_name(302))).get_first_table()
    files[datalink_name(999)] = []  # astroquery's entry for a file with no table
    with pytest.warns(UserWarning, match="999"):
        curves = list(iter_gaia_epoch_photometry(files))
    assert ids(curves) == [300, 301, 302]
    assert curves[1].meta["source"] == datalink_name(301)
    assert read_gaia_epoch_photometry(element).meta["source_id"] == 302


def test_an_astroquery_dictionary_with_no_table_at_all() -> None:
    # Gaia.load_data for one source whose DataLink answer was an error document:
    # {file name: []}. It holds no source; it is not a table with file-name columns.
    one = {datalink_name(301): []}
    with (
        pytest.warns(UserWarning, match=re.escape(datalink_name(301))),
        pytest.raises(InsufficientDataError, match="any source"),
    ):
        read_gaia_epoch_photometry(one)
    two = {datalink_name(301): [], datalink_name(302, "EPOCH_PHOTOMETRY") + ".gz": []}
    with pytest.warns(UserWarning, match="astroquery found no table") as rec:
        assert list(iter_gaia_epoch_photometry(two)) == []
    assert len(rec) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert list(iter_gaia_epoch_photometry(two, on_error="skip")) == []
    # Mappings of columns stay mappings of columns, empty or not.
    for columns in ({}, {"g_obs_time": [], "g_mag": []}, {"time": [1.0], "mag": []}):
        assert not gaia._is_astroquery_dict(columns)


# --- where the readers' warnings point ------------------------------------------------


def test_the_readers_warnings_point_at_the_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, three: list[dict[str, np.ndarray]]
) -> None:
    # One warning is reached through call chains of different depths (read_ wraps
    # iter_, a list nests the walk, the astrometry reader shares it): each must name
    # the line that called the reader, not one inside cuPeriod.
    archive = tmp_path / "datalink.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(datalink_name(300), standard_bytes(three[0]))
        zf.writestr(datalink_name(300, "XP_SAMPLED"), votable_bytes(xp_table(300)))
        zf.writestr(datalink_name(301), b"<VOTABLE")
    dictionary = {datalink_name(300): [gf.gaia_table(three[:1])], datalink_name(9): []}
    calls = {
        "read_": lambda: read_gaia_epoch_photometry(archive, on_error="warn"),
        "iter_": lambda: list(iter_gaia_epoch_photometry(archive, on_error="warn")),
        "list": lambda: list(iter_gaia_epoch_photometry([archive], on_error="warn")),
        "nested list": lambda: list(
            iter_gaia_epoch_photometry([[archive]], on_error="warn")
        ),
        "astroquery": lambda: read_gaia_epoch_photometry(dictionary),
    }
    expected = {
        "not renormalised": "read as published, not renormalised",
        "unreadable": "cannot be read",
        "passed over": "other Gaia products",
        "no table": "astroquery found no table",
    }
    seen = set()
    for label, call in calls.items():
        monkeypatch.setattr(gaia, "_missing_tables_warned", False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call()
        assert caught, label
        for entry in caught:
            message = str(entry.message)
            assert entry.filename == __file__, (label, message)
            seen |= {key for key, text in expected.items() if text in message}
    assert seen == set(expected)


def test_source_id_from_a_datalink_file_name(
    tmp_path: Path, three: list[dict[str, np.ndarray]]
) -> None:
    # Table.read drops DATAMODEL_STANDARD's source_id PARAM; the file name keeps it.
    from astropy.table import Table

    folder = write_folder(tmp_path / "download", three)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tables = {
            p.name: [Table.read(p, format="votable")] for p in sorted(folder.iterdir())
        }
    curves = list(iter_gaia_epoch_photometry(tables))
    assert ids(curves) == [300, 301, 302]
    assert all(lc.meta["id"] == lc.meta["source_id"] for lc in curves)
    summary = cup.batch_periodograms(
        iter_gaia_epoch_photometry(tables), "GLS", workers=0, backend="cpu"
    )
    assert {row["key"] for row in summary.rows} == {"300", "301", "302"}
    # ECSV members of a zip, which hold no PARAM at all.
    archive = tmp_path / "ecsv.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name, (table,) in tables.items():
            buffer = io.StringIO()
            table.write(buffer, format="ascii.ecsv")
            zf.writestr(name.replace(".xml", ".ecsv"), buffer.getvalue())
    assert ids(iter_gaia_epoch_photometry(archive)) == [300, 301, 302]
    # A bare table has nothing to go by.
    bare = next(iter(tables.values()))[0]
    assert read_gaia_epoch_photometry(bare).meta.get("source_id") is None


# --- several DataLink products in one download (finding 24) ---------------------------


def astrometry_table(source_id: int):
    from astropy.table import Table

    return Table(
        {
            "source_id": [source_id] * 2,
            "obs_time_tcb": [1, 2],
            "centroid_pos_al": [0.1, 0.2],
            "centroid_pos_error_al": [0.1, 0.1],
            "scan_pos_angle": [0.5, 0.6],
            "parallax_factor_al": [0.3, 0.4],
        }
    )


def xp_table(source_id: int):
    from astropy.table import Table

    return Table(
        {"source_id": [source_id] * 3, "wavelength": [400.0, 500.0, 600.0],
         "flux": [1.0, 2.0, 3.0], "flux_error": [0.1, 0.1, 0.1]}
    )


def votable_bytes(table) -> bytes:
    buffer = io.BytesIO()
    table.write(buffer, format="votable")
    return buffer.getvalue()


def test_other_gaia_products_in_a_download_are_passed_over(
    tmp_path: Path, three: list[dict[str, np.ndarray]]
) -> None:
    others = {
        datalink_name(300, "EPOCH_ASTROMETRY"): astrometry_table(300),
        datalink_name(300, "XP_SAMPLED"): xp_table(300),
    }
    archive = tmp_path / "datalink.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for src in three:
            zf.writestr(datalink_name(int(src["source_id"][0])), standard_bytes(src))
        for name, table in others.items():
            zf.writestr(name, votable_bytes(table))
    with pytest.warns(UserWarning, match="other Gaia products") as rec:
        assert ids(iter_gaia_epoch_photometry(archive)) == [300, 301, 302]
    message = " ".join(str(w.message) for w in rec)
    assert "EPOCH_ASTROMETRY" in message and "XP_SAMPLED" in message

    # astroquery's dictionary and a folder, the same way.
    tables = {datalink_name(300): [gf.gaia_table(three[:1])]}
    tables.update({name: [table] for name, table in others.items()})
    with pytest.warns(UserWarning, match="other Gaia products"):
        assert ids(iter_gaia_epoch_photometry(tables)) == [300]
    folder = write_folder(tmp_path / "download", three[:1])
    for name, table in others.items():
        (folder / name).write_bytes(votable_bytes(table))
    with pytest.warns(UserWarning, match="other Gaia products"):
        assert ids(iter_gaia_epoch_photometry(folder)) == [300]

    # Given on its own, another product is still refused, and so is a non-Gaia table
    # in a folder.
    with pytest.raises(ColumnResolutionError, match="not Gaia epoch photometry"):
        read_gaia_epoch_photometry(xp_table(300))
    with pytest.raises(ColumnResolutionError, match="not Gaia epoch photometry"):
        read_gaia_epoch_photometry(folder / datalink_name(300, "EPOCH_ASTROMETRY"))
    (folder / "ztf.csv").write_text("mjd,mag\n1.0,15.0\n2.0,15.1\n")
    with pytest.raises(ColumnResolutionError, match="ztf.csv"):
        list(iter_gaia_epoch_photometry(folder))


# --- tables that are not Gaia's, or not whole (findings 19, 20, 22, 25) ---------------


def test_a_generic_time_band_mag_table_is_not_taken_for_gaia() -> None:
    ztf = {"time": [59000.1, 59001.2, 59002.3], "band": ["g", "r", "g"],
           "mag": [15.0, 15.1, 15.2]}
    with pytest.raises(ColumnResolutionError, match="Gaia's"):
        read_gaia_epoch_photometry(ztf)
    # The DR3 archive's flat table cut down to time/band/mag still reads.
    src = gf.source_columns(SID, seed=3)
    trimmed = gf.dr3_flat_table(src)["time", "band", "mag"]
    lc = read_gaia_epoch_photometry(trimmed)
    assert lc.band_names == ("G", "BP", "RP")
    assert lc.bands["G"].n == src["g_obs_time"].size


def test_a_source_id_given_once_labels_every_row() -> None:
    src = gf.source_columns(SID, seed=3)
    n = src["g_obs_time"].size
    for single in (SID, np.int64(SID), np.array([SID])):
        data = {**src, "source_id": single}
        g = read_gaia_epoch_photometry(data, bands="G")
        assert g.n == n and g.meta["source_id"] == SID
    with pytest.raises(ColumnResolutionError, match="'source_id' holds 37 values"):
        read_gaia_epoch_photometry({**src, "source_id": src["source_id"][:37]})
    with pytest.raises(ColumnResolutionError, match="'g_mag'"):
        read_gaia_epoch_photometry({**src, "g_mag": src["g_mag"][:-5]})


def test_identifier_columns_the_reader_does_not_use_may_have_gaps(
    three: list[dict[str, np.ndarray]]
) -> None:
    table = gf.gaia_table(three)
    table.remove_column("phot_ccd_proc_flags")
    frame = table.to_pandas()
    frame["transit_id"] = frame["transit_id"].astype(float)
    frame.loc[0, "transit_id"] = np.nan
    frame["solution_id"] = np.nan
    assert ids(iter_gaia_epoch_photometry(frame)) == [300, 301, 302]
    frame["source_id"] = frame["source_id"].astype(object)
    assert ids(iter_gaia_epoch_photometry(frame)) == [300, 301, 302]
    # A float source_id is still refused (neighbouring ids would merge), by name.
    frame["source_id"] = frame["source_id"].astype(float)
    with pytest.raises(ColumnResolutionError, match="'source_id'"):
        list(iter_gaia_epoch_photometry(frame))


def test_a_dr3_array_table_without_its_g_columns_is_still_dr3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, three: list[dict[str, np.ndarray]]
) -> None:
    # With DR4 tables at hand, so that a wrong DR4 label would apply them.
    archive = gf.write_coefficients(tmp_path / "coefficients")
    monkeypatch.setenv("CUPERIOD_GAIA_RENORMALISATION", str(archive))
    table = gf.dr3_array_table(three[:1])
    table["variability_flag_bp_reject"][0][:4] = True
    table.remove_columns(
        [n for n in table.colnames if n.startswith(("g_", "variability_flag_g"))]
    )
    n = three[0]["g_obs_time"].size
    lc = read_gaia_epoch_photometry(table, bands=("BP", "RP"))
    assert lc.meta["survey"] == "Gaia DR3"
    assert lc.meta["errors_renormalised"] is False
    assert lc.bands["BP"].n == n - 4 and lc.bands["RP"].n == n
    strict = read_gaia_epoch_photometry(table, bands=("BP",), reject="variability")
    assert strict.bands["BP"].n == n - 4


# --- compressed Parquet (finding 39) --------------------------------------------------


def test_compressed_parquet_files(
    tmp_path: Path, three: list[dict[str, np.ndarray]]
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = gf.gaia_table(three)
    arrow = pa.table(
        {name: list(table[name]) if table[name].ndim == 2 else np.asarray(table[name])
         for name in table.colnames}
    )
    buffer = io.BytesIO()
    pq.write_table(arrow, buffer)
    folder = tmp_path / "files"
    folder.mkdir()
    for suffix, compress in ((".gz", gzip.compress), (".bz2", bz2.compress),
                             (".xz", lzma.compress)):
        path = folder / f"many.parquet{suffix}"
        path.write_bytes(compress(buffer.getvalue()))
        assert ids(iter_gaia_epoch_photometry(path)) == [300, 301, 302]
    assert ids(iter_gaia_epoch_photometry(folder)) == [300, 301, 302] * 3


# --- the survey keys stay with each band (finding 8) ----------------------------------


def test_a_band_taken_out_keeps_the_survey_ceiling() -> None:
    lc = read_gaia_epoch_photometry(gf.gaia_table([gf.source_columns(300, seed=0)]))
    for band, curve in lc.bands.items():
        assert curve.meta["band"] == band
        assert curve.meta["survey"] == "Gaia DR4"
        assert curve.meta["source_id"] == 300
        assert curve.meta["default_maximum_frequency"] == GAIA_MAXIMUM_FREQUENCY
        assert curve.meta["errors_renormalised"] is False
    g = lc.bands["G"]
    pg = cup.periodogram(g, "GLS", backend="cpu")
    assert pg.frequency.max() == pytest.approx(GAIA_MAXIMUM_FREQUENCY, rel=1e-4)
    assert pg.best_period() == pytest.approx(0.5873, rel=1e-3)
    report = cup.alias_diagnostics(pg, g, backend="cpu")
    assert report.sampling == "gaia"


# --- DR3: the photometric processing's rejections ----------------------------------


def _band_times(lc: cup.MultiBandLightCurve, band: str) -> np.ndarray:
    return np.sort(lc.bands[band].time)


def test_dr3_flat_table_drops_photometry_rejections() -> None:
    columns = gf.source_columns(SID, n_visits=12)
    flagged = {"G": {0, 5}, "BP": {1}, "RP": {2, 3}}
    table = gf.dr3_flat_table(columns, photometry_reject=flagged)
    kept = read_gaia_epoch_photometry(table, reject="photometry", time="gaia")
    default = read_gaia_epoch_photometry(table, time="gaia")
    for band, prefix in (("G", "g"), ("BP", "bp"), ("RP", "rp")):
        times = columns[f"{prefix}_obs_time"]
        expected = np.sort(np.delete(times, sorted(flagged[band])))
        np.testing.assert_allclose(
            _band_times(kept, band), expected, rtol=0, atol=1e-9
        )
        # The default follows the variability flags, all clear here.
        assert default.bands[band].n == times.size


def test_dr3_array_table_drops_photometry_rejections() -> None:
    sources = [gf.source_columns(SID + i, seed=i, n_visits=12) for i in range(2)]
    flags = {f"af{k}": {0} for k in range(1, 9)}  # all of AF1-AF8: G rejected
    flags["af1"] = {0, 1}  # one AF CCD alone (transit 1): G kept
    flags["af9"] = {0, 2}  # AF9 alone (transit 2): G kept, row 4 has no AF9
    flags["bp"] = {3}
    flags["rp"] = {4}
    table = gf.dr3_array_table(sources, photometry_reject=flags)
    curves = list(iter_gaia_epoch_photometry(table, reject="photometry", time="gaia"))
    assert [lc.meta["source_id"] for lc in curves] == [SID, SID + 1]
    dropped = {"G": [0], "BP": [3], "RP": [4]}
    for lc, src in zip(curves, sources, strict=True):
        for band, prefix in (("G", "g"), ("BP", "bp"), ("RP", "rp")):
            expected = np.sort(np.delete(src[f"{prefix}_obs_time"], dropped[band]))
            np.testing.assert_allclose(
                _band_times(lc, band), expected, rtol=0, atol=1e-9
            )
    # The default follows the variability flags, all clear here.
    default = list(iter_gaia_epoch_photometry(table, time="gaia"))
    for lc, src in zip(default, sources, strict=True):
        n = src["g_obs_time"].size
        assert all(lc.bands[band].n == n for band in ("G", "BP", "RP"))


def test_dr3_array_table_without_photometry_flags_refuses_that_policy() -> None:
    table = gf.dr3_array_table([gf.source_columns(SID, n_visits=8)])
    with pytest.raises(ColumnResolutionError, match="photometry_flag_af1_reject"):
        read_gaia_epoch_photometry(table, reject="photometry")
