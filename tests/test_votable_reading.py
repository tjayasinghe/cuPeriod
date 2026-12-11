"""Reading VOTables (cuperiod.core.votable) in every reader that takes them.

Nothing is fetched: a ``<STREAM href>`` is refused in every spelling astropy would
follow, through the generic loaders, folder batches and project files (a local HTTP
server proves that no request arrives). Service status (QUERY_STATUS ERROR / OVERFLOW),
FIELD names over IDs, several TABLEs, compression and the folder-scan sniff.
"""

from __future__ import annotations

import bz2
import gzip
import http.server
import io
import json
import lzma
import threading
import warnings
import zlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import cuperiod as cup
from cuperiod.batch.io import resolve_inputs
from cuperiod.cli.app import app
from cuperiod.core.errors import CuPeriodError
from cuperiod.core.votable import (
    VOTableError,
    looks_like_votable,
    read_votable,
    table_from_element,
    votable_bytes,
)
from cuperiod.prewhiten.session import PreWhitenSession
from cuperiod.prewhiten.session.state import ProjectError

# --- documents ------------------------------------------------------------------------

N_ROWS = 40


def _rows() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.linspace(2459000.0, 2459030.0, N_ROWS)
    return t, 12.0 + 0.2 * np.sin(2 * np.pi * t / 0.7), np.full(N_ROWS, 0.01)


def _tabledata(t: np.ndarray, y: np.ndarray, e: np.ndarray) -> str:
    rows = "".join(
        f"<TR><TD>{a!r}</TD><TD>{b!r}</TD><TD>{c!r}</TD></TR>"
        for a, b, c in zip(t.tolist(), y.tolist(), e.tolist(), strict=True)
    )
    return f"<DATA><TABLEDATA>{rows}</TABLEDATA></DATA>"


def _fields(names: tuple[str, str, str], ids: tuple[str, ...] | None = None) -> str:
    out = []
    for k, name in enumerate(names):
        ident = f' ID="{ids[k]}"' if ids is not None else ""
        out.append(f'<FIELD{ident} name="{name}" datatype="double"/>')
    return "".join(out)


def votable(
    body: str,
    *,
    top: str = "",
    trailer: str = "",
    declaration: str = '<?xml version="1.0" encoding="utf-8"?>',
) -> str:
    return (
        f"{declaration}\n"
        '<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
        f"{top}<RESOURCE type=\"results\">{body}</RESOURCE>{trailer}</VOTABLE>"
    )


def light_curve_table(
    names: tuple[str, str, str] = ("hjd", "mag", "magerr"),
    ids: tuple[str, ...] | None = None,
    *,
    infos: str = "",
) -> str:
    t, y, e = _rows()
    return f"<TABLE>{_fields(names, ids)}{_tabledata(t, y, e)}{infos}</TABLE>"


def streamed(href: str, stream_tag: str | None = None) -> str:
    """A table whose data are a BINARY2 STREAM pointing at ``href``."""
    tag = stream_tag if stream_tag is not None else f'<STREAM href="{href}"/>'
    return votable(
        "<TABLE>"
        + _fields(("hjd", "mag", "magerr"))
        + f"<DATA><BINARY2>{tag}</BINARY2></DATA></TABLE>"
    )


def damaged_compressed() -> dict[str, bytes]:
    """VOTables whose compressed content is damaged, by file name.

    Each decompressor fails its own way: zlib.error (a corrupt deflate stream behind
    a valid gzip header), EOFError (gzip cut short), gzip.BadGzipFile (an OSError),
    lzma.LZMAError, and bz2's ValueError (cut short) or OSError (garbled).
    """
    good = votable(light_curve_table()).encode()
    gz = gzip.compress(good)
    xz = lzma.compress(good)
    bz = bz2.compress(good)
    return {
        "corrupt.xml.gz": gz[:10] + bytes(b ^ 0x5A for b in gz[10:-8]) + gz[-8:],
        "header-only.xml.gz": gz[:10] + b"\xff" * 50,
        "truncated.xml.gz": gz[: len(gz) // 2],
        "not-gzip.xml.gz": b"not gzip at all",
        "truncated.vot.xz": xz[:60],
        "truncated.vot.bz2": bz[:60],
        "garbled.votable.bz2": bz[:10] + b"\xff" * 40,
    }


# --- a server that must never be asked ------------------------------------------------


class _Recorder(http.server.BaseHTTPRequestHandler):
    hits: list[str]

    def do_GET(self) -> None:  # noqa: N802 - the http.server hook's name
        self.hits.append(self.path)
        self.send_response(404)
        self.end_headers()

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[tuple[str, list[str]]]:
    """``(base_url, hits)`` of a local HTTP server that records every request."""
    hits: list[str] = []
    handler = type("Handler", (_Recorder,), {"hits": hits})
    httpd = http.server.HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}", hits
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(5)


def _probe_server(base: str, hits: list[str]) -> None:
    """The server does answer (so an empty ``hits`` means no request was made)."""
    import urllib.error
    import urllib.request

    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(f"{base}/probe", timeout=5)  # noqa: S310 - local
    assert hits == ["/probe"]
    hits.clear()


# --- external data --------------------------------------------------------------------


def _hostile_documents(base: str, outside: Path) -> dict[str, bytes]:
    """Every spelling of a STREAM href astropy would follow."""
    url = f"{base}/beacon"
    plain = streamed(url).encode()
    return {
        "http": plain,
        "https": streamed("https://127.0.0.1:1/x").encode(),
        "file-url": streamed(outside.as_uri()).encode(),
        "unsupported-scheme": streamed("ssh://example.invalid/x").encode(),
        # A ">" inside an attribute value before href is legal XML.
        "angle-in-attribute": streamed(
            url, f'<STREAM type="loc>x" href="{url}/gt"/>'
        ).encode(),
        "namespace-prefix": streamed(
            url, f'<vo:STREAM xmlns:vo="urn:x" href="{url}/ns"/>'
        ).encode(),
        "line-breaks": streamed(url, f'<STREAM\n  href\n  =\n "{url}/nl"/>').encode(),
        # gzip content under a plain .xml name: astropy looks through it by magic.
        "gzip-content": gzip.compress(plain),
        "utf-16": streamed(url)
        .replace('encoding="utf-8"', 'encoding="utf-16"')
        .encode("utf-16"),
        "fits-element": votable(
            "<TABLE>"
            + _fields(("hjd", "mag", "magerr"))
            + f'<DATA><FITS extnum="1"><STREAM href="{url}/fits"/></FITS></DATA>'
            + "</TABLE>"
        ).encode(),
        # expat expands internal entities and applies DTD attribute defaults, and
        # astropy follows the href either gives.
        "internal-entity": (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            f"<!DOCTYPE VOTABLE [<!ENTITY s '<STREAM href=\"{url}/entity\"/>'>]>\n"
            + streamed(url, "&s;").split("\n", 1)[1]
        ).encode(),
        "dtd-default-href": (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            f'<!DOCTYPE VOTABLE [<!ATTLIST STREAM href CDATA "{url}/default">]>\n'
            + streamed(url, "<STREAM/>").split("\n", 1)[1]
        ).encode(),
    }


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    """A real file outside the light curve's folder that a file:// href could read."""
    folder = tmp_path / "outside"
    folder.mkdir()
    path = folder / "outside.bin"
    path.write_bytes(b"\x00" * 64)
    return path


def test_read_votable_refuses_every_external_stream(
    server: tuple[str, list[str]], outside: Path, tmp_path: Path
) -> None:
    base, hits = server
    _probe_server(base, hits)
    for label, data in _hostile_documents(base, outside).items():
        with pytest.raises(VOTableError, match="refers to its data by URL"):
            read_votable(data, origin=label)
        path = tmp_path / f"{label}.xml"
        path.write_bytes(data)
        with pytest.raises(VOTableError, match="refers to its data by URL"):
            cup.LightCurve.from_file(path)
        with pytest.raises(VOTableError, match="refers to its data by URL"):
            cup.MultiBandLightCurve.from_file(path, band_column="band")
    assert hits == []
    # The refusal is a ValueError and a CuPeriodError (the CLI reports it cleanly).
    assert issubclass(VOTableError, ValueError)
    assert issubclass(VOTableError, CuPeriodError)


@pytest.mark.parametrize("suffix", [".xml.gz", ".vot.bz2", ".votable.xz"])
def test_compressed_files_are_checked_after_decompression(
    server: tuple[str, list[str]], tmp_path: Path, suffix: str
) -> None:
    base, hits = server
    data = streamed(f"{base}/compressed").encode()
    compress = {".gz": gzip.compress, ".bz2": bz2.compress, ".xz": lzma.compress}
    path = tmp_path / f"star{suffix}"
    path.write_bytes(compress[Path(suffix).suffix](data))
    with pytest.raises(VOTableError, match="refers to its data"):
        cup.LightCurve.from_file(path)
    # Compressed twice (gzip content inside .gz): still seen.
    twice = tmp_path / "twice.xml.gz"
    twice.write_bytes(gzip.compress(gzip.compress(data)))
    with pytest.raises(VOTableError, match="refers to its data"):
        cup.LightCurve.from_file(twice)
    assert hits == []


def test_a_folder_batch_fetches_nothing(
    server: tuple[str, list[str]], tmp_path: Path
) -> None:
    base, hits = server
    (tmp_path / "good.xml").write_text(votable(light_curve_table()), encoding="utf-8")
    (tmp_path / "beacon.vot").write_bytes(streamed(f"{base}/batch").encode())
    summary = cup.batch_periodograms(tmp_path, "GLS", workers=0, backend="cpu")
    assert [row["key"] for row in summary.rows] == ["good"]
    assert len(summary.errors) == 1
    key, message = summary.errors[0]
    assert key == "beacon" and "refers to its data by URL" in message
    assert hits == []


def _referenced_project(folder: Path) -> Path:
    """A project that references ``star.csv`` in ``folder`` (reference mode)."""
    t, y, e = _rows()
    csv = folder / "star.csv"
    csv.write_text(
        "hjd,mag,magerr\n"
        + "\n".join(
            f"{a!r},{b!r},{c!r}"
            for a, b, c in zip(t.tolist(), y.tolist(), e.tolist(), strict=True)
        ),
        encoding="utf-8",
    )
    session = PreWhitenSession(
        cup.LightCurve.from_file(csv),
        settings=cup.PreWhitenSettings(backend="numpy", max_frequencies=1),
    )
    path = folder / "p.cupw.json"
    session.save(path, embed_data="never")
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["data"]["mode"] == "reference" and doc["data"]["path"] == "star.csv"
    return path


def _point_project_at(project_file: Path, name: str) -> None:
    doc = json.loads(project_file.read_text(encoding="utf-8"))
    doc["data"]["path"] = name
    project_file.write_text(json.dumps(doc), encoding="utf-8")


@pytest.mark.parametrize(
    "label",
    [
        "http",
        "file-url",
        "unsupported-scheme",
        "angle-in-attribute",
        "gzip-content",
        "utf-16",
    ],
)
def test_a_shared_project_cannot_make_load_fetch_or_read_elsewhere(
    server: tuple[str, list[str]], outside: Path, tmp_path: Path, label: str
) -> None:
    base, hits = server
    folder = tmp_path / "project"
    folder.mkdir()
    project_file = _referenced_project(folder)
    (folder / "star.xml").write_bytes(_hostile_documents(base, outside)[label])
    _point_project_at(project_file, "star.xml")
    with pytest.raises(ProjectError, match="refers to its data by URL"):
        PreWhitenSession.load(project_file)
    with pytest.raises(ProjectError):
        PreWhitenSession.load(project_file, allow_modified_data=True)
    assert hits == []


def test_unreadable_votable_features_surface_as_project_errors(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "project"
    folder.mkdir()
    project_file = _referenced_project(folder)
    fields = _fields(("hjd", "mag", "magerr"))
    # astropy raises NotImplementedError (PARQUET without a STREAM) and
    # UnboundLocalError (FITS without a STREAM) for these: neither may escape load().
    documents = {
        "parquet.xml": votable(
            f'<TABLE>{fields}<DATA><PARQUET type="VOTable-remote-file"></PARQUET>'
            "</DATA></TABLE>"
        ).replace('version="1.4"', 'version="1.5"'),
        "fits.xml": votable(
            f'<TABLE>{fields}<DATA><FITS extnum="1"></FITS></DATA></TABLE>'
        ),
    }
    for name, text in documents.items():
        (folder / name).write_text(text, encoding="utf-8")
        with pytest.raises(VOTableError, match="not a readable VOTable"):
            cup.LightCurve.from_file(folder / name)
        _point_project_at(project_file, name)
        with pytest.raises(ProjectError, match="not a readable VOTable"):
            PreWhitenSession.load(project_file)


def test_a_reader_not_implemented_error_becomes_a_project_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_file = _referenced_project(tmp_path)

    def unsupported(*args: object, **kwargs: object) -> None:
        raise NotImplementedError("a feature this reader does not support")

    monkeypatch.setattr(cup.LightCurve, "from_file", unsupported)
    with pytest.raises(ProjectError, match="does not support"):
        PreWhitenSession.load(project_file)


@pytest.mark.parametrize("name", sorted(damaged_compressed()))
def test_a_damaged_compressed_votable_is_a_project_error(
    tmp_path: Path, name: str
) -> None:
    # The decompression ran outside read_votable's guard, so zlib.error, EOFError and
    # lzma.LZMAError escaped load() instead of becoming a ProjectError.
    project_file = _referenced_project(tmp_path)
    (tmp_path / name).write_bytes(damaged_compressed()[name])
    _point_project_at(project_file, name)
    with pytest.raises(ProjectError, match="damaged or cut short"):
        PreWhitenSession.load(project_file)


def test_other_damaged_compressed_data_are_project_errors(tmp_path: Path) -> None:
    from astropy.table import Table

    t, y, e = _rows()
    text = io.StringIO()
    Table({"hjd": t, "mag": y, "magerr": e}).write(text, format="ascii.ecsv")
    gz = gzip.compress(text.getvalue().encode())
    project_file = _referenced_project(tmp_path)
    # astropy's ASCII and FITS readers let the decompressor's own error through.
    for name, data in {
        "corrupt.ecsv.gz": gz[:10] + bytes(b ^ 0x5A for b in gz[10:-8]) + gz[-8:],
        "truncated.ecsv.gz": gz[: len(gz) // 2],
    }.items():
        (tmp_path / name).write_bytes(data)
        _point_project_at(project_file, name)
        with pytest.raises(ProjectError):
            PreWhitenSession.load(project_file)


@pytest.mark.parametrize(
    "error",
    [
        zlib.error("Error -3 while decompressing data"),
        EOFError("Compressed file ended before the end-of-stream marker"),
        lzma.LZMAError("Input format not supported by decoder"),
    ],
    ids=["zlib", "eof", "lzma"],
)
def test_a_reader_decompression_error_becomes_a_project_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    project_file = _referenced_project(tmp_path)

    def damaged(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(cup.LightCurve, "from_file", damaged)
    with pytest.raises(ProjectError, match=str(error)):
        PreWhitenSession.load(project_file)


def test_inline_binary_data_still_read() -> None:
    from astropy.io.votable import from_table
    from astropy.table import Table

    t, y, e = _rows()
    vot = from_table(Table({"hjd": t, "mag": y, "magerr": e}))
    for fmt in ("binary", "binary2"):
        vot.get_first_table().format = fmt
        buffer = io.BytesIO()
        vot.to_xml(buffer)
        assert b"<STREAM" in buffer.getvalue()
        (only,) = read_votable(buffer.getvalue())
        assert np.array_equal(np.asarray(only.table["hjd"]), t)


# --- what the service said ------------------------------------------------------------


def test_a_service_error_document_raises_its_message(tmp_path: Path) -> None:
    path = tmp_path / "error.xml"
    path.write_text(
        votable(
            '<INFO name="QUERY_STATUS" value="ERROR">Cannot parse query: service '
            "unavailable</INFO>"
        ),
        encoding="utf-8",
    )
    for read in (cup.LightCurve.from_file, cup.MultiBandLightCurve.from_file):
        with pytest.raises(
            VOTableError, match="service reported an error: Cannot parse query"
        ):
            read(path)
    # The CLI reports it as an error message, not a traceback.
    result = CliRunner().invoke(app, ["run", str(path), "--backend", "cpu"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "Cannot parse query" in result.output


def test_a_votable_without_a_table(tmp_path: Path) -> None:
    path = tmp_path / "empty.xml"
    path.write_text(votable('<INFO name="QUERY_STATUS" value="OK"/>'), encoding="utf-8")
    assert read_votable(path) == []
    with pytest.raises(VOTableError, match="holds no table"):
        cup.LightCurve.from_file(path)
    result = CliRunner().invoke(app, ["run", str(path), "--backend", "cpu"])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)


@pytest.mark.parametrize(
    "placement",
    ["resource-after-table", "table-after-data", "votable-after-resource"],
)
def test_overflow_is_read_with_a_warning(tmp_path: Path, placement: str) -> None:
    ok = '<INFO name="QUERY_STATUS" value="OK"/>'
    overflow = '<INFO name="QUERY_STATUS" value="OVERFLOW">truncated at 40</INFO>'
    if placement == "resource-after-table":
        # DALI's placement: OK before the table, OVERFLOW after it.
        text = votable(ok + light_curve_table() + overflow)
    elif placement == "table-after-data":
        text = votable(light_curve_table(infos=overflow))
    else:
        text = votable(light_curve_table(), trailer=overflow)
    path = tmp_path / "overflow.xml"
    path.write_text(text, encoding="utf-8")
    with pytest.warns(UserWarning, match="cut this result short"):
        lc = cup.LightCurve.from_file(path)
    assert lc.n == N_ROWS


def test_an_ok_status_is_silent(tmp_path: Path) -> None:
    path = tmp_path / "ok.xml"
    path.write_text(
        votable('<INFO name="QUERY_STATUS" value="OK"/>' + light_curve_table()),
        encoding="utf-8",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert cup.LightCurve.from_file(path).n == N_ROWS


def test_malformed_files_name_the_file(tmp_path: Path) -> None:
    for name, data in {
        "truncated.xml": b"<VOTABLE><RESOURCE>",
        "manifest.xml": b"<manifest><file name='a.csv'/></manifest>",
    }.items():
        path = tmp_path / name
        path.write_bytes(data)
        with pytest.raises(VOTableError, match=name):
            cup.LightCurve.from_file(path)


# --- columns and tables ---------------------------------------------------------------


def test_columns_are_named_by_field_name_not_id(tmp_path: Path) -> None:
    path = tmp_path / "ids.xml"
    path.write_text(
        votable(light_curve_table(("mjd", "mag", "mag_err"), ("col1", "col2", "col3"))),
        encoding="utf-8",
    )
    lc = cup.LightCurve.from_file(path)  # auto-detected by name
    assert lc.n == N_ROWS and lc.error is not None
    pinned = cup.LightCurve.from_file(
        path, columns=cup.ColumnMap(time="mjd", value="mag", error="mag_err")
    )
    assert np.array_equal(pinned.value, lc.value)


@pytest.mark.filterwarnings("ignore:.*Implicitly generating an ID")  # the writer
def test_names_that_are_not_xml_ids_survive(tmp_path: Path) -> None:
    from astropy.table import Table

    t, y, e = _rows()
    table = Table({"BJD (TDB)": t, "V mag": y, "V mag err": e, "Δmag": y - 12.0})
    path = tmp_path / "astropy.xml"
    table.write(path, format="votable")
    (only,) = read_votable(path)
    assert only.table.colnames == ["BJD (TDB)", "V mag", "V mag err", "Δmag"]
    lc = cup.LightCurve.from_file(
        path, columns=cup.ColumnMap(time="BJD (TDB)", value="V mag", error="V mag err")
    )
    assert lc.n == N_ROWS
    # A FIELD without an ID whose name is no valid XML ID.
    no_id = tmp_path / "noid.xml"
    no_id.write_text(
        votable(light_curve_table(("HJD-2450000", "(B-V)", "2MASS_J"))),
        encoding="utf-8",
    )
    (only,) = read_votable(no_id)
    assert only.table.colnames == ["HJD-2450000", "(B-V)", "2MASS_J"]


def test_repeated_names_are_made_unique(tmp_path: Path) -> None:
    path = tmp_path / "dup.xml"
    text = votable(light_curve_table(("time", "mag", "mag")))
    path.write_text(text, encoding="utf-8")
    (only,) = read_votable(path)
    assert only.table.colnames == ["time", "mag", "mag2"]


def test_multiband_votable_with_ids_splits_and_warns_when_pooled(
    tmp_path: Path,
) -> None:
    t, y, e = _rows()
    bands = ["g", "r"] * (N_ROWS // 2)
    rows = "".join(
        f"<TR><TD>{a!r}</TD><TD>{b!r}</TD><TD>{c!r}</TD><TD>{f}</TD></TR>"
        for a, b, c, f in zip(t.tolist(), y.tolist(), e.tolist(), bands, strict=True)
    )
    path = tmp_path / "mb.xml"
    path.write_text(
        votable(
            '<TABLE><FIELD ID="c1" name="mjd" datatype="double"/>'
            '<FIELD ID="c2" name="mag" datatype="double"/>'
            '<FIELD ID="c3" name="magerr" datatype="double"/>'
            '<FIELD ID="c4" name="filter" datatype="char" arraysize="*"/>'
            f"<DATA><TABLEDATA>{rows}</TABLEDATA></DATA></TABLE>"
        ),
        encoding="utf-8",
    )
    mb = cup.MultiBandLightCurve.from_file(path)
    assert mb.band_names == ("g", "r")
    with pytest.warns(UserWarning, match="band column 'filter' holds 2 labels"):
        cup.LightCurve.from_file(
            path, columns=cup.ColumnMap(time="mjd", value="mag", error="magerr")
        )


def test_the_first_of_several_tables_is_read(tmp_path: Path) -> None:
    stars = (
        '<TABLE name="stars"><PARAM name="kind" datatype="char" arraysize="*" '
        'value="catalogue"/><FIELD name="Name" datatype="char" arraysize="*"/>'
        "<DATA><TABLEDATA><TR><TD>V1</TD></TR></TABLEDATA></DATA></TABLE>"
    )
    one_resource = votable(light_curve_table() + stars)
    two_resources = votable(
        light_curve_table(), trailer=f'<RESOURCE type="meta">{stars}</RESOURCE>'
    )
    for k, text in enumerate((one_resource, two_resources)):
        path = tmp_path / f"several{k}.vot"
        path.write_text(text, encoding="utf-8")
        assert cup.LightCurve.from_file(path).n == N_ROWS
        mb_path = tmp_path / f"several{k}_mb.vot"
        mb_path.write_text(text, encoding="utf-8")
        with pytest.raises(cup.ColumnResolutionError, match="band column"):
            cup.MultiBandLightCurve.from_file(mb_path)  # read, then no band column
        tables = read_votable(path)
        assert [len(item.table) for item in tables] == [N_ROWS, 1]
        assert tables[1].params == {"kind": "catalogue"}


def test_params_are_inherited_and_overridden() -> None:
    text = votable(
        '<PARAM name="level" datatype="char" arraysize="*" value="resource"/>'
        '<PARAM name="source_id" datatype="long" value="7"/>'
        + light_curve_table().replace(
            "<TABLE>",
            '<TABLE><PARAM name="level" datatype="char" arraysize="*" value="table"/>',
        ),
        top='<PARAM name="file" datatype="char" arraysize="*" value="top"/>',
    )
    (only,) = read_votable(text.encode())
    assert only.params == {"file": "top", "level": "table", "source_id": 7}


def test_table_from_element_keeps_names_and_params() -> None:
    from astropy.io.votable import parse

    text = votable(
        light_curve_table(("mjd", "mag", "magerr"), ("a", "b", "c")).replace(
            "<TABLE>", '<TABLE><PARAM name="source_id" datatype="long" value="9"/>'
        )
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        element = parse(io.BytesIO(text.encode())).get_first_table()
    item = table_from_element(element, {"origin": "x"})
    assert item.table.colnames == ["mjd", "mag", "magerr"]
    assert item.params == {"origin": "x", "source_id": 9}


@pytest.mark.parametrize("suffix", [".xml.gz", ".xml.bz2", ".vot.xz"])
def test_compressed_votables(tmp_path: Path, suffix: str) -> None:
    data = votable(light_curve_table()).encode()
    compress = {".gz": gzip.compress, ".bz2": bz2.compress, ".xz": lzma.compress}
    path = tmp_path / f"star{suffix}"
    path.write_bytes(compress[Path(suffix).suffix](data))
    assert cup.LightCurve.from_file(path).n == N_ROWS
    assert looks_like_votable(path)


@pytest.mark.parametrize("name", sorted(damaged_compressed()))
def test_damaged_compressed_votables_are_votable_errors(
    tmp_path: Path, name: str
) -> None:
    path = tmp_path / name
    path.write_bytes(damaged_compressed()[name])
    for read in (
        read_votable,
        votable_bytes,
        cup.LightCurve.from_file,
        cup.MultiBandLightCurve.from_file,
    ):
        with pytest.raises(VOTableError, match="damaged or cut short") as caught:
            read(path)
        assert name in str(caught.value)
    # The CLI reports it as an error message, not a traceback.
    result = CliRunner().invoke(app, ["run", str(path), "--backend", "cpu"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)


def test_a_file_that_cannot_be_read_stays_an_os_error(tmp_path: Path) -> None:
    for read in (read_votable, votable_bytes):
        with pytest.raises(FileNotFoundError):
            read(tmp_path / "missing.xml.gz")


# --- telling a VOTable from other XML -------------------------------------------------


def test_looks_like_votable(tmp_path: Path) -> None:
    table = light_curve_table()
    cases = {
        "plain.xml": votable(table).encode(),
        "bom.xml": b"\xef\xbb\xbf" + votable(table).encode(),
        "no-declaration.xml": votable(table, declaration="").encode(),
        # astropy writes a comment before the root; VizieR a stylesheet instruction.
        "comment.xml": votable(
            table,
            declaration='<?xml version="1.0"?>\n<!-- Produced with astropy -->\n'
            '<?xml-stylesheet type="text/xsl" href="x.xsl"?>',
        ).encode(),
        "prefixed.xml": (
            b'<?xml version="1.0"?><vo:VOTABLE xmlns:vo="urn:x"><vo:RESOURCE/>'
            b"</vo:VOTABLE>"
        ),
        "utf16.xml": votable(table)
        .replace('encoding="utf-8"', 'encoding="utf-16"')
        .encode("utf-16"),
    }
    for name, data in cases.items():
        path = tmp_path / name
        path.write_bytes(data)
        assert looks_like_votable(path), name
    others = {
        "manifest.xml": (
            b'<?xml version="1.0"?><manifest><file name="a.csv"/></manifest>'
        ),
        "text.xml": b"time,mag\n1,2\n",
        "empty.xml": b"",
        "binary.xml": bytes(range(256)),
        "fake.xml.gz": b"not gzip at all",
    }
    for name, data in others.items():
        path = tmp_path / name
        path.write_bytes(data)
        assert not looks_like_votable(path), name
    (tmp_path / "folder.xml").mkdir()
    assert not looks_like_votable(tmp_path / "folder.xml")
    assert not looks_like_votable(tmp_path / "missing.xml")


def test_folder_scans_take_only_xml_files_that_are_votables(tmp_path: Path) -> None:
    from astropy.table import Table

    t, y, e = _rows()
    Table({"hjd": t, "mag": y, "magerr": e}).write(
        tmp_path / "astropy.xml", format="votable"
    )
    compressed = gzip.compress(votable(light_curve_table()).encode())
    (tmp_path / "star.xml.gz").write_bytes(compressed)
    (tmp_path / "download_manifest.xml").write_text(
        '<manifest><file name="star.csv"/></manifest>', encoding="utf-8"
    )
    # .vot and .votable are taken by name, as before.
    (tmp_path / "named.vot").write_text("not even XML", encoding="utf-8")
    keys = [key for key, _source in resolve_inputs(tmp_path)]
    assert keys == ["astropy", "named", "star.xml"]
    # An explicit path is not sniffed: whoever names a file means it.
    explicit = [key for key, _ in resolve_inputs(tmp_path / "download_manifest.xml")]
    assert explicit == ["download_manifest"]
    summary = cup.batch_periodograms(
        tmp_path / "*.xml*", "GLS", workers=0, backend="cpu"
    )
    assert {row["key"] for row in summary.rows} == {"astropy", "star.xml"}
    assert [key for key, _ in summary.errors] == ["download_manifest"]
    folder = cup.batch_periodograms(tmp_path, "GLS", workers=0, backend="cpu")
    assert "download_manifest" not in [key for key, _ in folder.errors]


def test_a_damaged_xml_file_does_not_stop_a_folder_scan(tmp_path: Path) -> None:
    # The sniff let zlib.error through (a corrupt deflate stream, and a plain .xml
    # whose bytes start with the gzip magic, which astropy looks through), so one
    # such file made the whole folder's scan raise.
    t, y, e = _rows()
    (tmp_path / "a_star.csv").write_text(
        "hjd,mag,magerr\n"
        + "\n".join(
            f"{a!r},{b!r},{c!r}"
            for a, b, c in zip(t.tolist(), y.tolist(), e.tolist(), strict=True)
        ),
        encoding="utf-8",
    )
    (tmp_path / "b_star.xml").write_text(
        votable(light_curve_table()), encoding="utf-8"
    )
    gz = gzip.compress(votable(light_curve_table()).encode())
    damaged = {
        "corrupt.xml.gz": damaged_compressed()["corrupt.xml.gz"],
        "header-only.xml.gz": damaged_compressed()["header-only.xml.gz"],
        "truncated.xml.gz": damaged_compressed()["truncated.xml.gz"],
        "notes.xml": gz[:10] + b"\xff" * 40,
    }
    for name, data in damaged.items():
        (tmp_path / name).write_bytes(data)
        assert not looks_like_votable(tmp_path / name), name
    assert [key for key, _ in resolve_inputs(tmp_path)] == ["a_star", "b_star"]
    summary = cup.batch_periodograms(tmp_path, "GLS", workers=0, backend="cpu")
    assert {row["key"] for row in summary.rows} == {"a_star", "b_star"}
    assert summary.errors == []


# --- reading only some columns ------------------------------------------------------


def _wide_votable(fmt: str) -> tuple[bytes, dict[str, np.ndarray]]:
    from astropy.io.votable import from_table
    from astropy.table import Table

    t, y, e = _rows()
    columns = {"hjd": t, "Mag": y, "magerr": e, "flag": np.arange(N_ROWS) % 3}
    vot = from_table(Table(columns))
    vot.get_first_table().format = fmt
    buffer = io.BytesIO()
    vot.to_xml(buffer)
    return buffer.getvalue(), columns


@pytest.mark.parametrize("fmt", ["tabledata", "binary", "binary2"])
def test_columns_reads_only_the_named_fields(fmt: str) -> None:
    data, columns = _wide_votable(fmt)
    (whole,) = read_votable(data)
    assert whole.table.colnames == ["hjd", "Mag", "magerr", "flag"]
    # Names compare without case and keep the file's order; others are not decoded.
    (narrow,) = read_votable(data, columns=["MAGERR", "hjd", "absent"])
    assert narrow.table.colnames == ["hjd", "magerr"]
    for name in narrow.table.colnames:
        assert np.array_equal(np.asarray(narrow.table[name]), columns[name])
    # A function chooses from the table's FIELD names.
    seen: list[list[str]] = []

    def choose(names):
        seen.append(list(names))
        return [n for n in names if n.lower().startswith("mag")]

    (chosen,) = read_votable(data, columns=choose)
    assert seen == [["hjd", "Mag", "magerr", "flag"]]
    assert chosen.table.colnames == ["Mag", "magerr"]
    # None from the function, or no name that is there: every column.
    assert read_votable(data, columns=lambda names: None)[0].table.colnames == [
        "hjd", "Mag", "magerr", "flag"
    ]
    assert len(read_votable(data, columns=["absent"])[0].table.colnames) == 4


def test_columns_leaves_files_of_several_tables_whole(tmp_path: Path) -> None:
    stars = (
        '<TABLE name="stars"><FIELD name="hjd" datatype="char" arraysize="*"/>'
        "<DATA><TABLEDATA><TR><TD>V1</TD></TR></TABLEDATA></DATA></TABLE>"
    )
    path = tmp_path / "two.vot"
    path.write_text(votable(light_curve_table() + stars), encoding="utf-8")
    tables = read_votable(path, columns=["hjd"])
    assert [item.table.colnames for item in tables] == [
        ["hjd", "mag", "magerr"], ["hjd"]
    ]


def test_columns_still_refuses_external_data() -> None:
    with pytest.raises(VOTableError, match="STREAM href"):
        read_votable(streamed("http://127.0.0.1:9/x").encode(), columns=["hjd"])


@pytest.mark.parametrize(
    "stray",
    [
        '<GROUP name="g"><FIELD name="note" datatype="int"/></GROUP>',
        '<field name="note" datatype="int"/>',
        '<PARAM name="p" datatype="int" value="1"><FIELD name="note" datatype="int"/>'
        "</PARAM>",
        '<INFO name="i" value="v"><FIELD name="note" datatype="int"/></INFO>',
    ],
    ids=["group", "lower-case", "in-param", "in-info"],
)
def test_columns_counts_only_the_fields_astropy_registers(stray: str) -> None:
    # A selection goes by position: a FIELD that is no column (inside a GROUP, a
    # PARAM, an INFO, or not spelled FIELD) must not shift the others.
    t, y, e = _rows()
    text = votable(
        "<TABLE>" + _fields(("hjd", "mag", "magerr")).replace(
            '<FIELD name="mag"', stray + '<FIELD name="mag"'
        ) + _tabledata(t, y, e) + "</TABLE>"
    ).encode()
    (whole,) = read_votable(text)
    assert whole.table.colnames == ["hjd", "mag", "magerr"]
    (narrow,) = read_votable(text, columns=["magerr"])
    assert narrow.table.colnames == ["magerr"]
    assert np.array_equal(np.asarray(narrow.table["magerr"]), e)


def test_columns_takes_a_field_named_only_by_its_id() -> None:
    t, y, e = _rows()
    fields = (
        '<FIELD name="hjd" datatype="double"/><FIELD ID="mag" datatype="double"/>'
        '<FIELD name="magerr" datatype="double"/>'
    )
    text = votable("<TABLE>" + fields + _tabledata(t, y, e) + "</TABLE>").encode()
    (narrow,) = read_votable(text, columns=["mag", "hjd"])
    assert narrow.table.colnames == ["hjd", "mag"]
    assert np.array_equal(np.asarray(narrow.table["mag"]), y)


def test_columns_takes_one_name_as_a_string() -> None:
    data, _ = _wide_votable("binary2")
    assert read_votable(data, columns="Mag")[0].table.colnames == ["Mag"]
    assert read_votable(data, columns=lambda names: "hjd")[0].table.colnames == [
        "hjd"
    ]
