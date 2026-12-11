"""Reading VOTables safely: every table, with its PARAMs, and nothing fetched.

Archive services (the Gaia archive's DataLink and TAP, VizieR, IRSA) answer in
VOTable. Every cuPeriod reader that takes one -- the generic loaders and the Gaia
readers -- goes through :func:`read_votable`, which

* **refuses external data.** A VOTable may point at its data instead of holding it
  (``<STREAM href="...">``), and astropy then fetches that URL or reads that local
  file. A light curve, or a pre-whitening project shared with you, must not make
  cuPeriod reach out to a server or read files outside what was handed to it, so a
  VOTable whose data are not inline is rejected before astropy builds its tables. The
  check runs on the very element stream astropy's parser reads (the same decoding of
  UTF-16, the same look through gzip/bzip2/xz content, the same expansion of internal
  entities and DTD attribute defaults), so no spelling of the element that astropy
  would follow can slip past it. (expat reads no external entity, and its
  amplification limit stops an exponential entity expansion.)
* **reports what the service said.** A TAP or DataLink error comes back as a VOTable
  with ``QUERY_STATUS="ERROR"`` and no table; its message is raised instead of a bare
  "no table". A result the service cut short (``QUERY_STATUS="OVERFLOW"``, on the
  VOTABLE, a RESOURCE or a TABLE, before or after the data) is read but warned about,
  since it is not the whole light curve.
* **names columns by their ``name``**, not their ``ID`` (which services often set to
  something else), and keeps every TABLE of the file with the PARAMs that apply to it
  (those of the file, of each enclosing RESOURCE, and of the TABLE itself).
* **parses completely before returning**, with astropy's format warnings silenced
  only for the parse itself.
* **can leave columns undecoded.** A caller that needs a few columns of a large file
  names them (``columns=``), and the others are skipped instead of decoded: a Gaia
  DataLink epoch-astrometry file has 37 columns, of which the reader uses 13.

Anything wrong with the file itself is raised as :class:`VOTableError`, a
:class:`~cuperiod.CuPeriodError` and a ``ValueError``, naming the file.
"""

from __future__ import annotations

import bz2
import gzip
import io
import lzma
import warnings
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Final, NamedTuple

from cuperiod.core.errors import CuPeriodError, _user_stacklevel

#: Decompressors by file suffix (astropy would decompress these too, but the bytes are
#: needed here for the external-data check).
_DECOMPRESSORS: Final[dict[str, Callable[[bytes], bytes]]] = {
    ".gz": gzip.decompress,
    ".bz2": bz2.decompress,
    ".xz": lzma.decompress,
}

#: Streaming openers by compression suffix, for :func:`looks_like_votable`.
_OPENERS: Final[dict[str, Callable[..., Any]]] = {
    ".gz": gzip.open,
    ".bz2": bz2.open,
    ".xz": lzma.open,
}


class VOTableError(CuPeriodError, ValueError):
    """A VOTable that cuPeriod will not or cannot read.

    Raised for a VOTable whose data are not inline (``<STREAM href=...>``), for a
    service's error document (``QUERY_STATUS="ERROR"``, with the service's message),
    for a file that is not a readable VOTable, and by the generic loaders for a
    VOTable that holds no table.
    """


class VOTableTable(NamedTuple):
    """One TABLE of a VOTable."""

    #: The table, an astropy ``Table`` with columns named after the FIELD names.
    table: Any
    #: The PARAMs that apply to it (file, enclosing RESOURCEs, the TABLE), by name.
    params: dict[str, Any]


def votable_bytes(path: Path) -> bytes:
    """The contents of a VOTable file, decompressed by its ``.gz``/``.bz2``/``.xz``
    suffix.

    Raises
    ------
    OSError
        If the file cannot be read (missing, a directory, permission denied).
    VOTableError
        If its compressed content is damaged or cut short.
    """
    path = Path(path)
    return _decompressed(path.read_bytes(), path.suffix.lower(), str(path))


def _decompressed(data: bytes, suffix: str, name: str) -> bytes:
    """``data`` decompressed by a ``.gz``/``.bz2``/``.xz`` ``suffix`` (else as is).

    Damaged content is the file's fault, not the reader's, so it is raised as a
    :class:`VOTableError` naming the file: each decompressor fails its own way
    (``zlib.error`` for a corrupt deflate stream, ``EOFError`` for a cut-off gzip,
    ``lzma.LZMAError``, ``gzip.BadGzipFile`` -- an ``OSError`` -- and bz2's
    ``OSError`` or ``ValueError``), and none of them names the file or is an error a
    caller expects from a reader (a project load re-raises only what it knows).
    """
    decompress = _DECOMPRESSORS.get(suffix)
    if decompress is None:
        return data
    try:
        return decompress(data)
    except (MemoryError, RecursionError):
        raise
    except Exception as exc:  # noqa: BLE001 - see the docstring
        raise VOTableError(
            f"{name}: its {suffix} content is damaged or cut short and cannot be "
            f"decompressed: {exc}"
        ) from exc


def looks_like_votable(path: str | Path) -> bool:
    """Whether a file's root element is ``VOTABLE`` (read from its first bytes only).

    For telling a VOTable saved as ``.xml`` from any other XML file (a download
    manifest, a configuration file). The file is decompressed by its ``.gz``/``.bz2``
    /``.xz`` suffix and parsed only up to its first element, so an XML declaration, a
    byte-order mark, comments and processing instructions before the root are all
    looked through. A file that cannot be opened, decompressed or parsed up to its
    first element is no VOTable: the answer is never an exception, since a folder
    scan asks this of every ``.xml`` file and one damaged file must not stop it.
    """
    from astropy.utils.xml import iterparser

    p = Path(path)
    opener = _OPENERS.get(p.suffix.lower(), open)
    try:
        with opener(p, "rb") as fh, iterparser.get_xml_iterator(fh) as events:
            for start, tag, _data, _pos in events:
                # astropy reports the XML declaration as a pseudo-element "xml".
                if start and tag != "xml":
                    return bool(_local(tag) == "VOTABLE")
    except (MemoryError, RecursionError):
        raise
    except Exception:  # noqa: BLE001 - see the docstring
        # OSError (unopenable, BadGzipFile), ValueError (expat, bz2), EOFError (a
        # cut-off gzip), lzma.LZMAError and zlib.error (a corrupt deflate stream,
        # raised by gzip and by astropy's look through gzip content of a plain .xml)
        # are only the failures seen so far.
        return False
    return False


def _local(name: Any) -> str:
    """An element or attribute name without its namespace prefix."""
    return str(name).rpartition(":")[2]


class _Layout(NamedTuple):
    """What the pre-scan saw: each TABLE's FIELD names, and whether every TABLE's
    data are in a serialization whose columns can be selected (TABLEDATA, BINARY,
    BINARY2: astropy refuses a selection for FITS and reads PARQUET whole)."""

    fields: list[list[str]]
    selectable: bool


def _scan(data: bytes, name: str) -> _Layout:
    """Raise when a ``STREAM`` element names its data by ``href``; else the layout.

    The scan reads the same element stream astropy's parser reads, through the same
    reader (which decodes the XML's declared encoding, looks through gzip, bzip2 and
    xz content by its magic bytes, and expands internal entities), so whatever
    astropy would fetch is seen here first. For that check attribute names are
    compared without namespace prefix and tag names without case, a superset of what
    astropy follows.

    The FIELD names are recorded as astropy registers them, since a column selection
    goes by position: a ``FIELD`` element (exactly that tag) directly inside its
    TABLE and before the TABLE's DATA, named by its ``name`` or else its ``ID``. A
    FIELD anywhere else (inside a GROUP, a PARAM, another FIELD) is no column.
    """
    from astropy.utils.xml import iterparser

    fields: list[list[str]] = []
    selectable = True
    open_tags: list[str] = []  # the open elements, innermost last
    past_data = False  # whether the innermost TABLE's DATA has begun
    with iterparser.get_xml_iterator(io.BytesIO(data)) as events:
        for start, tag, attributes, _pos in events:
            local = _local(tag)
            if not start:
                if open_tags:
                    open_tags.pop()
                continue
            if local == "xml" and not open_tags:
                continue  # the XML declaration, which never closes
            parent = open_tags[-1] if open_tags else None
            open_tags.append(local)
            upper = local.upper()
            if local == "TABLE":
                fields.append([])
                past_data = False
            elif local == "DATA" and parent == "TABLE":
                past_data = True
            elif local == "FIELD" and parent == "TABLE" and fields and not past_data:
                named = attributes.get("name") or attributes.get("ID") or ""
                fields[-1].append(str(named))
            if upper in ("FITS", "PARQUET"):
                selectable = False
            elif upper == "STREAM" and any(
                _local(key).lower() == "href" for key in attributes
            ):
                raise VOTableError(
                    f"{name}: the VOTable refers to its data by URL or file path "
                    "(<STREAM href=...>); cuPeriod reads only VOTables whose data are "
                    "inline, so that opening a file never fetches anything or reads "
                    "other files"
                )
    return _Layout(fields, selectable)


#: What ``columns=`` takes: FIELD names, or a function of a TABLE's FIELD names that
#: returns them (``None`` for every column).
ColumnSelection = (
    Collection[str] | Callable[[Sequence[str]], Collection[str] | None] | None
)


def _column_indices(layout: _Layout, columns: ColumnSelection) -> list[int] | None:
    """The FIELD positions to decode, in file order, or ``None`` for all of them.

    Only a file with one TABLE in a selectable serialization is narrowed: astropy
    applies one selection to every TABLE of a file, and positions are the only names
    it matches reliably (by ``ID``, not ``name``, otherwise).
    """
    if columns is None or len(layout.fields) != 1 or not layout.selectable:
        return None
    names = layout.fields[0]
    wanted = columns(names) if callable(columns) else columns
    if wanted is None:
        return None
    if isinstance(wanted, (str, bytes)):
        wanted = [wanted]  # one name, not its characters
    lower = {
        (column.decode() if isinstance(column, bytes) else str(column)).lower()
        for column in wanted
    }
    keep = [i for i, field_name in enumerate(names) if field_name.lower() in lower]
    # Nothing to gain, or nothing asked for that is there: read the table whole.
    return keep if 0 < len(keep) < len(names) else None


def _params(element: Any) -> dict[str, Any]:
    return {p.name: p.value for p in getattr(element, "params", []) or []}


def _statuses(element: Any) -> list[tuple[str, str]]:
    """``(value, message)`` of every QUERY_STATUS INFO of an element.

    A service may write one before the data (``OK``) and another after it
    (``OVERFLOW``), so every one is kept, not only the first.
    """
    found = []
    for info in getattr(element, "infos", []) or []:
        if str(getattr(info, "name", "")).upper() == "QUERY_STATUS":
            message = str(getattr(info, "content", "") or "").strip()
            found.append((str(getattr(info, "value", "")).upper(), message))
    return found


def table_from_element(
    element: Any, inherited: Mapping[str, Any] | None = None
) -> VOTableTable:
    """An already-parsed VOTable ``TableElement`` as a :class:`VOTableTable`.

    For tables another library has parsed (astroquery's ``Gaia.load_data`` returns
    them): converts with FIELD names and keeps the TABLE's PARAMs on top of
    ``inherited``.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = element.to_table(use_names_over_ids=True)
    return VOTableTable(table, {**dict(inherited or {}), **_params(element)})


def _parse_selected(data: bytes, keep: list[int], layout: _Layout) -> Any:
    """The VOTable parsed with only the FIELDs at ``keep`` decoded, or ``None``.

    ``None`` when astropy's own list of the TABLE's FIELDs is not the one the scan
    made (a layout the scan read differently), or when astropy fails on the
    selection: the caller then reads the file whole, so a selection can never cost a
    column or a table that a whole read would give.
    """
    from astropy.io.votable import parse

    try:
        votable = parse(io.BytesIO(data), verify="ignore", columns=keep)
    except (MemoryError, RecursionError):
        raise
    except Exception:  # noqa: BLE001 - read whole instead, which reports the file
        return None
    tables = list(votable.iter_tables())
    if len(tables) != 1:
        return None
    registered = [
        str(f.name if f.name is not None else f.ID) for f in tables[0].all_fields
    ]
    return votable if registered == layout.fields[0] else None


def read_votable(
    source: Path | bytes,
    *,
    origin: str | None = None,
    columns: ColumnSelection = None,
) -> list[VOTableTable]:
    """Every TABLE of a VOTable file (or its bytes), with the PARAMs that apply.

    Parameters
    ----------
    source : Path or bytes
        A VOTable file (optionally ``.gz``/``.bz2``/``.xz`` compressed), or its
        contents.
    origin : str, optional
        How to name the source in error messages (defaults to the path).
    columns : collection of str, or callable, optional
        Read only these FIELDs (by ``name``, compared without case), leaving the
        others undecoded -- to save memory on a large file of which a few columns
        are needed. A function is given the TABLE's FIELD names and returns the
        names to read, or ``None`` for all of them. Applied only to a file with a
        single TABLE whose data are TABLEDATA, BINARY or BINARY2; any other file is
        read whole, as is a TABLE that has none of the names.

    Returns
    -------
    list of VOTableTable
        In document order; empty when the VOTable holds no TABLE. Columns are named
        after the FIELD ``name`` (not its ``ID``); astropy makes repeated names unique
        by appending a number (``mag``, ``mag2``).

    Raises
    ------
    VOTableError
        If the data are not inline (``<STREAM href=...>``), the service reported an
        error (``QUERY_STATUS="ERROR"``; its message is included), the file's
        compressed content is damaged or cut short, or the file is not a VOTable
        astropy can read. A ``ValueError`` and a ``CuPeriodError``.
    OSError
        If the file cannot be read (missing, a directory, permission denied).

    Warns
    -----
    UserWarning
        When the service reported ``QUERY_STATUS="OVERFLOW"``: the result was cut short.
    """
    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
        name = origin or "VOTable"
    else:
        name = origin or str(source)
        # Reading stays an OSError; damaged compressed content becomes a VOTableError.
        data = _decompressed(
            Path(source).read_bytes(), Path(source).suffix.lower(), name
        )
    from astropy.io.votable import parse

    statuses: list[tuple[str, str]] = []
    tables: list[VOTableTable] = []
    try:
        layout = _scan(data, name)
        keep = _column_indices(layout, columns)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            votable = _parse_selected(data, keep, layout) if keep is not None else None
            if votable is None:
                votable = parse(io.BytesIO(data), verify="ignore")
            top = _params(votable)
            statuses.extend(_statuses(votable))

            def walk(
                resource: Any, inherited: dict[str, Any]
            ) -> Iterator[VOTableTable]:
                statuses.extend(_statuses(resource))
                params = {**inherited, **_params(resource)}
                for element in resource.tables:
                    statuses.extend(_statuses(element))
                    yield VOTableTable(
                        element.to_table(use_names_over_ids=True),
                        {**params, **_params(element)},
                    )
                for child in resource.resources:
                    yield from walk(child, params)

            for resource in votable.resources:
                tables.extend(walk(resource, top))
    except (VOTableError, MemoryError, RecursionError):
        raise
    except Exception as exc:  # noqa: BLE001 - whatever astropy fails with on the file
        # expat's syntax errors, astropy's E-codes (not a VOTable, a bad datatype), the
        # NotImplementedError it raises for a serialization it cannot read (PARQUET
        # without a STREAM) and the UnboundLocalError of a FITS element without one:
        # the file's fault, so a cuPeriod error that names it, which the CLI reports
        # cleanly and a project load turns into a ProjectError.
        raise VOTableError(f"{name}: not a readable VOTable: {exc}") from exc
    for value, message in statuses:
        if value == "ERROR":
            detail = f": {message}" if message else ""
            raise VOTableError(f"{name}: the service reported an error{detail}")
    if any(value == "OVERFLOW" for value, _message in statuses):
        warnings.warn(
            f"{name}: the service cut this result short (QUERY_STATUS=OVERFLOW); "
            "it does not hold every row asked for",
            UserWarning,
            # Reached from the generic loaders and the Gaia readers, at any depth.
            stacklevel=_user_stacklevel(),
        )
    return tables


__all__ = [
    "VOTableError",
    "VOTableTable",
    "looks_like_votable",
    "read_votable",
    "table_from_element",
    "votable_bytes",
]
