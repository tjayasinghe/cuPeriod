"""Gaia epoch photometry (DR4 and DR3) as cuPeriod light curves.

Gaia DR4 publishes epoch photometry for every source, about 1.2e11 field-of-view
transits in all, through the Gaia archive's DataLink service. Its files are not a
generic light-curve table:

* **Bands live in columns, not rows.** A DR4 row is one transit carrying
  ``g_obs_time, g_flux, g_flux_error, g_mag`` *and* the ``bp_*`` / ``rp_*`` set, each
  band with its own observation time. There is no band column to split on.
* **Times are Gaia's own.** ``*_obs_time`` is the barycentric Julian date in TCB minus
  2455197.5 (:data:`GAIA_TIME_ZERO`, 2010-01-01T00:00 TCB). TCB runs about 18.6 s
  ahead of the TDB used for ephemerides in 2014-2020.
* **Errors need ESA's renormalisation.** The DR4 known issues ask users to add a
  magnitude-dependent extra flux error in quadrature, from tables ESA publishes
  separately. cuPeriod ships those tables (unmodified, with ESA's attribution; see
  :class:`GaiaErrorRenormalisation`) and applies them to DR4 data by default.
* **Flags, not NaNs, mark the processing's view of a point.** BP/RP fluxes are NaN
  when rejected or unavailable, ``g_n_obs = 0`` means no AF CCD contributed to the
  G flux, and ``phot_ccd_proc_flags`` records per CCD what the photometric processing
  excluded from the source's mean photometry.
* **Files hold one or many sources.** DataLink's default ``DATAMODEL_STANDARD``
  structure writes one VOTable per source with ``source_id`` as a ``PARAM`` (which
  astropy's ``Table.read`` drops); ``DATAMODEL_GAIA`` writes one table for all
  requested sources with a ``source_id`` column.

:func:`read_gaia_epoch_photometry` (one source) and :func:`iter_gaia_epoch_photometry`
(every source in a file, a zip archive, a folder or a list of them) handle all of the
above and return :class:`~cuperiod.MultiBandLightCurve` objects with bands ``"G"``,
``"BP"``, ``"RP"``, ready for :func:`cuperiod.periodogram` and
:func:`cuperiod.batch_periodograms`. The DR3 layouts are read too: the archive's flat
table (``time, band, mag, flux, ..., rejected_by_variability``) and the array-valued
per-source rows of the bulk download (``g_transit_time``, ``bp_obs_time``, ...).

Examples
--------
>>> lc = cup.read_gaia_epoch_photometry("star.xml")        # doctest: +SKIP
>>> pg = cup.periodogram(lc, "GLS")                        # doctest: +SKIP
>>> curves = cup.iter_gaia_epoch_photometry("download.zip")  # doctest: +SKIP
>>> summary = cup.batch_periodograms(curves, "GLS")        # doctest: +SKIP
"""

from __future__ import annotations

import bz2
import glob as _glob
import gzip
import io
import json
import lzma
import os
import warnings
import zipfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np

from cuperiod.api import SURVEY_MAXIMUM_FREQUENCY_KEY
from cuperiod.core._coerce import arrow_to_numpy, as_float_array
from cuperiod.core._typing import FloatArray
from cuperiod.core.columns import Domain, coerce_domain
from cuperiod.core.errors import ColumnResolutionError, InsufficientDataError
from cuperiod.core.lightcurve import (
    LightCurve,
    MultiBandLightCurve,
    _adapt_table,
    _format_suffix,
    _read_table_object,
)

#: Julian date of Gaia's time origin, 2010-01-01T00:00:00 TCB. Gaia epoch times are
#: ``BJD(TCB) - GAIA_TIME_ZERO`` in days.
GAIA_TIME_ZERO: Final = 2455197.5

#: IAU 2006 Resolution B3, the defining relation between TCB and TDB:
#: ``TDB = TCB - L_B * (JD_TCB - T0) * 86400 s + TDB0``.
_L_B: Final = 1.550519768e-8
_T0_JD: Final = 2443144.5003725
_TDB0_S: Final = -6.55e-5
_SECONDS_PER_DAY: Final = 86400.0

#: mag = -2.5 log10(flux) + zp, so sigma_mag = (2.5 / ln 10) sigma_flux / flux.
_MAG_PER_DEX: Final = 2.5 / np.log(10.0)

#: Highest trial frequency (cycles/day) the methods search by default in a Gaia light
#: curve: periods down to about an hour. Gaia's transits come in pairs 106.5 min apart
#: and in visits of consecutive 6-h rotations, which resolve such frequencies; the
#: generic GLS ceiling (``5 * N / (2 * baseline)``, about 0.2 c/d here) would search
#: nothing shorter than four days. Set ``maximum_frequency`` in a method's settings
#: to search beyond it.
GAIA_MAXIMUM_FREQUENCY: Final = 25.0

#: The Gaia bands, in their usual order, and their column prefixes.
GAIA_BANDS: Final = ("G", "BP", "RP")
_PREFIX: Final = {"G": "g", "BP": "bp", "RP": "rp"}

#: ``phot_ccd_proc_flags`` (DR4) has one entry per CCD: SM, AF1-AF9, BP, RP.
_CCD_FLAG_WIDTH: Final = 12
_BP_ENTRY: Final = 10
_RP_ENTRY: Final = 11
#: AF1-AF8 (entries 1-8). AF9 is left out: transits on CCD row 4 have no AF9.
_AF_ENTRIES: Final = slice(1, 9)
#: Bits 6 ("excluded from source mean by pre-filtering on flags") and 7 ("rejected in
#: source accumulation") of a ``phot_ccd_proc_flags`` entry.
_EXCLUDED_FROM_MEAN: Final = (1 << 6) | (1 << 7)

TimeSystem = Literal["bjd_tdb", "bjd_tcb", "gaia"]
RejectPolicy = Literal["auto", "none", "variability", "photometry"]

_TIME_SYSTEM_LABELS: Final[dict[str, str]] = {
    "bjd_tdb": "BJD_TDB",
    "bjd_tcb": "BJD_TCB",
    "gaia": "BJD_TCB - 2455197.5",
}

#: File suffixes the readers open (each may also carry .gz/.bz2/.xz).
_VOTABLE_SUFFIXES: Final = frozenset({".xml", ".vot", ".votable"})
_TABLE_SUFFIXES: Final = frozenset(
    {".ecsv", ".csv", ".fits", ".fit", ".fts", ".parquet", ".pq"}
) | _VOTABLE_SUFFIXES
_DECOMPRESSORS: Final = {".gz": gzip.decompress, ".bz2": bz2.decompress,
                         ".xz": lzma.decompress}


# --- time ----------------------------------------------------------------------


def gaia_time_to_bjd(time: Any, *, scale: Literal["tdb", "tcb"] = "tdb") -> FloatArray:
    """Convert Gaia epoch times (``BJD(TCB) - 2455197.5``) to a barycentric JD.

    Parameters
    ----------
    time : array-like
        Gaia epoch times in days, as in ``g_obs_time`` (DR4) or ``g_transit_time``
        (DR3).
    scale : {"tdb", "tcb"}, default "tdb"
        Time scale of the result. ``"tcb"`` only adds the offset
        :data:`GAIA_TIME_ZERO`; ``"tdb"`` also applies the IAU 2006 TCB->TDB relation
        (about -18.6 s over the Gaia mission), giving the BJD_TDB in which
        ephemerides and most period literature are quoted.

    Returns
    -------
    numpy.ndarray
        Julian dates, float64.
    """
    t = as_float_array(time, name="Gaia time")
    if scale == "tcb":
        return t + GAIA_TIME_ZERO
    if scale != "tdb":
        raise ValueError(f"scale must be 'tdb' or 'tcb', got {scale!r}")
    # Days since T0 in TCB, computed from the small Gaia number for precision.
    elapsed = t + (GAIA_TIME_ZERO - _T0_JD)
    shift = _L_B * elapsed - _TDB0_S / _SECONDS_PER_DAY
    return (t - shift) + GAIA_TIME_ZERO


def _convert_time(t: FloatArray, system: str) -> FloatArray:
    if system == "gaia":
        return t
    return gaia_time_to_bjd(t, scale="tcb" if system == "bjd_tcb" else "tdb")


# --- error renormalisation -----------------------------------------------------


#: ESA's coefficient files and the band each one belongs to. The per-CCD G table
#: (``AdditionalErrorsGccd.csv``) is for the CCD-level product and is not used here.
_RENORMALISATION_FILES: Final = {
    "additionalerrorsgfov.csv": "G",
    "additionalerrorsbp.csv": "BP",
    "additionalerrorsrp.csv": "RP",
}


@dataclass(frozen=True, eq=False)
class GaiaErrorRenormalisation:
    """ESA's extra epoch-flux errors for Gaia DR4, by band and magnitude.

    The Gaia DR4 known issues state that the published epoch-photometry flux errors
    must be renormalised: an additional flux error, tabulated per band in
    half-magnitude bins, is added in quadrature, interpolating linearly in magnitude
    and holding the end values beyond the table. ESA distributes the tables as
    ``gaia-dr4-coefficients-for-photometric-error-renormalization.zip`` (see
    https://www.cosmos.esa.int/web/gaia/dr4-coefficients-for-photometric-error-renormalization).

    cuPeriod ships unmodified copies of the three tables it needs (G per transit, BP,
    RP), which :meth:`bundled` returns and the Gaia readers apply to DR4 data by
    default (``error_renormalisation="auto"``). They are ESA data under the Gaia data
    licence (https://www.cosmos.esa.int/web/gaia-users/license), credited to
    ESA/Gaia/DPAC/CU5; cite "Gaia Data Release 4: Photometric calibrations and
    catalogue" (Evans et al.) when you use them. ``cuperiod/surveys/data/NOTICE.md``
    has the provenance and checksums. Should ESA revise the tables, load the new
    archive with :meth:`read` and pass it as ``error_renormalisation=``.

    ESA notes that the DR4 variability processing already applied this correction,
    so periods published in the ``vari_*`` tables were derived from renormalised
    errors.

    Attributes
    ----------
    tables : Mapping[str, tuple[numpy.ndarray, numpy.ndarray]]
        Band (``"G"``, ``"BP"``, ``"RP"``) -> ``(magnitude, extra_flux_error)``: the
        bin centres, ascending, and the additional error in e-/s.
    """

    tables: Mapping[str, tuple[FloatArray, FloatArray]]

    @classmethod
    def read(cls, path: str | os.PathLike[str]) -> GaiaErrorRenormalisation:
        """Load ESA's coefficient tables from their zip archive or unpacked folder.

        Parameters
        ----------
        path : str or path-like
            The ``.zip`` as ESA distributes it, or a folder holding its
            ``AdditionalErrorsGfov.csv``, ``AdditionalErrorsBp.csv`` and
            ``AdditionalErrorsRp.csv`` (searched recursively).

        Raises
        ------
        FileNotFoundError
            If ``path`` does not exist.
        ValueError
            If a band's table is missing or malformed.
        """
        return _read_renormalisation(str(Path(path).resolve()))

    @classmethod
    def bundled(cls) -> GaiaErrorRenormalisation:
        """ESA's DR4 tables as shipped with cuPeriod (retrieved 2026-12-04)."""
        return _bundled_renormalisation()

    def extra_error(self, band: str, mag: Any) -> FloatArray:
        """The additional flux error (e-/s) for ``band`` at magnitudes ``mag``.

        A non-finite magnitude (a non-positive flux) takes the faint-end value.
        """
        nodes, extra = self.tables[band]
        m = as_float_array(mag, name="magnitude")
        m = np.where(np.isfinite(m), m, nodes[-1])
        return np.interp(m, nodes, extra)

    def apply(self, band: str, flux_error: Any, mag: Any) -> FloatArray:
        """``flux_error`` with the band's extra error added in quadrature."""
        err = as_float_array(flux_error, name="flux error")
        return np.hypot(err, self.extra_error(band, mag))


#: What ``error_renormalisation=`` accepts: ``"auto"`` (the bundled tables, for DR4
#: data), the loaded tables, the path of ESA's archive (or its unpacked folder), or
#: ``None`` (no renormalisation).
RenormalisationInput = GaiaErrorRenormalisation | str | os.PathLike[str] | None

#: The package holding the bundled copies of ESA's tables.
_BUNDLED_PACKAGE: Final = "cuperiod.surveys.data"


@lru_cache(maxsize=1)
def _bundled_renormalisation() -> GaiaErrorRenormalisation:
    from importlib.resources import files

    folder = files(_BUNDLED_PACKAGE)
    texts = {
        band: folder.joinpath(_bundled_name(band)).read_text(encoding="utf-8")
        for band in GAIA_BANDS
    }
    origin = f"{_BUNDLED_PACKAGE} (bundled)"
    return GaiaErrorRenormalisation(
        tables={
            band: _parse_coefficients(texts[band], band, origin) for band in GAIA_BANDS
        }
    )


def _bundled_name(band: str) -> str:
    """ESA's file name for ``band``'s table."""
    return {"G": "AdditionalErrorsGfov.csv", "BP": "AdditionalErrorsBp.csv",
            "RP": "AdditionalErrorsRp.csv"}[band]


@lru_cache(maxsize=8)
def _read_renormalisation(path: str) -> GaiaErrorRenormalisation:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"no such file or folder: {path}")
    texts: dict[str, str] = {}
    if source.is_dir():
        for file in source.rglob("*.csv"):
            band = _RENORMALISATION_FILES.get(file.name.lower())
            if band is not None and not file.name.startswith("._"):
                texts[band] = file.read_text(encoding="utf-8")
    else:
        with zipfile.ZipFile(source) as archive:
            for info in archive.infolist():
                name = Path(info.filename).name
                band = _RENORMALISATION_FILES.get(name.lower())
                if band is None or name.startswith("._"):
                    continue
                if info.filename.startswith("__MACOSX"):
                    continue
                texts[band] = archive.read(info).decode("utf-8")
    missing = [band for band in GAIA_BANDS if band not in texts]
    if missing:
        raise ValueError(
            f"{path}: no renormalisation table for {', '.join(missing)} (expected "
            "AdditionalErrorsGfov.csv, AdditionalErrorsBp.csv and "
            "AdditionalErrorsRp.csv)"
        )
    tables = {band: _parse_coefficients(texts[band], band, path) for band in GAIA_BANDS}
    return GaiaErrorRenormalisation(tables=tables)


def _parse_coefficients(
    text: str, band: str, origin: str
) -> tuple[FloatArray, FloatArray]:
    """``(magnitude, extra_flux_error)`` from one of ESA's coefficient CSVs."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"{origin}: the {band} renormalisation table is empty")
    header = [cell.strip().lower() for cell in lines[0].split(",")]
    try:
        value_col = header.index("additionalfluxerror")
    except ValueError:
        raise ValueError(
            f"{origin}: the {band} renormalisation table has no AdditionalFluxError "
            f"column (header: {lines[0]!r})"
        ) from None
    mags, extras = [], []
    for line in lines[1:]:
        cells = line.split(",")
        mags.append(float(cells[0]))
        extras.append(float(cells[value_col]))
    mag = np.asarray(mags, dtype=np.float64)
    extra = np.asarray(extras, dtype=np.float64)
    order = np.argsort(mag, kind="stable")
    mag, extra = mag[order], extra[order]
    if mag.size == 0 or not (np.isfinite(mag).all() and np.isfinite(extra).all()):
        raise ValueError(f"{origin}: the {band} renormalisation table is malformed")
    return mag, extra


def _coerce_renormalisation(value: Any) -> tuple[GaiaErrorRenormalisation | None, bool]:
    """``(tables, explicit)`` for an ``error_renormalisation=`` argument.

    ``"auto"`` gives the bundled tables, applied only where they can be (DR4 data
    with flux errors); anything else is the caller's explicit request.
    """
    if isinstance(value, str) and value == "auto":
        return _bundled_renormalisation(), False
    if value is None or isinstance(value, GaiaErrorRenormalisation):
        return value, True
    if isinstance(value, (str, os.PathLike)):
        return GaiaErrorRenormalisation.read(value), True
    raise TypeError(
        "error_renormalisation must be 'auto', None, a path to ESA's coefficient "
        f"archive, or a GaiaErrorRenormalisation, not {type(value).__name__}"
    )


# --- layouts --------------------------------------------------------------------


@dataclass(frozen=True)
class _BandColumns:
    """The (lower-case) columns of one band in a Gaia table."""

    time: str
    mag: str | None
    flux: str | None
    flux_error: str | None
    flux_over_error: str | None


@dataclass(frozen=True)
class _Layout:
    """How a Gaia epoch-photometry table is organised."""

    release: str  # "Gaia DR4" or "Gaia DR3"
    flat: bool  # one row per (transit, band) with a band column
    bands: Mapping[str, _BandColumns]  # the bands present (wide), or the shared set


def _first(names: set[str], *candidates: str) -> str | None:
    for name in candidates:
        if name in names:
            return name
    return None


def _detect_layout(names: Iterable[str]) -> _Layout | None:
    """The layout of a table with these column names, or ``None`` if not Gaia."""
    lower = {str(name).lower() for name in names}
    bands: dict[str, _BandColumns] = {}
    for band, p in _PREFIX.items():
        dr3 = "transit_" if band == "G" else ""
        time = _first(lower, f"{p}_obs_time", f"{p}_{dr3}time" if dr3 else "")
        if time is None:
            continue
        bands[band] = _BandColumns(
            time=time,
            mag=_first(lower, f"{p}_mag", f"{p}_{dr3}mag"),
            flux=_first(lower, f"{p}_flux", f"{p}_{dr3}flux"),
            flux_error=_first(lower, f"{p}_flux_error", f"{p}_{dr3}flux_error"),
            flux_over_error=_first(
                lower, f"{p}_flux_over_error", f"{p}_{dr3}flux_over_error"
            ),
        )
    if bands:
        release = "Gaia DR3" if "g_transit_time" in lower else "Gaia DR4"
        return _Layout(release=release, flat=False, bands=bands)
    if {"time", "band"} <= lower and ({"mag", "flux"} & lower):
        shared = _BandColumns(
            time="time",
            mag=_first(lower, "mag"),
            flux=_first(lower, "flux"),
            flux_error=_first(lower, "flux_error"),
            flux_over_error=_first(lower, "flux_over_error"),
        )
        return _Layout(
            release="Gaia DR3", flat=True, bands=dict.fromkeys(GAIA_BANDS, shared)
        )
    return None


def looks_like_gaia_epoch_photometry(names: Iterable[str]) -> bool:
    """Whether a table with these column names is Gaia epoch photometry.

    The flat DR3 layout (``time``, ``band``, ``mag``/``flux``) is only recognised
    together with a Gaia-specific column (``transit_id``, ``rejected_by_variability``
    or ``flux_over_error``), since its generic names alone say nothing.
    """
    layout = _detect_layout(names)
    if layout is None:
        return False
    if not layout.flat:
        return True
    lower = {str(name).lower() for name in names}
    return bool({"transit_id", "rejected_by_variability", "flux_over_error"} & lower)


# --- reading columns ------------------------------------------------------------


def _is_cell_array(column: Any) -> bool:
    """Whether a column holds one array per row (one row per source)."""
    module = type(column).__module__
    if module.startswith("pyarrow"):
        import pyarrow as pa

        kind = column.type
        return bool(
            pa.types.is_list(kind)
            or pa.types.is_large_list(kind)
            or pa.types.is_fixed_size_list(kind)
        )
    values = np.asarray(column) if module.startswith("pandas") else column
    if getattr(values, "ndim", 1) == 2:
        return True
    kind = getattr(getattr(values, "dtype", None), "kind", "")
    if kind not in ("O", "U", "S"):
        return False
    first = next((v for v in values if v is not None and len(str(v).strip())), None)
    if isinstance(first, (np.ndarray, list, tuple)):
        return True
    # A CSV holds an array cell as text: "[1.0, 2.0, null]" or "(1.0,2.0)".
    if isinstance(first, bytes):
        first = first.decode("utf-8", errors="replace")
    return isinstance(first, str) and first.strip()[:1] in ("[", "(")


def _to_object_cells(column: Any) -> list[Any]:
    """Each row's cell of an array-valued column, as a Python object."""
    module = type(column).__module__
    if module.startswith("pyarrow"):
        return list(arrow_to_numpy(column))
    values = np.asarray(column) if module.startswith("pandas") else column
    if getattr(values, "ndim", 1) == 2:
        return [values[i] for i in range(values.shape[0])]
    return list(values)


def _cell_to_float(cell: Any) -> FloatArray:
    """One array cell as float64, masked/null entries as NaN."""
    if cell is None:
        return np.empty(0)
    if isinstance(cell, (str, bytes)):
        text = cell.decode() if isinstance(cell, bytes) else cell
        text = text.strip().replace("(", "[").replace(")", "]")
        if not text:
            return np.empty(0)
        parsed = json.loads(text)
        return np.array([np.nan if v is None else v for v in parsed], dtype=np.float64)
    if isinstance(cell, np.ma.MaskedArray):
        return np.ma.filled(cell.astype(np.float64), np.nan).ravel()
    return np.asarray(
        [np.nan if v is None else v for v in cell] if isinstance(cell, list) else cell,
        dtype=np.float64,
    ).ravel()


def _float_column(column: Any, name: str) -> FloatArray:
    return as_float_array(column, name=f"Gaia column {name!r}", ndim=1)


def _id_column(column: Any) -> np.ndarray:
    """An identifier column (``source_id``, ``transit_id``) as exact int64.

    Gaia identifiers reach ~7e18, far past float64's exact integers (2**53 ~ 9e15),
    so they must never pass through a float conversion: neighbouring source_ids
    would merge.
    """
    module = type(column).__module__
    if module.startswith("pyarrow"):
        values: Any = column.to_numpy(zero_copy_only=False)
    elif module.startswith("pandas"):
        values = column.to_numpy()
    else:
        values = np.ma.filled(np.ma.asarray(column), -1)
    out = np.asarray(values)
    if out.dtype.kind not in "iu":
        raise ColumnResolutionError(
            f"a Gaia identifier column holds {out.dtype} values, not integers"
        )
    return out.astype(np.int64, copy=False).ravel()


def _int_column(column: Any) -> np.ndarray:
    """An integer/boolean flag column as int64, missing entries as 0."""
    values = _float_column(column, "flags")
    return np.where(np.isfinite(values), values, 0.0).astype(np.int64)


def _flag_matrix(column: Any, n_rows: int) -> np.ndarray:
    """``phot_ccd_proc_flags`` as an ``(n_rows, 12)`` int64 array, missing as 0."""
    if type(column).__module__.startswith("pyarrow") or (
        getattr(column, "ndim", 1) == 1
        and getattr(getattr(column, "dtype", None), "kind", "") == "O"
    ):
        cells = [_cell_to_float(cell) for cell in _to_object_cells(column)]
        out = np.zeros((n_rows, _CCD_FLAG_WIDTH), dtype=np.float64)
        for i, cell in enumerate(cells):
            out[i, : min(cell.size, _CCD_FLAG_WIDTH)] = cell[:_CCD_FLAG_WIDTH]
        values = out
    else:
        values = np.ma.filled(np.ma.asarray(column).astype(np.float64), 0.0)
        values = np.asarray(values).reshape(n_rows, -1)
    return np.where(np.isfinite(values), values, 0.0).astype(np.int64)


# --- the per-source block ---------------------------------------------------------


@dataclass
class _Block:
    """The columns of one source, by lower-case name (row-aligned arrays)."""

    source_id: int | None
    columns: dict[str, Any]
    origin: str | None


def _source_ids_from_params(params: Mapping[str, Any]) -> int | None:
    for key, value in params.items():
        if str(key).lower() == "source_id":
            try:
                return int(np.asarray(value).ravel()[0])
            except (TypeError, ValueError, IndexError):
                return None
    return None


def _blocks(
    table: Any, params: Mapping[str, Any], origin: str | None, layout: _Layout
) -> Iterator[_Block]:
    """Split one table into per-source blocks of row-aligned columns."""
    names, getter = _adapt_table(table)
    actual = {name.lower(): name for name in reversed(names)}
    raw = {low: getter(name) for low, name in actual.items()}
    table_sid = _source_ids_from_params(params)
    time_name = next(iter(layout.bands.values())).time
    if not layout.flat and _is_cell_array(raw[time_name]):
        # One row per source, each column holding that source's per-transit array.
        cells = {
            name: _to_object_cells(column)
            for name, column in raw.items()
            if _is_cell_array(column)
        }
        sids = _id_column(raw["source_id"]) if "source_id" in raw else None
        for i in range(len(cells[time_name])):
            block = {name: _from_cell(name, cells[name][i]) for name in cells}
            sid = int(sids[i]) if sids is not None else table_sid
            yield _Block(sid, block, origin)
        return
    # One row per transit (DR4) or per transit and band (DR3 flat).
    n_rows = len(_float_column(raw[time_name], time_name))
    columns = {name: _materialise(name, column, n_rows) for name, column in raw.items()}
    if "source_id" not in columns:
        yield _Block(table_sid, columns, origin)
        return
    sids = np.asarray(columns["source_id"], dtype=np.int64)
    order = np.argsort(sids, kind="stable")
    uniq, first, counts = np.unique(sids[order], return_index=True, return_counts=True)
    # Sources in order of first appearance, rows in file order within a source.
    for k in np.argsort(order[first], kind="stable"):
        rows = order[first[k] : first[k] + counts[k]]
        block = {name: column[rows] for name, column in columns.items()}
        yield _Block(int(uniq[k]), block, origin)


def _from_cell(name: str, cell: Any) -> np.ndarray:
    """One source's array from an array-valued cell."""
    if name == "phot_ccd_proc_flags":
        flat = _cell_to_float(cell)
        flat = np.where(np.isfinite(flat), flat, 0.0).astype(np.int64)
        if flat.size % _CCD_FLAG_WIDTH:
            return np.zeros((0, _CCD_FLAG_WIDTH), dtype=np.int64)
        return flat.reshape(-1, _CCD_FLAG_WIDTH)
    return _cell_to_float(cell)


def _band_labels(column: Any) -> np.ndarray:
    """A band column as upper-case strings (bytes decoded, missing as "")."""
    if type(column).__module__.startswith("pyarrow"):
        cells: Any = arrow_to_numpy(column)
    elif type(column).__module__.startswith("pandas"):
        cells = np.asarray(column, dtype=object)
    else:
        cells = np.ma.filled(np.ma.asarray(column, dtype=object), None)
    out = []
    for cell in np.asarray(cells, dtype=object).ravel():
        if cell is None or (isinstance(cell, float) and np.isnan(cell)):
            out.append("")
        elif isinstance(cell, bytes):
            out.append(cell.decode("utf-8", errors="replace").strip().upper())
        else:
            out.append(str(cell).strip().upper())
    return np.asarray(out, dtype=object)


#: Integer identifiers, kept exact (see :func:`_id_column`).
_ID_COLUMNS: Final = frozenset({"source_id", "transit_id", "solution_id"})


def _materialise(name: str, column: Any, n_rows: int) -> np.ndarray:
    """A whole column as an ndarray that can be indexed by row numbers."""
    if name == "phot_ccd_proc_flags":
        return _flag_matrix(column, n_rows)
    if name == "band":
        return _band_labels(column)
    if name in _ID_COLUMNS:
        return _id_column(column)
    try:
        return _float_column(column, name)
    except (TypeError, ValueError):
        return np.asarray(column)


# --- building light curves --------------------------------------------------------


@dataclass(frozen=True)
class _Options:
    bands: tuple[str, ...]
    single: bool
    domain: Domain
    time: str
    reject: str
    renormalisation: GaiaErrorRenormalisation | None
    #: Whether the caller asked for ``renormalisation`` (rather than ``"auto"``):
    #: then a table it cannot apply to is an error, not a silent skip.
    renormalisation_explicit: bool


def _column(block: _Block, name: str | None) -> FloatArray | None:
    if name is None or name not in block.columns:
        return None
    return _float_column(block.columns[name], name)


def _bool_column(block: _Block, name: str) -> np.ndarray:
    if name not in block.columns:
        raise ColumnResolutionError(
            f"the requested rejection needs the {name!r} column, which this Gaia "
            "table does not have"
        )
    return np.asarray(_int_column(block.columns[name]) != 0, dtype=bool)


def _rejected(
    block: _Block, layout: _Layout, band: str, rows: np.ndarray | slice, opts: _Options
) -> np.ndarray | None:
    """Points of ``band`` (within ``rows``) the requested policy drops, or None."""
    policy = opts.reject
    dr4 = layout.release == "Gaia DR4"
    if policy == "none":
        return None
    if policy == "auto":
        if dr4:
            return None
        policy = "variability"
        if layout.flat:
            if "rejected_by_variability" not in block.columns:
                return None
        elif f"variability_flag_{_PREFIX[band]}_reject" not in block.columns:
            return None
    if policy == "variability":
        if dr4:
            raise ValueError(
                "reject='variability': Gaia DR4 epoch photometry carries no "
                "variability rejection flags (DR4 publishes them separately, in "
                "vari_epoch_flags); use reject='auto', 'none' or 'photometry'"
            )
        if layout.flat:
            return _bool_column(block, "rejected_by_variability")[rows]
        return _bool_column(block, f"variability_flag_{_PREFIX[band]}_reject")
    if policy == "photometry":
        if layout.flat:
            return _bool_column(block, "rejected_by_photometry")[rows]
        if dr4:
            if "phot_ccd_proc_flags" not in block.columns:
                raise ColumnResolutionError(
                    "reject='photometry' needs the 'phot_ccd_proc_flags' column, "
                    "which this Gaia DR4 table does not have"
                )
            flags = np.asarray(block.columns["phot_ccd_proc_flags"])
            excluded = (flags & _EXCLUDED_FROM_MEAN) != 0
            if band == "G":
                return np.asarray(excluded[:, _AF_ENTRIES].all(axis=1), dtype=bool)
            entry = _BP_ENTRY if band == "BP" else _RP_ENTRY
            return np.asarray(excluded[:, entry], dtype=bool)
        if band == "G":
            per_ccd = [
                _bool_column(block, f"photometry_flag_af{k}_reject")
                for k in range(1, 9)
            ]
            return np.asarray(np.logical_and.reduce(per_ccd), dtype=bool)
        return _bool_column(block, f"photometry_flag_{_PREFIX[band]}_reject")
    raise ValueError(
        "reject must be 'auto', 'none', 'variability' or 'photometry', "
        f"got {opts.reject!r}"
    )


def _band_light_curve(
    block: _Block,
    layout: _Layout,
    band: str,
    opts: _Options,
    renorm: GaiaErrorRenormalisation | None,
) -> tuple[LightCurve, bool] | None:
    """One band of one source and whether its errors were renormalised, or ``None``
    if the table has no such band."""
    cols = layout.bands.get(band)
    if cols is None:
        return None
    rows: np.ndarray | slice = slice(None)
    if layout.flat:
        rows = np.flatnonzero(np.asarray(block.columns["band"]) == band)

    def get(name: str | None) -> FloatArray | None:
        column = _column(block, name)
        return None if column is None else column[rows]

    time = get(cols.time)
    assert time is not None
    mag, flux = get(cols.mag), get(cols.flux)
    flux_error, over = get(cols.flux_error), get(cols.flux_over_error)

    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_flux = flux_error
        if sigma_flux is None and flux is not None and over is not None:
            sigma_flux = np.abs(flux / over)
        if renorm is not None and sigma_flux is None:
            if opts.renormalisation_explicit:
                raise ColumnResolutionError(
                    "error_renormalisation needs the band's flux and flux error (or "
                    f"flux_over_error); the {band} columns of this table lack them"
                )
            renorm = None  # "auto": nothing to renormalise in this band
        if renorm is not None:
            assert sigma_flux is not None
            if mag is not None:
                ref_mag = mag
            elif flux is not None:
                ref_mag = -2.5 * np.log10(flux)
            else:  # no magnitude to look up: the table's faint end
                ref_mag = np.full(time.size, np.nan)
            sigma_flux = renorm.apply(band, sigma_flux, ref_mag)
        if opts.domain is Domain.MAGNITUDE:
            if mag is None:
                raise ColumnResolutionError(
                    f"this Gaia table has no {band} magnitude column; read it with "
                    "domain='flux'"
                )
            value = mag
            if sigma_flux is not None and flux is not None:
                error: FloatArray | None = np.where(
                    flux > 0.0, _MAG_PER_DEX * sigma_flux / flux, np.nan
                )
            elif over is not None:
                error = _MAG_PER_DEX / over
            else:
                error = None
        else:
            if flux is None:
                raise ColumnResolutionError(
                    f"this Gaia table has no {band} flux column; read it with "
                    "domain='magnitude'"
                )
            value, error = flux, sigma_flux

    keep = np.isfinite(time) & np.isfinite(value)
    if error is not None:
        keep &= np.isfinite(error) & (error > 0.0)
    if band == "G" and "g_n_obs" in block.columns:
        # No AF CCD contributed to this transit's G flux.
        keep &= _int_column(block.columns["g_n_obs"])[rows] != 0
    rejected = _rejected(block, layout, band, rows, opts)
    if rejected is not None:
        keep &= ~rejected
    lc = LightCurve(
        time=_convert_time(time[keep], opts.time),
        value=value[keep],
        error=None if error is None else error[keep],
        domain=opts.domain,
        meta={"band": band},
    )
    return lc, renorm is not None


def _light_curve(
    block: _Block, layout: _Layout, opts: _Options
) -> LightCurve | MultiBandLightCurve:
    meta: dict[str, Any] = {}
    if block.source_id is not None:
        meta["id"] = block.source_id
        meta["source_id"] = block.source_id
    meta["survey"] = layout.release
    meta["time_system"] = _TIME_SYSTEM_LABELS[opts.time]
    meta[SURVEY_MAXIMUM_FREQUENCY_KEY] = GAIA_MAXIMUM_FREQUENCY
    if block.origin is not None:
        meta["source"] = block.origin
    renorm = opts.renormalisation
    if renorm is not None and layout.release != "Gaia DR4":
        if opts.renormalisation_explicit:
            raise ValueError(
                "error_renormalisation: ESA's coefficients are for Gaia DR4 epoch "
                f"photometry, and this table is {layout.release}"
            )
        renorm = None
    curves: dict[str, LightCurve] = {}
    renormalised: list[bool] = []
    for band in opts.bands:
        built = _band_light_curve(block, layout, band, opts, renorm)
        if built is not None:
            curves[band], applied = built
            renormalised.append(applied)
    meta["errors_renormalised"] = bool(renormalised) and all(renormalised)
    if not curves:
        raise ColumnResolutionError(
            f"this Gaia table has none of the requested bands {list(opts.bands)}"
        )
    if opts.single:
        (lc,) = curves.values()
        return LightCurve(lc.time, lc.value, lc.error, lc.domain, {**meta, **lc.meta})
    observed = {band: lc for band, lc in curves.items() if lc.n}
    return MultiBandLightCurve(bands=observed or curves, meta=meta)


# --- sources --------------------------------------------------------------------


def _decompress(name: str, data: bytes) -> tuple[str, bytes]:
    """Strip one compression suffix from ``name``, decompressing ``data``."""
    suffix = Path(name).suffix.lower()
    if suffix in _DECOMPRESSORS:
        return name[: -len(suffix)], _DECOMPRESSORS[suffix](data)
    return name, data


#: One table of a file: the table, the VOTable PARAMs (or table meta) that apply to
#: it, and where it came from.
_TableItem = tuple[Any, dict[str, Any], str | None]


def _votable_tables(source: Any, origin: str) -> Iterator[_TableItem]:
    """Every table of a VOTable, with the PARAMs that apply to it."""
    from astropy.io.votable import parse

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        votable = parse(source, verify="ignore")
        top = {p.name: p.value for p in getattr(votable, "params", [])}

        def walk(resource: Any, inherited: dict[str, Any]) -> Iterator[Any]:
            params = {**inherited, **{p.name: p.value for p in resource.params}}
            for element in resource.tables:
                own = {p.name: p.value for p in element.params}
                table = element.to_table(use_names_over_ids=True)
                yield table, {**params, **own}, origin
            for child in resource.resources:
                yield from walk(child, params)

        for resource in votable.resources:
            yield from walk(resource, top)


def _table_meta(table: Any) -> dict[str, Any]:
    meta = getattr(table, "meta", None)
    return dict(meta) if isinstance(meta, Mapping) else {}


def _bytes_tables(name: str, data: bytes, origin: str) -> Iterator[_TableItem]:
    """Tables of an in-memory file (a zip member), by its name's format suffix."""
    name, data = _decompress(name, data)
    suffix = Path(name).suffix.lower()
    if suffix in _VOTABLE_SUFFIXES:
        yield from _votable_tables(io.BytesIO(data), origin)
        return
    if suffix in {".parquet", ".pq"}:
        import pyarrow.parquet as pq

        yield pq.read_table(io.BytesIO(data)), {}, origin
        return
    from astropy.table import Table

    fmt = {".ecsv": "ascii.ecsv", ".csv": "ascii.csv"}.get(suffix, "fits")
    table = Table.read(io.BytesIO(data), format=fmt)
    yield table, _table_meta(table), origin


def _member_readable(name: str) -> bool:
    base = Path(name).name
    if not base or base.startswith("._") or name.startswith("__MACOSX"):
        return False
    return _format_suffix(Path(name)) in _TABLE_SUFFIXES


def _path_tables(path: Path) -> Iterator[_TableItem]:
    """Every table of a file (a zip archive yields each of its members' tables)."""
    origin = str(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if info.is_dir() or not _member_readable(info.filename):
                    continue
                yield from _bytes_tables(
                    info.filename, archive.read(info), f"{origin}!{info.filename}"
                )
        return
    suffix = _format_suffix(path)
    if suffix in _VOTABLE_SUFFIXES:
        compression = path.suffix.lower()
        if compression in _DECOMPRESSORS:
            data = _DECOMPRESSORS[compression](path.read_bytes())
            yield from _votable_tables(io.BytesIO(data), origin)
        else:
            yield from _votable_tables(str(path), origin)
        return
    table = _read_table_object(path)
    yield table, _table_meta(table), origin


def _expand_path(source: str | os.PathLike[str]) -> list[Path]:
    path = Path(source)
    if path.is_dir():
        return sorted(
            p for p in path.iterdir()
            if p.is_file() and (p.suffix.lower() == ".zip" or _member_readable(p.name))
        )
    if path.exists():
        return [path]
    matches = sorted(Path(p) for p in _glob.glob(os.fspath(source)))
    if not matches:
        raise FileNotFoundError(f"no such file, folder or glob match: {source}")
    return matches


def _is_table(obj: Any) -> bool:
    return (
        hasattr(obj, "colnames")
        or (hasattr(obj, "column_names") and hasattr(obj, "column"))
        or (hasattr(obj, "iloc") and hasattr(obj, "columns"))
    )


def _tables(data: Any) -> Iterator[_TableItem]:
    """Every table in ``data``: a path, a table, a mapping or a list of those."""
    if isinstance(data, (str, os.PathLike)):
        for path in _expand_path(data):
            yield from _path_tables(path)
        return
    if _is_table(data):
        yield data, _table_meta(data), None
        return
    if isinstance(data, Mapping):
        values = list(data.values())
        if values and all(
            isinstance(v, (list, tuple)) and v and all(_is_table(t) for t in v)
            for v in values
        ):
            # astroquery's Gaia.load_data: {file name: [Table, ...]}.
            for name, tables in data.items():
                for table in tables:
                    yield table, _table_meta(table), str(name)
            return
        yield data, {}, None
        return
    if isinstance(data, Iterable) and not isinstance(data, (bytes, bytearray)):
        for item in data:
            yield from _tables(item)
        return
    raise TypeError(f"cannot read Gaia epoch photometry from {type(data).__name__}")


def _options(
    bands: str | Sequence[str],
    domain: Domain | str,
    time: str,
    reject: str,
    error_renormalisation: Any,
) -> _Options:
    single = isinstance(bands, str)
    requested = [bands] if isinstance(bands, str) else list(bands)
    if not requested:
        raise ValueError("bands must name at least one of 'G', 'BP', 'RP'")
    normalised: list[str] = []
    for band in requested:
        name = str(band).strip().upper()
        if name not in GAIA_BANDS:
            raise ValueError(f"unknown Gaia band {band!r}; choose from G, BP, RP")
        if name in normalised:
            raise ValueError(f"band {name!r} requested twice")
        normalised.append(name)
    if time not in _TIME_SYSTEM_LABELS:
        raise ValueError(
            f"time must be 'bjd_tdb', 'bjd_tcb' or 'gaia', got {time!r}"
        )
    if reject not in ("auto", "none", "variability", "photometry"):
        raise ValueError(
            "reject must be 'auto', 'none', 'variability' or 'photometry', "
            f"got {reject!r}"
        )
    dom = coerce_domain(domain)
    if dom is None:
        raise ValueError("domain must be 'magnitude' or 'flux'")
    renormalisation, explicit = _coerce_renormalisation(error_renormalisation)
    return _Options(
        bands=tuple(normalised),
        single=single,
        domain=dom,
        time=time,
        reject=reject,
        renormalisation=renormalisation,
        renormalisation_explicit=explicit,
    )


# --- public readers ---------------------------------------------------------------


def iter_gaia_epoch_photometry(
    data: Any,
    *,
    bands: str | Sequence[str] = GAIA_BANDS,
    domain: Domain | str = Domain.MAGNITUDE,
    time: TimeSystem = "bjd_tdb",
    reject: RejectPolicy = "auto",
    error_renormalisation: RenormalisationInput = "auto",
) -> Iterator[LightCurve | MultiBandLightCurve]:
    """Yield one light curve per source in Gaia epoch-photometry data.

    Parameters
    ----------
    data : path, table, mapping or iterable of those
        Where the epoch photometry is:

        * a file -- VOTable (``.xml``/``.vot``, DataLink's default), ECSV, CSV, FITS
          or Parquet, optionally ``.gz``/``.bz2``/``.xz`` compressed -- holding one
          source (DataLink's ``DATAMODEL_STANDARD``) or many (``DATAMODEL_GAIA``,
          or the archive's DR3 flat table with a ``source_id`` column);
        * a ``.zip`` archive of such files (a multi-source DataLink download);
        * a folder (its readable files, sorted by name) or a glob pattern;
        * an astropy/pandas/pyarrow table or a ``{column: array}`` mapping;
        * the ``{file name: [Table, ...]}`` dictionary returned by astroquery's
          ``Gaia.load_data``;
        * a list of any of these.
    bands : str or sequence of str, default ("G", "BP", "RP")
        Bands to read, in output order (case-insensitive). A single string, e.g.
        ``"G"``, yields single-band :class:`~cuperiod.LightCurve` objects instead
        of :class:`~cuperiod.MultiBandLightCurve`.
    domain : {"magnitude", "flux"}, default "magnitude"
        ``"magnitude"`` reads the Vega magnitudes (``g_mag``, ...) with errors
        ``(2.5 / ln 10) * flux_error / flux``; ``"flux"`` reads the fluxes in e-/s
        with their errors.
    time : {"bjd_tdb", "bjd_tcb", "gaia"}, default "bjd_tdb"
        Time system of the output: barycentric JD in TDB (see
        :func:`gaia_time_to_bjd`), barycentric JD in TCB, or Gaia's native
        ``BJD(TCB) - 2455197.5``. Recorded in the light curve's
        ``meta["time_system"]``.
    reject : {"auto", "none", "variability", "photometry"}, default "auto"
        Which flagged points to drop. Points without a measurement (a non-finite
        time, value or error, a non-positive error, a DR4 G transit with
        ``g_n_obs = 0``) are always dropped.

        * ``"auto"`` -- DR3: the points the variability processing rejected
          (``rejected_by_variability`` / ``variability_flag_*_reject``), DPAC's
          recommendation for time-series work. DR4: nothing further, since its
          epoch photometry carries no variability flags.
        * ``"none"`` -- nothing further.
        * ``"variability"`` -- as ``"auto"`` for DR3; an error for DR4.
        * ``"photometry"`` -- the points the photometric processing excluded from
          the source's mean photometry. DR3: ``rejected_by_photometry`` /
          ``photometry_flag_*_reject``. DR4: bit 6 (excluded by pre-filtering on
          flags) or bit 7 (rejected in source accumulation) of the band's
          ``phot_ccd_proc_flags`` entry; a G transit when all of AF1-AF8 carry
          one. That outlier rejection was made for the *mean* magnitude, so it can
          remove genuine extremes of large-amplitude variables (eclipses, maxima).
    error_renormalisation : "auto", GaiaErrorRenormalisation, path or None
        ESA's DR4 epoch-error renormalisation (see
        :class:`GaiaErrorRenormalisation`): extra flux errors added in quadrature
        before the magnitude errors are formed. ``"auto"`` (default) applies the
        tables bundled with cuPeriod to DR4 data, wherever a band has flux errors,
        and leaves DR3 data alone. A loaded :class:`GaiaErrorRenormalisation` or the
        path of ESA's archive applies those tables instead, and raises if the data
        are not DR4 or lack the flux errors. ``None`` turns it off.

    Yields
    ------
    MultiBandLightCurve or LightCurve
        One per source, in order of first appearance. ``meta`` carries ``"id"``
        and ``"source_id"`` (when known), ``"survey"`` (``"Gaia DR4"`` or
        ``"Gaia DR3"``), ``"time_system"``, ``"errors_renormalised"`` (whether
        ESA's renormalisation was applied to every band) and ``"source"`` (the
        file). A band
        with no remaining point is left out of a multi-band curve (unless every
        band is empty). :func:`cuperiod.batch_periodograms` keys each result by
        ``meta["id"]``, i.e. the ``source_id``.

    Raises
    ------
    ColumnResolutionError
        If a table is not Gaia epoch photometry, or lacks a column the request
        needs.
    FileNotFoundError
        If a path does not exist and matches nothing as a glob pattern.

    Examples
    --------
    >>> for lc in cup.iter_gaia_epoch_photometry("datalink.zip"):    # doctest: +SKIP
    ...     print(lc.meta["source_id"], lc.band_names)
    >>> summary = cup.batch_periodograms(                             # doctest: +SKIP
    ...     cup.iter_gaia_epoch_photometry("datalink.zip"), "GLS", sink="gaia.parquet")
    """
    opts = _options(bands, domain, time, reject, error_renormalisation)
    for table, params, origin in _tables(data):
        names, _getter = _adapt_table(table)
        layout = _detect_layout(names)
        if layout is None:
            where = f" ({origin})" if origin else ""
            raise ColumnResolutionError(
                f"not Gaia epoch photometry{where}: expected the DR4 columns "
                "g_obs_time/g_mag/g_flux/..., the DR3 g_transit_time/..., or the DR3 "
                f"flat time/band/mag table. Columns: {names}"
            )
        for block in _blocks(table, params, origin, layout):
            yield _light_curve(block, layout, opts)


def read_gaia_epoch_photometry(
    data: Any,
    *,
    source_id: int | None = None,
    bands: str | Sequence[str] = GAIA_BANDS,
    domain: Domain | str = Domain.MAGNITUDE,
    time: TimeSystem = "bjd_tdb",
    reject: RejectPolicy = "auto",
    error_renormalisation: RenormalisationInput = "auto",
) -> LightCurve | MultiBandLightCurve:
    """Read one source's Gaia epoch photometry as a light curve.

    Takes the same ``data`` as :func:`iter_gaia_epoch_photometry` and returns its
    one source, or the one named by ``source_id``.

    Parameters
    ----------
    data : path, table, mapping or iterable of those
        See :func:`iter_gaia_epoch_photometry`.
    source_id : int, optional
        The Gaia ``source_id`` to return. Required when ``data`` holds more than
        one source.
    bands, domain, time, reject, error_renormalisation
        See :func:`iter_gaia_epoch_photometry`.

    Returns
    -------
    MultiBandLightCurve or LightCurve
        A :class:`~cuperiod.MultiBandLightCurve` with bands ``"G"``, ``"BP"``,
        ``"RP"`` (those requested and observed), or a single-band
        :class:`~cuperiod.LightCurve` when ``bands`` is one string.

    Raises
    ------
    ValueError
        If ``data`` holds several sources and ``source_id`` is not given.
    InsufficientDataError
        If ``data`` holds no source, or not the requested ``source_id``.

    Examples
    --------
    >>> lc = cup.read_gaia_epoch_photometry("star.xml")             # doctest: +SKIP
    >>> g = cup.read_gaia_epoch_photometry(t, bands="G")            # doctest: +SKIP
    """
    found: LightCurve | MultiBandLightCurve | None = None
    count = 0
    for lc in iter_gaia_epoch_photometry(
        data,
        bands=bands,
        domain=domain,
        time=time,
        reject=reject,
        error_renormalisation=error_renormalisation,
    ):
        if source_id is not None:
            if lc.meta.get("source_id") == int(source_id):
                return lc
            continue
        count += 1
        if count > 1:
            raise ValueError(
                "the data hold more than one Gaia source; pass source_id=... or "
                "read them all with iter_gaia_epoch_photometry()"
            )
        found = lc
    if found is None:
        what = f"source_id {source_id}" if source_id is not None else "any source"
        raise InsufficientDataError(f"no Gaia epoch photometry for {what} in the data")
    return found


__all__ = [
    "GAIA_BANDS",
    "GAIA_MAXIMUM_FREQUENCY",
    "GAIA_TIME_ZERO",
    "GaiaErrorRenormalisation",
    "gaia_time_to_bjd",
    "iter_gaia_epoch_photometry",
    "looks_like_gaia_epoch_photometry",
    "read_gaia_epoch_photometry",
]
