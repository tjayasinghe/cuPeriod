"""Gaia epoch photometry (DR4 and DR3) as cuPeriod light curves.

Gaia DR4 publishes epoch photometry for every source, about 1.2e11 field-of-view
transits in all, through the Gaia archive's DataLink service. Its files are not a
generic light-curve table:

* **Bands live in columns, not rows.** A DR4 row is one transit carrying
  ``g_obs_time, g_flux, g_flux_error, g_mag`` *and* the ``bp_*`` / ``rp_*`` set, each
  band with its own observation time. There is no band column to split on.
* **Times are Gaia's own.** ``*_obs_time`` is the barycentric Julian date in TCB minus
  2455197.5 (:data:`~cuperiod.surveys.gaia.GAIA_TIME_ZERO`, 2010-01-01T00:00 TCB).
  TCB runs ahead of the TDB used for ephemerides, by 18.4-21.1 s over DR4's
  2014-2020 span (19.8 s at J2017.5), growing by about 0.49 s a year.
* **Errors need ESA's renormalisation.** The DR4 known issues ask users to add a
  magnitude-dependent extra flux error in quadrature, from tables ESA publishes
  separately under its Gaia data licence. cuPeriod does not ship them:
  :func:`~cuperiod.download_gaia_error_renormalisation` fetches ESA's archive once,
  and the readers then apply it to DR4 data by default (see
  :class:`~cuperiod.surveys.gaia.GaiaErrorRenormalisation`).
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
import contextlib
import glob as _glob
import gzip
import io
import lzma
import os
import re
import sys
import warnings
import zipfile
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal

import numpy as np

from cuperiod.api import SURVEY_MAXIMUM_FREQUENCY_KEY
from cuperiod.core._coerce import arrow_to_numpy, as_float_array
from cuperiod.core._typing import FloatArray
from cuperiod.core.columns import Domain, coerce_domain
from cuperiod.core.errors import (
    ColumnResolutionError,
    InsufficientDataError,
    _user_stacklevel,
)
from cuperiod.core.lightcurve import (
    LightCurve,
    MultiBandLightCurve,
    _adapt_table,
    _format_suffix,
    _read_table_object,
    _without_bom,
)
from cuperiod.core.votable import ColumnSelection

#: Julian date of Gaia's time origin, 2010 January 1, 0 h TCB. Gaia epoch times are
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

#: Gaia's Vega zero points (DR3, Riello et al. 2021): ``mag = zp - 2.5 log10(flux)``.
#: Used only to look a flux-only table up in ESA's renormalisation tables, whose
#: half-magnitude bins are far coarser than the few hundredths of a magnitude the zero
#: points have moved between releases.
_VEGA_ZERO_POINT: Final = {"G": 25.6874, "BP": 25.3385, "RP": 24.7479}

#: Highest trial frequency (cycles/day) the methods search by default in a Gaia light
#: curve: periods down to about an hour. Gaia's transits come in pairs 106.5 min apart
#: and in visits of consecutive 6-h rotations, which resolve such frequencies. The
#: generic GLS ceiling, ``5 * N / (2 * baseline)`` with ``N`` counting the stacked
#: G/BP/RP points, is about 0.15-0.45 c/d on DR4 sampling (0.05-0.15 c/d for G alone),
#: so nothing shorter than about 2-7 days (7-20 days) would be searched. Set
#: ``maximum_frequency`` in a method's settings to search beyond it.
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
OnError = Literal["raise", "warn", "skip"]

_TIME_SYSTEM_LABELS: Final[dict[str, str]] = {
    "bjd_tdb": "BJD_TDB",
    "bjd_tcb": "BJD_TCB",
    "gaia": "BJD_TCB - 2455197.5",
}

#: File suffixes the readers open (each may also carry .gz/.bz2/.xz).
_VOTABLE_SUFFIXES: Final = frozenset({".xml", ".vot", ".votable"})
_PARQUET_SUFFIXES: Final = frozenset({".parquet", ".pq"})
_TABLE_SUFFIXES: Final = frozenset(
    {".ecsv", ".csv", ".fits", ".fit", ".fts"}
) | _PARQUET_SUFFIXES | _VOTABLE_SUFFIXES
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
        :data:`~cuperiod.surveys.gaia.GAIA_TIME_ZERO`; ``"tdb"`` also applies the
        IAU 2006 TCB->TDB relation (TDB runs behind TCB by 18.4-21.1 s over DR4's
        2014-2020 span, 19.8 s at J2017.5, growing by about 0.49 s a year), giving
        the BJD_TDB in which ephemerides and most period literature are quoted.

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

#: Where ESA publishes the DR4 epoch-photometry error-renormalisation tables.
GAIA_DR4_RENORMALISATION_URL: Final = (
    "https://anonftp.cosmos.esa.int/pub/GAIA_PUBLIC_DATA/Gaia_DR4/"
    "gaia-dr4-coefficients-for-photometric-error-renormalization.zip"
)
#: The archive's name, which a download keeps (and the cache is searched for).
_RENORMALISATION_ARCHIVE: Final = (
    "gaia-dr4-coefficients-for-photometric-error-renormalization.zip"
)
#: The tables the readers apply by default, when set (ESA's zip or its folder).
_RENORMALISATION_ENV: Final = "CUPERIOD_GAIA_RENORMALISATION"
#: cuPeriod's cache folder, when set.
_CACHE_ENV: Final = "CUPERIOD_CACHE_DIR"


@dataclass(frozen=True, eq=False)
class GaiaErrorRenormalisation:
    """ESA's extra epoch-flux errors for Gaia DR4, by band and magnitude.

    The Gaia DR4 known issues state that the published epoch-photometry flux errors
    must be renormalised: an additional flux error, tabulated per band in
    half-magnitude bins, is added in quadrature, interpolating linearly in magnitude
    and holding the end values beyond the table. ESA distributes the tables as
    ``gaia-dr4-coefficients-for-photometric-error-renormalization.zip`` (see
    https://www.cosmos.esa.int/web/gaia/dr4-coefficients-for-photometric-error-renormalization).

    The tables are ESA data under the Gaia data licence (CC BY-NC 3.0 IGO,
    https://www.cosmos.esa.int/web/gaia-users/license), a non-commercial licence, so
    they do not ship with cuPeriod (GPL-3.0-or-later).
    :func:`~cuperiod.download_gaia_error_renormalisation` saves ESA's archive in
    cuPeriod's cache folder once, at your request and under ESA's terms; from then
    on the Gaia readers apply it to DR4 data by default
    (``error_renormalisation="auto"``;
    :func:`~cuperiod.surveys.gaia.find_gaia_error_renormalisation` names the tables
    that uses). :meth:`read` loads any copy of the archive (a newer ESA release, say)
    to pass as ``error_renormalisation=``. The tables are credited to
    ESA/Gaia/DPAC/CU5; cite "Gaia Data Release 4: Photometric calibrations and
    catalogue" (D. W. Evans et al.) when you use them.

    ESA notes that the DR4 variability processing already applied this correction,
    so periods published in the ``vari_*`` tables were derived from renormalised
    errors.

    Attributes
    ----------
    tables : Mapping[str, tuple[numpy.ndarray, numpy.ndarray]]
        Band (``"G"``, ``"BP"``, ``"RP"``) -> ``(magnitude, extra_flux_error)``: the
        bin centres, ascending, and the additional error in e-/s. Read-only: the
        tables :meth:`read` returns are shared by every read of the same file.
    """

    tables: Mapping[str, tuple[FloatArray, FloatArray]]

    def __post_init__(self) -> None:
        # read() hands the same object to every caller of a file, so the arrays are
        # frozen: scaling one in place would silently change every later Gaia read.
        frozen: dict[str, tuple[FloatArray, FloatArray]] = {}
        for band, (mag, extra) in dict(self.tables).items():
            m = np.array(mag, dtype=np.float64).ravel()
            e = np.array(extra, dtype=np.float64).ravel()
            if m.size == 0 or m.shape != e.shape:
                raise ValueError(
                    f"the {band} renormalisation table needs magnitudes and extra "
                    "errors of the same, non-zero length"
                )
            order = np.argsort(m, kind="stable")  # np.interp needs ascending nodes
            m, e = m[order], e[order]
            m.setflags(write=False)
            e.setflags(write=False)
            frozen[str(band)] = (m, e)
        object.__setattr__(self, "tables", MappingProxyType(frozen))

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        # A mappingproxy cannot be pickled, and the tables must be: a process pool
        # handed error_renormalisation=<these tables> pickles them, as does
        # copy.deepcopy. Rebuilding through the constructor freezes them again.
        tables = {band: (m, e) for band, (m, e) in self.tables.items()}
        return type(self), (tables,)

    @classmethod
    def read(cls, path: str | os.PathLike[str]) -> GaiaErrorRenormalisation:
        """Load ESA's coefficient tables from their zip archive or unpacked folder.

        Parameters
        ----------
        path : str or path-like
            The ``.zip`` as ESA distributes it, or a folder holding its
            ``AdditionalErrorsGfov.csv``, ``AdditionalErrorsBp.csv`` and
            ``AdditionalErrorsRp.csv`` (searched recursively). A file rewritten since
            it was last read is read again.

        Raises
        ------
        FileNotFoundError
            If ``path`` does not exist.
        ValueError
            If the file is not a zip archive, or a band's table is missing or
            malformed.
        """
        source = Path(path).expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(f"no such file or folder: {path}")
        return _read_renormalisation(str(source), _file_stamp(source))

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


#: What ``error_renormalisation=`` accepts: ``"auto"`` (the tables
#: :func:`~cuperiod.surveys.gaia.find_gaia_error_renormalisation` names, for DR4
#: data), the loaded tables, the path of ESA's archive (or its unpacked folder), or
#: ``None`` (no renormalisation).
RenormalisationInput = GaiaErrorRenormalisation | str | os.PathLike[str] | None


def _file_stamp(source: Path) -> tuple[Any, ...]:
    """What identifies the current contents of a coefficient archive or folder.

    :meth:`GaiaErrorRenormalisation.read` caches by path *and* this stamp, so a file
    replaced at the same path (a re-downloaded archive, an edited CSV) is read again.
    """
    if source.is_dir():
        stamps = []
        for file in source.rglob("*.csv"):
            if file.name.lower() in _RENORMALISATION_FILES:
                status = file.stat()
                stamps.append((str(file), status.st_mtime_ns, status.st_size))
        return tuple(sorted(stamps))
    status = source.stat()
    return (status.st_mtime_ns, status.st_size)


@lru_cache(maxsize=8)
def _read_renormalisation(
    path: str, stamp: tuple[Any, ...]
) -> GaiaErrorRenormalisation:
    # ``stamp`` only keys the cache (see _file_stamp).
    source = Path(path)
    texts: dict[str, str] = {}
    if source.is_dir():
        for file in source.rglob("*.csv"):
            band = _RENORMALISATION_FILES.get(file.name.lower())
            if band is not None and not file.name.startswith("._"):
                texts[band] = file.read_text(encoding="utf-8")
    else:
        try:
            archive = zipfile.ZipFile(source)
        except zipfile.BadZipFile as exc:
            raise ValueError(
                f"{path}: not ESA's coefficient archive (a zip) or its folder: {exc}"
            ) from None
        with archive:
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
        try:
            mags.append(float(cells[0]))
            extras.append(float(cells[value_col]))
        except (ValueError, IndexError):
            raise ValueError(
                f"{origin}: the {band} renormalisation table is malformed at {line!r}"
            ) from None
    mag = np.asarray(mags, dtype=np.float64)
    extra = np.asarray(extras, dtype=np.float64)
    order = np.argsort(mag, kind="stable")
    mag, extra = mag[order], extra[order]
    if mag.size == 0 or not (np.isfinite(mag).all() and np.isfinite(extra).all()):
        raise ValueError(f"{origin}: the {band} renormalisation table is malformed")
    return mag, extra


def _cache_dir() -> Path:
    """cuPeriod's cache folder: ``$CUPERIOD_CACHE_DIR``, else the platform's own.

    ``%LOCALAPPDATA%\\cuperiod`` on Windows, ``~/Library/Caches/cuperiod`` on macOS,
    ``$XDG_CACHE_HOME/cuperiod`` (``~/.cache/cuperiod``) elsewhere. Nothing is created.
    """
    override = os.environ.get(_CACHE_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA", "").strip()
        root = Path(local) if local else Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Caches"
    else:
        # The XDG spec says to ignore a relative XDG_CACHE_HOME.
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        root = Path(xdg) if xdg and Path(xdg).is_absolute() else Path.home() / ".cache"
    return root / "cuperiod"


def find_gaia_error_renormalisation() -> Path | None:
    """The Gaia DR4 error-renormalisation tables the readers apply by default.

    ``error_renormalisation="auto"`` (the Gaia readers' default) applies the tables
    this names to DR4 data.

    Returns
    -------
    pathlib.Path or None
        The path in the environment variable ``CUPERIOD_GAIA_RENORMALISATION`` (ESA's
        zip archive or its unpacked folder) when it is set, as given; else the
        archive :func:`~cuperiod.download_gaia_error_renormalisation` saved in
        cuPeriod's cache folder, if it is there; else ``None``.
    """
    configured = os.environ.get(_RENORMALISATION_ENV, "").strip()
    if configured:
        return Path(configured).expanduser()
    cached = _cache_dir() / _RENORMALISATION_ARCHIVE
    return cached if cached.is_file() else None


def download_gaia_error_renormalisation(
    destination: str | os.PathLike[str] | None = None,
    *,
    url: str = GAIA_DR4_RENORMALISATION_URL,
    overwrite: bool = False,
) -> Path:
    """Download ESA's Gaia DR4 epoch-photometry error-renormalisation tables.

    ESA asks users of DR4 epoch photometry to renormalise its flux errors with these
    tables (see :class:`~cuperiod.surveys.gaia.GaiaErrorRenormalisation`). cuPeriod
    cannot ship them; run this once and the Gaia readers apply them to DR4 data from
    then on (``error_renormalisation="auto"``).

    The tables are ESA data under the Gaia data licence (CC BY-NC 3.0 IGO,
    https://www.cosmos.esa.int/web/gaia-users/license), credited to ESA/Gaia/DPAC/CU5,
    and are to be cited as "Gaia Data Release 4: Photometric calibrations and
    catalogue" (D. W. Evans et al.). Calling this downloads them from ESA for you,
    under ESA's terms.

    Parameters
    ----------
    destination : str or path-like, optional
        Where to save the archive: a path ending in ``.zip``, or a folder (the file
        keeps ESA's name). Default: cuPeriod's cache folder -- ``$CUPERIOD_CACHE_DIR``
        if set, else ``%LOCALAPPDATA%\\cuperiod`` on Windows,
        ``~/Library/Caches/cuperiod`` on macOS and ``$XDG_CACHE_HOME/cuperiod``
        (``~/.cache/cuperiod``) elsewhere -- which is where the readers look. Saved
        anywhere else, point the environment variable
        ``CUPERIOD_GAIA_RENORMALISATION`` at it, or pass it as
        ``error_renormalisation=``.
    url : str, default :data:`~cuperiod.surveys.gaia.GAIA_DR4_RENORMALISATION_URL`
        Where to download from (ESA's archive).
    overwrite : bool, default False
        Download again even if the file is already there (for a revised release).

    Returns
    -------
    pathlib.Path
        The saved archive. An existing file is returned untouched unless
        ``overwrite`` is true.

    Raises
    ------
    urllib.error.URLError
        If the download fails.
    ValueError
        If what was downloaded is not ESA's coefficient archive; nothing is saved
        then.
    """
    import shutil
    import tempfile
    import urllib.request

    if destination is None:
        target = _cache_dir() / _RENORMALISATION_ARCHIVE
    else:
        target = Path(destination).expanduser()
        if target.suffix.lower() != ".zip":
            target = target / _RENORMALISATION_ARCHIVE
    if target.exists() and not overwrite:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    # Downloaded beside the target and checked before it is moved into place, so the
    # readers never see a partial or wrong file.
    handle, partial = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".part", dir=target.parent
    )
    try:
        with os.fdopen(handle, "wb") as out, urllib.request.urlopen(
            url, timeout=120
        ) as response:
            shutil.copyfileobj(response, out)
        GaiaErrorRenormalisation.read(partial)
        os.replace(partial, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(partial)
        raise
    return target


#: Whether the "ESA's tables are not installed" warning has been given: once per
#: process, at the first DR4 read under ``error_renormalisation="auto"`` without them.
_missing_tables_warned = False


def _warn_missing_renormalisation() -> None:
    global _missing_tables_warned
    if _missing_tables_warned:
        return
    _missing_tables_warned = True
    warnings.warn(
        "Gaia DR4 epoch-photometry errors are read as published, not renormalised: "
        "ESA asks users to add its extra errors, from tables cuPeriod cannot ship "
        "and has not found. Run cuperiod.download_gaia_error_renormalisation() once "
        "(it saves ESA's archive, under ESA's Gaia data licence, in cuPeriod's cache "
        f"folder), or set {_RENORMALISATION_ENV} to the archive or its unpacked "
        "folder. error_renormalisation=None reads without them and without this "
        "warning, which is shown once per session.",
        UserWarning,
        stacklevel=_user_stacklevel(),
    )


def _coerce_renormalisation(
    value: Any,
) -> tuple[GaiaErrorRenormalisation | None, bool, bool]:
    """``(tables, explicit, missing)`` for an ``error_renormalisation=`` argument.

    ``"auto"`` gives the tables :func:`find_gaia_error_renormalisation` names,
    applied only where they can be (DR4 data with flux errors), or none
    (``missing``); anything else is the caller's explicit request.
    """
    if isinstance(value, str) and value == "auto":
        found = find_gaia_error_renormalisation()
        if found is None:
            return None, False, True
        try:
            return GaiaErrorRenormalisation.read(found), False, False
        except FileNotFoundError:
            raise FileNotFoundError(
                f"{_RENORMALISATION_ENV} names {found}, which does not exist"
            ) from None
    if value is None or isinstance(value, GaiaErrorRenormalisation):
        return value, True, False
    if isinstance(value, (str, os.PathLike)):
        return GaiaErrorRenormalisation.read(value), True, False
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


def _has_dr3_columns(lower: set[str]) -> bool:
    """Whether DR3-only columns are present.

    DR3's BP/RP columns have DR4's names (``bp_obs_time``, ...), so a DR3 table
    without its G columns is told from DR4 by its flag and count columns.
    """
    return (
        "g_transit_time" in lower
        or "n_transits" in lower
        or any(
            name.startswith(("variability_flag_", "photometry_flag_")) for name in lower
        )
    )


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
        release = "Gaia DR3" if _has_dr3_columns(lower) else "Gaia DR4"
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


#: DataLink retrieval types, as DataLink's file names carry them
#: (``XP_SAMPLED-Gaia DR3 <source_id>.xml``, ``..._COMBINED.xml``, ``..._RAW.xml``).
_DATALINK_PRODUCT: Final = re.compile(
    r"(?<![A-Z0-9])(EPOCH_PHOTOMETRY|EPOCH_ASTROMETRY|XP_SAMPLED|XP_CONTINUOUS"
    r"|MCMC_GSPPHOT|MCMC_GSP_PHOT|MCMC_MSC|RVS|EPOCH_RV\w*|EPOCH_RADIAL_VELOCIT\w*"
    r"|EPOCH_SPECTR\w*|MEAN_SPECTR\w*)(?![A-Z0-9])"
)


def _base_name(origin: str | None) -> str:
    """The file name in an origin (a path, ``archive.zip!member`` or a dict key)."""
    return re.split(r"[\\/!]", origin or "")[-1]


def _gaia_product(names: Iterable[str], origin: str | None) -> str | None:
    """The Gaia DataLink product a table holds (``"EPOCH_ASTROMETRY"``, ...), from
    its columns or else its file name, or ``None`` if neither says."""
    names = list(names)
    if looks_like_gaia_epoch_photometry(names):
        return "EPOCH_PHOTOMETRY"
    # Imported here: gaia_astrometry imports this module.
    from cuperiod.surveys.gaia_astrometry import looks_like_gaia_epoch_astrometry

    if looks_like_gaia_epoch_astrometry(names):
        return "EPOCH_ASTROMETRY"
    match = _DATALINK_PRODUCT.search(_base_name(origin))
    return None if match is None else match.group(1)


def _other_gaia_product(names: list[str], origin: str | None) -> str | None:
    """For a table inside a container: the other Gaia product it holds, to pass over
    (a DataLink download may hold several retrieval types), or ``None``."""
    if _detect_layout(names) is not None:
        return None
    product = _gaia_product(names, origin)
    return None if product in (None, "EPOCH_PHOTOMETRY") else product


# --- reading columns ------------------------------------------------------------


def _is_missing_cell(cell: Any) -> bool:
    return cell is None or cell is np.ma.masked or (
        isinstance(cell, float) and np.isnan(cell)
    )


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
    first = next(
        (v for v in values if not _is_missing_cell(v) and len(str(v).strip())), None
    )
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


#: Text tokens for a missing entry, and for booleans, as CSV writers spell them
#: (JSON's ``null``, astropy's ``--`` for a masked entry, Python's ``None``/``nan``).
_MISSING_TOKENS: Final = frozenset({"", "null", "none", "nan", "na", "<na>", "--"})
_TRUE_TOKENS: Final = frozenset({"true", "t"})
_FALSE_TOKENS: Final = frozenset({"false", "f"})
_BRACKETS: Final = re.compile(r"[\[\]()]")


def _text_value(token: str) -> float:
    """One text entry as a float: missing as NaN, a boolean as 1/0."""
    text = token.strip().strip("'\"").strip().lower()
    if text in _MISSING_TOKENS:
        return np.nan
    if text in _TRUE_TOKENS:
        return 1.0
    if text in _FALSE_TOKENS:
        return 0.0
    return float(text)


def _parse_text_cell(text: str) -> FloatArray:
    """An array cell written as text: ``"[1.0, 2.0, null]"``, ``"(1,2)"``, ``"1 2"``."""
    body = _BRACKETS.sub(" ", text).strip()
    if not body:
        return np.empty(0)
    tokens = body.split(",") if "," in body else body.split()
    return np.array([_text_value(token) for token in tokens], dtype=np.float64)


def _cell_to_float(cell: Any, name: str = "array") -> FloatArray:
    """One array cell as float64, masked/null entries as NaN; a null cell is empty."""
    if _is_missing_cell(cell):
        return np.empty(0)
    if isinstance(cell, (str, bytes)):
        text = (
            cell.decode("utf-8", errors="replace") if isinstance(cell, bytes) else cell
        )
        try:
            return _parse_text_cell(text)
        except ValueError:
            raise ColumnResolutionError(
                f"Gaia column {name!r}: cannot read the array cell {text[:80]!r}"
            ) from None
    if isinstance(cell, np.ma.MaskedArray):
        return np.ma.filled(cell.astype(np.float64), np.nan).ravel()
    return np.asarray(
        [np.nan if v is None else v for v in cell] if isinstance(cell, list) else cell,
        dtype=np.float64,
    ).ravel()


def _float_column(column: Any, name: str) -> FloatArray:
    return as_float_array(column, name=f"Gaia column {name!r}", ndim=1)


def _id_column(column: Any, name: str = "source_id") -> np.ndarray:
    """An identifier column (``source_id``, ``transit_id``) as exact int64.

    Gaia identifiers reach ~7e18, far past float64's exact integers (2**53 ~ 9e15),
    so they must never pass through a float conversion: neighbouring source_ids
    would merge. An object column of Python integers is accepted.
    """
    module = type(column).__module__
    if module.startswith("pyarrow"):
        values: Any = column.to_numpy(zero_copy_only=False)
    elif module.startswith("pandas"):
        values = column.to_numpy()
    else:
        values = np.ma.filled(np.ma.asarray(column), -1)
    out = np.asarray(values)
    if out.dtype.kind == "O":
        cells = out.ravel().tolist()
        if all(
            isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
            for v in cells
        ):
            out = np.array(cells, dtype=np.int64)
    if out.dtype.kind not in "iu":
        raise ColumnResolutionError(
            f"the Gaia identifier column {name!r} holds {out.dtype} values, not "
            "integers"
        )
    return out.astype(np.int64, copy=False).ravel()


def _text_cells(column: Any) -> list[str]:
    """A column's cells as stripped strings (bytes decoded, missing as "")."""
    if type(column).__module__.startswith("pyarrow"):
        cells: Any = arrow_to_numpy(column)
    elif type(column).__module__.startswith("pandas"):
        cells = np.asarray(column, dtype=object)
    else:
        cells = np.ma.filled(np.ma.asarray(column, dtype=object), None)
    out = []
    for cell in np.asarray(cells, dtype=object).ravel():
        if _is_missing_cell(cell):
            out.append("")
        elif isinstance(cell, bytes):
            out.append(cell.decode("utf-8", errors="replace").strip())
        else:
            out.append(str(cell).strip())
    return out


def _int_column(column: Any, name: str) -> np.ndarray:
    """An integer/boolean flag column as int64, missing entries as 0.

    Booleans written as words (``True``/``false``, as a CSV holds them and astropy's
    CSV reader keeps them, as strings) are read as 1/0.
    """
    try:
        values = _float_column(column, name)
    except (TypeError, ValueError):
        parsed = []
        for cell in _text_cells(column):
            try:
                parsed.append(_text_value(cell))
            except ValueError:
                raise ColumnResolutionError(
                    f"Gaia column {name!r} holds {cell!r}, which is not a flag value"
                ) from None
        values = np.asarray(parsed, dtype=np.float64)
    return np.where(np.isfinite(values), values, 0.0).astype(np.int64)


def _flag_matrix(column: Any, n_rows: int) -> np.ndarray:
    """``phot_ccd_proc_flags`` as an ``(n_rows, 12)`` int64 array, missing as 0.

    The column is 2-D, or holds one 12-entry cell per row: pyarrow lists, Python
    objects, or text as a CSV writes it (``"[0,0,...]"``, a string column once
    astropy has read it).
    """
    kind = getattr(getattr(column, "dtype", None), "kind", "")
    values = np.zeros((n_rows, _CCD_FLAG_WIDTH), dtype=np.float64)
    if type(column).__module__.startswith("pyarrow") or (
        getattr(column, "ndim", 1) == 1 and kind in ("O", "U", "S")
    ):
        for i, cell in enumerate(_to_object_cells(column)[:n_rows]):
            entries = _cell_to_float(cell, "phot_ccd_proc_flags")[:_CCD_FLAG_WIDTH]
            values[i, : entries.size] = entries
    elif n_rows:  # reshape(0, -1) cannot infer the width of an empty column
        flat = np.asarray(np.ma.filled(np.ma.asarray(column).astype(np.float64), 0.0))
        matrix = flat.reshape(n_rows, -1)[:, :_CCD_FLAG_WIDTH]
        values[:, : matrix.shape[1]] = matrix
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


#: DataLink's per-source file name, ``EPOCH_PHOTOMETRY-Gaia DR4 <source_id>.xml``.
_NAMED_SOURCE_ID: Final = re.compile(r"Gaia[ _]DR\d+[ _]+(\d+)(?:\.|$)", re.IGNORECASE)


def _source_id_from_name(origin: str | None) -> int | None:
    """The ``source_id`` a DataLink file name carries, or ``None``."""
    match = _NAMED_SOURCE_ID.search(_base_name(origin))
    if match is None:
        return None
    value = int(match.group(1))
    return value if value < 2**63 else None


def _row_count(column: Any) -> int | None:
    """A column's number of rows, or ``None`` for a scalar."""
    if isinstance(column, (str, bytes)):
        return None
    try:
        return len(column)
    except TypeError:  # a number, or a 0-d array
        return None


#: Columns a ``{column: array}`` mapping may give once for the whole table.
_PER_TABLE_COLUMNS: Final = frozenset({"source_id", "solution_id"})


def _blocks(
    table: Any, params: Mapping[str, Any], origin: str | None, layout: _Layout
) -> Iterator[_Block]:
    """Split one table into per-source blocks of row-aligned columns."""
    names, getter = _adapt_table(table)
    actual = {name.lower(): name for name in reversed(names)}
    raw = {low: getter(name) for low, name in actual.items()}
    table_sid = _source_ids_from_params(params)
    time_name = next(iter(layout.bands.values())).time
    if not layout.flat and any(
        _is_cell_array(raw[columns.time]) for columns in layout.bands.values()
    ):
        # One row per source, each column holding that source's per-transit array
        # (a band no source has, all its cells null, is not among them).
        cells = {
            name: _to_object_cells(column)
            for name, column in raw.items()
            if _is_cell_array(column)
        }
        sids = _id_column(raw["source_id"]) if "source_id" in raw else None
        for i in range(len(next(iter(cells.values())))):
            block = {name: _from_cell(name, cells[name][i]) for name in cells}
            sid = int(sids[i]) if sids is not None else table_sid
            yield _Block(sid, block, origin)
        return
    # One row per transit (DR4) or per transit and band (DR3 flat).
    n_rows = len(_float_column(raw[time_name], time_name))
    if n_rows == 0:
        return  # no source here, whichever columns the empty table has
    for name, column in raw.items():
        size = _row_count(column)
        if size == n_rows:
            continue
        if size is None or (size == 1 and name in _PER_TABLE_COLUMNS):
            # A value given once for the table (a mapping's scalar source_id).
            one = _id_column(column, name) if name == "source_id" else column
            raw[name] = np.repeat(np.asarray(one).ravel()[:1], n_rows)
            continue
        raise ColumnResolutionError(
            f"Gaia column {name!r} holds {size} values, but {time_name!r} holds "
            f"{n_rows}"
        )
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
        flat = _cell_to_float(cell, name)
        flat = np.where(np.isfinite(flat), flat, 0.0).astype(np.int64)
        if flat.size % _CCD_FLAG_WIDTH:
            return np.zeros((0, _CCD_FLAG_WIDTH), dtype=np.int64)
        return flat.reshape(-1, _CCD_FLAG_WIDTH)
    return _cell_to_float(cell, name)


def _band_labels(column: Any) -> np.ndarray:
    """A band column as upper-case strings (bytes decoded, missing as "")."""
    return np.asarray([cell.upper() for cell in _text_cells(column)], dtype=object)


def _flat_table_is_gaia(table: Any, names: list[str]) -> bool:
    """Whether a flat ``time``/``band``/``mag`` table is Gaia's: it has a Gaia-only
    column, or its band column holds Gaia's labels (``G``, ``BP``, ``RP``) only."""
    if looks_like_gaia_epoch_photometry(names):
        return True
    _names, getter = _adapt_table(table)
    band = next(name for name in names if name.lower() == "band")
    labels = {cell for cell in _text_cells(getter(band)) if cell}
    return labels <= set(GAIA_BANDS)


#: Integer identifiers the reader keeps exact when they are integers (see
#: :func:`_id_column`). Nothing reads transit_id or solution_id, so other types are
#: kept as they are rather than refused.
_OTHER_ID_COLUMNS: Final = frozenset({"transit_id", "solution_id"})


def _materialise(name: str, column: Any, n_rows: int) -> np.ndarray:
    """A whole column as an ndarray that can be indexed by row numbers."""
    if name == "phot_ccd_proc_flags":
        return _flag_matrix(column, n_rows)
    if name == "band":
        return _band_labels(column)
    if name == "source_id":
        return _id_column(column, name)
    if name in _OTHER_ID_COLUMNS:
        with contextlib.suppress(ColumnResolutionError):
            return _id_column(column, name)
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
    #: ``"auto"`` found no tables: DR4 errors stay as published, with a warning.
    renormalisation_missing: bool
    on_error: str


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
    return np.asarray(_int_column(block.columns[name], name) != 0, dtype=bool)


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
    meta: Mapping[str, Any],
) -> LightCurve | None:
    """One band of one source, or ``None`` if the table has no such band.

    Its meta is ``meta`` (the source's survey keys, so that a band taken out of a
    multi-band curve keeps the survey's search ceiling) plus ``"band"`` and
    ``"errors_renormalised"``.
    """
    cols = layout.bands.get(band)
    if cols is None:
        return None
    rows: np.ndarray | slice = slice(None)
    if layout.flat:
        rows = np.flatnonzero(np.asarray(block.columns["band"]) == band)
    whose = "" if block.source_id is None else f" for source {block.source_id}"

    time = _column(block, cols.time)
    time = None if time is None else time[rows]
    if time is None or time.size == 0:
        # A null or empty array cell (one row per source): the band was not observed.
        empty = np.empty(0)
        return LightCurve(
            empty, empty, empty, opts.domain,
            {**meta, "band": band, "errors_renormalised": renorm is not None},
        )

    n_time = time.size

    def aligned(values: np.ndarray, name: str) -> np.ndarray:
        # Array cells of one source must match its time cell entry for entry.
        if values.shape[0] != n_time:
            raise ColumnResolutionError(
                f"Gaia column {name!r} holds {values.shape[0]} entries{whose}, but "
                f"{cols.time!r} holds {n_time}"
            )
        return values

    def get(name: str | None) -> FloatArray | None:
        column = _column(block, name)
        return None if column is None or name is None else aligned(column[rows], name)

    mag, flux = get(cols.mag), get(cols.flux)
    flux_error, over = get(cols.flux_error), get(cols.flux_over_error)
    magnitude = opts.domain is Domain.MAGNITUDE
    if magnitude and mag is None:
        raise ColumnResolutionError(
            f"this Gaia table has no {band} magnitude column; read it with "
            "domain='flux'"
        )
    if not magnitude and flux is None:
        raise ColumnResolutionError(
            f"this Gaia table has no {band} flux column; read it with "
            "domain='magnitude'"
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_flux = flux_error
        if sigma_flux is None and flux is not None and over is not None:
            sigma_flux = np.abs(flux / over)
        # A magnitude error is relative to the flux: without a flux column it is the
        # published flux_over_error, which the renormalisation can only rescale when
        # the flux error itself is there too.
        usable = sigma_flux is not None and (
            not magnitude or flux is not None or over is not None
        )
        if renorm is not None and not usable:
            if opts.renormalisation_explicit:
                raise ColumnResolutionError(
                    f"error_renormalisation needs the {band} flux error, with the flux "
                    "or flux_over_error; this table's columns for that band lack them"
                )
            renorm = None  # "auto": nothing to renormalise in this band
        published = sigma_flux
        if renorm is not None:
            assert sigma_flux is not None
            if mag is not None:
                ref_mag = mag
            elif flux is not None:
                # ESA's tables are in Vega magnitudes: a flux-only table is looked up
                # at the magnitude its flux gives with Gaia's zero point.
                ref_mag = _VEGA_ZERO_POINT[band] - 2.5 * np.log10(flux)
            else:  # no magnitude to look up: the table's faint end
                ref_mag = np.full(time.size, np.nan)
            sigma_flux = renorm.apply(band, sigma_flux, ref_mag)
        if magnitude:
            assert mag is not None
            value = mag
            if sigma_flux is not None and flux is not None:
                error: FloatArray | None = np.where(
                    flux > 0.0, _MAG_PER_DEX * sigma_flux / flux, np.nan
                )
            elif over is not None:
                error = _MAG_PER_DEX / over
                if renorm is not None:
                    # The published relative error, scaled as the flux error was.
                    assert sigma_flux is not None and published is not None
                    error = error * (sigma_flux / published)
            else:
                error = None
        else:
            assert flux is not None
            value, error = flux, sigma_flux

    keep = np.isfinite(time) & np.isfinite(value)
    if error is not None:
        keep &= np.isfinite(error) & (error > 0.0)
    if band == "G" and "g_n_obs" in block.columns:
        # No AF CCD contributed to this transit's G flux.
        n_obs = _int_column(block.columns["g_n_obs"], "g_n_obs")[rows]
        keep &= aligned(n_obs, "g_n_obs") != 0
    rejected = _rejected(block, layout, band, rows, opts)
    if rejected is not None:
        keep &= ~aligned(rejected, "the rejection flags")
    return LightCurve(
        time=_convert_time(time[keep], opts.time),
        value=value[keep],
        error=None if error is None else error[keep],
        domain=opts.domain,
        meta={**meta, "band": band, "errors_renormalised": renorm is not None},
    )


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
    if layout.release != "Gaia DR4":
        if renorm is not None and opts.renormalisation_explicit:
            raise ValueError(
                "error_renormalisation: ESA's coefficients are for Gaia DR4 epoch "
                f"photometry, and this table is {layout.release}"
            )
        renorm = None
    elif opts.renormalisation_missing:
        _warn_missing_renormalisation()
    curves: dict[str, LightCurve] = {}
    for band in opts.bands:
        lc = _band_light_curve(block, layout, band, opts, renorm, meta)
        if lc is not None:
            curves[band] = lc
    if not curves:
        raise ColumnResolutionError(
            f"this Gaia table has none of the requested bands {list(opts.bands)}"
        )
    meta["errors_renormalised"] = all(
        lc.meta["errors_renormalised"] for lc in curves.values()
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

#: What reading a damaged file or archive member raises: parse errors (ValueError,
#: astropy's and pyarrow's included), a cut-off compressed stream (EOFError,
#: lzma.LZMAError, gzip's OSError), a corrupt deflate stream (zlib.error, from gzip
#: and from a deflated zip member: it derives from Exception alone), a bad zip
#: (BadZipFile).
_READ_ERRORS: Final = (
    ValueError, EOFError, OSError, zipfile.BadZipFile, lzma.LZMAError, zlib.error
)


def _votable_tables(
    source: Path | bytes, origin: str, columns: ColumnSelection = None
) -> list[_TableItem]:
    """Every table of a VOTable, with the PARAMs that apply to it.

    The whole file is parsed (by :func:`cuperiod.core.votable.read_votable`, which
    refuses external data and raises service errors) before anything is returned,
    so nothing of the parse leaks into the caller's loop. ``columns`` narrows what
    is decoded (see there).
    """
    from cuperiod.core.votable import read_votable

    tables = read_votable(source, origin=origin, columns=columns)
    return [(table, params, origin) for table, params in tables]


def _table_meta(table: Any) -> dict[str, Any]:
    meta = getattr(table, "meta", None)
    return dict(meta) if isinstance(meta, Mapping) else {}


def _bytes_tables(
    name: str, data: bytes, origin: str, columns: ColumnSelection = None
) -> list[_TableItem]:
    """Tables of an in-memory file (a zip member), by its name's format suffix.

    ``columns`` narrows what a VOTable decodes; other formats are read whole.
    """
    name, data = _decompress(name, data)
    suffix = Path(name).suffix.lower()
    if suffix in _VOTABLE_SUFFIXES:
        return _votable_tables(data, origin, columns)
    if suffix in _PARQUET_SUFFIXES:
        import pyarrow.parquet as pq

        return [(pq.read_table(io.BytesIO(data)), {}, origin)]
    from astropy.table import Table

    fmt = {".ecsv": "ascii.ecsv", ".csv": "ascii.csv"}.get(suffix, "fits")
    table = Table.read(io.BytesIO(data), format=fmt)
    if fmt == "ascii.csv":
        table = _without_bom(table)
    return [(table, _table_meta(table), origin)]


def _file_tables(
    path: Path, origin: str, columns: ColumnSelection = None
) -> list[_TableItem]:
    """Every table of one (non-zip) file (``columns`` as for :func:`_bytes_tables`)."""
    suffix = _format_suffix(path)
    if suffix in _VOTABLE_SUFFIXES:
        return _votable_tables(path, origin, columns)  # read_votable decompresses
    if suffix in _PARQUET_SUFFIXES and path.suffix.lower() in _DECOMPRESSORS:
        # pyarrow cannot read a compressed file: decompress it first.
        return _bytes_tables(path.name, path.read_bytes(), origin)
    table = _read_table_object(path)
    return [(table, _table_meta(table), origin)]


def _member_readable(name: str) -> bool:
    base = Path(name).name
    if not base or base.startswith("._") or name.startswith("__MACOSX"):
        return False
    return _format_suffix(Path(name)) in _TABLE_SUFFIXES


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


def _is_votable_element(obj: Any) -> bool:
    """Whether ``obj`` is a parsed VOTable TABLE (astropy's ``TableElement``), as
    astroquery's ``Gaia.load_data`` returns them."""
    return (
        hasattr(obj, "to_table") and hasattr(obj, "params") and hasattr(obj, "fields")
    )


def _element_item(element: Any, origin: str | None) -> _TableItem:
    from cuperiod.core.votable import table_from_element

    table, params = table_from_element(element)
    return table, params, origin


def _is_astroquery_dict(data: Mapping[Any, Any]) -> bool:
    """astroquery's ``Gaia.load_data`` result: ``{file name: [table, ...]}``, the
    tables astropy ``Table`` objects or (for VOTables) ``TableElement`` objects; a file
    holding no table (an error document) has an empty list.

    A dictionary whose every list is empty (one source whose DataLink answer was an
    error document) has no table to tell it by, but its keys are file names with a
    table format's suffix, which a ``{column: values}`` mapping's are not.
    """
    values = list(data.values())
    if not values or not all(isinstance(v, (list, tuple)) for v in values):
        return False
    if not all(_is_table(t) or _is_votable_element(t) for v in values for t in v):
        return False
    return any(len(v) for v in values) or all(
        isinstance(key, str) and _member_readable(key) for key in data
    )


@dataclass
class _Walk:
    """The settings and findings of one :func:`_tables` call."""

    skip: Callable[[list[str], str | None], str | None] | None
    on_error: str
    #: Which columns of a VOTable to decode (see read_votable's ``columns``).
    columns: ColumnSelection = None
    #: ``(origin, product)`` of the tables passed over.
    skipped: list[tuple[str, str]] = field(default_factory=list)


def _error_name(exc: BaseException) -> str:
    """The name of ``exc``'s class, with its module when the name alone says
    nothing (``zlib.error`` rather than ``error``)."""
    name = type(exc).__name__
    return f"{type(exc).__module__}.{name}" if name.islower() else name


def _unreadable(origin: str, exc: BaseException, on_error: str) -> None:
    """A file or archive member could not be read: raise (naming it), or warn."""
    if on_error == "raise":
        if origin in str(exc) or getattr(exc, "filename", None) is not None:
            raise exc  # already names the file
        raise ValueError(
            f"{origin}: cannot be read ({_error_name(exc)}: {exc})"
        ) from exc
    if on_error == "warn":
        warnings.warn(
            f"{origin}: skipped, it cannot be read ({_error_name(exc)}: {exc})",
            UserWarning,
            stacklevel=_user_stacklevel(),
        )


def _emit(item: _TableItem, contained: bool, walk: _Walk) -> Iterator[_TableItem]:
    """Yield one table, unless it is another product inside a container."""
    table, params, origin = item
    if _source_ids_from_params(params) is None:
        named = _source_id_from_name(origin)
        if named is not None:
            # DataLink's per-source file keeps source_id as a PARAM, which a table
            # read by astropy (or astroquery) has lost; its file name still has it.
            params = {**params, "source_id": named}
    if contained and walk.skip is not None:
        names, _getter = _adapt_table(table)
        product = walk.skip(list(names), origin)
        if product is not None:
            walk.skipped.append((origin or "a table", product))
            return
    yield table, params, origin


def _path_items(path: Path, walk: _Walk, contained: bool) -> Iterator[_TableItem]:
    """Every table of a file; a zip archive yields each of its members' tables."""
    origin = str(path)
    if path.suffix.lower() == ".zip":
        try:
            archive = zipfile.ZipFile(path)
        except _READ_ERRORS as exc:
            _unreadable(origin, exc, walk.on_error)
            return
        with archive:
            for info in archive.infolist():
                if info.is_dir() or not _member_readable(info.filename):
                    continue
                member = f"{origin}!{info.filename}"
                try:
                    items = _bytes_tables(
                        info.filename, archive.read(info), member, walk.columns
                    )
                except _READ_ERRORS as exc:
                    _unreadable(member, exc, walk.on_error)
                    continue
                for item in items:
                    yield from _emit(item, True, walk)
        return
    try:
        items = _file_tables(path, origin, walk.columns)
    except _READ_ERRORS as exc:
        _unreadable(origin, exc, walk.on_error)
        return
    for item in items:
        yield from _emit(item, contained, walk)


def _walk(data: Any, walk: _Walk, contained: bool) -> Iterator[_TableItem]:
    if isinstance(data, (str, os.PathLike)):
        path = Path(data)
        expanded = path.is_dir() or not path.exists()  # a folder or a glob pattern
        for member in _expand_path(data):
            yield from _path_items(member, walk, contained or expanded)
        return
    if _is_votable_element(data):
        yield from _emit(_element_item(data, None), contained, walk)
        return
    if _is_table(data):
        yield from _emit((data, _table_meta(data), None), contained, walk)
        return
    if isinstance(data, Mapping):
        if _is_astroquery_dict(data):
            for name, tables in data.items():
                if not tables and walk.on_error != "skip":
                    warnings.warn(
                        f"{name}: skipped, astroquery found no table in this file "
                        "(a service's error document?)",
                        UserWarning,
                        stacklevel=_user_stacklevel(),
                    )
                for table in tables:
                    item: _TableItem = (
                        _element_item(table, str(name))
                        if _is_votable_element(table)
                        else (table, _table_meta(table), str(name))
                    )
                    yield from _emit(item, True, walk)
            return
        yield from _emit((data, {}, None), contained, walk)
        return
    if isinstance(data, Iterable) and not isinstance(data, (bytes, bytearray)):
        for item in data:
            yield from _walk(item, walk, contained=True)
        return
    raise TypeError(f"cannot read Gaia epoch photometry from {type(data).__name__}")


def _tables(
    data: Any,
    *,
    skip: Callable[[list[str], str | None], str | None] | None = None,
    on_error: str = "raise",
    columns: ColumnSelection = None,
) -> Iterator[_TableItem]:
    """Every table in ``data``: a path, a table, a mapping or a list of those.

    Yields ``(table, params, origin)``: the table; the VOTable PARAMs (or table meta)
    that apply to it, with the ``source_id`` a DataLink file name carries when they
    have none; and where it came from (``None`` for a table given directly).

    Parameters
    ----------
    skip : callable, optional
        ``skip(column_names, origin)``, asked about each table found in a container
        (a zip archive, a folder, a glob, a list, astroquery's dictionary) but not
        about one given directly: the other Gaia product the table holds, to be
        passed over, or ``None`` to yield it. The tables passed over are named in one
        UserWarning once the iteration ends.
    on_error : {"raise", "warn", "skip"}, default "raise"
        A file or archive member that cannot be read (truncated, corrupt, a
        service's error document): raise an error naming it, or pass over it with
        a UserWarning, or silently.
    columns : collection of str, or callable, optional
        Which columns of a VOTable file to decode (see
        :func:`cuperiod.core.votable.read_votable`); tables in other formats, and
        tables given directly, keep every column.
    """
    walk = _Walk(skip=skip, on_error=on_error, columns=columns)
    yield from _walk(data, walk, contained=False)
    if walk.skipped:
        listed = ", ".join(
            f"{origin} ({product})" for origin, product in walk.skipped[:5]
        )
        more = len(walk.skipped) - 5
        warnings.warn(
            f"passed over {len(walk.skipped)} table(s) holding other Gaia products: "
            f"{listed}{f' and {more} more' if more > 0 else ''}",
            UserWarning,
            stacklevel=_user_stacklevel(),
        )


def _options(
    bands: str | Sequence[str],
    domain: Domain | str,
    time: str,
    reject: str,
    error_renormalisation: Any,
    on_error: str,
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
    if on_error not in ("raise", "warn", "skip"):
        raise ValueError(
            f"on_error must be 'raise', 'warn' or 'skip', got {on_error!r}"
        )
    dom = coerce_domain(domain)
    if dom is None:
        raise ValueError("domain must be 'magnitude' or 'flux'")
    renormalisation, explicit, missing = _coerce_renormalisation(error_renormalisation)
    return _Options(
        bands=tuple(normalised),
        single=single,
        domain=dom,
        time=time,
        reject=reject,
        renormalisation=renormalisation,
        renormalisation_explicit=explicit,
        renormalisation_missing=missing,
        on_error=on_error,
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
    on_error: OnError = "raise",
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
        * the ``{file name: [table, ...]}`` dictionary returned by astroquery's
          ``Gaia.load_data`` (VOTable ``TableElement`` objects or astropy tables);
        * a list of any of these.

        Inside a zip, a folder, a glob, a list or astroquery's dictionary, tables of
        another Gaia product (epoch astrometry, XP spectra, ...: a DataLink download
        of several retrieval types) are passed over, with one warning naming them.
        A per-source file read as a table, whose ``source_id`` PARAM is lost, takes
        the ``source_id`` from its DataLink file name.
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
        :func:`~cuperiod.surveys.gaia.gaia_time_to_bjd`), barycentric JD in TCB, or
        Gaia's native ``BJD(TCB) - 2455197.5``. Recorded in the light curve's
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
        :class:`~cuperiod.surveys.gaia.GaiaErrorRenormalisation`): extra flux errors
        added in quadrature before the magnitude errors are formed. ``"auto"``
        (default) applies the tables
        :func:`~cuperiod.surveys.gaia.find_gaia_error_renormalisation` names (once
        :func:`~cuperiod.download_gaia_error_renormalisation` has saved them, or
        ``CUPERIOD_GAIA_RENORMALISATION`` points at them) to DR4 data, wherever a
        band has flux errors, and leaves DR3 data alone; without them DR4 errors
        stay as published, with a warning (once per session). A loaded
        :class:`~cuperiod.surveys.gaia.GaiaErrorRenormalisation` or the path of ESA's
        archive applies those tables instead, and raises if the data are not DR4 or
        lack the flux errors. ``None`` turns it off.
    on_error : {"raise", "warn", "skip"}, default "raise"
        What to do with a file or zip member that cannot be read (truncated,
        corrupt, a service's error document): raise an error that names it, or
        pass over it -- with a warning, or silently -- and read the rest.

    Yields
    ------
    MultiBandLightCurve or LightCurve
        One per source, in order of first appearance. ``meta`` carries ``"id"``
        and ``"source_id"`` (when known), ``"survey"`` (``"Gaia DR4"`` or
        ``"Gaia DR3"``), ``"time_system"``, ``"errors_renormalised"`` (whether
        ESA's renormalisation was applied to every band) and ``"source"`` (the
        file); each band's own light curve carries the same keys (its own
        ``"errors_renormalised"``) and ``"band"``. A band with no remaining point is
        left out of a multi-band curve (unless every band is empty).
        :func:`cuperiod.batch_periodograms` keys each result by ``meta["id"]``,
        i.e. the ``source_id``.

    Raises
    ------
    ColumnResolutionError
        If a table is not Gaia epoch photometry, or lacks a column the request
        needs.
    FileNotFoundError
        If a path does not exist and matches nothing as a glob pattern.
    ValueError
        If a file cannot be read (with ``on_error="raise"``; the message names
        it), or a VOTable is a service's error report (its message is quoted).

    Warns
    -----
    UserWarning
        When DR4 data are read under ``error_renormalisation="auto"`` without ESA's
        tables (once per session); when tables of other Gaia products were passed
        over; when a file was passed over under ``on_error="warn"``, or astroquery's
        dictionary lists a file with no table; when a VOTable says the service cut
        its result short (``QUERY_STATUS="OVERFLOW"``).

    Examples
    --------
    >>> for lc in cup.iter_gaia_epoch_photometry("datalink.zip"):    # doctest: +SKIP
    ...     print(lc.meta["source_id"], lc.band_names)
    >>> summary = cup.batch_periodograms(                             # doctest: +SKIP
    ...     cup.iter_gaia_epoch_photometry("datalink.zip"), "GLS", sink="gaia.parquet")
    """
    opts = _options(bands, domain, time, reject, error_renormalisation, on_error)
    for table, params, origin in _tables(
        data, skip=_other_gaia_product, on_error=opts.on_error
    ):
        names, _getter = _adapt_table(table)
        layout = _detect_layout(names)
        where = f" ({origin})" if origin else ""
        if layout is None:
            raise ColumnResolutionError(
                f"not Gaia epoch photometry{where}: expected the DR4 columns "
                "g_obs_time/g_mag/g_flux/..., the DR3 g_transit_time/..., or the DR3 "
                f"flat time/band/mag table. Columns: {names}"
            )
        if layout.flat and not _flat_table_is_gaia(table, list(names)):
            raise ColumnResolutionError(
                f"not Gaia epoch photometry{where}: a time/band/mag table is read as "
                "Gaia DR3's flat layout only when its bands are Gaia's (G, BP, RP) "
                "or it has a Gaia column (transit_id, rejected_by_variability, "
                "flux_over_error)"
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
    on_error: OnError = "raise",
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
    bands, domain, time, reject, error_renormalisation, on_error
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
        on_error=on_error,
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
    "GAIA_DR4_RENORMALISATION_URL",
    "GAIA_MAXIMUM_FREQUENCY",
    "GAIA_TIME_ZERO",
    "GaiaErrorRenormalisation",
    "download_gaia_error_renormalisation",
    "find_gaia_error_renormalisation",
    "gaia_time_to_bjd",
    "iter_gaia_epoch_photometry",
    "looks_like_gaia_epoch_photometry",
    "read_gaia_epoch_photometry",
]
