"""Gaia DR4 epoch astrometry as :class:`~cuperiod.AlongScanSeries`.

DR4's ``epoch_astrometry`` (DataLink, retrieval type ``EPOCH_ASTROMETRY``) has one row
per source and field-of-view transit, with per-CCD arrays of ten entries (SM, AF1 to
AF9; AF9 is masked on CCD row 4). Per the DR4 documentation (section 4.5.1 and the
data model):

* ``centroid_pos_al`` is the along-scan local-plane coordinate ``w`` (mas) of the image
  centroid, counted from the tangent point ``(ra0, dec0)`` -- the source's mean position
  at J2017.5 from the standard solution;
* ``scan_pos_angle`` is the position angle ``theta`` of the scan (deg), with
  ``dw/d(alpha*) = sin(theta)`` and ``dw/d(delta) = cos(theta)``;
* ``parallax_factor_al`` is ``dw/d(parallax)``. ``colour_factor_al`` (mas um) is the
  derivative of ``w`` with respect to the effective wavenumber the centroids were
  computed with, ``nu_eff_used_in_astrometry``: a source whose true effective
  wavenumber (DR4's ``pseudocolour``) is larger by ``d`` is measured
  ``colour_factor_al * d`` *below* the model. The reader therefore enters the column
  with its sign reversed, so that the fitted coefficient is ``d`` itself:
  ``pseudocolour = nu_eff_used_in_astrometry + coefficient``;
* ``obs_time_tcb`` is each CCD's observation time in ns since J2010.0 (TCB) and
  ``obs_time_bary_corr`` the barycentric correction (ns, TCB(barycentric) - TCB(at
  Gaia)) of the transit;
* AGIS weighted each CCD by ``1 / (centroid_pos_error_al**2 +
  agis_source_excess_noise**2)``; ``used_by_agis_al`` says which CCDs it used. It also
  held the pseudocolour to a Gaussian prior of 0.085 um^-1 about
  ``nu_eff_used_in_astrometry`` (not ``nu_eff_error``), which the reader gives the
  colour term (:data:`AGIS_COLOUR_PRIOR`).

With these the single-star model reproduces DR4's published parallaxes and proper
motions, fitting each CCD with the colour term and its prior
(:func:`read_gaia_epoch_astrometry` does all three by default); on the June 2026
pre-release sample, see the astrometry guide for the figures.

**Source excess noise and orbits.** AGIS fitted a single star to every source, so for
a binary the unmodelled orbit becomes "source excess noise" (Gaia BH3: 6.6 mas against
0.09-mas centroids). Added to the errors it would hide the very signal an orbit search
looks for, so it is left out by default (``source_excess_noise=False``); set it to
``True`` to reproduce AGIS's weights.

**Grossly wrong centroids.** ESA lists a small fraction of ``centroid_pos_al`` values
as grossly wrong (attitude excursions near data gaps), and AGIS left them out; their
processing flags are often clear, so the flags cannot find them. The default
``ccds="agis"`` keeps AGIS's selection. ``"af"`` and ``"all"`` bring back what AGIS
rejected, so they screen out a CCD far from the other CCDs of its transit
(``outlier_threshold``): the ten CCDs of a transit see the source within 44 s, so no
orbit, parallax or proper motion can set one of them apart. On the pre-release sample
a single such centroid (205 mas, 1034 sigma off) otherwise moves a star's parallax by
30 sigma, and one SM centroid lies 46 arcsec off.
"""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, Final, Literal

import numpy as np

from cuperiod.astrometry.series import AlongScanSeries
from cuperiod.core.errors import ColumnResolutionError, InsufficientDataError
from cuperiod.core.lightcurve import _adapt_table
from cuperiod.surveys.gaia import (
    _TIME_SYSTEM_LABELS,
    OnError,
    TimeSystem,
    _convert_time,
    _gaia_product,
    _id_column,
    _source_ids_from_params,
    _tables,
    _to_object_cells,
)

#: J2017.5 (TCB), DR4's reference epoch, on Gaia's time scale (days since J2010.0).
J2017_5_GAIA_TIME: Final = 2739.375

#: The standard deviation, um^-1, of the Gaussian prior AGIS put on a source's
#: pseudocolour about ``nu_eff_used_in_astrometry`` (the DR4 data model: a constant,
#: not the source's ``nu_eff_error``). The readers' default ``colour_prior``.
AGIS_COLOUR_PRIOR: Final = 0.085

#: Nanoseconds per day.
_NS_PER_DAY: Final = 86_400.0e9

#: Columns that identify an epoch-astrometry table.
_REQUIRED: Final = (
    "centroid_pos_al",
    "centroid_pos_error_al",
    "scan_pos_angle",
    "parallax_factor_al",
    "obs_time_tcb",
)

#: Every column the reader uses (lower case). A DataLink file has 37; the others are
#: never read.
_USED_COLUMNS: Final = frozenset(
    {
        *_REQUIRED,
        "source_id",
        "ra0",
        "dec0",
        "agis_source_excess_noise",
        "obs_time_bary_corr",
        "colour_factor_al",
        "nu_eff_used_in_astrometry",
        "used_by_agis_al",
    }
)

#: How far apart (deg) two rows' ``ra0``/``dec0`` may lie and still be one source. The
#: tangent point is one value per source; any two Gaia sources lie much further apart.
_SAME_POSITION_DEG: Final = 1e-6

CcdSelection = Literal["agis", "af", "all"]
Combine = Literal["transit", "ccd"]

_DTYPES: Final[dict[str, Any]] = {"f": np.float64, "i": np.int64, "b": np.bool_}
_FILLS: Final[dict[str, Any]] = {"f": np.nan, "i": 0, "b": False}


def looks_like_gaia_epoch_astrometry(names: Iterable[str]) -> bool:
    """Whether a table with these column names is Gaia epoch astrometry."""
    lower = {str(name).lower() for name in names}
    return all(column in lower for column in _REQUIRED)


def _columns_to_decode(names: Sequence[str]) -> frozenset[str] | None:
    """The columns of a VOTable worth decoding: of an epoch-astrometry table only
    those the reader uses (13 of a DataLink file's 37, which saves about 45% of the
    memory a multi-source file takes); any other table whole, since it may be another
    Gaia product, which the reader recognises (and passes over) by its columns."""
    return _USED_COLUMNS if looks_like_gaia_epoch_astrometry(names) else None


# --- per-CCD arrays ----------------------------------------------------------------


def _parse_text(cell: str | bytes) -> list[Any]:
    text = cell.decode() if isinstance(cell, bytes) else cell
    text = text.strip().replace("(", "[").replace(")", "]")
    parsed = json.loads(text) if text else []
    return list(parsed)


def _row_values(cell: Any) -> tuple[np.ndarray, np.ndarray]:
    """One per-CCD cell as ``(values, present)``: object array and its validity."""
    if cell is None:
        return np.empty(0, dtype=object), np.empty(0, dtype=bool)
    if isinstance(cell, (str, bytes)):
        items = _parse_text(cell)
        values = np.array(items, dtype=object)
        return values, np.array([v is not None for v in items], dtype=bool)
    if isinstance(cell, np.ma.MaskedArray):
        return np.asarray(cell.data).ravel(), ~np.ma.getmaskarray(cell).ravel()
    values = np.asarray(cell).ravel()
    if values.dtype.kind == "O":
        present = np.array([v is not None for v in values], dtype=bool)
        return values, present
    return values, np.ones(values.size, dtype=bool)


def _typed(values: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """``values`` (one row's cells) converted to ``kind``, plus where that worked."""
    if values.dtype.kind == "O":
        ok = np.array([v is not None for v in values], dtype=bool)
        filler = _FILLS[kind]
        values = np.array([filler if v is None else v for v in values])
    else:
        ok = np.ones(values.size, dtype=bool)
    if kind == "f" or values.dtype.kind == "f":
        # A null entry of an Arrow integer or boolean list arrives as NaN in a float
        # cell: it is missing, not a number to cast (NaN cast to int64 warns and
        # gives -2**63; cast to bool it is True).
        floats = values.astype(np.float64)
        ok &= np.isfinite(floats)
        if kind == "f":
            return floats, ok
        values = np.where(ok, floats, 0.0)
    if kind == "i":
        return values.astype(np.int64), ok
    return values.astype(bool), ok


def _cells(column: Any) -> list[Any]:
    """Each row's cell of a variable-length array column (``None`` where masked).

    astropy reads a VOTable ``arraysize="*"`` column as a ``MaskedColumn`` of array
    cells. Its data and mask are taken whole: indexing it row by row builds a masked
    scalar per row, which made reading a large file several times slower.
    """
    if isinstance(column, np.ndarray) and column.ndim == 1 and column.dtype.kind == "O":
        cells: list[Any] = np.asarray(np.ma.getdata(column)).tolist()
        mask = np.ma.getmaskarray(column)
        if mask.any():
            return [None if m else c for c, m in zip(cells, mask.tolist(), strict=True)]
        return cells
    return _to_object_cells(column)


def _matrix(
    column: Any, width: int | None, kind: str
) -> tuple[np.ndarray, np.ndarray]:
    """A per-CCD column as an ``(n_rows, width)`` array plus a presence mask.

    ``kind`` is ``"f"`` (float64, missing as NaN), ``"i"`` (int64 kept exact -- the
    nanosecond times exceed float64's exact integers -- missing as 0) or ``"b"``
    (bool, missing as False). ``width=None`` takes the longest cell's. Fixed-width
    columns (a 2-D array) convert at once; variable-length ones (VOTable
    ``arraysize="*"``) are concatenated and scattered into place in one step when
    their cells are numeric arrays, and parsed row by row otherwise (text, lists).
    """
    dtype, fill = _DTYPES[kind], _FILLS[kind]
    if getattr(column, "ndim", 1) == 2 and getattr(column, "dtype", None) is not None:
        masked = np.ma.asarray(column)
        n_rows, n_cols = masked.shape
        width = n_cols if width is None else width
        data, ok = _typed(np.asarray(masked.data).ravel(), kind)
        ok &= ~np.ma.getmaskarray(masked).ravel()
        data, ok = data.reshape(n_rows, n_cols), ok.reshape(n_rows, n_cols)
        out = np.full((n_rows, width), fill, dtype=dtype)
        present = np.zeros((n_rows, width), dtype=bool)
        n = min(n_cols, width)
        out[:, :n] = np.where(ok[:, :n], data[:, :n], fill)
        present[:, :n] = ok[:, :n]
        return out, present
    cells = _cells(column)
    fast_rows: list[int] = []
    fast: list[np.ndarray] = []
    slow: list[int] = []
    for i, cell in enumerate(cells):
        if isinstance(cell, np.ndarray) and cell.dtype.kind in "biuf":
            fast_rows.append(i)
            fast.append(cell)
        elif cell is not None:
            slow.append(i)
    if kind == "i" and len({cell.dtype for cell in fast}) > 1:
        # Concatenating int and float cells would round the nanosecond counts.
        slow = sorted(slow + fast_rows)
        fast_rows, fast = [], []
    parsed = {i: _row_values(cells[i]) for i in slow}
    lengths = np.array([cell.size for cell in fast], dtype=np.intp)
    if width is None:
        sizes = [int(lengths.max(initial=0))] + [v.size for v, _ in parsed.values()]
        width = max(sizes)
    out = np.full((len(cells), width), fill, dtype=dtype)
    present = np.zeros((len(cells), width), dtype=bool)
    if fast:
        data = np.concatenate([np.ma.getdata(cell).ravel() for cell in fast])
        mask = np.concatenate([np.ma.getmaskarray(cell).ravel() for cell in fast])
        values, ok = _typed(data, kind)
        ok &= ~mask
        starts = np.cumsum(lengths) - lengths
        row = np.repeat(np.asarray(fast_rows, dtype=np.intp), lengths)
        col = np.arange(data.size) - np.repeat(starts, lengths)
        keep = col < width
        row, col, values, ok = row[keep], col[keep], values[keep], ok[keep]
        out[row, col] = np.where(ok, values, fill)
        present[row, col] = ok
    for i, (values, valid) in parsed.items():
        n = min(values.size, width)
        if n == 0:
            continue
        converted, ok = _typed(values[:n], kind)
        ok &= valid[:n]
        out[i, :n] = np.where(ok, converted, fill)
        present[i, :n] = ok
    return out, present


def _scalar(raw: Mapping[str, Any], name: str, n_rows: int) -> np.ndarray:
    """A per-row scalar column as float64 (NaN when absent)."""
    from cuperiod.core._coerce import as_float_array

    if name not in raw:
        return np.full(n_rows, np.nan)
    return as_float_array(raw[name], name=f"Gaia column {name!r}", ndim=1)


# --- one table -----------------------------------------------------------------------


def _columns(
    names: list[str], getter: Any, ccds: str
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], Any]:
    """The per-CCD matrices, per-row scalars and ``source_id`` column of a table."""
    actual = {name.lower(): name for name in reversed(names)}
    # Only the columns the reader uses are touched (a DataLink file has 37).
    raw = {low: getter(name) for low, name in actual.items() if low in _USED_COLUMNS}
    if "obs_time_bary_corr" not in raw:
        raise ColumnResolutionError(
            "Gaia epoch astrometry needs the 'obs_time_bary_corr' column: without it "
            "the CCD times are at Gaia, not barycentric (off by up to 8 minutes)"
        )
    if ccds == "agis" and "used_by_agis_al" not in raw:
        raise ColumnResolutionError(
            "ccds='agis' needs the 'used_by_agis_al' column, which DataLink's "
            "EPOCH_ASTROMETRY files carry. Without it, ccds='af' reads every AF CCD "
            "with a centroid, including those AGIS rejected (its outlier screen "
            "removes only the grossly wrong ones)"
        )
    w, _ = _matrix(raw["centroid_pos_al"], None, "f")
    if w.shape[1] == 0:
        w = np.full((w.shape[0], 1), np.nan)
    n_rows, width = w.shape
    err, _ = _matrix(raw["centroid_pos_error_al"], width, "f")
    angle, _ = _matrix(raw["scan_pos_angle"], width, "f")
    t_ns, t_ok = _matrix(raw["obs_time_tcb"], width, "i")
    if "used_by_agis_al" in raw:
        used, _ = _matrix(raw["used_by_agis_al"], width, "b")
    else:
        used = np.ones_like(w, dtype=bool)
    if "colour_factor_al" in raw:
        colour_factor, _ = _matrix(raw["colour_factor_al"], width, "f")
    else:
        colour_factor = np.full_like(w, np.nan)
    arrays = {"w": w, "err": err, "angle": angle, "t": t_ns, "t_ok": t_ok,
              "used": used, "colour": colour_factor}
    scalars = {
        "bary": _scalar(raw, "obs_time_bary_corr", n_rows),
        "parallax": _scalar(raw, "parallax_factor_al", n_rows),
        "excess": _scalar(raw, "agis_source_excess_noise", n_rows),
        "ra0": _scalar(raw, "ra0", n_rows),
        "dec0": _scalar(raw, "dec0", n_rows),
        "nu_eff": _scalar(raw, "nu_eff_used_in_astrometry", n_rows),
    }
    return arrays, scalars, raw.get("source_id")


def _one_source(scalars: Mapping[str, np.ndarray], origin: str | None) -> None:
    """Refuse a table without ``source_id`` whose rows hold several sources.

    ``ra0``/``dec0`` (the tangent point) is one value per source, so rows that
    disagree on it come from different stars -- e.g. per-source tables stacked after
    astropy dropped their ``source_id`` PARAM. Read as one series they would give one
    meaningless fit.
    """
    for name in ("ra0", "dec0"):
        values = scalars[name][np.isfinite(scalars[name])]
        spread = float(np.ptp(values)) if values.size else 0.0
        if spread > _SAME_POSITION_DEG:
            where = f" ({origin})" if origin else ""
            raise ColumnResolutionError(
                f"Gaia epoch astrometry without a source_id column{where} holds rows "
                f"of several sources (their {name} differ by up to {spread:.6g} deg). "
                "Keep the source_id column, or pass each source's file or table on "
                "its own"
            )


# --- one source ----------------------------------------------------------------------


def _gross_outliers(
    w: np.ndarray,
    err: np.ndarray,
    excess: np.ndarray,
    measured: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """CCDs more than ``threshold * hypot(err, excess)`` from their transit's AF median.

    The median is taken over the transit's measured AF CCDs (not the SM, whose
    centroids are biased), whether AGIS used them or not. Within a transit the true
    ``w`` changes only through the colour term, by hundredths of a mas, and the
    source excess noise stands in for the calibration noise AGIS allowed for: on the
    DR4 pre-release sample this drops none of the CCDs AGIS used at a threshold of 10.
    """
    af = np.where(measured, w, np.nan)
    af[:, : min(1, af.shape[1])] = np.nan
    median = np.full(w.shape[0], np.nan)
    has = np.isfinite(af).any(axis=1)
    if has.any():
        median[has] = np.nanmedian(af[has], axis=1)
    scale = np.hypot(err, excess[:, None])
    with np.errstate(invalid="ignore"):
        return np.asarray(np.abs(w - median[:, None]) > threshold * scale)


def _series(
    rows: np.ndarray,
    arrays: Mapping[str, np.ndarray],
    scalars: Mapping[str, np.ndarray],
    source_id: int | None,
    origin: str | None,
    *,
    combine: str,
    ccds: str,
    source_excess_noise: bool,
    colour: bool,
    colour_prior: float | None,
    time: str,
    outlier_threshold: float | None,
) -> AlongScanSeries:
    w = arrays["w"][rows]
    err = arrays["err"][rows]
    angle = arrays["angle"][rows]
    t_ns = arrays["t"][rows]
    t_ok = arrays["t_ok"][rows]
    bary = scalars["bary"][rows]
    width = w.shape[1]
    measured = np.isfinite(w) & np.isfinite(err) & (err > 0.0) & t_ok & (t_ns > 0)
    measured &= np.isfinite(angle)
    # A transit without a barycentric correction cannot be timed; on DR4 files only
    # transits without any centroid lack one.
    measured &= np.isfinite(bary)[:, None]
    select = measured.copy()
    if ccds != "all":
        select[:, : min(1, width)] = False  # the SM CCD: errors underestimated
    if ccds == "agis":
        select &= arrays["used"][rows]
    excess = scalars["excess"][rows]
    excess = np.where(np.isfinite(excess), excess, 0.0)
    screen = outlier_threshold if ccds != "agis" else None
    n_outliers = 0
    if screen is not None:
        gross = select & _gross_outliers(w, err, excess, measured, screen)
        n_outliers = int(gross.sum())
        select &= ~gross
    variance = err * err
    if source_excess_noise:
        variance = variance + (excess * excess)[:, None]
    factor = scalars["parallax"][rows]
    # Negated: the coefficient is then the correction added to nu_eff_used (see the
    # module docstring), DR4's pseudocolour minus nu_eff_used_in_astrometry.
    colour_factor = -arrays["colour"][rows]
    use_colour = colour and bool(np.isfinite(colour_factor[select]).any())
    if use_colour:
        # A CCD without a colour factor cannot take part in the colour fit.
        select &= np.isfinite(colour_factor)
    weight = np.where(select, 1.0 / np.where(select, variance, 1.0), 0.0)
    bary = np.where(np.isfinite(bary), bary, 0.0)
    # Barycentric time per CCD in days since J2010.0 (TCB). float64 resolves the
    # nanosecond counts to ~30 ns, far below anything an orbit fit can notice.
    t_days = (t_ns.astype(np.float64) + bary[:, None]) / _NS_PER_DAY
    if combine == "transit":
        total = weight.sum(axis=1)
        keep = total > 0.0
        weight, total = weight[keep], total[keep]
        values = {
            "w": np.sum(weight * np.nan_to_num(w[keep]), axis=1) / total,
            "t": np.sum(weight * np.nan_to_num(t_days[keep]), axis=1) / total,
            "angle": np.arctan2(
                np.sum(weight * np.sin(np.nan_to_num(np.radians(angle[keep]))), axis=1),
                np.sum(weight * np.cos(np.nan_to_num(np.radians(angle[keep]))), axis=1),
            ),
            "err": 1.0 / np.sqrt(total),
            "f": factor[keep],
        }
        if use_colour:
            values["colour"] = (
                np.sum(weight * np.nan_to_num(colour_factor[keep]), axis=1) / total
            )
    else:
        row_index, ccd_index = np.nonzero(select)
        values = {
            "w": w[row_index, ccd_index],
            "t": t_days[row_index, ccd_index],
            "angle": np.radians(angle[row_index, ccd_index]),
            "err": np.sqrt(variance[row_index, ccd_index]),
            "f": factor[row_index],
        }
        if use_colour:
            values["colour"] = colour_factor[row_index, ccd_index]
    order = np.argsort(values["t"], kind="stable")
    values = {k: v[order] for k, v in values.items()}
    meta: dict[str, Any] = {}
    if source_id is not None:
        meta["id"] = source_id
        meta["source_id"] = source_id
    meta.update(
        {
            "survey": "Gaia DR4",
            "time_system": _TIME_SYSTEM_LABELS[time],
            "reference_epoch_label": "J2017.5",
            "ra0": _first_finite(scalars["ra0"][rows]),
            "dec0": _first_finite(scalars["dec0"][rows]),
            "nu_eff_used_in_astrometry": _first_finite(scalars["nu_eff"][rows]),
            "agis_source_excess_noise": _first_finite(scalars["excess"][rows]),
            "source_excess_noise_applied": bool(source_excess_noise),
            "combine": combine,
            "ccds": ccds,
            "outlier_threshold": screen,
            "colour_prior": colour_prior if use_colour else None,
            "n_outliers": n_outliers,
            "n_transits": int(select.any(axis=1).sum()),
        }
    )
    if origin is not None:
        meta["source"] = origin
    reference = float(_convert_time(np.array([J2017_5_GAIA_TIME]), time)[0])
    return AlongScanSeries(
        time=_convert_time(values["t"], time),
        abscissa=values["w"],
        error=values["err"],
        scan_angle=values["angle"],
        parallax_factor=values["f"],
        nuisance={"colour": values["colour"]} if "colour" in values else {},
        reference_epoch=reference,
        meta=meta,
        nuisance_prior=(
            {"colour": colour_prior}
            if "colour" in values and colour_prior is not None
            else {}
        ),
    )


def _first_finite(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite[0]) if finite.size else float("nan")


def _positive(value: Any, name: str) -> float | None:
    """``value`` as a positive Python float, or ``None``; anything else raises."""
    if value is None:
        return None
    number = math.nan
    # float() accepts text ("10") and booleans (True is 1.0), neither of which is a
    # number the caller meant; nor is an array, even of one element.
    if not isinstance(value, (str, bytes, bool, np.bool_)) and np.ndim(value) == 0:
        with contextlib.suppress(TypeError, ValueError, OverflowError):
            number = float(value)
    if not (math.isfinite(number) and number > 0.0):
        raise ValueError(f"{name} must be a positive number or None, got {value!r}")
    return number


def _options(
    combine: str,
    ccds: str,
    time: str,
    outlier_threshold: Any,
    on_error: str = "raise",
) -> float | None:
    """Check the options; return ``outlier_threshold`` as a Python float (or None)."""
    if combine not in ("transit", "ccd"):
        raise ValueError(f"combine must be 'transit' or 'ccd', got {combine!r}")
    if ccds not in ("agis", "af", "all"):
        raise ValueError(f"ccds must be 'agis', 'af' or 'all', got {ccds!r}")
    if time not in _TIME_SYSTEM_LABELS:
        raise ValueError(f"time must be 'bjd_tdb', 'bjd_tcb' or 'gaia', got {time!r}")
    if on_error not in ("raise", "warn", "skip"):
        raise ValueError(
            f"on_error must be 'raise', 'warn' or 'skip', got {on_error!r}"
        )
    return _positive(outlier_threshold, "outlier_threshold")


# --- inputs --------------------------------------------------------------------------


def _other_product(names: list[str], origin: str | None) -> str | None:
    """For a table inside a container: the other Gaia product it holds, to pass over,
    or ``None`` to read it.

    A DataLink download often holds several retrieval types (astroquery's
    ``load_data`` fetches them all by default). Only a table recognised as another
    product, by its columns or its DataLink file name, is passed over. Any other
    table is read, so that one named as epoch astrometry, or not recognised at all
    (a malformed table, a stray file), raises an error naming the columns it lacks
    instead of quietly dropping out of a batch -- as the photometry reader does.
    """
    if looks_like_gaia_epoch_astrometry(names):
        return None
    product = _gaia_product(names, origin)
    return None if product in (None, "EPOCH_ASTROMETRY") else product


# --- public readers ------------------------------------------------------------------


def iter_gaia_epoch_astrometry(
    data: Any,
    *,
    combine: Combine = "ccd",
    ccds: CcdSelection = "agis",
    source_excess_noise: bool = False,
    colour: bool = True,
    colour_prior: float | None = AGIS_COLOUR_PRIOR,
    time: TimeSystem = "bjd_tdb",
    outlier_threshold: float | None = 10.0,
    on_error: OnError = "raise",
) -> Iterator[AlongScanSeries]:
    """Yield one :class:`~cuperiod.AlongScanSeries` per source.

    Parameters
    ----------
    data : path, table, mapping or iterable of those
        Gaia DR4 ``epoch_astrometry``: a DataLink file (VOTable, ECSV, CSV, FITS,
        Parquet; compressed or not), a zip of them, a folder, a glob, a table, the
        dictionary astroquery's ``Gaia.load_data`` returns, or a list of these --
        exactly as :func:`cuperiod.iter_gaia_epoch_photometry` takes them. Inside a
        zip, a folder, a glob, a list or astroquery's dictionary, tables of other
        DataLink products (epoch photometry, spectra, ...; recognised by their
        columns or DataLink file name) are passed over with one warning. Any other
        table, and a file or table given on its own, must be epoch astrometry.
    combine : {"ccd", "transit"}, default "ccd"
        ``"ccd"`` keeps every CCD measurement, as AGIS fitted them; this reproduces
        DR4's published solutions. ``"transit"`` averages each transit's selected
        CCDs (inverse-variance weights) into one measurement, about nine times fewer
        points. The orbit and the five astrometric parameters see the same
        information either way (their model columns are constant over the 44 s of a
        transit): on the DR4 pre-release sample they move by a quarter of a sigma or
        less (about a third at the published orbital periods). But
        ``colour_factor_al`` varies from CCD to CCD, and averaging gives up that
        leverage on the colour term, which moves by up to 1.3 sigma for single
        stars and about 3 sigma for the binaries. The periodogram's power depends on
        the choice too: per CCD, the within-transit scatter stays in the
        single-star chi-square.
    ccds : {"agis", "af", "all"}, default "agis"
        Which CCD measurements to use:

        * ``"agis"`` -- the AF CCDs AGIS used along scan (``used_by_agis_al``),
          its outlier rejection included. This reproduces DR4.
        * ``"af"`` -- every AF CCD with a centroid, including those (and whole
          transits) AGIS rejected. ESA's grossly wrong centroids among them are
          screened out (``outlier_threshold``); transits AGIS rejected as a whole
          are kept, since they may hold orbital signal: on the pre-release sample
          they move one single star's proper motion by 5.7 sigma from DR4.
        * ``"all"`` -- the SM CCD too, whose errors the documentation calls
          significantly underestimated (and whose centroids are often tens of mas
          off), screened in the same way.
    source_excess_noise : bool, default False
        Add ``agis_source_excess_noise`` to each CCD's variance, as AGIS did. Off by
        default: for a binary the excess noise *is* the unmodelled orbit.
    colour : bool, default True
        Include ``colour_factor_al``, with its sign reversed, as the nuisance column
        ``"colour"``: its coefficient is then the correction *added* to
        ``nu_eff_used_in_astrometry`` (um^-1), i.e. ``meta["nu_eff_used_in_astrometry"]
        + fit.parameters["colour"]`` is DR4's ``pseudocolour``. Needed to reproduce
        DR4's six-parameter solutions.
    colour_prior : float or None, default 0.085
        The standard deviation (um^-1) of a Gaussian prior on that correction,
        centred on 0, as AGIS used
        (:data:`~cuperiod.surveys.gaia_astrometry.AGIS_COLOUR_PRIOR`; it becomes the
        series' ``nuisance_prior``). It matters for faint stars, whose centroids
        constrain the colour poorly: without it their parallaxes and proper motions
        differ from DR4's by up to 0.16 sigma on the pre-release sample. ``None``
        leaves the colour term free.
    time : {"bjd_tdb", "bjd_tcb", "gaia"}, default "bjd_tdb"
        Time system of the output (see :func:`cuperiod.surveys.gaia.gaia_time_to_bjd`).
        The series' reference epoch is J2017.5 in the same system. Times are
        barycentric in every system.
    outlier_threshold : float or None, default 10.0
        With ``ccds="af"`` or ``"all"``, drop a CCD whose centroid lies more than this
        many times ``hypot(centroid_pos_error_al, agis_source_excess_noise)`` from
        the median of its transit's AF centroids: ESA's grossly wrong centroids,
        which AGIS rejected. All CCDs of a transit see the source within 44 s, so
        an orbit cannot trigger it. ``None`` keeps every CCD. Not applied with
        ``"agis"``, whose selection already leaves them out. Any positive real
        number (not text or a boolean); it is applied, and recorded in ``meta``, as
        a float.
    on_error : {"raise", "warn", "skip"}, default "raise"
        What to do with a file or zip member that cannot be read (truncated,
        corrupt, a service's error document): raise an error that names it, or
        pass over it -- with a warning, or silently -- and read the rest. As in
        :func:`cuperiod.iter_gaia_epoch_photometry`.

    Yields
    ------
    AlongScanSeries
        One per source, in order of first appearance, sorted by time. ``meta`` has
        ``id`` and ``source_id``, ``ra0``/``dec0`` (deg; the position the abscissae
        are counted from), ``nu_eff_used_in_astrometry``,
        ``agis_source_excess_noise``, ``n_transits`` (transits with a selected
        CCD), ``n_outliers`` (CCDs the outlier screen dropped), ``source`` (the
        file) and the options used (``outlier_threshold`` is ``None`` when no
        screen was applied, ``colour_prior`` when no colour term was fitted).

    Raises
    ------
    ColumnResolutionError
        If a table is not Gaia epoch astrometry (unless, inside a container, it is
        recognised as another Gaia product), or a container holds none (only other
        products); if a table lacks
        ``obs_time_bary_corr`` (the times could not be made barycentric) or, with
        ``ccds="agis"``, ``used_by_agis_al``; or if a table without a
        ``source_id`` column holds rows of several sources (differing ``ra0`` /
        ``dec0``).

    Warns
    -----
    UserWarning
        Once, after the last source, naming the tables of other products passed over
        in a container.
    """
    threshold = _options(combine, ccds, time, outlier_threshold, on_error)
    options: dict[str, Any] = {
        "combine": combine, "ccds": ccds, "colour": colour, "time": time,
        "colour_prior": _positive(colour_prior, "colour_prior"),
        "source_excess_noise": source_excess_noise,
        "outlier_threshold": threshold,
    }
    passed_over: list[str] = []

    def skip(names: list[str], origin: str | None) -> str | None:
        product = _other_product(names, origin)
        if product is not None:
            passed_over.append(product)
        return product

    found = False
    for table, params, origin in _tables(
        data, skip=skip, on_error=on_error, columns=_columns_to_decode
    ):
        names, getter = _adapt_table(table)
        if not looks_like_gaia_epoch_astrometry(names):
            where = f" ({origin})" if origin else ""
            raise ColumnResolutionError(
                f"not Gaia epoch astrometry{where}: expected the DR4 columns "
                f"{', '.join(_REQUIRED)}. Columns: {names}"
            )
        found = True
        arrays, scalars, source_ids = _columns(names, getter, ccds)
        del table, getter  # the matrices hold all the reader needs
        n_rows = arrays["w"].shape[0]
        if source_ids is None:
            _one_source(scalars, origin)
            yield _series(
                np.arange(n_rows), arrays, scalars, _source_ids_from_params(params),
                origin, **options,
            )
            continue
        sids = _id_column(source_ids)
        order = np.argsort(sids, kind="stable")
        uniq, first, counts = np.unique(
            sids[order], return_index=True, return_counts=True
        )
        for k in np.argsort(order[first], kind="stable"):
            rows = np.sort(order[first[k] : first[k] + counts[k]])
            yield _series(rows, arrays, scalars, int(uniq[k]), origin, **options)
    if passed_over and not found:
        raise ColumnResolutionError(
            f"no Gaia epoch astrometry in the data: its {len(passed_over)} table(s) "
            f"hold other products ({', '.join(sorted(set(passed_over)))})"
        )


def read_gaia_epoch_astrometry(
    data: Any,
    *,
    source_id: int | None = None,
    combine: Combine = "ccd",
    ccds: CcdSelection = "agis",
    source_excess_noise: bool = False,
    colour: bool = True,
    colour_prior: float | None = AGIS_COLOUR_PRIOR,
    time: TimeSystem = "bjd_tdb",
    outlier_threshold: float | None = 10.0,
    on_error: OnError = "raise",
) -> AlongScanSeries:
    """Read one source's Gaia DR4 epoch astrometry.

    Takes the same ``data`` and options as :func:`iter_gaia_epoch_astrometry` and
    returns its one source, or the one named by ``source_id``.

    Raises
    ------
    ValueError
        If ``data`` holds several sources and ``source_id`` is not given.
    InsufficientDataError
        If ``data`` holds no source, or not the requested one.
    ColumnResolutionError
        As :func:`iter_gaia_epoch_astrometry`.
    """
    found: AlongScanSeries | None = None
    count = 0
    for series in iter_gaia_epoch_astrometry(
        data, combine=combine, ccds=ccds, source_excess_noise=source_excess_noise,
        colour=colour, colour_prior=colour_prior, time=time,
        outlier_threshold=outlier_threshold, on_error=on_error,
    ):
        if source_id is not None:
            if series.meta.get("source_id") == int(source_id):
                return series
            continue
        count += 1
        if count > 1:
            raise ValueError(
                "the data hold more than one Gaia source; pass source_id=... or "
                "read them all with iter_gaia_epoch_astrometry()"
            )
        found = series
    if found is None:
        what = f"source_id {source_id}" if source_id is not None else "any source"
        raise InsufficientDataError(f"no Gaia epoch astrometry for {what} in the data")
    return found


__all__ = [
    "AGIS_COLOUR_PRIOR",
    "J2017_5_GAIA_TIME",
    "iter_gaia_epoch_astrometry",
    "looks_like_gaia_epoch_astrometry",
    "read_gaia_epoch_astrometry",
]
