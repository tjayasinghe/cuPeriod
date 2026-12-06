"""Gaia DR4 epoch astrometry as :class:`~cuperiod.astrometry.AlongScanSeries`.

DR4's ``epoch_astrometry`` (DataLink, retrieval type ``EPOCH_ASTROMETRY``) has one row
per source and field-of-view transit, with per-CCD arrays of ten entries (SM, AF1 to
AF9; AF9 is empty on CCD row 4). Per the DR4 documentation (section 4.5.1 and the
data model):

* ``centroid_pos_al`` is the along-scan local-plane coordinate ``w`` (mas) of the image
  centroid, counted from the tangent point ``(ra0, dec0)`` -- the source's mean position
  at J2017.5 from the standard solution;
* ``scan_pos_angle`` is the position angle ``theta`` of the scan (deg), with
  ``dw/d(alpha*) = sin(theta)`` and ``dw/d(delta) = cos(theta)``;
* ``parallax_factor_al`` is ``dw/d(parallax)``, ``colour_factor_al`` is
  ``dw/d(nu_eff)`` (mas um);
* ``obs_time_tcb`` is each CCD's observation time in ns since J2010.0 (TCB) and
  ``obs_time_bary_corr`` the barycentric correction (ns, TCB(barycentric) - TCB(at
  Gaia)) of the transit;
* AGIS weighted each CCD by ``1 / (centroid_pos_error_al**2 +
  agis_source_excess_noise**2)``; ``used_by_agis_al`` says which CCDs it used.

With these the single-star model reproduces DR4's published parallaxes and proper
motions: on the June 2026 pre-release sample, to within 0.16 sigma (0.00 sigma for the
bright stars) for every single star, fitting each CCD with the colour term
(:func:`read_gaia_epoch_astrometry` does both by default).

**Source excess noise and orbits.** AGIS fitted a single star to every source, so for
a binary the unmodelled orbit becomes "source excess noise" (Gaia BH3: 6.6 mas against
0.09-mas centroids). Added to the errors it would hide the very signal an orbit search
looks for, so it is left out by default (``source_excess_noise=False``); set it to
``True`` to reproduce AGIS's weights.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from typing import Any, Final, Literal

import numpy as np

from cuperiod.astrometry.series import AlongScanSeries
from cuperiod.core.errors import ColumnResolutionError, InsufficientDataError
from cuperiod.core.lightcurve import _adapt_table
from cuperiod.surveys.gaia import (
    _TIME_SYSTEM_LABELS,
    TimeSystem,
    _convert_time,
    _id_column,
    _source_ids_from_params,
    _tables,
    _to_object_cells,
)

#: J2017.5 (TCB), DR4's reference epoch, on Gaia's time scale (days since J2010.0).
J2017_5_GAIA_TIME: Final = 2739.375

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

CcdSelection = Literal["agis", "af", "all"]
Combine = Literal["transit", "ccd"]


def looks_like_gaia_epoch_astrometry(names: Iterable[str]) -> bool:
    """Whether a table with these column names is Gaia epoch astrometry."""
    lower = {str(name).lower() for name in names}
    return all(column in lower for column in _REQUIRED)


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
        filler = {"f": np.nan, "i": 0, "b": False}[kind]
        values = np.array([filler if v is None else v for v in values])
    else:
        ok = np.ones(values.size, dtype=bool)
    if kind == "f":
        out = values.astype(np.float64)
        return out, ok & np.isfinite(out)
    if kind == "i":
        return values.astype(np.int64), ok
    return values.astype(bool), ok


def _matrix(column: Any, width: int, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """A per-CCD column as an ``(n_rows, width)`` array plus a presence mask.

    ``kind`` is ``"f"`` (float64, missing as NaN), ``"i"`` (int64 kept exact -- the
    nanosecond times exceed float64's exact integers -- missing as 0) or ``"b"``
    (bool, missing as False). Fixed-width columns (a 2-D array) convert at once;
    variable-length ones (VOTable ``arraysize="*"``) row by row.
    """
    dtype = {"f": np.float64, "i": np.int64, "b": bool}[kind]
    fill = {"f": np.nan, "i": 0, "b": False}[kind]
    if getattr(column, "ndim", 1) == 2 and getattr(column, "dtype", None) is not None:
        masked = np.ma.asarray(column)
        data, ok = _typed(np.asarray(masked.data).ravel(), kind)
        ok &= ~np.ma.getmaskarray(masked).ravel()
        n_rows, n_cols = masked.shape
        data, ok = data.reshape(n_rows, n_cols), ok.reshape(n_rows, n_cols)
        out = np.full((n_rows, width), fill, dtype=dtype)
        present = np.zeros((n_rows, width), dtype=bool)
        n = min(n_cols, width)
        out[:, :n] = np.where(ok[:, :n], data[:, :n], fill)
        present[:, :n] = ok[:, :n]
        return out, present
    cells = _to_object_cells(column)
    out = np.full((len(cells), width), fill, dtype=dtype)
    present = np.zeros((len(cells), width), dtype=bool)
    for i, cell in enumerate(cells):
        values, valid = _row_values(cell)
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


def _width(column: Any) -> int:
    cells = _to_object_cells(column)
    return max((_row_values(cell)[0].size for cell in cells), default=0)


# --- one source ----------------------------------------------------------------------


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
    time: str,
) -> AlongScanSeries:
    w = arrays["w"][rows]
    err = arrays["err"][rows]
    angle = arrays["angle"][rows]
    t_ns = arrays["t"][rows]
    t_ok = arrays["t_ok"][rows]
    width = w.shape[1]
    select = np.isfinite(w) & np.isfinite(err) & (err > 0.0) & t_ok & (t_ns > 0)
    select &= np.isfinite(angle)
    if ccds != "all":
        select[:, : min(1, width)] = False  # the SM CCD: errors underestimated
    if ccds == "agis":
        select &= arrays["used"][rows]
    excess = scalars["excess"][rows]
    excess = np.where(np.isfinite(excess), excess, 0.0)
    variance = err * err
    if source_excess_noise:
        variance = variance + (excess * excess)[:, None]
    factor = scalars["parallax"][rows]
    colour_factor = arrays["colour"][rows]
    use_colour = colour and bool(np.isfinite(colour_factor[select]).any())
    if use_colour:
        # A CCD without a colour factor cannot take part in the colour fit.
        select &= np.isfinite(colour_factor)
    weight = np.where(select, 1.0 / np.where(select, variance, 1.0), 0.0)
    bary = scalars["bary"][rows]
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
    )


def _first_finite(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite[0]) if finite.size else float("nan")


def _options(combine: str, ccds: str, time: str) -> None:
    if combine not in ("transit", "ccd"):
        raise ValueError(f"combine must be 'transit' or 'ccd', got {combine!r}")
    if ccds not in ("agis", "af", "all"):
        raise ValueError(f"ccds must be 'agis', 'af' or 'all', got {ccds!r}")
    if time not in _TIME_SYSTEM_LABELS:
        raise ValueError(f"time must be 'bjd_tdb', 'bjd_tcb' or 'gaia', got {time!r}")


def iter_gaia_epoch_astrometry(
    data: Any,
    *,
    combine: Combine = "ccd",
    ccds: CcdSelection = "agis",
    source_excess_noise: bool = False,
    colour: bool = True,
    time: TimeSystem = "bjd_tdb",
) -> Iterator[AlongScanSeries]:
    """Yield one :class:`~cuperiod.astrometry.AlongScanSeries` per source.

    Parameters
    ----------
    data : path, table, mapping or iterable of those
        Gaia DR4 ``epoch_astrometry``: a DataLink file (VOTable, ECSV, CSV, FITS,
        Parquet; compressed or not), a zip of them, a folder, a glob, a table, the
        dictionary astroquery's ``Gaia.load_data`` returns, or a list of these --
        exactly as :func:`cuperiod.iter_gaia_epoch_photometry` takes them.
    combine : {"ccd", "transit"}, default "ccd"
        ``"ccd"`` keeps every CCD measurement, as AGIS fitted them; this reproduces
        DR4's published solutions. ``"transit"`` averages each transit's selected
        CCDs (inverse-variance weights) into one measurement, a tenth of the points.
        The orbit and the five astrometric parameters see the same information
        either way (their model columns are constant over the 44 s of a transit),
        but ``colour_factor_al`` varies from CCD to CCD, and averaging gives up that
        leverage on the colour term: on the DR4 pre-release sample the parameters
        then move by up to 1.3 sigma. The periodogram's power depends on the choice
        too: per CCD, the within-transit scatter stays in the single-star
        chi-square.
    ccds : {"agis", "af", "all"}, default "agis"
        Which CCD measurements to use: those AGIS used along scan (AF CCDs flagged
        ``used_by_agis_al``); every AF CCD with a centroid; or the SM CCD too
        (whose errors the documentation calls significantly underestimated).
    source_excess_noise : bool, default False
        Add ``agis_source_excess_noise`` to each CCD's variance, as AGIS did. Off by
        default: for a binary the excess noise *is* the unmodelled orbit.
    colour : bool, default True
        Include ``colour_factor_al`` as the nuisance column ``"colour"``, whose
        coefficient is the correction to ``nu_eff_used_in_astrometry`` (um^-1).
        Needed to reproduce DR4's six-parameter solutions.
    time : {"bjd_tdb", "bjd_tcb", "gaia"}, default "bjd_tdb"
        Time system of the output (see :func:`cuperiod.surveys.gaia.gaia_time_to_bjd`).
        The series' reference epoch is J2017.5 in the same system.

    Yields
    ------
    AlongScanSeries
        One per source, in order of first appearance. ``meta`` has ``id`` and
        ``source_id``, ``ra0``/``dec0`` (deg; the position the abscissae are counted
        from), ``nu_eff_used_in_astrometry``, ``agis_source_excess_noise`` and the
        options used.

    Raises
    ------
    ColumnResolutionError
        If a table is not Gaia epoch astrometry.
    """
    _options(combine, ccds, time)
    for table, params, origin in _tables(data):
        names, getter = _adapt_table(table)
        if not looks_like_gaia_epoch_astrometry(names):
            where = f" ({origin})" if origin else ""
            raise ColumnResolutionError(
                f"not Gaia epoch astrometry{where}: expected the DR4 columns "
                f"{', '.join(_REQUIRED)}. Columns: {names}"
            )
        actual = {name.lower(): name for name in reversed(names)}
        raw = {low: getter(name) for low, name in actual.items()}
        width = max(_width(raw["centroid_pos_al"]), 1)
        w, _ = _matrix(raw["centroid_pos_al"], width, "f")
        n_rows = w.shape[0]
        err, _ = _matrix(raw["centroid_pos_error_al"], width, "f")
        angle, _ = _matrix(raw["scan_pos_angle"], width, "f")
        t_ns, t_ok = _matrix(raw["obs_time_tcb"], width, "i")
        if "used_by_agis_al" in raw:
            used, _ = _matrix(raw["used_by_agis_al"], width, "b")
        elif ccds == "agis":
            raise ColumnResolutionError(
                "ccds='agis' needs the 'used_by_agis_al' column; pass ccds='af'"
            )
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
        if "source_id" not in raw:
            yield _series(
                np.arange(n_rows), arrays, scalars, _source_ids_from_params(params),
                origin, combine=combine, ccds=ccds, colour=colour,
                source_excess_noise=source_excess_noise, time=time,
            )
            continue
        sids = _id_column(raw["source_id"])
        order = np.argsort(sids, kind="stable")
        uniq, first, counts = np.unique(
            sids[order], return_index=True, return_counts=True
        )
        for k in np.argsort(order[first], kind="stable"):
            rows = np.sort(order[first[k] : first[k] + counts[k]])
            yield _series(
                rows, arrays, scalars, int(uniq[k]), origin, combine=combine,
                ccds=ccds, colour=colour, source_excess_noise=source_excess_noise,
                time=time,
            )


def read_gaia_epoch_astrometry(
    data: Any,
    *,
    source_id: int | None = None,
    combine: Combine = "ccd",
    ccds: CcdSelection = "agis",
    source_excess_noise: bool = False,
    colour: bool = True,
    time: TimeSystem = "bjd_tdb",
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
    """
    found: AlongScanSeries | None = None
    count = 0
    for series in iter_gaia_epoch_astrometry(
        data, combine=combine, ccds=ccds, source_excess_noise=source_excess_noise,
        colour=colour, time=time,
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
    "J2017_5_GAIA_TIME",
    "iter_gaia_epoch_astrometry",
    "looks_like_gaia_epoch_astrometry",
    "read_gaia_epoch_astrometry",
]
