"""Synthetic Gaia epoch photometry in the archive's layouts, for the reader tests.

The column names, types, units and file structures follow the Gaia DR4 data model
(``epoch_photometry``: one row per field-of-view transit, ``g_``/``bp_``/``rp_``
columns, ``phot_ccd_proc_flags`` as ``short[12]``) and the DataLink products
(``DATAMODEL_STANDARD``: one VOTable per source with ``source_id`` as a PARAM;
``DATAMODEL_GAIA``: one table for all sources with a ``source_id`` column), and the
DR3 flat and array layouts.

The sampling imitates Gaia's scanning law: a source is seen in visits of one to
three spacecraft rotations (6 h apart), each a pair of transits through the two
fields of view 106.5 minutes apart.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

#: Spin period and field-of-view separation of the scanning law, in days.
SPIN_DAYS = 0.25 / 1.00051
FOV_DAYS = 106.5 / 1440.0

#: Vega zero points used to turn the synthetic fluxes into magnitudes.
ZERO_POINT = {"g": 25.8, "bp": 25.4, "rp": 24.8}

DR4_COLUMNS = (
    "solution_id", "source_id", "transit_id", "g_n_obs",
    "g_obs_time", "g_flux", "g_flux_error", "g_flux_over_error", "g_mag",
    "bp_obs_time", "bp_flux", "bp_flux_error", "bp_flux_over_error", "bp_mag",
    "rp_obs_time", "rp_flux", "rp_flux_error", "rp_flux_over_error", "rp_mag",
    "transit_acq_flags", "transit_proc_flags", "phot_ccd_proc_flags",
)


def gaia_times(
    n_visits: int = 45, *, baseline: float = 2000.0, seed: int = 0
) -> np.ndarray:
    """Gaia-like G transit times (days, Gaia time scale), sorted."""
    rng = np.random.default_rng(seed)
    starts = np.sort(rng.uniform(1700.0, 1700.0 + baseline, n_visits))
    times = []
    for start in starts:
        for rotation in range(int(rng.integers(1, 4))):
            first = start + rotation * SPIN_DAYS
            times.extend([first, first + FOV_DAYS])
    return np.asarray(times)


def source_columns(
    source_id: int,
    *,
    period: float = 0.5873,
    amplitude: float = 0.3,
    mean_mag: float = 15.2,
    seed: int = 0,
    n_visits: int = 45,
) -> dict[str, np.ndarray]:
    """DR4 ``epoch_photometry`` columns of one sinusoidal variable."""
    rng = np.random.default_rng(seed + 17)
    t = gaia_times(n_visits, seed=seed)
    n = t.size
    out: dict[str, np.ndarray] = {
        "solution_id": np.full(n, 4_000_000_000, dtype=np.int64),
        "source_id": np.full(n, source_id, dtype=np.int64),
        "transit_id": np.arange(n, dtype=np.int64) * 131072 + 7,
        "g_n_obs": np.full(n, 9, dtype=np.int32),
    }
    colour = {"g": 0.0, "bp": 0.35, "rp": -0.55}
    for band, shift in (("g", 0.0), ("bp", 3.0e-4), ("rp", 3.5e-4)):
        time = t + shift
        mag = (
            mean_mag + colour[band]
            + amplitude * np.sin(2 * np.pi * time / period)
        )
        flux = 10 ** (-0.4 * (mag - ZERO_POINT[band]))
        over = np.full(n, 150.0 if band == "g" else 60.0)
        sigma = flux / over
        noisy = flux + rng.normal(0.0, sigma)
        out[f"{band}_obs_time"] = time
        out[f"{band}_flux"] = noisy.astype(np.float32)
        out[f"{band}_flux_error"] = sigma.astype(np.float32)
        out[f"{band}_flux_over_error"] = (noisy / sigma).astype(np.float32)
        out[f"{band}_mag"] = (-2.5 * np.log10(noisy) + ZERO_POINT[band]).astype(
            np.float32
        )
    out["transit_acq_flags"] = np.full(n, 0x2000, dtype=np.int16)
    out["transit_proc_flags"] = np.zeros(n, dtype=np.int16)
    out["phot_ccd_proc_flags"] = np.zeros((n, 12), dtype=np.int16)
    return out


def standard_votable(columns: dict[str, np.ndarray], path: Path | io.BytesIO) -> None:
    """Write one source as DataLink's ``DATAMODEL_STANDARD`` VOTable."""
    from astropy.io.votable.tree import (
        Field,
        Param,
        Resource,
        TableElement,
        VOTableFile,
    )

    vot = VOTableFile()
    resource = Resource()
    vot.resources.append(resource)
    table = TableElement(vot, name="EPOCH_PHOTOMETRY")
    resource.tables.append(table)
    table.params.extend(
        [
            Param(vot, name="source_id", datatype="long",
                  value=int(columns["source_id"][0])),
            Param(vot, name="solution_id", datatype="long",
                  value=int(columns["solution_id"][0])),
        ]
    )
    names = [n for n in DR4_COLUMNS if n not in ("source_id", "solution_id")]
    for name in names:
        values = columns[name]
        datatype = {
            np.dtype(np.int64): "long", np.dtype(np.int32): "int",
            np.dtype(np.int16): "short", np.dtype(np.float32): "float",
        }.get(values.dtype, "double")
        arraysize = "12" if values.ndim == 2 else None
        table.fields.append(
            Field(vot, name=name, datatype=datatype, arraysize=arraysize)
        )
    table.create_arrays(len(columns["g_obs_time"]))
    for name in names:
        table.array[name] = columns[name]
    vot.to_xml(str(path) if isinstance(path, Path) else path)


def gaia_table(sources: Sequence[dict[str, np.ndarray]]):
    """``DATAMODEL_GAIA``: every source's rows in one astropy table."""
    from astropy.table import Table

    merged = {
        name: np.concatenate([src[name] for src in sources]) for name in DR4_COLUMNS
    }
    return Table(merged)


def dr3_flat_table(
    columns: dict[str, np.ndarray],
    *,
    reject_every: int = 0,
    photometry_reject: dict[str, set[int]] | None = None,
):
    """The DR3 archive's flat layout: one row per (transit, band).

    ``photometry_reject`` maps a band label (``"G"``, ``"BP"``, ``"RP"``) to the
    transit indices whose row sets ``rejected_by_photometry``.
    """
    flagged = photometry_reject or {}
    from astropy.table import Table

    rows: dict[str, list] = {k: [] for k in (
        "source_id", "transit_id", "band", "time", "mag", "flux", "flux_error",
        "flux_over_error", "rejected_by_photometry", "rejected_by_variability",
        "other_flags", "solution_id",
    )}
    n = columns["g_obs_time"].size
    for i in range(n):
        for band, label in (("g", "G"), ("bp", "BP"), ("rp", "RP")):
            rows["source_id"].append(int(columns["source_id"][i]))
            rows["transit_id"].append(int(columns["transit_id"][i]))
            rows["band"].append(label)
            rows["time"].append(float(columns[f"{band}_obs_time"][i]))
            rows["mag"].append(float(columns[f"{band}_mag"][i]))
            rows["flux"].append(float(columns[f"{band}_flux"][i]))
            rows["flux_error"].append(float(columns[f"{band}_flux_error"][i]))
            rows["flux_over_error"].append(float(columns[f"{band}_flux_over_error"][i]))
            rows["rejected_by_photometry"].append(i in flagged.get(label, ()))
            rows["rejected_by_variability"].append(
                bool(reject_every and i % reject_every == 0)
            )
            rows["other_flags"].append(0)
            rows["solution_id"].append(int(columns["solution_id"][i]))
    return Table(rows)


def dr3_array_table(
    sources: Sequence[dict[str, np.ndarray]],
    *,
    photometry_reject: dict[str, set[int]] | None = None,
):
    """The DR3 bulk layout: one row per source, per-transit arrays in each cell.

    With ``photometry_reject`` the table gets DR3's ``photometry_flag_<ccd>_reject``
    columns (``ccd`` in ``af1``-``af9``, ``bp``, ``rp``), set at the transit indices
    given for each (the same in every source).
    """
    from astropy.table import Table

    def cells(name: str) -> np.ndarray:
        out = np.empty(len(sources), dtype=object)
        for i, src in enumerate(sources):
            out[i] = np.asarray(src[name], dtype=np.float64)
        return out

    data = {
        "source_id": np.array([int(s["source_id"][0]) for s in sources]),
        "n_transits": np.array([s["g_obs_time"].size for s in sources]),
        "g_transit_time": cells("g_obs_time"),
        "g_transit_flux": cells("g_flux"),
        "g_transit_flux_error": cells("g_flux_error"),
        "g_transit_flux_over_error": cells("g_flux_over_error"),
        "g_transit_mag": cells("g_mag"),
    }
    for band in ("bp", "rp"):
        for field in ("obs_time", "flux", "flux_error", "flux_over_error", "mag"):
            data[f"{band}_{field}"] = cells(f"{band}_{field}")
    for band in ("g", "bp", "rp"):
        flags = np.empty(len(sources), dtype=object)
        for i, src in enumerate(sources):
            flags[i] = np.zeros(src["g_obs_time"].size, dtype=bool)
        data[f"variability_flag_{band}_reject"] = flags
    if photometry_reject is not None:
        ccds = [f"af{k}" for k in range(1, 10)] + ["bp", "rp"]
        for ccd in ccds:
            flags = np.empty(len(sources), dtype=object)
            for i, src in enumerate(sources):
                cell = np.zeros(src["g_obs_time"].size, dtype=bool)
                cell[sorted(photometry_reject.get(ccd, ()))] = True
                flags[i] = cell
            data[f"photometry_flag_{ccd}_reject"] = flags
    return Table(data)


# --- ESA's error-renormalisation tables, in their archive's layout -------------------

#: Coefficient rows per ESA file: (magnitude column, [(bin centre, extra e-/s), ...]).
COEFFICIENT_ROWS = {
    "Gfov": ("gfov_mag", [(13.0, 40.0), (15.0, 20.0), (17.0, 10.0)]),
    "Bp": ("bp_mag", [(13.0, 90.0), (15.0, 60.0), (17.0, 50.0)]),
    "Rp": ("rp_mag", [(13.0, 80.0), (15.0, 55.0), (17.0, 45.0)]),
    "Gccd": ("gccd_mag", [(13.0, 1.0)]),
}


def write_coefficients(
    folder: Path, rows: dict[str, tuple[str, list[tuple[float, float]]]] | None = None
) -> Path:
    """Write made-up coefficient tables as ESA lays them out: the CSVs in ``folder``
    and a zip of them (with macOS junk) beside it, whose path is returned."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, (mag, pairs) in (rows or COEFFICIENT_ROWS).items():
        lines = [f"{mag},AdditionalFluxError,{mag}_lo,{mag}_hi"]
        lines += [f"{m},{e},{m - 0.25},{m + 0.25}" for m, e in pairs]
        (folder / f"AdditionalErrors{name}.csv").write_text("\n".join(lines) + "\n")
    archive = folder.parent / f"{folder.name}.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for file in sorted(folder.iterdir()):
            zf.write(file, f"dr4-coefficients/{file.name}")
        zf.writestr("__MACOSX/dr4-coefficients/._AdditionalErrorsBp.csv", b"\x00")
    return archive


def isolate_renormalisation(monkeypatch, cache: Path) -> None:
    """Point cuPeriod's cache at ``cache`` and unset CUPERIOD_GAIA_RENORMALISATION, so
    ``error_renormalisation="auto"`` sees neither the user's cache nor their setting."""
    monkeypatch.setenv("CUPERIOD_CACHE_DIR", str(cache))
    monkeypatch.delenv("CUPERIOD_GAIA_RENORMALISATION", raising=False)
