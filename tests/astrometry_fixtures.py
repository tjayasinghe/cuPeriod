"""Simulated Gaia-like along-scan astrometry, and a brute-force reference periodogram.

The sampling imitates Gaia's scanning law: visits of one to three 6-hour rotations,
each a pair of transits 106.5 min apart, with one scan angle per visit. Parallax
factors come from a circular Earth orbit; the photocentre orbit is Keplerian.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from cuperiod.astrometry import AlongScanSeries

SPIN_DAYS = 0.25 / 1.00051
FOV_DAYS = 106.5 / 1440.0
OBLIQUITY = np.radians(23.4393)


def kepler(mean_anomaly: np.ndarray, e: float) -> np.ndarray:
    """Eccentric anomaly by Newton iteration."""
    E = mean_anomaly + e * np.sin(mean_anomaly)
    for _ in range(50):
        E = E - (E - e * np.sin(E) - mean_anomaly) / (1.0 - e * np.cos(E))
    return E


def thiele_innes(a0: float, inc: float, omega: float, node: float) -> tuple[float, ...]:
    """A, B, F, G (mas) from Campbell elements (angles in degrees)."""
    i, w, n = np.radians([inc, omega, node])
    A = a0 * (np.cos(w) * np.cos(n) - np.sin(w) * np.sin(n) * np.cos(i))
    B = a0 * (np.cos(w) * np.sin(n) + np.sin(w) * np.cos(n) * np.cos(i))
    F = a0 * (-np.sin(w) * np.cos(n) - np.cos(w) * np.sin(n) * np.cos(i))
    G = a0 * (-np.sin(w) * np.sin(n) + np.cos(w) * np.cos(n) * np.cos(i))
    return float(A), float(B), float(F), float(G)


def simulate(
    *,
    n_visits: int = 60,
    baseline: float = 2000.0,
    ra: float = 1.1,
    dec: float = 0.4,
    parallax: float = 5.0,
    pmra: float = 12.0,
    pmdec: float = -7.0,
    offsets: tuple[float, float] = (0.3, -0.2),
    error: float = 0.1,
    orbit: Mapping[str, float] | None = None,
    colour: float | None = None,
    seed: int = 0,
    reference_epoch: float = 1000.0,
) -> tuple[AlongScanSeries, dict[str, Any]]:
    """A Gaia-like :class:`AlongScanSeries` and the truth behind it.

    ``orbit`` takes ``period`` (d), ``e``, ``a0`` (mas), ``inc``, ``omega``, ``node``
    (deg) and ``t_peri`` (d). ``colour`` adds a nuisance column (a colour factor)
    whose true coefficient is ``colour``.
    """
    rng = np.random.default_rng(seed)
    starts = np.sort(rng.uniform(0.0, baseline, n_visits))
    t, theta = [], []
    for start in starts:
        angle = rng.uniform(0.0, 2.0 * np.pi)
        for rotation in range(int(rng.integers(1, 4))):
            first = start + rotation * SPIN_DAYS
            t.extend([first, first + FOV_DAYS])
            theta.extend([angle, angle])
    time = np.asarray(t)
    scan = np.asarray(theta) + rng.normal(0.0, 1e-3, time.size)
    # Earth's barycentric position: circular, ecliptic, rotated to equatorial (AU).
    longitude = 2.0 * np.pi * (time - 80.0) / 365.25
    x = np.cos(longitude)
    y = np.sin(longitude) * np.cos(OBLIQUITY)
    z = np.sin(longitude) * np.sin(OBLIQUITY)
    f_a = x * np.sin(ra) - y * np.cos(ra)
    f_d = x * np.cos(ra) * np.sin(dec) + y * np.sin(ra) * np.sin(dec) - z * np.cos(dec)
    s, c = np.sin(scan), np.cos(scan)
    f_w = f_a * s + f_d * c
    tau = (time - reference_epoch) / 365.25
    w = (
        offsets[0] * s + offsets[1] * c + parallax * f_w
        + tau * (pmra * s + pmdec * c)
    )
    truth: dict[str, Any] = {
        "ra_offset": offsets[0], "dec_offset": offsets[1], "parallax": parallax,
        "pmra": pmra, "pmdec": pmdec,
    }
    if orbit is not None:
        A, B, F, G = thiele_innes(
            orbit["a0"], orbit["inc"], orbit["omega"], orbit["node"]
        )
        mean = 2.0 * np.pi * (time - orbit.get("t_peri", 0.0)) / orbit["period"]
        E = kepler(np.mod(mean, 2.0 * np.pi), orbit["e"])
        X = np.cos(E) - orbit["e"]
        Y = np.sqrt(1.0 - orbit["e"] ** 2) * np.sin(E)
        w = w + (B * X + G * Y) * s + (A * X + F * Y) * c
        truth.update({"A": A, "B": B, "F": F, "G": G, **orbit})
    nuisance = {}
    if colour is not None:
        factor = rng.normal(0.0, 3.0, time.size)
        w = w + colour * factor
        nuisance["colour"] = factor
        truth["colour"] = colour
    sigma = np.full(time.size, error)
    w = w + rng.normal(0.0, error, time.size)
    series = AlongScanSeries(
        time=time,
        abscissa=w,
        error=sigma,
        scan_angle=scan,
        parallax_factor=f_w,
        nuisance=nuisance,
        reference_epoch=reference_epoch,
        meta={"id": seed},
    )
    return series, truth


def brute_delta_chi2(series: AlongScanSeries, frequency: np.ndarray) -> np.ndarray:
    """``Delta chi^2`` by a full weighted least-squares fit at every frequency.

    A ``nuisance_prior`` entry is one more whitened row, ``1/sigma`` on its
    coefficient with target 0 (built here from the names, independently of the
    series' own ``prior_rows``).
    """
    data = series.finite()
    ref = data.resolved_reference_epoch()
    base, names = data.base_design(ref)
    root = 1.0 / data.error
    prior = np.zeros((len(data.nuisance_prior), base.shape[1]))
    for i, (name, sigma) in enumerate(data.nuisance_prior.items()):
        prior[i, names.index(name)] = 1.0 / sigma
    y = np.concatenate([data.abscissa * root, np.zeros(prior.shape[0])])

    def chi2(design: np.ndarray) -> float:
        rows = np.pad(prior, ((0, 0), (0, design.shape[1] - prior.shape[1])))
        whitened = np.concatenate([design * root[:, None], rows])
        coef, *_ = np.linalg.lstsq(whitened, y, rcond=None)
        resid = y - whitened @ coef
        return float(resid @ resid)

    chi2_0 = chi2(base)
    s, c = np.sin(data.scan_angle), np.cos(data.scan_angle)
    out = np.empty(frequency.size)
    for k, nu in enumerate(frequency):
        phase = 2.0 * np.pi * nu * data.time
        orbit = np.stack(
            [c * np.cos(phase), s * np.cos(phase),
             c * np.sin(phase), s * np.sin(phase)],
            axis=1,
        )
        out[k] = chi2_0 - chi2(np.concatenate([base, orbit], axis=1))
    return out



#: J2017.5 on Gaia's time scale (days since J2010.0, TCB).
J2017_5 = 2739.375

#: Seconds between successive AF CCD crossings, and AF4's index in the 10-CCD arrays.
_CCD_STEP_S = 4.85
_AF4 = 4
_N_CCD = 10

#: Units of the DR4 ``epoch_astrometry`` columns, as the DataLink VOTable gives them.
_UNITS = {
    "ra0": "deg", "dec0": "deg", "agis_source_excess_noise": "mas",
    "obs_time_tcb": "ns", "obs_time_bary_corr": "ns", "scan_pos_angle": "deg",
    "zeta": "deg", "nu_eff_used_in_astrometry": "um**-1", "nu_eff_error": "um**-1",
    "centroid_pos_al": "mas", "centroid_pos_ac": "mas", "centroid_pos_error_al": "mas",
    "g_mag": "mag",
}


def _masked(values: np.ndarray, present: np.ndarray) -> np.ma.MaskedArray:
    """A per-CCD cell as astropy reads it: masked entries hold NaN underneath."""
    data = np.where(present, values, np.nan).astype(values.dtype)
    return np.ma.MaskedArray(data, mask=~present)


def _pick(rng: np.random.Generator, pool: np.ndarray, count: int) -> np.ndarray:
    count = min(count, pool.size)
    return rng.choice(pool, size=count, replace=False) if count else pool[:0]


def dr4_epoch_astrometry(
    *,
    source_id: int = 1234567890123456789,
    n_visits: int = 45,
    parallax: float = 4.0,
    pmra: float = -8.0,
    pmdec: float = 3.0,
    offsets: tuple[float, float] = (0.05, -0.04),
    colour: float = 0.004,
    nu_eff_used: float = 1.5,
    position: tuple[float, float] = (0.9, -0.3),
    orbit: Mapping[str, float] | None = None,
    error: float = 0.12,
    excess_noise: float = 0.0,
    gross_outliers: int = 0,
    seed: int = 0,
):
    """A DR4 ``epoch_astrometry`` table of one source, laid out as ESA's DataLink
    serves it (checked against the June 2026 pre-release sample).

    One row per transit, rows in no particular time order, with per-CCD arrays of ten
    entries (SM, AF1-AF9). ``obs_time_tcb`` is integer nanoseconds since J2010.0 at
    Gaia, and ``obs_time_bary_corr`` the barycentric correction (ns). As in the real
    files:

    * on CCD-row-4 transits (about one in five) AF9 is masked (NaN underneath) in
      ``centroid_pos_al``, ``centroid_pos_error_al`` and ``scan_pos_angle``, its
      ``colour_factor_al`` is 0 and AGIS did not use it;
    * about one transit in twenty has every centroid masked, and its
      ``parallax_factor_al``, ``obs_time_bary_corr`` and ``zeta`` masked too
      (``obs_time_tcb`` and ``colour_factor_al`` are still given);
    * about one in twenty has centroids but no CCD AGIS used (a rejected transit);
    * the SM entry has three times the AF error, scatters beyond it, and is never
      used by AGIS; a few AF entries are flagged unused;
    * columns carry units, and columns the reader does not use come along
      (``centroid_pos_ac``, ``ccd_proc_flags``, ``nu_eff_error``, ``g_mag``).

    ``colour`` is the source's true effective wavenumber (DR4's ``pseudocolour``)
    minus ``nu_eff_used``; as on the real files it enters with a minus sign, ``w =
    model - colour_factor_al * colour``. ``gross_outliers`` AF centroids (AF1-AF8 of
    as many transits, flagged unused, as AGIS did) are put 50-300 mas off: ESA's
    grossly wrong centroids. ``truth["gross"]`` lists their ``(row, ccd)``.
    ``position`` is the tangent point ``(ra0, dec0)`` in radians.

    Returns the astropy table and the truth.
    """
    from astropy.table import MaskedColumn, Table

    rng = np.random.default_rng(seed)
    starts = np.sort(rng.uniform(1700.0, 3700.0, n_visits))
    transit_t, transit_theta = [], []
    for start in starts:
        angle = rng.uniform(-np.pi, np.pi)
        for rotation in range(int(rng.integers(1, 4))):
            first = start + rotation * SPIN_DAYS
            transit_t.extend([first, first + FOV_DAYS])
            transit_theta.extend([angle, angle])
    n_transits = len(transit_t)
    row4 = rng.random(n_transits) < 0.2
    every = np.arange(n_transits)
    empty = np.zeros(n_transits, dtype=bool)
    empty[_pick(rng, every, max(1, round(0.05 * n_transits)))] = True
    rejected = np.zeros(n_transits, dtype=bool)
    rejected[_pick(rng, every[~empty], max(1, round(0.05 * n_transits)))] = True
    gross_rows = _pick(rng, every[~empty & ~rejected], gross_outliers)
    gross_ccd = dict(
        zip(gross_rows.tolist(), rng.integers(1, 9, gross_rows.size).tolist(),
            strict=True)
    )
    ra, dec = position
    rows: dict[str, list] = {name: [] for name in (
        "solution_id", "source_id", "transit_id", "ra0", "dec0",
        "agis_source_excess_noise", "obs_time_tcb", "obs_time_bary_corr",
        "scan_pos_angle", "zeta", "parallax_factor_al", "colour_factor_al",
        "nu_eff_used_in_astrometry", "nu_eff_error", "centroid_pos_al",
        "centroid_pos_ac", "centroid_pos_error_al", "used_by_agis_al",
        "ccd_proc_flags", "g_mag",
    )}
    if orbit is not None:
        A, B, F, G = thiele_innes(
            orbit["a0"], orbit["inc"], orbit["omega"], orbit["node"]
        )
    truth = {"ra_offset": offsets[0], "dec_offset": offsets[1], "parallax": parallax,
             "pmra": pmra, "pmdec": pmdec, "colour": colour,
             "pseudocolour": nu_eff_used + colour}
    for k, (t_mid, theta) in enumerate(zip(transit_t, transit_theta, strict=True)):
        t_ccd = t_mid + (np.arange(_N_CCD) - _AF4) * _CCD_STEP_S / 86400.0
        th = theta + np.arange(_N_CCD) * 2e-6
        longitude = 2.0 * np.pi * (t_mid - 80.0) / 365.25
        x = np.cos(longitude)
        y = np.sin(longitude) * np.cos(OBLIQUITY)
        z = np.sin(longitude) * np.sin(OBLIQUITY)
        f_a = x * np.sin(ra) - y * np.cos(ra)
        f_d = (
            x * np.cos(ra) * np.sin(dec) + y * np.sin(ra) * np.sin(dec)
            - z * np.cos(dec)
        )
        s, c = np.sin(th), np.cos(th)
        f_w = float(f_a * s[_AF4] + f_d * c[_AF4])
        colour_factor = rng.normal(0.0, 4.0, _N_CCD)
        tau = (t_ccd - J2017_5) / 365.25
        w = (offsets[0] * s + offsets[1] * c + parallax * f_w
             + tau * (pmra * s + pmdec * c) - colour * colour_factor)
        if orbit is not None:
            mean = 2.0 * np.pi * (t_ccd - orbit.get("t_peri", 0.0)) / orbit["period"]
            E = kepler(np.mod(mean, 2.0 * np.pi), orbit["e"])
            X = np.cos(E) - orbit["e"]
            Y = np.sqrt(1.0 - orbit["e"] ** 2) * np.sin(E)
            w = w + (B * X + G * Y) * s + (A * X + F * Y) * c
        sigma = np.full(_N_CCD, error)
        sigma[0] = 3.0 * error  # SM
        w = w + rng.normal(0.0, 1.0, _N_CCD) * np.hypot(sigma, excess_noise)
        w[0] += rng.normal(0.0, sigma[0])  # the SM scatters beyond its error
        used = np.ones(_N_CCD, dtype=bool)
        used[0] = False
        if rng.random() < 0.1:
            used[int(rng.integers(1, 9))] = False
        present = np.ones(_N_CCD, dtype=bool)
        if row4[k]:
            present[9] = False
            colour_factor[9] = 0.0
        if k in gross_ccd:
            j = gross_ccd[k]
            w[j] += rng.choice([-1.0, 1.0]) * rng.uniform(50.0, 300.0)
            used[j] = False
        if rejected[k]:
            used[:] = False
        if empty[k]:
            present[:] = False
        used &= present
        bary_s = rng.uniform(-370.0, 370.0)
        at_gaia_ns = np.round((t_ccd * 86400.0 - bary_s) * 1e9).astype(np.int64)
        rows["solution_id"].append(4_000_000_000)
        rows["source_id"].append(source_id)
        rows["transit_id"].append(1000 + k)
        rows["ra0"].append(np.degrees(ra))
        rows["dec0"].append(np.degrees(dec))
        rows["agis_source_excess_noise"].append(np.float32(excess_noise))
        rows["obs_time_tcb"].append(at_gaia_ns)
        rows["obs_time_bary_corr"].append(np.float32(bary_s * 1e9))
        rows["scan_pos_angle"].append(_masked(np.degrees(th), present))
        rows["zeta"].append(np.float32(0.1))
        rows["parallax_factor_al"].append(np.float32(f_w))
        rows["colour_factor_al"].append(colour_factor.astype(np.float32))
        rows["nu_eff_used_in_astrometry"].append(np.float32(nu_eff_used))
        rows["nu_eff_error"].append(np.float32(0.01))
        rows["centroid_pos_al"].append(_masked(w, present))
        rows["centroid_pos_ac"].append(_masked(rng.normal(0.0, 50.0, _N_CCD), present))
        rows["centroid_pos_error_al"].append(_masked(sigma.astype(np.float32), present))
        rows["used_by_agis_al"].append(used)
        rows["ccd_proc_flags"].append(np.zeros(_N_CCD, dtype=np.int32))
        rows["g_mag"].append(np.float32(15.0))
    table = Table()
    for name, values in rows.items():
        if isinstance(values[0], np.ndarray):
            column = np.empty(len(values), dtype=object)
            for i, value in enumerate(values):
                column[i] = value
            table[name] = column
        elif name in ("parallax_factor_al", "obs_time_bary_corr", "zeta"):
            data = np.where(empty, np.nan, np.asarray(values)).astype(np.float32)
            table[name] = MaskedColumn(data, mask=empty)
        else:
            table[name] = np.asarray(values)
        if name in _UNITS:
            table[name].unit = _UNITS[name]
    # DataLink does not sort a source's transits by time.
    order = rng.permutation(n_transits)
    table = table[order]
    position = np.empty(n_transits, dtype=np.intp)
    position[order] = np.arange(n_transits)
    truth["gross"] = sorted((int(position[r]), j) for r, j in gross_ccd.items())
    if orbit is not None:
        truth.update({"A": A, "B": B, "F": F, "G": G, **orbit})
    return table, truth


def votable_bytes(table) -> bytes:
    """``table`` as a VOTable (variable-length arrays), as DataLink writes it."""
    import io
    import warnings

    from astropy.io.votable import from_table

    buffer = io.BytesIO()
    with warnings.catch_warnings():
        # astropy has no VOUnit spelling for some units (um**-1); not under test.
        warnings.simplefilter("ignore")
        from_table(table).to_xml(buffer)
    return buffer.getvalue()
