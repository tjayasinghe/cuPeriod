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
    """``Delta chi^2`` by a full weighted least-squares fit at every frequency."""
    data = series.finite()
    ref = data.resolved_reference_epoch()
    base, _names = data.base_design(ref)
    root = 1.0 / data.error
    y = data.abscissa * root

    def chi2(design: np.ndarray) -> float:
        coef, *_ = np.linalg.lstsq(design * root[:, None], y, rcond=None)
        resid = y - (design * root[:, None]) @ coef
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


def dr4_epoch_astrometry(
    *,
    source_id: int = 1234567890123456789,
    n_visits: int = 45,
    parallax: float = 4.0,
    pmra: float = -8.0,
    pmdec: float = 3.0,
    offsets: tuple[float, float] = (0.05, -0.04),
    colour: float = 0.004,
    orbit: Mapping[str, float] | None = None,
    error: float = 0.12,
    excess_noise: float = 0.0,
    seed: int = 0,
):
    """A DR4 ``epoch_astrometry`` table of one source, as DataLink serves it.

    One row per transit with per-CCD arrays of 10 (SM, AF1-AF9), nine on CCD row 4
    (no AF9). ``obs_time_tcb`` is integer nanoseconds since J2010.0 at Gaia, and
    ``obs_time_bary_corr`` the barycentric correction (ns). The SM entry is offset
    and not used by AGIS; a few AF entries are flagged unused. Returns the astropy
    table and the truth.
    """
    from astropy.table import Table

    rng = np.random.default_rng(seed)
    starts = np.sort(rng.uniform(1700.0, 3700.0, n_visits))
    transit_t, transit_theta = [], []
    for start in starts:
        angle = rng.uniform(-np.pi, np.pi)
        for rotation in range(int(rng.integers(1, 4))):
            first = start + rotation * SPIN_DAYS
            transit_t.extend([first, first + FOV_DAYS])
            transit_theta.extend([angle, angle])
    ra, dec = 0.9, -0.3
    rows: dict[str, list] = {name: [] for name in (
        "solution_id", "source_id", "transit_id", "ra0", "dec0",
        "agis_source_excess_noise", "obs_time_tcb", "obs_time_bary_corr",
        "scan_pos_angle", "zeta", "parallax_factor_al", "colour_factor_al",
        "nu_eff_used_in_astrometry", "centroid_pos_al", "centroid_pos_error_al",
        "used_by_agis_al",
    )}
    if orbit is not None:
        A, B, F, G = thiele_innes(
            orbit["a0"], orbit["inc"], orbit["omega"], orbit["node"]
        )
    truth = {"ra_offset": offsets[0], "dec_offset": offsets[1], "parallax": parallax,
             "pmra": pmra, "pmdec": pmdec, "colour": colour}
    for k, (t_mid, theta) in enumerate(zip(transit_t, transit_theta, strict=True)):
        n_ccd = 9 if rng.random() < 0.2 else 10
        t_ccd = t_mid + (np.arange(n_ccd) - _AF4) * _CCD_STEP_S / 86400.0
        th = theta + np.arange(n_ccd) * 2e-6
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
        colour_factor = rng.normal(0.0, 4.0, n_ccd)
        tau = (t_ccd - J2017_5) / 365.25
        w = (offsets[0] * s + offsets[1] * c + parallax * f_w
             + tau * (pmra * s + pmdec * c) + colour * colour_factor)
        if orbit is not None:
            mean = 2.0 * np.pi * (t_ccd - orbit.get("t_peri", 0.0)) / orbit["period"]
            E = kepler(np.mod(mean, 2.0 * np.pi), orbit["e"])
            X = np.cos(E) - orbit["e"]
            Y = np.sqrt(1.0 - orbit["e"] ** 2) * np.sin(E)
            w = w + (B * X + G * Y) * s + (A * X + F * Y) * c
        sigma = np.full(n_ccd, error)
        sigma[0] = 3.0 * error  # SM
        w = w + rng.normal(0.0, 1.0, n_ccd) * np.hypot(sigma, excess_noise)
        w[0] += 7.0  # the SM centroid is off: AGIS does not use it
        used = np.ones(n_ccd, dtype=bool)
        used[0] = False
        if rng.random() < 0.1:
            used[int(rng.integers(1, n_ccd))] = False
        bary_s = rng.uniform(-370.0, 370.0)
        at_gaia_ns = np.round((t_ccd * 86400.0 - bary_s) * 1e9).astype(np.int64)
        rows["solution_id"].append(4_000_000_000)
        rows["source_id"].append(source_id)
        rows["transit_id"].append(1000 + k)
        rows["ra0"].append(np.degrees(ra))
        rows["dec0"].append(np.degrees(dec))
        rows["agis_source_excess_noise"].append(excess_noise)
        rows["obs_time_tcb"].append(at_gaia_ns)
        rows["obs_time_bary_corr"].append(np.float32(bary_s * 1e9))
        rows["scan_pos_angle"].append(np.degrees(th))
        rows["zeta"].append(0.1)
        rows["parallax_factor_al"].append(np.float32(f_w))
        rows["colour_factor_al"].append(colour_factor.astype(np.float32))
        rows["nu_eff_used_in_astrometry"].append(np.float32(1.5))
        rows["centroid_pos_al"].append(w)
        rows["centroid_pos_error_al"].append(sigma.astype(np.float32))
        rows["used_by_agis_al"].append(used)
    table = Table()
    for name, values in rows.items():
        if isinstance(values[0], np.ndarray):
            column = np.empty(len(values), dtype=object)
            for i, value in enumerate(values):
                column[i] = value
            table[name] = column
        else:
            table[name] = np.asarray(values)
    if orbit is not None:
        truth.update({"A": A, "B": B, "F": F, "G": G, **orbit})
    return table, truth


def votable_bytes(table) -> bytes:
    """``table`` as a VOTable (variable-length arrays), as DataLink writes it."""
    import io

    from astropy.io.votable import from_table

    buffer = io.BytesIO()
    from_table(table).to_xml(buffer)
    return buffer.getvalue()
