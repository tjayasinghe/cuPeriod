"""Alias diagnostics: is the best peak the true frequency, or a window sidelobe?

Ground-based sampling is not a free choice. A survey observes at night, from one
longitude, when the target is up and the moon is down, which imprints a comb of strong
peaks on the *spectral window* :math:`W(f) = \\sum_j w_j e^{2\\pi i f t_j}` — one per
sidereal day, per synodic month, per year. Because irregular sampling convolves the
true spectrum with that window, a single sinusoid at ``f_true`` appears in the
periodogram as a whole family of peaks at

.. math::

    f = f_{\\rm true} \\pm m f_{\\rm w},

and nothing in the periodogram itself says which member of the family is the star.
Choosing the tallest is a convention, not a measurement: for sparse cadences the
1 cycle/day alias routinely comes within a few percent of the true peak, and a period
quoted without an alias check is a period a referee will ask about.

This module runs that check. It measures the window of *this* light curve's sampling
(no assumed cadence — :func:`cuperiod.spectral_window` on the actual timestamps), reads
off its strongest peaks, predicts where each would place an alias of the frequency being
examined, and reports how well the periodogram actually supports each prediction. The
output is one :class:`AliasReport`, whose :meth:`~AliasReport.summary` prints the
competitor list a period-search paper is expected to show.

Two conventions make the report readable at a glance:

**One score, both objective senses.** Every candidate carries a ``score`` normalized so
that ``1.0`` means "the periodogram likes this frequency exactly as much as the one
being diagnosed" and ``0.0`` means "as bad as the grid gets" — for maximized statistics
(GLS/BLS/MHAOV) and minimized ones (PDM/CE/string-length) alike. See
:class:`AliasCandidate`.

**Harmonics are not ambiguity.** ``2 f_true`` is present in the periodogram of any
non-sinusoidal signal and is expected structure, so harmonics and subharmonics are
reported but never set :attr:`AliasReport.ambiguous`.

**Gaia is not a ground-based survey.** Gaia's window comes from its scanning law, not
from nights and seasons. Measured on the DR3 G sampling of 164 sources in 29 HEALPix
pixels (and with the same pattern on 12 DR4 pre-release samplings), it has two
families of peaks. One is a comb at multiples of Gaia's rotation (6.004 hours, ~4 c/d;
see :data:`GAIA_SPIN_CPD`). Each visit is a pair of transits 106.5 minutes apart,
which scales the comb by ``|cos(pi f 106.5 min)|``, so the lobes do not weaken
steadily with frequency: the strongest are at 12, 40, 28 and 16 c/d (median largest
``|W|`` 0.69, 0.67, 0.65 and 0.61), then 24, 44 and 4 c/d (0.53, 0.49 and 0.47),
while 8 and 20 c/d are suppressed (0.28 and 0.21). The other family is the slow scan
pattern below 0.8 c/d (0.66): revisits a few days apart while the scan circle passes
over the star, and the 63-day precession of the spin axis beating with the year
(peaks at ``(5.8 m + n)`` cycles per year, e.g. 46.8, 53.7 and ~96 days). The scan
pattern repeats around every tooth of the comb, so a spin lobe holds several
near-equal peaks (a median of two to four within 10 % of the lobe's maximum, at least
two Rayleigh widths apart), and each is an alias spacing of its own. With
``sampling="gaia"`` (automatic for light curves from
:func:`cuperiod.read_gaia_epoch_photometry`) the window peaks are named ``gaia-spin``
and ``gaia-scan``; the window is measured up to the periodogram's top frequency plus
the examined one, the largest spacing that can still put an alias on the grid; and
twelve window peaks are used, at most three from any one spin lobe.

Examples
--------
>>> pg = cup.periodogram((t, mag, err), "GLS")           # doctest: +SKIP
>>> report = cup.alias_diagnostics(pg, (t, mag, err))    # doctest: +SKIP
>>> print(report.summary())                              # doctest: +SKIP
>>> report.ambiguous                                     # doctest: +SKIP
True
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from cuperiod.core._typing import FloatArray
from cuperiod.core.grid import uniform_frequency_grid
from cuperiod.core.lightcurve import MultiBandLightCurve
from cuperiod.core.peaks import local_maxima, select_top_peaks
from cuperiod.core.result import Periodogram

#: Sidereal day (cycles/day) — the true spacing of the nightly observing comb.
SIDEREAL_DAY_CPD: Final = 1.00273790935

#: Solar day (cycles/day) — the spacing an evenly-scheduled queue imprints.
SOLAR_DAY_CPD: Final = 1.0

#: Synodic (lunar) month in cycles/day — moon-avoidance scheduling.
SYNODIC_MONTH_CPD: Final = 1.0 / 29.530589

#: Sidereal year in cycles/day — the seasonal visibility window.
YEAR_CPD: Final = 1.0 / 365.25636

#: The classic ground-based window frequencies, used as ``(label, frequency)`` pairs
#: both to name measured window peaks and as the fallback suspects when no light curve
#: is supplied to :func:`~cuperiod.alias_diagnostics`.
CLASSIC_WINDOW_FREQUENCIES: Final[tuple[tuple[str, float], ...]] = (
    ("sidereal-day", SIDEREAL_DAY_CPD),
    ("solar-day", SOLAR_DAY_CPD),
    ("synodic-month", SYNODIC_MONTH_CPD),
    ("year", YEAR_CPD),
)

#: Gaia's spin as its window shows it, in cycles/day. The comb's teeth are spaced by
#: Gaia's rotation, 6.004 hours or 3.9974 c/d (on DR3 G sampling, transits one
#: rotation apart are a median 0.25016 d apart). The scan pattern splits every tooth
#: into fine structure whose strongest peak sits about one scan beat (~0.01 c/d)
#: higher, and it is those peaks, not the teeth, that carry the strongest aliases:
#: divided by the harmonic, the strongest alias spacing of the 4, 12 and 16 c/d lobes
#: is most often 4.000-4.002 c/d on real DR3 and DR4 pre-release sampling. The
#: position varies across the sky (10th-90th percentile of the 12 c/d lobe's
#: strongest window peak: 11.94-12.05 c/d), and above 16 c/d it falls below
#: ``k * 4.002``. The constant also centres the spin lobes
#: :func:`~cuperiod.alias_diagnostics` names.
GAIA_SPIN_CPD: Final = 4.002

#: Precession of Gaia's spin axis about the Sun direction: 5.8 turns per year (63 d).
GAIA_PRECESSION_CPD: Final = 5.8 / 365.25

#: Gaia's strongest window spacings as ``(label, frequency)`` pairs. They stand in for
#: the measured window when :func:`~cuperiod.alias_diagnostics` gets no light curve
#: and Gaia sampling. The spin lobes come first, strongest first as measured on
#: DR3 G sampling (12, 40, 28, 16, 24 and 4 c/d; see the module docstring). Each is a
#: rough stand-in close to, not at, the spacing that most often carries the strongest
#: alias of its family on real DR3 and DR4 pre-release sampling: that mode moves with
#: the sky and the baseline, and every entry lies within 0.008 c/d of it on both
#: (within 0.0021 c/d for the 4, 12 and 16 c/d lobes). ``k * GAIA_SPIN_CPD`` serves
#: those three lobes; above them it is 0.02-0.03 c/d too high and catches at most 3 %
#: of the aliases, so 39.995, 27.992 and 23.991 c/d stand in. The precession-year
#: beats at 7.8, 6.8 and 3.8 cycles per year follow.
GAIA_WINDOW_FREQUENCIES: Final[tuple[tuple[str, float], ...]] = (
    ("gaia-spin", 3 * GAIA_SPIN_CPD),
    ("gaia-spin", 39.995),
    ("gaia-spin", 27.992),
    ("gaia-spin", 4 * GAIA_SPIN_CPD),
    ("gaia-spin", 23.991),
    ("gaia-spin", GAIA_SPIN_CPD),
    ("gaia-scan", GAIA_PRECESSION_CPD + 2 * YEAR_CPD),
    ("gaia-scan", GAIA_PRECESSION_CPD + YEAR_CPD),
    ("gaia-scan", GAIA_PRECESSION_CPD - 2 * YEAR_CPD),
)

#: A measured window peak within this fraction of the spin frequency (0.8 c/d) of a
#: spin harmonic belongs to that harmonic's lobe: the scan pattern, whose peaks reach
#: 0.8 c/d, repeats around every tooth of the comb.
_GAIA_SPIN_LOBE: Final = 0.2

#: For Gaia sampling, at most this many window peaks come from any one spin lobe. A
#: lobe's near-equal peaks are distinct alias spacings (the 12 c/d lobe of one DR3
#: source: 12.0072, 11.9853 and 11.9963 c/d at 1.00, 0.98 and 0.94), so keeping only
#: the strongest loses real aliases, while keeping all of them lets two or three lobes
#: fill the list.
_GAIA_PEAKS_PER_SPIN_LOBE: Final = 3

#: Default number of window peaks by sampling. Gaia's window has more strong spacings
#: than a ground-based one (five strong spin lobes and the scan pattern), so it gets
#: more.
_MAX_WINDOW_PEAKS: Final = {"ground": 5, "gaia": 12}

#: Default top of the window grid (cycles/day) for ground-based sampling: the daily
#: comb through its fifth multiple. Gaia's follows the periodogram instead (see
#: :func:`_default_window_max_frequency`).
_GROUND_WINDOW_MAX_FREQUENCY: Final = 5.5

#: :meth:`AliasReport.summary` keeps up to this many Gaia window peaks on one line.
#: Ground-based reports never wrap, whatever ``max_window_peaks`` was, so they print
#: as they always have.
_SUMMARY_ONE_LINE_PEAKS: Final = 6

#: Window peaks per line when :meth:`AliasReport.summary` wraps a longer Gaia list
#: (twelve by default).
_SUMMARY_PEAKS_PER_LINE: Final = 4

#: How :meth:`AliasReport.summary` names a non-default sampling.
_SAMPLING_NOTE: Final = {"gaia": " (Gaia scanning law)"}

#: Oversampling of the spectral-window grid (samples per Rayleigh width).
_WINDOW_SAMPLES_PER_PEAK: Final = 10

#: Window samples below this many Rayleigh widths belong to the DC peak at ``f -> 0``.
_DC_RAYLEIGH: Final = 2.0

#: How far a predicted alias may sit from a periodogram optimum and still count as
#: matched, in Rayleigh widths.
_MATCH_RAYLEIGH: Final = 3.0


@dataclass(frozen=True)
class WindowPeak:
    """One peak of the spectral window of the sampling.

    Attributes
    ----------
    frequency : float
        Peak frequency in cycles/day. This is an alias *spacing*, not a candidate
        period: it is the offset by which the window replicates every real signal.
    amplitude : float
        ``|W(f)|`` at the peak (dimensionless, ``<= 1``; ``|W| -> 1`` at ``f = 0``).
        NaN for the classic suspects used when no light curve was supplied.
    amplitude_ratio : float
        ``amplitude`` divided by that of the strongest non-DC window peak, so the
        leading peak is ``1.0``. NaN when the amplitudes are unknown.
    """

    frequency: float
    amplitude: float
    amplitude_ratio: float


@dataclass(frozen=True)
class AliasCandidate:
    """A frequency the sampling could confuse with the one being diagnosed.

    Attributes
    ----------
    kind : str
        What relation this candidate has to the examined frequency ``f0``, e.g.
        ``"sidereal-day-alias m=+1 (f_w=1.0027/d)"``, ``"window-alias m=-2
        (f_w=0.033849/d)"``, ``"harmonic n=2"``, ``"subharmonic n=3"``.
    frequency : float
        The *predicted* frequency (cycles/day) — where this relation says a competing
        peak should be.
    matched_frequency : float
        Frequency of the nearest local optimum of the periodogram within
        ``3/baseline`` of ``frequency``, or NaN when the periodogram has no optimum
        there (which is itself the informative outcome: the alias is not populated).
        The examined peak itself, and any optimum within one Rayleigh width of it, is
        never a match.
    power : float
        The periodogram statistic at ``matched_frequency`` (NaN when unmatched).
    score : float
        The competitor's strength on a scale where ``1.0`` is "as good as the examined
        peak" and ``0.0`` is "as bad as this periodogram gets"; ``0.0`` exactly when
        unmatched. For ``objective_sense="max"`` it is ``power / best_power``; for
        ``objective_sense="min"``, where a *smaller* statistic is better, it is
        ``(worst - power) / (worst - best_power)`` with ``worst`` the largest finite
        value on the grid. Scores above ``1.0`` are possible and mean the competitor
        beats the frequency being diagnosed.
    separation_rayleigh : float
        ``|matched_frequency - frequency|`` in Rayleigh widths ``1/baseline`` (NaN when
        unmatched). Much above ~1 means the match is loose.
    """

    kind: str
    frequency: float
    matched_frequency: float
    power: float
    score: float
    separation_rayleigh: float

    @property
    def matched(self) -> bool:
        """Whether a periodogram optimum was found near the predicted frequency."""
        return bool(np.isfinite(self.matched_frequency))

    @property
    def is_harmonic(self) -> bool:
        """Whether this is a harmonic/subharmonic rather than a sampling alias."""
        return self.kind.startswith(("harmonic", "subharmonic"))


@dataclass(frozen=True)
class AliasReport:
    """The alias verdict for one periodogram peak.

    Attributes
    ----------
    best_frequency : float
        The frequency that was diagnosed (cycles/day).
    best_power : float
        The periodogram statistic there; the reference every score is measured against.
    rayleigh : float
        Frequency resolution ``1/baseline`` (cycles/day).
    window_peaks : tuple of WindowPeak
        The strongest peaks of the sampling's spectral window, descending in amplitude
        (for Gaia sampling, at most three from any one spin lobe; the classic suspects
        when no light curve was supplied).
    candidates : tuple of AliasCandidate
        Every predicted competitor, sorted by :attr:`AliasCandidate.score` descending.
    ambiguous : bool
        True when some *non-harmonic* candidate scores at least ``threshold`` — i.e.
        the sampling admits another frequency the data support about as well, and the
        period should not be quoted without a caveat.
    threshold : float
        The score at which a competitor is called serious.
    sampling : str
        Whose window the peaks were named after: ``"ground"`` (nights, months,
        years) or ``"gaia"`` (Gaia's spin and scan pattern).
    """

    best_frequency: float
    best_power: float
    rayleigh: float
    window_peaks: tuple[WindowPeak, ...]
    candidates: tuple[AliasCandidate, ...]
    ambiguous: bool
    threshold: float
    sampling: str = "ground"

    @property
    def best_period(self) -> float:
        """The diagnosed frequency as a period in days."""
        return 1.0 / self.best_frequency if self.best_frequency != 0.0 else float("inf")

    def summary(self, *, max_rows: int = 5) -> str:
        """A short human-readable report, one competitor per line.

        Parameters
        ----------
        max_rows : int, default 5
            Maximum number of candidates listed.

        Returns
        -------
        str
            Multi-line text suitable for ``print()``. The window peaks share one line,
            except in a Gaia report that has more than six of them: those follow
            their header in lines of four.
        """
        verdict = (
            f"AMBIGUOUS - a non-harmonic competitor scores >= {self.threshold:.2f}"
            if self.ambiguous
            else f"clean - no non-harmonic competitor reaches {self.threshold:.2f}"
        )
        lines = [
            f"Alias check: f = {self.best_frequency:.8g} c/d "
            f"(P = {self.best_period:.8g} d), statistic {self.best_power:.6g}",
            f"  Rayleigh 1/T = {self.rayleigh:.4g} c/d; verdict: {verdict}",
        ]
        header = f"  window peaks{_SAMPLING_NOTE.get(self.sampling, '')}:"
        peak_lines = _format_window_peaks(
            self.window_peaks, wrap=self.sampling == "gaia"
        )
        if len(peak_lines) == 1:
            lines.append(f"{header} {peak_lines[0]}")
        else:
            lines.append(header)
            lines.extend(f"    {line}" for line in peak_lines)
        if not self.candidates:
            lines.append("  competitors: none in range")
            return "\n".join(lines)
        lines.append(
            f"  {'score':>6} {'predicted':>12} {'matched':>12} {'sep/R':>7}  relation"
        )
        for candidate in self.candidates[:max_rows]:
            matched = (
                f"{candidate.matched_frequency:>12.6g}"
                if candidate.matched
                else f"{'-':>12}"
            )
            separation = (
                f"{candidate.separation_rayleigh:>7.2f}"
                if candidate.matched
                else f"{'-':>7}"
            )
            lines.append(
                f"  {candidate.score:>6.2f} {candidate.frequency:>12.6g} "
                f"{matched} {separation}  {candidate.kind}"
            )
        return "\n".join(lines)


def _format_window_peaks(
    peaks: Sequence[WindowPeak], *, wrap: bool = False
) -> list[str]:
    """The window peaks for :meth:`AliasReport.summary`: one line, or several.

    Gaia's twelve peaks would make one line some 300 characters long, so with
    ``wrap`` a list longer than :data:`_SUMMARY_ONE_LINE_PEAKS` comes back as lines of
    :data:`_SUMMARY_PEAKS_PER_LINE` peaks, each but the last ending in a comma.
    Without it (ground-based reports, however many peaks they keep) the list stays on
    the single line 1.3.0 printed.
    """
    if not peaks:
        return ["none"]
    parts = []
    for peak in peaks:
        ratio = (
            f" ({peak.amplitude_ratio:.2f})"
            if np.isfinite(peak.amplitude_ratio)
            else ""
        )
        parts.append(f"{peak.frequency:.6g} c/d{ratio}")
    if not wrap or len(parts) <= _SUMMARY_ONE_LINE_PEAKS:
        return [", ".join(parts)]
    step = _SUMMARY_PEAKS_PER_LINE
    return [
        ", ".join(parts[i : i + step]) + ("," if i + step < len(parts) else "")
        for i in range(0, len(parts), step)
    ]


def _sampling(data: Any) -> tuple[FloatArray, FloatArray | None]:
    """``(time, error)`` of any accepted light-curve input, bands stacked."""
    from cuperiod.api import to_input

    lc = to_input(data)
    if isinstance(lc, MultiBandLightCurve):
        time, _value, error, _band = lc.finite().stacked()
        return time, error
    finite = lc.finite()
    return finite.time, finite.error


def _meta_survey(obj: Any) -> Any:
    """``obj.meta["survey"]``, or ``None``."""
    meta = getattr(obj, "meta", None)
    return meta.get("survey") if isinstance(meta, Mapping) else None


def _data_survey(data: Any) -> Any:
    """The survey ``data`` names: its own ``meta["survey"]``, or the one every band of a
    ``{band: LightCurve}`` mapping names (a Gaia reader's bands carry it too)."""
    survey = _meta_survey(data)
    if survey is None and isinstance(data, Mapping) and data:
        surveys = {repr(_meta_survey(band)) for band in data.values()}
        if len(surveys) == 1:
            survey = _meta_survey(next(iter(data.values())))
    return survey


def _resolve_sampling(sampling: str, data: Any, pg: Any = None) -> str:
    """``"ground"`` or ``"gaia"``. ``"auto"`` reads the survey ``data`` names (see
    :func:`_data_survey`) or, when it names none, the periodogram's ``meta``."""
    if sampling in ("ground", "gaia"):
        return sampling
    if sampling != "auto":
        raise ValueError(
            "alias_diagnostics: sampling must be 'auto', 'ground' or 'gaia', "
            f"got {sampling!r}"
        )
    survey = _data_survey(data)
    if survey is None:
        survey = _meta_survey(pg)
    if isinstance(survey, str) and survey.lower().startswith("gaia"):
        return "gaia"
    return "ground"


def _measured_window_peaks(
    data: Any,
    *,
    max_window_peaks: int,
    window_max_frequency: float,
    backend: str,
    sampling: str = "ground",
) -> tuple[WindowPeak, ...]:
    """Peaks of the spectral window of ``data``'s sampling, strongest first.

    The window is evaluated from one Rayleigh-tenth up to ``window_max_frequency`` at
    ten samples per Rayleigh width, so the daily comb is resolved rather than sampled.
    Everything below :data:`_DC_RAYLEIGH` Rayleigh widths is the DC peak at ``f -> 0``
    (``|W(0)| = 1`` by construction, and it is not an alias spacing) and is dropped.
    Reported peaks are additionally required to be two Rayleigh widths apart so that
    the fine structure of one lobe cannot fill the list. For Gaia sampling each spin
    harmonic's lobe is broader than that: the scan pattern repeats around every tooth
    of the comb, so a lobe holds several near-equal peaks about 0.01 c/d apart. Those
    are distinct alias spacings, not one peak's sidelobes, so up to
    :data:`_GAIA_PEAKS_PER_SPIN_LOBE` of each lobe are kept (see
    :func:`_gaia_window_selection`).

    A sampling with no positive baseline, or one so short that the whole window band
    lies inside the DC lobe (``window_max_frequency <= 2/baseline``: about 26 minutes
    at the default 5.5 c/d), has no measurable window peaks and returns ``()``.
    """
    from cuperiod.prewhiten.spectrum import spectral_window

    time, error = _sampling(data)
    baseline = float(time.max() - time.min()) if time.size else 0.0
    if time.size < 2 or not baseline > 0.0:
        return ()
    if window_max_frequency <= _DC_RAYLEIGH / baseline:
        return ()
    grid = uniform_frequency_grid(
        baseline,
        maximum_frequency=window_max_frequency,
        samples_per_peak=_WINDOW_SAMPLES_PER_PEAK,
    )
    window = spectral_window(time, error, grid=grid, backend=backend)
    separation = _DC_RAYLEIGH * window.rayleigh
    candidates = local_maxima(window.amplitude)
    if candidates.size:
        keep = np.isfinite(window.amplitude[candidates]) & (
            window.frequency[candidates] >= separation
        )
        candidates = candidates[keep]
    if candidates.size == 0 or max_window_peaks <= 0:
        return ()
    select = _gaia_window_selection if sampling == "gaia" else select_top_peaks
    chosen = select(
        window.frequency, window.amplitude, candidates, max_window_peaks, separation
    )
    if chosen.size == 0:
        return ()
    strongest = float(window.amplitude[chosen[0]])
    return tuple(
        WindowPeak(
            frequency=float(window.frequency[i]),
            amplitude=float(window.amplitude[i]),
            amplitude_ratio=(
                float(window.amplitude[i]) / strongest
                if strongest > 0.0
                else float("nan")
            ),
        )
        for i in chosen
    )


def _spin_harmonics(frequency: FloatArray) -> np.ndarray:
    """The Gaia spin harmonic whose lobe holds each frequency, 0 for none."""
    f = np.asarray(frequency, dtype=np.float64)
    order = np.rint(f / GAIA_SPIN_CPD)
    inside = (order >= 1) & (
        np.abs(f - order * GAIA_SPIN_CPD) <= _GAIA_SPIN_LOBE * GAIA_SPIN_CPD
    )
    return np.where(inside, order, 0).astype(np.int64)


def _spin_harmonic(frequency: float) -> int:
    """The Gaia spin harmonic whose lobe holds ``frequency``, or 0 for none."""
    return int(_spin_harmonics(np.asarray([frequency], dtype=np.float64))[0])


def _gaia_window_selection(
    frequency: FloatArray,
    amplitude: FloatArray,
    candidates: np.ndarray,
    n_peaks: int,
    min_separation: float,
) -> np.ndarray:
    """Strongest window peaks of Gaia sampling, a few from each spin lobe at most.

    Greedy like :func:`~cuperiod.core.peaks.select_top_peaks` -- strongest first, each
    at least ``min_separation`` from those already chosen -- except that a spin lobe
    gives at most :data:`_GAIA_PEAKS_PER_SPIN_LOBE` peaks. The cap is applied during
    the walk rather than to a pre-cut list, so a weak lobe (4 or 24 c/d) is still
    reached however many peaks the strong lobes have.
    """
    if n_peaks <= 0 or candidates.size == 0:
        return np.empty(0, dtype=np.int64)
    ordered = candidates[np.argsort(amplitude[candidates])[::-1]]
    lobes = _spin_harmonics(frequency[ordered])
    taken: dict[int, int] = {}
    chosen: list[int] = []
    for index, lobe in zip(ordered.tolist(), lobes.tolist(), strict=True):
        if lobe and taken.get(lobe, 0) >= _GAIA_PEAKS_PER_SPIN_LOBE:
            continue
        if any(abs(frequency[index] - frequency[j]) < min_separation for j in chosen):
            continue
        chosen.append(index)
        if lobe:
            taken[lobe] = taken.get(lobe, 0) + 1
        if len(chosen) >= n_peaks:
            break
    return np.asarray(chosen, dtype=np.int64)


def _classic_window_peaks(
    max_window_peaks: int, sampling: str = "ground"
) -> tuple[WindowPeak, ...]:
    """The textbook alias spacings of this kind of sampling, amplitudes unknown."""
    if max_window_peaks <= 0:
        return ()
    suspects = (
        GAIA_WINDOW_FREQUENCIES if sampling == "gaia" else CLASSIC_WINDOW_FREQUENCIES
    )
    return tuple(
        WindowPeak(frequency=f, amplitude=float("nan"), amplitude_ratio=float("nan"))
        for _label, f in suspects[:max_window_peaks]
    )


def _window_label(frequency: float, rayleigh: float, sampling: str = "ground") -> str:
    """Name a window peak after the nearest classic suspect it is consistent with.

    A measured peak can only be attributed to (say) the sidereal rather than the solar
    day when the baseline actually resolves the two, so the match must fall inside one
    Rayleigh width; otherwise the peak is reported as a plain ``"window"`` frequency.

    Gaia sampling has no nights or lunar months. There a peak within one Rayleigh
    width of a year is ``"year"``; one in the lobe of a spin harmonic (within 20 % of
    the spin frequency of ``k * 4.002`` c/d) is ``"gaia-spin"``; any other peak below
    that, 0.8 c/d, is ``"gaia-scan"``, the slow pattern of the scanning law (revisits
    days apart, the precession beating with the year); the rest are ``"window"``.
    """
    if not np.isfinite(frequency):
        return "window"
    if sampling == "gaia":
        if np.isfinite(rayleigh) and abs(frequency - YEAR_CPD) <= rayleigh:
            return "year"
        if _spin_harmonic(frequency):
            return "gaia-spin"
        if frequency < _GAIA_SPIN_LOBE * GAIA_SPIN_CPD:
            return "gaia-scan"
        return "window"
    best_label = "window"
    best_gap = rayleigh if np.isfinite(rayleigh) else 0.0
    for label, classic in CLASSIC_WINDOW_FREQUENCIES:
        gap = abs(frequency - classic)
        if gap <= best_gap:
            best_label, best_gap = label, gap
    return best_label


def _predicted_candidates(
    f0: float,
    window_peaks: Sequence[WindowPeak],
    harmonics: Sequence[int],
    rayleigh: float,
    bounds: tuple[float, float],
    sampling: str = "ground",
) -> list[tuple[str, float]]:
    """``(kind, frequency)`` predictions, deduped at one Rayleigh width.

    Aliases come first so that a frequency which is simultaneously an alias and a
    harmonic is reported as the alias — the conservative reading, since only aliases
    can make a period ambiguous. Predictions outside the periodogram's grid, at or
    below zero, or within one Rayleigh width of ``f0`` or of an already-accepted
    prediction are dropped.
    """
    low, high = bounds
    out: list[tuple[str, float]] = []

    def add(kind: str, frequency: float) -> None:
        if not np.isfinite(frequency) or frequency <= 0.0:
            return
        if frequency < low or frequency > high:
            return
        if abs(frequency - f0) < rayleigh:
            return
        if any(abs(frequency - taken) < rayleigh for _kind, taken in out):
            return
        out.append((kind, frequency))

    for peak in window_peaks:
        label = _window_label(peak.frequency, rayleigh, sampling)
        tag = f"(f_w={peak.frequency:.5g}/d)"
        for m in (1, 2):
            offset = m * peak.frequency
            add(f"{label}-alias m=+{m} {tag}", f0 + offset)
            add(f"{label}-alias m=-{m} {tag}", abs(f0 - offset))
    for n in harmonics:
        order = int(n)
        if order < 2:
            continue
        add(f"harmonic n={order}", order * f0)
        add(f"subharmonic n={order}", f0 / order)
    return out


def _nearest_index(values: FloatArray, target: float) -> int:
    """Index of the sample of ascending ``values`` closest to ``target``."""
    right = int(np.clip(np.searchsorted(values, target), 0, values.size - 1))
    left = max(right - 1, 0)
    if abs(values[left] - target) <= abs(values[right] - target):
        return left
    return right


def _reference(
    pg: Periodogram, frequency: float | None, rayleigh: float
) -> tuple[float, float]:
    """``(frequency, power)`` of the peak being diagnosed.

    With no explicit frequency this is the periodogram's own best peak (which already
    accounts for the objective sense). With one, the reference statistic is the best
    value within a Rayleigh width of the request, so a frequency quoted to more digits
    than the grid still gets its peak's power rather than a flank sample. When no
    sample lies that close (a grid coarser than two Rayleigh widths) the nearest
    sample stands in -- but only inside the grid: a request more than a Rayleigh width
    beyond either end, or a non-finite one, would otherwise be scored with an edge
    sample that belongs to a different frequency, and raises instead.
    """
    if frequency is None:
        peaks = pg.best_periods(1)
        if not peaks:
            raise ValueError(
                "alias_diagnostics: the periodogram has no finite samples to diagnose"
            )
        return float(peaks[0].frequency), float(peaks[0].power)
    f0 = float(frequency)
    if not np.isfinite(f0):
        raise ValueError(
            f"alias_diagnostics: frequency must be finite, got {frequency}"
        )
    score = _score_array(pg)
    low = int(np.searchsorted(pg.frequency, f0 - rayleigh, side="left"))
    high = int(np.searchsorted(pg.frequency, f0 + rayleigh, side="right"))
    if high <= low:
        f_lo, f_hi = float(pg.frequency[0]), float(pg.frequency[-1])
        if not f_lo <= f0 <= f_hi:
            raise ValueError(
                f"alias_diagnostics: frequency {f0} c/d is outside the periodogram's "
                f"range [{f_lo}, {f_hi}] c/d"
            )
        return f0, float(pg.power[_nearest_index(pg.frequency, f0)])
    local = np.where(np.isfinite(score[low:high]), score[low:high], -np.inf)
    return f0, float(pg.power[low + int(np.argmax(local))])


def _score_array(pg: Periodogram) -> FloatArray:
    """The periodogram statistic as a quantity to maximize."""
    return pg.power if pg.objective_sense == "max" else -pg.power


def _scorer(pg: Periodogram, best_power: float) -> Callable[[float], float]:
    """Map a matched statistic onto the competitor score of :class:`AliasCandidate`."""
    if pg.objective_sense == "max":
        reference = best_power

        def maximized(power: float) -> float:
            if not np.isfinite(power) or not np.isfinite(reference) or reference <= 0.0:
                return float("nan")
            return power / reference

        return maximized

    finite = pg.power[np.isfinite(pg.power)]
    worst = float(finite.max()) if finite.size else float("nan")
    span = worst - best_power

    def minimized(power: float) -> float:
        if not np.isfinite(power) or not np.isfinite(span) or span <= 0.0:
            return float("nan")
        return (worst - power) / span

    return minimized


def _optima(pg: Periodogram) -> tuple[FloatArray, FloatArray]:
    """``(frequency, power)`` of every interior local optimum of the periodogram."""
    score = _score_array(pg)
    indices = local_maxima(score)
    if indices.size:
        indices = indices[np.isfinite(score[indices])]
    return pg.frequency[indices], pg.power[indices]


def _default_window_max_frequency(sampling: str, pg: Periodogram, f0: float) -> float:
    """Top of the window grid (cycles/day) when the caller gives none.

    Ground-based: :data:`_GROUND_WINDOW_MAX_FREQUENCY`. Gaia: the periodogram's top
    frequency plus ``|f0|``, the largest spacing ``f_w`` whose alias ``|f0 - f_w|``
    still lands on the grid. A fixed limit would not do for Gaia, whose spin lobes do
    not fade with frequency: the 40 c/d lobe is about as strong as the 12 c/d one, and
    its aliases reach a 25 c/d grid from any ``f0`` above 15 c/d.
    """
    if sampling == "gaia":
        return float(pg.frequency[-1]) + abs(f0)
    return _GROUND_WINDOW_MAX_FREQUENCY


def alias_diagnostics(
    pg: Periodogram,
    data: Any = None,
    *,
    frequency: float | None = None,
    threshold: float = 0.7,
    max_window_peaks: int | None = None,
    harmonics: Sequence[int] = (2, 3),
    window_max_frequency: float | None = None,
    backend: str = "auto",
    sampling: str = "auto",
) -> AliasReport:
    """Check whether a periodogram peak could be a sampling alias.

    The frequency under examination is compared with the family of frequencies the
    sampling cannot distinguish it from: ``f0 +/- m*f_w`` for the strongest peaks
    ``f_w`` of the spectral window (``m = 1, 2``), plus harmonics and subharmonics.
    Each prediction is looked up in the periodogram and scored against the examined
    peak, so the result is not a list of suspicions but a ranked list of how well the
    data actually support each competing frequency.

    Parameters
    ----------
    pg : Periodogram
        Any method's periodogram; both objective senses are handled.
    data : light curve, optional
        The light curve behind ``pg``, in any form :func:`cuperiod.to_input` accepts
        (including a :class:`~cuperiod.MultiBandLightCurve`, whose bands are stacked
        into one sampling). When given, the alias spacings are *measured* from this
        sampling's spectral window. When omitted, the classic suspects of the
        ``sampling`` stand in -- ground-based: sidereal day, solar day, synodic
        month, year; Gaia: the spin lobes at 12.006, 39.995, 27.992, 16.008, 23.991
        and 4.002 c/d, then the precession-year beats at 7.8, 6.8 and 3.8 cycles per
        year (``cuperiod.diagnostics.GAIA_WINDOW_FREQUENCIES``) -- and window
        amplitudes are reported as NaN.
    frequency : float, optional
        Frequency to diagnose in cycles/day. Defaults to the periodogram's best peak.
    threshold : float, default 0.7
        Score at or above which a non-harmonic competitor makes the result
        :attr:`~AliasReport.ambiguous`.
    max_window_peaks : int, optional
        How many window peaks to use (strongest first). The default is 5 for
        ground-based sampling and 12 for Gaia, whose window has more strong spacings:
        five strong spin lobes and the scan pattern, each with several near-equal
        peaks. For Gaia at most three peaks come from any one spin lobe, so that the
        strongest lobes cannot crowd out the others.
    harmonics : sequence of int, default (2, 3)
        Harmonic orders ``n``: both ``n*f0`` and ``f0/n`` are tested. Orders below 2
        are ignored.
    window_max_frequency : float, optional
        Upper limit of the spectral-window grid in cycles/day. For ground-based
        sampling the default is 5.5, the daily comb through its fifth multiple. For
        Gaia it is the periodogram's top frequency plus the diagnosed frequency, the
        largest spacing whose alias can still land on the grid, because Gaia's spin
        lobes do not fade with frequency (40 c/d is about as strong as 12 c/d). With
        the 25 c/d Gaia grid the check then takes about as long as a GLS periodogram
        of the same light curve. A run shorter than
        ``2/window_max_frequency`` days (about 26 minutes at 5.5) has no window peak
        above the DC lobe below this limit, and reports none: raise it for fast
        photometry.
    backend : str, default "auto"
        Backend for the spectral window (see
        :func:`~cuperiod.prewhiten.spectrum.resolve_spectrum_backend`). Unused when
        ``data`` is None.
    sampling : {"auto", "ground", "gaia"}, default "auto"
        Which kind of sampling the window peaks are named after (and, without
        ``data``, which suspects stand in). ``"auto"`` is ``"gaia"`` when the
        survey ``data`` names -- its ``meta["survey"]``, or the one every band of
        a ``{band: LightCurve}`` mapping names -- is Gaia (as for light curves from
        :func:`cuperiod.read_gaia_epoch_photometry` and their bands); when ``data``
        names no survey (or is omitted), the periodogram's ``meta["survey"]``
        decides, which a periodogram of such a light curve carries. Otherwise it
        is ``"ground"``. Gaia's
        scanning-law window is described in the :doc:`Gaia guide </guide/gaia>`,
        under "Aliases from the scanning law".

    Returns
    -------
    AliasReport

    Raises
    ------
    ValueError
        If the periodogram is empty or holds no finite samples; if ``frequency`` is
        not finite or lies more than one Rayleigh width outside the periodogram's
        frequency range; if ``data`` is given with a non-positive or non-finite
        ``window_max_frequency``; or if ``sampling`` is not one of the three names.

    Notes
    -----
    Candidates falling outside the periodogram's frequency grid are dropped silently:
    an alias that was never searched cannot compete. Likewise a prediction landing
    within one Rayleigh width of the examined frequency (typically the yearly
    sidelobes of a short baseline) is not a distinguishable alternative and is dropped.

    Examples
    --------
    >>> report = alias_diagnostics(pg, (t, mag, err))       # doctest: +SKIP
    >>> report.ambiguous                                    # doctest: +SKIP
    True
    >>> report.candidates[0].kind                           # doctest: +SKIP
    'solar-day-alias m=-1 (f_w=1/d)'
    """
    if pg.size == 0:
        raise ValueError("alias_diagnostics: the periodogram is empty")
    sampling_kind = _resolve_sampling(sampling, data, pg)
    n_window_peaks = (
        _MAX_WINDOW_PEAKS[sampling_kind]
        if max_window_peaks is None
        else int(max_window_peaks)
    )
    if (
        data is not None
        and window_max_frequency is not None
        and not (np.isfinite(window_max_frequency) and window_max_frequency > 0.0)
    ):
        raise ValueError(
            "alias_diagnostics: window_max_frequency must be a positive finite "
            f"frequency, got {window_max_frequency}"
        )
    rayleigh = 1.0 / pg.baseline if pg.baseline > 0.0 else float("inf")
    f0, best_power = _reference(pg, frequency, rayleigh)
    if window_max_frequency is None:
        window_max_frequency = _default_window_max_frequency(sampling_kind, pg, f0)

    window_peaks = (
        _classic_window_peaks(n_window_peaks, sampling_kind)
        if data is None
        else _measured_window_peaks(
            data,
            max_window_peaks=n_window_peaks,
            window_max_frequency=window_max_frequency,
            backend=backend,
            sampling=sampling_kind,
        )
    )

    bounds = (float(pg.frequency[0]), float(pg.frequency[-1]))
    predictions = _predicted_candidates(
        f0, window_peaks, harmonics, rayleigh, bounds, sampling_kind
    )
    optimum_frequency, optimum_power = _optima(pg)
    # The examined peak (and anything within one Rayleigh width of it) is not a
    # distinguishable alternative, so it must not be available as a match: a
    # prediction 1-3 Rayleigh widths away with no sidelobe in between would otherwise
    # "match" f0 itself and score exactly 1.0.
    distinct = np.abs(optimum_frequency - f0) >= rayleigh
    optimum_frequency = optimum_frequency[distinct]
    optimum_power = optimum_power[distinct]
    score_of = _scorer(pg, best_power)
    tolerance = _MATCH_RAYLEIGH * rayleigh

    candidates: list[AliasCandidate] = []
    for kind, predicted in predictions:
        index = (
            _nearest_index(optimum_frequency, predicted)
            if optimum_frequency.size
            else None
        )
        gap = (
            abs(float(optimum_frequency[index]) - predicted)
            if index is not None
            else float("inf")
        )
        if index is None or gap > tolerance:
            candidates.append(
                AliasCandidate(
                    kind=kind,
                    frequency=predicted,
                    matched_frequency=float("nan"),
                    power=float("nan"),
                    score=0.0,
                    separation_rayleigh=float("nan"),
                )
            )
            continue
        power = float(optimum_power[index])
        candidates.append(
            AliasCandidate(
                kind=kind,
                frequency=predicted,
                matched_frequency=float(optimum_frequency[index]),
                power=power,
                score=score_of(power),
                separation_rayleigh=gap / rayleigh,
            )
        )

    candidates.sort(
        key=lambda c: (
            -(c.score if np.isfinite(c.score) else -np.inf),
            c.frequency,
        )
    )
    ambiguous = any(
        not c.is_harmonic and np.isfinite(c.score) and c.score >= threshold
        for c in candidates
    )
    return AliasReport(
        best_frequency=f0,
        best_power=best_power,
        rayleigh=rayleigh,
        window_peaks=window_peaks,
        candidates=tuple(candidates),
        ambiguous=ambiguous,
        threshold=float(threshold),
        sampling=sampling_kind,
    )


__all__ = [
    "CLASSIC_WINDOW_FREQUENCIES",
    "GAIA_PRECESSION_CPD",
    "GAIA_SPIN_CPD",
    "GAIA_WINDOW_FREQUENCIES",
    "SIDEREAL_DAY_CPD",
    "SOLAR_DAY_CPD",
    "SYNODIC_MONTH_CPD",
    "YEAR_CPD",
    "AliasCandidate",
    "AliasReport",
    "WindowPeak",
    "alias_diagnostics",
]
