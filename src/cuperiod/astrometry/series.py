"""The input of the astrometric period search: one-dimensional (along-scan) astrometry.

Gaia (like Hipparcos before it) measures a star's position in one dimension only: at
each transit, the coordinate ``w`` of its image along the scan direction. The scan
direction changes from transit to transit, and each measurement constrains the
star's position only along it. :class:`AlongScanSeries` holds those measurements
together with what is needed to model them: the scan angle and the parallax factor
of each one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

from cuperiod.core._coerce import as_float_array
from cuperiod.core._typing import FloatArray

#: Days per Julian year: the unit of the proper motions (mas/yr).
DAYS_PER_YEAR = 365.25

#: Names of the single-star parameters, in the order of the columns of
#: :meth:`AlongScanSeries.base_design`.
_BASE_PARAMETERS: Final = ("ra_offset", "dec_offset", "parallax", "pmra", "pmdec")

#: Names of the four orbit constants, in the order of the orbit columns
#: ``cos(phi)cos(theta)``, ``cos(phi)sin(theta)``, ``sin(phi)cos(theta)``,
#: ``sin(phi)sin(theta)``.
ORBIT_PARAMETERS: Final = ("A", "B", "F", "G")

#: Names a nuisance column cannot take: the fit reports every coefficient by name,
#: so a nuisance term called ``parallax`` would silently replace the parallax.
_RESERVED_NAMES: Final = frozenset(_BASE_PARAMETERS + ORBIT_PARAMETERS)

#: The narrowest prior a nuisance coefficient may take. Its pseudo-observation weighs
#: ``1/sigma**2`` in the normal equations, which must stay finite (1e300 here). A
#: coefficient meant to be exactly 0 is better left out of the nuisance columns.
_MIN_PRIOR_SIGMA: Final = 1e-150


def _column_norms(matrix: np.ndarray, axis: int = 0) -> np.ndarray:
    """Euclidean norms along ``axis`` that cannot overflow (each vector is divided by
    its largest magnitude first). A zero vector gets 1, so dividing by it is a no-op.
    """
    peak = np.max(np.abs(matrix), axis=axis, keepdims=True)
    peak = np.where(peak > 0.0, peak, 1.0)
    norms = peak * np.sqrt(np.sum((matrix / peak) ** 2, axis=axis, keepdims=True))
    norms = np.where(norms > 0.0, norms, 1.0)
    return np.squeeze(norms, axis=axis)


def _vector(values: object, name: str) -> FloatArray:
    return as_float_array(values, name=name, ndim=1)


@dataclass(frozen=True, eq=False)
class AlongScanSeries:
    """One-dimensional astrometry of one source: abscissae along the scan direction.

    The abscissa of a single star moving linearly with parallax is

    .. math::

        w = \\Delta\\alpha^* \\sin\\theta + \\Delta\\delta \\cos\\theta
            + \\varpi f_w + (t - T)(\\mu_{\\alpha^*} \\sin\\theta
            + \\mu_\\delta \\cos\\theta),

    where :math:`\\theta` is the position angle of the scan direction (from north
    towards east), :math:`f_w` the along-scan parallax factor and :math:`T` the
    reference epoch (the Gaia DR4 documentation, eq. 4.144). An orbiting photocentre
    adds :math:`X(c A + s B) + Y(c F + s G)` with the Thiele-Innes constants.

    Parameters
    ----------
    time : numpy.ndarray
        Barycentric observation times, days.
    abscissa : numpy.ndarray
        Along-scan coordinates ``w`` of the source relative to a reference position,
        mas.
    error : numpy.ndarray
        1-sigma uncertainties of ``abscissa``, mas.
    scan_angle : numpy.ndarray
        Position angle of the scan direction, **radians** (see :meth:`from_arrays`
        for degrees).
    parallax_factor : numpy.ndarray
        Along-scan parallax factor ``dw/d(parallax)``.
    nuisance : Mapping[str, numpy.ndarray], optional
        Further linear terms fitted together with the astrometric parameters. Each
        column holds, per measurement, the derivative ``dw/dp`` of the abscissa
        with respect to the term's coefficient ``p``: the model adds
        ``p * column``, and the fit reports ``p`` under the column's name. For
        example, the ``"colour"`` term of :func:`cuperiod.read_gaia_epoch_astrometry`
        is signed so that its coefficient is the correction *added* to
        ``nu_eff_used_in_astrometry`` (the source's pseudocolour is their sum,
        um^-1). Names must be distinct and differ from the fitted parameters
        ``ra_offset``, ``dec_offset``, ``parallax``, ``pmra``, ``pmdec``, ``A``,
        ``B``, ``F`` and ``G``.
    reference_epoch : float, optional
        Time (same scale as ``time``) to which positions are referred and from
        which proper motions are counted. ``None`` uses the mean time.
    meta : Mapping, optional
        Free-form metadata (source id, survey, reference position, ...).
    nuisance_prior : Mapping[str, float], optional
        Gaussian priors on nuisance coefficients, centred on 0: name -> standard
        deviation, in the coefficient's units. Each enters every fit of the series
        (:func:`~cuperiod.fit_astrometry` and the single-star model of
        :func:`~cuperiod.astrometric_periodogram`) as one pseudo-observation
        ``0 = p +- sigma``, so a coefficient the measurements constrain poorly stays
        near 0. :func:`cuperiod.read_gaia_epoch_astrometry` gives its ``"colour"``
        term the prior AGIS used, 0.085 um^-1. Each name must be a nuisance column,
        and each standard deviation a number from 1e-150 up (to hold a coefficient
        at exactly 0, leave its column out).
    """

    time: FloatArray
    abscissa: FloatArray
    error: FloatArray
    scan_angle: FloatArray
    parallax_factor: FloatArray
    nuisance: Mapping[str, FloatArray] = field(default_factory=dict)
    reference_epoch: float | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)
    nuisance_prior: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        time = _vector(self.time, "time")
        arrays = {
            "abscissa": _vector(self.abscissa, "abscissa"),
            "error": _vector(self.error, "error"),
            "scan_angle": _vector(self.scan_angle, "scan_angle"),
            "parallax_factor": _vector(self.parallax_factor, "parallax_factor"),
        }
        for name, values in arrays.items():
            if values.size != time.size:
                raise ValueError(
                    f"{name} and time length mismatch: {values.size} != {time.size}"
                )
        nuisance = {}
        for name, values in dict(self.nuisance).items():
            column = _vector(values, f"nuisance column {name!r}")
            if column.size != time.size:
                raise ValueError(
                    f"nuisance column {name!r} and time length mismatch: "
                    f"{column.size} != {time.size}"
                )
            key = str(name)
            if key in _RESERVED_NAMES:
                raise ValueError(
                    f"nuisance column name {key!r} is taken by a fitted parameter; "
                    "rename the column (reserved: "
                    f"{', '.join(_BASE_PARAMETERS + ORBIT_PARAMETERS)})"
                )
            if key in nuisance:
                raise ValueError(
                    f"two nuisance columns are named {key!r}; their coefficients "
                    "would share one name"
                )
            nuisance[key] = column
        prior: dict[str, float] = {}
        for name, sigma in dict(self.nuisance_prior).items():
            key = str(name)
            if key not in nuisance:
                columns = ", ".join(repr(k) for k in nuisance) or "none"
                raise ValueError(
                    f"nuisance_prior names {key!r}, which is not a nuisance column "
                    f"(the nuisance columns: {columns})"
                )
            value = float("nan")
            if not isinstance(sigma, (bool, np.bool_, str, bytes)):
                with contextlib.suppress(TypeError, ValueError, OverflowError):
                    value = float(sigma)
            if not (np.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"the prior on {key!r} must be a positive standard deviation, "
                    f"got {sigma!r}"
                )
            if value < _MIN_PRIOR_SIGMA:
                raise ValueError(
                    f"the prior on {key!r} is too narrow ({sigma!r} < "
                    f"{_MIN_PRIOR_SIGMA:g}); to hold the coefficient at 0, leave the "
                    "nuisance column out instead"
                )
            prior[key] = value
        reference = self.reference_epoch
        if reference is not None:
            reference = float(reference)
            if not np.isfinite(reference):
                raise ValueError(f"reference_epoch must be finite, got {reference}")
        object.__setattr__(self, "time", time)
        for name, values in arrays.items():
            object.__setattr__(self, name, values)
        object.__setattr__(self, "nuisance", nuisance)
        object.__setattr__(self, "nuisance_prior", prior)
        object.__setattr__(self, "reference_epoch", reference)
        object.__setattr__(self, "meta", dict(self.meta))

    @classmethod
    def from_arrays(
        cls,
        time: object,
        abscissa: object,
        error: object,
        scan_angle: object,
        parallax_factor: object,
        *,
        degrees: bool = True,
        nuisance: Mapping[str, object] | None = None,
        reference_epoch: float | None = None,
        meta: Mapping[str, Any] | None = None,
        nuisance_prior: Mapping[str, float] | None = None,
    ) -> AlongScanSeries:
        """Build from array-likes; ``scan_angle`` in degrees unless ``degrees=False``.

        Gaia's ``scan_pos_angle`` is in degrees, measured from north towards east.
        """
        angle = _vector(scan_angle, "scan_angle")
        return cls(
            time=_vector(time, "time"),
            abscissa=_vector(abscissa, "abscissa"),
            error=_vector(error, "error"),
            scan_angle=np.deg2rad(angle) if degrees else angle,
            parallax_factor=_vector(parallax_factor, "parallax_factor"),
            nuisance={k: _vector(v, k) for k, v in dict(nuisance or {}).items()},
            reference_epoch=reference_epoch,
            meta=dict(meta or {}),
            nuisance_prior=dict(nuisance_prior or {}),
        )

    @property
    def n(self) -> int:
        """Number of measurements."""
        return int(self.time.size)

    @property
    def baseline(self) -> float:
        """Time span ``max(time) - min(time)`` in days (0.0 if empty)."""
        if self.time.size == 0:
            return 0.0
        return float(self.time.max() - self.time.min())

    def _usable(self) -> np.ndarray:
        mask = (
            np.isfinite(self.time)
            & np.isfinite(self.abscissa)
            & np.isfinite(self.error)
            & (self.error > 0.0)
            & np.isfinite(self.scan_angle)
            & np.isfinite(self.parallax_factor)
        )
        for column in self.nuisance.values():
            mask &= np.isfinite(column)
        return mask

    def finite(self) -> AlongScanSeries:
        """A copy without measurements that have a non-finite value or a bad error."""
        mask = self._usable()
        if mask.all():
            return self
        return AlongScanSeries(
            time=self.time[mask],
            abscissa=self.abscissa[mask],
            error=self.error[mask],
            scan_angle=self.scan_angle[mask],
            parallax_factor=self.parallax_factor[mask],
            nuisance={k: v[mask] for k, v in self.nuisance.items()},
            reference_epoch=self.reference_epoch,
            meta=self.meta,
            nuisance_prior=self.nuisance_prior,
        )

    def resolved_reference_epoch(self) -> float:
        """``reference_epoch``, or the mean time when it is not set."""
        if self.reference_epoch is not None:
            return self.reference_epoch
        if self.time.size == 0:
            return 0.0
        return float(np.mean(self.time))

    def base_design(self, reference_epoch: float) -> tuple[FloatArray, list[str]]:
        """The single-star design matrix ``(n, 5 + n_nuisance)`` and its column names.

        Columns: ``sin(theta)``, ``cos(theta)``, the parallax factor, and
        ``tau*sin(theta)``, ``tau*cos(theta)`` with ``tau`` in Julian years from the
        reference epoch, then the nuisance columns. The coefficients are the position
        offsets ``ra_offset`` (alpha*) and ``dec_offset`` at the reference epoch
        (mas), ``parallax`` (mas), ``pmra``/``pmdec`` (mas/yr), and one per nuisance
        column.
        """
        s, c = np.sin(self.scan_angle), np.cos(self.scan_angle)
        tau = (self.time - reference_epoch) / DAYS_PER_YEAR
        columns = [s, c, self.parallax_factor, tau * s, tau * c]
        names = list(_BASE_PARAMETERS)
        for name, values in self.nuisance.items():
            columns.append(values)
            names.append(name)
        return np.stack(columns, axis=1), names

    def prior_rows(self) -> FloatArray:
        """The whitened pseudo-observations of :attr:`nuisance_prior`.

        One row per prior, with as many columns as :meth:`base_design`: ``1/sigma``
        in the column of its coefficient and 0 elsewhere. The target of every row is
        0, so appended to the whitened design a row adds ``(p / sigma)**2`` to the
        chi-square. ``(0, 5 + n_nuisance)`` without priors.
        """
        names = [*_BASE_PARAMETERS, *self.nuisance]
        rows = np.zeros((len(self.nuisance_prior), len(names)))
        for i, (name, sigma) in enumerate(self.nuisance_prior.items()):
            rows[i, names.index(name)] = 1.0 / sigma
        return rows


__all__ = ["DAYS_PER_YEAR", "ORBIT_PARAMETERS", "AlongScanSeries"]
