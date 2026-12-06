"""Least-squares solutions of along-scan astrometry: a single star, or with an orbit.

:func:`fit_astrometry` solves the single-star model (offsets, parallax, proper
motion and any nuisance terms) and, given a frequency, the circular photocentre orbit
on top of it -- the model :func:`~cuperiod.astrometric_periodogram` scans. From the
orbit's four Thiele-Innes constants it derives the photocentre semi-major axis and
inclination (Binnendijk's relations, which do not depend on the phase origin) and the
significance ``a0 / sigma(a0)`` that Gaia's non-single-star catalogue also reports.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final

import numpy as np

from cuperiod.astrometry.periodogram import ORBIT_PARAMETERS
from cuperiod.astrometry.series import AlongScanSeries
from cuperiod.core._typing import FloatArray
from cuperiod.core.errors import InsufficientDataError

#: Relative step of the numerical derivative of the semi-major axis.
_DERIVATIVE_STEP: Final = 1e-6


@dataclass(frozen=True, eq=False)
class AstrometricFit:
    """A weighted least-squares solution of along-scan astrometry.

    Attributes
    ----------
    frequency : float or None
        The orbit's frequency (cycles/day), or ``None`` for the single-star model.
    reference_epoch : float
        Time to which the offsets refer, from which proper motions count, and at
        which the orbit's phase is zero.
    names : tuple of str
        Parameter names: ``ra_offset``, ``dec_offset`` (mas, alpha* and delta at the
        reference epoch, relative to the series' reference position), ``parallax``
        (mas), ``pmra``, ``pmdec`` (mas/yr), the nuisance terms, and for an orbit
        ``A``, ``B``, ``F``, ``G`` (mas).
    values : numpy.ndarray
        The fitted parameters, in the order of ``names``.
    covariance : numpy.ndarray
        Their covariance from the stated errors (not rescaled by the fit quality;
        multiply by ``unit_weight_error**2`` for that).
    chi2 : float
        Weighted sum of squared residuals, plus ``(p / sigma)**2`` for each prior of
        the series' ``nuisance_prior``.
    n_obs : int
        Measurements used.
    residuals : numpy.ndarray
        Abscissa minus model, mas, per measurement used.
    semimajor_axis, semimajor_axis_error : float or None
        Photocentre semi-major axis ``a0`` and its standard error, mas (orbit only).
    inclination : float or None
        Orbital inclination, degrees, in ``[0, 180]`` (orbit only).
    n_prior : int
        Prior pseudo-observations in the fit (the series' ``nuisance_prior``).
    """

    frequency: float | None
    reference_epoch: float
    names: tuple[str, ...]
    values: FloatArray
    covariance: FloatArray
    chi2: float
    n_obs: int
    residuals: FloatArray = field(repr=False)
    semimajor_axis: float | None = None
    semimajor_axis_error: float | None = None
    inclination: float | None = None
    n_prior: int = 0

    @property
    def period(self) -> float | None:
        """The orbit's period in days, or ``None``."""
        return None if self.frequency is None else 1.0 / self.frequency

    @property
    def dof(self) -> int:
        """Degrees of freedom: measurements and priors minus parameters."""
        return self.n_obs + self.n_prior - len(self.names)

    @property
    def unit_weight_error(self) -> float:
        """``sqrt(chi2 / dof)``: 1 when the stated errors describe the scatter."""
        return float(np.sqrt(self.chi2 / self.dof)) if self.dof > 0 else float("nan")

    @property
    def errors(self) -> Mapping[str, float]:
        """Standard error of each parameter, from :attr:`covariance`."""
        sigma = np.sqrt(np.clip(np.diag(self.covariance), 0.0, None))
        return dict(zip(self.names, (float(v) for v in sigma), strict=True))

    @property
    def parameters(self) -> Mapping[str, float]:
        """The fitted values by name."""
        return dict(zip(self.names, (float(v) for v in self.values), strict=True))

    @property
    def significance(self) -> float | None:
        """``a0 / sigma(a0)``, the orbit's detection significance (orbit only)."""
        if self.semimajor_axis is None or not self.semimajor_axis_error:
            return None
        return self.semimajor_axis / self.semimajor_axis_error


def campbell_from_thiele_innes(
    a: float, b: float, f: float, g: float
) -> tuple[float, float]:
    """Semi-major axis and inclination (degrees) from Thiele-Innes constants.

    With ``u = (A^2 + B^2 + F^2 + G^2) / 2`` and ``v = AG - BF``:
    ``a0^2 = u + sqrt(u^2 - v^2)`` and ``cos i = v / a0^2``. Both are invariant to the
    choice of phase origin, so a circular orbit fitted with an arbitrary origin gives
    the right values.
    """
    u = 0.5 * (a * a + b * b + f * f + g * g)
    v = a * g - b * f
    root = np.sqrt(max(u * u - v * v, 0.0))
    a0 = float(np.sqrt(u + root))
    if a0 == 0.0:
        return 0.0, float("nan")
    cos_i = float(np.clip(v / (a0 * a0), -1.0, 1.0))
    return a0, float(np.degrees(np.arccos(cos_i)))


def _semimajor_axis_error(values: FloatArray, covariance: FloatArray) -> float:
    """Linear error propagation of ``a0`` through a central-difference Jacobian."""
    a0, _ = campbell_from_thiele_innes(*values)
    scale = max(a0, float(np.sqrt(np.max(np.diag(covariance)))), 1e-12)
    step = _DERIVATIVE_STEP * scale
    jacobian = np.empty(4)
    for k in range(4):
        up, down = values.copy(), values.copy()
        up[k] += step
        down[k] -= step
        jacobian[k] = (
            campbell_from_thiele_innes(*up)[0] - campbell_from_thiele_innes(*down)[0]
        ) / (2.0 * step)
    return float(np.sqrt(max(float(jacobian @ covariance @ jacobian), 0.0)))


def fit_astrometry(
    series: AlongScanSeries,
    frequency: float | None = None,
    *,
    reference_epoch: float | None = None,
) -> AstrometricFit:
    """Fit along-scan astrometry with the single-star model, plus a circular orbit.

    Parameters
    ----------
    series : AlongScanSeries
        The measurements; non-finite ones are dropped.
    frequency : float, optional
        Orbital frequency in cycles/day (typically a peak of
        :func:`~cuperiod.astrometric_periodogram`). ``None`` fits the single star
        only.
    reference_epoch : float, optional
        Overrides the series' reference epoch.

    Returns
    -------
    AstrometricFit

    Raises
    ------
    InsufficientDataError
        If there are no more measurements than parameters, or the model is
        degenerate for this sampling.
    ValueError
        If ``frequency`` is given but not positive and finite, or
        ``reference_epoch`` is given but not finite.

    Notes
    -----
    The orbit is circular. For an eccentric orbit the semi-major axis from this fit
    is approximate, though the period of the periodogram peak is usually right.

    The solution and its covariance come from the singular value decomposition of
    the whitened design with its columns scaled to unit norm, so they stay accurate
    when the orbit columns nearly repeat single-star ones: at trial periods far
    beyond the baseline they tend to the offsets and proper motion, and the fitted
    constants (and their errors) grow without bound.
    """
    data = series.finite()
    if reference_epoch is not None:
        reference = float(reference_epoch)
        if not np.isfinite(reference):
            raise ValueError(f"reference_epoch must be finite, got {reference_epoch}")
    else:
        reference = data.resolved_reference_epoch()
    design, names = data.base_design(reference)
    if frequency is not None:
        nu = float(frequency)
        if not (np.isfinite(nu) and nu > 0.0):
            raise ValueError(f"frequency must be positive and finite, got {frequency}")
        phase = 2.0 * np.pi * nu * (data.time - reference)
        s, c = np.sin(data.scan_angle), np.cos(data.scan_angle)
        cos_phi, sin_phi = np.cos(phase), np.sin(phase)
        orbit = np.stack([c * cos_phi, s * cos_phi, c * sin_phi, s * sin_phi], axis=1)
        design = np.concatenate([design, orbit], axis=1)
        names = [*names, *ORBIT_PARAMETERS]
    if data.n <= design.shape[1]:
        raise InsufficientDataError(
            f"fit_astrometry: {data.n} measurements cannot constrain "
            f"{design.shape[1]} parameters"
        )
    root = 1.0 / data.error
    # The priors' pseudo-observations, after the measurements (the orbit has none).
    prior = data.prior_rows()
    prior = np.pad(prior, ((0, 0), (0, design.shape[1] - prior.shape[1])))
    whitened = np.concatenate([design * root[:, None], prior])
    # Solve through the SVD of the column-scaled whitened design and take the
    # covariance from the same factors, V S^-2 V^T. Inverting the normal matrix
    # instead squares the condition number: at trial periods a thousand baselines
    # long (condition 1e9-1e13) that returned negative variances and a wrong
    # significance while the rank test still passed. The scaling makes the rank
    # test (numpy's lstsq default, eps * max(M, N) of the largest singular value)
    # independent of the units of each column.
    norms = np.linalg.norm(whitened, axis=0)
    norms = np.where(norms > 0.0, norms, 1.0)  # an all-zero column stays zero
    left, singular, right = np.linalg.svd(whitened / norms, full_matrices=False)
    cutoff = singular[0] * np.finfo(np.float64).eps * max(whitened.shape)
    rank = int(np.count_nonzero(singular > cutoff))
    if rank < design.shape[1]:
        raise InsufficientDataError(
            f"fit_astrometry: the model is degenerate for this sampling (rank {rank} "
            f"< {design.shape[1]} parameters)"
        )
    inverse = right.T / singular  # V S^-1
    target = np.concatenate([data.abscissa * root, np.zeros(prior.shape[0])])
    projection = left.T @ target
    values: FloatArray = np.asarray((inverse @ projection) / norms, dtype=np.float64)
    covariance = np.asarray(
        (inverse @ inverse.T) / np.outer(norms, norms), dtype=np.float64
    )
    # The residual from the orthonormal factor rather than ``design @ values``,
    # which cancels when the fitted constants are huge (the same far-off periods).
    whitened_residual = target - left @ projection
    residuals = whitened_residual[: data.n] / root
    chi2 = float(np.sum(whitened_residual**2))
    a0 = a0_error = inclination = None
    if frequency is not None:
        orbit_values = values[-4:]
        orbit_covariance = covariance[-4:, -4:]
        a0, inclination = campbell_from_thiele_innes(*orbit_values)
        a0_error = _semimajor_axis_error(orbit_values, orbit_covariance)
    return AstrometricFit(
        frequency=None if frequency is None else float(frequency),
        reference_epoch=reference,
        names=tuple(names),
        values=values,
        covariance=covariance,
        chi2=chi2,
        n_obs=data.n,
        residuals=residuals,
        semimajor_axis=a0,
        semimajor_axis_error=a0_error,
        inclination=inclination,
        n_prior=int(prior.shape[0]),
    )


__all__ = ["AstrometricFit", "campbell_from_thiele_innes", "fit_astrometry"]
