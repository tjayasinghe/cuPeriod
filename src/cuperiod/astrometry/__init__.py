"""Period search on one-dimensional (along-scan) astrometry.

Gaia DR4 publishes the individual along-scan measurements of about two billion
sources (``epoch_astrometry``). Only a small fraction of them were searched for
orbital motion by the Gaia pipelines. This package searches them:

* :class:`AlongScanSeries` -- the measurements of one source (abscissa, error, scan
  angle, parallax factor, time), from :func:`cuperiod.read_gaia_epoch_astrometry` or
  built from arrays (e.g. Hipparcos intermediate data).
* :func:`astrometric_periodogram` -- the drop in chi-square a circular photocentre
  orbit buys over the single-star model, on a frequency grid, through the same NUFFT
  engine as GLS (CPU or GPU).
* :func:`fit_astrometry` -- the least-squares solution at one frequency (or none),
  with the orbit's semi-major axis, inclination and significance.
"""

from __future__ import annotations

from cuperiod.astrometry.fit import (
    AstrometricFit,
    campbell_from_thiele_innes,
    fit_astrometry,
)
from cuperiod.astrometry.periodogram import (
    ORBIT_PARAMETERS,
    astrometric_periodogram,
    default_astrometric_grid,
)
from cuperiod.astrometry.series import AlongScanSeries

__all__ = [
    "ORBIT_PARAMETERS",
    "AlongScanSeries",
    "AstrometricFit",
    "astrometric_periodogram",
    "campbell_from_thiele_innes",
    "default_astrometric_grid",
    "fit_astrometry",
]
