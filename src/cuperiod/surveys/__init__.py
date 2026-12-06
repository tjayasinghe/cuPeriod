"""Readers for survey-specific light-curve products.

The generic loaders (:meth:`cuperiod.LightCurve.from_file`,
:meth:`cuperiod.MultiBandLightCurve.from_file`) read any table whose columns name a
time, a value and an error. Some survey products need more than a column map: their
bands live in separate columns, their quality flags decide which points are
measurements, their times are on a survey-specific scale. Each module here reads one
such product into ordinary cuPeriod light curves.

* :mod:`cuperiod.surveys.gaia` -- Gaia DR4 and DR3 epoch photometry.
* :mod:`cuperiod.surveys.gaia_astrometry` -- Gaia DR4 epoch astrometry.
"""

from __future__ import annotations

from cuperiod.surveys.gaia import (
    GAIA_DR4_RENORMALISATION_URL,
    GAIA_TIME_ZERO,
    GaiaErrorRenormalisation,
    download_gaia_error_renormalisation,
    find_gaia_error_renormalisation,
    gaia_time_to_bjd,
    iter_gaia_epoch_photometry,
    read_gaia_epoch_photometry,
)
from cuperiod.surveys.gaia_astrometry import (
    iter_gaia_epoch_astrometry,
    read_gaia_epoch_astrometry,
)

__all__ = [
    "GAIA_DR4_RENORMALISATION_URL",
    "GAIA_TIME_ZERO",
    "GaiaErrorRenormalisation",
    "download_gaia_error_renormalisation",
    "find_gaia_error_renormalisation",
    "gaia_time_to_bjd",
    "iter_gaia_epoch_astrometry",
    "iter_gaia_epoch_photometry",
    "read_gaia_epoch_astrometry",
    "read_gaia_epoch_photometry",
]
