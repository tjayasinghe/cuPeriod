"""Readers for survey-specific light-curve products.

The generic loaders (:meth:`cuperiod.LightCurve.from_file`,
:meth:`cuperiod.MultiBandLightCurve.from_file`) read any table whose columns name a
time, a value and an error. Some survey products need more than a column map: their
bands live in separate columns, their quality flags decide which points are
measurements, their times are on a survey-specific scale. Each module here reads one
such product into ordinary cuPeriod light curves.

* :mod:`cuperiod.surveys.gaia` -- Gaia DR4 and DR3 epoch photometry.
"""

from __future__ import annotations

from cuperiod.surveys.gaia import (
    GAIA_TIME_ZERO,
    GaiaErrorRenormalisation,
    gaia_time_to_bjd,
    iter_gaia_epoch_photometry,
    read_gaia_epoch_photometry,
)

__all__ = [
    "GAIA_TIME_ZERO",
    "GaiaErrorRenormalisation",
    "gaia_time_to_bjd",
    "iter_gaia_epoch_photometry",
    "read_gaia_epoch_photometry",
]
