"""Third-party data files the survey readers ship with (see ``NOTICE.md``).

A package so that :mod:`importlib.resources` can locate the files in an installed
wheel as well as in a source checkout.

* ``AdditionalErrorsGfov.csv``, ``AdditionalErrorsBp.csv``,
  ``AdditionalErrorsRp.csv`` -- ESA's Gaia DR4 coefficients for photometric error
  renormalisation, unmodified, with ESA's own ``ESA-README.txt``. Used by
  :class:`cuperiod.surveys.gaia.GaiaErrorRenormalisation`.
"""
