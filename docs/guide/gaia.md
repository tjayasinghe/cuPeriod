# Gaia epoch photometry

Gaia DR4 (December 2026) publishes epoch photometry for **every source**: about
1.2 × 10¹¹ field-of-view transits in G, BP and RP over 66 months. cuPeriod reads the
archive's files directly into multi-band light curves, searches them over a frequency
range that suits Gaia's sampling, and names the aliases Gaia's scanning law produces.

```python
import cuperiod as cup

lc = cup.read_gaia_epoch_photometry("EPOCH_PHOTOMETRY-Gaia DR4 4111834567779557376.xml")
pg = cup.periodogram(lc, "GLS")          # joint G/BP/RP fit, shared period
print(pg.best_period())
print(cup.alias_diagnostics(pg, lc).summary())
```

## Why Gaia needs its own reader

A Gaia epoch-photometry file is not a generic light-curve table:

* **Bands are columns, not rows.** A DR4 row is one transit carrying `g_obs_time`,
  `g_flux`, `g_flux_error`, `g_mag` *and* the `bp_*` and `rp_*` set, each band with its
  own observation time. There is no band column to split on, so neither
  {meth}`~cuperiod.LightCurve.from_file` nor a {class}`~cuperiod.ColumnMap` can read it
  (they raise an error that points here).
* **Times are Gaia's own**: barycentric JD in TCB minus 2455197.5. cuPeriod returns
  BJD in TDB by default — TCB runs about 18.6 s ahead over the mission.
* **The per-source file keeps `source_id` outside the table.** DataLink's default
  structure writes one VOTable per source with `source_id` as a `PARAM`, which astropy's
  `Table.read` drops.
* **ESA asks for the epoch errors to be renormalised.** cuPeriod ships ESA's tables
  and applies them by default (see [below](#error-renormalisation)).
* **The generic search range is badly wrong for Gaia.** See
  [the search range](#the-search-range).

## Reading

{func}`~cuperiod.read_gaia_epoch_photometry` returns one source;
{func}`~cuperiod.iter_gaia_epoch_photometry` yields every source in its input, in order of
first appearance. Both accept:

| Input | Example |
|---|---|
| A DataLink file, one source (`DATAMODEL_STANDARD`, the default) | `EPOCH_PHOTOMETRY-Gaia DR4 123.xml` |
| A DataLink file, many sources (`DATAMODEL_GAIA`) | `EPOCH_PHOTOMETRY_DATAMODEL_GAIA.ecsv` |
| A `.zip` of such files (a multi-source download) | `datalink.zip` |
| A folder, or a glob pattern | `"downloads/"`, `"downloads/*.xml.gz"` |
| An astropy, pandas or pyarrow table, or a `{column: array}` dict | `Table.read(...)` |
| The dict that astroquery's `Gaia.load_data` returns | `{name: [Table, ...]}` |
| A list of any of these | |

VOTable (`.xml`, `.vot`), ECSV, CSV, FITS and Parquet are read, compressed or not
(`.gz`, `.bz2`, `.xz`). The DR3 layouts read too: the archive's flat table (`time`,
`band`, `mag`, `flux`, …, `rejected_by_variability`) and the bulk download's per-source
arrays (`g_transit_time`, `bp_obs_time`, …).

```python
# Everything a DataLink request returned, straight into a batch run keyed by source_id
summary = cup.batch_periodograms(
    cup.iter_gaia_epoch_photometry("datalink.zip"), "GLS", sink="gaia_gls.parquet"
)

# One source out of a multi-source table
lc = cup.read_gaia_epoch_photometry(table, source_id=4111834567779557376)
```

Each light curve's `meta` carries `source_id` (also as `id`, which batch runs use as
the key), `survey` (`"Gaia DR4"` or `"Gaia DR3"`), `time_system` and the `source` file.

### Options

`bands`
: Which bands, in order: `("G", "BP", "RP")` by default. A single string — `bands="G"` —
  returns a single-band {class}`~cuperiod.LightCurve`, for the methods that take one
  band (TLS) or for G-only work. A band left with no point is dropped from a multi-band
  curve.

`domain`
: `"magnitude"` (default): Vega magnitudes, with errors `(2.5 / ln 10) σ_F / F` from the
  flux errors. `"flux"`: fluxes in e⁻ s⁻¹ with their errors.

`time`
: `"bjd_tdb"` (default), `"bjd_tcb"`, or `"gaia"` for the native `BJD(TCB) − 2455197.5`.
  {func}`cuperiod.surveys.gaia.gaia_time_to_bjd` does the conversion on its own.

`reject`
: Which flagged points to drop. Points without a measurement are always dropped: a
  non-finite time, value or error (BP/RP fluxes are NaN when rejected or unavailable),
  and DR4 G transits with `g_n_obs = 0` (no AF CCD contributed).

  * `"auto"` (default) — DR3: the variability processing's rejections
    (`rejected_by_variability`), DPAC's advice for time series. DR4: nothing more; its
    epoch photometry carries no variability flags (they are published separately).
  * `"none"` — nothing more.
  * `"variability"` — as `"auto"` for DR3; an error for DR4.
  * `"photometry"` — what the photometric processing excluded from the source's mean
    photometry: DR3's `rejected_by_photometry`; in DR4, bit 6 (pre-filtered on flags)
    or bit 7 (rejected in source accumulation) of the band's `phot_ccd_proc_flags` entry,
    and for G all of AF1–AF8. That outlier rejection was designed for the *mean*
    magnitude and can remove real eclipses and maxima, so it is opt-in.

:::{note}
The DR4 data model lists the twelve `phot_ccd_proc_flags` entries as SM, AF1–AF9, BP,
RP; cuPeriod takes entry 10 for BP and 11 for RP in that order. The DR4 G-band rule (a
transit is rejected only when all of AF1–AF8 are flagged) is cuPeriod's choice: the
FoV-level G flux is built from all calibrated CCDs, and transits on CCD row 4 have no
AF9.
:::

### Error renormalisation

The DR4 known issues ask users to renormalise the epoch-photometry errors: an extra flux
error, tabulated per band in half-magnitude bins, is added in quadrature. ESA publishes
the tables as a small zip
([Gaia DR4 coefficients for photometric error renormalisation](https://www.cosmos.esa.int/web/gaia/dr4-coefficients-for-photometric-error-renormalization)).
cuPeriod ships unmodified copies of the three it needs (G per transit, BP, RP) and, by
default (`error_renormalisation="auto"`), applies them to every DR4 light curve before
forming magnitude errors. DR3 data are left alone. `meta["errors_renormalised"]` says
whether the correction was applied:

```python
lc = cup.read_gaia_epoch_photometry(path)                              # corrected
raw = cup.read_gaia_epoch_photometry(path, error_renormalisation=None)  # as published

# A newer ESA release of the tables, instead of the bundled ones:
renorm = cup.surveys.gaia.GaiaErrorRenormalisation.read("coefficients-v2.zip")
lc = cup.read_gaia_epoch_photometry(path, error_renormalisation=renorm)
```

The tables are interpolated linearly in magnitude and held at their ends, as ESA
describes. The correction matters most for faint stars and for weighting G against BP and
RP in a multi-band fit. ESA notes that the DR4 variability processing already applied it,
so `vari_*` periods were derived from renormalised errors.

:::{admonition} Credit for the bundled tables
The tables are ESA data, distributed with cuPeriod under the
[Gaia data licence](https://www.cosmos.esa.int/web/gaia-users/license) (not under
cuPeriod's GPL), credited to ESA/Gaia/DPAC/CU5 and prepared by Saad Ahmed and Dafydd Wyn
Evans. If your results use them, cite *Gaia Data Release 4: Photometric calibrations and
catalogue* (D. W. Evans et al.). Provenance and checksums are in
`cuperiod/surveys/data/NOTICE.md`.
:::

## The search range

Most methods pick their highest trial frequency from the sampling. GLS follows astropy's
rule, `5 × N / (2 × baseline)`: about **0.2 cycles/day** for a Gaia light curve of a
few hundred transits over 5.5 years. With that ceiling no period under four days would
be searched, so RR Lyrae, Cepheids and short-period binaries would be silently missed.
Gaia's transits come in pairs 106.5 minutes apart and in visits of consecutive 6-hour
rotations, so its sampling resolves much higher frequencies.

Gaia light curves therefore carry a default ceiling of **25 cycles/day** (periods down
to about an hour) in `meta["default_maximum_frequency"]`. Every method's automatic grid
stops there, unless your settings set `maximum_frequency` or `nyquist_factor`, or you
pass an explicit `grid=`:

```python
pg = cup.periodogram(lc, "GLS")                                   # 1/baseline .. 25 c/d
pg = cup.periodogram(lc, "GLS", settings=cup.GLSSettings(maximum_frequency=60.0))
```

Any light curve can use the same mechanism: set
`meta["default_maximum_frequency"]` when you build it.

## Aliases from the scanning law

Gaia's window comes from how it scans the sky, not from nights and seasons. Measured on
the DR3 sampling of 456 sources across the sky, it has two families of peaks:

* **The spin comb**: multiples of the 6-hour spin (4.002 cycles/day). The strongest
  peaks are at 12 and 16 c/d; 8 c/d is suppressed because each visit is a pair of
  transits 106.5 minutes apart.
* **The scan pattern** below 0.8 c/d: revisits a few days apart while the scan circle
  passes over the star, and the 63-day precession of the spin axis beating with the year
  (peaks at (5.8 m + n) cycles per year, e.g. 46.8, 53.7 and ~96 days).

{func}`~cuperiod.alias_diagnostics` recognises a Gaia light curve from its `meta` and
names its window peaks `gaia-spin` and `gaia-scan`. It also measures the window up to
16.5 c/d and keeps only the strongest peak of each spin lobe:

```text
Alias check: f = 1.7026331 c/d (P = 0.58732559 d), statistic 0.974947
  Rayleigh 1/T = 0.001044 c/d; verdict: clean - no non-harmonic competitor reaches 0.70
  window peaks (Gaia scanning law): 11.9965 c/d (1.00), 0.313291 c/d (0.96), ...
   score    predicted      matched   sep/R  relation
    0.36      13.6992      13.6994    0.20  gaia-spin-alias m=+1 (f_w=11.997/d)
    0.32      17.7032      17.7032    0.00  gaia-spin-alias m=+1 (f_w=16.001/d)
```

Pass `sampling="gaia"` for Gaia data you built yourself, or `sampling="ground"` to get
the ground-based labels back.

## Epoch astrometry

DR4's along-scan astrometry has its own reader and period search:
{func}`~cuperiod.read_gaia_epoch_astrometry` and
{func}`~cuperiod.astrometric_periodogram` (see {doc}`astrometry`).

## Wide tables in general

The reshape underneath is available for any table that keeps each band in its own
columns: {meth}`MultiBandLightCurve.from_wide <cuperiod.MultiBandLightCurve.from_wide>`
(see {doc}`light-curves`).
