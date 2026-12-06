# Gaia epoch photometry

Gaia DR4 (December 2026) publishes epoch photometry for **every source**: about
1.2 × 10¹¹ field-of-view transits in G, BP and RP over 66 months. cuPeriod reads the
archive's files directly into multi-band light curves, searches them over a frequency
range that suits Gaia's sampling, and names the aliases Gaia's scanning law produces.

```python
import cuperiod as cup

cup.download_gaia_error_renormalisation()   # once: ESA's error tables (see below)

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
  {meth}`~cuperiod.LightCurve.from_file` nor a {class}`~cuperiod.ColumnMap` can read a
  DR4 file (they raise an error that points here). DR3's flat table (`time`, `band`,
  `mag`, …) does load through them, but with a warning: read that way its times stay on
  Gaia's scale, its flags are ignored and no search ceiling suited to Gaia is set, so a
  period search misses periods shorter than a few days.
* **Times are Gaia's own**: barycentric JD in TCB minus 2455197.5. cuPeriod returns
  BJD in TDB by default. TCB runs ahead of TDB by 18.4–21.1 s over DR4's 2014–2020
  span (19.8 s at J2017.5), growing by about 0.49 s a year.
* **The per-source file keeps `source_id` outside the table.** DataLink's default
  structure writes one VOTable per source with `source_id` as a `PARAM`, which astropy's
  `Table.read` drops.
* **ESA asks for the epoch errors to be renormalised**, with tables it publishes under
  a non-commercial licence. cuPeriod cannot ship them, but downloads them for you once
  and then applies them by default (see [below](#error-renormalisation)).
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
| The dict that astroquery's `Gaia.load_data` returns | `{name: [TableElement or Table, ...]}` |
| A list of any of these | |

VOTable (`.xml`, `.vot`, `.votable`), ECSV, CSV, FITS and Parquet are read, compressed
or not (`.gz`, `.bz2`, `.xz`). The DR3 layouts read too: the archive's flat table
(`time`, `band`, `mag`, `flux`, …, `rejected_by_variability`) and the bulk download's
per-source arrays (`g_transit_time`, `bp_obs_time`, …). A plain `time`/`band`/`mag`
table is taken for Gaia's flat layout only when its bands are `G`, `BP` and `RP` or it
has a Gaia column (`transit_id`, `rejected_by_variability`, `flux_over_error`).

```python
# Everything a DataLink request returned, straight into a batch run keyed by source_id
summary = cup.batch_periodograms(
    cup.iter_gaia_epoch_photometry("datalink.zip"), "GLS", sink="gaia_gls.parquet"
)

# One source out of a multi-source table
lc = cup.read_gaia_epoch_photometry(table, source_id=4111834567779557376)
```

Each light curve's `meta` carries `source_id` (also as `id`, which batch runs use as
the key), `survey` (`"Gaia DR4"` or `"Gaia DR3"`), `time_system`, the search ceiling
`default_maximum_frequency`, `errors_renormalised` and the `source` file. Each band of
a multi-band curve carries the same keys in its own `meta`, plus `band`, so
`lc.bands["G"]` on its own is still a Gaia light curve, and so is `dict(lc.bands)`
handed to {func}`~cuperiod.periodogram` (a `{band: LightCurve}` mapping keeps the keys
every band agrees on). A per-source table that has
lost its `source_id` PARAM (read with astropy's `Table.read`, say) takes the
`source_id` from its DataLink file name (`… Gaia DR4 <source_id>.xml`).

A DataLink request for several products at once returns them side by side. Inside a
zip, a folder, a glob, a list or astroquery's dictionary, the reader passes over the
tables of other Gaia products (epoch astrometry, XP spectra, RVS, …: recognised by
their columns or their DataLink file name) and names them in one warning at the end.
Any other table that is not epoch photometry is an error, as is a table or file given
on its own.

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

`error_renormalisation`
: `"auto"` (default), loaded tables, the path of ESA's archive, or `None`: see
  [error renormalisation](#error-renormalisation).

`on_error`
: What to do with a file or zip member that cannot be read: truncated, corrupt
  (including a damaged compressed stream), or a service's error document.
  `"raise"` (default) raises a `ValueError` that names it
  (`<file>: cannot be read (<error>)`, or `archive.zip!member` inside a zip);
  `"warn"` passes over it with a warning and reads the rest; `"skip"` passes over it
  silently.

:::{note}
The DR4 data model lists the twelve `phot_ccd_proc_flags` entries as SM, AF1–AF9, BP,
RP; cuPeriod takes entry 10 for BP and 11 for RP in that order. The DR4 G-band rule (a
transit is rejected only when all of AF1–AF8 are flagged) is cuPeriod's choice: the
FoV-level G flux is built from all calibrated CCDs, and transits on CCD row 4 have no
AF9.
:::

### Service errors and safety

Archive services answer errors in VOTable too. A DataLink or TAP error document
(`QUERY_STATUS="ERROR"`) raises a {class}`~cuperiod.VOTableError` (a
`ValueError`) that quotes the service: `<file>: the service reported an error:
<message>`. Inside a folder or a zip, `on_error="warn"` or `"skip"` passes over it
like any other unreadable file. A result the service cut short
(`QUERY_STATUS="OVERFLOW"`) is read, with a warning that it does not hold every row
asked for.

A VOTable may point at its data instead of holding it (`<STREAM href="...">`). cuPeriod
refuses such files and never fetches the URL or reads the file they name, so opening a
download cannot make it reach out to a server; this holds for every reader, the generic
loaders included. DataLink's own files hold their data inline.

### Error renormalisation

The DR4 known issues ask users to renormalise the epoch-photometry errors: an extra flux
error, tabulated per band in half-magnitude bins, is added in quadrature. ESA publishes
the tables as a small zip
([Gaia DR4 coefficients for photometric error renormalisation](https://www.cosmos.esa.int/web/gaia/dr4-coefficients-for-photometric-error-renormalization)),
under a non-commercial licence, so they are not part of cuPeriod. Download them once:

```python
cup.download_gaia_error_renormalisation()   # ESA's zip, into cuPeriod's cache folder
```

From then on the readers apply them by default (`error_renormalisation="auto"`) to
every DR4 light curve, in each band that has flux errors, before forming magnitude
errors. DR3 data are left alone. `meta["errors_renormalised"]` says whether the
correction was applied: on a multi-band curve it is true only if it was applied to
every band, and each band's own `meta` says it for that band.

```python
lc = cup.read_gaia_epoch_photometry(path)                              # corrected
raw = cup.read_gaia_epoch_photometry(path, error_renormalisation=None)  # as published

# A copy of ESA's archive kept elsewhere, or a newer release of the tables:
renorm = cup.surveys.GaiaErrorRenormalisation.read("coefficients-v2.zip")
lc = cup.read_gaia_epoch_photometry(path, error_renormalisation=renorm)
```

`"auto"` applies the tables {func}`~cuperiod.surveys.gaia.find_gaia_error_renormalisation`
names, in this order:

1. the path in the environment variable `CUPERIOD_GAIA_RENORMALISATION`: ESA's zip or
   its unpacked folder (a path that does not exist raises `FileNotFoundError`);
2. the archive {func}`~cuperiod.download_gaia_error_renormalisation` saved in
   cuPeriod's cache folder: `$CUPERIOD_CACHE_DIR` if set, else
   `%LOCALAPPDATA%\cuperiod` on Windows, `~/Library/Caches/cuperiod` on macOS and
   `$XDG_CACHE_HOME/cuperiod` (`~/.cache/cuperiod`) elsewhere;
3. nothing. DR4 errors are then read as published, `meta["errors_renormalised"]` is
   `False`, and the first DR4 read of the session warns once ("Gaia DR4
   epoch-photometry errors are read as published, not renormalised: …").
   `error_renormalisation=None` reads without the tables and without the warning.

{func}`~cuperiod.download_gaia_error_renormalisation` takes an optional `destination`
(a folder, or a path ending in `.zip`), checks that what it downloaded is ESA's archive
before moving it into place (`ValueError`, with nothing saved, if not) and returns the
saved path. A file already there is returned untouched unless `overwrite=True`, for a
revised release. A copy saved outside the cache folder is not found by `"auto"`: set
`CUPERIOD_GAIA_RENORMALISATION` to it, or pass it as `error_renormalisation=`. That is
also the way on a machine without internet access, such as a cluster node: download the
zip once elsewhere and point the variable at it. Tables passed explicitly (loaded, or a
path) raise if the data are not DR4 or lack the flux errors. A loaded
{class}`~cuperiod.surveys.gaia.GaiaErrorRenormalisation` is read-only and can be pickled,
so it can be handed to a process pool.

The tables are interpolated linearly in magnitude and held at their ends, as ESA
describes. The correction matters most for faint stars and for weighting G against BP and
RP in a multi-band fit. ESA notes that the DR4 variability processing already applied it,
so `vari_*` periods were derived from renormalised errors.

:::{admonition} Licence and credit for ESA's tables
The tables are ESA data under the
[Gaia data licence](https://www.cosmos.esa.int/web/gaia-users/license),
[CC BY-NC 3.0 IGO](https://creativecommons.org/licenses/by-nc/3.0/igo/), which does not
allow commercial use (ESA's licence page points commercial users to its own terms).
cuPeriod itself is GPL-3.0-or-later and contains no ESA data:
{func}`~cuperiod.download_gaia_error_renormalisation` downloads the tables from ESA at
your request, for your use under ESA's terms. If your results use them, credit
ESA/Gaia/DPAC/CU5, cite *Gaia Data Release 4: Photometric calibrations and catalogue*
(D. W. Evans et al.), and acknowledge, as ESA asks, the use of public data provided by
ESA/Gaia/DPAC/CU5 and prepared by Saad Ahmed and Dafydd Wyn Evans.
:::

## The search range

Most methods pick their highest trial frequency from the sampling. GLS follows astropy's
rule, `5 × N / (2 × baseline)`, with N counting every point of the stacked G/BP/RP
curve. A DR4 source has a few dozen to about 120 transits per band (62–115 for the 12
sources of ESA's pre-release) over up to 5.5 years: about 0.05–0.15 c/d for G alone and
0.15–0.45 c/d for the default three-band curve. With that ceiling nothing shorter than
about 2–7 days (7–20 days for G alone) would be searched, so RR Lyrae, δ Scuti stars,
short-period Cepheids and close binaries would be silently missed. Gaia's transits come
in pairs 106.5 minutes apart and in visits of
consecutive 6-hour rotations, so its sampling resolves much higher frequencies.

Gaia light curves therefore carry a default ceiling of **25 cycles/day** (periods down
to about an hour) in `meta["default_maximum_frequency"]`. The automatic grids of
{func}`~cuperiod.periodogram` and {func}`~cuperiod.batch_periodograms` stop there, and so
do the period-change tools that build one ({func}`~cuperiod.pdot_search`,
{func}`~cuperiod.batch_pdot` and {func}`~cuperiod.period_profile` when no period is
given, and {func}`~cuperiod.sliding_periodogram`'s shared frequency axis), the
`cuperiod grid-info` command and the LINCC per-curve kernel, unless your settings set
`maximum_frequency` or `nyquist_factor`, or you pass an explicit `grid=`. BLS and TLS
keep their own period ranges, and {func}`~cuperiod.wwz` its own grid:

```python
pg = cup.periodogram(lc, "GLS")                                   # 1/baseline .. 25 c/d
pg = cup.periodogram(lc, "GLS", settings=cup.GLSSettings(maximum_frequency=60.0))
```

Any light curve can use the same mechanism: set `meta["default_maximum_frequency"]` (in
cycles/day; a multi-band curve's own `meta`, not its bands') when you build it. When it
is used, it must be a finite number above 0: anything else raises `ValueError`. Remove
the key, or set it to `None`, to leave the ceiling to the method.

## Aliases from the scanning law

Gaia's window comes from how it scans the sky, not from nights and seasons. Measured on
the DR3 G-band sampling of 164 sources in 29 sky pixels (and the same on the 12 sources
of the DR4 pre-release), it has two families of peaks:

* **The spin comb.** Transits one rotation apart are a median 6.004 hours apart, so the
  comb's teeth are spaced by 3.9974 cycles/day. Each visit is a pair of transits
  through the two fields of view Δ = 106.5 minutes apart, which scales the comb by
  {math}`|\cos(\pi f \Delta)|`: the lobes at 12, 40, 28 and 16 c/d are the strongest
  (median largest window amplitude |W| 0.69, 0.67, 0.65 and 0.61), 24, 44 and 4 c/d
  follow (0.53, 0.49, 0.47), and 8 and 20 c/d are suppressed (0.28, 0.21). Each lobe
  holds several near-equal peaks, a median of two to four within 10% of its maximum,
  and they are distinct alias spacings: for DR3 source 1441155179293765376, 12.0072,
  11.9853 and 11.9963 c/d at 1.00, 0.98 and 0.94. The strongest peak of a lobe sits
  about 0.01 c/d (one scan beat) above its tooth.
* **The scan pattern** below 0.8 c/d (up to 0.66): revisits a few days apart
  while the scan circle passes over the star, and the 63-day precession of the spin
  axis beating with the year (peaks at (5.8 m + n) cycles per year, e.g. 46.8, 53.7
  and ~96 days).

{func}`~cuperiod.alias_diagnostics` recognises a Gaia light curve from its `meta` and
names its window peaks `gaia-spin` and `gaia-scan`. On Gaia sampling it measures the
window up to the top of the periodogram plus the diagnosed frequency (the largest
spacing whose alias can land on the grid), keeps up to three peaks from each spin lobe,
and keeps twelve window peaks in all (`max_window_peaks=None`; five for ground-based
sampling, as before). It costs about as much as the GLS search itself: a median of
35 ms on DR3 sampling and 63 ms on DR4, against 23 and 60 ms for GLS.

```text
Alias check: f = 1.7026841 c/d (P = 0.58730802 d), statistic 0.991262
  Rayleigh 1/T = 0.0005121 c/d; verdict: clean - no non-harmonic competitor reaches 0.70
  window peaks (Gaia scanning law):
    11.9964 c/d (1.00), 11.9854 c/d (0.89), 0.0185876 c/d (0.84), 0.391363 c/d (0.83),
    12.0358 c/d (0.83), 0.0587839 c/d (0.81), 15.9852 c/d (0.79), 0.332631 c/d (0.76),
    0.486964 c/d (0.73), 0.109221 c/d (0.71), 16.1093 c/d (0.71), 0.596288 c/d (0.71)
   score    predicted      matched   sep/R  relation
    0.49      13.6991      13.6991    0.00  gaia-spin-alias m=+1 (f_w=11.996/d)
    0.43       13.688       13.688    0.00  gaia-spin-alias m=+1 (f_w=11.985/d)
    0.40      2.09405        2.094    0.10  gaia-scan-alias m=+1 (f_w=0.39136/d)
    0.37      1.31132      1.31137    0.10  gaia-scan-alias m=-1 (f_w=0.39136/d)
    0.36      1.37005      1.37005    0.00  gaia-scan-alias m=-1 (f_w=0.33263/d)
```

(A 0.5873-day sinusoid on the DR4 sampling of source 1457486023639239296.) With so many
alias spacings in play, an `ambiguous` verdict is common on Gaia data: on simulated
sinusoids at S/N ≥ 2.5 per point it was given for about 30% of true peaks on DR3
sampling (7% on DR4 sampling), and for most peaks of pure noise.

The sampling is recognised from the survey the light curve names (its own
`meta["survey"]`, or every band's for a `{band: LightCurve}` mapping) or, when it names
none or is not passed, from the periodogram's `meta["survey"]`, which a periodogram of
a Gaia light curve carries. Pass `sampling="gaia"` for Gaia data you built yourself, or
`sampling="ground"` to get the ground-based labels back. Without a light curve, a fixed
list of Gaia spacings
(`cuperiod.diagnostics.GAIA_WINDOW_FREQUENCIES`: 12.006, 39.995, 27.992, 16.008, 23.991
and 4.002 c/d, then the scan beats at 7.8, 6.8 and 3.8 cycles per year) stands in for
the measured window. These are rough stand-ins: the strongest spacings move with the
sky position and the baseline, so pass the light curve whenever you have it.

## Epoch astrometry

DR4's along-scan astrometry has its own reader and period search:
{func}`~cuperiod.read_gaia_epoch_astrometry` and
{func}`~cuperiod.astrometric_periodogram` (see {doc}`astrometry`).

## Wide tables in general

The reshape underneath is available for any table that keeps each band in its own
columns: {meth}`MultiBandLightCurve.from_wide <cuperiod.MultiBandLightCurve.from_wide>`
(see {doc}`light-curves`). For Gaia's own files, use the Gaia reader: `from_wide` does
not convert the times, apply the flags or the renormalisation, or set the search
ceiling.
