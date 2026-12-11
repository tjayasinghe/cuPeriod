# Astrometric orbits

Gaia DR4 publishes the individual along-scan measurements of about two billion sources
(`epoch_astrometry`, about 1.3 × 10¹¹ rows). Each measurement is the star's position
along Gaia's scan direction at one moment, and an unseen companion makes the
photocentre wobble. ESA notes that only a small fraction of these sources were
searched for periodic motion beyond parallax by its own pipelines.
{func}`~cuperiod.astrometric_periodogram` does that search, on the CPU or the GPU, and
{func}`~cuperiod.fit_astrometry` measures the orbit it finds.

```python
import cuperiod as cup

series = cup.read_gaia_epoch_astrometry("EPOCH_ASTROMETRY-Gaia DR4 3937211745905473024.xml")
pg = cup.astrometric_periodogram(series)       # 1/baseline .. 1 c/d
best = pg.best_periods(1)[0]
fit = cup.fit_astrometry(series, best.frequency)
print(best.period, fit.semimajor_axis, fit.inclination, fit.significance)
```

## The measurements

An {class}`~cuperiod.AlongScanSeries` holds, per measurement, the time, the along-scan
abscissa `w` (mas), its error, the scan angle θ (position angle of the scan direction)
and the along-scan parallax factor. For a single star

```{math}
w = \Delta\alpha^*\sin\theta + \Delta\delta\cos\theta + \varpi f_w
    + (t - T)(\mu_{\alpha^*}\sin\theta + \mu_\delta\cos\theta),
```

with *T* the reference epoch, the DR4 documentation's eq. 4.144.
{func}`~cuperiod.read_gaia_epoch_astrometry` reads DR4 files (DataLink's
`EPOCH_ASTROMETRY`), taking the same inputs as the photometry reader: one file, a zip,
a folder, a table, or astroquery's dictionary. Inside a zip, a folder, a list or
astroquery's dictionary it passes over the tables of other Gaia products (epoch
photometry, spectra, …) with one warning; any other table must be epoch astrometry. Its
options:

`combine`
: `"ccd"` (default) keeps every CCD measurement, as AGIS fitted them.
  `"transit"` averages each transit's CCDs into one point, about nine times fewer. The
  orbit and the five astrometric parameters see the same information either way: on
  DR4 data they move by a quarter of a sigma or less, for the single stars and for the
  binaries fitted with their orbit (about a third at the published orbital periods).
  But the colour factor varies from CCD to CCD, so averaging loses leverage on the
  colour term, which moves by up to 1.3σ for single stars and about 3σ for the
  binaries.

`ccds`
: Which CCD measurements to use.

  * `"agis"` (default): the AF CCDs AGIS used along scan, its outlier rejection
    included. This reproduces DR4, and needs the `used_by_agis_al` column that
    DataLink's files carry.
  * `"af"`: every AF CCD with a centroid, including the CCDs and whole transits AGIS
    rejected. ESA's grossly wrong centroids among them are screened out
    (`outlier_threshold`). Whole rejected transits are kept, because they may hold
    orbital signal; on ESA's pre-release sample they move one single star's proper
    motion 5.7σ from DR4.
  * `"all"`: the SM CCD too, whose errors the documentation calls significantly
    underestimated and whose centroids are often tens of mas off; screened in the same
    way.

  On the pre-release sample the 581-day binary below is found with `"af"` at 574 d
  (power 0.43). Without the screen, `"af"` and `"all"` would move single stars' DR4
  parameters by up to 31σ and 3500σ.

`outlier_threshold`
: `10.0` by default. With `ccds="af"` or `"all"`, a CCD whose centroid lies more than
  this many times `hypot(centroid_pos_error_al, agis_source_excess_noise)` from the
  median of its transit's AF centroids is dropped: these are ESA's grossly wrong
  centroids, which AGIS rejected. The CCDs of a transit see the source within 44 s, so
  no orbit can trigger it. `None` keeps every CCD; any other value must be a positive
  number. It is not applied with `"agis"`, whose selection already leaves them out.

`source_excess_noise`
: Off by default. AGIS fitted a single star to every source, so for a binary the
  unmodelled orbit becomes "source excess noise": 1.2 mas for the 84-day binary below
  and 6.6 mas for Gaia BH3, against centroid errors near 0.1 mas. Added to the errors
  it would hide the orbit. Turn it on to reproduce AGIS's weights.

`colour`
: On by default: `colour_factor_al` enters, with its sign reversed, as the nuisance
  term `"colour"`, whose coefficient is the correction *added* to the effective
  wavenumber the centroids were computed with. DR4's pseudocolour is
  `series.meta["nu_eff_used_in_astrometry"] + fit.parameters["colour"]` (μm⁻¹).

`colour_prior`
: `0.085` by default: the standard deviation (μm⁻¹) of a Gaussian prior on that
  correction, centred on 0, as AGIS used. It becomes the series' `nuisance_prior`, which
  {func}`~cuperiod.fit_astrometry` and {func}`~cuperiod.astrometric_periodogram` apply as
  one pseudo-observation. It matters for faint stars, whose centroids constrain the
  colour poorly. `None` leaves the colour term free.

`time`
: `"bjd_tdb"` (default), `"bjd_tcb"` or `"gaia"`. Times are barycentric: each CCD's
  `obs_time_tcb` plus the transit's `obs_time_bary_corr`. A table without
  `obs_time_bary_corr` is refused (its times would be up to 8 minutes off), and a
  transit whose correction is missing is left out. The reference epoch is J2017.5 in
  the same system.

`on_error`
: `"raise"` (default), `"warn"` or `"skip"`: what to do with a file or zip member that
  cannot be read (truncated, corrupt, a service's error document), as in the photometry
  reader.

Each series is sorted by time. Its `meta` holds `source_id` (also as `id`), `ra0` and
`dec0` (the tangent point the abscissae are counted from),
`nu_eff_used_in_astrometry`, `agis_source_excess_noise`, `n_transits` (transits with a
selected CCD), `n_outliers` (CCDs the screen dropped), the `source` file and the options
used (`colour_prior` among them). A table without a `source_id` column must hold one source: rows with different
tangent points raise an error rather than being merged.

DataLink's default structure, one file per source in a zip, is read one member at a
time. A single multi-source VOTable (`DATAMODEL_GAIA`) is parsed whole, decoding only
the 13 of its 37 columns the reader uses: about 15 kB of memory per transit (some 6 GB
for 5000 sources), so prefer the per-source files for large requests.

Other along-scan data, such as Hipparcos intermediate data or your own simulations,
go through {meth}`AlongScanSeries.from_arrays <cuperiod.AlongScanSeries.from_arrays>`.
θ must satisfy `dw/dα* = sin θ` and `dw/dδ = cos θ`. If your data give the two
derivatives instead, θ = `atan2(dw/dα*, dw/dδ)`. A nuisance column is `dw/dp` for a
coefficient `p` that the fit reports under the column's name, so its name may not be
one of the fitted parameters' (`ra_offset`, `dec_offset`, `parallax`, `pmra`, `pmdec`,
`A`, `B`, `F`, `G`). `nuisance_prior={"name": sigma}` holds a coefficient to a Gaussian
prior about 0, as the Gaia reader does for the colour term; each prior is one
pseudo-observation in every fit, counted in a fit's `chi2` and `dof` (`n_prior`).

## The periodogram

At each trial frequency ν the single-star model is fitted together with a circular
photocentre orbit, whose four constants enter linearly:

```{math}
w_{\rm orb} = \cos\phi\,(A\cos\theta + B\sin\theta)
            + \sin\phi\,(F\cos\theta + G\sin\theta),
\qquad \phi = 2\pi\nu t .
```

The statistic is the drop in χ² the orbit buys. Only a 4 × 4 system depends on ν, and
its coefficients are weighted trigonometric sums. On a uniform grid they are NUFFTs,
the same engine GLS uses: finufft on the CPU and cufinufft on the GPU. A DR4 source
(460–820 CCD measurements, 17,000–19,000 trial frequencies) takes about 40 ms on a
desktop CPU. `backend="numpy"` evaluates the sums directly, on any grid, in about
0.3 s. Where the 4 × 4 system is nearly singular — below about half a cycle over the
baseline, and at one to four frequencies next to one cycle per year — the drop is
evaluated instead by orthogonalising the orbit columns against the single-star design.

The direct evaluation matches full least-squares fits to 10⁻¹² of the largest Δχ² on
the grid, and to 2 × 10⁻¹¹ of the value at any frequency where it exceeds a thousandth
of the largest (measured on simulated and DR4 pre-release data, from 10⁻⁴ to 2000
cycles over the baseline). The NUFFTs, at their default tolerance, match it to about
5 × 10⁻⁹ of the largest and 2 × 10⁻⁸ of the local value. An explicit CPU backend never
imports cupy or looks for a GPU.

`normalization` chooses what is reported as `power`:

* `"standard"` (default): the fraction of the single-star χ² the orbit removes, in
  [0, 1]. It does not depend on the error scale.
* `"chi2"`: Δχ² itself. With correct errors it is roughly χ² with 4 degrees of freedom
  at a single frequency when there is no orbit.
* `"f"`: the F statistic, (Δχ²/4) / (χ²/(N − p − 4)), with χ² what is left with the
  orbit, p the single-star parameters and N the measurements plus one per prior
  (`nuisance_prior`).

Δχ² is always in `pg.extras["delta_chi2"]`. The default grid runs from one cycle per
baseline to 1 c/d, with ten samples per resolution element. A lower
`minimum_frequency`, down to 0, is evaluated to the same precision.

## On real DR4 data

ESA's June 2026 pre-release of DR4 epoch astrometry covers 12 sources. With the
default options, cuPeriod's reader and single-star fit reproduce the published DR4
parallaxes and proper motions of all nine single stars to within 0.014σ, and their
pseudocolours (`meta["nu_eff_used_in_astrometry"] + fit.parameters["colour"]`) to
within 0.002 μm⁻¹. With AGIS's weights as well (`source_excess_noise=True`), every one
matches DR4 to within 0.005σ, and its pseudocolour to 4 × 10⁻⁶ μm⁻¹. The colour prior
matters: with `colour_prior=None` the faint stars differ by up to 0.16σ.

For the three binaries, DR4 publishes the astrometry of its orbital solution, which a
single-star fit is not expected to match:

| Source | DR4 orbit | Strongest peak | Circular fit at the peak |
|---|---|---|---|
| 3937211745905473024 | P = 83.92 d, e = 0.34, a₀ = 1.85 mas, i = 4.6° | 84.0 d, power 0.89 | a₀ = 1.79 ± 0.01 mas, i = 25° |
| 1457486023639239296 | P = 581 d, e = 0.45, a₀ = 0.264 mas, i = 121.4° | 564 d, power 0.59 | a₀ = 0.245 ± 0.006 mas, i = 121.7° |
| 4318465066420528000 (Gaia BH3) | P = 4143 d, e = 0.73, a₀ = 26.9 mas | 1692 d (0.9 of the 1861-d baseline), power 0.95 | not meaningful: the orbit is longer than the data |

The nine single stars peak at power 0.02–0.04.

## Fitting the orbit

{func}`~cuperiod.fit_astrometry` solves the same model at one frequency (or, without a
frequency, the single star alone). It returns an {class}`~cuperiod.AstrometricFit`
with:
- the parameters and their covariance;
- the photocentre semi-major axis `a0` with its error, and the inclination, from the
  orbit constants (Binnendijk's relations, independent of the phase origin);
- `significance = a0 / σ(a0)`, the measure Gaia's non-single-star catalogue also uses;
- `unit_weight_error`.

The solution comes from a singular-value decomposition of the column-scaled design, so
the covariance stays correct even at trial periods of a thousand baselines and more,
where the orbit constants grow huge.

The orbit model is circular. Eccentric orbits are still found, because their
fundamental dominates, but their fitted elements are approximate. Nearly face-on orbits
are the most affected: in the table above the 4.6° orbit comes out at 25°.

## Limits

* Periods longer than the baseline are not resolved. Such an orbit gives a broad
  plateau of high power near one cycle per baseline, which can peak just inside the
  longest period searched, as for Gaia BH3: its peak sits at 1692 d on the default
  grid, and moves (to 1643 d, 1747 d, …) when `minimum_frequency` changes. A peak
  period within the plateau means nothing. Searching lower frequencies does not
  resolve it: as ν approaches 0 the circular orbit acts as acceleration and jerk terms,
  and Δχ² levels off at the drop those buy (it is 0 at ν = 0 exactly). For BH3 the
  power falls to 0.84 at 8000 d.
* An orbit with a period near one year competes with the parallax and loses power.
* There is no false-alarm probability yet. Use the `"f"` or `"chi2"` normalization, or
  compare with stars of known single-star nature as above.
* It runs one source at a time. For a whole download, loop:

```python
rows = []
for series in cup.iter_gaia_epoch_astrometry("datalink.zip"):
    pg = cup.astrometric_periodogram(series)
    best = pg.best_periods(1)[0]
    rows.append((series.meta["source_id"], best.period, best.power))
```
