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
a folder, a table, or astroquery's dictionary. Its options:

`combine`
: `"ccd"` (default) keeps every CCD measurement, as AGIS fitted them.
  `"transit"` averages each transit's CCDs into one point, which is about ten times
  fewer. The orbit and the five astrometric parameters see the same information either
  way. But the colour factor varies from CCD to CCD, so averaging loses leverage on the
  colour term: parameters move by up to 1.3σ on DR4 data.

`ccds`
: `"agis"` (default): the AF CCDs AGIS used along scan. `"af"`: every AF CCD with a
  centroid. `"all"` also takes the SM CCD, whose errors the documentation calls
  significantly underestimated.

`source_excess_noise`
: Off by default. AGIS fitted a single star to every source, so for a binary the
  unmodelled orbit becomes "source excess noise": 1.2 mas for the 84-day binary below
  and 6.6 mas for Gaia BH3, against centroid errors near 0.1 mas. Added to the errors
  it would hide the orbit. Turn it on to reproduce AGIS's weights.

`colour`
: On by default: `colour_factor_al` enters as the nuisance term `"colour"`, whose
  coefficient corrects the effective wavenumber used in the astrometry.

`time`
: `"bjd_tdb"` (default), `"bjd_tcb"` or `"gaia"`. Times are barycentric: each CCD's
  `obs_time_tcb` plus the transit's `obs_time_bary_corr`. The reference epoch is
  J2017.5 in the same system.

Other along-scan data, such as Hipparcos intermediate data or your own simulations,
go through {meth}`AlongScanSeries.from_arrays <cuperiod.AlongScanSeries.from_arrays>`.
θ must satisfy `dw/dα* = sin θ` and `dw/dδ = cos θ`. If your data give the two
derivatives instead, θ = `atan2(dw/dα*, dw/dδ)`.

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
the same engine GLS uses: finufft on the CPU and cufinufft on the GPU. A source of a
few hundred measurements takes 40–300 ms on 18,000 trial frequencies on a desktop CPU.
`backend="numpy"` evaluates the sums directly, on any grid, and matches a full
least-squares fit at every frequency to 10⁻¹³.

`normalization` chooses what is reported as `power`:

* `"standard"` (default): the fraction of the single-star χ² the orbit removes, in
  [0, 1]. It does not depend on the error scale.
* `"chi2"`: Δχ² itself. With correct errors it is roughly χ² with 4 degrees of freedom
  at a single frequency when there is no orbit.
* `"f"`: the F statistic, (Δχ²/4) / (χ²/(N − p − 4)).

Δχ² is always in `pg.extras["delta_chi2"]`. The default grid runs from one cycle per
baseline to 1 c/d, with ten samples per resolution element.

## On real DR4 data

ESA's June 2026 pre-release of DR4 epoch astrometry covers 12 sources. cuPeriod's
reader and single-star fit reproduce the published DR4 parallaxes and proper motions
of all nine single stars to within 0.16σ, and to 0.00σ for the bright ones. The three
binaries:

| Source | DR4 orbit | Strongest peak | Circular fit at the peak |
|---|---|---|---|
| 3937211745905473024 | P = 83.92 d, e = 0.34, a₀ = 1.85 mas, i = 4.6° | 84.0 d, power 0.89 | a₀ = 1.79 ± 0.01 mas, i = 25° |
| 1457486023639239296 | P = 581 d, e = 0.45, a₀ = 0.264 mas, i = 121.4° | 564 d, power 0.59 | a₀ = 0.245 ± 0.006 mas, i = 121.7° |
| 4318465066420528000 (Gaia BH3) | P = 4143 d, e = 0.73, a₀ = 26.9 mas | the longest period searched, power 0.95 | (the orbit is longer than the data) |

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

The orbit model is circular. Eccentric orbits are still found, because their
fundamental dominates, but their fitted elements are approximate. Nearly face-on orbits
are the most affected: in the table above the 4.6° orbit comes out at 25°.

## Limits

* Periods longer than the baseline are not resolved. They show up as power rising
  towards the lowest frequency, as for Gaia BH3.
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
