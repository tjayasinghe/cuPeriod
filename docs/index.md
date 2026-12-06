---
sd_hide_title: true
---

# cuPeriod

:::{div} sd-text-center sd-fs-2 sd-font-weight-bold
cuPeriod
:::

:::{div} sd-text-center sd-fs-5 sd-text-secondary
Optimized, GPU-accelerated periodograms for astronomy
:::

<br>

**cuPeriod** computes period-search statistics for variable stars and transiting
systems — from a single light curve to millions. One Python API, one command-line
tool, and an optional desktop GUI cover eight methods, each with a fast CPU backend and
GPU-accelerated paths: the NVIDIA CUDA fast paths plus a portable PyTorch backend that
also reaches AMD, Intel, and Apple GPUs (and a CPU-only path). Seven of the methods search
several filters of one star jointly — including a native multi-band GLS with three models
and bootstrap false-alarm probabilities — and the LINCC adapters run the whole thing over
nested-pandas / lsdb survey catalogs. Add frictionless column handling, alias diagnostics,
raw-spectrum output, and an N-best-periods utility.

Every implementation is validated against an established reference on identical grids:
BLS matches astropy's `BoxLeastSquares` to floating-point round-off, GLS matches astropy's
`LombScargle` to its NUFFT tolerance (~1e-9), and the other methods are checked against
independent implementations (see {doc}`benchmarks`).

```python
import cuperiod as cup

pg = cup.periodogram((time, mag, mag_err), "GLS")
print(pg.best_period())          # the most significant period, in days
for peak in pg.best_periods(10):
    print(peak.period, peak.power)
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} 🚀 Get started in 5 minutes
The {doc}`quickstart` runs end-to-end on a synthetic light curve — no data needed —
then shows how to load your own.
:::

:::{grid-item-card} 📖 Learn the package
The {doc}`User Guide <guide/index>` walks through inputs, methods, results, backends,
tuning, multi-band, LINCC catalogs, batch, and the CLI.
:::

:::{grid-item-card} ⚡ Scale to millions
{doc}`Batch processing <guide/batch>` over CPU pools or the GPU, written to Parquet,
resumable across runs.
:::

:::{grid-item-card} 🎵 Analyse a pulsator
{doc}`Automated pre-whitening <guide/prewhitening>` extracts a δ Scuti or γ Dor
frequency solution with uncertainties, combination frequencies, and period spacings —
or {doc}`take the wheel <guide/interactive-prewhitening>` Period04-style, with undo,
projects and reproducing scripts.
:::

:::{grid-item-card} ⏱️ Measure period changes
{doc}`Period-change tools <guide/period-change>` search jointly over (P, dP/dt),
automate the O−C diagram, fit light-time orbits to cyclic O−C, and test drift
against random wander.
:::

:::{grid-item-card} 🔬 Trust the numbers
The {doc}`benchmarks` page shows parity, period recovery, and speedups on real
survey data.
:::

:::{grid-item-card} 🖥️ Explore interactively
The {doc}`desktop GUI <guide/gui>` runs any method, folds the light curve live as
you move across peaks, and pre-whitens interactively — keyboard-operable, with a menu
bar for everything and shortcuts for the common actions. `pip install "cuperiod[gui]"`,
then `cuperiod-gui`.
:::

::::

## Which method should I use?

| Method | What it's for | GPU | Multi-band |
| --- | --- | :---: | :---: |
| **GLS** | general variability (generalized Lomb–Scargle) | ✅ | ✅ |
| **BLS** | eclipses / box-like transits | ✅ | ✅ |
| **MHAOV** | sharply non-sinusoidal signals (multiharmonic AOV) | ✅ | ✅ |
| **TLS** | limb-darkened transit matched filter | ✅ | — |
| **PDM** | non-sinusoidal folds (Stellingwerf) | ✅ | ✅ |
| **CE** | sparse survey data (conditional entropy) | ✅ | ✅ |
| **String-Length** | eclipsing / eccentric shapes | ✅ | ✅ |
| **SuperSmoother** | any repeating shape, non-parametric (Friedman) | ✅ | ✅ |

All eight share one API, one CLI, and the full single/batch machinery. See
{doc}`guide/methods` for a decision guide and {doc}`guide/multiband` for the joint models.

Multiperiodic pulsators need more than a single best period. {func}`cuperiod.prewhiten`
extracts the whole frequency solution — iterative sinusoid fitting with principled
stopping criteria, propagated uncertainties, combination-frequency identification, and
g-mode period-spacing tools — over the same inputs and backends. See
{doc}`guide/prewhitening`, and {doc}`guide/interactive-prewhitening` for steering the
extraction by hand with {class}`cuperiod.PreWhitenSession` or the GUI.

And a periodogram assumes the period is *constant*. When it is not — mass-transfer
binaries, decaying hot-Jupiter orbits, evolving pulsators, wandering Miras —
{func}`cuperiod.pdot_search` turns GLS, MHAOV, PDM, CE, String-Length, or SuperSmoother
into a joint (P, dP/dt)
search by time-warping, {func}`cuperiod.phase_track` measures the derivative with an
automated O−C analysis, and {func}`cuperiod.ltte_search` fits the light-travel-time
orbit of a third body when the O−C turns out to be cyclic rather than secular. See
{doc}`guide/period-change`.

## Install

```bash
pip install cuperiod            # CPU (numpy, scipy, astropy, finufft)
pip install "cuperiod[gpu]"     # + CUDA 12 GPU backends (cupy, cufinufft)
pip install "cuperiod[torch]"   # + portable PyTorch backend (AMD/Intel/Apple GPUs + CPU)
pip install "cuperiod[fast]"    # + numba multicore CPU kernels (every method but GLS)
pip install "cuperiod[gui]"     # + interactive desktop GUI (cuperiod-gui)
pip install "cuperiod[plot]"    # + matplotlib figures for the period-change tools
```

See {doc}`installation` for the full matrix and GPU requirements.

:::{toctree}
:hidden:
:caption: Getting started

installation
quickstart
:::

:::{toctree}
:hidden:
:caption: User guide

guide/index
guide/light-curves
guide/methods
guide/results
guide/backends
guide/tuning
guide/prewhitening
guide/interactive-prewhitening
guide/period-change
guide/multiband
guide/gaia
guide/astrometry
guide/interop
guide/batch
guide/cli
guide/gui
:::

:::{toctree}
:hidden:
:caption: Reference

benchmarks
api/index
:::

:::{toctree}
:hidden:
:caption: Project

GitHub <https://github.com/tjayasinghe/cuPeriod>
:::
