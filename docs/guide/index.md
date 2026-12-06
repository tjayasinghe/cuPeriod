# User Guide

The guide builds on the {doc}`../quickstart` and covers cuPeriod in depth — what it
accepts, how to choose a method, how to read and tune results, and how to scale up. Each
page stands on its own; read top to bottom for a complete tour.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} {doc}`light-curves`
Every accepted input — arrays, dicts, DataFrames, astropy/pyarrow tables, and files —
plus column auto-detection and the magnitude/flux domain.
:::

:::{grid-item-card} {doc}`methods`
A decision guide to the eight methods: what each is for, its objective sense, and its
key knobs.
:::

:::{grid-item-card} {doc}`results`
`Periodogram`, `Peak`, and `MultiResult`: peak finding, alias-aware selection,
per-method extras, and serialization.
:::

:::{grid-item-card} {doc}`backends`
`auto` / `cpu` / `gpu` and the concrete backends — what each method runs on and what's
fast where.
:::

:::{grid-item-card} {doc}`tuning`
Per-method settings models, environment-variable overrides, and custom frequency/period
grids.
:::

:::{grid-item-card} {doc}`prewhitening`
Automated, uncertainty-aware frequency extraction for δ Scuti, γ Dor, and SPB
pulsators — with combination frequencies and g-mode period spacings.
:::

:::{grid-item-card} {doc}`interactive-prewhitening`
Period04-style pre-whitening by hand, in the GUI or with `PreWhitenSession`: steps,
ties, fixes, outliers, nightly zero points, undo, projects and reproducing scripts.
:::

:::{grid-item-card} {doc}`period-change`
Detect and measure period derivatives: the joint (P, dP/dt) search, automated O−C
tracking, dynamic maps, and the random-wander test.
:::

:::{grid-item-card} {doc}`multiband`
Jointly model several filters of the same star: three GLS models, pooled fold statistics,
bootstrap false-alarm probabilities, and alias checks.
:::

:::{grid-item-card} {doc}`gaia`
Read Gaia DR4 (and DR3) epoch photometry straight from the archive's files, search it
over a range that suits Gaia's sampling, and name the scanning law's aliases.
:::

:::{grid-item-card} {doc}`astrometry`
Search Gaia DR4 epoch astrometry for orbiting photocentres: the along-scan periodogram
(CPU or GPU) and the orbit fit, validated on ESA's DR4 pre-release sample.
:::

:::{grid-item-card} {doc}`interop`
Run a search straight over nested-pandas / lsdb survey catalogs — row-wise, or
partition-wise with one GPU engine per partition.
:::

:::{grid-item-card} {doc}`batch`
Scale to millions of light curves over CPU pools or the GPU, with resumable Parquet
output.
:::

:::{grid-item-card} {doc}`cli`
The `cuperiod` command line: `run`, `batch`, `pdot`, `prewhiten`, `batch-prewhiten`,
`methods`, `doctor`, and more.
:::

:::{grid-item-card} {doc}`gui`
The `cuperiod-gui` desktop explorer: run any method, fold the light curve live as you
move across peaks, and pre-whiten interactively — keyboard-operable throughout.
:::

::::

## Mental model

A run is always the same three steps, whether you call the function or the CLI:

1. **Input** → a {class}`~cuperiod.LightCurve` (or {class}`~cuperiod.MultiBandLightCurve`).
   cuPeriod coerces tuples, tables, and files for you ({doc}`light-curves`).
2. **Method + grid** → the trial frequencies/periods to evaluate. Each method builds a
   sensible default grid; you can override it ({doc}`tuning`).
3. **Backend** → where the math runs (`auto` picks the GPU when present). The result is
   a {class}`~cuperiod.Periodogram` you query for the best periods ({doc}`results`).

The single entry point {func}`cuperiod.periodogram` ties these together; its batch
sibling {func}`cuperiod.batch_periodograms` does the same for many light curves at once.

A multiperiodic pulsator needs more than the best period, so {func}`cuperiod.prewhiten`
runs that same three-step machinery in a loop — extract, fit, subtract, repeat — with
principled stopping criteria and propagated uncertainties ({doc}`prewhitening`). When a
light curve needs a hand on the wheel, the same loop runs one action at a time in a
{class}`~cuperiod.PreWhitenSession` — undoable, saved as a project, and exportable as a
script ({doc}`interactive-prewhitening`).
