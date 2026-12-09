# Changelog

## 0.3.13

### Added

- `run_target.py --extra-data FILE ...` and an `extra_data` column for batch tables: further
  lightcurve files, e.g. published lightcurves that are neither in the MPC nor in DAMIT. Plain
  CSV with `epoch`, `band` (one label per lightcurve), `mag`, `rmsmag`, `stn` and optionally
  `calib = relative`, `phot_band`, `exptime`; the files are checked before the run.
- Input-data guide: "Lightcurves from the literature".

## 0.3.12

### Fixed

- `summary.json` could contain `NaN`, which is not valid JSON (browsers, `jq` and strict
  parsers reject the file). All JSON outputs now go through `lcinv.jsonio.dump`, which writes
  non-finite numbers as `null`.
- Second-period check with few points: the combination-frequency model could have more
  parameters than data points (41 points in 2015 BM510), giving `rms_2d = NaN`. The combination
  order is now lowered to leave degrees of freedom, the cross test is skipped when even the lowest
  order does not fit (the message says that tumbling is then not excluded), and the check returns
  `not_tested` when the points do not support a second period at all.

### Added

- A period-search warning when there are fewer than three points per parameter of the Fourier
  fit: the period and amplitude may then be spurious.

## 0.3.11

### Fixed

- `epoch(s) outside the Horizons tables` after sampling, when the data come from several
  stations: the model curves for the figures used the first station's Horizons table for every
  night. `lcinv.setup_data.plot_geometry` now uses the table of the station that observed the
  night (or any table that covers the epochs), and interpolates the data's own geometry where
  none does.

## 0.3.10

### Added

- `--tumbling-pmin`: shortest second period tested. The default is now min(1 h, P1 / 2)
  instead of a fixed 1 h, so fast rotators (P1 of minutes) are covered.

### Fixed

- The second-period check could report twice the true P2 (a subharmonic fits as well when P2 has
  several harmonics); it now prefers the highest frequency that fits as well.
- Very wide second-period ranges, searched on a coarser grid, are now reported as such.

## 0.3.9

### Added

- Second-period / tumbling diagnostic (`lcinv.tumbling`), run after the period search of
  `run_inversion.py`: the residuals at P1 are searched for a second period, and fits with P2
  added independently (binary-like) and with the combination frequencies j f1 +- k f2
  (tumbler-like) are compared with a rescaled BIC that accounts for the frequency search. Verdict
  `none`, `second_period` or `tumbling` in the log, `summary["tumbling"]`, the batch summary and
  `fig_second_period.png`. `--tumbling-check {densest,all,off}` (default: the apparition with
  the most points) and `--tumbling-pmax`. Checked on simulated lightcurves of a free-rotating
  triaxial ellipsoid (principal-axis: none; short-axis-mode tumbling: tumbling).
- `run_target.py` warns when the cached JPL SBDB (LCDB) or SsODNet spin records mention
  tumbling (`lcinv.physpriors.literature_tumbling`, best effort).

## 0.3.8

### Fixed

- `epoch outside the Horizons tables` after a long run: a cached heliocentric table was reused
  when it covered the emission times but not the reception times of new observations. The cache
  is now checked at both, and a cache that misses epochs is extended with queries for the missing
  windows only (instead of being queried again in full).
- Horizons `Unknown target (2015BM510)`: provisional designations written without the space
  (`2015BM510`, `2015_BM510`, `2040P-L`) are now unpacked to `2015 BM510` for Horizons, SsODNet,
  Fink and DAMIT.

### Changed

- Horizons query windows longer than 180 days are split (Horizons limits table length).
- Tables that do not cover all epochs raise `lcinv.ephem.HorizonsCoverageError`, which names the
  missing epochs; a station whose ephemeris does not cover its epochs (e.g. a spacecraft whose
  ephemeris ends) falls back to the geocentre, without mixing observers in one cache file.

## 0.3.7

### Added

- Principal-axis check of the global layer: for `--n-inertia` posterior shapes (default 100) the
  convex polyhedron's inertia tensor is computed for uniform density, and the run reports the
  angle between the spin axis and the maximum-inertia axis, which principal axis the spin is
  closest to, and the moment ratios, with a warning when most shapes do not spin about their
  maximum-inertia axis (`summary["inertia"]`; batch columns `inertia_angle_deg`,
  `frac_spin_max_inertia`, `inertia_warning`). `lcinv.minkowski.mass_properties`,
  `principal_axis_check`, `inertia_summary`.
- Cohesion limit and report with the fitted diameter in absolute mode (`--cohesion-size
  {auto,fitted,given}`, default auto = fitted with `--absolute`): the limit uses the posterior mean
  of ln D given the current shape at every evaluation (global and hybrid layers), the report one
  posterior draw of D_vol per shape. `--diameter-km` is no longer needed in absolute mode;
  `batch_shapes.py` / `run_target.py` pass `--cohesion-max` without a size estimate in absolute mode.

## 0.3.6

### Added

- Fast period search: `--period-method grouped` (default) eliminates the per-group offsets of
  the multiband Fourier fit exactly (group-centred columns) and evaluates trial periods in
  batches (`lcinv.period.GroupedFourier`, `lcinv.period.chi2_scan`). Same chi2 as before to
  1e-14; about 140 times faster with 25,000 points in 450 groups (5 ms instead of 0.7 s per
  trial period on 2 CPU cores). The amplitude bootstrap uses it too.
- `--period-method full` keeps the original fit of every offset at every trial period.
- `--period-device {cpu,gpu}` (default `cpu`): NumPy on the CPU or JAX on the GPU in double
  precision. With `gpu` the main process sees the GPU even with `--device cpu`. Both options in
  `run_inversion.py` and `run_target.py`; `periodogram`, `refine_period`, `refine_period_auto`
  and `amplitude` take `method=` and `device=`.

### Documentation

- Period search: speed, methods and devices; performance page and single-target guide.

## 0.3.5

### Added

- Progress output for `run_target.py` and `batch_shapes.py`: step *i* of *n* with its elapsed
  time, and what the step is doing. That covers the Horizons station *i* of *n*, the period search, model compilation,
  nested sampling (calls, dlogz and an indicative bar), spin state *i* of *n* of the hybrid layer,
  and target *i* of *n* in a batch. On a terminal the line is redrawn in place; in log files a line is printed per stage
  and at most every `--progress-interval` seconds. `--quiet` turns it off.
- `lcinv.progress`: the markers the scripts emit (only when started by the batch runner, so
  direct runs print as before) and the log monitor.

### Changed

- A pipeline step interrupted with Ctrl-C is now stopped too, instead of running on in the
  background.

## 0.3.4

### Fixed

- Runs on all MPC photometry failed when an observatory code was unknown to JPL Horizons
  ("No site matches", e.g. roving observers 247/270 in the data of (45) Eugenia). Such stations
  now fall back to their spacecraft for space-based codes (`lcinv.ephem.SPACE_OBSERVERS`: HST,
  Spitzer, Gaia, WISE/NEOWISE, Kepler, TESS) and to the geocentre otherwise (parallax < 4e-5 au).
  The fallback is printed and cached under the station code (`lcinv.ephem.get_topo_station`).

## 0.3.3

### Added

- `--linear-solver {grouped,dense}` in `run_inversion.py`, `run_hybrid.py` and `run_target.py`
  (`linear_solver=` in `ConvexInversion` and `LocalModel`). `dense` marginalises the offsets,
  colours, size and albedo with the full normal equations, as in 0.3.1 (`lcinv.absphot.gls`,
  `lcinv.absphot.offsets_and_slope_dense`); `grouped` (default) is the per-group elimination of
  0.3.2. The choice is stored with the run and used by `lcinv.rebuild`.
- Third methods note, *Absolute photometry in lcinv: self-consistent diameters and fast
  marginalisation of survey calibration offsets* (`paper_absolute/`, `docs/papers/absolute_methods.pdf`):
  the absolute model, the derivation of the grouped elimination, its numerical properties and
  benchmarks.
- `tools/bench_linear_solver.py`: timings and agreement of the two solvers, and the accuracy of
  the relative-mode phase slope.

### Changed

- Relative mode: the phase slope of `offsets_and_slope` is computed from sums centred per group
  (two passes) instead of the one-pass difference of large sums, which loses digits when the phase
  angle hardly changes within the lightcurves. Same result in double precision; robust in single
  precision.

### Documentation

- Guide: how the linear parameters are marginalised (absolute photometry) and the linear solver
  (performance); the methods-papers page lists the third note.
- At a fixed shape the two solvers agree to rounding. A complete global-layer likelihood call can
  differ more, because the inner shape optimisation amplifies rounding differences when it has not
  converged; the note and the performance page explain this and recommend `--n-inner`.

## 0.3.2

### Changed

- The group offsets are eliminated analytically in both modes: per-group sums replace the dense
  normal equations (`lcinv.absphot.LinearBlock`, `lcinv.absphot.offsets_and_slope`). Results are
  unchanged up to rounding. With hundreds of station/band groups (all MPC photometry of a numbered
  asteroid), a likelihood evaluation is about 10 times faster (4,800 points, 450 groups: 11 s to
  1.1 s absolute, 12 s to 1.2 s relative).
- `tests/test_cl.py`: the comparison with the stored ln L allows 1e-4 (rounding differs between
  JAX versions and processors).

### Documentation

- `run_target.py` is the standard way of working: the quickstart, the user guide's typical
  session, the home page and the README start from it, and the step-by-step scripts are shown as
  what runs underneath.
- MPC ADES is presented as the standard input (downloaded by designation); plain lightcurve files
  and converted DAMIT tables are the optional formats.
- GitHub links point to `eggls6/lcinv`.

### Fixed

- ADES files whose `obsTime` mixes formats (with and without fractional seconds, as in the MPC
  archive) failed to load (`lcinv.ades.parse_obstime`).
- `run_target.py`: `--data-dir` and `--outroot` are made absolute, so the caches do not depend on
  the folder it is started from. No more pandas DtypeWarning when reading MPC files.

## 0.3.1

### Added

- **`run_target.py`**: the whole pipeline for one asteroid by designation. It downloads all MPC
  ADES observations and the DAMIT lightcurves and models (de-duplicated). The period window
  is centred on a literature period (DAMIT, then SsODNet, then SBDB/LCDB), or the full search is
  used. Absolute photometry is on by default, and DAMIT models are compared at the end.
- `batch_shapes.py`: `--damit`, `--absolute` (OBJ files scaled to the fitted diameter, results
  in `batch_summary.csv`), `--blind-search` (rows without `period_h`).
- `export_obj.py --size-from-run`: scale to the fitted diameter of an absolute run.
- `lcinv.physpriors.literature_period`: rotation period from DAMIT, SsODNet or the SBDB.
- Guide page "One asteroid from all available data"; CLI reference for `run_target.py`.

### Fixed

- `export_obj.py` and `make_uncertainty_viewer.py` failed on `--absolute` runs: they now ignore
  the latent G1, G2 appended to the shape coefficients.

## 0.3.0

### Added

- **Absolute photometry, size and albedo** (`--absolute` in `run_inversion.py` and
  `run_hybrid.py`; `lcinv.photometry`, `lcinv.absphot`, `lcinv.physpriors`). The free group offsets
  and the linear phase slope are replaced by `H_V + C_b + delta_g - 2.5 log10 Phi(alpha; G1, G2)`.
  This uses the IAU H, G1, G2 phase function with the Oszkiewicz et al. (2026) domain, band colours,
  per-station calibration offsets and `H_V = 5 log10(1329 km / D) - 2.5 log10 p_V`. The shape term is
  divided by the brightness of the unit sphere under the same scattering law and discretisation, so
  a sphere has no shape term at any phase angle and the scattering law's phase darkening is not
  counted twice. (ln D, ln p_V, colours, offsets) are marginalised analytically. G1 and G2 are
  Laplace-marginalised with the convex shape (global layer) or sampled with NUTS (hybrid layer).
  D_eff (mean projected area) and D_vol (volume-equivalent) are both reported. Results go to
  `summary["absolute"]`, and the resolved priors to `summary["absolute_priors"]` and the run
  arguments.
- Size priors from the SsODNet dataCloud: direct volume-equivalent, then direct area-equivalent,
  then thermal-infrared diameters, with method-dependent error floors, outlier rejection and a
  floor for correlated estimates (`--size-prior auto|ir|direct|none|D,SD[,eff|vol]`). Albedo and
  (G1, G2) priors come from the taxonomic complex (Mahlke et al. 2021) via the ssoCard or
  `--taxonomy`. Quality-gated (G1, G2) and g - r priors come from Fink SSOFT (SOCCA or sHG1G2;
  the period is never used), with an optional Fink pole prior. Answers are cached, and
  `--offline` is available.
- **DAMIT client** (`lcinv.damit`, `damit_fetch.py`): all lightcurves, models (fields, spin,
  shape) and references of an asteroid. Lightcurves are converted to the lcinv format with their
  own geometry (no Horizons query) and de-duplicated against an ADES file. `compare_damit.py`
  compares lcinv results with the DAMIT models (pole and mirror distance, period, diameter, rms of
  the DAMIT shape on the data).
- Several lightcurve files per run (`run_inversion.py A.csv B.csv ...`), merged by
  `lcinv.setup_data.merge`. Lightcurve tables that carry geometry columns are prepared without an
  ephemeris query.
- `ConvexInversion.offset_terms` and `LocalModel.offset_terms`, used by all figures;
  `lcinv.minkowski.volume` and `surface_area`.

### Changed

- `plots.lightcurves` takes per-point offsets (the old `(beta, X)` call still works) and draws
  at most 40 nights, as does the hybrid lightcurve figure.
- `make_folded_plots.py` rebuilds global runs with `lcinv.rebuild.global_run`.
- NEOWISE (C51) photometry is excluded automatically in absolute mode.

## 0.2.0

### Added

- `--search-window W` in `run_inversion.py`: search the period only within
  `--period x (1 +- W)`. Needed for data spanning several apparitions, whose full grid would
  have millions of trial periods.
- Automatic zooming of the fine period scan (`lcinv.period.refine_grid`,
  `refine_period_auto`): the scan resolution follows the number of rotations in the data.
  Results for data of a few nights are unchanged.
- Search-range warnings (`lcinv.period.range_warnings`): the period search warns when the
  periodogram has a deeper minimum below `--pmin` or the Fourier fit at the adopted period is
  poor (chi2/nu > 3). Printed as `WARNING (period search): ...` and stored in `summary.json`
  under `period_search.warnings`.
- Documentation site (MkDocs Material) in `docs/`, with tested examples, the command-line and
  Python API reference and the validation results; published by `.github/workflows/docs.yml`.
- `pyproject.toml` (`pip install -e .`), pytest support (`python -m pytest tests`), a test of
  the period search (`tests/test_period.py`) and a CI workflow running the tests.

### Fixed

- `--resume` failed on a run that had ended normally or at `--maxcall` ("The remaining live
  points have already been added to the list of samples!"). `finalize_from_checkpoint` now
  removes the final live points from such a checkpoint before continuing.
- `run_binary.py --help` printed an empty description.
- `make_hybrid_report.py` defaulted to the K03Q21N data when a folder had no
  `summary_hybrid.json`; it now requires `--lc` and `--designation` in that case.

### Changed

- Docstrings of the whole package in NumPy style, matching the documentation; help texts for
  every command-line option; all scripts print their full description with `--help`.
- `README.md` shortened; the former README sections and `HYBRID.md` are now in the
  documentation site.
- Unused imports and dead code removed.

## 0.1.2

- `--sample rslice` (random slice sampling) became the default proposal of the global layer.

## 0.1.1

- JAX GPU memory preallocation is off by default; `--device`, `--gpu-mem-fraction`,
  `--gpu-preallocate`, `--worker-device` and `--worker-threads` added.
