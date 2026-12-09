# One asteroid from all available data

`run_target.py` is the standard way to use lcinv. It runs the whole pipeline for a single
asteroid given only its designation: it collects the data itself and then runs the same steps as
[batch mode](batch.md) for that one target. The other pages of this guide describe those steps one
by one.

```bash
python run_target.py 45                              # (45) Eugenia
python run_target.py "2003 QN21" --hybrid
python run_target.py 3200 --stations X05,T08 --period-source search
```

## What it does

1. **Survey photometry.** All observations of the object from the MPC Observations API (ADES),
   cached in `data/mpc/`. `--stations` limits them to selected observatories, e.g. `X05` for
   Rubin only. NEOWISE (C51) is always dropped in absolute mode.
2. **Published lightcurves.** Everything DAMIT has for the object, cached in `data/damit/`:
   dense and sparse lightcurves, de-duplicated against the MPC data, plus the DAMIT models (see
   [DAMIT lightcurves and models](damit.md)). `--no-damit` switches this off. Lightcurves
   that are in neither (papers, PDS, ALCDEF) can be added with `--extra-data FILE ...`
   ([Lightcurves from the literature](input-data.md#lightcurves-from-the-literature)).
3. **Period.** The rotation period that centres the search is taken from, in this order, the DAMIT
   models, the SsODNet spin solutions, or the JPL SBDB (LCDB). It is searched within
   ±`--window` (5 %). Without a literature period, or with `--period-source search`, the full
   period search of `run_inversion.py` (`--pmin` to `--pmax`) is used. `--period-h` sets the
   centre directly. With all MPC photometry the search can take a while: `--period-device gpu`
   runs it on the GPU, and a DAMIT or SsODNet period allows a much narrower window such as
   `--window 0.002` ([Period search speed](period-search.md#speed-cpu-and-gpu)).
4. **Absolute photometry** (on by default; `--relative` switches it off): H, G1, G2, the diameter
   and the albedo, with size priors from SsODNet (direct, else thermal-infrared diameters) and
   taxonomy and Fink priors (see [Absolute photometry, size and albedo](absolute.md)).
5. **Models and products.** The global convex inversion, optionally the contact-binary
   (`--binary`) and hybrid (`--hybrid`) models and the complexity scan (`--complexity`), then
   convergence reports, OBJ files scaled to the fitted diameter, 3D viewers, the model comparison
   and the comparison with the DAMIT models (`compare_damit.py --residuals`).

!!! note "Literature periods and the LCDB"
    LCDB periods (via the SBDB) are occasionally half or double the true period. If the fit looks
    poor, or the period sits at the edge of the window, rerun with `--period-source search` (full
    search) or a wider `--window`. DAMIT and SsODNet periods are sidereal and precise. Using
    them to centre the search does not fix the period, which is still fitted within the window.

## Output

```
results/targets/<name>/
    target.json            data and period sources (MPC and DAMIT counts, periods found)
    global/                run_inversion.py results (summary.json with "absolute")
    hybrid/, binary/       if requested
    global/compare_damit.md   comparison with the DAMIT models
    convergence.txt, model_comparison.md, pipeline.log, status.json
results/targets/batch_summary.csv   one row per target run this way
```

The last lines printed are the key results: period, pole, convergence verdict, H, diameters,
albedo, G1 and G2, the size prior used, and the distance to the nearest DAMIT pole.

Re-running continues where it stopped. `--force` reruns everything, and `--refresh-data`
downloads the data again, e.g. after a new Rubin data release. `--dry-run` collects the data and
prints the commands without running them.

## Progress

While a step runs, a status line shows the step number, the elapsed time and what the step is
doing:

```
[45] step 1/9 global  0:03:12  geometry  [####------] 87/212  (JPL Horizons, station 691)
[45] step 1/9 global  0:41:05  nested sampling  ~[######----] 182,340 calls, dlogz 4.1 -> 0.5  (8 worker(s), stops at dlogz 0.5)
[45] step 5/9 hybrid  1:02:44  spin states  [#####-----] 1/2  (spin state 2: NUTS, 2 chain(s) x 400 + 400 iterations)
```

The bar of nested sampling is an indication only. It shows how far \(\Delta\ln Z\) (dlogz) has come
down from its largest value towards the stopping value, which it approaches roughly
exponentially, so it is not a time estimate. On a terminal the line is redrawn in place. In a
log file, under `nohup` or with several targets in parallel (`batch_shapes.py --jobs`), a line is
printed when the stage changes and at most every `--progress-interval` seconds (default 300)
within a stage.

`--quiet` turns the progress output off; the outcome of each target and the summary are still
printed. The complete output of every step is in `pipeline.log` in either case.

## Passing options through

`--common-args` goes to both `run_inversion.py` and `run_hybrid.py`, while `--inversion-args` and
`--hybrid-args` go to one of them. Write values that start with `--` with an equals sign:

```bash
python run_target.py 45 --common-args="--size-prior ir --fit-cl" --inversion-args="--nlive 400"
```

## Batch mode

The same additions are available for tables of targets: `batch_shapes.py --damit --absolute`
adds DAMIT data and absolute photometry to every target. `--blind-search` lets rows without
`period_h` use the full period search instead of failing.

!!! warning "Many observations"
    Bright, long-known asteroids have tens of thousands of MPC observations, many with coarse
    photometry. The ADES reader drops tiny groups and inflates the errors of coarse and sparse
    photometry (see [Input data](input-data.md)), but runs on such data sets are slow. For a
    quick first look, restrict to the modern surveys, e.g.
    `--stations X05,T05,T08,I41,F51,F52,G96,258`, or drop noisy rows with
    `--common-args="--ades-max-rms 0.15"`.
