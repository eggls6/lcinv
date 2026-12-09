# `run_target`

*Shape model of one asteroid by designation, from all available data.*

```text
python run_target.py [-h] [--outroot OUTROOT] [--data-dir DATA_DIR]
                     [--no-damit] [--stations STATIONS] [--refresh-data]
                     [--ades-version {2017,2022}]
                     [--extra-data FILE [FILE ...]] [--period-h PERIOD_H]
                     [--period-source {auto,damit,ssodnet,sbdb,search}]
                     [--window WINDOW] [--relative] [--hybrid] [--binary]
                     [--complexity] [--npool NPOOL] [--device {cpu,gpu}]
                     [--period-method {grouped,full}]
                     [--period-device {cpu,gpu}]
                     [--linear-solver {grouped,dense}]
                     [--common-args COMMON_ARGS]
                     [--inversion-args INVERSION_ARGS]
                     [--hybrid-args HYBRID_ARGS] [--timeout-h TIMEOUT_H]
                     [--force] [--dry-run] [--quiet] [--progress-interval S]
                     target
```

```text
Shape model of one asteroid by designation, from all available data.

  python run_target.py 45
  python run_target.py "2003 QN21" --hybrid
  python run_target.py 3200 --stations X05,T08 --period-source search

Collects the data itself and runs the batch pipeline (batch_shapes.py) for this one target:

  1. MPC ADES observations, all stations, from the MPC Observations API -> <data-dir>/mpc/
  2. DAMIT lightcurves and models (if DAMIT has the asteroid), de-duplicated against the ADES data
     -> <data-dir>/damit/
  3. rotation period to centre the search: DAMIT models, else SsODNet spin solutions, else JPL SBDB
     (LCDB); the period is searched within +-window around it. Without any, or with
     --period-source search, the full period search of run_inversion.py (--pmin to --pmax) is used
  4. absolute photometry (default): H, G1, G2, diameter and albedo, with size priors from SsODNet
     (direct, else thermal-infrared diameters) and taxonomy/Fink priors; --relative to switch off
  5. global convex inversion, optionally contact-binary and hybrid models, convergence reports,
     OBJ files (scaled to the fitted diameter), 3D viewers, model comparison, and the comparison
     with the DAMIT models

Results: <outroot>/<name>/ (global/, hybrid/, ...), <outroot>/<name>/target.json (data and period
sources) and <outroot>/batch_summary.csv (one row per target run this way).

Re-running continues where it stopped (finished stages are skipped); --force reruns everything,
--refresh-data downloads the data again (e.g. after a new Rubin data release).
```

## Positional arguments

| Option | Default | Description |
|---|---|---|
| `target` | – | asteroid number, name or designation, e.g. 45, Eugenia, '2003 QN21' |

## Options

| Option | Default | Description |
|---|---|---|
| `--outroot`&nbsp;<code>OUTROOT</code> | `results/targets` | results root folder |
| `--data-dir`&nbsp;<code>DATA_DIR</code> | `data` | download folder (mpc/, damit/, sbdb/, physpriors/) |
| `--force` | off | rerun finished stages |
| `--dry-run` | off | collect the data and print the commands only |

## Data

| Option | Default | Description |
|---|---|---|
| `--no-damit` | off | do not use DAMIT (Flag: turns the behaviour off.) |
| `--stations`&nbsp;<code>STATIONS</code> | – | use only these MPC station codes, e.g. 'X05' or 'X05,T08,I41' (default: all) |
| `--refresh-data` | off | download the data again |
| `--ades-version`&nbsp;<code>ADES_VERSION</code> | `2022` | MPC ADES version One of `2017`, `2022`. |
| `--extra-data`&nbsp;<code>FILE [...]</code> | `` | further lightcurve files (plain CSV with epoch, band, mag, rmsmag, stn and optionally calib=relative, phot_band, exptime), e.g. published lightcurves that are not in the MPC or DAMIT; see the input-data guide |

## Period

| Option | Default | Description |
|---|---|---|
| `--period-h`&nbsp;<code>PERIOD_H</code> | – | rotation period to centre the search [h] |
| `--period-source`&nbsp;<code>PERIOD_SOURCE</code> | `auto` | where the centre of the period search comes from; 'search': full search One of `auto`, `damit`, `ssodnet`, `sbdb`, `search`. |
| `--window`&nbsp;<code>WINDOW</code> | `0.05` | search window: period x (1 +- window) |

## Models

| Option | Default | Description |
|---|---|---|
| `--relative` | off | relative photometry only (no H, G1, G2, size and albedo) (Flag: turns the behaviour off.) |
| `--hybrid` | off | also run the hybrid model |
| `--binary` | off | also run the contact-binary model |
| `--complexity` | off | also scan the shape complexity |
| `--npool`&nbsp;<code>NPOOL</code> | `2` | likelihood workers of the global run |
| `--device`&nbsp;<code>DEVICE</code> | `cpu` | One of `cpu`, `gpu`. |
| `--period-method`&nbsp;<code>PERIOD_METHOD</code> | `grouped` | period search: offsets eliminated per group (fast) or fitted at every trial period One of `grouped`, `full`. |
| `--period-device`&nbsp;<code>PERIOD_DEVICE</code> | `cpu` | period search on the CPU (NumPy) or the GPU (JAX) One of `cpu`, `gpu`. |
| `--linear-solver`&nbsp;<code>LINEAR_SOLVER</code> | `grouped` | marginalisation of offsets, colours, size and albedo (dense: full normal equations, the slow reference). One of `grouped`, `dense`. |
| `--common-args`&nbsp;<code>COMMON_ARGS</code> | `""` | extra options for run_inversion.py and run_hybrid.py, e.g. "--size-prior ir" |
| `--inversion-args`&nbsp;<code>INVERSION_ARGS</code> | `""` | extra options for run_inversion.py, e.g. "--nlive 300" |
| `--hybrid-args`&nbsp;<code>HYBRID_ARGS</code> | `""` | extra options for run_hybrid.py |
| `--timeout-h`&nbsp;<code>TIMEOUT_H</code> | – | time limit per global/hybrid run |

## Progress

| Option | Default | Description |
|---|---|---|
| `--quiet` | off | no progress output: only the outcome of each target and the summary (the full output is always in &lt;outroot&gt;/&lt;target&gt;/pipeline.log) |
| `--progress-interval`&nbsp;<code>S</code> | `300.0` | when the output is not a terminal (log file, nohup, --jobs &gt; 1): print the status at most every S seconds within a stage |

<small>28 options. Generated from the argparse definition by `tools/gen_cli_docs.py`.</small>
