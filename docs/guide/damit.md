# DAMIT lightcurves and models

[DAMIT](https://damit.cuni.cz/projects/damit/) (Ďurech et al. 2010) collects published asteroid
lightcurves and the shape models derived from them. `damit_fetch.py` downloads everything DAMIT
has for one asteroid and converts it for lcinv. `compare_damit.py` compares an lcinv result with
the DAMIT models.

```bash
python damit_fetch.py 45 --ades data/45_ades.csv            # -> data/damit/45/
python run_inversion.py data/damit/45/lightcurves_lcinv.csv --designation 45 --outdir results/45_damit
python run_inversion.py data/45_ades.csv data/damit/45/lightcurves_lcinv.csv --designation 45 \
       --absolute --outdir results/45_all
python compare_damit.py results/45_damit --damit data/damit/45 --residuals
```

## What is downloaded

| File | Content |
|---|---|
| `lightcurves_lcinv.csv` | every lightcurve in the lcinv format, de-duplicated against `--ades` |
| `lightcurves_all_lcinv.csv` | the same before de-duplication |
| `models.json` | every model: pole, period, YORP, \(t_0, \varphi_0\), scattering parameters, size, albedo, thermal inertia, quality flag, non-convexity, version, references, file paths (`spin.txt`, `shape.obj`, `shape.txt`) |
| `references.json` | references of the lightcurves |
| `damit_summary.json` | counts (dense and sparse lightcurves, points kept), models and the de-duplication report |

The raw answers (`lc.json`, model pages, shape and spin files, the asteroid table) are cached in
`<outdir>/cache`. `--refresh` downloads again.

## Conversion

DAMIT points are given as
`JD (light-time corrected) | intensity | Sun x y z | Earth x y z`, with asteroid-centric
vectors in ecliptic J2000 and au. The converted table keeps that geometry, so lcinv uses it
directly and makes **no ephemeris query** for DAMIT rows:

* `t_emit` is the DAMIT JD, and `epoch` the observation time \(t + \Delta/c\) (used for matching);
* `mag = -2.5 log10 I + 5 log10(r Δ)`, from which lcinv computes the reduced magnitude
  \(-2.5\log_{10} I\) again;
* each lightcurve is its own photometric group `DAMIT:<id>` with a free offset. Almost all DAMIT
  lightcurves are relative (`scale = 0`), so their offset stays free in absolute mode too;
* DAMIT gives no uncertainties: points of dense lightcurves (spanning at most 2 days) get
  `--dense-err` (0.01 mag), and points of sparse ones get `--sparse-err` (0.10 mag). The jitter of
  the models absorbs any mismatch.

DAMIT's time scale is not documented (UTC or TT, 69 s apart). That is negligible for the inversion.

Files with these geometry columns can be mixed freely with ADES and plain lightcurves: list
several files after the script name, and they are prepared one by one and merged. For plotting
between data points, the geometry of DAMIT rows is interpolated from the points.

## Duplicates

DAMIT's sparse lightcurves come from surveys (Lowell, Catalina, Gaia, ATLAS, ZTF, ...) whose
photometry is also in the MPC archive. With `--ades`, DAMIT points within `--tol-days` (0.002 d) of an
ADES observation are dropped. A whole DAMIT lightcurve is dropped when at least `--lc-frac` (0.5)
of its points are duplicates.

## Comparing with DAMIT models

`compare_damit.py RUN --damit DIR` works with global and hybrid results folders. For every DAMIT
model it reports:

* the median angular distance of the DAMIT pole, and of its mirror \((\lambda + 180°, -\beta)\), to
  the lcinv posterior, the fraction of samples within 10 and 20 degrees, and the distance to
  lcinv's best pole;
* the period difference in hours and in posterior standard deviations;
* for size-calibrated DAMIT models and `--absolute` runs, DAMIT's equivalent diameter against
  lcinv's \(D_\mathrm{vol}\);
* with `--residuals`, the DAMIT shape and spin evaluated on the run's data with lcinv's forward
  model (free group offsets and a linear phase slope), and its rms against the lcinv fit's.

The DAMIT orientation \(r_\mathrm{ecl} = R_z(\lambda) R_y(90° - \beta) R_z(\varphi_0 + 2\pi(t-t_0)/P)\, r_\mathrm{ast}\)
is the inverse of lcinv's body frame with the same pole, period and phase, so the comparison
involves no convention changes (tested in `tests/test_absolute_damit.py`). Non-convex DAMIT
models are evaluated without shadowing, which is approximate.
