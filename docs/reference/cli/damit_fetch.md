# `damit_fetch`

*Download DAMIT lightcurves and models and convert them for lcinv.*

```text
python damit_fetch.py [-h] [--outdir OUTDIR] [--ades ADES]
                      [--tol-days TOL_DAYS] [--lc-frac LC_FRAC]
                      [--dense-err DENSE_ERR] [--sparse-err SPARSE_ERR]
                      [--refresh]
                      target
```

```text
Download everything DAMIT has for an asteroid and convert it for lcinv.

  python damit_fetch.py 45                                  -> data/damit/45/
  python damit_fetch.py 45 --ades data/45_ades.csv          (drop points already in the ADES file)
  python damit_fetch.py "2003 QN21" --outdir data/damit --refresh

Writes, under <outdir>/<number or designation>/:
  lightcurves_lcinv.csv       all DAMIT lightcurves in the lcinv format with their own geometry
                              (no Horizons query needed), de-duplicated against --ades
  lightcurves_all_lcinv.csv   the same before de-duplication
  models.json                 every DAMIT model: spin, period, scattering, size, fields, files
  references.json             references of the lightcurves
  damit_summary.json          counts, models and the de-duplication report
Raw downloads (lc.json, model pages, spin.txt, shape.obj) are cached in <outdir>/cache.

Fit them alone or together with survey data:
  python run_inversion.py data/damit/45/lightcurves_lcinv.csv --designation 45 --outdir results/45_damit
  python run_inversion.py data/45_ades.csv data/damit/45/lightcurves_lcinv.csv --designation 45 --absolute
and compare with the DAMIT models:
  python compare_damit.py results/45_damit --damit data/damit/45
```

## Positional arguments

| Option | Default | Description |
|---|---|---|
| `target` | – | asteroid number, name or designation |

## Options

| Option | Default | Description |
|---|---|---|
| `--outdir`&nbsp;<code>OUTDIR</code> | `data/damit` | output folder |
| `--ades`&nbsp;<code>ADES</code> | – | ADES file of the same target: drop DAMIT points it already has |
| `--tol-days`&nbsp;<code>TOL_DAYS</code> | `0.002` | time tolerance for duplicates [d] (DAMIT's time scale is not documented: UTC or TT) |
| `--lc-frac`&nbsp;<code>LC_FRAC</code> | `0.5` | drop a whole DAMIT lightcurve when this fraction of its points are duplicates |
| `--dense-err`&nbsp;<code>DENSE_ERR</code> | `0.01` | uncertainty given to points of dense lightcurves [mag] (DAMIT has none) |
| `--sparse-err`&nbsp;<code>SPARSE_ERR</code> | `0.1` | uncertainty given to points of sparse lightcurves [mag] |
| `--refresh` | off | download again instead of using the cache |

<small>8 options. Generated from the argparse definition by `tools/gen_cli_docs.py`.</small>
