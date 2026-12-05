# `compare_damit`

*Compare an lcinv result with the DAMIT models.*

```text
python compare_damit.py [-h] --damit DAMIT [--residuals] run
```

```text
Compare an lcinv result with the DAMIT models of the same asteroid.

  python compare_damit.py results/45 --damit data/damit/45              (global or hybrid folder)
  python compare_damit.py results/45 --damit data/damit/45 --residuals  (also fit the DAMIT shapes
                                                                          to the run's data)

For each DAMIT model (models.json of damit_fetch.py):
  * angular distance of its pole to the lcinv posterior (median, fraction of samples within 10
    and 20 deg) and to the lcinv max-likelihood / best pole, and the same for the mirror pole
    (lambda + 180, -beta), which photometry often cannot tell apart;
  * period difference, in hours and in posterior standard deviations;
  * diameter: DAMIT's equivalent (volume-equivalent) diameter, if the model is size-calibrated,
    against lcinv's D_vol from an --absolute run;
  * with --residuals: the DAMIT shape and spin evaluated with lcinv's forward model (Lommel-Seeliger
    + Lambert, DAMIT's c_L) on the run's data, with free offsets per photometric group and a linear
    phase slope, and its rms against that of the lcinv fit. Shadowing is ignored (approximate for
    non-convex DAMIT models).

Writes <run>/compare_damit.json and compare_damit.md.
```

## Positional arguments

| Option | Default | Description |
|---|---|---|
| `run` | – | results folder of run_inversion.py or run_hybrid.py |

## Options

| Option | Default | Description |
|---|---|---|
| `--damit`&nbsp;<code>DAMIT</code> | – | **Required.** folder written by damit_fetch.py (with models.json) |
| `--residuals` | off | evaluate the DAMIT shapes on the run's data |

<small>3 options. Generated from the argparse definition by `tools/gen_cli_docs.py`.</small>
