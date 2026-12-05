# User guide

The guide follows a target from photometry to a published shape model. Each page explains one
step: what it does, which options control it, and how to read its output. For every option of
every script see the [command-line reference](../reference/cli/index.md).

## A typical session

One command per asteroid. [`run_target.py`](single-target.md) downloads the MPC ADES observations
and the DAMIT lightcurves, centres the period search on a literature period, fits absolute
photometry with a size prior, and writes all products:

```bash
python run_target.py 45 --hybrid --npool 8          # results in results/targets/45/
```

## What runs underneath

The same steps by hand, for when you want control over each one. The ADES file is the one
`run_target.py` downloaded, and its designation is read from the file:

```bash
# 1. global layer: spin states, period, evidence, convex shapes, size and albedo
python run_inversion.py data/mpc/45_ades.csv data/damit/45/lightcurves_lcinv.csv --absolute \
       --pmin 5.4 --pmax 6.0 --npool 8 --outdir results/45
python check_convergence.py results/45

# 2. local layer: joint spin and shape within each spin state
python run_hybrid.py data/mpc/45_ades.csv data/damit/45/lightcurves_lcinv.csv --absolute \
       --global-dir results/45 --chains 4 --outdir results/45_hybrid
python check_convergence.py results/45_hybrid

# 3. alternatives and the comparison
python complexity_scan.py results/45 --lmax 2 4 6 --tau0 0.6 1.2
python run_binary.py --global-dir results/45 --outdir results/45_binary
python compare_models.py results/45 results/45_binary results/45_hybrid
python compare_damit.py results/45 --damit data/damit/45 --residuals

# 4. products
python export_obj.py results/45_hybrid --size-from-run
python make_viewer.py results/45
```

The input files are an MPC ADES file (`python -m lcinv.mpc 45` downloads one) and, optionally,
DAMIT lightcurves (`damit_fetch.py 45`) or [plain lightcurve files](input-data.md#plain-lightcurve-files).

## Pages

| Step | Page |
|---|---|
| Model one asteroid from all available data | [One asteroid from all available data](single-target.md) |
| Prepare the photometry and geometry | [Input data](input-data.md) |
| Find the period and set priors | [Period search](period-search.md) |
| Map the spin states | [Global convex inversion](global-inversion.md) |
| Sample shape and spin jointly | [Hybrid model](hybrid.md) |
| Test the two-lobe hypothesis | [Contact-binary model](binary.md) |
| Fast rotators and long exposures | [Exposure smearing](smearing.md) |
| Lommel-Seeliger versus Lambert | [Scattering law](scattering.md) |
| How much shape detail, which model | [Shape complexity and model comparison](model-comparison.md) |
| Absolute magnitudes, diameter and albedo | [Absolute photometry, size and albedo](absolute.md) |
| Published lightcurves and models | [DAMIT lightcurves and models](damit.md) |
| Physical plausibility | [Cohesion and size](physics.md) |
| Is the result trustworthy | [Convergence](convergence.md) |
| Figures, 3D viewers, meshes | [Outputs, viewers and OBJ export](outputs.md) |
| Many targets | [Batch runs and MPC download](batch.md) |
| Speed and devices | [GPU and performance](performance.md) |
