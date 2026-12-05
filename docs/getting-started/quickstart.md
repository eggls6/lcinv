# Quickstart

The standard way to model an asteroid with lcinv is one command with its designation:

```bash
python run_target.py 45        # number, name or designation, e.g. "2003 QN21"
```

`run_target.py` collects all available data, chooses the period range, fits the models and writes
the products. This page shows what a session looks like (sections 1 and 2), then runs the steps
it automates one by one on bundled data, offline (section 3).

## 1. The typical session

From the repository folder, with network access:

```bash
python run_target.py 45 --stations X05,T05,T08,I41,F51,F52,G96,258 --npool 8
```

It works through these steps and reports each one as it goes:

1. **MPC observations**: all ADES observations of the target from the MPC Observations API, saved
   to `data/mpc/45_ades.csv`. `--stations` keeps the modern surveys (Rubin, ATLAS, ZTF,
   Pan-STARRS, Catalina, Gaia). Leave it out to use every station, which is slower for
   long-observed asteroids.
2. **DAMIT**: the published lightcurves and models of the asteroid, if DAMIT has it, with points
   already in the MPC file removed (`data/damit/45/`).
3. **Period**: the centre of the period search, from the DAMIT models, the SsODNet spin solutions
   or the JPL SBDB, in that order. The period is still fitted, within ±5 % of that value.
   `--period-source search` searches the full range instead.
4. **Global inversion** with absolute photometry: spin states, period, convex shapes, H, G1, G2,
   the diameter and the albedo. The size prior comes from published thermal-infrared or direct
   measurements (SsODNet).
5. **Products**: the convergence report, 3D meshes scaled to the fitted diameter, interactive
   viewers, the model comparison, and the comparison with the DAMIT models.

It ends with a summary of the key results: period, pole, convergence verdict, \(H_V\), diameters,
albedo, \(G_1, G_2\), the size prior used and the distance to the nearest DAMIT pole. Add
`--hybrid` for the joint shape-and-spin sampling of the [hybrid model](../guide/hybrid.md), and
`--binary` to test a contact binary.

!!! tip "Rerunning"
    A second call continues where the first stopped: downloads are cached and finished stages
    are skipped. `--refresh-data` downloads again (e.g. after a new Rubin data release), and
    `--force` reruns every stage. `--dry-run` prints the commands without running them.

## 2. Where the results are

```text
results/targets/45/
    target.json               where the data and the period came from
    global/summary.json       posterior, fit quality, convergence, "absolute" (H, D, pV, G1, G2)
    global/compare_damit.md   lcinv against each DAMIT model: pole, mirror pole, period, size
    global/shape_viewer.html  interactive 3D viewer;  global/obj/  meshes in km
    convergence.txt           is the run trustworthy?
    model_comparison.md       which model the evidence prefers
results/targets/batch_summary.csv   one row per target modelled this way
```

Read the numbers from Python:

```python
import json
s = json.load(open("results/targets/45/global/summary.json"))
print("verdict ", s["convergence"]["verdict"])
print("P [h]   ", s["posterior"]["P_h"])                       # 16th, 50th, 84th percentiles
a = s["absolute"]
for k in ("H_V_eff", "D_eff_km", "D_vol_km", "pV", "G1", "G2"):
    print(f"{k:8s}", [round(x, 3) for x in a[k]])
print("size prior:", s["absolute_priors"]["size"]["source"])
```

Check `convergence.txt` first. If the run is not converged, its advice says what to change (usually more live
points). [Convergence](../guide/convergence.md) explains each check, and
[Absolute photometry, size and albedo](../guide/absolute.md) explains what each size definition means.

## 3. Under the hood, offline

`run_target.py` runs the individual scripts: `run_inversion.py` (global layer), optionally
`run_hybrid.py` and `run_binary.py`, then `check_convergence.py`, `export_obj.py`,
`make_viewer.py`, `compare_models.py` and `compare_damit.py`. This section runs the first of them
by hand on the bundled Rubin lightcurve of 2003 QN21 (K03Q21N): 334 g, r and i points over five
nights in February 2026.

It uses the plain lightcurve format, the optional alternative to ADES. The file comes with its
Horizons geometry, so nothing is downloaded. Every command and every output below was produced
exactly as shown, on a 2-core machine.

!!! info "Short settings on purpose"
    The commands use 60 live points so that the whole section runs in about 20 minutes on a laptop.
    A production run uses the defaults (`--nlive 400 --dlogz 0.5`) or stricter; its results are
    in [Reference results](../examples/reference-results.md).

### 3.1 Run a first pass

From the repository folder:

```bash
python run_inversion.py data/K03Q21N.lc --designation K03Q21N --location X05 --cache-dir data \
    --nlive 60 --dlogz 1.0 --maxcall 4000 --npool 2 --n-post 40 --n-obj 5 --device cpu \
    --outdir runs/K03Q21N_quick
```

`--maxcall 4000` stops the sampler after 4,000 likelihood calls, which takes under five minutes.
The run prints:

<div class="run-output" markdown>

```text
JAX 0.12.0.1 backend=cpu devices=1 [cpu] preallocate=false
334 points, bands ['g', 'i', 'r'], nights 5; geometry vs file: {'delta_au': 1.454731914929397e-07, 'r_au': 2.5232026690247267e-07, 'alpha_deg': 3.6327119943280195e-06}
period 3.24826 h (Delta chi2=1: +-0.00028; threshold half-width 0.00142); amplitude 0.402+-0.007; a/b >= 1.337
nested sampling: 247 iterations, 4066 likelihood calls (efficiency 6.1%), 256 s, ln Z = 729.37 +- 1.63
== convergence: nested sampling: NOT CONVERGED ==
   ln Z = 729.37 +- 1.63 [fail]; evidence left in live points 100% (dlogz 11.77) [fail]; ESS 6 [fail]
   prograde fraction 0.221 +- 0.175 [fail]
   -> 100% of the evidence is still in the final live points: the run stopped early (--maxcall reached); rerun to completion or continue with --resume --extra-calls N
   -> posterior ESS is low: increase --nlive (e.g. x2) or lower --dlogz to 0.1
   -> ln Z is noisy: increase --nlive
best fit (convex): N = 334, p_eff = 14.9 (nominal 31), chi2_red = 3.47 (quoted errors) / 0.92 (with jitter 19.4 mmag), rms 21.9 mmag
done in 283 s -> runs/K03Q21N_quick
```

</div>

Reading it line by line:

- The **geometry check** compares Horizons with the distances and phase angles in the file:
  agreement to \(10^{-7}\) au and \(4\times10^{-6}\) degrees.
- The **period search** finds 3.24826 h, with a 0.40 mag amplitude that implies \(a/b \ge 1.34\).
- The **convergence report** fails on every check, and says why: the run hit `--maxcall` with all
  the evidence still in the live points. The posterior so far is not usable.

### 3.2 Finish the run from its checkpoint

Every run saves its sampler state in `<outdir>/dynesty.save`. Continue it, as the report
suggests:

```bash
python run_inversion.py data/K03Q21N.lc --designation K03Q21N --location X05 --cache-dir data \
    --nlive 60 --dlogz 1.0 --npool 2 --n-post 40 --n-obj 5 --device cpu \
    --outdir runs/K03Q21N_quick --resume --extra-calls 20000
```

<div class="run-output" markdown>

```text
finalised from checkpoint: 580 iterations, 19004 calls, 785 s, ln Z = 731.88 +- 0.40
== convergence: nested sampling: CONVERGED WITH WARNINGS ==
   ln Z = 731.88 +- 0.40 [ok]; evidence left in live points 32% (dlogz 0.39) [ok]; ESS 224 [warn]
   prograde fraction 0.491 +- 0.033 [ok]
   -> posterior ESS is low: increase --nlive (e.g. x2) or lower --dlogz to 0.1
best fit (convex): N = 334, p_eff = 15.1 (nominal 31), chi2_red = 3.37 (quoted errors) / 1.07 (with jitter 17.0 mmag), rms 21.6 mmag
```

</div>

The sampler stopped by itself at 19,004 calls, when the remaining evidence fell below
`--dlogz 1.0`. Only the effective sample size is still marked: 224 posterior samples is enough for
a first look, not for publication.

!!! note "lcinv 0.1.x"
    Before 0.2.0, `--resume` failed on a run that had ended normally or at `--maxcall`, with
    *"The remaining live points have already been added to the list of samples!"*. Update if you
    see this message.

### 3.3 Look at the results

`runs/K03Q21N_quick/` now holds the figures, the shapes and `summary.json`.

![Pole posterior of the quickstart run](../assets/ex/quick_pole_posterior.png)

*`fig_pole_posterior.png`: two pole solutions, one near each ecliptic pole, the mirror pair that
one apparition cannot separate. The crosses mark the line of sight; both solutions view the body
nearly equator-on. The marginals show \(P = 3.2484\) h and a jitter of 17 mmag.*

![Folded lightcurve of the quickstart run](../assets/ex/quick_folded_lightcurve.png)

*`fig_folded_lightcurve.png`: all five nights over two rotations with the maximum-likelihood
model and posterior draws, residuals below.*

The numbers are in `summary.json`:

```python
import json
s = json.load(open("runs/K03Q21N_quick/summary.json"))
p = s["posterior"]
print("P [h]      ", [round(x, 5) for x in p["P_h"]])            # 16th, 50th, 84th percentiles
print("jitter [mag]", [round(x, 4) for x in p["jitter_mag"]])
print("prograde    ", p["frac_prograde"])
print("a/b, b/c    ", round(p["ab"][1], 2), round(p["bc"][1], 2))
print("verdict     ", s["convergence"]["verdict"])
```

```text
P [h]       [3.248, 3.24836, 3.24866]
jitter [mag] [0.0159, 0.0169, 0.0182]
prograde     0.496875
a/b, b/c     1.43 0.87
verdict      CONVERGED WITH WARNINGS
```

Compared with the full reference run of the same data (250 live points), the period
(3.24828 h) and jitter (17 mmag) agree, and the prograde fraction (0.47) is within the errors. The
retrograde pole agrees to 5°; the prograde one, near the ecliptic pole, sits 23° from the
reference centre, inside its 95 % region. More live points sharpen exactly this.

### 3.4 Products

```bash
python make_viewer.py runs/K03Q21N_quick                    # interactive 3D viewer (HTML)
python export_obj.py runs/K03Q21N_quick --diameter-km 1.2   # meshes in km
```

## Next steps

- Everything `run_target.py` does and all its options:
  [One asteroid from all available data](../guide/single-target.md).
- Size and albedo, and what the photometry can and cannot tell:
  [Absolute photometry, size and albedo](../guide/absolute.md).
- Sample shape and spin jointly in each spin state:
  [Hybrid model example](../examples/hybrid-k03q21n.md).
- MPC ADES data step by step, with exposure smearing:
  [ADES example](../examples/ades-566130.md).
- Many targets: [Batch runs](../guide/batch.md).
- What every option does: [Global convex inversion](../guide/global-inversion.md).
