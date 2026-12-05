# Absolute photometry, size and albedo

By default lcinv fits *relative* photometry. Each photometric group (station and band) has a free
magnitude offset, plus a linear phase slope, and the shape is dimensionless. With `--absolute`
the same shape and spin models are fitted to the *absolute* reduced magnitudes. In addition to the
shape and spin, the fit then gives:

* the absolute magnitude \(H_V\) of the shape's equivalent sphere and the phase-function parameters
  \(G_1, G_2\) (IAU H, G1, G2 system);
* the colour \(C_b = m_b - V\) of every band and the calibration offset of every group;
* the diameter \(D\) and the geometric albedo \(p_V\), separated by a size prior from independent
  measurements (thermal infrared, occultations, radar, ...) and an albedo prior.

```bash
python run_inversion.py data/45_ades.csv --designation 45 --absolute --outdir results/45_abs
python run_hybrid.py    data/45_ades.csv --designation 45 --absolute --global-dir results/45_abs \
       --outdir results/45_abs_hybrid
```

## The model

For point \(i\) in group \(g\) (band \(b\)) at phase angle \(\alpha_i\):

\[
m_i = H_V + C_b + \delta_g - 2.5\log_{10}\Phi(\alpha_i; G_1, G_2) - 2.5\log_{10}\frac{L_i}{L_\mathrm{sph}(\alpha_i)},
\qquad H_V = 5\log_{10}\frac{1329\ \mathrm{km}}{D} - 2.5\log_{10} p_V .
\]

* \(\Phi\) is the H, G1, G2 phase function (Muinonen et al. 2010) with the parameter domain of
  Oszkiewicz et al. (2026), as used by SOCCA (Xenos et al. 2026). \(G_1, G_2\) are sampled through
  logistic maps onto that domain. They are shared by all bands, so phase reddening is not modelled.
* \(L_i\) is the disk-integrated brightness of the normalised shape (Lommel-Seeliger + Lambert, as in
  the relative model). \(L_\mathrm{sph}(\alpha)\) is the brightness of the unit sphere with the
  *same* scattering law and the same facet or mesh discretisation, tabulated over phase angle. The
  shape term is therefore exactly 1 for a sphere at every phase angle, and the phase darkening of
  the scattering law is **not** counted on top of \(\Phi\). \(\Phi\) carries the whole phase
  dependence of the equivalent sphere, and the shape term only adds what the shape changes.
* The diameter definition follows the shape normalisation of the layer:

  | Layer | Shape scaled to | \(D\) is | reported as |
  |---|---|---|---|
  | global (convex) | surface area \(4\pi\) | sphere with the same mean projected area \(S/4\) (Cauchy) | `D_eff_km`, `H_V_eff` |
  | hybrid | volume \(4\pi/3\) | volume-equivalent sphere | `D_vol_km`, `H_V` |

  Both are reported in both layers. The ratio \(D_\mathrm{eff}/D_\mathrm{vol}\) is
  \(\sqrt{S/4\pi}\) of the unit-volume shape: an ellipsoid approximation from the axis ratios in
  the global layer, exact for the mesh in the hybrid layer. It is typically 1.00 to 1.05. A
  thermal-model diameter is closest to \(D_\mathrm{eff}\). ADAM, radar and spacecraft diameters
  are volume-equivalent.

The linear parameters \(\gamma = (\ln D, \ln p_V, C_b, \delta_g)\) have Gaussian priors and are
marginalised analytically at every likelihood evaluation. The relative model is the special case in
which every \(\delta_g\) is free.

### How the linear parameters are marginalised

All MPC photometry of a numbered asteroid has hundreds of station/band groups, each with its own
calibration offset, so the linear block is large. lcinv uses two facts: each offset acts on one
group only, and all points of a group share one design row. The offsets can then be eliminated
exactly from the per-group sums \(w_g = \sum_{i\in g} \sigma_i^{-2}\) and
\(s_g = \sum_{i\in g} \sigma_i^{-2} y_i\), leaving a system as small as the number of physical
parameters (`lcinv.absphot.LinearBlock`). For size, albedo and colours, every group then acts as a
single measurement of its mean residual magnitude, with its statistical error and its calibration
error added in quadrature:

\[
\sigma_{g}^2 = \frac{1}{w_g} + \sigma_{\mathrm{cal},g}^2 .
\]

Consequences:

* A group with many points cannot fix \(H_V\) better than its calibration error. A thousand ZTF
  points in one band are worth \(\pm 0.04\) mag on the absolute level.
* A group with a free offset (a relative lightcurve) contributes nothing to \(H_V\), \(D\) or
  \(p_V\), but still constrains the shape, spin and \(G_1, G_2\).

The result is identical to the dense generalised least-squares solution, which is still available
as `--linear-solver dense` ([Performance](performance.md#linear-solver)). The derivation, the
relative-mode counterpart and the benchmarks are in the
[third methods note](../papers.md#absolute-photometry-and-the-linear-solvers).

!!! note "What the photometry can and cannot tell"
    Reflected light fixes \(H_V\): the combination \(2\ln D + \ln p_V\). Shape, spin and geometry
    enter only through the dimensionless shape term. \(D\) and \(p_V\) separately come from the
    priors: a measured size gives the albedo, and an albedo prior gives the size. Once a thermal
    diameter is used, the uncertainty of \(H_V\) goes mainly into \(p_V\), not into \(D\).

## Priors

| Quantity | Default | Options |
|---|---|---|
| \(\ln D\) | SsODNet literature diameters (below); otherwise \(N(0, 5^2)\) (uninformative) | `--size-prior auto \| ir \| direct \| none \| D_KM,SD_LN[,eff\|vol]` |
| \(\ln p_V\) | taxonomic complex (Mahlke et al. 2021, Table 1); otherwise median 0.15, sd 0.8 | `--albedo-prior auto \| MEDIAN,SD_LN`, `--taxonomy S` |
| \(G_1, G_2\) | Fink SSOFT if it passes the quality checks, else taxonomic complex (Mahlke et al. 2021, Table 2), else broad (0.45 ± 0.35, 0.30 ± 0.20) | `--g-prior auto \| taxonomy \| broad \| G1,SD1,G2,SD2` |
| \(C_b\) | average asteroid colours from the MPC/JPL/NEOCC band corrections; g − r from Fink if plausible | |
| \(\delta_g\) | 0.02 mag (Rubin, Gaia), 0.04 (ATLAS, ZTF, Pan-STARRS), 0.10 (Catalina), 0.15 (others); free for relative lightcurves (DAMIT) | `--calib-sigma 'X05=0.01,I41=0.05,*=0.2,DAMIT=free'` |

NEOWISE (C51) magnitudes are thermal emission and are excluded automatically in absolute mode.

### Size prior from the literature (`--size-prior auto`)

The SsODNet dataCloud (`diamalbedo`) lists every published diameter with its method. lcinv uses
a single tier, in this order of preference:

1. direct, volume-equivalent (ADAM, spacecraft, radar, lightcurve + occultation or AO models);
2. direct, area-equivalent (occultations, imaging);
3. thermal infrared (NEATM, STM, FRM, TPM): `--size-prior ir` uses only this tier.

Each value gets an uncertainty in \(\ln D\) of at least a method floor (TPM 0.10, NEATM 0.15,
STM/FRM 0.25, occultation 0.06, ADAM 0.03, ...), because quoted thermal-model errors are formal.
Values further than \(\max(3\sigma_i, 0.4)\) from the weighted median are rejected. This removes
the occasional order-of-magnitude outlier: for (3200) Phaethon, an 11 km NEATM value among
4 to 5 km ones. The combined sd is at least the median single sd over \(\sqrt{\min(n_\mathrm{refs}, 3)}\):
many thermal estimates reuse the same NEOWISE data. Thermal *albedos* are never used, because they
were computed from a catalogue \(H\) and lcinv fits its own.

| Target | `auto` | `ir` |
|---|---|---|
| (45) Eugenia | 186 km ± 2 % (ADAM, volume) | 181 km ± 14 % (9 values) |
| (3200) Phaethon | 5.0 km ± 6 % (occultation) | 4.8 km ± 12 % (13 values, 1 rejected) |

All answers are cached in `<cache-dir>/physpriors/`, and the resolved priors are stored with the run
(`absolute_spec` in the run arguments, `absolute_priors` in the summary). Rebuilds and
post-processing therefore never query the services again. `--offline` uses only the cache.

### Fink (`--fink ztf`, default)

The Fink Solar System Object table (SOCCA or sHG1G2 fits of ZTF photometry) gives per-band
\(H, G_1, G_2\), the pole and the ellipsoid axis ratios. lcinv uses its \((G_1, G_2)\) and the g − r
colour only when they are physically plausible: inside the domain, \(G\) errors below 0.25, and
g − r between 0.2 and 1.0 with an error below 0.15. Their errors are doubled, because SSOFT
errors come from the least-squares Jacobian. The period is never used. The pole and its mirror
are stored in the summary, and `--fink-pole-prior` adds them as a soft prior (off by default). For
(45) Eugenia the current sHG1G2 record fails all three checks (G errors 0.43, \(G_1 = -0.20\),
g − r = 1.6 ± 0.8), so the taxonomy prior is used instead.

## Outputs

`summary.json` (global) has an `absolute` section with the 16/50/84 percentiles of `H_V_eff`,
`D_eff_km`, `D_vol_km`, `pV`, `G1`, `G2`, the colours and the calibration offsets of calibrated
groups. `summary_hybrid.json` has the same per spin state, plus a weighted mixture over spin
states. The draws include the shape and \(G_1, G_2\) uncertainty. In the hybrid layer these are
sampled with NUTS. In the global layer each posterior shape draw (Laplace) carries its own
conditional \(\gamma\).

!!! tip "Phase-angle coverage"
    \(H\) is an extrapolation to zero phase. With data over a narrow range of phase angles (one
    apparition far from opposition), \(H\) inherits the width of the \(G_1, G_2\) prior. The
    K03Q21N example (8.9 to 10.2 deg) gives \(H_V\) ± 0.15 with the broad prior. Low-phase data,
    or a taxonomy, narrow it.
