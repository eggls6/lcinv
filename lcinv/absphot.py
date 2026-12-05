"""Absolute photometry of the shape models: size, albedo, colours and calibration offsets.

In absolute mode (``--absolute``) the free magnitude offset of every photometric group is
replaced by

    o_g = K0 - (5 / ln 10) ln D - (2.5 / ln 10) ln p_V + C_b(g) + delta_g,

with ``K0 = 5 log10(1329)`` (`lcinv.photometry`). The unknowns
``gamma = (ln D, ln p_V, C_b for b != V, delta_g)`` enter the magnitudes linearly and have
Gaussian priors:

* ``ln D``: an independent size measurement (thermal infrared, occultation, radar, ...; see
  `lcinv.physpriors`) or an uninformative N(0, 5^2) (D in km);
* ``ln p_V``: taxonomy-based or the population default (median 0.15, sd 0.8);
* ``C_b``: the colour ``m_b - V`` of the band (`lcinv.photometry.BAND_COLOUR`, optionally
  refined with measured colours);
* ``delta_g``: the calibration error of the group (`lcinv.photometry.calib_sd`; relative
  lightcurves get an uninformative sd of 10 mag).

They are therefore marginalised analytically, exactly as the free offsets were profiled
before. Two solvers give the same result: ``'grouped'`` (`LinearBlock`, default) eliminates the
group offsets from per-group sums; ``'dense'`` (`gls`) solves the full normal equations and is
kept as the reference and as a fallback (``--linear-solver dense``). The relative mode has the
same pair, `offsets_and_slope` and `offsets_and_slope_dense`.

Optical photometry alone constrains only ``H_V``, i.e. the combination
``2 ln D + ln p_V``; the size prior separates the two.

Which diameter ``D`` is depends on the shape normalisation of the layer: ``'eff'`` (global
convex layer: the shape is scaled to the surface area of the unit sphere, so for a convex body
D is the diameter of the sphere with the same mean projected area, the size a thermal model
fits) or ``'vol'`` (hybrid layer: volume-equivalent diameter). Size priors carry their own kind
and are converted with ``ln(D_eff / D_vol)`` of the current shape.
"""
import json

import numpy as np

from lcinv import photometry as ph

C_LND = -5.0 / ph.LN10
C_LNP = -2.5 / ph.LN10
WIDE_LND = (0.0, 5.0)          # ln(D / km) ~ N(0, 5^2): 7e-3 ... 1.5e2 km within 1 sigma


class AbsSpec:
    """Priors and photometric-group metadata of the absolute model (JSON-serialisable).

    Parameters
    ----------
    groups : list of dict
        One per photometric group, in the order of ``D["bands"]``: ``label``, ``band``
        (canonical band), ``station`` and ``calib_sd`` (None: free offset).
    size : dict, optional
        ``mu`` (mean of ln D / km), ``sd``, ``kind`` (``'eff'`` or ``'vol'``), ``source``.
        Default: uninformative.
    albedo : dict, optional
        ``mu`` (mean of ln p_V), ``sd``, ``source``.
    G : dict, optional
        ``mu`` (G1, G2), ``sd`` (G1, G2), ``source``.
    colours : dict, optional
        Band -> ``(mean, sd)`` of ``C_b = m_b - V`` overriding `lcinv.photometry.BAND_COLOUR`.
    info : dict, optional
        Free-form provenance (taxonomy, Fink record, SsODNet selection, ...).
    """

    def __init__(self, groups, size=None, albedo=None, G=None, colours=None, info=None):
        self.groups = [dict(g) for g in groups]
        self.size = dict(size or dict(mu=WIDE_LND[0], sd=WIDE_LND[1], kind="eff", source="none (uninformative)"))
        self.albedo = dict(albedo or dict(mu=ph.DEFAULT_PV[0], sd=ph.DEFAULT_PV[1], source="population default"))
        self.G = dict(G or dict(mu=list(ph.DEFAULT_G[0]), sd=list(ph.DEFAULT_G[1]), source="population default"))
        self.colours = {k: tuple(v) for k, v in (colours or {}).items()}
        self.info = dict(info or {})

    # -------------------------------------------------------------- (de)serialisation
    def to_dict(self):
        """Plain dict (for ``summary.json`` and the stored run arguments)."""
        return dict(groups=self.groups, size=self.size, albedo=self.albedo, G=self.G,
                    colours={k: list(v) for k, v in self.colours.items()}, info=self.info)

    @classmethod
    def from_dict(cls, d):
        """Inverse of `to_dict`."""
        if d is None:
            return None
        if isinstance(d, str):
            d = json.loads(d)
        return cls(d["groups"], d.get("size"), d.get("albedo"), d.get("G"), d.get("colours"), d.get("info"))

    # -------------------------------------------------------------- structure
    def colour_bands(self):
        """Bands with a colour parameter (all bands present except V)."""
        out = []
        for g in self.groups:
            b = g["band"]
            if b not in ("V", "v") and b not in out:
                out.append(b)
        return out

    def colour(self, band):
        """Prior ``(mean, sd)`` of the colour of `band`."""
        return tuple(self.colours.get(band, ph.colour_prior(band)))

    def n_gamma(self):
        """Number of linear parameters: ln D, ln p_V, colours, one offset per group."""
        return 2 + len(self.colour_bands()) + len(self.groups)

    def design(self, band_idx):
        """Design matrix X (N, m) of the linear parameters for points in groups `band_idx`."""
        band_idx = np.asarray(band_idx, int)
        cb = self.colour_bands()
        ng = len(self.groups)
        m = self.n_gamma()
        X = np.zeros((len(band_idx), m))
        X[:, 0] = C_LND
        X[:, 1] = C_LNP
        for j, g in enumerate(self.groups):
            sel = band_idx == j
            if g["band"] in cb:
                X[sel, 2 + cb.index(g["band"])] = 1.0
            X[sel, 2 + len(cb) + j] = 1.0
        assert X.shape[1] == 2 + len(cb) + ng
        return X

    def prior(self):
        """Prior mean and precision (diagonal) of gamma; the size mean is in the spec's own
        kind and is shifted by the model when the kinds differ."""
        cb = self.colour_bands()
        mu = [self.size["mu"], self.albedo["mu"]] + [self.colour(b)[0] for b in cb] + [0.0] * len(self.groups)
        sd = [self.size["sd"], self.albedo["sd"]] + [max(self.colour(b)[1], 1e-3) for b in cb]
        sd += [ph.FREE_SD if g["calib_sd"] is None else max(float(g["calib_sd"]), 1e-3) for g in self.groups]
        sd = np.asarray(sd, float)
        return np.asarray(mu, float), 1.0 / sd ** 2

    def names(self):
        """Labels of the linear parameters."""
        return (["ln_D", "ln_pV"] + [f"C_{b}" for b in self.colour_bands()]
                + [f"delta[{g['label']}]" for g in self.groups])

    def calibrated(self):
        """True if at least one group has a calibration prior (H_V is then constrained)."""
        return any(g["calib_sd"] is not None for g in self.groups)

    def summary_lines(self):
        """Human-readable description of the priors."""
        s, a, G = self.size, self.albedo, self.G
        lines = [f"size prior: ln D = {s['mu']:.3f} +- {s['sd']:.3f} ({s['kind']}; D = {np.exp(s['mu']):.4g} km), "
                 f"source: {s['source']}",
                 f"albedo prior: ln pV = {a['mu']:.3f} +- {a['sd']:.3f} (median pV {np.exp(a['mu']):.3f}), "
                 f"source: {a['source']}",
                 f"G1, G2 prior: ({G['mu'][0]:.3f} +- {G['sd'][0]:.3f}, {G['mu'][1]:.3f} +- {G['sd'][1]:.3f}), "
                 f"source: {G['source']}"]
        cal = [f"{g['label']}[{g['band']}]: " + ("free" if g["calib_sd"] is None else f"{g['calib_sd']:.3f}")
               for g in self.groups]
        lines.append("calibration sd per group: " + ", ".join(cal))
        if not self.calibrated():
            lines.append("WARNING: no group has a calibration prior: H_V (and so D) is only constrained by the priors")
        return lines


# ----------------------------------------------------------------------------- group metadata
def group_metadata(D, location=None, overrides=None):
    """Per-group ``label``, canonical ``band`` and ``station`` of a `prepare` dictionary.

    Station: the ADES ``stn`` of the group's rows, else `location`. Rows marked relative
    (column ``calib == 'relative'``, e.g. DAMIT lightcurves) get a free offset.
    """
    df = D["df"]
    out = []

    def first(rows, col):
        if col not in rows.columns or not len(rows):
            return None
        v = rows[col].iloc[0]
        return None if v is None or (isinstance(v, float) and np.isnan(v)) or str(v) in ("", "nan", "None") else str(v)

    for j, lab in enumerate(D["bands"]):
        rows = df[np.asarray(D["band_idx"]) == j]
        stn = first(rows, "stn") or (location or "?")
        raw = first(rows, "phot_band") or first(rows, "band_raw") or str(lab)
        rel = first(rows, "calib") == "relative"
        band = ph.canonical_band(raw)
        out.append(dict(label=str(lab), band=band, station=stn, relative=bool(rel),
                        calib_sd=ph.calib_sd(stn, overrides, relative=bool(rel))))
    return out


def thermal_rows(D):
    """Rows observed by a thermal-infrared station (NEOWISE): not reflected light."""
    df = D["df"]
    if "stn" not in df.columns:
        return np.zeros(len(df), bool)
    return df["stn"].astype(str).isin(ph.THERMAL_STATIONS).values


# ----------------------------------------------------------------------------- linear block
def gls(xp, X, ystar, sig2, mu0, prec0):
    """Gaussian marginalisation of the linear parameters.

    Model ``ystar = X gamma + e``, ``e ~ N(0, diag(sig2))``, prior ``gamma ~ N(mu0, diag(1/prec0))``.

    Parameters
    ----------
    xp : module
        numpy or jax.numpy.

    Returns
    -------
    gamma : array
        Posterior mean.
    A : array
        Posterior precision ``X^T W X + diag(prec0)``.
    nll : scalar
        ``1/2 r^T W r + 1/2 (gamma - mu0)^T P0 (gamma - mu0) + 1/2 sum ln(2 pi sig2)``.
    corr : scalar
        ``-1/2 ln det A + 1/2 sum ln prec0``; the marginal log-likelihood is ``-nll + corr``.
    r : array
        Residuals at gamma.
    """
    W = 1.0 / sig2
    XtW = X.T * W
    A = XtW @ X + xp.diag(prec0)
    gamma = xp.linalg.solve(A, XtW @ ystar + prec0 * mu0)
    r = ystar - X @ gamma
    d = gamma - mu0
    nll = 0.5 * xp.sum(r * r * W) + 0.5 * xp.sum(prec0 * d * d) + 0.5 * xp.sum(xp.log(2 * np.pi * sig2))
    corr = -0.5 * xp.linalg.slogdet(A)[1] + 0.5 * xp.sum(xp.log(prec0))
    return gamma, A, nll, corr, r


class LinearBlock:
    """Fast Gaussian marginalisation of gamma exploiting its structure.

    Every point of group g has the same design row, and each calibration offset delta_g acts on
    one group only. With per-group sums ``w_g = sum W_i`` and ``s_g = sum W_i y_i``, the offsets are
    eliminated analytically (their precision block is diagonal), leaving a small system for
    ``a = (ln D, ln p_V, colours)``:

        S = G_a^T diag(w P / (w + P)) G_a + diag(P_a),   rhs = G_a^T (s P / (w + P)) + P_a mu_a,
        a = S^-1 rhs,   delta = (s - w G_a a) / (w + P),   ln det A = ln det S + sum ln(w + P).

    The cost is O(N + n_groups k^2 + k^3) with k = 2 + n_colours, instead of O(N m^2 + m^3) with
    m = k + n_groups: what makes data sets with hundreds of station/band groups (all MPC
    photometry of a numbered asteroid) practical.

    With ``method='dense'`` the same quantities come from `gls` on the full design matrix
    (O(N m^2 + m^3)): the reference implementation, and a fallback for experiments that break the
    grouped structure.

    Parameters
    ----------
    spec : AbsSpec
    band_idx : array_like
        Group index of every point.
    method : {'grouped', 'dense'}
    """

    def __init__(self, spec, band_idx, method="grouped"):
        self.method = check_solver(method)
        self.gidx = np.asarray(band_idx, int)
        self.ng = len(spec.groups)
        G = spec.design(np.arange(self.ng))
        self.ka = G.shape[1] - self.ng
        self.Ga = G[:, :self.ka]
        mu0, prec0 = spec.prior()
        self.mu_a, self.P_a, self.P_d = mu0[:self.ka], prec0[:self.ka], prec0[self.ka:]
        self.m = G.shape[1]
        if self.method == "dense":
            self.X = G[self.gidx]
            self.mu0, self.prec0 = mu0, prec0

    def solve(self, xp, ystar, sig2, mu_shift=0.0, segsum=None, want_A=False):
        """As `gls` (same return values; ``A`` is None unless `want_A`).

        Parameters
        ----------
        segsum : callable, optional
            ``segsum(values) -> per-group sums``; default ``np.bincount`` (pass
            ``lambda v: jax.ops.segment_sum(v, gidx, num_segments=ng)`` under JAX).
        mu_shift : scalar
            Added to the prior mean of ln D (size prior of the other diameter kind).
        """
        if self.method == "dense":
            return self._solve_dense(xp, ystar, sig2, mu_shift, want_A)
        if segsum is None:
            segsum = lambda v: np.bincount(self.gidx, weights=v, minlength=self.ng)  # noqa: E731
        Ga = xp.asarray(self.Ga)
        P_a, P_d = xp.asarray(self.P_a), xp.asarray(self.P_d)
        mu_a = xp.asarray(self.mu_a)
        if xp is np:
            mu_a = mu_a.copy()
            mu_a[0] = mu_a[0] + mu_shift
        else:
            mu_a = mu_a.at[0].add(mu_shift)
        W = 1.0 / sig2
        w = segsum(W)
        sv = segsum(W * ystar)
        f = P_d / (w + P_d)
        S = (Ga.T * (w * f)) @ Ga + xp.diag(P_a)
        a = xp.linalg.solve(S, Ga.T @ (sv * f) + P_a * mu_a)
        d = (sv - w * (Ga @ a)) / (w + P_d)
        r = ystar - (Ga @ a + d)[self.gidx]
        da = a - mu_a
        nll = (0.5 * xp.sum(r * r * W) + 0.5 * xp.sum(P_a * da * da) + 0.5 * xp.sum(P_d * d * d)
               + 0.5 * xp.sum(xp.log(2 * np.pi * sig2)))
        logdetA = xp.linalg.slogdet(S)[1] + xp.sum(xp.log(w + P_d))
        corr = -0.5 * logdetA + 0.5 * (xp.sum(xp.log(P_a)) + xp.sum(xp.log(P_d)))
        gamma = xp.concatenate([a, d])
        A = None
        if want_A:
            Aaa = (Ga.T * w) @ Ga + xp.diag(P_a)
            Aad = Ga.T * w
            A = xp.concatenate([xp.concatenate([Aaa, Aad], 1),
                                xp.concatenate([Aad.T, xp.diag(w + P_d)], 1)], 0)
        return gamma, A, nll, corr, r

    def _solve_dense(self, xp, ystar, sig2, mu_shift, want_A):
        mu0 = xp.asarray(self.mu0) + mu_shift * xp.asarray(np.r_[1.0, np.zeros(self.m - 1)])
        gamma, A, nll, corr, r = gls(xp, xp.asarray(self.X), ystar, sig2, mu0, xp.asarray(self.prec0))
        return gamma, (A if want_A else None), nll, corr, r


def offsets_and_slope(xp, y, W, alpha, segsum, gidx=None):
    """Weighted least squares of free group offsets and one common phase slope (relative mode).

    Same solution as solving the normal equations of ``X = [one-hot(group), alpha]``, but the
    offsets are eliminated analytically. With per-group weights ``w_g = sum W`` and weighted means
    ``abar_g``, ``ybar_g`` of alpha and y, the slope is the within-group regression

        slope = sum W (alpha - abar_g)(y - ybar_g) / sum W (alpha - abar_g)^2,

    and ``o_g = ybar_g - abar_g slope``. The sums are formed from centred values (two passes), which
    avoids the cancellation of the one-pass form ``sum W alpha^2 - sum a_g^2 / w_g`` when alpha
    hardly varies within the groups. O(N + n_groups) instead of O(N m^2 + m^3).

    Parameters
    ----------
    segsum : callable
        ``segsum(values) -> per-group sums``.
    gidx : array, optional
        Group index of every point, used for the centring; without it the one-pass form is used.

    Returns
    -------
    beta : array
        Offsets per group, then the slope.
    logdet : scalar
        ``ln det(X^T W X) = sum ln w_g + ln sum W (alpha - abar_g)^2``.
    """
    w = segsum(W)
    abar = segsum(W * alpha) / w
    ybar = segsum(W * y) / w
    if gidx is None:
        den = xp.sum(W * alpha * alpha) - xp.sum(w * abar * abar)
        num = xp.sum(W * alpha * y) - xp.sum(w * abar * ybar)
    else:
        da = alpha - abar[gidx]
        dy = y - ybar[gidx]
        den = xp.sum(W * da * da)
        num = xp.sum(W * da * dy)
    slope = num / den
    off = ybar - abar * slope
    return xp.concatenate([off, xp.reshape(slope, (1,))]), xp.sum(xp.log(w)) + xp.log(den)


def offsets_and_slope_dense(xp, X, y, W):
    """Dense reference of `offsets_and_slope`: normal equations of ``X = [one-hot(group), alpha]``.

    Returns
    -------
    beta : array
        Offsets per group, then the slope.
    logdet : scalar
        ``ln det(X^T W X)``.
    """
    XtW = X.T * W
    A = XtW @ X
    return xp.linalg.solve(A, XtW @ y), xp.linalg.slogdet(A)[1]


LINEAR_SOLVERS = ("grouped", "dense")


def check_solver(method):
    """Validate a linear-solver name (None: ``'grouped'``)."""
    method = "grouped" if method is None else str(method)
    if method not in LINEAR_SOLVERS:
        raise ValueError(f"linear solver must be one of {LINEAR_SOLVERS}, not {method!r}")
    return method


def add_solver_argument(p):
    """``--linear-solver`` of the inversion scripts."""
    p.add_argument("--linear-solver", choices=LINEAR_SOLVERS, default="grouped",
                   help="marginalisation of the offsets, colours, size and albedo: 'grouped' eliminates the "
                        "per-group offsets from group sums (fast, default); 'dense' solves the full normal "
                        "equations (reference; slow with hundreds of station/band groups).")


def size_mean_shift(spec_kind, model_kind, ln_k):
    """Shift of the ln D prior mean from the prior's kind to the model's kind, given
    ``ln_k = ln(D_eff / D_vol)`` of the current shape."""
    if spec_kind == model_kind or spec_kind not in ("eff", "vol"):
        return 0.0
    return ln_k if (spec_kind == "vol" and model_kind == "eff") else -ln_k


def derived(gamma, model_kind, ln_k=0.0):
    """Physical quantities from linear parameters.

    Parameters
    ----------
    gamma : ndarray
        (..., m) draws or a single vector.
    model_kind : {'eff', 'vol'}
        Diameter definition of the model (layer).
    ln_k : float or ndarray
        ``ln(D_eff / D_vol)`` of the shape(s).

    Returns
    -------
    dict
        ``D_eff_km``, ``D_vol_km``, ``pV``, ``H_V`` (of the model's equivalent sphere) and ``H_V_eff``
        (of the area-equivalent sphere, comparable with catalogue H for convex shapes).
    """
    g = np.asarray(gamma, float)
    lnD, lnp = g[..., 0], g[..., 1]
    if model_kind == "eff":
        lnD_eff, lnD_vol = lnD, lnD - ln_k
    else:
        lnD_eff, lnD_vol = lnD + ln_k, lnD
    H = ph.K0_H + C_LND * lnD + C_LNP * lnp
    H_eff = ph.K0_H + C_LND * lnD_eff + C_LNP * lnp
    return dict(D_eff_km=np.exp(lnD_eff), D_vol_km=np.exp(lnD_vol), pV=np.exp(lnp), H_V=H, H_V_eff=H_eff)


def draw_gamma(rng, gamma, A, n=1):
    """Draws from N(gamma, A^-1)."""
    L = np.linalg.cholesky(np.linalg.inv(0.5 * (A + A.T)))
    return gamma + rng.standard_normal((n, len(gamma))) @ L.T


def summarise(draws, spec, model_kind):
    """Percentiles (16, 50, 84) of the physical quantities from (n, m) gamma draws plus ln_k."""
    q = lambda v: [float(x) for x in np.nanpercentile(np.asarray(v, float), [16, 50, 84])]
    g, lnk = draws
    d = derived(g, model_kind, lnk)
    out = {k: q(v) for k, v in d.items()}
    cb = spec.colour_bands()
    out["colours"] = {b: q(g[:, 2 + i]) for i, b in enumerate(cb)}
    out["calibration_offsets"] = {grp["label"]: q(g[:, 2 + len(cb) + j]) for j, grp in enumerate(spec.groups)
                                  if grp["calib_sd"] is not None}
    out["D_eff_over_D_vol"] = q(np.exp(lnk))
    out["model_diameter_kind"] = model_kind
    return out
