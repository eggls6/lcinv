"""Diagnostic for a second period in the photometry: tumbling, binarity or a wrong period.

lcinv models rotation about one fixed axis with one period. A tumbling (non-principal-axis,
NPA) rotator has two fundamental frequencies, and its lightcurve is a two-dimensional Fourier
series with terms at the combination frequencies ``j f1 + k f2`` (Kaasalainen 2001; Pravec et
al. 2005). A binary with mutual events, or a second object in the aperture, adds an independent
periodic signal instead: harmonics of ``f2`` alone, without combination terms.

`check` tests the data for both, after the period search has fixed ``P1``:

1. **Data window.** Detecting a second period needs dense, nearly continuous photometry, and the
   frequency grid must resolve the time span. By default the apparition with the most points is
   used (observations further apart than `gap_days` start a new apparition).
2. **Second-period scan.** The residuals of the multiband Fourier fit at ``P1`` (group offsets,
   phase slope, ``K1`` harmonics) are searched for a period ``P2`` with ``K2`` harmonics on a grid
   spaced ``1 / (oversample T)``. Frequencies within two grid steps of ``j f1 / 2`` are skipped:
   they are harmonics or the half-frequency alias of the main period.
3. **Model comparison at P2**, all with group-centred weighted least squares (exactly the group
   offsets of the period search):

   * ``single``: harmonics of ``f1`` (the period-search model);
   * ``additive``: plus harmonics of the strongest residual frequency ``fb`` (``2 K2``
     coefficients and the frequency);
   * ``2D``: harmonics of a fundamental ``f2`` plus the combination terms ``j f1 +- k f2`` with
     ``j, k >= 1`` and ``j + k <= order``. The strongest line of a tumbler is often itself a
     combination, so ``f2`` is chosen among ``fb`` and ``|fb - j f1| / k`` (``k = 1, 2``) as the
     candidate whose 2D model fits best.

   The chi-squares are rescaled by the reduced chi-square of the simpler model, so
   underestimated errors do not make every extra term significant, and compared with a BIC that
   also charges the search over ``n_trials`` frequencies:

       dBIC_add   = (chi2_single - chi2_add(fb)) / s1^2 - (2 K2 + 1) ln N - 2 ln n_trials
       dBIC_cross = (chi2_add(fb) - chi2_2D(f2)) / s_add^2 - n_cross ln N - 2 ln n_candidates

   A binary's second signal is fitted as well by the additive model, so the combination terms
   gain nothing; a tumbler's lines at several combination frequencies are only fitted by the 2D
   model.

4. **Verdict**: ``none`` (no significant second period: ``dBIC_add < threshold``),
   ``tumbling`` (a second period that needs the combination terms: ``dBIC_cross >= threshold``)
   or ``second_period`` (an independent second period: a binary, a blend, or the main period is
   wrong). The default threshold is 10 ("very strong" on the Kass & Raftery scale).

This is a screening test, not a tumbling model. A tumbler with a very small second-period
signal, or data too sparse to phase two periods, will pass as ``none``; a ``tumbling`` verdict
says that a single-axis model is inadequate and the shape and pole should not be trusted, not
that the NPA state has been determined.
"""
import numpy as np

from lcinv import period as per

#: Default significance threshold for dBIC.
THRESHOLD = 10.0


def densest_window(t, gap_days=60.0):
    """Mask of the apparition with the most points (gaps longer than `gap_days` split them)."""
    t = np.asarray(t, float)
    o = np.argsort(t)
    cut = np.where(np.diff(t[o]) > gap_days)[0] + 1
    parts = np.split(o, cut)
    best = max(parts, key=len)
    m = np.zeros(len(t), bool)
    m[best] = True
    return m


class _Centred:
    """Weighted least squares with a free offset per group, by group centring (points sorted)."""

    def __init__(self, y, W, g):
        g = np.asarray(g, int)
        self.order = np.argsort(g, kind="stable")
        self.g = g[self.order]
        self.W = np.asarray(W, float)[self.order]
        _, self.starts, self.counts = np.unique(self.g, return_index=True, return_counts=True)
        self.wseg = np.add.reduceat(self.W, self.starts)
        self.yc = self.centre(np.asarray(y, float)[self.order])
        self.yWy = float(np.sum(self.W * self.yc ** 2))
        self.n_groups = len(self.starts)

    def centre(self, X):
        mu = np.add.reduceat(X * self.W, self.starts, axis=-1) / self.wseg
        return X - np.repeat(mu, self.counts, axis=-1)

    def fit(self, X):
        """chi2 and coefficients for columns X (p, N) in the original point order."""
        Xc = self.centre(np.asarray(X, float)[:, self.order])
        XW = Xc * self.W
        A = XW @ Xc.T
        r = XW @ self.yc
        beta = np.linalg.lstsq(A, r, rcond=None)[0]
        return float(self.yWy - beta @ r), beta


def _harmonics(t, f, K):
    """cos/sin columns of k f for k = 1..K (f in cycles per day)."""
    cols = []
    for k in range(1, K + 1):
        ph = 2 * np.pi * k * f * t
        cols += [np.cos(ph), np.sin(ph)]
    return cols


def _cross(t, f1, f2, order):
    """cos/sin columns of j f1 + k f2 and j f1 - k f2 for j, k >= 1, j + k <= order."""
    cols, n = [], 0
    for j in range(1, order):
        for k in range(1, order - j + 1):
            for s in (1, -1):
                ph = 2 * np.pi * (j * f1 + s * k * f2) * t
                cols += [np.cos(ph), np.sin(ph)]
                n += 2
    return cols, n


def _excluded(freqs, f1, df, K1, width=2.0):
    """Frequencies within `width` grid steps of j f1 / 2 (j = 1 .. 2 K1)."""
    bad = np.zeros(len(freqs), bool)
    for j in range(1, 2 * K1 + 1):
        bad |= np.abs(freqs - 0.5 * j * f1) <= width * df
    return bad


def _commensurate(P1, P2, max_n=4, tol=0.01):
    """``'n:m'`` if P2/P1 is close to a small-integer ratio, else None."""
    r = P2 / P1
    for n in range(1, max_n + 1):
        for m in range(1, max_n + 1):
            if abs(r - n / m) <= tol * r:
                return f"{n}:{m}"
    return None


def check(t, mag, sig, band_idx, alpha, P1_h, K1=6, K2=4, order=4, pmin_h=None, pmax_h=None,
          oversample=5, gap_days=60.0, window="densest", threshold=THRESHOLD, max_trials=400000,
          method="grouped", device="cpu"):
    """Test the photometry for a second period and for tumbling (module docstring).

    Parameters
    ----------
    t, mag, sig, band_idx, alpha
        Data as in `lcinv.period.fit_fourier` (``t`` in JD, ``sig`` the total errors).
    P1_h : float
        Main (single-axis) period [h].
    K1, K2 : int
        Harmonics of the main and of the second period.
    order : int
        Highest ``j + k`` of the combination terms.
    pmin_h, pmax_h : float, optional
        Range of the second period [h]. Defaults: `pmin_h` = min(1 h, P1 / 2), so fast rotators
        are covered; `pmax_h` = half the time span of the window.
    oversample : float
        Frequency grid spacing ``1 / (oversample T)``.
    gap_days : float
        Gap that separates apparitions.
    window : {'densest', 'all'}
        Data used: the apparition with the most points, or everything.
    threshold : float
        dBIC for "significant".
    max_trials : int
        Largest frequency grid; a coarser grid is used (and reported) above it.
    method, device : str
        Period-search method and device (`lcinv.period.chi2_scan`).

    Returns
    -------
    dict
        ``verdict`` (``'none'``, ``'second_period'``, ``'tumbling'`` or ``'not_tested'``),
        ``message``; ``P1_h``, ``P2_h``, ``dBIC_add``, ``dBIC_cross``, ``rms_single``,
        ``rms_add``, ``rms_2d`` [mag], ``amp2`` (peak-to-peak of the strongest residual component
        [mag]), ``P2_alternatives_h`` (for ``tumbling``: periods of ``|f2 +- j f1|``, ``j = 1, 2``,
        which generate the same combination frequencies; the data alone cannot always tell them
        apart),
        ``commensurate``, ``n_points``, ``window_days``, ``n_trials``; and ``scan``
        (``P_h``, ``chi2``) for the figure.
    """
    t = np.asarray(t, float)
    m = densest_window(t, gap_days) if window == "densest" else np.ones(len(t), bool)
    t, y, s, g, a = t[m], np.asarray(mag, float)[m], np.asarray(sig, float)[m], np.asarray(band_idx)[m], \
        np.asarray(alpha, float)[m]
    g = np.unique(g, return_inverse=True)[1]
    N = len(t)
    T = float(t.max() - t.min()) if N else 0.0
    out = dict(P1_h=float(P1_h), n_points=int(N), window_days=T, window=window, K1=K1, K2=K2, order=order,
               threshold=threshold, P2_h=None, dBIC_add=None, dBIC_cross=None, scan=None)
    p_single = g.max() + 2 + 2 * K1 if N else 0
    if N < p_single + 2 * K2 + 10 or T * 24.0 < 2 * P1_h:
        out.update(verdict="not_tested",
                   message=f"too few points or too short a window ({N} points over {T:.1f} d) for a second period")
        return out
    t0 = float(np.mean(t))
    tt = t - t0
    W = 1.0 / s ** 2
    f1 = 24.0 / P1_h
    C = _Centred(y, W, g)
    X1 = np.array([a] + _harmonics(tt, f1, K1))
    chi1, b1 = C.fit(X1)
    nu1 = N - C.n_groups - X1.shape[0]
    s1 = chi1 / nu1
    # residuals in the original order (offsets included)
    resid = np.empty(N)
    Xs = X1[:, C.order]
    Xc = C.centre(Xs)
    resid[C.order] = C.yc - b1 @ Xc

    pmax_h = 0.5 * T * 24.0 if pmax_h is None else float(pmax_h)
    pmin_h = min(1.0, 0.5 * P1_h) if pmin_h is None else float(pmin_h)
    if not 0 < pmin_h < pmax_h:
        out.update(verdict="not_tested", message=f"empty second-period range ({pmin_h:g} to {pmax_h:g} h)")
        return out
    fmin, fmax = 24.0 / pmax_h, 24.0 / pmin_h
    df = 1.0 / (oversample * T)
    n_trials = int((fmax - fmin) / df)
    coarse = n_trials > max_trials
    if coarse:
        df = (fmax - fmin) / max_trials
        n_trials = max_trials
    freqs = np.arange(fmin, fmax, df)
    keep = ~_excluded(freqs, f1, df, K1)
    freqs = freqs[keep]
    c2, _ = per.chi2_scan(t, resid, s, g, np.zeros(N), 24.0 / freqs, K=K2, t0=t0, method=method, device=device)
    i = int(np.argmin(c2))

    def refine(f0, model):
        best = (np.inf, None, None)
        for f in f0 + np.linspace(-df, df, 41):
            if f <= 0:
                continue
            c, b = C.fit(model(f))
            if c < best[0]:
                best = (c, f, b)
        return best

    # the 2D model must leave degrees of freedom: lower the combination order if needed
    n_free = N - C.n_groups - (1 + 2 * K1 + 2 * K2)
    if n_free - 1 < 5:
        out.update(verdict="not_tested",
                   message=f"too few points ({N}) for a second period with {K1} + {K2} harmonics")
        return out
    order_used = order
    while order_used >= 2 and n_free - _cross(tt[:1], f1, f1, order_used)[1] < 5:
        order_used -= 1
    out["order"] = order_used
    single = [a] + _harmonics(tt, f1, K1)
    add_cols = lambda f: np.array(single + _harmonics(tt, f, K2))                     # noqa: E731
    two_d = lambda f: np.array(single + _harmonics(tt, f, K2) + _cross(tt, f1, f, order_used)[0])  # noqa: E731
    # the strongest residual line, with the additive model
    chi_add, fb, b_add = refine(freqs[i], add_cols)
    # harmonics of fb/k include fb, so a subharmonic fits as well: prefer the highest k * fb that
    # fits as well as fb (within 2 in rescaled chi2)
    for k in range(K2, 1, -1):
        f = k * fb
        if f <= fmax and not _excluded(np.array([f]), f1, df, K1)[0]:
            ck = refine(f, add_cols)
            if (ck[0] - chi_add) / s1 < 2.0:
                chi_add, fb, b_add = ck
                break
    nu_add = nu1 - 2 * K2 - 1
    s_add = chi_add / nu_add
    # the strongest line of a tumbler is often a combination j f1 + k f2: try the fundamentals
    # it implies, |fb - j f1| / k, and keep the one whose 2D model fits best
    testable = order_used >= 2
    cands = {(fb, 1)} if testable else set()
    for j in range(0, 2 * K1 + 1):
        for k in (1, 2):
            f = abs(fb - j * f1) / k
            if fmin <= f <= fmax and not _excluded(np.array([f]), f1, df, K1)[0]:
                cands.add((f, k))
    fits = [(refine(f, two_d), k) for f, k in sorted(cands)]
    if not testable:
        fits = [((chi_add, fb, None), 1)]
    (chi_2d, f2, _), _k = min(fits, key=lambda x: x[0][0])
    # f2/2 nests f2 (its harmonics and combinations include those of f2): prefer the k = 1
    # candidate unless halving the frequency improves the fit significantly
    k1 = [x for x in fits if x[1] == 1]
    if _k == 2 and k1:
        (c1_, f1_, _), _ = min(k1, key=lambda x: x[0][0])
        if (c1_ - chi_2d) / s_add < threshold:
            chi_2d, f2 = c1_, f1_
    n_cross = _cross(tt, f1, f2, order_used)[1] if testable else 0
    lnN = np.log(N)
    dBIC_add = (chi1 - chi_add) / s1 - (2 * K2 + 1) * lnN - 2 * np.log(max(n_trials, 1))
    dBIC_cross = ((chi_add - chi_2d) / s_add - n_cross * lnN - 2 * np.log(len(cands))) if testable else None
    comp2 = b_add[-2 * K2:] @ np.array(_harmonics(np.linspace(0, 1 / fb, 400), fb, K2))
    tumb = testable and dBIC_cross >= threshold
    P2 = 24.0 / (f2 if tumb else fb)
    # the combination lattice of (f1, f2) is also generated by (f1, |f2 - j f1|): equivalent choices
    alt = sorted({round(24.0 / abs(24.0 / P2 + s * j * f1), 6) for j in (1, 2) for s in (1, -1)
                  if abs(24.0 / P2 + s * j * f1) > fmin}) if tumb else []
    wsum = W.sum()
    out.update(P2_h=float(P2), dBIC_add=float(dBIC_add),
               dBIC_cross=None if dBIC_cross is None else float(dBIC_cross),
               rms_single=float(np.sqrt(max(chi1, 0.0) / wsum)), rms_add=float(np.sqrt(max(chi_add, 0.0) / wsum)),
               rms_2d=float(np.sqrt(max(chi_2d, 0.0) / wsum)) if testable else None, red_chi2_single=float(s1),
               amp2=float(comp2.max() - comp2.min()), commensurate=_commensurate(P1_h, P2),
               P2_alternatives_h=alt,
               n_trials=int(n_trials), df_per_day=float(df), pmin_h=pmin_h, pmax_h=pmax_h,
               grid_coarsened=bool(coarse),
               scan=dict(P_h=(24.0 / freqs).tolist(), chi2=c2.tolist()))
    if dBIC_add < threshold:
        out.update(verdict="none", message=f"no significant second period (best P2 = {P2:.4g} h, "
                                           f"dBIC {dBIC_add:.1f} < {threshold:g})")
    elif tumb:
        out.update(verdict="tumbling",
                   message=f"second period P2 = {P2:.5g} h with combination frequencies (dBIC {dBIC_add:.0f}, "
                           f"cross terms {dBIC_cross:.0f}; equivalent: "
                           + ", ".join(f"{x:.5g} h" for x in alt[:4])
                           + "): possible non-principal-axis rotation; a single-axis shape and pole are not reliable")
    else:
        how = (f"no combination terms needed, dBIC {dBIC_cross:.1f}" if testable
               else "too few points to test combination terms, so tumbling is not excluded")
        out.update(verdict="second_period",
                   message=f"independent second period P2 = {P2:.5g} h (dBIC {dBIC_add:.0f}; {how}): possibly a "
                           "binary with mutual events, a blend, or the main period is wrong")
    if out.get("commensurate") and out["verdict"] != "none":
        out["message"] += f"; P2/P1 is close to {out['commensurate']}, which may also mean an alias"
    if coarse:
        out["message"] += (f"; the frequency grid was coarsened to {max_trials} trials (narrow the range with "
                           "--tumbling-pmin/--tumbling-pmax for full resolution)")
    return out


def format_check(c):
    """Lines for the run log."""
    if c["verdict"] == "not_tested":
        return f"second period / tumbling: not tested ({c['message']})"
    s = (f"second period / tumbling ({c['n_points']} points over {c['window_days']:.0f} d): "
         f"{c['verdict']}; {c['message']}; rms {1e3 * c['rms_single']:.1f} -> {1e3 * c['rms_add']:.1f} mmag (+P2)")
    if c.get("rms_2d") is not None:
        s += f" -> {1e3 * c['rms_2d']:.1f} mmag (+ combinations)"
    if c["verdict"] in ("tumbling", "second_period"):
        s = "WARNING: " + s
    return s


def plot(path, c):
    """Residual periodogram of the second-period scan."""
    if not c.get("scan"):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = np.asarray(c["scan"]["P_h"])
    chi2 = np.asarray(c["scan"]["chi2"])
    o = np.argsort(P)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(P[o], chi2[o] / np.median(chi2), lw=0.7, color="0.2")
    ax.set_xscale("log")
    for fac in (0.5, 2.0):
        ax.axvline(c["P1_h"] * fac, color="C0", ls=":", lw=0.8)
    ax.axvline(c["P1_h"], color="C0", lw=1, label=f"P1 = {c['P1_h']:.5g} h (dotted: P1/2, 2 P1)")
    if c.get("P2_h"):
        ax.axvline(c["P2_h"], color="C3", lw=1, label=f"P2 = {c['P2_h']:.5g} h ({c['verdict']})")
    ax.set_xlabel("second period [h]")
    ax.set_ylabel("residual chi2 / median")
    ax.set_title("Second-period scan of the residuals at P1")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
