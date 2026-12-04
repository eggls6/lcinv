"""Absolute photometry: the H, G1, G2 phase function, the sphere normalisation of the shape term,
photometric bands and colours, and population priors.

Model of a reduced magnitude (absolute mode, ``--absolute``)::

    m_i = H_V + C_b(i) + delta_g(i) - 2.5 log10 Phi(alpha_i; G1, G2) - 2.5 log10 K_i

* ``H_V`` is the V-band absolute magnitude of the *equivalent sphere* of the shape model
  (area-equivalent in the global layer, volume-equivalent in the hybrid layer), so
  ``D = 1329 km / sqrt(p_V) * 10^(-H_V / 5)`` holds exactly for that diameter.
* ``C_b`` is the colour ``m_b - V`` of the asteroid in band b, ``delta_g`` the calibration error of
  photometric group g (station and band).
* ``Phi`` is the IAU H, G1, G2 phase function (Muinonen et al. 2010) with the parameter domain of
  Oszkiewicz et al. (2026).
* ``K_i = L_i / L_sphere(alpha_i)`` is the shape term: the disk-integrated brightness of the
  normalised shape divided by that of the unit sphere under the *same* scattering law and at the
  same phase angle. For a sphere K = 1 at every phase angle, so the phase darkening of the
  Lommel-Seeliger + Lambert law is not counted on top of Phi: Phi carries all of the phase
  dependence of the equivalent sphere, K only what the shape adds (or removes) to it.

The basis functions of Phi are evaluated once per data point in NumPy (phase angles are data);
only the linear combination with G1, G2 enters the JAX models.
"""
import numpy as np

LN10 = np.log(10.0)
#: ``5 log10(1329 km)``: ``H = K0 - 5 log10(D / km) - 2.5 log10(p_V)``
K0_H = 5.0 * np.log10(1329.0)


# ----------------------------------------------------------------------------- H, D, p_V
def H_from_D_p(D_km, p_V):
    """Absolute magnitude of a sphere of diameter `D_km` and geometric albedo `p_V`."""
    return K0_H - 5.0 * np.log10(D_km) - 2.5 * np.log10(p_V)


def D_from_H_p(H, p_V):
    """Diameter [km] of a sphere with absolute magnitude `H` and geometric albedo `p_V`."""
    return 1329.0 / np.sqrt(p_V) * 10.0 ** (-0.2 * np.asarray(H, float))


# ----------------------------------------------------------------------------- HG1G2 basis
class _Spline:
    """Cubic spline through nodes with given end slopes, linear outside (Muinonen et al. 2010;
    the same construction as ``sbpy.photometry.iau``)."""

    def __init__(self, x, y, dy):
        x, y = np.asarray(x, float), np.asarray(y, float)
        n = len(y)
        h = np.diff(x)
        r = np.diff(y) / h
        B = np.zeros((n - 2, n))
        C = np.zeros(n - 2)
        for i in range(n - 2):
            k = i + 1
            B[i, i:i + 3] = [h[k], 2 * (h[k - 1] + h[k]), h[k - 1]]
            C[i] = 3 * (r[k - 1] * h[k] + r[k] * h[k - 1])
        C[0] -= dy[0] * B[0, 0]
        C[-1] -= dy[1] * B[-1, -1]
        d = np.r_[dy[0], np.linalg.solve(B[:, 1:n - 1], C), dy[1]]
        self.x, self.y, self.dy = x, y, np.asarray(dy, float)
        self.c = np.c_[y[:-1], d[:-1], (3 * r - 2 * d[:-1] - d[1:]) / h, (-2 * r + d[:-1] + d[1:]) / h ** 2]

    def __call__(self, a):
        a = np.asarray(a, float)
        out = np.empty_like(a)
        lo, hi = a < self.x[0], a >= self.x[-1]
        out[lo] = self.y[0] + (a[lo] - self.x[0]) * self.dy[0]
        out[hi] = self.y[-1] + (a[hi] - self.x[-1]) * self.dy[1]
        mid = ~(lo | hi)
        j = np.clip(np.searchsorted(self.x, a[mid], side="right") - 1, 0, len(self.x) - 2)
        u = a[mid] - self.x[j]
        c = self.c[j]
        out[mid] = c[:, 0] + u * (c[:, 1] + u * (c[:, 2] + u * c[:, 3]))
        return np.clip(out, 0.0, None)


_PHI1 = _Spline(np.deg2rad([7.5, 30., 60, 90, 120, 150]),
                [7.5e-1, 3.3486016e-1, 1.3410560e-1, 5.1104756e-2, 2.1465687e-2, 3.6396989e-3],
                [-1.9098593, -9.1328612e-2])
_PHI2 = _Spline(np.deg2rad([7.5, 30., 60, 90, 120, 150]),
                [9.25e-1, 6.2884169e-1, 3.1755495e-1, 1.2716367e-1, 2.2373903e-2, 1.6505689e-4],
                [-5.7295780e-1, -8.6573138e-8])
_PHI3 = _Spline(np.deg2rad([0.0, 0.3, 1., 2., 4., 8., 12., 20., 30.]),
                [1., 8.3381185e-1, 5.7735424e-1, 4.2144772e-1, 2.3174230e-1, 1.0348178e-1,
                 6.1733473e-2, 1.6107006e-2, 0.], [-1.0630097, 0])


def hg1g2_basis(alpha_deg):
    """Basis functions ``(phi1, phi2, phi3)`` of the H, G1, G2 system at phase angles [deg].

    Returns
    -------
    ndarray
        Shape (N, 3).
    """
    a = np.radians(np.atleast_1d(np.asarray(alpha_deg, float)))
    return np.c_[_PHI1(a), _PHI2(a), _PHI3(a)]


def hg1g2_phi(basis, G1, G2, xp=np):
    """``Phi = G1 phi1 + G2 phi2 + (1 - G1 - G2) phi3`` (floored at 1e-9); `xp` is numpy or
    jax.numpy."""
    phi = G1 * basis[:, 0] + G2 * basis[:, 1] + (1.0 - G1 - G2) * basis[:, 2]
    return xp.maximum(phi, 1e-9)


# ----------------------------------------------------------------------------- G1, G2 domain
#: Oszkiewicz et al. (2026) domain, as adopted by SOCCA (Xenos et al. 2026, eqs. 4a-4e):
#: G1 >= -0.429, G2 <= 1.429, G2 >= -0.4 G1, G2 >= -3.9038 G1 - 0.2445,
#: G2 <= -0.9635 G1 + 1.0157. The feasible G1 range follows as [-0.429, 1.0157/0.5635].
G1_MIN = -0.429
G1_MAX = 1.0157 / (1.0 - 0.4365)          # where -0.4 G1 meets -0.9635 G1 + 1.0157
G2_MAX = 1.429


def g2_bounds(G1, xp=np):
    """Lower and upper bound of G2 at given G1 (Oszkiewicz et al. 2026)."""
    lo = xp.maximum(-0.4 * G1, -3.9038 * G1 - 0.2445)
    hi = xp.minimum(G2_MAX, -0.9635 * G1 + 1.0157)
    return lo, hi


def in_domain(G1, G2, margin=0.0):
    """True where (G1, G2) lies inside the domain (with an optional margin)."""
    lo, hi = g2_bounds(np.asarray(G1, float))
    return (G1 >= G1_MIN + margin) & (G1 <= G1_MAX - margin) & (G2 >= lo + margin) & (G2 <= hi - margin)


def _sig(u, xp):
    return 1.0 / (1.0 + xp.exp(-u))


def g_from_u(u1, u2, xp=np):
    """Constrained (G1, G2) from unconstrained latent values (logistic maps, triangular)."""
    s1 = _sig(u1, xp)
    G1 = G1_MIN + (G1_MAX - G1_MIN) * s1
    lo, hi = g2_bounds(G1, xp)
    s2 = _sig(u2, xp)
    G2 = lo + (hi - lo) * s2
    return G1, G2


def u_from_g(G1, G2):
    """Inverse of `g_from_u` (NumPy); points outside the domain are moved just inside."""
    eps = 1e-6
    s1 = np.clip((np.asarray(G1, float) - G1_MIN) / (G1_MAX - G1_MIN), eps, 1 - eps)
    G1c = G1_MIN + (G1_MAX - G1_MIN) * s1
    lo, hi = g2_bounds(G1c)
    s2 = np.clip((np.asarray(G2, float) - lo) / np.maximum(hi - lo, 1e-12), eps, 1 - eps)
    return np.log(s1 / (1 - s1)), np.log(s2 / (1 - s2))


def log_jacobian_u(u1, u2, xp=np):
    """``ln |d(G1, G2) / d(u1, u2)|`` of `g_from_u` (triangular, so a product of diagonals)."""
    s1, s2 = _sig(u1, xp), _sig(u2, xp)
    G1 = G1_MIN + (G1_MAX - G1_MIN) * s1
    lo, hi = g2_bounds(G1, xp)
    return (xp.log(G1_MAX - G1_MIN) + xp.log(s1) + xp.log1p(-s1)
            + xp.log(xp.maximum(hi - lo, 1e-12)) + xp.log(s2) + xp.log1p(-s2))


def g_logprior_u(u1, u2, mu, sd, xp=np):
    """Log prior density of the latent (u1, u2) for a Gaussian prior on (G1, G2) truncated to the
    domain: ``ln N(G1; mu1, sd1) + ln N(G2; mu2, sd2) + ln |J|`` (the truncation constant is
    omitted; it does not depend on the data)."""
    G1, G2 = g_from_u(u1, u2, xp)
    z1, z2 = (G1 - mu[0]) / sd[0], (G2 - mu[1]) / sd[1]
    return (-0.5 * (z1 * z1 + z2 * z2) - xp.log(2 * np.pi * sd[0] * sd[1])
            + log_jacobian_u(u1, u2, xp))


# ----------------------------------------------------------------------------- sphere normalisation
def sphere_lommel_seeliger(alpha_deg):
    """Disk-integrated ``int mu mu0 / (mu + mu0) dA`` over the lit, visible part of the unit
    sphere (analytic; pi/2 at opposition)."""
    a = np.radians(np.asarray(alpha_deg, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        f = 1.0 - np.sin(a / 2) * np.tan(a / 2) * np.log(1.0 / np.tan(a / 4))
    return 0.5 * np.pi * np.where(a < 1e-9, 1.0, f)


def sphere_lambert(alpha_deg):
    """Disk-integrated ``int mu mu0 dA`` over the lit, visible part of the unit sphere (analytic;
    2 pi / 3 at opposition)."""
    a = np.radians(np.asarray(alpha_deg, float))
    return 2.0 / 3.0 * (np.sin(a) + (np.pi - a) * np.cos(a))


def sphere_table(scatter_parts, normals, areas, alpha_grid=None, n_orient=48, seed=11):
    """Tabulated disk-integrated brightness of a discretised sphere, averaged over orientations.

    Used to normalise the shape term with the *same* discretisation as the model (facet set or
    mesh, limb smoothing), so that a sphere gives K = 1 up to sampling noise.

    Parameters
    ----------
    scatter_parts : callable
        ``(mu, mu0) -> (S_LS, S_L)`` arrays of the Lommel-Seeliger and Lambert parts per facet,
        including any limb smoothing the model applies.
    normals : ndarray
        Facet unit normals (F, 3).
    areas : ndarray
        Facet areas (F,) of the sphere at unit (area- or volume-equivalent) radius.
    alpha_grid : ndarray, optional
        Phase angles [deg]; default 0 to 180 in 0.25-degree steps.
    n_orient : int, optional
        Random orientations averaged over.

    Returns
    -------
    alpha_grid, T_LS, T_L : ndarray
        The brightness of the sphere is ``T_LS + c_L T_L`` at each phase angle.
    """
    if alpha_grid is None:
        alpha_grid = np.linspace(0.0, 180.0, 721)
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n_orient, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    a = np.radians(alpha_grid)
    es0 = np.c_[np.ones_like(a), np.zeros_like(a), np.zeros_like(a)]
    eo0 = np.c_[np.cos(a), np.sin(a), np.zeros_like(a)]
    T_LS = np.zeros(len(a))
    T_L = np.zeros(len(a))
    for w, x, y, z in q:
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        es, eo = es0 @ R.T, eo0 @ R.T
        mu0, mu = es @ normals.T, eo @ normals.T
        sl, sm = scatter_parts(mu, mu0)
        T_LS += sl @ areas
        T_L += sm @ areas
    return alpha_grid, T_LS / n_orient, T_L / n_orient


def ls_lambert_parts(mu, mu0):
    """``(S_LS, S_L)`` of ``S = mu mu0 [1 / (mu + mu0) + c_L]`` for a convex facet set: zero
    where unlit or invisible (NumPy)."""
    mu = np.clip(mu, 0.0, None)
    mu0 = np.clip(mu0, 0.0, None)
    p = mu * mu0
    return p / (mu + mu0 + 1e-12), p


# ----------------------------------------------------------------------------- bands and colours
#: Colour ``C_b = m_b - V`` of an average asteroid, from the band corrections to V used by the MPC,
#: JPL and NEOCC (Table 1 of Fröhlich et al., arXiv:2408.07474; V = m_band + correction), with the
#: standard deviation of the prior. Lower-case u, g, r, i, z, y, w are the SDSS-like survey bands
#: (also Pan-STARRS, ZTF, LSST); o and c are ATLAS; G is Gaia.
BAND_COLOUR = {
    "V": (0.0, 0.0), "v": (0.0, 0.0),
    "U": (1.30, 0.20), "B": (0.80, 0.10), "R": (-0.40, 0.10), "I": (-0.80, 0.15),
    "u": (1.50, 0.30), "g": (0.35, 0.10), "r": (-0.14, 0.08), "i": (-0.32, 0.10),
    "z": (-0.26, 0.15), "y": (-0.32, 0.20), "w": (0.13, 0.10),
    "o": (-0.33, 0.08), "c": (0.05, 0.08), "G": (-0.28, 0.08),
    "C": (-0.40, 0.30), "W": (-0.40, 0.30), "L": (-0.20, 0.30),
    "Y": (-0.70, 0.30), "J": (-1.20, 0.30), "H": (-1.40, 0.30), "K": (-1.70, 0.30),
    "?": (-0.80, 0.50),
}
_SURVEY_BANDS = set("ugrizywoc")


def canonical_band(code):
    """Canonical photometric band of an ADES/MPC band code.

    ``'V'`` -> ``'V'``; LSST ``'Lr'`` and Pan-STARRS ``'Pw'``-style codes (one upper-case
    prefix + a survey band) -> ``'r'``, ``'w'``; ATLAS ``'o'``, ``'c'``; Gaia ``'G'``; blank or
    unknown -> ``'?'``.
    """
    c = str(code or "").strip()
    if c in BAND_COLOUR:
        return c
    if len(c) == 2 and c[0].isupper() and c[1] in _SURVEY_BANDS:
        return c[1]
    if ":" in c:                                    # station-qualified group label
        return canonical_band(c.split(":", 1)[1])
    return "?"


def colour_prior(band):
    """``(mean, sd)`` of the colour ``C_b = m_b - V`` for a canonical band."""
    return BAND_COLOUR.get(band, BAND_COLOUR["?"])


# ----------------------------------------------------------------------------- calibration
#: Prior sd [mag] of the calibration error of one photometric group, by MPC station code.
#: Survey pipelines with Gaia/PS1-based calibration: a few hundredths; older surveys more.
#: ``None`` means uncalibrated (free offset), e.g. relative lightcurves.
STATION_CALIB = {
    "X05": 0.02,                                    # Vera C. Rubin Observatory (LSST)
    "258": 0.02,                                    # Gaia
    "T05": 0.04, "T07": 0.04, "T08": 0.04, "M22": 0.04, "W68": 0.04, "R17": 0.04,   # ATLAS
    "I41": 0.04,                                    # ZTF
    "F51": 0.04, "F52": 0.04,                       # Pan-STARRS
    "G96": 0.10, "703": 0.10, "E12": 0.10, "I52": 0.10, "V06": 0.10, "V00": 0.10,   # Catalina etc.
    "691": 0.15, "291": 0.15,                       # Spacewatch
    "C51": None,                                    # NEOWISE: thermal, not used in absolute mode
    "DAMIT": 0.20,                                  # DAMIT lightcurves flagged calibrated
}
DEFAULT_CALIB = 0.15
FREE_SD = 10.0                                      # "free" offset: proper but uninformative


#: Thermal-infrared stations whose magnitudes are not reflected light.
THERMAL_STATIONS = {"C51", "C52"}


def parse_calib_overrides(s):
    """``'X05=0.01,I41=0.05,DAMIT=free,*=0.2'`` -> dict (``free`` -> None)."""
    out = {}
    for part in (s or "").replace(";", ",").split(","):
        if not part.strip():
            continue
        k, v = part.split("=", 1)
        v = v.strip().lower()
        out[k.strip()] = None if v in ("free", "none", "inf") else float(v)
    return out


def calib_sd(station, overrides=None, relative=False):
    """Calibration prior sd [mag] of a group observed at `station` (None: free offset)."""
    ov = overrides or {}
    if station in ov:
        return ov[station]
    if relative:
        return ov.get("relative", None)
    if station in STATION_CALIB:
        return STATION_CALIB[station]
    return ov.get("*", DEFAULT_CALIB)


# ----------------------------------------------------------------------------- population priors
#: Per taxonomic complex: mean geometric albedo and its sd (Mahlke, Carry & Denneau 2021,
#: Table 1) and the (G1, G2) centre of the complex, averaged over the ATLAS c and o bands
#: (geometric centres of the 95 % contours, ibid. Table 2). The X complex has no albedo.
TAXONOMY = {
    "P": dict(pV=(0.05, 0.02), G=(0.815, 0.055)),
    "D": dict(pV=(0.06, 0.02), G=(0.745, 0.185)),
    "Ch": dict(pV=(0.06, 0.06), G=(0.765, 0.06)),
    "B": dict(pV=(0.08, 0.06), G=(0.795, 0.07)),
    "C": dict(pV=(0.09, 0.09), G=(0.825, 0.06)),
    "T": dict(pV=(0.12, 0.06), G=(0.59, 0.215)),
    "M": dict(pV=(0.15, 0.05), G=(0.13, 0.38)),
    "K": dict(pV=(0.18, 0.09), G=(0.12, 0.44)),
    "L": dict(pV=(0.19, 0.09), G=(0.11, 0.42)),
    "S": dict(pV=(0.26, 0.08), G=(0.06, 0.485)),
    "A": dict(pV=(0.28, 0.09), G=(0.175, 0.48)),
    "Q": dict(pV=(0.28, 0.11), G=(0.205, 0.48)),
    "V": dict(pV=(0.36, 0.11), G=(0.07, 0.57)),
    "E": dict(pV=(0.46, 0.16), G=(0.195, 0.465)),
    "X": dict(pV=None, G=(0.085, 0.485)),
}
_TAX_ALIASES = {"Cb": "C", "Cg": "C", "Cgh": "Ch", "Ch": "Ch", "Sa": "S", "Sq": "S", "Sr": "S", "Sv": "S",
                "Sk": "S", "Sl": "S", "Xc": "X", "Xe": "E", "Xk": "X", "Xn": "X", "Z": "D", "O": "S", "R": "S",
                "Ad": "A", "F": "B", "G": "C", "Xm": "M", "Xp": "P"}

#: Defaults without a taxonomy: albedo median 0.15 with sd(ln p_V) = 0.8 (covers 0.03-0.75 at
#: 2 sigma); (G1, G2) prior spanning the dark and bright clusters.
DEFAULT_PV = (np.log(0.15), 0.8)
DEFAULT_G = ((0.45, 0.30), (0.35, 0.20))
#: (G1, G2) prior width around a taxonomic centre (the 95 % contours are ~0.3 wide in G1).
TAX_G_SD = (0.20, 0.12)


def taxonomy_complex(cls):
    """Complex of a taxonomic class label (Bus-DeMeo, Tholen or Mahlke), or None."""
    if not cls:
        return None
    c = str(cls).strip()
    if c in TAXONOMY:
        return c
    if c in _TAX_ALIASES:
        return _TAX_ALIASES[c]
    if c[:2] in _TAX_ALIASES:
        return _TAX_ALIASES[c[:2]]
    return c[0].upper() if c[0].upper() in TAXONOMY else None


def lognormal_from_mean_sd(mean, sd):
    """``(mu, sigma)`` of ln x for a lognormal with the given mean and sd."""
    s2 = np.log1p((sd / mean) ** 2)
    return float(np.log(mean) - 0.5 * s2), float(np.sqrt(s2))


def taxonomy_priors(cls):
    """Albedo prior ``(mu_ln, sd_ln)`` and (G1, G2) prior ``((mu1, mu2), (sd1, sd2))`` of a
    taxonomic class; defaults where the class is unknown or has no albedo."""
    cx = taxonomy_complex(cls)
    if cx is None:
        return DEFAULT_PV, DEFAULT_G, None
    t = TAXONOMY[cx]
    pv = lognormal_from_mean_sd(*t["pV"]) if t["pV"] else DEFAULT_PV
    if t["pV"]:   # keep a floor: the complex sd is a population spread, individual albedos scatter more
        pv = (pv[0], max(pv[1], 0.3))
    return pv, (t["G"], TAX_G_SD), cx


# ----------------------------------------------------------------------------- ellipsoid helpers
def ellipsoid_area_volume(a, b, c, p=1.6075):
    """Surface area (Knud Thomsen approximation, < 1.1 % error) and volume of an ellipsoid."""
    ap, bp, cp = a ** p, b ** p, c ** p
    S = 4 * np.pi * ((ap * bp + ap * cp + bp * cp) / 3.0) ** (1.0 / p)
    return S, 4.0 / 3.0 * np.pi * a * b * c


def deff_over_dvol_ellipsoid(ab, bc, xp=np, p=1.6075):
    """``D_eff / D_vol`` of an ellipsoid with axis ratios a/b and b/c, where D_eff is the
    diameter of the sphere with the same mean projected area (S / 4, Cauchy) and D_vol that of the
    sphere with the same volume."""
    c = 1.0
    b = bc
    a = ab * bc
    ap, bp, cp = a ** p, b ** p, c ** p
    S = 4 * np.pi * ((ap * bp + ap * cp + bp * cp) / 3.0) ** (1.0 / p)
    R2 = (a * b * c) ** (2.0 / 3.0)
    return xp.sqrt(S / (4 * np.pi * R2))
