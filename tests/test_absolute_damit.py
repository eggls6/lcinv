"""Absolute photometry (H, G1, G2, size, albedo), physical priors and the DAMIT client."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lcinv import absphot, damit, photometry as ph, physpriors as pp  # noqa: E402


# ----------------------------------------------------------------------------- photometry
def test_hg1g2_basis_nodes():
    B = ph.hg1g2_basis([0.0, 7.5, 30.0, 150.0])
    assert np.isclose(B[0, 2], 1.0) and np.isclose(B[1, 0], 0.75) and np.isclose(B[1, 1], 0.925)
    assert np.isclose(B[2, 0], 3.3486016e-1) and B[3, 2] == 0.0
    # Phi(0) = 1 for any G1, G2 (H is the magnitude at zero phase)
    assert np.isclose(ph.hg1g2_phi(ph.hg1g2_basis([0.0]), 0.3, 0.4)[0], 1.0)


def test_hg1g2_matches_sbpy():
    sb = pytest.importorskip("sbpy.photometry")
    a = np.linspace(0, 150, 301)
    r = np.radians(a)
    ref = np.c_[sb.HG1G2._phi1(r), sb.HG1G2._phi2(r), sb.HG1G2._phi3(r)]
    assert np.abs(ph.hg1g2_basis(a) - ref).max() < 1e-12


def test_g_domain_transform():
    rng = np.random.default_rng(0)
    u = rng.normal(0, 2, (200, 2))
    G1, G2 = ph.g_from_u(u[:, 0], u[:, 1])
    assert np.all(ph.in_domain(G1, G2, margin=-1e-9))
    u1, u2 = ph.u_from_g(G1, G2)
    assert np.allclose(u1, u[:, 0], atol=1e-6) and np.allclose(u2, u[:, 1], atol=1e-6)
    # log-Jacobian against finite differences
    x, h = np.array([0.3, -0.7]), 1e-6
    J = np.zeros((2, 2))
    for k in range(2):
        d = np.zeros(2)
        d[k] = h
        J[:, k] = (np.array(ph.g_from_u(*(x + d))) - np.array(ph.g_from_u(*(x - d)))) / (2 * h)
    assert np.isclose(np.log(abs(np.linalg.det(J))), ph.log_jacobian_u(*x), atol=1e-6)


def test_sphere_tables_match_analytic():
    from lcinv.convex import fibonacci_sphere
    n = fibonacci_sphere(1000)
    ag, tl, tm = ph.sphere_table(ph.ls_lambert_parts, n, np.full(1000, 4 * np.pi / 1000))
    for al in (0.0, 5.0, 20.0, 45.0, 90.0):
        i = np.argmin(abs(ag - al))
        assert abs(tl[i] / ph.sphere_lommel_seeliger(al) - 1) < 2e-3
        assert abs(tm[i] / ph.sphere_lambert(al) - 1) < 2e-3


def test_bands_taxonomy_ellipsoid():
    assert [ph.canonical_band(b) for b in ("V", "Lr", "Pw", "o", "G", "X05:Lg", "", "zz")] == \
        ["V", "r", "w", "o", "G", "g", "?", "?"]
    pv, G, cx = ph.taxonomy_priors("Sq")
    assert cx == "S" and np.isclose(np.exp(pv[0] + pv[1] ** 2 / 2), 0.26, rtol=0.25)
    assert ph.taxonomy_priors(None)[2] is None
    assert np.isclose(ph.deff_over_dvol_ellipsoid(1.0, 1.0), 1.0)
    assert ph.deff_over_dvol_ellipsoid(2.0, 1.3) > 1.0
    assert np.isclose(ph.H_from_D_p(1.0, 0.25), 5 * np.log10(1329) - 2.5 * np.log10(0.25))
    assert ph.parse_calib_overrides("X05=0.01, DAMIT=free,*=0.2") == {"X05": 0.01, "DAMIT": None, "*": 0.2}


# ----------------------------------------------------------------------------- linear block
def test_gls_marginal_equals_gaussian_evidence():
    from scipy.stats import multivariate_normal
    rng = np.random.default_rng(1)
    N, m = 30, 4
    X = rng.normal(size=(N, m))
    sig2 = rng.uniform(0.01, 0.05, N)
    mu0 = rng.normal(size=m)
    prec0 = rng.uniform(0.5, 4.0, m)
    y = X @ rng.normal(size=m) + rng.normal(size=N) * np.sqrt(sig2)
    g, A, nll, corr, r = absphot.gls(np, X, y, sig2, mu0, prec0)
    cov = np.diag(sig2) + X @ np.diag(1 / prec0) @ X.T
    assert np.isclose(-nll + corr, multivariate_normal(X @ mu0, cov).logpdf(y), atol=1e-8)


def _spec_D():
    from synthetic_abs import survey_geometry, make_D
    geo = survey_geometry()
    n = len(geo["t"])
    rng = np.random.default_rng(2)
    bands = rng.choice(["g", "r", "i"], n)
    stations = np.where(rng.random(n) < 0.7, "X05", "I41")
    return geo, bands, stations, make_D(geo, bands, stations, np.zeros(n), np.full(n, 0.01))


def test_spec_roundtrip_and_design():
    geo, bands, stations, D = _spec_D()
    spec = absphot.AbsSpec(absphot.group_metadata(D), size=dict(mu=0.1, sd=0.2, kind="vol", source="t"))
    s2 = absphot.AbsSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert s2.to_dict() == spec.to_dict()
    X = spec.design(D["band_idx"])
    assert X.shape == (len(geo["t"]), spec.n_gamma())
    assert np.allclose(X[:, 0], absphot.C_LND) and np.allclose(X[:, 2 + len(spec.colour_bands()):].sum(1), 1)
    assert {g["station"]: g["calib_sd"] for g in spec.groups} == {"X05": 0.02, "I41": 0.04}


def test_convex_absolute_recovers_H_and_G():
    import jax.numpy as jnp
    from lcinv.convex import ConvexInversion
    geo, bands, stations, D0 = _spec_D()
    n = len(geo["t"])
    spec = absphot.AbsSpec(absphot.group_metadata(D0), size=dict(mu=np.log(3.0), sd=0.1, kind="eff", source="t"))
    lam, bet, P = 40.0, 35.0, 5.3
    kw = dict(lmax=3, nfacets=300, absolute=spec)
    M = ConvexInversion(geo["t"], np.zeros(n), D0["err"], D0["band_idx"], geo["alpha"], geo["e_sun"], geo["e_obs"], **kw)
    S = M.scattering_matrix(lam, bet, P, 0.0)
    o0 = M._abs_terms(jnp.zeros(M.nz), S, None, linear=False)
    assert float(jnp.max(jnp.abs(o0["m_shape"]))) < 3e-3          # a sphere: no shape term at any phase
    c = np.zeros(M.k)
    c[int(np.where(M.ls == 2)[0][-1])] = -0.5
    z = jnp.asarray(np.r_[c, ph.u_from_g(0.25, 0.42)])
    o = M._abs_terms(z, S, None, linear=False)
    H = ph.H_from_D_p(3.0, 0.2)
    col = {"g": 0.40, "r": -0.15, "i": -0.30}
    cal = {"X05": 0.01, "I41": -0.03}
    rng = np.random.default_rng(3)
    mag = (H + np.array([col[b] for b in bands]) + np.array([cal[s] for s in stations])
           + np.asarray(o["m_shape"]) + np.asarray(o["m_phase"]) + rng.normal(0, 0.01, n))
    M2 = ConvexInversion(geo["t"], mag, D0["err"], D0["band_idx"], geo["alpha"], geo["e_sun"], geo["e_obs"], **kw)
    out = M2.loglike_jit(jnp.asarray([lam, bet, P, np.log(0.005)]))
    d = absphot.derived(np.asarray(out["beta"]), "eff")
    assert abs(float(d["H_V"]) - H) < 0.1
    assert abs(float(out["G1"]) - 0.25) < 0.1 and abs(float(out["G2"]) - 0.42) < 0.05
    wrong = M2.loglike_jit(jnp.asarray([lam + 90, -bet, P, np.log(0.005)]))
    assert float(out["logL"]) > float(wrong["logL"]) + 50


def test_hybrid_absolute_sphere_and_H():
    import jax.numpy as jnp
    from lcinv.hybrid.quadrature import make_grid
    from lcinv.hybrid.shape import RadiusField
    from lcinv.hybrid.model import LocalModel, lonlat_to_vec
    geo, bands, stations, D0 = _spec_D()
    n = len(geo["t"])
    spec = absphot.AbsSpec(absphot.group_metadata(D0), size=dict(mu=np.log(3.0), sd=0.1, kind="vol", source="t"))
    F = RadiusField(make_grid(3, nlat=10, nlon=20))
    pole = lonlat_to_vec(40.0, 35.0)
    M = LocalModel(D0, F, pole, 5.3, 1e-5, absolute=spec)
    x = np.zeros(M.ndim)
    x[3], x[4], x[5] = np.log(0.005), np.log(0.15), np.log(3.0)
    x[M.iG:M.iG + 2] = ph.u_from_g(0.25, 0.42)
    xt = jnp.asarray(x)
    R2, lnk = M.scale_terms(xt)
    msh = -2.5 * np.log10(np.asarray(M.brightness(xt)) / float(R2) / (np.asarray(M.TLS) + 0.1 * np.asarray(M.TL)))
    assert np.abs(msh).max() < 8e-3 and abs(float(lnk)) < 1e-9
    mph = -2.5 * np.log10(ph.hg1g2_phi(ph.hg1g2_basis(geo["alpha"]), 0.25, 0.42))
    H = ph.H_from_D_p(3.0, 0.2)
    rng = np.random.default_rng(4)
    mag = H + {"g": 0.4, "r": -0.15, "i": -0.3}["r"] * 0 + np.array([{"g": 0.4, "r": -0.15, "i": -0.3}[b] for b in bands]) \
        + msh + mph + rng.normal(0, 0.01, n)
    D1 = dict(D0, mag=mag)
    M1 = LocalModel(D1, F, pole, 5.3, 1e-5, absolute=spec)
    g, A, lk = M1.linear_posterior(xt)
    assert abs(float(absphot.derived(np.asarray(g), "vol", float(lk))["H_V"]) - H) < 0.05
    assert np.all(np.isfinite(np.asarray(M1.grad(xt))))


# ----------------------------------------------------------------------------- physical priors
def test_size_prior_combination():
    e = pp.parse_diamalbedo(json.load(open("tests/data/ssodnet_diamalbedo_45_excerpt.json")))
    c = pp.combine_diameters(e)
    assert c["kind"] == "vol" and abs(np.exp(c["mu"]) - 187) < 3 and c["sd"] < 0.05
    ir = pp.combine_diameters(e, tiers=("ir",))
    assert ir["kind"] == "eff" and 165 < np.exp(ir["mu"]) < 195 and ir["sd"] >= 0.1
    e = pp.parse_diamalbedo(json.load(open("tests/data/ssodnet_diamalbedo_3200_excerpt.json")))
    ir = pp.combine_diameters(e, tiers=("ir",))
    assert 11.014 in [r["D_km"] for r in ir["rejected"]] and 4.4 < np.exp(ir["mu"]) < 5.3
    assert pp.combine_diameters([], tiers=("ir",)) is None


def test_fink_quality_gate():
    rec = dict(json.load(open("tests/data/fink_ztf_SHG1G2_45.json"))[0], flavor="SHG1G2", survey="ztf")
    f = pp.fink_priors(rec)
    assert f["G"] is None and f["colours"] == {} and len(f["notes"]) == 3   # all implausible parts rejected
    lam, bet = f["pole"][0]
    assert np.isclose(pp.equatorial_to_ecliptic(121.04, -16.014)[1], -35.5, atol=0.1)
    good = dict(rec, G1_2=0.30, err_G1_2=0.05, G2_2=0.40, err_G2_2=0.03, H_1=8.0, err_H_1=0.03, H_2=7.55, err_H_2=0.03)
    f = pp.fink_priors(good)
    assert np.allclose(f["G"]["mu"], [0.30, 0.40]) and np.isclose(f["colours"]["g"][0], 0.45)


def test_resolve_offline_manual(tmp_path):
    _, _, _, D = _spec_D()
    a = dict(designation="2000 AA", size_prior="1.5,0.1,vol", albedo_prior="auto", taxonomy="C", g_prior="auto",
             fink="off", calib_sigma="I41=0.2", offline=True, physpriors_dir=str(tmp_path), location="X05")
    spec = pp.resolve(a, D, log=lambda *x: None)
    assert spec.size["kind"] == "vol" and np.isclose(np.exp(spec.size["mu"]), 1.5)
    assert "complex C" in spec.G["source"] and "C" in spec.albedo["source"]
    assert {g["station"]: g["calib_sd"] for g in spec.groups}["I41"] == 0.2
    assert pp.pole_logprior(10.0, 20.0, None) == 0.0


# ----------------------------------------------------------------------------- DAMIT
def test_damit_parsers():
    tab = damit.parse_asteroids_table(open("tests/data/damit_asteroids_sample.csv", encoding="utf-8").read())
    for t in ("45", "(45)", "Eugenia", "eugenia"):
        assert damit.find_asteroid(t, tab)["id"] == "124"
    for t in ("2003 QN21", "K03Q21N", "2003_QN21"):
        assert damit.find_asteroid(t, tab)["id"] == "9999"
    with pytest.raises(LookupError):
        damit.find_asteroid("Nonexistent", tab)
    lcs = damit.parse_lightcurves(json.load(open("tests/data/damit_lc_sample.json")))
    assert [l["id"] for l in lcs] == ["1307", "1308", "104126"]
    assert [damit.lightcurve_kind(l["points"]) for l in lcs] == ["dense", "dense", "sparse"]
    m = damit.parse_model_page(open("tests/data/damit_model_view_sample.html", encoding="utf-8").read())
    assert m["lambda"] == 35 and m["beta"] == -12 and m["period"] == 7.81323 and m["calibrated_size"] is True
    assert m["nonconvex"] is False and m["equiv_diameter_km"] == 539 and "shape.obj" in m["files"]
    assert damit.parse_model_ids(open("tests/data/damit_related_sample.html").read()) == ["101", "102"]
    s = damit.parse_spin("35 -12 7.81323\n2433827.8 0\n0.5 0.1 -0.5\n")
    assert s["P_h"] == 7.81323 and s["scattering"] == [0.5, 0.1, -0.5]


def test_damit_table_prepare_and_merge(tmp_path):
    from lcinv.setup_data import prepare, plot_geometry
    lcs = damit.parse_lightcurves(json.load(open("tests/data/damit_lc_sample.json")))
    T = damit.to_lcinv_table(lcs, "45")
    p = tmp_path / "damit.csv"
    T.to_csv(p, index=False)
    D = prepare(str(p), "45")
    assert D["helio"] is None and len(D["t"]) == 34
    assert np.allclose(D["mag"][:12], -2.5 * np.log10(lcs[0]["points"][:, 1]))       # reduced = -2.5 log10 I
    assert np.allclose(np.sort(D["t"]), np.sort(T["t_emit"].values))
    assert max(D["check"].values()) < 1e-10
    g = plot_geometry(D, D["df"]["epoch"].values[:3])
    assert np.allclose(g["alpha"], D["alpha"][:3], atol=1e-8)
    meta = absphot.group_metadata(D)
    assert all(m["calib_sd"] is None and m["station"] == "DAMIT" for m in meta)
    D2 = prepare(["data/K03Q21N.lc", str(p)], "K03Q21N", location="X05", cache_dir="data")
    assert len(D2["t"]) == 334 + 34 and D2["geo_from_file"].sum() == 34
    assert "DAMIT:1307" in D2["bands"] and "r" in D2["bands"]


def test_damit_dedupe():
    lcs = damit.parse_lightcurves(json.load(open("tests/data/damit_lc_sample.json")))
    T = damit.to_lcinv_table(lcs, "45")
    sparse = T[T["damit_lc"] == "104126"]["epoch"].values
    kept, rep = damit.dedupe_against_ades(T, sparse[:6] + 0.0005)       # 6 of 10 sparse points in ADES
    assert "104126" in rep["lightcurves_dropped"] and len(kept) == 24
    kept, rep = damit.dedupe_against_ades(T, sparse[:2] + 0.0005)
    assert rep["n_points_dropped"] == 2 and not rep["lightcurves_dropped"]


def test_damit_rotation_convention():
    """DAMIT r_ecl = Rz(lam) Ry(90 - beta) Rz(phi) r_ast (active rotations) is the inverse of
    lcinv's to_body with the same pole, period and phase."""
    def Rz(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

    def Ry(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c.real]])
    spin = dict(lambda_deg=123.0, beta_deg=-37.0, P_h=5.7, t0=2450000.0, phi0_deg=40.0)
    t = np.array([2450000.3, 2450123.77])
    rng = np.random.default_rng(5)
    r_ast = rng.normal(size=(2, 3))
    phi = np.radians(spin["phi0_deg"]) + 2 * np.pi * (t - spin["t0"]) * 24 / spin["P_h"]
    r_ecl = np.array([Rz(np.radians(spin["lambda_deg"])) @ Ry(np.radians(90 - spin["beta_deg"])) @ Rz(p) @ v
                      for p, v in zip(phi, r_ast)])
    assert np.allclose(damit.body_vectors(r_ecl, spin, t), r_ast, atol=1e-9)
    # the spin axis of the body maps to the pole direction
    pole = Rz(np.radians(spin["lambda_deg"])) @ Ry(np.radians(90 - spin["beta_deg"])) @ np.array([0, 0, 1.0])
    l, b = np.radians(spin["lambda_deg"]), np.radians(spin["beta_deg"])
    assert np.allclose(pole, [np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)])


def test_damit_model_brightness_ellipsoid():
    """A DAMIT-style triaxial ellipsoid: double-peaked lightcurve with the expected amplitude."""
    from lcinv.convex import fibonacci_sphere
    from scipy.spatial import ConvexHull
    u = fibonacci_sphere(2000)
    v = u * np.array([1.5, 1.0, 0.8])
    f = ConvexHull(v).simplices
    p = v[f]
    nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    f[np.sum(nrm * p.mean(1), 1) < 0] = f[np.sum(nrm * p.mean(1), 1) < 0][:, ::-1]
    spin = dict(lambda_deg=0.0, beta_deg=90.0, P_h=6.0, t0=0.0, phi0_deg=0.0)
    t = np.linspace(0, 0.25, 200)
    e = np.tile([1.0, 0.0, 0.0], (200, 1))
    L = damit.model_brightness(v, f, spin, t, e, e, c_lambert=0.0)
    amp = 2.5 * np.log10(L.max() / L.min())
    assert abs(amp - 2.5 * np.log10(1.5)) < 0.01                 # equator-on at opposition: a/b
    # long axis towards the observer at phase 0: minimum; broadside a quarter period later: maximum
    assert np.isclose(L[0], L.min(), rtol=1e-3) and np.isclose(L[np.argmin(np.abs(t * 24 - 1.5))], L.max(), rtol=2e-3)
    assert np.isclose(L[np.argmin(np.abs(t * 24 - 3.0))], L.min(), rtol=2e-3)


def test_linear_block_matches_dense_gls():
    """The grouped elimination of the calibration offsets equals the dense marginalisation."""
    geo, bands, stations, D = _spec_D()
    rng = np.random.default_rng(6)
    n = len(geo["t"])
    D = __import__("synthetic_abs").make_D(geo, rng.choice(["g", "r", "V", "o"], n),
                                           rng.choice(["X05", "I41", "703", "F51"], n), np.zeros(n), np.full(n, 0.01))
    meta = absphot.group_metadata(D)
    meta[1]["calib_sd"] = None                                     # one free group
    spec = absphot.AbsSpec(meta, size=dict(mu=0.3, sd=0.2, kind="eff", source="t"))
    X = spec.design(D["band_idx"])
    mu0, P0 = spec.prior()
    y, s2 = rng.normal(15, 0.3, n), rng.uniform(1e-4, 4e-3, n)
    B = absphot.LinearBlock(spec, D["band_idx"])
    mu1 = mu0.copy()
    mu1[0] += 0.2
    ref = absphot.gls(np, X, y, s2, mu1, P0)
    out = B.solve(np, y, s2, mu_shift=0.2, want_A=True)
    for u, v in zip(ref, out):
        assert np.allclose(u, v, rtol=1e-9, atol=1e-9)


def test_offsets_and_slope_matches_normal_equations():
    rng = np.random.default_rng(8)
    n, nb = 300, 7
    g = rng.integers(0, nb, n)
    alpha = rng.uniform(2, 25, n)
    y, W = rng.normal(size=n), rng.uniform(10, 1000, n)
    X = np.c_[np.eye(nb)[g], alpha]
    A = (X.T * W) @ X
    ref = np.linalg.solve(A, (X.T * W) @ y)
    beta, logdet = absphot.offsets_and_slope(np, y, W, alpha, lambda v: np.bincount(g, weights=v, minlength=nb), g)
    assert np.allclose(beta, ref, rtol=1e-10, atol=1e-12)
    assert np.isclose(logdet, np.linalg.slogdet(A)[1], rtol=1e-12)


def test_dense_solver_switch_block_and_relative():
    """``method='dense'`` of LinearBlock and `offsets_and_slope_dense` reproduce the grouped solvers."""
    geo, bands, stations, D = _spec_D()
    n = len(geo["t"])
    rng = np.random.default_rng(11)
    meta = absphot.group_metadata(D)
    meta[0]["calib_sd"] = None
    spec = absphot.AbsSpec(meta, size=dict(mu=0.3, sd=0.2, kind="eff", source="t"))
    y, s2 = rng.normal(15, 0.3, n), rng.uniform(1e-4, 4e-3, n)
    g = absphot.LinearBlock(spec, D["band_idx"]).solve(np, y, s2, mu_shift=0.1, want_A=True)
    d = absphot.LinearBlock(spec, D["band_idx"], "dense").solve(np, y, s2, mu_shift=0.1, want_A=True)
    for u, v in zip(g, d):
        assert np.allclose(u, v, rtol=1e-9, atol=1e-9)
    assert absphot.LinearBlock(spec, D["band_idx"], "dense").solve(np, y, s2)[1] is None
    nb = int(D["band_idx"].max()) + 1
    X = np.c_[np.eye(nb)[D["band_idx"]], geo["alpha"]]
    W = 1.0 / s2
    b1, l1 = absphot.offsets_and_slope(np, y, W, geo["alpha"],
                                       lambda v: np.bincount(D["band_idx"], weights=v, minlength=nb),
                                       D["band_idx"])
    b2, l2 = absphot.offsets_and_slope_dense(np, X, y, W)
    assert np.allclose(b1, b2, rtol=1e-10, atol=1e-10) and np.isclose(l1, l2, rtol=1e-12)
    with pytest.raises(ValueError):
        absphot.check_solver("cholesky")


@pytest.mark.parametrize("absolute", [False, True])
def test_convex_likelihood_same_with_dense_solver(absolute):
    import jax
    import jax.numpy as jnp
    from lcinv.convex import ConvexInversion
    geo, bands, stations, D0 = _spec_D()
    n = len(geo["t"])
    rng = np.random.default_rng(12)
    mag = 15 + 0.1 * np.sin(2 * np.pi * geo["t"] * 24 / 5.3 * 2) + 0.03 * geo["alpha"] + rng.normal(0, 0.01, n)
    spec = (absphot.AbsSpec(absphot.group_metadata(D0), size=dict(mu=np.log(3.0), sd=0.1, kind="eff", source="t"))
            if absolute else None)
    rng2 = np.random.default_rng(14)
    out = []
    for solver in ("grouped", "dense"):
        M = ConvexInversion(geo["t"], mag, D0["err"], D0["band_idx"], geo["alpha"], geo["e_sun"], geo["e_obs"],
                            lmax=3, nfacets=200, absolute=spec, linear_solver=solver)
        assert M.init_kwargs["linear_solver"] == solver
        if solver == "grouped":
            z = jnp.asarray(rng2.normal(0, 0.2, M.nz))
            S = M.scattering_matrix(40.0, 35.0, 5.3, 0.0)
            sig2 = M.err2 + 0.01 ** 2
        f = lambda c, M=M: M.objective(c, S, sig2, 5.3)  # noqa: E731
        out.append((float(f(z)), np.asarray(jax.grad(f)(z)), np.asarray(M.model_mag(S, z, sig2)[1])))
    # same objective, gradient and linear parameters at a fixed inner vector (a full likelihood
    # call can differ more: the inner L-BFGS trajectory amplifies rounding differences)
    assert abs(out[0][0] - out[1][0]) < 1e-8 * max(1.0, abs(out[0][0]))
    assert np.allclose(out[0][1], out[1][1], rtol=1e-7, atol=1e-7)
    assert np.allclose(out[0][2], out[1][2], atol=1e-8)


@pytest.mark.parametrize("absolute", [False, True])
def test_hybrid_density_same_with_dense_solver(absolute):
    import jax.numpy as jnp
    from lcinv.hybrid.quadrature import make_grid
    from lcinv.hybrid.shape import RadiusField
    from lcinv.hybrid.model import LocalModel, lonlat_to_vec
    geo, bands, stations, D0 = _spec_D()
    n = len(geo["t"])
    rng = np.random.default_rng(13)
    D1 = dict(D0, mag=15 + 0.02 * geo["alpha"] + rng.normal(0, 0.01, n))
    spec = (absphot.AbsSpec(absphot.group_metadata(D0), size=dict(mu=np.log(3.0), sd=0.1, kind="vol", source="t"))
            if absolute else None)
    F = RadiusField(make_grid(3, nlat=10, nlon=20))
    vals = []
    for solver in ("grouped", "dense"):
        M = LocalModel(D1, F, lonlat_to_vec(40.0, 35.0), 5.3, 1e-5, absolute=spec, linear_solver=solver)
        x = np.zeros(M.ndim)
        x[3], x[4], x[5] = np.log(0.01), np.log(0.15), np.log(3.0)
        if absolute:
            x[M.iG:M.iG + 2] = ph.u_from_g(0.25, 0.42)
        x[M.NSPIN:] = rng.normal(0, 0.3, M.k) if solver == "grouped" else x_shape
        x_shape = x[M.NSPIN:].copy()
        vals.append((float(M.logdensity(jnp.asarray(x))), np.asarray(M.grad(jnp.asarray(x)))))
    assert abs(vals[0][0] - vals[1][0]) < 1e-6 * max(1.0, abs(vals[0][0]))
    assert np.allclose(vals[0][1], vals[1][1], rtol=1e-5, atol=1e-5)


def test_literature_lightcurve_file_groups(tmp_path):
    """A plain lightcurve file with stn, calib=relative and a per-lightcurve band label: each
    lightcurve is its own group with a free offset, at its station, in its filter."""
    from lcinv import setup_data
    n = 12
    t = 2457058.6 + np.arange(n) * 0.01
    rows = dict(epoch=t, band=["SOAR-20150205"] * 6 + ["SOAR-20150206"] * 6, phot_band="r", mag=20 + 0.1 * np.sin(t),
                rmsmag=0.03, stn="I33", calib="relative", t_emit=t - 0.0002, sun_x=1.0, sun_y=0.1, sun_z=0.0,
                obs_x=0.03, obs_y=0.02, obs_z=0.0)
    p = tmp_path / "manos.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    D = setup_data.prepare(str(p), "2015 BM510", cache_dir=str(tmp_path))
    meta = absphot.group_metadata(D)
    assert [m["label"] for m in meta] == ["SOAR-20150205", "SOAR-20150206"]
    assert all(m["station"] == "I33" and m["relative"] and m["band"] == "r" for m in meta)
