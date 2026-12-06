"""Principal-axis check of polyhedral shapes and the cohesion limit with the fitted diameter."""
import os
import sys

import numpy as np
import pytest
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lcinv import absphot, cohesion, minkowski as mk  # noqa: E402


def _box(a, b, c, shift=(0.0, 0.0, 0.0)):
    pts = np.array([[x, y, z] for x in (-a / 2, a / 2) for y in (-b / 2, b / 2) for z in (-c / 2, c / 2)]) + shift
    return pts, ConvexHull(pts).simplices


def _rx(t):
    return np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])


def test_mass_properties_of_a_box():
    a, b, c = 3.0, 2.0, 1.0
    v, f = _box(a, b, c, shift=(5.0, 1.0, 2.0))
    V, cen, I = mk.mass_properties(v, f, convex=True)
    assert np.isclose(V, a * b * c) and np.allclose(cen, [5, 1, 2])
    assert np.allclose(I, np.diag([V / 12 * (b * b + c * c), V / 12 * (a * a + c * c), V / 12 * (a * a + b * b)]))
    # a rotated body: same principal moments, off-diagonal products appear
    _, _, Ir = mk.mass_properties(v @ _rx(0.3).T, f, convex=True)
    assert np.allclose(np.linalg.eigvalsh(Ir), np.diag(I))


def test_principal_axis_check():
    v, f = _box(3.0, 2.0, 1.0)
    I = mk.mass_properties(v, f, convex=True)[2]
    ok = mk.principal_axis_check(I)
    assert ok["angle_deg"] < 1e-6 and ok["nearest_axis"] == "max" and np.isclose(ok["moments"][-1], 1.0)
    tilt = mk.principal_axis_check(_rx(0.3) @ I @ _rx(0.3).T)
    assert np.isclose(tilt["angle_deg"], np.degrees(0.3)) and tilt["nearest_axis"] == "max"
    P = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]])
    assert mk.principal_axis_check(P @ I @ P.T)["nearest_axis"] == "min"      # spinning about the long axis
    Q = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
    assert mk.principal_axis_check(Q @ I @ Q.T)["nearest_axis"] == "intermediate"
    # prolate (two equal largest moments): any axis perpendicular to the long axis qualifies
    vp, fp = _box(2.0, 0.6, 0.6)
    Ip = mk.mass_properties(vp, fp, convex=True)[2]
    r = mk.principal_axis_check(_rx(0.7) @ Ip @ _rx(0.7).T)
    assert r["angle_deg"] < 1e-6 and r["nearest_axis"] == "max"


def test_inertia_summary_and_warning():
    v, f = _box(3.0, 2.0, 1.0)
    I = mk.mass_properties(v, f, convex=True)[2]
    good = [mk.principal_axis_check(_rx(t) @ I @ _rx(t).T) for t in np.radians([0, 2, 5, 8])]
    s = mk.inertia_summary(good)
    assert s["warning"] is None and s["frac_nearest"]["max"] == 1.0 and s["n"] == 4
    Q = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
    bad = good[:1] + [mk.principal_axis_check(Q @ I @ Q.T)] * 3
    s = mk.inertia_summary(bad)
    assert s["warning"] and "WARNING" in mk.format_inertia(s)
    assert mk.inertia_summary([]) is None


def test_cohesion_size_selection():
    base = dict(cohesion_max=25.0, density=2000.0)
    with pytest.raises(SystemExit):
        cohesion.spec_from_args(dict(base))                                    # relative mode, no size
    s = cohesion.spec_from_args(dict(base, absolute=True))
    assert s["fitted"] and s["diameter_km"] is None and s["density"] == 2000.0
    s = cohesion.spec_from_args(dict(base, absolute=True, cohesion_size="given", diameter_km=3.0))
    assert not s.get("fitted") and s["diameter_km"] == 3.0
    with pytest.raises(SystemExit):
        cohesion.spec_from_args(dict(base, cohesion_size="fitted", diameter_km=3.0))
    r = cohesion.report_spec(dict(absolute=True))
    assert r["fitted"] and r["diameter_km"] is None
    out = cohesion.summarise([1.0, 2.0, 3.0], r, D_km=[2.0, 3.0, 4.0])
    assert out["diameter_source"].startswith("fitted") and np.isclose(out["diameter_km"][1], 3.0)


def test_convex_cohesion_penalty_uses_fitted_diameter():
    import jax.numpy as jnp
    from lcinv.convex import ConvexInversion
    from test_absolute_damit import _spec_D
    geo, bands, stations, D0 = _spec_D()
    spec = absphot.AbsSpec(absphot.group_metadata(D0), size=dict(mu=np.log(3.0), sd=0.1, kind="eff", source="t"))
    n = len(geo["t"])
    mag = 15 + 0.1 * np.sin(4 * np.pi * geo["t"] * 24 / 5.3) + np.random.default_rng(3).normal(0, 0.01, n)
    common = dict(density=1700.0, friction_deg=90.0, softness=0.1, sigma_max=1e-3)
    kw = dict(lmax=3, nfacets=200, absolute=spec)
    args = (geo["t"], mag, D0["err"], D0["band_idx"], geo["alpha"], geo["e_sun"], geo["e_obs"])
    Mf = ConvexInversion(*args, cohesion=dict(common, fitted=True, diameter_km=None), **kw)
    z = jnp.asarray(np.random.default_rng(4).normal(0, 0.2, Mf.nz))
    S = Mf.scattering_matrix(40.0, 35.0, 2.5, 0.0)
    sig2 = Mf.err2 + 0.01 ** 2
    A = Mf.areas(z)
    D_vol = float(jnp.exp(Mf._abs_terms(z, S, sig2)["gamma"][0] - Mf.ln_k_of(A)))
    Mg = ConvexInversion(*args, cohesion=dict(common, diameter_km=D_vol), **kw)
    M0 = ConvexInversion(*args, **kw)
    of, og, o0 = (float(M.objective(z, S, sig2, P=2.5)) for M in (Mf, Mg, M0))
    assert of > o0 + 1.0                                                       # the limit bites at 2.5 h
    assert np.isclose(of, og, rtol=1e-10)
    with pytest.raises(ValueError):
        ConvexInversion(*args, cohesion=dict(common, fitted=True, diameter_km=None), lmax=3, nfacets=200)


def test_hybrid_cohesion_prior_uses_fitted_diameter():
    import jax.numpy as jnp
    from lcinv import photometry as ph
    from lcinv.hybrid.quadrature import make_grid
    from lcinv.hybrid.shape import RadiusField
    from lcinv.hybrid.model import LocalModel, lonlat_to_vec
    from test_absolute_damit import _spec_D
    geo, bands, stations, D0 = _spec_D()
    rng = np.random.default_rng(5)
    D1 = dict(D0, mag=15 + 0.02 * geo["alpha"] + rng.normal(0, 0.01, len(geo["t"])))
    spec = absphot.AbsSpec(absphot.group_metadata(D0), size=dict(mu=np.log(3.0), sd=0.1, kind="vol", source="t"))
    F = RadiusField(make_grid(3, nlat=10, nlon=20))
    common = dict(density=1700.0, friction_deg=90.0, softness=0.1, sigma_max=1e-3)
    Mf = LocalModel(D1, F, lonlat_to_vec(40.0, 35.0), 2.5, 1e-5, absolute=spec,
                    cohesion=dict(common, fitted=True, diameter_km=None))
    x = np.zeros(Mf.ndim)
    x[3], x[4], x[5] = np.log(0.01), np.log(0.15), np.log(3.0)
    x[Mf.iG:Mf.iG + 2] = ph.u_from_g(0.25, 0.42)
    x[Mf.NSPIN:] = rng.normal(0, 0.3, Mf.k)
    x = jnp.asarray(x)
    eta = Mf.loglike_terms(x)[2]
    Mg = LocalModel(D1, F, lonlat_to_vec(40.0, 35.0), 2.5, 1e-5, absolute=spec,
                    cohesion=dict(common, diameter_km=float(jnp.exp(eta[0]))))
    assert np.isclose(float(Mf.physical_logprior(x)), float(Mg.physical_logprior(x)), rtol=1e-10)
    assert np.isclose(float(Mf.physical_logprior(x, eta)), float(Mg.physical_logprior(x)), rtol=1e-10)
