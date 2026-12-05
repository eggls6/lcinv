"""Tests: multiband period search, period refinement and the search-range warnings.

    PYTHONPATH=. python tests/test_period.py

A synthetic double-peaked lightcurve of a fast rotator (P = 0.5 h) in two bands over five
nights. With the right range the period search recovers the period and gives no warning; with
the default range (P >= 2 h) it returns a wrong period, and `range_warnings` flags it.
"""
import warnings

import numpy as np
import pytest

from lcinv import period as per


def synthetic(P_h=0.5, n_nights=5, n_per_night=40, sig=0.01, seed=1):
    rng = np.random.default_rng(seed)
    t = np.concatenate([2460000.0 + k + np.sort(rng.uniform(0.0, 0.25, n_per_night))
                        for k in range(n_nights)])
    band = rng.integers(0, 2, len(t))
    alpha = np.linspace(8.0, 6.0, len(t))
    ph = 2 * np.pi * (t - t.mean()) * 24.0 / P_h
    mag = (0.15 * np.cos(2 * ph) + 0.03 * np.sin(ph) + 0.02 * np.cos(4 * ph + 0.4)
           + np.where(band == 1, 0.35, 0.0) + 0.03 * alpha + rng.normal(0.0, sig, len(t)))
    return t, mag, np.full(len(t), sig), band, alpha


def search(t, mag, err, band, alpha, pmin, pmax, K=6):
    P, chi2, nu = per.periodogram(t, mag, err, band, alpha, min(1.0, pmin), pmax, K=K, oversample=5)
    sel = P >= pmin
    P_best = per.local_minima(P[sel], chi2[sel], n=6)[0][0]
    ref = per.refine_period_auto(t, mag, err, band, alpha, P_best, K=K)
    return ref, per.range_warnings(P, chi2, nu, pmin, ref["red_chi2"])


def test_right_range():
    t, mag, err, band, alpha = synthetic()
    ref, warn = search(t, mag, err, band, alpha, 0.1, 1.0)
    assert abs(ref["P"] - 0.5) < 5 * max(ref["sigma"], 1e-6), ref["P"]
    assert ref["P_lo"] <= 0.5 <= ref["P_hi"]
    assert 0.6 < ref["red_chi2"] < 1.4, ref["red_chi2"]
    assert warn == [], warn
    amp, amp_err = per.amplitude(t, mag, err, band, alpha, ref["P"], n_boot=50)
    assert abs(amp - 0.33) < 0.03 and amp_err < 0.02, (amp, amp_err)
    print(f"right range: P = {ref['P']:.6f} h (+-{ref['sigma']:.1e}), chi2/nu {ref['red_chi2']:.2f}, "
          f"amplitude {amp:.3f}, no warning")


def test_default_range_is_flagged():
    t, mag, err, band, alpha = synthetic()
    ref, warn = search(t, mag, err, band, alpha, 2.0, 30.0)
    assert ref["P"] >= 2.0
    assert len(warn) == 2, warn
    assert "below --pmin" in warn[0] and "poor" in warn[1]
    print(f"default range: P = {ref['P']:.4f} h, chi2/nu {ref['red_chi2']:.1f}; warnings:")
    for w in warn:
        print("   ", w)


def test_ab_bound():
    # equator-on ellipsoid with a/b = 1.5 at zero phase: A(0) = 2.5 log10(1.5) = 0.440 mag
    d = per.ab_prior_from_amplitude(0.440, 0.001, alpha_mean=0.0, m_slope_err=0.0)
    assert abs(d["ab_min"] - 1.5) < 0.005, d
    print(f"a/b bound: {d['ab_min']:.4f} (expected 1.5)")


if __name__ == "__main__":
    test_right_range()
    test_default_range_is_flagged()
    test_ab_bound()
    print("all period tests passed")


def _grouped_data(seed=5, N=3000, G=40, empty=True):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 3000, N))
    g = rng.integers(0, G, N)
    if empty:
        g[g == 7] = 8                       # group 7 has no points
    a = rng.uniform(3, 30, N)
    sig = rng.uniform(0.01, 0.05, N)
    m = (0.2 * np.sin(2 * np.pi * t * 24 / 5.7) + 0.1 * np.cos(4 * np.pi * t * 24 / 5.7) + 0.03 * a
         + rng.normal(0, 0.02, N) + rng.normal(0, 0.1, G)[g])
    ex = rng.uniform(0, 120, N)
    return t, m, sig, g, a, ex


@pytest.mark.parametrize("smear", [False, True])
def test_grouped_period_search_equals_full(smear):
    t, m, sig, g, a, ex = _grouped_data()
    ex = ex if smear else None
    Ps = np.linspace(5.6, 5.8, 25)
    c_full, n_full = per.chi2_scan(t, m, sig, g, a, Ps, K=4, exptime=ex, method="full")
    c_grp, n_grp = per.chi2_scan(t, m, sig, g, a, Ps, K=4, exptime=ex)
    assert n_full == n_grp
    assert np.allclose(c_grp, c_full, rtol=1e-10)
    gf = per.GroupedFourier(t, m, sig, g, a, K=4, exptime=ex, batch=7)       # several batches
    assert np.allclose(gf.chi2(Ps), c_full, rtol=1e-10)
    f1, f2 = gf.fit(5.7), per.fit_fourier(t, m, sig, g, a, 5.7, K=4, exptime=ex)
    assert f1[1] == f2[1] and np.isclose(f1[0], f2[0], rtol=1e-10)
    present = np.isin(np.arange(g.max() + 1), g)
    nb = g.max() + 1
    assert np.allclose(f1[2][:nb][present], f2[2][:nb][present], atol=1e-8)   # offsets of real groups
    assert np.allclose(f1[2][nb:], f2[2][nb:], atol=1e-8)
    assert np.allclose(f1[3], f2[3], atol=1e-8)


def test_grouped_period_search_degenerate_slope():
    """Phase angle constant within every group: the slope is not determined, as in lstsq."""
    t, m, sig, g, a, _ = _grouped_data(empty=False)
    a = np.linspace(5, 25, g.max() + 1)[g]
    Ps = np.linspace(5.65, 5.75, 9)
    c_full, _ = per.chi2_scan(t, m, sig, g, a, Ps, K=3, method="full")
    c_grp, _ = per.chi2_scan(t, m, sig, g, a, Ps, K=3)
    assert np.allclose(c_grp, c_full, rtol=1e-9)


def test_period_search_jax_backend_and_options():
    t, m, sig, g, a, ex = _grouped_data(N=1500)
    Ps = np.linspace(5.6, 5.8, 11)
    c_np, _ = per.chi2_scan(t, m, sig, g, a, Ps, K=4, exptime=ex)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # no GPU here: JAX runs on the CPU
        c_jx, _ = per.chi2_scan(t, m, sig, g, a, Ps, K=4, exptime=ex, device="gpu")
    assert np.allclose(c_jx, c_np, rtol=1e-10)
    P1, c1, nu1 = per.periodogram(t, m, sig, g, a, 5.5, 5.9, K=3, oversample=2)
    P2, c2, nu2 = per.periodogram(t, m, sig, g, a, 5.5, 5.9, K=3, oversample=2, method="full")
    assert nu1 == nu2 and np.allclose(c1, c2, rtol=1e-10)
    r1 = per.refine_period(t, m, sig, g, a, 5.7, K=3, n=101)
    r2 = per.refine_period(t, m, sig, g, a, 5.7, K=3, n=101, method="full")
    assert r1["P"] == r2["P"] and np.isclose(r1["sigma"], r2["sigma"])
    with pytest.raises(ValueError):
        per.chi2_scan(t, m, sig, g, a, Ps, method="full", device="gpu")
    with pytest.raises(ValueError):
        per.chi2_scan(t, m, sig, g, a, Ps, method="qr")


def test_period_device_gpu_lets_main_process_see_gpu(monkeypatch):
    from lcinv import jaxenv
    seen = {}
    monkeypatch.setattr(jaxenv, "configure", lambda device="auto", **kw: seen.update(device=device))
    jaxenv.early_setup(["x", "--device", "cpu", "--period-device", "gpu"])
    assert seen["device"] == "auto"
    jaxenv.early_setup(["x", "--device", "cpu"])
    assert seen["device"] == "cpu"
