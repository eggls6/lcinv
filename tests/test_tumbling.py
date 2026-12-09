"""Second-period / tumbling diagnostic."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lcinv import physpriors, tumbling as tb  # noqa: E402


def _epochs(seed, n_nights=30, span=80, per_night=0.25, step_min=12):
    rng = np.random.default_rng(seed)
    nights = np.sort(rng.choice(span, n_nights, replace=False))
    return np.concatenate([2460000.0 + n + 0.6 + np.arange(0, per_night, step_min / 1440) for n in nights])


def _synthetic(kind, seed=1):
    t = _epochs(seed)
    rng = np.random.default_rng(seed)
    N = len(t)
    g = (np.arange(N) // 50) % 4
    a = 15 + 5 * np.sin(t / 30)
    f1, f2 = 24 / 7.3, 24 / 19.7
    p1, p2 = 2 * np.pi * f1 * (t - t[0]), 2 * np.pi * f2 * (t - t[0])
    m = 0.25 * np.cos(2 * p1) + 0.05 * np.cos(p1 + 0.3)
    if kind == "binary":
        m = m + 0.12 * np.cos(p2) + 0.05 * np.cos(2 * p2 + 1)
    if kind == "tumbler":
        m = m + 0.10 * np.cos(2 * p1 + p2) + 0.08 * np.cos(2 * p1 - p2) + 0.06 * np.cos(p2)
    m = m + 0.03 * a + rng.normal(0, 0.1, 4)[g] + rng.normal(0, 0.01, N)
    return t, m, np.full(N, 0.01), g, a


@pytest.mark.parametrize("kind,verdict", [("single", "none"), ("binary", "second_period"), ("tumbler", "tumbling")])
def test_verdicts_on_synthetic_lightcurves(kind, verdict):
    t, m, s, g, a = _synthetic(kind)
    c = tb.check(t, m, s, g, a, 7.3, K1=4)
    assert c["verdict"] == verdict
    if verdict != "none":
        # the fundamental (or an equivalent generator of the same combination lattice)
        assert min(abs(x - 19.7) for x in [c["P2_h"]] + c["P2_alternatives_h"]) < 0.05
        assert c["rms_single"] > 3 * c["rms_2d"]
    assert len(c["scan"]["P_h"]) <= c["n_trials"]
    assert isinstance(tb.format_check(c), str)


def test_torque_free_ellipsoid():
    """Projected-area lightcurves of a triaxial ellipsoid in principal-axis rotation and in
    short-axis-mode tumbling (integrated Euler equations)."""
    from scipy.integrate import solve_ivp
    from scipy.spatial.transform import Rotation
    from lcinv import period as per
    t = _epochs(2, n_nights=35, span=100, per_night=0.3, step_min=10) - 2460000.0
    ax_a, ax_b, ax_c = 1.6, 1.1, 0.8
    I = np.array([ax_b ** 2 + ax_c ** 2, ax_a ** 2 + ax_c ** 2, ax_a ** 2 + ax_b ** 2]) / 5

    def rhs(_, s):
        w, q = s[:3], s[3:]
        dw = np.array([(I[1] - I[2]) * w[1] * w[2] / I[0], (I[2] - I[0]) * w[2] * w[0] / I[1],
                       (I[0] - I[1]) * w[0] * w[1] / I[2]])
        qx, qy, qz, qw = q
        wx, wy, wz = w
        dq = 0.5 * np.array([qw * wx + qy * wz - qz * wy, qw * wy + qz * wx - qx * wz,
                             qw * wz + qx * wy - qy * wx, -qx * wx - qy * wy - qz * wz])
        return np.r_[dw, dq]

    obs = np.array([0.3, 0.5, 0.81]) / np.linalg.norm([0.3, 0.5, 0.81])
    rng = np.random.default_rng(3)
    N = len(t)
    g = (np.arange(N) // 80) % 4
    al = np.full(N, 10.0)
    sig = np.full(N, 0.01)
    out = {}
    for name, w0 in (("pa", [0, 0, 2 * np.pi * 24 / 6.0]),
                     ("npa", [0.5 * 2 * np.pi * 24 / 9, 0.3 * 2 * np.pi * 24 / 9, 2 * np.pi * 24 / 9])):
        sol = solve_ivp(rhs, (0, t.max()), np.r_[w0, 0, 0, 0, 1.0], t_eval=t, rtol=1e-10, atol=1e-12)
        q = sol.y[3:].T / np.linalg.norm(sol.y[3:].T, axis=1)[:, None]
        e = Rotation.from_quat(q).inv().apply(obs)
        area = np.sqrt((ax_b * ax_c * e[:, 0]) ** 2 + (ax_a * ax_c * e[:, 1]) ** 2 + (ax_a * ax_b * e[:, 2]) ** 2)
        m = -2.5 * np.log10(area) + rng.normal(0, 0.05, 4)[g] + rng.normal(0, 0.01, N)
        P, c2, _ = per.periodogram(t + 2460000, m, sig, g, al, 1.0, 60, K=4, oversample=3)
        out[name] = tb.check(t + 2460000, m, sig, g, al, P[np.argmin(c2)], K1=4)["verdict"]
    assert out == {"pa": "none", "npa": "tumbling"}


def test_not_tested_and_window():
    t = 2460000.0 + np.r_[np.arange(0, 0.1, 0.01), 300 + np.arange(0, 0.05, 0.01)]
    m = np.zeros(len(t))
    c = tb.check(t, m, np.full(len(t), 0.01), np.zeros(len(t), int), np.full(len(t), 5.0), 6.0)
    assert c["verdict"] == "not_tested"
    assert tb.densest_window(t).sum() == 10


def test_literature_tumbling_flags(tmp_path):
    sb = tmp_path / "sbdb"
    sb.mkdir()
    (sb / "99942.json").write_text(json.dumps({"phys_par": [
        {"name": "rot_per", "value": "30.56", "notes": "NPA rotation (tumbling)", "ref": "LCDB"},
        {"name": "H", "value": "19.7", "notes": "PAR"}]}))
    hits = physpriors.literature_tumbling("99942", cache_dir=str(tmp_path / "pp"), sbdb_dir=str(sb))
    assert len(hits) == 1 and "tumbling" in hits[0]
    (sb / "45.json").write_text(json.dumps({"phys_par": [{"name": "rot_per", "value": "5.699",
                                                           "notes": "PARAMETERS OK"}]}))
    assert physpriors.literature_tumbling("45", cache_dir=str(tmp_path / "pp"), sbdb_dir=str(sb)) == []


def test_fast_rotator_second_period():
    """P1 = 0.4 h with a P2 of 0.3 h: found with the default range (min(1 h, P1/2))."""
    rng = np.random.default_rng(7)
    t = np.concatenate([2460000.0 + n + 0.6 + np.arange(0, 0.12, 0.5 / 1440) for n in range(6)])
    N = len(t)
    g = np.zeros(N, int)
    f1, f2 = 24 / 0.4, 24 / 0.3
    m = 0.3 * np.cos(4 * np.pi * f1 * (t - t[0])) + 0.1 * np.cos(2 * np.pi * f2 * (t - t[0])) + rng.normal(0, 0.01, N)
    c = tb.check(t, m, np.full(N, 0.01), g, np.full(N, 8.0), 0.4, K1=3, K2=2)
    assert c["pmin_h"] == pytest.approx(0.2) and c["verdict"] == "second_period" and abs(c["P2_h"] - 0.3) < 0.002
    c1 = tb.check(t, m, np.full(N, 0.01), g, np.full(N, 8.0), 0.4, K1=3, K2=2, pmin_h=1.0)
    assert c1["verdict"] == "none"                     # the old fixed 1 h limit misses it
    c2 = tb.check(t, m, np.full(N, 0.01), g, np.full(N, 8.0), 0.4, K1=3, K2=2, pmin_h=5.0, pmax_h=2.0)
    assert c2["verdict"] == "not_tested"


def test_few_points_no_nan_and_strict_json(tmp_path):
    """41 points in 5 groups with 6 harmonics (2015 BM510): the 2D model would have more
    parameters than points. Its order is lowered (or the test skipped), and nothing is NaN."""
    from lcinv import jsonio
    rng = np.random.default_rng(4)
    t = np.sort(2457040.0 + np.r_[[rng.uniform(n, n + 0.1, 7) for n in (0, 2, 5, 8, 11, 13)]].ravel())[:41]
    N = len(t)
    g = np.arange(N) % 5
    m = 0.3 * np.cos(2 * np.pi * 24 / 0.0562 * (t - t[0])) + rng.normal(0, 0.1, N)
    c = tb.check(t, m, np.full(N, 0.1), g, np.full(N, 25.0), 0.0562, K1=6, K2=4, window="all")
    vals = [v for v in c.values() if isinstance(v, float)]
    assert all(np.isfinite(vals))
    assert c["verdict"] in ("not_tested", "none", "second_period")
    p = tmp_path / "s.json"
    with open(p, "w") as fh:
        jsonio.dump(dict(a=float("nan"), b=[np.float64(np.inf), 1.0], c=np.arange(2)), fh)
    assert json.loads(p.read_text()) == dict(a=None, b=[None, 1.0], c=[0, 1])
