"""Benchmark of the linear-parameter marginalisation: grouped elimination against the dense GLS.

Times the jitted marginal log-likelihood of the linear block and its gradient (what the inner
shape optimisation evaluates) for N points spread over a growing number of photometric groups,
and checks the agreement of the two solvers. Writes a CSV and, with --plot, a figure.

    python tools/bench_linear_solver.py --n 25000 --groups 3 10 30 100 300 1000 --plot fig.pdf
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from lcinv import absphot, photometry as ph  # noqa: E402


def make_spec(ng, rng):
    bands = ["g", "r", "i", "o", "c", "V", "G"]
    stations = ["X05", "T05", "T08", "I41", "F51", "F52", "G96", "703", "258"]
    groups = []
    for j in range(ng):
        b, s = bands[j % len(bands)], stations[j % len(stations)]
        groups.append(dict(label=f"{s}:{b}:{j}", band=b, station=s, calib_sd=ph.calib_sd(s)))
    return absphot.AbsSpec(groups, size=dict(mu=np.log(3.0), sd=0.2, kind="eff", source="bench"))


def timed(f, *args, reps=5):
    jax.block_until_ready(f(*args))
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        t.append(time.perf_counter() - t0)
    return float(np.median(t))


def run(n, groups, reps, max_dense_groups, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for ng in groups:
        spec = make_spec(ng, rng)
        gidx = np.sort(np.r_[np.arange(ng), rng.integers(0, ng, n - ng)])
        y = jnp.asarray(rng.normal(15, 0.3, n))
        s2 = jnp.asarray(rng.uniform(1e-4, 4e-3, n))
        row = dict(n=n, groups=ng, m=spec.n_gamma())
        res = {}
        for method in ("grouped", "dense"):
            if method == "dense" and ng > max_dense_groups:
                continue
            B = absphot.LinearBlock(spec, gidx, method)
            gj, ng_ = jnp.asarray(B.gidx), B.ng
            seg = lambda v, gj=gj, ng_=ng_: jax.ops.segment_sum(v, gj, num_segments=ng_)  # noqa: E731

            def marg(ystar, B=B, seg=seg):
                _, _, nll, corr, _ = B.solve(jnp, ystar, s2, 0.0, seg)
                return -nll + corr
            f = jax.jit(marg)
            fg = jax.jit(jax.value_and_grad(marg))
            row[f"{method}_value_s"] = timed(f, y, reps=reps)
            row[f"{method}_grad_s"] = timed(fg, y, reps=reps)
            res[method] = fg(y)
        if "dense" in res:
            (v1, g1), (v2, g2) = res["grouped"], res["dense"]
            row["dlogL"] = abs(float(v1 - v2))
            row["dgrad_max"] = float(jnp.max(jnp.abs(g1 - g2)))
        rows.append(row)
        print(row, flush=True)
    return rows


def full_likelihood(n, groups, reps=2, lmax=4, nfacets=400, seed=3):
    """Wall time of one global-layer likelihood call (inner shape optimisation included) in
    absolute mode, for both solvers. Synthetic main-belt geometry from ``tests/synthetic_abs``."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
    from synthetic_abs import survey_geometry, make_D
    from lcinv.convex import ConvexInversion
    rng = np.random.default_rng(seed)
    per = 25
    geo = survey_geometry(n_nights=n // per, per_night=per, span_days=3000.0, seed=seed)
    m = len(geo["t"])
    mag = 15 + 0.15 * np.sin(4 * np.pi * geo["t"] * 24 / 5.3) + 0.03 * geo["alpha"] + rng.normal(0, 0.02, m)
    out = []
    for ng in groups:
        bands = np.array(["g", "r", "i", "o", "c", "V"])
        night = np.unique(np.floor(geo["t"] - 0.5), return_inverse=True)[1]
        gid = rng.integers(0, ng, night.max() + 1)[night]          # one station/band per night
        gid[:ng] = np.arange(ng)
        stations = np.array([f"S{j:04d}" for j in gid])
        D = make_D(geo, bands[gid % len(bands)], stations, mag, np.full(m, 0.02))
        spec = absphot.AbsSpec(absphot.group_metadata(D), size=dict(mu=np.log(3.0), sd=0.2, kind="eff", source="b"))
        th = jnp.asarray([40.0, 35.0, 5.3, np.log(0.02)])
        row = dict(n=m, groups=len(spec.groups))
        for method in ("grouped", "dense"):
            M = ConvexInversion(geo["t"], mag, D["err"], D["band_idx"], geo["alpha"], geo["e_sun"], geo["e_obs"],
                                lmax=lmax, nfacets=nfacets, absolute=spec, linear_solver=method)
            row[f"{method}_s"] = timed(lambda x: M.loglike_jit(x)["logL"], th, reps=reps)
            row[f"{method}_logL"] = float(M.loglike_jit(th)["logL"])
        out.append(row)
        print(row, flush=True)
    return out


def slope_conditioning(n_lc=60, per=40, seed=1):
    """Relative mode: error of the phase slope from the closed form and the dense solve against an
    extended-precision reference, as the phase-angle spread within each lightcurve shrinks."""
    rng = np.random.default_rng(seed)
    out = []
    for spread in (10.0, 1.0, 0.1, 1e-2, 1e-3, 1e-4):
        g = np.repeat(np.arange(n_lc), per)
        alpha0 = rng.uniform(3, 30, n_lc)
        alpha = alpha0[g] + rng.uniform(-0.5, 0.5, g.size) * spread
        y = rng.normal(0, 0.02, g.size) + 0.03 * alpha + rng.normal(0, 0.3, n_lc)[g]
        W = 1.0 / rng.uniform(1e-4, 4e-4, g.size)
        X = np.c_[np.eye(n_lc)[g], alpha]
        seg = lambda v: np.bincount(g, weights=v, minlength=n_lc)  # noqa: E731
        b0, _ = absphot.offsets_and_slope(np, y, W, alpha, seg)              # one pass
        b1, _ = absphot.offsets_and_slope(np, y, W, alpha, seg, g)           # centred (default in the models)
        b2, _ = absphot.offsets_and_slope_dense(np, X, y, W)
        # reference: centre alpha within each group (exact reformulation, well conditioned)
        L = np.longdouble
        a, yy, w = alpha.astype(L), y.astype(L), W.astype(L)
        wg = np.array([w[g == j].sum() for j in range(n_lc)])
        am = np.array([(w[g == j] * a[g == j]).sum() for j in range(n_lc)]) / wg
        ym = np.array([(w[g == j] * yy[g == j]).sum() for j in range(n_lc)]) / wg
        da, dy = a - am[g], yy - ym[g]
        ref = float((w * da * dy).sum() / (w * da * da).sum())
        sd = float(1.0 / np.sqrt((w * da * da).sum()))
        out.append(dict(spread_deg=spread, slope_ref=ref, slope_sd=sd,
                        err_onepass=abs(b0[-1] - ref), err_grouped=abs(b1[-1] - ref), err_dense=abs(b2[-1] - ref)))
        print(out[-1], flush=True)
    return out


def plot(rows, cond, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ng = np.array([r["groups"] for r in rows])
    for method, mk in (("grouped", "o-"), ("dense", "s--")):
        sel = np.array([f"{method}_grad_s" in r for r in rows])
        t = np.array([r.get(f"{method}_grad_s", np.nan) for r in rows])
        ax[0].loglog(ng[sel], 1e3 * t[sel], mk, label=f"{method}: value + gradient")
        t = np.array([r.get(f"{method}_value_s", np.nan) for r in rows])
        ax[0].loglog(ng[sel], 1e3 * t[sel], mk, alpha=0.4, label=f"{method}: value")
    ax[0].set_xlabel("photometric groups")
    ax[0].set_ylabel("time per evaluation [ms]")
    ax[0].set_title(f"(a) N = {rows[0]['n']} points, CPU")
    ax[0].legend(fontsize=8)
    sp = np.array([c["spread_deg"] for c in cond])
    ax[1].loglog(sp, [c["err_onepass"] / c["slope_sd"] for c in cond], "^:", label="grouped, one-pass sums (0.3.2)")
    ax[1].loglog(sp, [c["err_grouped"] / c["slope_sd"] for c in cond], "o-", label="grouped, centred (0.3.3)")
    ax[1].loglog(sp, [c["err_dense"] / c["slope_sd"] for c in cond], "s--", label="dense (LU solve)")
    ax[1].set_xlabel("phase-angle spread within each lightcurve [deg]")
    ax[1].set_ylabel("slope error / posterior sd")
    ax[1].set_title("(b) relative mode, float64")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=25000, help="number of points")
    p.add_argument("--groups", type=int, nargs="+", default=[3, 10, 30, 100, 300, 1000])
    p.add_argument("--reps", type=int, default=5, help="timed repetitions (median)")
    p.add_argument("--max-dense-groups", type=int, default=1000, help="skip the dense solver above this")
    p.add_argument("--csv", default="bench_linear_solver.csv")
    p.add_argument("--plot", default=None, help="figure path")
    p.add_argument("--full", type=int, nargs="*", default=None, metavar="GROUPS",
                   help="also time full global-layer likelihood calls for these group counts")
    p.add_argument("--full-n", type=int, default=10000, help="points for --full")
    a = p.parse_args(argv)
    if a.full:
        full = full_likelihood(a.full_n, a.full)
        with open(os.path.splitext(a.csv)[0] + "_full.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(full[0]))
            w.writeheader()
            w.writerows(full)
    rows = run(a.n, a.groups, a.reps, a.max_dense_groups)
    cond = slope_conditioning()
    keys = sorted({k for r in rows for k in r})
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.splitext(a.csv)[0] + "_slope.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(cond[0]))
        w.writeheader()
        w.writerows(cond)
    if a.plot:
        plot(rows, cond, a.plot)


if __name__ == "__main__":
    main()
