#!/usr/bin/env python
"""Compare an lcinv result with the DAMIT models of the same asteroid.

  python compare_damit.py results/45 --damit data/damit/45              (global or hybrid folder)
  python compare_damit.py results/45 --damit data/damit/45 --residuals  (also fit the DAMIT shapes
                                                                          to the run's data)

For each DAMIT model (models.json of damit_fetch.py):
  * angular distance of its pole to the lcinv posterior (median, fraction of samples within 10
    and 20 deg) and to the lcinv max-likelihood / best pole, and the same for the mirror pole
    (lambda + 180, -beta), which photometry often cannot tell apart;
  * period difference, in hours and in posterior standard deviations;
  * diameter: DAMIT's equivalent (volume-equivalent) diameter, if the model is size-calibrated,
    against lcinv's D_vol from an --absolute run;
  * with --residuals: the DAMIT shape and spin evaluated with lcinv's forward model (Lommel-Seeliger
    + Lambert, DAMIT's c_L) on the run's data, with free offsets per photometric group and a linear
    phase slope, and its rms against that of the lcinv fit. Shadowing is ignored (approximate for
    non-convex DAMIT models).

Writes <run>/compare_damit.json and compare_damit.md.
"""
import argparse
import json
import os

import numpy as np
from lcinv import jsonio  # noqa: E402


def _vec(lam, bet):
    l, b = np.radians(lam), np.radians(bet)
    return np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], -1)


def _sep(v, lam, bet):
    return np.degrees(np.arccos(np.clip(v @ _vec(lam, bet), -1, 1)))


def lcinv_posterior(run):
    """Pole/period samples, best pole, period and absolute summary of a global or hybrid run."""
    if os.path.exists(os.path.join(run, "nested_results.pkl")):
        from lcinv import sampler
        R = sampler.load(os.path.join(run, "nested_results.pkl"))
        s = json.load(open(os.path.join(run, "summary.json")))
        post = np.asarray(R["post"])
        th = s["max_likelihood"]["theta"]
        return dict(kind="convex", lam=post[:, 0], bet=post[:, 1], P=post[:, 2], best=(th[0] % 360, th[1], th[2]),
                    absolute=s.get("absolute"), summary=s)
    s = json.load(open(os.path.join(run, "summary_hybrid.json")))
    from lcinv.hybrid import naming
    lam, bet, P, w = [], [], [], []
    for k, f in naming.posterior_files(run):
        z = np.load(f)
        info = naming.state_info(s, k)
        wt = info.get("weight_local_laplace", 1.0)
        lam.append(z["lam"]), bet.append(z["bet"]), P.append(z["P"]), w.append(np.full(len(z["lam"]), wt / len(z["lam"])))
    lam, bet, P, w = map(np.concatenate, (lam, bet, P, w))
    rng = np.random.default_rng(1)
    i = rng.choice(len(lam), size=min(4000, len(lam)), p=w / w.sum())
    st = max(s["spin_states"], key=lambda r: r.get("weight_local_laplace", 0))
    best = (*st["pole"]["mean_pole"], st["P_h"][1])
    return dict(kind="hybrid", lam=lam[i], bet=bet[i], P=P[i], best=best, absolute=s.get("absolute"), summary=s)


def compare(post, models):
    """Comparison rows, one per DAMIT model with a spin."""
    v = _vec(post["lam"], post["bet"])
    sdP = float(np.std(post["P"]))
    rows = []
    for m in models:
        if m.get("lambda") is None or m.get("beta") is None:
            continue
        lam, bet, P = float(m["lambda"]), float(m["beta"]), m.get("period")
        row = dict(model_id=m["id"], damit_pole=[lam, bet], damit_P_h=P, nonconvex=m.get("nonconvex"),
                   references=m.get("references"), version=m.get("version"))
        for tag, (l, b) in (("pole", (lam, bet)), ("mirror", ((lam + 180.0) % 360.0, -bet))):
            d = _sep(v, l, b)
            row[tag] = dict(median_sep_deg=float(np.median(d)), frac_within_10deg=float(np.mean(d < 10)),
                            frac_within_20deg=float(np.mean(d < 20)),
                            sep_to_best_deg=float(_sep(_vec(*post["best"][:2])[None], l, b)[0]))
        if P:
            row["dP_h"] = float(np.median(post["P"]) - P)
            row["dP_sigma"] = float(row["dP_h"] / sdP) if sdP > 1e-9 else None
        if m.get("calibrated_size") and m.get("equiv_diameter_km"):
            row["damit_D_km"] = [m["equiv_diameter_km"], m.get("equiv_diameter_err_km")]
            ab = post.get("absolute") or {}
            if ab.get("D_vol_km"):
                row["lcinv_D_vol_km"] = ab["D_vol_km"]
                row["D_ratio"] = float(ab["D_vol_km"][1] / m["equiv_diameter_km"])
        rows.append(row)
    return rows


def residuals(run, models):
    """rms of each DAMIT model on the run's data (free group offsets and phase slope) vs lcinv's."""
    from lcinv import rebuild, damit
    kind = rebuild.run_kind(run)
    if kind == "convex":
        D, M, s, R = rebuild.global_run(run)
        rms_lcinv = s["fit_quality"]["rms_mag"]
    elif kind == "hybrid":
        D, _, states, s = rebuild.hybrid_run(run)
        rms_lcinv = min(st["fit_quality"]["rms_mag"] for st in s["spin_states"])
    else:
        raise SystemExit(f"{run}: not a global or hybrid results folder")
    X = np.c_[np.eye(len(D["bands"]))[D["band_idx"]], D["alpha"]]
    W = 1.0 / np.asarray(D["err"]) ** 2
    out = []
    for m in models:
        shape = m.get("paths", {}).get("shape.obj")
        spin = m.get("spin")
        if not shape or not spin or not os.path.exists(shape):
            continue
        v, f = damit.read_obj(shape)
        cl = m.get("p1") if m.get("scattering_model") in (None, "LSL") else None
        if cl is None and m.get("scattering_model") in (None, "LSL"):
            cl = (spin.get("scattering") or [None])[0]
        cl = 0.1 if cl is None else float(cl)
        L = damit.model_brightness(v, f, spin, D["t"], D["e_sun"], D["e_obs"], c_lambert=cl)
        y = D["mag"] + 2.5 * np.log10(L)
        beta = np.linalg.solve((X.T * W) @ X, (X.T * W) @ y)
        r = y - X @ beta
        out.append(dict(model_id=m["id"], rms_mag=float(np.sqrt(np.mean(r ** 2))), rms_lcinv_mag=float(rms_lcinv),
                        c_lambert=cl, nonconvex=m.get("nonconvex"),
                        note="no shadowing (approximate for non-convex models)" if m.get("nonconvex") else ""))
    return out


def main(argv=None):
    """Command line of compare_damit.py."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="results folder of run_inversion.py or run_hybrid.py")
    p.add_argument("--damit", required=True, help="folder written by damit_fetch.py (with models.json)")
    p.add_argument("--residuals", action="store_true", help="evaluate the DAMIT shapes on the run's data")
    a = p.parse_args(argv)
    models = json.load(open(os.path.join(a.damit, "models.json")))
    post = lcinv_posterior(a.run)
    rows = compare(post, models)
    res = residuals(a.run, models) if a.residuals else None
    out = dict(run=a.run, run_kind=post["kind"], lcinv_best=list(map(float, post["best"])),
               lcinv_P_h=[float(x) for x in np.percentile(post["P"], [16, 50, 84])],
               lcinv_absolute=post.get("absolute"), models=rows, residuals=res)
    jsonio.dump(out, open(os.path.join(a.run, "compare_damit.json"), "w"), indent=1)
    conv = (post["summary"].get("convergence") or {}).get("verdict") if post["kind"] == "convex" else None
    warn = ([f"**Warning:** the lcinv run is not converged ({conv}); see check_convergence.py.", ""]
            if conv and conv != "ok" else [])
    lines = [f"# lcinv vs DAMIT: {a.run}", "", *warn,
             f"lcinv best pole ({post['kind']}): lambda {post['best'][0]:.1f}, beta {post['best'][1]:.1f}, "
             f"P {np.median(post['P']):.6f} h", "",
             "| DAMIT model | pole (lam, bet) | P [h] | median sep pole / mirror [deg] | within 20 deg pole / mirror "
             "| dP [h] (sigma) | D DAMIT / lcinv D_vol [km] |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        dd = ""
        if r.get("damit_D_km"):
            dd = f"{r['damit_D_km'][0]:.4g}" + (f" / {r['lcinv_D_vol_km'][1]:.4g}" if r.get("lcinv_D_vol_km") else "")
        dp = f"{r['dP_h']:+.2e} ({r['dP_sigma']:+.1f})" if r.get("dP_h") is not None and r.get("dP_sigma") is not None else ""
        lines.append(f"| {r['model_id']} | {r['damit_pole'][0]:.0f}, {r['damit_pole'][1]:.0f} | {r['damit_P_h']} | "
                     f"{r['pole']['median_sep_deg']:.1f} / {r['mirror']['median_sep_deg']:.1f} | "
                     f"{r['pole']['frac_within_20deg']:.2f} / {r['mirror']['frac_within_20deg']:.2f} | {dp} | {dd} |")
    if res:
        lines += ["", "| DAMIT model | rms on this data [mmag] | lcinv rms [mmag] | note |", "|---|---|---|---|"]
        lines += [f"| {r['model_id']} | {1000 * r['rms_mag']:.1f} | {1000 * r['rms_lcinv_mag']:.1f} | {r['note']} |" for r in res]
    open(os.path.join(a.run, "compare_damit.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
