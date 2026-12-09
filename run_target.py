#!/usr/bin/env python
"""Shape model of one asteroid by designation, from all available data.

  python run_target.py 45
  python run_target.py "2003 QN21" --hybrid
  python run_target.py 3200 --stations X05,T08 --period-source search

Collects the data itself and runs the batch pipeline (batch_shapes.py) for this one target:

  1. MPC ADES observations, all stations, from the MPC Observations API -> <data-dir>/mpc/
  2. DAMIT lightcurves and models (if DAMIT has the asteroid), de-duplicated against the ADES data
     -> <data-dir>/damit/
  3. rotation period to centre the search: DAMIT models, else SsODNet spin solutions, else JPL SBDB
     (LCDB); the period is searched within +-window around it. Without any, or with
     --period-source search, the full period search of run_inversion.py (--pmin to --pmax) is used
  4. absolute photometry (default): H, G1, G2, diameter and albedo, with size priors from SsODNet
     (direct, else thermal-infrared diameters) and taxonomy/Fink priors; --relative to switch off
  5. global convex inversion, optionally contact-binary and hybrid models, convergence reports,
     OBJ files (scaled to the fitted diameter), 3D viewers, model comparison, and the comparison
     with the DAMIT models

Results: <outroot>/<name>/ (global/, hybrid/, ...), <outroot>/<name>/target.json (data and period
sources) and <outroot>/batch_summary.csv (one row per target run this way).

Re-running continues where it stopped (finished stages are skipped); --force reruns everything,
--refresh-data downloads the data again (e.g. after a new Rubin data release).
"""
import argparse
import json
import os
import shlex
import sys

import pandas as pd

import batch_shapes as bs
from lcinv import jsonio  # noqa: E402


def parse(argv=None):
    """Options of run_target.py."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("target", help="asteroid number, name or designation, e.g. 45, Eugenia, '2003 QN21'")
    p.add_argument("--outroot", default="results/targets", help="results root folder")
    p.add_argument("--data-dir", default="data", help="download folder (mpc/, damit/, sbdb/, physpriors/)")
    g = p.add_argument_group("data")
    g.add_argument("--no-damit", dest="damit", action="store_false", help="do not use DAMIT")
    g.add_argument("--stations", default=None,
                   help="use only these MPC station codes, e.g. 'X05' or 'X05,T08,I41' (default: all)")
    g.add_argument("--refresh-data", action="store_true", help="download the data again")
    g.add_argument("--ades-version", default="2022", choices=["2017", "2022"], help="MPC ADES version")
    g.add_argument("--extra-data", nargs="+", default=[], metavar="FILE",
                   help="further lightcurve files (plain CSV with epoch, band, mag, rmsmag, stn and optionally "
                        "calib=relative, phot_band, exptime), e.g. published lightcurves that are not in the MPC "
                        "or DAMIT; see the input-data guide")
    g = p.add_argument_group("period")
    g.add_argument("--period-h", type=float, default=None, help="rotation period to centre the search [h]")
    g.add_argument("--period-source", choices=["auto", "damit", "ssodnet", "sbdb", "search"], default="auto",
                   help="where the centre of the period search comes from; 'search': full search")
    g.add_argument("--window", type=float, default=0.05, help="search window: period x (1 +- window)")
    g = p.add_argument_group("models")
    g.add_argument("--relative", dest="absolute", action="store_false",
                   help="relative photometry only (no H, G1, G2, size and albedo)")
    g.add_argument("--hybrid", action="store_true", help="also run the hybrid model")
    g.add_argument("--binary", action="store_true", help="also run the contact-binary model")
    g.add_argument("--complexity", action="store_true", help="also scan the shape complexity")
    g.add_argument("--npool", type=int, default=2, help="likelihood workers of the global run")
    g.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    g.add_argument("--period-method", choices=["grouped", "full"], default="grouped",
                   help="period search: offsets eliminated per group (fast) or fitted at every trial period")
    g.add_argument("--period-device", choices=["cpu", "gpu"], default="cpu",
                   help="period search on the CPU (NumPy) or the GPU (JAX)")
    g.add_argument("--linear-solver", choices=["grouped", "dense"], default="grouped",
                   help="marginalisation of offsets, colours, size and albedo (dense: full normal equations, "
                        "the slow reference).")
    g.add_argument("--common-args", default="",
                   help="extra options for run_inversion.py and run_hybrid.py, e.g. \"--size-prior ir\"")
    g.add_argument("--inversion-args", default="", help="extra options for run_inversion.py, e.g. \"--nlive 300\"")
    g.add_argument("--hybrid-args", default="", help="extra options for run_hybrid.py")
    g.add_argument("--timeout-h", type=float, default=None, help="time limit per global/hybrid run")
    p.add_argument("--force", action="store_true", help="rerun finished stages")
    p.add_argument("--dry-run", action="store_true", help="collect the data and print the commands only")
    bs._progress_arguments(p)
    return p.parse_args(argv)


def main(argv=None):
    """Command line of run_target.py."""
    a = parse(argv)
    a.data_dir = os.path.abspath(a.data_dir)          # the pipeline steps run from the repository folder
    a.outroot = os.path.abspath(a.outroot)
    from lcinv import mpc, damit, physpriors
    num = bs.horizons_name(a.target)
    name = bs.safe_name(a.target)
    info = dict(target=a.target, name=name)

    # 1. MPC ADES
    ades = os.path.abspath(os.path.join(a.data_dir, "mpc", f"{name}_ades.csv"))
    try:
        ades, n, nph, new = mpc.fetch_ades(num, ades, refresh=a.refresh_data, ades_version=a.ades_version)
        print(f"MPC: {n} observations, {nph} with magnitudes -> {ades}" + ("" if new else " (cached)"))
        info["ades"] = dict(path=ades, n_obs=n, n_phot=nph)
    except mpc.DownloadError as e:
        print(f"MPC: {e}")
        ades = None

    # 2. DAMIT (models are needed here for the period; batch_shapes reuses the cache)
    models, ddir = [], os.path.join(a.data_dir, "damit")
    if a.damit:
        try:
            summ = damit.fetch_all(num, outdir=ddir, ades=ades, refresh=a.refresh_data)
            models = json.load(open(summ["files"]["models"]))
            info["damit_folder"] = os.path.dirname(os.path.abspath(summ["files"]["models"]))
            info["damit"] = {k: summ[k] for k in ("label", "n_lightcurves", "lightcurve_kinds", "n_points_kept",
                                                   "n_models", "dedupe")}
        except LookupError as e:
            print(f"DAMIT: {e}")
        except Exception as e:  # noqa: BLE001
            print(f"DAMIT unavailable: {str(e)[:200]}")
    for p in a.extra_data:
        try:
            bs.check_extra_file(os.path.abspath(p))
        except ValueError as e:
            raise SystemExit(str(e))
    if a.extra_data:
        info["extra_data"] = [os.path.abspath(p) for p in a.extra_data]
        print("extra lightcurve file(s): " + ", ".join(info["extra_data"]))
    if ades is None and not info.get("damit", {}).get("n_points_kept") and not a.extra_data:
        raise SystemExit(f"{a.target}: no photometry from the MPC or DAMIT")

    # 3. period
    if a.period_h:
        per = dict(P_h=a.period_h, source="--period-h")
    elif a.period_source == "search":
        per = None
    else:
        src = ("damit", "ssodnet", "sbdb") if a.period_source == "auto" else (a.period_source,)
        per = physpriors.literature_period(num, damit_models=models, sources=src,
                                           cache_dir=os.path.join(a.data_dir, "physpriors"),
                                           sbdb_dir=os.path.join(a.data_dir, "sbdb"))
    if per:
        print(f"period: {per['P_h']:.6g} h ({per['source']}), searched within +-{100 * a.window:g} %")
        if len({round(x['P_h'], 3) for x in per.get('all', [])}) > 1:
            print("  other literature values: " + ", ".join(f"{x['P_h']:.6g} h ({x['source']})"
                                                         for x in per["all"][1:]))
    else:
        print("period: full search (no literature period, or --period-source search)")
    info["period"] = per
    flags = physpriors.literature_tumbling(num, cache_dir=os.path.join(a.data_dir, "physpriors"),
                                           sbdb_dir=os.path.join(a.data_dir, "sbdb"))
    if flags:
        print("WARNING: the literature flags this target as a possible tumbler (non-principal-axis "
              "rotation), which lcinv does not model:\n  " + "\n  ".join(flags))
    info["literature_tumbling"] = flags

    # 4. + 5. the pipeline
    common = a.common_args
    if a.linear_solver != "grouped":
        common = f"--linear-solver {a.linear_solver} " + common
    inv_extra = ""
    if a.period_method != "grouped":
        inv_extra += f" --period-method {a.period_method}"
    if a.period_device != "cpu":
        inv_extra += f" --period-device {a.period_device}"
    if a.stations:
        common = f"--stations {shlex.quote(a.stations)} " + common
    if a.absolute:
        common = (f"--physpriors-dir {shlex.quote(os.path.join(a.data_dir, 'physpriors'))} ") + common
    row = dict(num=num, period_h=per["P_h"] if per else float("nan"), period_factor=1.0, file=ades or "",
               damit_folder=info.get("damit_folder", ""))
    df = pd.DataFrame([row])
    os.makedirs(os.path.join(a.outroot, name), exist_ok=True)
    jsonio.dump(info, open(os.path.join(a.outroot, name, "target.json"), "w"), indent=1, default=str)
    res = bs.run_batch(df, outroot=a.outroot, data_column="file", data_pattern=(), period_factor=1.0,
                       window=a.window, blind_search=True, download=False, damit=a.damit,
                       damit_dir=ddir, absolute=a.absolute, hybrid=a.hybrid, binary=a.binary,
                       complexity=a.complexity, npool=a.npool, device=a.device, common_args=common,
                       inversion_args=(a.inversion_args + inv_extra).strip(), hybrid_args=a.hybrid_args, timeout_h=a.timeout_h,
                       quiet=a.quiet, progress_interval=a.progress_interval,
                       refresh_data=False, force=a.force, dry_run=a.dry_run,
                       sbdb_dir=os.path.join(a.data_dir, "sbdb"), extra_data=info.get("extra_data", []))
    if a.dry_run:
        return 0
    r = res[res["num"].map(bs.safe_name) == name].iloc[-1].to_dict()
    keys = ("status", "P_rot_h", "lam_maxlike_deg", "bet_maxlike_deg", "global_verdict", "H_V_eff", "D_eff_km",
            "D_vol_km", "pV", "G1", "G2", "size_prior", "damit_best_model", "damit_pole_sep_deg",
            "viewer_global", "viewer_hybrid")
    print("\n" + "\n".join(f"  {k}: {r[k]}" for k in keys if k in r and pd.notna(r[k])))
    return 0 if r.get("status", "").startswith("done") else 1


if __name__ == "__main__":
    sys.exit(main())
