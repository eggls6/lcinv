#!/usr/bin/env python
"""Download everything DAMIT has for an asteroid and convert it for lcinv.

  python damit_fetch.py 45                                  -> data/damit/45/
  python damit_fetch.py 45 --ades data/45_ades.csv          (drop points already in the ADES file)
  python damit_fetch.py "2003 QN21" --outdir data/damit --refresh

Writes, under <outdir>/<number or designation>/:
  lightcurves_lcinv.csv       all DAMIT lightcurves in the lcinv format with their own geometry
                              (no Horizons query needed), de-duplicated against --ades
  lightcurves_all_lcinv.csv   the same before de-duplication
  models.json                 every DAMIT model: spin, period, scattering, size, fields, files
  references.json             references of the lightcurves
  damit_summary.json          counts, models and the de-duplication report
Raw downloads (lc.json, model pages, spin.txt, shape.obj) are cached in <outdir>/cache.

Fit them alone or together with survey data:
  python run_inversion.py data/damit/45/lightcurves_lcinv.csv --designation 45 --outdir results/45_damit
  python run_inversion.py data/45_ades.csv data/damit/45/lightcurves_lcinv.csv --designation 45 --absolute
and compare with the DAMIT models:
  python compare_damit.py results/45_damit --damit data/damit/45
"""
import argparse
import sys

from lcinv import damit


def parse(argv=None):
    """Options of damit_fetch.py."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("target", help="asteroid number, name or designation")
    p.add_argument("--outdir", default="data/damit", help="output folder")
    p.add_argument("--ades", default=None, help="ADES file of the same target: drop DAMIT points it already has")
    p.add_argument("--tol-days", type=float, default=0.002,
                   help="time tolerance for duplicates [d] (DAMIT's time scale is not documented: UTC or TT)")
    p.add_argument("--lc-frac", type=float, default=0.5,
                   help="drop a whole DAMIT lightcurve when this fraction of its points are duplicates")
    p.add_argument("--dense-err", type=float, default=0.01,
                   help="uncertainty given to points of dense lightcurves [mag] (DAMIT has none)")
    p.add_argument("--sparse-err", type=float, default=0.10,
                   help="uncertainty given to points of sparse lightcurves [mag]")
    p.add_argument("--refresh", action="store_true", help="download again instead of using the cache")
    return p.parse_args(argv)


def main(argv=None):
    """Command line of damit_fetch.py."""
    a = parse(argv)
    try:
        damit.fetch_all(a.target, outdir=a.outdir, refresh=a.refresh, dense_err=a.dense_err,
                        sparse_err=a.sparse_err, ades=a.ades, tol_days=a.tol_days, lc_frac=a.lc_frac)
    except LookupError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
