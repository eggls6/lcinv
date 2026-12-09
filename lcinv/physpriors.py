"""Physical priors for the absolute mode: size (thermal infrared and direct measurements),
taxonomy, phase-function and colour priors from Fink, all cached on disk.

Sources
-------
* **SsODNet** (Berthier et al. 2023): the ``diamalbedo`` collection of the dataCloud lists every
  published diameter with its method (NEATM, STM, TPM, occultation, ADAM, radar, ...), and the
  ssoCard gives the taxonomic class.
* **Fink SSOFT** (ZTF; Carry et al. 2024, Xenos et al. 2026): per-band H, G1, G2 of the SOCCA or
  sHG1G2 fits, the pole and the ellipsoid axis ratios. The period is never used.

Size prior from the literature
------------------------------
Each measurement gets an uncertainty in ln D of at least a method floor (`METHOD_FLOOR`),
because quoted errors of thermal-model fits are formal and the models have systematic errors
(NEATM about 10-20 % for NEOs, STM/FRM more). Only one tier is used: volume-equivalent
direct measurements (ADAM, radar, spacecraft, lightcurve + occultation/AO models) if any, else
area-equivalent direct measurements (occultations, imaging), else thermal-infrared ones.
Within the tier, values further than ``max(3 sigma_i, 0.4)`` in ln D from the weighted median
are rejected (catches the occasional order-of-magnitude outlier), and the combined sd is never
smaller than the median single-measurement sd divided by sqrt(min(n_refs, 3)): many thermal
estimates reuse the same NEOWISE data and are not independent.

IR albedos are not used: they are derived from a catalogue H, while the model fits its own H.
The albedo prior comes from the taxonomic complex (Mahlke et al. 2021) or a population default.
"""
import json
import os
import re
import time

import numpy as np

from lcinv import photometry as ph

SSODNET_DATACLOUD = os.environ.get("LCINV_SSODNET_DATACLOUD",
                                   "https://ssp.imcce.fr/webservices/ssodnet/api/datacloud.php")
SSODNET_SSOCARD = os.environ.get("LCINV_SSODNET_SSOCARD", "https://ssp.imcce.fr/webservices/ssodnet/api/ssocard/")
FINK_ZTF = os.environ.get("LCINV_FINK_ZTF", "https://api.ztf.fink-portal.org/api/v1/ssoft")
FINK_LSST = os.environ.get("LCINV_FINK_LSST", "https://api.lsst.fink-portal.org/api/v1/ssoft")

#: Diameter methods by tier and the floor of their uncertainty in ln D.
METHOD_TIER = {
    # volume-equivalent, direct
    "ADAM": "vol", "SPACE": "vol", "Radar": "vol", "Radar-LC": "vol", "KOALA": "vol", "SAGE": "vol",
    "LC+IM": "vol", "LC+OCC": "vol", "LC+AO": "vol", "LC+TPM": "vol", "Bin-Genoide": "vol",
    # area-equivalent, direct
    "OCC": "eff", "IM": "eff", "IM-PSF": "eff", "Interferometry": "eff", "TE-IM": "eff",
    # thermal infrared (area-equivalent)
    "NEATM": "ir", "STM": "ir", "FRM": "ir", "TPM": "ir", "NESTM": "ir",
}
METHOD_FLOOR = {"ADAM": 0.03, "SPACE": 0.02, "Radar": 0.05, "Radar-LC": 0.05, "KOALA": 0.04, "SAGE": 0.05,
                "LC+IM": 0.05, "LC+OCC": 0.05, "LC+AO": 0.05, "LC+TPM": 0.08, "Bin-Genoide": 0.05,
                "OCC": 0.06, "IM": 0.10, "IM-PSF": 0.15, "Interferometry": 0.08, "TE-IM": 0.10,
                "TPM": 0.10, "NEATM": 0.15, "NESTM": 0.15, "STM": 0.25, "FRM": 0.25}
TIER_ORDER = ("vol", "eff", "ir")


# ----------------------------------------------------------------------------- HTTP with cache
def _slug(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s)).strip("_")


def _cached(path, fetch, refresh=False):
    if path and os.path.exists(path) and not refresh:
        with open(path) as f:
            return json.load(f)
    data = fetch()
    if path is not None and data is not None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f)
    return data


def _http_get_json(url, params=None, timeout=60):
    import urllib.parse
    if params:
        url = url + ("&" if "?" in url else "?") + urllib.parse.urlencode(params, safe=":")
    try:
        import requests
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "lcinv"})
        r.raise_for_status()
        return r.json()
    except ImportError:
        import urllib.request
        req = urllib.request.Request(url, headers={"User-Agent": "lcinv"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())


def _http_post_json(url, payload, timeout=60):
    try:
        import requests
        r = requests.post(url, json=payload, timeout=timeout, headers={"User-Agent": "lcinv"})
        r.raise_for_status()
        return r.json()
    except ImportError:
        import urllib.request
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "User-Agent": "lcinv"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())


def target_name(designation):
    """SsODNet/Fink query string for a designation: number, name or unpacked provisional
    designation (packed ones are unpacked)."""
    d = str(designation).strip()
    try:
        from lcinv.ephem import unpack_designation
        u = unpack_designation(d)
        if u:
            d = str(u)
    except Exception:  # noqa: BLE001
        pass
    return d


# ----------------------------------------------------------------------------- SsODNet
def ssodnet_diamalbedo(designation, cache_dir="data/physpriors", refresh=False, timeout=60):
    """All diameter/albedo entries of the SsODNet dataCloud for a target (cached JSON).

    Returns
    -------
    list of dict
        Entries with ``diameter``, ``err_diameter_up``, ``err_diameter_down``, ``method``,
        ``shortbib``, ``bibref`` (and albedo fields); empty if SsODNet has none.
    """
    name = target_name(designation)
    path = os.path.join(cache_dir, f"ssodnet_diamalbedo_{_slug(name)}.json") if cache_dir else None

    def fetch():
        j = _http_get_json(SSODNET_DATACLOUD, {"-name": "a:" + name.replace(" ", "_"), "-resource": "diamalbedo",
                                               "-mime": "json", "-from": "lcinv"}, timeout=timeout)
        return j
    j = _cached(path, fetch, refresh)
    return parse_diamalbedo(j)


def parse_diamalbedo(j):
    """Entries of a dataCloud ``diamalbedo`` answer (see `ssodnet_diamalbedo`)."""
    out = []
    for d in (j or {}).get("data", []) or []:
        dc = d.get("datacloud", {})
        if isinstance(dc, dict):
            out += [e for e in dc.get("diamalbedo", []) or [] if e.get("diameter")]
    return out


def ssodnet_ssocard(designation, cache_dir="data/physpriors", refresh=False, timeout=60):
    """The ssoCard of a target (cached JSON), or None."""
    name = target_name(designation)
    path = os.path.join(cache_dir, f"ssodnet_ssocard_{_slug(name)}.json") if cache_dir else None
    return _cached(path, lambda: _http_get_json(SSODNET_SSOCARD + name.replace(" ", "_"), timeout=timeout), refresh)


def taxonomy_from_ssocard(card):
    """``(class, complex)`` of an ssoCard, or ``(None, None)``."""
    try:
        t = card["parameters"]["physical"]["taxonomy"]
        return t.get("class"), t.get("complex")
    except (KeyError, TypeError):
        return None, None


def _entry_sd(e):
    D = float(e["diameter"])
    up = e.get("err_diameter_up")
    lo = e.get("err_diameter_down", e.get("err_diameter_low"))
    errs = [abs(float(x)) for x in (up, lo) if x not in (None, "", 0, 0.0)]
    floor = METHOD_FLOOR.get(e.get("method"), 0.25)
    if not errs:
        return 1.5 * floor
    return max(float(np.mean(errs)) / D, floor)


def combine_diameters(entries, tiers=TIER_ORDER, reject_floor=0.4, n_eff_cap=3):
    """Robust size prior from literature diameters (see the module docstring).

    Parameters
    ----------
    entries : list of dict
        ``diamalbedo`` entries.
    tiers : sequence of {'vol', 'eff', 'ir'}
        Tiers allowed, in order of preference (e.g. ``('ir',)`` for thermal infrared only).

    Returns
    -------
    dict or None
        ``mu`` (ln D/km), ``sd``, ``kind`` ('vol' or 'eff'), ``source``, ``used`` and
        ``rejected`` (the entries), ``tier``; None if no usable entry.
    """
    for tier in tiers:
        es = [e for e in entries if METHOD_TIER.get(e.get("method")) == tier and float(e["diameter"]) > 0]
        if not es:
            continue
        lnD = np.log([float(e["diameter"]) for e in es])
        sd = np.array([_entry_sd(e) for e in es])
        w = 1.0 / sd ** 2
        order = np.argsort(lnD)
        cw = np.cumsum(w[order]) / w.sum()
        med = lnD[order][np.searchsorted(cw, 0.5)]
        keep = np.abs(lnD - med) <= np.maximum(3 * sd, reject_floor)
        if not keep.any():
            continue
        lk, sk, wk = lnD[keep], sd[keep], w[keep]
        mu = float(np.sum(wk * lk) / wk.sum())
        sd_comb = float(np.sqrt(1.0 / wk.sum()))
        refs = {e.get("bibref") or e.get("shortbib") for e, k in zip(es, keep) if k}
        n_eff = max(1, min(len(refs), n_eff_cap))
        sd_floor = float(np.median(sk)) / np.sqrt(n_eff)
        scatter = float(np.sqrt(np.sum(wk * (lk - mu) ** 2) / wk.sum())) if len(lk) > 1 else 0.0
        sdf = max(sd_comb, sd_floor, scatter)
        used = [dict(D_km=float(e["diameter"]), sd_ln=float(s), method=e.get("method"), ref=e.get("shortbib"))
                for e, s, k in zip(es, sd, keep) if k]
        rej = [dict(D_km=float(e["diameter"]), method=e.get("method"), ref=e.get("shortbib"))
               for e, k in zip(es, keep) if not k]
        kind = "vol" if tier == "vol" else "eff"
        label = {"vol": "direct, volume-equivalent", "eff": "direct, area-equivalent", "ir": "thermal infrared"}[tier]
        return dict(mu=mu, sd=sdf, kind=kind, tier=tier, used=used, rejected=rej,
                    source=f"SsODNet diamalbedo, {label}: {len(used)} value(s) from {len(refs)} reference(s)"
                           + (f", {len(rej)} rejected" if rej else ""))
    return None


# ----------------------------------------------------------------------------- Fink
def fink_ssoft(designation, flavors=("SOCCA", "SHG1G2"), survey="ztf", cache_dir="data/physpriors",
               refresh=False, timeout=90):
    """The first Fink SSOFT record found for the target among `flavors` (cached), or None.

    Returns
    -------
    dict or None
        The record with an added ``"flavor"`` key.
    """
    name = target_name(designation)
    url = FINK_ZTF if survey == "ztf" else FINK_LSST
    for fl in flavors:
        path = os.path.join(cache_dir, f"fink_{survey}_{fl}_{_slug(name)}.json") if cache_dir else None

        def fetch(fl=fl):
            key = "sso_number" if name.isdigit() else "sso_name"
            try:
                return _http_post_json(url, {key: name, "flavor": fl, "output-format": "json"}, timeout=timeout)
            except Exception as e:  # noqa: BLE001 - Fink answers 500 for unknown flavor/object pairs
                return {"error": str(e)[:200]}
        j = _cached(path, fetch, refresh)
        if isinstance(j, list) and j:
            rec = dict(j[0])
            rec["flavor"] = fl
            rec["survey"] = survey
            return rec
    return None


def _num(rec, k):
    try:
        v = float(rec.get(k))
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


ZTF_BANDS = {"1": "g", "2": "r"}


def fink_priors(rec, inflate=2.0, max_err_G=0.25, colour_range=(0.2, 1.0), max_err_colour=0.15):
    """Quality-gated priors from a Fink SSOFT record.

    Uses only what is physically plausible: (G1, G2) inside the Oszkiewicz et al. (2026) domain
    with errors below `max_err_G` (per band, averaged), and the colour g - r from the per-band H
    when within `colour_range` and with error below `max_err_colour`. Uncertainties are multiplied
    by `inflate` (the SSOFT errors come from the least-squares Jacobian). The pole (and its mirror)
    and the axis ratios are returned for reporting and optional priors; the period is never used.

    Returns
    -------
    dict
        ``G`` (or None), ``colours`` (band -> (mean of C_b - C_r offset, sd)), ``pole`` (two ecliptic
        (lambda, beta) pairs or None), ``pole_sd_deg``, ``ab``, ``ac``, ``notes`` (why parts were
        rejected).
    """
    notes = []
    if rec is None:
        return dict(G=None, colours={}, pole=None, ab=None, ac=None, notes=["no Fink record"])
    if rec.get("fit") not in (0, "0", None) or (rec.get("status") is not None and int(rec.get("status")) < 1):
        notes.append(f"fit flag {rec.get('fit')}, status {rec.get('status')}: record not used")
        return dict(G=None, colours={}, pole=None, ab=None, ac=None, notes=notes, flavor=rec.get("flavor"))
    survey = rec.get("survey", "ztf")
    keys = ZTF_BANDS if survey == "ztf" else {b: b for b in "ugrizy"}
    Gs = []
    for k, b in keys.items():
        g1, g2 = _num(rec, f"G1_{k}"), _num(rec, f"G2_{k}")
        e1, e2 = _num(rec, f"err_G1_{k}"), _num(rec, f"err_G2_{k}")
        if None in (g1, g2, e1, e2):
            continue
        if not ph.in_domain(g1, g2, margin=0.01):
            notes.append(f"band {b}: (G1, G2) = ({g1:.2f}, {g2:.2f}) outside the domain")
            continue
        if max(e1, e2) > max_err_G:
            notes.append(f"band {b}: G errors ({e1:.2f}, {e2:.2f}) too large")
            continue
        Gs.append((g1, g2, e1, e2))
    G = None
    if Gs:
        a = np.array(Gs)
        w1, w2 = 1 / a[:, 2] ** 2, 1 / a[:, 3] ** 2
        mu = [float(np.sum(w1 * a[:, 0]) / w1.sum()), float(np.sum(w2 * a[:, 1]) / w2.sum())]
        sd = [max(inflate * float(np.sqrt(1 / w1.sum())), 0.08), max(inflate * float(np.sqrt(1 / w2.sum())), 0.05)]
        G = dict(mu=mu, sd=sd)
    colours = {}
    href = (_num(rec, "H_2"), _num(rec, "err_H_2")) if survey == "ztf" else (_num(rec, "H_r"), _num(rec, "err_H_r"))
    for k, b in keys.items():
        if b == "r" or href[0] is None:
            continue
        h, e = _num(rec, f"H_{k}"), _num(rec, f"err_H_{k}")
        if h is None or e is None:
            continue
        c, ec = h - href[0], float(np.hypot(e, href[1] or 0.0))
        lo, hi = colour_range if b == "g" else (-1.0, 1.0)
        if not (lo <= c <= hi) or ec > max_err_colour:
            notes.append(f"colour {b}-r = {c:.2f} +- {ec:.2f} rejected")
            continue
        colours[b] = (c, inflate * ec)
    pole = None
    a0, d0 = _num(rec, "alpha0"), _num(rec, "delta0")
    if a0 is not None and d0 is not None:
        l1, b1 = equatorial_to_ecliptic(a0, d0)
        l2, b2 = equatorial_to_ecliptic((a0 + 180.0) % 360.0, -d0)
        pole = [[l1, b1], [l2, b2]]
    ed = max(_num(rec, "err_alpha0") or 10.0, _num(rec, "err_delta0") or 10.0)
    return dict(G=G, colours=colours, pole=pole, pole_sd_deg=float(inflate * ed), ab=_num(rec, "a_b"),
                ac=_num(rec, "a_c"), err_ab=_num(rec, "err_a_b"), notes=notes, flavor=rec.get("flavor"))


def equatorial_to_ecliptic(ra_deg, dec_deg, eps_deg=23.4392911):
    """Ecliptic J2000 (lambda, beta) [deg] of an equatorial J2000 direction."""
    ra, dec, e = np.radians(ra_deg), np.radians(dec_deg), np.radians(eps_deg)
    v = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    R = np.array([[1, 0, 0], [0, np.cos(e), np.sin(e)], [0, -np.sin(e), np.cos(e)]])
    w = R @ v
    return float(np.degrees(np.arctan2(w[1], w[0])) % 360.0), float(np.degrees(np.arcsin(np.clip(w[2], -1, 1))))


# ----------------------------------------------------------------------------- assembly
def add_cli_arguments(parser):
    """Add the "absolute photometry" option group (shared by run_inversion.py and run_hybrid.py)."""
    g = parser.add_argument_group("absolute photometry and size (--absolute)")
    g.add_argument("--absolute", action="store_true",
                   help="fit absolute magnitudes: H, G1, G2 phase function, colours and calibration "
                        "offsets, and the diameter and albedo (with a size prior)")
    g.add_argument("--size-prior", default="auto",
                   help="'auto' (SsODNet: direct measurements, else thermal IR), 'ir' (thermal IR "
                        "only), 'direct', 'none', or 'D_KM,SD_LN[,eff|vol]' (e.g. 1.2,0.15,eff)")
    g.add_argument("--albedo-prior", default="auto",
                   help="'auto' (taxonomy from SsODNet or --taxonomy, else median 0.15, sd(ln) 0.8) or "
                        "'MEDIAN,SD_LN'")
    g.add_argument("--taxonomy", default=None, help="taxonomic class/complex (overrides SsODNet), e.g. S, C, Xe")
    g.add_argument("--g-prior", default="auto",
                   help="'auto' (Fink if it passes the quality checks, else taxonomy, else broad), "
                        "'taxonomy', 'broad' or 'G1,SD1,G2,SD2'")
    g.add_argument("--fink", choices=["ztf", "lsst", "off"], default="ztf",
                   help="Fink SSOFT for (G1, G2) and colour priors (period never used)")
    g.add_argument("--fink-pole-prior", action="store_true",
                   help="add the Fink pole (and its mirror) as a soft prior (off by default)")
    g.add_argument("--calib-sigma", default="",
                   help="calibration prior sd overrides per station, e.g. 'X05=0.01,I41=0.05,*=0.2,DAMIT=free'")
    g.add_argument("--physpriors-dir", default=None,
                   help="cache folder for SsODNet/Fink answers (default <cache-dir>/physpriors)")
    g.add_argument("--offline", action="store_true",
                   help="do not query SsODNet or Fink (cached answers are still used)")
    return parser


def _get(a, k, d=None):
    return a.get(k, d) if isinstance(a, dict) else getattr(a, k, d)


def resolve(a, D, designation=None, log=print):
    """Build the `lcinv.absphot.AbsSpec` of a run from its options and data.

    Network failures are reported and fall back to the uninformative or population priors.

    Parameters
    ----------
    a : argparse.Namespace or dict
        Parsed options (see `add_cli_arguments`).
    D : dict
        `lcinv.setup_data.prepare` dictionary.

    Returns
    -------
    lcinv.absphot.AbsSpec
    """
    from lcinv import absphot
    stored = _get(a, "absolute_spec")
    if stored:
        return absphot.AbsSpec.from_dict(stored)
    desig = designation or _get(a, "designation")
    cache = _get(a, "physpriors_dir") or os.path.join(_get(a, "cache_dir", "data") or "data", "physpriors")
    offline = bool(_get(a, "offline", False))
    overrides = ph.parse_calib_overrides(_get(a, "calib_sigma", ""))
    groups = absphot.group_metadata(D, location=_get(a, "location"), overrides=overrides)
    info = dict(designation=str(desig))

    def guarded(what, f):
        try:
            return f(offline)
        except Exception as e:  # noqa: BLE001 - offline without cache, or the service is down
            if not offline:
                log(f"[physpriors] {what} unavailable: {str(e)[:160]}")
            return None

    def cached_path(kind):
        return os.path.join(cache, f"{kind}_{_slug(target_name(desig))}.json")

    def from_cache(kind):
        p = cached_path(kind)
        if not os.path.exists(p):
            raise RuntimeError("offline and not cached")
        return json.load(open(p))

    # ---- taxonomy
    tax = _get(a, "taxonomy")
    if not tax:
        card = guarded("SsODNet ssoCard", lambda off: from_cache("ssodnet_ssocard") if off
                       else ssodnet_ssocard(desig, cache_dir=cache))
        cls, cx = taxonomy_from_ssocard(card) if card else (None, None)
        tax = cls or cx
        info["taxonomy_source"] = "SsODNet ssoCard" if tax else None
    else:
        info["taxonomy_source"] = "--taxonomy"
    pv_prior, g_tax, cx = ph.taxonomy_priors(tax)
    info["taxonomy"] = tax
    info["taxonomy_complex"] = cx

    # ---- size
    sp = str(_get(a, "size_prior", "auto") or "auto")
    size = None
    if sp not in ("auto", "ir", "direct", "none"):
        parts = sp.split(",")
        size = dict(mu=float(np.log(float(parts[0]))), sd=float(parts[1]),
                    kind=parts[2] if len(parts) > 2 else "eff", source="--size-prior")
    elif sp != "none":
        tiers = {"auto": TIER_ORDER, "ir": ("ir",), "direct": ("vol", "eff")}[sp]

        def fetch_diam(off):
            if off:
                return parse_diamalbedo(from_cache("ssodnet_diamalbedo"))
            return ssodnet_diamalbedo(desig, cache_dir=cache)
        ent = guarded("SsODNet diameters", fetch_diam) or []
        comb = combine_diameters(ent, tiers=tiers)
        if comb:
            size = {k: comb[k] for k in ("mu", "sd", "kind", "source")}
            info["size_prior_detail"] = dict(used=comb["used"], rejected=comb["rejected"], tier=comb["tier"])
        else:
            info["size_prior_detail"] = f"no usable SsODNet diameter ({len(ent)} entries)"

    # ---- albedo
    ap = str(_get(a, "albedo_prior", "auto") or "auto")
    if ap != "auto":
        med, sdl = map(float, ap.split(","))
        albedo = dict(mu=float(np.log(med)), sd=sdl, source="--albedo-prior")
    elif cx and ph.TAXONOMY[cx]["pV"]:
        albedo = dict(mu=pv_prior[0], sd=pv_prior[1], source=f"taxonomy {tax} -> complex {cx} (Mahlke et al. 2021)")
    else:
        albedo = dict(mu=ph.DEFAULT_PV[0], sd=ph.DEFAULT_PV[1], source="population default (median 0.15)")

    # ---- Fink
    fink = None
    fsurvey = _get(a, "fink", "ztf")
    if fsurvey and fsurvey != "off":
        def fetch_fink(off):
            if off:
                for fl in ("SOCCA", "SHG1G2"):
                    p = os.path.join(cache, f"fink_{fsurvey}_{fl}_{_slug(target_name(desig))}.json")
                    if os.path.exists(p):
                        j = json.load(open(p))
                        if isinstance(j, list) and j:
                            return dict(j[0], flavor=fl, survey=fsurvey)
                return None
            fl = ("SOCCA", "SHG1G2") if fsurvey == "ztf" else ("HG1G2", "SHG1G2")
            return fink_ssoft(desig, flavors=fl, survey=fsurvey, cache_dir=cache)
        rec = guarded("Fink SSOFT", fetch_fink)
        fink = fink_priors(rec)
        info["fink"] = {k: v for k, v in fink.items()}

    # ---- G prior
    gp = str(_get(a, "g_prior", "auto") or "auto")
    if gp not in ("auto", "taxonomy", "broad"):
        g1, s1, g2, s2 = map(float, gp.split(","))
        G = dict(mu=[g1, g2], sd=[s1, s2], source="--g-prior")
    elif gp == "auto" and fink and fink.get("G"):
        G = dict(fink["G"], source=f"Fink {fink.get('flavor')} (errors x2, quality-gated)")
    elif gp in ("auto", "taxonomy") and cx:
        G = dict(mu=list(g_tax[0]), sd=list(g_tax[1]), source=f"taxonomy complex {cx} (Mahlke et al. 2021)")
    else:
        G = dict(mu=list(ph.DEFAULT_G[0]), sd=list(ph.DEFAULT_G[1]), source="broad default")

    # ---- colours: measured g - r refines C_g around the default C_r
    colours = {}
    if fink and fink.get("colours"):
        cr = ph.colour_prior("r")
        for b, (c, e) in fink["colours"].items():
            colours[b] = (cr[0] + c, float(np.hypot(cr[1], e)))
        info["colour_source"] = "Fink per-band H (relative to the default r - V)"

    spec = absphot.AbsSpec(groups, size=size, albedo=albedo, G=G, colours=colours, info=info)
    if _get(a, "fink_pole_prior", False) and fink and fink.get("pole"):
        spec.info["pole_prior"] = dict(poles=fink["pole"], sd_deg=max(fink.get("pole_sd_deg", 20.0), 10.0),
                                       source=f"Fink {fink.get('flavor')}")
    return spec


_TUMBLING = re.compile(r"tumbl|\bNPA\b|non[- ]?principal|\bPAR\b", re.IGNORECASE)


def literature_tumbling(designation, cache_dir="data/physpriors", sbdb_dir="data/sbdb"):
    """Best-effort search of the cached literature records for a tumbling flag.

    Scans the text fields of the JPL SBDB ``rot_per`` entries (from the LCDB, which marks
    tumblers ``T``/``NPA``/``PAR`` in its notes) and of the SsODNet ssoCard spin solutions for
    'tumbling', 'NPA', 'PAR' or 'non-principal'. Only files that `literature_period` already
    cached are read; nothing is downloaded. The field names of these services are not
    standardised, so a missing flag does not mean the target is a principal-axis rotator.

    Returns
    -------
    list of str
        Matching text snippets with their source (empty if none).
    """
    hits = []

    def scan(obj, source):
        if isinstance(obj, dict):
            for v in obj.values():
                scan(v, source)
        elif isinstance(obj, list):
            for v in obj:
                scan(v, source)
        elif isinstance(obj, str) and _TUMBLING.search(obj):
            hits.append(f"{source}: {obj.strip()[:120]}")

    try:
        from lcinv.mpc import mpc_designation
        path = os.path.join(sbdb_dir, mpc_designation(designation).replace(" ", "_") + ".json")
        if os.path.exists(path):
            for p in json.load(open(path)).get("phys_par", []) or []:
                if p.get("name") == "rot_per":
                    scan(p, "JPL SBDB rot_per")
    except Exception:  # noqa: BLE001
        pass
    try:
        name = target_name(designation)
        path = os.path.join(cache_dir, f"ssodnet_ssocard_{_slug(name)}.json")
        if os.path.exists(path):
            card = json.load(open(path))
            scan((card or {}).get("parameters", {}).get("physical", {}).get("spins", []), "SsODNet spins")
    except Exception:  # noqa: BLE001
        pass
    return sorted(set(hits))


def literature_period(designation, damit_models=None, cache_dir="data/physpriors", sbdb_dir="data/sbdb",
                      sources=("damit", "ssodnet", "sbdb"), log=print):
    """Rotation period [h] of a target from the literature, used to centre the period search.

    Sources, in order: DAMIT models (sidereal), the SsODNet ssoCard spin solutions (sidereal), the
    JPL SBDB ``rot_per`` (from the LCDB; synodic, occasionally half or double the true period).

    Parameters
    ----------
    damit_models : list of dict, optional
        ``models.json`` of `lcinv.damit.fetch_all`.

    Returns
    -------
    dict or None
        ``P_h``, ``source`` and ``all`` (every value found), or None.
    """
    found = []
    if "damit" in sources:
        for m in damit_models or []:
            if m.get("period"):
                found.append(dict(P_h=float(m["period"]), source=f"DAMIT model {m.get('id')}"))
    if "ssodnet" in sources:
        try:
            card = ssodnet_ssocard(designation, cache_dir=cache_dir)
            for sp in (card or {}).get("parameters", {}).get("physical", {}).get("spins", []) or []:
                v = (sp.get("period") or {}).get("value")
                if v:
                    found.append(dict(P_h=float(v), source=f"SsODNet spin ({sp.get('technique', '?')})"))
        except Exception as e:  # noqa: BLE001
            log(f"[period] SsODNet unavailable: {str(e)[:120]}")
    if "sbdb" in sources:
        try:
            from lcinv import size
            size.query_H(designation, cache_dir=sbdb_dir)
            from lcinv.mpc import mpc_designation
            j = json.load(open(os.path.join(sbdb_dir, mpc_designation(designation).replace(" ", "_") + ".json")))
            for p in j.get("phys_par", []) or []:
                if p.get("name") == "rot_per" and p.get("value") not in (None, ""):
                    found.append(dict(P_h=float(p["value"]), source="JPL SBDB rot_per (LCDB)"))
        except Exception as e:  # noqa: BLE001
            log(f"[period] SBDB unavailable: {str(e)[:120]}")
    if not found:
        return None
    return dict(found[0], all=found)


def exclude_thermal(a):
    """Add the thermal-infrared stations (NEOWISE C51) to ``--exclude-stations`` for absolute
    runs: their magnitudes are not reflected light. Modifies and returns `a`."""
    from lcinv.ades import parse_list
    ex = parse_list(_get(a, "exclude_stations")) or []
    add = [s for s in sorted(ph.THERMAL_STATIONS) if s not in ex]
    if add:
        val = ",".join(ex + add)
        if isinstance(a, dict):
            a["exclude_stations"] = val
        else:
            a.exclude_stations = val
    return a


def pole_logprior(lam, bet, pp, xp=np):
    """Log of a two-component (pole and mirror) Fisher-like prior, ``pp = spec.info['pole_prior']``.

    Normalised over the sphere for the concentration ``kappa = 1 / sd^2`` (radians).
    """
    if not pp:
        return 0.0
    kappa = 1.0 / np.radians(pp["sd_deg"]) ** 2
    l, b = xp.radians(lam), xp.radians(bet)
    v = xp.stack([xp.cos(b) * xp.cos(l), xp.cos(b) * xp.sin(l), xp.sin(b)])
    terms = []
    for pl, pb in pp["poles"]:
        u = np.array([np.cos(np.radians(pb)) * np.cos(np.radians(pl)),
                      np.cos(np.radians(pb)) * np.sin(np.radians(pl)), np.sin(np.radians(pb))])
        terms.append(kappa * (xp.sum(v * u) - 1.0))
    lse = xp.log(0.5 * (xp.exp(terms[0]) + xp.exp(terms[1])))
    lognorm = np.log(kappa / (2 * np.pi * (1 - np.exp(-2 * kappa))))
    # relative to the uniform prior on the sphere, ln(4 pi) cancels the uniform density
    return lse + lognorm + np.log(4 * np.pi)


def wait_politely(seconds=0.5):
    """Small pause between consecutive web requests."""
    time.sleep(seconds)
