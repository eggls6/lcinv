"""DAMIT (Database of Asteroid Models from Inversion Techniques, Ďurech et al. 2010) client.

Downloads everything DAMIT has for one asteroid -- all lightcurves with their references, every
model (spin, shape, scattering parameters, size, the model-page fields) -- and converts the
lightcurves to the lcinv lightcurve format, so they can be fitted alone or together with
survey photometry, and DAMIT models can be compared with lcinv results (``compare_damit.py``).

Web interface (https://damit.cuni.cz/projects/damit/)
-----------------------------------------------------
* ``exports/table/asteroids``: CSV of all asteroids (id, number, name, designation);
* ``light_curves/exportAllForAsteroid/<asteroid id>/json``: all lightcurves of an asteroid
  with references (``lc.json``);
* ``asteroid_models/related?asteroidId=<id>``: HTML list of the asteroid's models;
* ``asteroid_models/view/<model id>``: model fields; ``generated_files/open/AsteroidModel/<id>/
  spin.txt`` and ``.../shape.obj``.

Lightcurve conversion
---------------------
DAMIT points are ``JD (light-time corrected) | intensity | Sun xyz | Earth xyz`` with the vectors
asteroid-centric, ecliptic J2000, in au. Intensities are reduced to unit distances; lightcurves
flagged relative (``scale = 0``, nearly all) have an arbitrary scale each. The converted table
keeps the DAMIT geometry, so no ephemeris query is needed: ``mag = -2.5 log10 I + 5 log10(r
Delta)`` (an apparent-like magnitude; `lcinv.setup_data.prepare` reduces it again), ``epoch`` is the
observation time ``JD + Delta / c`` (for matching with ADES data) and ``t_emit`` the DAMIT JD.
Each lightcurve is its own photometric group (``DAMIT:<lightcurve id>``) with a free offset;
DAMIT gives no uncertainties, so dense and sparse lightcurves get `dense_err` and `sparse_err`
(the model's jitter absorbs any mismatch). The DAMIT time scale is not documented (UTC or TT,
69 s apart), negligible for lightcurve inversion.

De-duplication against ADES
---------------------------
DAMIT's sparse lightcurves come from surveys (Lowell, Catalina, Gaia, ATLAS, ZTF, ...) whose
photometry is also in the MPC archive. Points whose observation time is within `tol_days` of an
ADES point are dropped, and a whole lightcurve is dropped when at least `lc_frac` of its points
are duplicates.
"""
import json
import os
import re
from html import unescape

import numpy as np
import pandas as pd
from lcinv import jsonio

BASE = os.environ.get("LCINV_DAMIT_URL", "https://damit.cuni.cz/projects/damit")
AU_LIGHT_DAYS = 149597870.700 / 299792.458 / 86400.0      # light time for 1 au [d]
GEOM_COLS = ("t_emit", "sun_x", "sun_y", "sun_z", "obs_x", "obs_y", "obs_z")


# ----------------------------------------------------------------------------- HTTP
def _get(url, timeout=120, binary=False):
    try:
        import requests
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "lcinv"})
        r.raise_for_status()
        return r.content if binary else r.text
    except ImportError:
        import urllib.request
        req = urllib.request.Request(url, headers={"User-Agent": "lcinv"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            b = resp.read()
            return b if binary else b.decode("utf-8", errors="replace")


def _cached_text(path, url, refresh=False):
    if os.path.exists(path) and not refresh:
        return open(path, encoding="utf-8").read()
    txt = _get(url)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    return txt


# ----------------------------------------------------------------------------- asteroids
def asteroids_table(cache_dir="data/damit", refresh=False):
    """DAMIT's asteroid table (``id``, ``number``, ``name``, ``designation``), cached as CSV."""
    path = os.path.join(cache_dir, "damit_asteroids.csv")
    txt = _cached_text(path, f"{BASE}/exports/table/asteroids", refresh)
    return parse_asteroids_table(txt)


def parse_asteroids_table(txt):
    """Parse the CSV export of DAMIT's asteroid table (UTF-8 with BOM)."""
    from io import StringIO
    df = pd.read_csv(StringIO(txt.lstrip("﻿")), dtype=str, keep_default_na=False)
    df.columns = [c.strip().lstrip("﻿").lower() for c in df.columns]
    return df


def _norm_desig(s):
    return re.sub(r"[\s_]+", "", str(s or "")).upper()


def find_asteroid(target, table):
    """The DAMIT asteroid row for a number, name or (packed or unpacked) designation.

    Raises
    ------
    LookupError
        If DAMIT has no such asteroid.
    """
    t = str(target).strip()
    try:
        from lcinv.ephem import unpack_designation
        tu = str(unpack_designation(t) or t)
    except Exception:  # noqa: BLE001
        tu = t
    cand = []
    for key in {t, tu}:
        k = key.strip("()")
        if k.isdigit():
            cand.append(table[table["number"] == str(int(k))])
        cand.append(table[table["name"].str.lower() == k.lower()])
        cand.append(table[table["designation"].map(_norm_desig) == _norm_desig(k)])
    hit = pd.concat(cand).drop_duplicates("id") if cand else table.iloc[:0]
    if hit.empty:
        raise LookupError(f"DAMIT has no asteroid matching {target!r}")
    return hit.iloc[0].to_dict()


def asteroid_label(row):
    """``'(45) Eugenia'``-style label of an asteroid row."""
    num, name, des = row.get("number", ""), row.get("name", ""), row.get("designation", "")
    s = f"({num}) " if num else ""
    return (s + (name or des)).strip()


# ----------------------------------------------------------------------------- lightcurves
def lightcurves_json(ast_id, cache_dir="data/damit", refresh=False):
    """``lc.json`` of an asteroid (all lightcurves and their references), cached."""
    path = os.path.join(cache_dir, f"asteroid_{ast_id}", "lc.json")
    txt = _cached_text(path, f"{BASE}/light_curves/exportAllForAsteroid/{ast_id}/json", refresh)
    return json.loads(txt)


def parse_lightcurves(j):
    """Lightcurves of an ``lc.json`` export.

    Returns
    -------
    list of dict
        ``id``, ``scale`` (0 relative, 1 calibrated), ``filter``, ``comment``, ``references``
        (list of ``label``, ``bibcode``) and ``points`` (n, 8): JD, intensity, Sun xyz,
        Earth xyz (asteroid-centric, ecliptic J2000, au).
    """
    out = []
    for rec in j:
        L = rec.get("LightCurve", rec)
        txt = (L.get("points") or "").strip()
        if not txt:
            continue
        pts = np.array([[float(v) for v in line.split()] for line in txt.splitlines() if line.strip()])
        if pts.ndim != 2 or pts.shape[1] < 8:
            continue
        refs = [dict(label=(r.get("display_label") or "").strip(), bibcode=r.get("bibcode"))
                for r in rec.get("Reference", []) or []]
        out.append(dict(id=str(L.get("id")), scale=int(L.get("scale") or 0), filter=L.get("filter"),
                        comment=L.get("comment"), references=refs, points=pts[:, :8]))
    return out


def lightcurve_kind(pts, dense_span_days=2.0):
    """``'dense'`` for a lightcurve within `dense_span_days`, else ``'sparse'``."""
    return "dense" if (pts[:, 0].max() - pts[:, 0].min()) <= dense_span_days else "sparse"


def to_lcinv_table(lcs, designation, dense_err=0.01, sparse_err=0.10, dense_span_days=2.0):
    """Convert DAMIT lightcurves to an lcinv lightcurve table with geometry columns.

    Parameters
    ----------
    lcs : list of dict
        From `parse_lightcurves`.
    designation : str
    dense_err, sparse_err : float
        Uncertainty [mag] assigned to points of dense and sparse lightcurves.

    Returns
    -------
    pandas.DataFrame
        Columns of the plain lcinv format (``designation, epoch, band, mag, rmsmag, flag``), the
        geometry (`GEOM_COLS`, ``heliodist``, ``topodist``, ``phase_angle``) and ``stn = 'DAMIT'``,
        ``band_raw`` / ``phot_band`` (the DAMIT filter or '?'), ``calib`` ('relative' or
        'calibrated'), ``damit_lc``, ``damit_kind``, ``damit_ref``, ``exptime`` (0).
    """
    rows = []
    for lc in lcs:
        p = lc["points"]
        jd, I = p[:, 0], p[:, 1]
        sun, obs = p[:, 2:5], p[:, 5:8]
        r = np.linalg.norm(sun, axis=1)
        d = np.linalg.norm(obs, axis=1)
        good = (I > 0) & (r > 0) & (d > 0)
        cosa = np.sum(sun * obs, axis=1) / (r * d)
        kind = lightcurve_kind(p, dense_span_days)
        filt = (lc.get("filter") or "").strip() or "?"
        ref = "; ".join(x["label"] for x in lc["references"] if x["label"]) or (lc.get("comment") or "")
        df = pd.DataFrame(dict(
            designation=designation, epoch=jd + d * AU_LIGHT_DAYS, band=f"DAMIT:{lc['id']}",
            mag=-2.5 * np.log10(np.where(good, I, np.nan)) + 5 * np.log10(r * d),
            rmsmag=dense_err if kind == "dense" else sparse_err, flag=0,
            t_emit=jd, sun_x=sun[:, 0], sun_y=sun[:, 1], sun_z=sun[:, 2],
            obs_x=obs[:, 0], obs_y=obs[:, 1], obs_z=obs[:, 2], heliodist=r, topodist=d,
            phase_angle=np.degrees(np.arccos(np.clip(cosa, -1, 1))), stn="DAMIT", band_raw=filt,
            phot_band=filt, calib="calibrated" if lc.get("scale") == 1 else "relative",
            damit_lc=lc["id"], damit_kind=kind, damit_ref=ref, exptime=0.0))
        rows.append(df[good])
    if not rows:
        return pd.DataFrame(columns=["designation", "epoch", "band", "mag", "rmsmag", "flag", *GEOM_COLS])
    return pd.concat(rows, ignore_index=True).sort_values("epoch").reset_index(drop=True)


def dedupe_against_ades(table, ades_epochs, tol_days=0.002, lc_frac=0.5):
    """Remove DAMIT points that duplicate ADES observations.

    Parameters
    ----------
    table : pandas.DataFrame
        From `to_lcinv_table`.
    ades_epochs : array_like
        Observation times of the ADES points [JD UTC].
    tol_days : float, optional
        Matching tolerance (default about 3 minutes).
    lc_frac : float, optional
        Drop a whole lightcurve when at least this fraction of its points are duplicates.

    Returns
    -------
    kept : pandas.DataFrame
    report : dict
        ``n_points_in``, ``n_points_dropped``, ``lightcurves_dropped`` (ids),
        ``points_dropped_per_lightcurve``.
    """
    e = np.sort(np.asarray(ades_epochs, float))
    t = table["epoch"].values
    if len(e):
        i = np.clip(np.searchsorted(e, t), 1, len(e) - 1) if len(e) > 1 else np.zeros(len(t), int)
        near = np.minimum(np.abs(t - e[np.maximum(i - 1, 0)]), np.abs(t - e[i]))
        dup = near <= tol_days
    else:
        dup = np.zeros(len(t), bool)
    frac = pd.Series(dup).groupby(table["damit_lc"].values).mean()
    drop_lc = set(frac[frac >= lc_frac].index)
    drop = dup | table["damit_lc"].isin(drop_lc).values
    per = pd.Series(drop).groupby(table["damit_lc"].values).sum()
    rep = dict(n_points_in=int(len(table)), n_points_dropped=int(drop.sum()),
               lightcurves_dropped=sorted(drop_lc, key=lambda x: int(x) if str(x).isdigit() else x),
               points_dropped_per_lightcurve={str(k): int(v) for k, v in per.items() if v})
    return table[~drop].reset_index(drop=True), rep


# ----------------------------------------------------------------------------- models
def related_models_html(ast_id, cache_dir="data/damit", refresh=False):
    """HTML fragment listing the models of an asteroid (cached)."""
    path = os.path.join(cache_dir, f"asteroid_{ast_id}", "models_related.html")
    return _cached_text(path, f"{BASE}/asteroid_models/related?showAsteroidColumn=0&showStoredFileColumn=1"
                              f"&asteroidId={ast_id}", refresh)


def parse_model_ids(html):
    """Model ids linked from an HTML page (``asteroid_models/view/<id>``), in order."""
    out = []
    for m in re.finditer(r"asteroid_models/view/(\d+)", html):
        if m.group(1) not in out:
            out.append(m.group(1))
    return out


_FIELD_KEYS = {
    "ID": "id", "Asteroid ID": "asteroid", "Lambda": "lambda", "Beta": "beta", "Period": "period", "YORP": "yorp",
    "JD0": "jd0", "Phi0": "phi0", "Light Scattering Model": "scattering_model",
    "LSM Parameter 1": "p1", "LSM Parameter 2": "p2", "LSM Parameter 3": "p3", "LSM Parameter 4": "p4",
    "LSM Parameter 5": "p5", "Calibrated Size": "calibrated_size", "Equivalent Diameter": "equiv_diameter_km",
    "Equivalent Diameter Error": "equiv_diameter_err_km", "Thermal Inertia": "thermal_inertia",
    "Thermal Inertia Min": "thermal_inertia_min", "Thermal Inertia Max": "thermal_inertia_max",
    "Visual Albedo": "albedo", "Visual Albedo Error": "albedo_err", "Craters Angle": "craters_angle",
    "Craters Surface Density": "craters_density", "Quality Flag": "quality_flag", "Nonconvex": "nonconvex",
    "Version": "version", "Comment": "comment", "Created": "created", "Modified": "modified"}
_NUMERIC = {"lambda", "beta", "period", "yorp", "jd0", "phi0", "p1", "p2", "p3", "p4", "p5", "equiv_diameter_km",
            "equiv_diameter_err_km", "thermal_inertia", "thermal_inertia_min", "thermal_inertia_max", "albedo",
            "albedo_err", "craters_angle", "craters_density", "quality_flag"}


def parse_model_page(html):
    """Fields of a DAMIT model page (``asteroid_models/view/<id>``) and its file links.

    Returns
    -------
    dict
        Numeric fields as floats (None when empty), ``calibrated_size`` and ``nonconvex`` as
        bools, ``files`` (name -> absolute URL), ``references`` (labels).
    """
    out = {}
    for m in re.finditer(r'data-original-title="([^"]*)"[\s\S]*?</th>\s*<td[^>]*>([\s\S]*?)</td>', html):
        key = _FIELD_KEYS.get(unescape(m.group(1)).strip())
        if not key or key in out:
            continue
        val = unescape(re.sub(r"<[^>]+>", "", m.group(2))).strip()
        if key in _NUMERIC:
            try:
                out[key] = float(val) if val else None
            except ValueError:
                out[key] = None
        elif key in ("calibrated_size", "nonconvex"):
            out[key] = val.startswith("1")
        else:
            out[key] = val or None
    files = {}
    for m in re.finditer(r'href="([^"]*(?:stored_files|generated_files)/open/[^"]+)"[^>]*>([^<]*)<', html):
        name = m.group(2).strip() or os.path.basename(m.group(1))
        url = m.group(1) if m.group(1).startswith("http") else "https://damit.cuni.cz" + m.group(1)
        files.setdefault(name, url)
    out["files"] = files
    out["references"] = [unescape(m.group(1)).strip()
                         for m in re.finditer(r'references/view/\d+"[^>]*>([^<]+)<', html)]
    return out


def model_record(model_id, cache_dir="data/damit", refresh=False, files=("spin.txt", "shape.obj", "shape.txt")):
    """Fields and files of one model, cached under ``<cache_dir>/model_<id>/``.

    Returns
    -------
    dict
        As `parse_model_page`, plus ``id`` and ``paths`` (name -> local path of the downloaded
        files in `files`).
    """
    d = os.path.join(cache_dir, f"model_{model_id}")
    html = _cached_text(os.path.join(d, "view.html"), f"{BASE}/asteroid_models/view/{model_id}", refresh)
    rec = parse_model_page(html)
    rec["id"] = str(model_id)
    paths = {}
    for name in files:
        url = rec["files"].get(name)
        if not url:
            continue
        p = os.path.join(d, name)
        try:
            _cached_text(p, url, refresh)
            paths[name] = p
        except Exception as e:  # noqa: BLE001 - a missing file must not stop the download
            print(f"[damit] model {model_id}: {name} not downloaded ({e})")
    rec["paths"] = paths
    return rec


def parse_spin(txt):
    """``spin.txt``: ``(lambda, beta, P [h])``, ``(t0 [JD], phi0 [deg])`` and the scattering
    parameters (possibly empty)."""
    lines = [l.split() for l in txt.strip().splitlines() if l.strip()]
    lam, bet, P = map(float, lines[0][:3])
    t0, phi0 = map(float, lines[1][:2])
    pars = [float(v) for v in lines[2]] if len(lines) > 2 else []
    return dict(lambda_deg=lam, beta_deg=bet, P_h=P, t0=t0, phi0_deg=phi0, scattering=pars)


def read_obj(path_or_text):
    """Vertices (V, 3) and triangular faces (F, 3) of a Wavefront OBJ (0-based)."""
    txt = open(path_or_text).read() if os.path.exists(str(path_or_text)) else str(path_or_text)
    v, f = [], []
    for line in txt.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            v.append([float(x) for x in p[1:4]])
        elif p[0] == "f":
            idx = [int(x.split("/")[0]) - 1 for x in p[1:]]
            for k in range(1, len(idx) - 1):
                f.append([idx[0], idx[k], idx[k + 1]])
    return np.array(v), np.array(f, int)


# ----------------------------------------------------------------------------- forward model of a DAMIT model
def body_vectors(e, spin, t):
    """Ecliptic unit vectors -> body frame of a DAMIT model at times t (light-time corrected JD).

    DAMIT: ``r_ecl = Rz(lambda) Ry(90 - beta) Rz(phi0 + 2 pi (t - t0) / P [+ YORP]) r_ast``,
    which is the inverse of lcinv's ``lcinv.convex.to_body`` with ``t_ref = t0`` and its phase
    ``phi0`` (so the same function is used).
    """
    from lcinv.convex import to_body
    return np.asarray(to_body(np.asarray(e, float), spin["lambda_deg"], spin["beta_deg"], spin["P_h"],
                              np.radians(spin["phi0_deg"]), np.asarray(t, float), spin["t0"]))


def model_brightness(verts, faces, spin, t, e_sun, e_obs, c_lambert=0.1):
    """Disk-integrated Lommel-Seeliger + Lambert brightness of a DAMIT shape (no shadowing:
    exact for convex models, approximate for non-convex ones)."""
    p = verts[faces]
    cr = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    nrm = cr / (2 * area[:, None])
    es = body_vectors(e_sun, spin, t)
    eo = body_vectors(e_obs, spin, t)
    mu0 = np.clip(es @ nrm.T, 0, None)
    mu = np.clip(eo @ nrm.T, 0, None)
    S = mu * mu0 * (1.0 / (mu + mu0 + 1e-12) + c_lambert)
    return S @ area


# ----------------------------------------------------------------------------- one-call download
def fetch_all(target, outdir="data/damit", refresh=False, dense_err=0.01, sparse_err=0.10, ades=None,
              tol_days=0.002, lc_frac=0.5, log=print):
    """Download all DAMIT data of an asteroid and write the lcinv files.

    Writes, under ``<outdir>/<slug>/``: ``lightcurves_lcinv.csv`` (converted, de-duplicated if
    `ades` is given), ``lightcurves_all_lcinv.csv`` (before de-duplication), ``models.json``
    (all model fields, spins and file paths), ``references.json`` and ``damit_summary.json``.

    Parameters
    ----------
    target : str
        Number, name or designation.
    ades : str or array_like, optional
        ADES file (or observation epochs [JD UTC]) to de-duplicate against.

    Returns
    -------
    dict
        The summary (paths, counts, models, de-duplication report).
    """
    from lcinv import ades as _ades
    table = asteroids_table(outdir, refresh)
    row = find_asteroid(target, table)
    ast_id = row["id"]
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", row.get("number") or row.get("designation") or row.get("name")).strip("_")
    d = os.path.join(outdir, slug)
    os.makedirs(d, exist_ok=True)
    cache = os.path.join(outdir, "cache")
    lcs = parse_lightcurves(lightcurves_json(ast_id, cache, refresh))
    desig = row.get("number") or row.get("designation") or row.get("name")
    tab = to_lcinv_table(lcs, desig, dense_err=dense_err, sparse_err=sparse_err)
    tab.to_csv(os.path.join(d, "lightcurves_all_lcinv.csv"), index=False)
    rep = None
    if ades is not None:
        ep = _ades.read_ades(ades, min_group=1)["epoch"].values if isinstance(ades, str) else np.asarray(ades, float)
        tab, rep = dedupe_against_ades(tab, ep, tol_days=tol_days, lc_frac=lc_frac)
        log(f"[damit] de-duplication against ADES: dropped {rep['n_points_dropped']} of {rep['n_points_in']} points, "
            f"{len(rep['lightcurves_dropped'])} whole lightcurve(s)")
    tab.to_csv(os.path.join(d, "lightcurves_lcinv.csv"), index=False)
    models = []
    for mid in parse_model_ids(related_models_html(ast_id, cache, refresh)):
        rec = model_record(mid, cache, refresh)
        if "spin.txt" in rec["paths"]:
            try:
                rec["spin"] = parse_spin(open(rec["paths"]["spin.txt"]).read())
            except Exception as e:  # noqa: BLE001
                rec["spin_error"] = str(e)
        models.append(rec)
    refs = {}
    for lc in lcs:
        for r in lc["references"]:
            refs.setdefault(r["label"], r.get("bibcode"))
    jsonio.dump(models, open(os.path.join(d, "models.json"), "w"), indent=1)
    jsonio.dump(refs, open(os.path.join(d, "references.json"), "w"), indent=1, ensure_ascii=False)
    kinds = pd.Series([lightcurve_kind(lc["points"]) for lc in lcs]).value_counts().to_dict()
    summ = dict(target=str(target), damit_asteroid_id=ast_id, label=asteroid_label(row), designation=desig,
                n_lightcurves=len(lcs), lightcurve_kinds=kinds, n_points_all=int(sum(len(l["points"]) for l in lcs)),
                n_points_kept=int(len(tab)), n_lightcurves_kept=int(tab["damit_lc"].nunique()) if len(tab) else 0,
                dedupe=rep, n_models=len(models),
                models=[dict(id=m["id"], lambda_deg=m.get("lambda"), beta_deg=m.get("beta"), P_h=m.get("period"),
                             nonconvex=m.get("nonconvex"), D_km=m.get("equiv_diameter_km"),
                             calibrated_size=m.get("calibrated_size"), version=m.get("version"),
                             references=m.get("references")) for m in models],
                files=dict(lightcurves=os.path.join(d, "lightcurves_lcinv.csv"),
                           lightcurves_all=os.path.join(d, "lightcurves_all_lcinv.csv"),
                           models=os.path.join(d, "models.json"), references=os.path.join(d, "references.json")))
    jsonio.dump(summ, open(os.path.join(d, "damit_summary.json"), "w"), indent=1, ensure_ascii=False)
    log(f"[damit] {summ['label']}: {len(lcs)} lightcurves ({kinds}), {summ['n_points_kept']} points kept, "
        f"{len(models)} model(s) -> {d}")
    return summ
