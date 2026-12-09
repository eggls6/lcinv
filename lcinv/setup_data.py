"""From a lightcurve file to the arrays every model uses.

`prepare` reads the photometry, obtains the viewing geometry from JPL Horizons (cached),
applies the light-time correction and reduces the magnitudes to unit distances. Files that carry
their own geometry (``t_emit`` and asteroid-centric Sun/observer vectors, e.g. converted DAMIT
lightcurves, `lcinv.damit`) are used without an ephemeris query, and several files can be given
at once: each is prepared on its own and the results are merged. The convex,
binary and hybrid models are all built from its dictionary; `subset`, `drop_epochs` and
`clip_outliers` filter it consistently.
"""
import numpy as np
import pandas as pd
from . import data, ephem


GEOM_COLS = ("t_emit", "sun_x", "sun_y", "sun_z", "obs_x", "obs_y", "obs_z")


def prepare(lc_path, designation, location="X05", cache_dir="data", drop_bands=("u",),
            refresh=False, ades_opts=None, observer="station", step="1h", exptime=None,
            obstime="mid"):
    """Load photometry and geometry for one target.

    Parameters
    ----------
    lc_path : str or list of str
        Plain lightcurve or ADES file (see `lcinv.data.load_lightcurve`); several files are
        prepared one by one and merged (`merge`).
    designation : str
        Target designation, packed (``K03Q21N``) or unpacked (``2003 QN21``), or a number.
    location : str, optional
        MPC observatory code for plain lightcurves (ADES files carry one per row).
    cache_dir : str, optional
        Folder of cached Horizons tables; tables covering the epochs are reused.
    drop_bands : sequence of str, optional
        Bands to remove.
    refresh : bool, optional
        Query Horizons even if a cached table exists.
    ades_opts : dict, optional
        Options for `lcinv.ades.read_ades`.
    observer : {'station', 'geocentric', 'local'}, optional
        ``'station'``: one Horizons observer table per observatory code (ADES ``stn``; plain
        lightcurves use `location`). ``'geocentric'``: all rows observed from the geocentre
        (Horizons 500). ``'local'``: the geocentre from astropy's built-in Earth ephemeris, so only
        the asteroid's heliocentric vectors are queried. The geocentric approximations change the
        aspect angles by less than 10 arcsec (parallax < 4e-5 au).
    step : str, optional
        Horizons table step; the tables are interpolated to the epochs.
    exptime : float, optional
        Exposure time [s] for rows without one in the file (ADES ``exp`` or an ``exptime``
        column take precedence). Stored as ``D["exptime"]`` for exposure smearing; 0 means
        instantaneous.
    obstime : {'mid', 'start'}, optional
        Whether epochs are exposure mid-times (the ADES convention) or start times, which are then
        shifted by half the exposure.

    Returns
    -------
    dict
        Per-row arrays (one entry per point, sorted by epoch): ``t`` emission times [JD],
        ``mag`` reduced magnitudes ``m - 5 log10(r Delta)``, ``err`` uncertainties [mag],
        ``exptime`` [s], ``band_idx`` with the sorted labels ``bands``, ``alpha`` phase angles
        [deg], ``e_sun`` and ``e_obs`` unit vectors from the asteroid to the Sun and to the
        observer (ecliptic J2000, shape (N, 3)), ``night``. Also ``df`` (the filtered input rows),
        ``geo`` (full geometry including ``r`` and ``delta`` [au]), ``check`` (largest differences
        to the geometry columns of a plain file, if present), ``helio``, ``topo`` (Horizons
        tables; ``topo`` is a dict per station for several stations) and ``stations``.

    Examples
    --------
    >>> D = prepare("data/K03Q21N.lc", "K03Q21N", location="X05", cache_dir="data")
    >>> len(D["t"]), D["bands"]
    (334, ['g', 'i', 'r'])
    """
    if isinstance(lc_path, (list, tuple)):
        if len(lc_path) > 1:
            kw = dict(location=location, cache_dir=cache_dir, drop_bands=drop_bands, refresh=refresh,
                      ades_opts=ades_opts, observer=observer, step=step, exptime=exptime, obstime=obstime)
            return merge([prepare(p, designation, **kw) for p in lc_path])
        lc_path = lc_path[0]
    d = data.load_lightcurve(lc_path, drop_bands=drop_bands, ades_opts=ades_opts)
    ex = pd.to_numeric(d["exptime"], errors="coerce") if "exptime" in d.columns else pd.Series(np.nan, index=d.index)
    if exptime is not None:
        ex = ex.fillna(float(exptime))
    d["exptime"] = ex.fillna(0.0).astype(float).values
    if obstime == "start":
        d["epoch"] = d["epoch"] + 0.5 * d["exptime"] / 86400.0
    elif obstime != "mid":
        raise ValueError(f"obstime must be 'mid' or 'start', not {obstime!r}")
    jd = d["epoch"].values
    if all(c in d.columns for c in GEOM_COLS) and d[list(GEOM_COLS)].notna().all().all():
        return _finish(d, geometry_from_columns(d), jd, None, None, sorted(d["stn"].unique()) if "stn" in d.columns else [])
    if "stn" in d.columns and observer == "station":
        stations = sorted(d["stn"].unique())
    else:
        stations = [None]
    kw = dict(cache_dir=cache_dir, refresh=refresh, step=step)
    from lcinv import progress
    progress.emit("geometry", note="JPL Horizons, heliocentric vectors")
    helio = ephem.get_helio(designation, jd, **kw)
    if observer == "local":
        topo = ephem.earth_topo_from_helio(helio)
        g = ephem.geometry(jd, helio, topo)
        stations = []
        return _finish(d, g, jd, helio, topo, stations)
    parts, topo_by = {}, {}
    from lcinv import progress
    for i_s, stn in enumerate(stations):
        if len(stations) > 1:
            progress.emit("geometry", i_s, len(stations), f"JPL Horizons, station {stn}")
        m = np.ones(len(d), bool) if stn is None else (d["stn"] == stn).values
        loc = location if stn is None else stn
        if "stn" in d.columns and observer == "geocentric":
            loc = "500"
        suffix = None if (stn is None and "stn" not in d.columns) else loc
        if stn is not None and observer == "station":
            topo, loc = ephem.get_topo_station(designation, jd[m], stn, **kw)
        else:
            topo = ephem.get_topo(designation, jd[m], location=loc, cache_suffix=suffix, **kw)
        topo_by[loc if stn is None else stn] = topo
        parts[stn] = (m, ephem.geometry(jd[m], helio, topo))
    keys = ("t_emit", "e_sun", "e_obs", "r", "delta", "alpha")
    g = {k: np.zeros((len(d), 3)) if k in ("e_sun", "e_obs") else np.zeros(len(d)) for k in keys}
    for m, gg in parts.values():
        for k in keys:
            g[k][m] = gg[k]
    topo = topo_by[next(iter(topo_by))] if len(topo_by) == 1 else topo_by
    return _finish(d, g, jd, helio, topo, [s for s in stations if s is not None])


def geometry_from_columns(d):
    """Geometry dictionary (as `lcinv.ephem.geometry`) from the columns of a lightcurve table that
    carries its own light-time corrected epochs ``t_emit`` and asteroid-centric vectors to the Sun
    (``sun_x/y/z``) and observer (``obs_x/y/z``), ecliptic J2000, au."""
    sun = d[["sun_x", "sun_y", "sun_z"]].to_numpy(float)
    obs = d[["obs_x", "obs_y", "obs_z"]].to_numpy(float)
    r = np.linalg.norm(sun, axis=1)
    dl = np.linalg.norm(obs, axis=1)
    es, eo = sun / r[:, None], obs / dl[:, None]
    alpha = np.degrees(np.arccos(np.clip(np.sum(es * eo, axis=1), -1, 1)))
    return dict(t_emit=d["t_emit"].to_numpy(float), e_sun=es, e_obs=eo, r=r, delta=dl, alpha=alpha)


def merge(parts):
    """Merge `prepare` dictionaries of the same target (e.g. ADES survey photometry and DAMIT
    lightcurves): rows are concatenated and sorted by epoch, band and night indices rebuilt. The
    Horizons tables of the first part that has them are kept for plotting."""
    parts = [p for p in parts if len(p["t"])]
    df = pd.concat([p["df"] for p in parts], ignore_index=True, sort=False)
    order = np.argsort(df["epoch"].values, kind="stable")
    out = dict(df=df.iloc[order].reset_index(drop=True))
    for k in _ROW_KEYS:
        if k in ("band_idx", "night"):
            continue
        out[k] = np.concatenate([np.asarray(p[k]) for p in parts])[order]
    keys = ("t_emit", "e_sun", "e_obs", "r", "delta", "alpha")
    out["geo"] = {k: np.concatenate([np.asarray(p["geo"][k]) for p in parts])[order] for k in keys}
    out["geo_from_file"] = np.concatenate([np.full(len(p["t"]), p.get("helio") is None) for p in parts])[order]
    bidx, labels = data.band_index(out["df"]["band"].values)
    out["band_idx"], out["bands"] = bidx, labels
    out["night"] = data.night_index(out["df"]["epoch"].values)
    first = next((p for p in parts if p.get("helio") is not None), None)
    out["helio"] = first["helio"] if first else None
    out["topo"] = first["topo"] if first else None
    out["stations"] = sorted({s for p in parts for s in p.get("stations", [])})
    out["check"] = {k: max(p["check"].get(k, 0.0) for p in parts) for p in parts for k in p["check"]}
    return out


def _finish(d, g, jd, helio, topo, stations):
    bidx, blabels = data.band_index(d["band"].values)
    red = d["mag"].values - 5 * np.log10(g["r"] * g["delta"])
    return dict(df=d, geo=g, t=g["t_emit"], mag=red, err=d["rmsmag"].values,
                exptime=d["exptime"].values if "exptime" in d.columns else np.zeros(len(d)),
                band_idx=bidx, bands=blabels, alpha=g["alpha"], e_sun=g["e_sun"],
                e_obs=g["e_obs"], night=data.night_index(jd),
                check=ephem.check_against_file(g, d), helio=helio, topo=topo,
                stations=stations, geo_from_file=np.full(len(d), helio is None))


_ROW_KEYS = ("t", "mag", "err", "band_idx", "alpha", "e_sun", "e_obs", "night", "exptime", "geo_from_file")


def subset(D, keep):
    """Copy of a `prepare` dictionary restricted to some rows.

    Band and night indices are recomputed, so groups that lose all their rows leave no empty
    offset parameter.

    Parameters
    ----------
    D : dict
        Dictionary from `prepare`.
    keep : array_like of bool
        Rows to keep.

    Returns
    -------
    dict
    """
    keep = np.asarray(keep, bool)
    out = dict(D)
    for k in _ROW_KEYS:
        if k in D:
            out[k] = np.asarray(D[k])[keep]
    out["df"] = D["df"][keep].reset_index(drop=True)
    out["geo"] = {k: (np.asarray(v)[keep] if np.ndim(v) and len(v) == len(keep) else v)
                  for k, v in D["geo"].items()}
    # re-index bands and nights so that dropped groups leave no empty columns
    bidx, labels = data.band_index(out["df"]["band"].values)
    out["band_idx"], out["bands"] = bidx, labels
    out["night"] = data.night_index(out["df"]["epoch"].values)
    return out


def clip_outliers(D, P_h, K=6, nsig=5.0, sys_err=0.015, max_iter=5):
    """Flag outliers from the multiband Fourier fit at a given period.

    Iteratively removes points whose normalised residual deviates from the median by more than
    `nsig` robust standard deviations (MAD scale), refitting after each pass. This is
    ``--clip-sigma`` of the scripts.

    Parameters
    ----------
    D : dict
        Dictionary from `prepare`.
    P_h : float
        Rotation period [h].
    K : int, optional
        Fourier harmonics.
    nsig : float, optional
        Threshold in robust standard deviations.
    sys_err : float, optional
        Error floor added in quadrature [mag].
    max_iter : int, optional
        Maximum number of passes.

    Returns
    -------
    ndarray of bool
        True for points to keep.
    """
    from . import period as per
    keep = np.ones(len(D["t"]), bool)
    sig = np.hypot(D["err"], sys_err)
    for _ in range(max_iter):
        bidx, _ = data.band_index(np.asarray(D["band_idx"])[keep])
        _, _, _, r = per.fit_fourier(D["t"][keep], D["mag"][keep], sig[keep], bidx,
                                     D["alpha"][keep], P_h, K=K, exptime=D["exptime"][keep])
        z = r / sig[keep]
        s = 1.4826 * np.median(np.abs(z - np.median(z)))
        bad = np.abs(z - np.median(z)) > nsig * max(s, 1e-9)
        if not bad.any():
            break
        idx = np.where(keep)[0]
        keep[idx[bad]] = False
    return keep


def drop_epochs(D, epochs, tol_days=1e-7):
    """Remove rows at given epochs.

    Used to apply the outliers clipped in a global run (``summary.json`` ``clipped_epochs``) to
    later models, so that all of them see identical data.

    Parameters
    ----------
    D : dict
        Dictionary from `prepare`.
    epochs : sequence of float
        Epochs to remove [JD UTC, as in the file].
    tol_days : float, optional
        Matching tolerance [d].

    Returns
    -------
    dict
    """
    if not epochs:
        return D
    e = np.asarray(D["df"]["epoch"].values)
    bad = np.zeros(len(e), bool)
    for x in epochs:
        bad |= np.abs(e - x) < tol_days
    return subset(D, ~bad)


def dense_epochs(jd_lo, jd_hi, P_h, n_min=300, per_rotation=48, n_max=6000):
    """Epoch grid for plotting model curves, fine enough to resolve the rotation.

    Parameters
    ----------
    jd_lo, jd_hi : float
        Time range [JD].
    P_h : float
        Rotation period [h].
    n_min, n_max : int, optional
        Bounds on the number of points.
    per_rotation : int, optional
        Points per rotation.

    Returns
    -------
    ndarray
    """
    n = int(np.clip((jd_hi - jd_lo) * 24.0 / P_h * per_rotation, n_min, n_max))
    return np.linspace(jd_lo, jd_hi, n)


def plot_geometry(D, jd):
    """Geometry at arbitrary epochs, for plotting.

    Each epoch uses the observer table of the station of the nearest data point if that table
    covers it, else any station table that does; epochs no Horizons table covers (and data
    with their own geometry) are interpolated from the data points' geometry. The differences
    between stations are far below plotting resolution.

    Parameters
    ----------
    D : dict
        Dictionary from `prepare`.
    jd : ndarray
        Epochs [JD UTC].

    Returns
    -------
    dict
        As ``D["geo"]``: ``t_emit``, ``e_sun``, ``e_obs``, ``r``, ``delta``, ``alpha``.
    """
    jd = np.asarray(jd, float)
    topo = D.get("topo")
    gff = np.asarray(D.get("geo_from_file", np.zeros(len(D["t"]), bool)), bool)
    ep = np.asarray(D["df"]["epoch"].values, float)
    o = np.argsort(ep)
    near = o[np.clip(np.searchsorted(ep[o], jd), 0, len(ep) - 1)]
    out = _interp_geometry(D, jd)
    if topo is None or D.get("helio") is None:
        return out
    tables = topo if isinstance(topo, dict) else {None: topo}
    tt = jd + ephem.utc_to_tdb_days(jd)
    hs = ephem.SegmentSpline(D["helio"])
    todo = ~gff[near] & hs.covers(tt) & hs.covers(tt - 0.05)
    stn_near = (np.asarray(D["df"]["stn"].astype(str).values)[near] if "stn" in D["df"].columns
                else np.full(len(jd), None, object))
    for first_pass in (True, False):
        for key, tab in tables.items():
            if not todo.any():
                break
            m = todo & ephem.SegmentSpline(tab).covers(tt)
            if first_pass and key is not None:
                m &= stn_near == str(key)
            if m.any():
                gh = ephem.geometry(jd[m], D["helio"], tab)
                for k in out:
                    out[k][m] = gh[k]
                todo &= ~m
    return out


def _interp_geometry(D, jd):
    """Geometry at epochs `jd` interpolated linearly from the data points (positions, light time)."""
    g = D["geo"]
    ep = np.asarray(D["df"]["epoch"].values, float)
    o = np.argsort(ep)
    ep = ep[o]
    sun = (np.asarray(g["e_sun"]) * np.asarray(g["r"])[:, None])[o]
    obs = (np.asarray(g["e_obs"]) * np.asarray(g["delta"])[:, None])[o]
    lt = (ep - np.asarray(g["t_emit"])[o])
    S = np.stack([np.interp(jd, ep, sun[:, i]) for i in range(3)], 1)
    Ob = np.stack([np.interp(jd, ep, obs[:, i]) for i in range(3)], 1)
    r, dl = np.linalg.norm(S, axis=1), np.linalg.norm(Ob, axis=1)
    es, eo = S / r[:, None], Ob / dl[:, None]
    return dict(t_emit=jd - np.interp(jd, ep, lt), e_sun=es, e_obs=eo, r=r, delta=dl,
                alpha=np.degrees(np.arccos(np.clip(np.sum(es * eo, axis=1), -1, 1))))
