"""Single-target pipeline (run_target.py) and the batch additions (--damit, --absolute, blind search)."""
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import batch_shapes as bs  # noqa: E402
from lcinv import damit, mpc, physpriors  # noqa: E402


def _cfg(**kw):
    return {**bs.DEFAULTS, **kw}


def test_build_commands_multi_file_absolute(tmp_path):
    ddir = tmp_path / "damit"
    ddir.mkdir()
    json.dump([{"id": "1", "lambda": 10, "beta": 20, "period": 5.0}], open(ddir / "models.json", "w"))
    row = pd.Series(dict(num="45", period_h=5.7, period_factor=1.0, _D_km=np.nan, _damit_dir=str(ddir)))
    steps = bs.build_commands(row, ["a_ades.csv", "b_damit.csv"], str(tmp_path / "t"),
                              _cfg(absolute=True, hybrid=True, period_factor=1.0))
    cmds = {label: cmd for label, cmd, _ in steps}
    inv = cmds["global"]
    assert inv[2:4] == ["a_ades.csv", "b_damit.csv"] and "--absolute" in inv
    assert float(inv[inv.index("--pmin") + 1]) < 5.7 < float(inv[inv.index("--pmax") + 1])
    assert "--absolute" in cmds["hybrid"] and "b_damit.csv" in cmds["hybrid"]
    assert "--size-from-run" in cmds["obj:global"]
    assert "damit:global" in cmds and "damit:hybrid" in cmds
    row2 = row.copy()
    row2["period_h"] = np.nan
    inv2 = {l: c for l, c, _ in bs.build_commands(row2, "a.csv", str(tmp_path / "t"), _cfg())}["global"]
    assert "--pmin" not in inv2 and "--absolute" not in inv2      # blind search, relative


def test_literature_period_order(tmp_path, monkeypatch):
    monkeypatch.setattr(physpriors, "ssodnet_ssocard", lambda *a, **k: {
        "parameters": {"physical": {"spins": [{"period": {"value": 5.699}, "technique": "ADAM"}]}}})
    p = physpriors.literature_period("45", damit_models=[{"id": "7", "period": 5.6991}], sources=("damit", "ssodnet"),
                                     log=lambda *a: None)
    assert p["P_h"] == 5.6991 and p["source"] == "DAMIT model 7" and len(p["all"]) == 2
    p = physpriors.literature_period("45", damit_models=[], sources=("damit", "ssodnet"), log=lambda *a: None)
    assert p["P_h"] == 5.699 and "SsODNet" in p["source"]
    assert physpriors.literature_period("45", sources=("damit",), log=lambda *a: None) is None


def test_run_target_dry_run(tmp_path, monkeypatch, capsys):
    import run_target

    def fake_ades(desig, path, refresh=False, **kw):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        shutil.copy(os.path.join(ROOT, "data", "566130_ades.csv"), path)
        return path, 300, 194, True

    def fake_damit(target, outdir="data/damit", ades=None, refresh=False, log=print, **kw):
        d = os.path.join(outdir, "566130")
        os.makedirs(d, exist_ok=True)
        lcs = damit.parse_lightcurves(json.load(open(os.path.join(HERE, "data", "damit_lc_sample.json"))))
        T = damit.to_lcinv_table(lcs, "566130")
        T.to_csv(os.path.join(d, "lightcurves_lcinv.csv"), index=False)
        json.dump([{"id": "101", "lambda": 35.0, "beta": -12.0, "period": 7.81323}], open(os.path.join(d, "models.json"), "w"))
        return dict(label="test", n_lightcurves=3, lightcurve_kinds={}, n_points_kept=len(T), n_models=1, dedupe=None,
                    files=dict(lightcurves=os.path.join(d, "lightcurves_lcinv.csv"), models=os.path.join(d, "models.json")))

    monkeypatch.setattr(mpc, "fetch_ades", fake_ades)
    monkeypatch.setattr(damit, "fetch_all", fake_damit)
    monkeypatch.setattr(physpriors, "ssodnet_ssocard", lambda *a, **k: {})
    monkeypatch.setattr(bs, "size_for", lambda row, cfg: {})
    out = str(tmp_path / "res")
    extra = tmp_path / "manos.csv"
    extra.write_text("epoch,band,phot_band,mag,rmsmag,stn,calib\n2459000.5,SOAR-20150205,r,20.1,0.03,I33,relative\n")
    bad = tmp_path / "bad.csv"
    bad.write_text("epoch,band,mag,rmsmag\n2459000.5,r,20.1,0.03\n")
    with pytest.raises(SystemExit, match="stn"):
        run_target.main(["566130", "--outroot", out, "--data-dir", str(tmp_path / "data"), "--dry-run",
                         "--extra-data", str(bad)])
    rc = run_target.main(["566130", "--outroot", out, "--data-dir", str(tmp_path / "data"), "--hybrid", "--dry-run",
                          "--extra-data", str(extra)])
    txt = capsys.readouterr().out
    assert rc == 0
    assert "manos.csv" in next(l for l in txt.splitlines() if "run_inversion.py" in l)
    assert "period: 7.81323 h (DAMIT model 101)" in txt
    inv = next(l for l in txt.splitlines() if "run_inversion.py" in l)
    assert "566130_ades.csv" in inv and "lightcurves_lcinv.csv" in inv and "--absolute" in inv and "--pmin" in inv
    assert any("compare_damit.py" in l for l in txt.splitlines())
    info = json.load(open(os.path.join(out, "566130", "target.json")))
    assert info["period"]["source"] == "DAMIT model 101" and info["ades"]["n_phot"] == 194


def test_ades_mixed_obstime_formats(tmp_path):
    """The MPC archive mixes obsTime with and without fractional seconds in one file."""
    from lcinv import ades
    d = pd.read_csv(os.path.join(ROOT, "data", "566130_ades.csv"), dtype=str, low_memory=False)
    col = next(c for c in d.columns if c.lower() == "obstime")
    ref = ades.read_ades(os.path.join(ROOT, "data", "566130_ades.csv"))
    d.loc[d.index[1::2], col] = d.loc[d.index[1::2], col].str.replace(r"\.\d+Z$", "Z", regex=True)
    p = tmp_path / "mixed.csv"
    d.to_csv(p, index=False)
    out = ades.read_ades(str(p))
    assert len(out) == len(ref)
    assert np.abs(out["epoch"].values - ref["epoch"].values).max() < 1.0 / 86400   # within 1 s


def test_topo_station_fallbacks(tmp_path, monkeypatch, capsys):
    """Stations Horizons rejects fall back to their spacecraft or the geocentre; other errors raise."""
    import numpy as np
    import pandas as pd
    from lcinv import ephem
    calls = []

    def fake(target, location, start, stop, step):
        calls.append(location)
        if location in ("247", "C57"):
            raise ValueError('No site matches. Use "*@body" to list, "c@body" to enter coords, ?! for help.')
        if location == "XXX":
            raise ConnectionError("network down")
        t = np.arange(2460000.0, 2460002.0, 1 / 24)
        return pd.DataFrame(dict(jd_tdb=t, x=1.0 + 0 * t, y=0.0 * t, z=0.0 * t))

    monkeypatch.setattr(ephem, "_horizons_vectors", fake)
    jd = np.array([2460000.5, 2460000.6])
    _, used = ephem.get_topo_station("45", jd, "247", cache_dir=str(tmp_path))
    assert used == "500" and calls[-2:] == ["247", "500"]
    _, used = ephem.get_topo_station("45", jd, "C57", cache_dir=str(tmp_path))
    assert used == "500@-95"
    _, used = ephem.get_topo_station("45", jd, "X05", cache_dir=str(tmp_path))
    assert used == "X05"
    assert (tmp_path / "horizons_45_topo_247.csv").exists()
    n = len(calls)
    ephem.get_topo_station("45", jd, "247", cache_dir=str(tmp_path))       # cached: no query
    assert len(calls) == n
    import pytest
    with pytest.raises(ConnectionError):
        ephem.get_topo_station("45", jd, "XXX", cache_dir=str(tmp_path))
    assert "not a Horizons site" in capsys.readouterr().out


def test_unpack_designation_without_space():
    from lcinv.ephem import unpack_designation as u
    assert u("2015BM510") == "2015 BM510"
    assert u("2015_BM510") == "2015 BM510"
    assert u("2015 BM510") == "2015 BM510"
    assert u("2003QN21") == "2003 QN21"
    assert u("1999AA") == "1999 AA"
    assert u("2040P-L") == "2040 P-L" and u("2040 P-L") == "2040 P-L"
    assert u("K03Q21N") == "2003 QN21" and u("287689") == "287689"


def _fake_vectors(calls, cover=None):
    import numpy as np
    import pandas as pd

    def fake(target, location, start, stop, step):
        from astropy.time import Time
        calls.append((location, start, stop))
        a, b = Time(start, scale="tdb").jd, Time(stop, scale="tdb").jd
        if cover is not None and location in cover:
            a, b = max(a, cover[location][0]), min(b, cover[location][1])
        t = np.arange(a, b, 1 / 24)
        return pd.DataFrame(dict(jd_tdb=t, x=1.0 + 0 * t, y=0.0 * t, z=0.0 * t))
    return fake


def test_horizons_cache_is_extended_not_requeried(tmp_path, monkeypatch):
    import numpy as np
    from lcinv import ephem
    calls = []
    monkeypatch.setattr(ephem, "_horizons_vectors", _fake_vectors(calls))
    jd1 = np.array([2460000.3, 2460000.4, 2460010.2])
    ephem.get_helio("X", jd1, cache_dir=str(tmp_path))
    n1 = len(calls)
    jd2 = np.r_[jd1, 2460000.93, 2460050.5]          # 0.93: emission time cached, reception not (the 0.3.7 bug)
    h = ephem.get_helio("X", jd2, cache_dir=str(tmp_path))
    assert len(calls) - n1 == 2                       # only the new windows
    tt = jd2 + ephem.utc_to_tdb_days(jd2)
    assert ephem.SegmentSpline(h).covers(tt).all() and ephem.SegmentSpline(h).covers(tt - 0.05).all()
    n2 = len(calls)
    ephem.get_helio("X", jd2, cache_dir=str(tmp_path))
    assert len(calls) == n2                           # fully cached


def test_long_windows_are_split_and_coverage_checked(tmp_path, monkeypatch):
    import numpy as np
    import pytest
    from lcinv import ephem
    calls = []
    monkeypatch.setattr(ephem, "_horizons_vectors", _fake_vectors(calls))
    jd = 2460000.5 + np.arange(0, 400, 1.0)           # nightly for 400 d: one long window
    ephem.get_helio("Y", jd, cache_dir=str(tmp_path))
    assert len(calls) == 3                            # split at MAX_WINDOW_DAYS = 180
    # a spacecraft ephemeris that ends: coverage error, station falls back to the geocentre
    calls.clear()
    monkeypatch.setattr(ephem, "_horizons_vectors",
                        _fake_vectors(calls, cover={"C51": (0, 2460100.0), "500@-163": (0, 2460100.0)}))
    with pytest.raises(ephem.HorizonsCoverageError):
        ephem.get_topo("Y", jd, location="C51", cache_dir=str(tmp_path / "a"))
    topo, used = ephem.get_topo_station("Y", jd, "C51", cache_dir=str(tmp_path / "b"))
    assert used == "500"
    assert ephem.SegmentSpline(topo).covers(jd + ephem.utc_to_tdb_days(jd)).all()


def test_plot_geometry_uses_the_right_station_table():
    """Dense plotting epochs on a night observed by the second station must not use the first
    station's table (0.3.10: 'epoch(s) outside the Horizons tables' after sampling)."""
    import numpy as np
    import pandas as pd
    from lcinv import ephem, setup_data

    def table(t0, t1, offset):
        t = np.arange(t0, t1, 1 / 24)
        return pd.DataFrame(dict(jd_tdb=t, x=offset + 0.01 * (t - t0), y=0.5 + 0 * t, z=0.0 * t))

    helio = table(2457000.0, 2457003.0, 1.2)
    topo = {"A": table(2457000.0, 2457001.0, 0.2), "B": table(2457002.0, 2457003.0, 0.25)}
    epA = 2457000.4 + np.arange(5) * 0.01
    epB = 2457002.4 + np.arange(5) * 0.01
    gA, gB = ephem.geometry(epA, helio, topo["A"]), ephem.geometry(epB, helio, topo["B"])
    keys = ("t_emit", "e_sun", "e_obs", "r", "delta", "alpha")
    geo = {k: np.concatenate([gA[k], gB[k]]) for k in keys}
    df = pd.DataFrame(dict(epoch=np.r_[epA, epB], stn=["A"] * 5 + ["B"] * 5))
    D = dict(df=df, geo=geo, t=geo["t_emit"], helio=helio, topo=topo, geo_from_file=np.zeros(10, bool))
    jd = np.linspace(2457002.39, 2457002.45, 50)          # night B, outside table A
    out = setup_data.plot_geometry(D, jd)
    ref = ephem.geometry(jd, helio, topo["B"])
    assert np.allclose(out["delta"], ref["delta"]) and np.allclose(out["alpha"], ref["alpha"])
    far = setup_data.plot_geometry(D, np.array([2457001.5]))   # between the nights: no table covers it
    assert np.isfinite(far["delta"]).all()
