"""Synthetic survey geometry and absolute photometry for the absolute-mode tests."""
import numpy as np
import pandas as pd


def survey_geometry(n_nights=40, per_night=6, span_days=320.0, a_au=2.4, inc_deg=8.0, seed=1):
    """Epochs and asteroid-centric unit vectors to Sun and observer for a main-belt-like orbit
    seen from a circular Earth orbit, covering phase angles from near opposition to ~24 deg."""
    rng = np.random.default_rng(seed)
    t0 = 2460000.5
    nights = np.sort(rng.uniform(0, span_days, n_nights))
    t = np.concatenate([n + np.sort(rng.uniform(0.0, 0.25, per_night)) for n in nights]) + t0
    n_e = 2 * np.pi / 365.25
    n_a = n_e / a_au ** 1.5
    i = np.radians(inc_deg)
    th_e = n_e * (t - t0)
    th_a = n_a * (t - t0) + 0.15
    E = np.c_[np.cos(th_e), np.sin(th_e), np.zeros_like(t)]
    A = a_au * np.c_[np.cos(th_a), np.sin(th_a) * np.cos(i), np.sin(th_a) * np.sin(i)]
    to_sun = -A
    to_obs = E - A
    r = np.linalg.norm(to_sun, axis=1)
    d = np.linalg.norm(to_obs, axis=1)
    es, eo = to_sun / r[:, None], to_obs / d[:, None]
    alpha = np.degrees(np.arccos(np.clip(np.sum(es * eo, 1), -1, 1)))
    return dict(t=t, e_sun=es, e_obs=eo, r=r, delta=d, alpha=alpha)


def make_D(geo, bands, stations, mag, err):
    """A minimal `prepare`-like dictionary."""
    labels = [f"{s}:{b}" for s, b in zip(stations, bands)]
    df = pd.DataFrame(dict(designation="SYN", epoch=geo["t"], band=labels, mag=mag, rmsmag=err, flag=0,
                           stn=stations, band_raw=bands))
    lab = sorted(set(labels))
    bidx = np.array([lab.index(x) for x in labels])
    night = np.unique(np.floor(geo["t"] - 0.5), return_inverse=True)[1]
    return dict(df=df, t=geo["t"], mag=np.asarray(mag, float), err=np.asarray(err, float), exptime=np.zeros(len(mag)),
                band_idx=bidx, bands=lab, alpha=geo["alpha"], e_sun=geo["e_sun"], e_obs=geo["e_obs"],
                night=night, geo=geo)
