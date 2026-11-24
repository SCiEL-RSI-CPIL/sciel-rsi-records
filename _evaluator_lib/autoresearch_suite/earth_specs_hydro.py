"""Contracts, seeds and scoring bodies of the hydrology and water-quality families (earth research collection)."""
from .earth_contracts import NOTES, body, sandbox

NITRATE_SEED = '''import numpy as np


def features(t, log_q):
    return np.column_stack([np.ones_like(t), log_q, log_q ** 2, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t), t - 2015.0])


def estimate_nitrate(sites):
    """Per-site log-linear regression on discharge, season and trend (LOADEST-like) with smearing bias correction."""
    out = {}
    for name, site in sites.items():
        t, log_q = site["decimal_year"], np.log(site["discharge_m3s"])
        index = site["sample_index"].astype(int)
        y = np.log(np.maximum(site["sample_nitrate_mg_l"], 0.01))
        x = features(t[index], log_q[index])
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        smearing = np.mean(np.exp(y - x @ beta))
        out[name] = np.clip(np.exp(features(t, log_q) @ beta) * smearing, 0.0, 100.0)
    return out
'''

NITRATE_CONTRACT = (
    "estimate_nitrate(sites) -> dict {site_number: float array (n_days,)} of daily mean nitrate plus nitrite concentrations "
    "(mg/L as N, 0 to 100) for every day of each site's record. sites maps eight USGS site numbers to dicts with day (days since "
    "1970-01-01, ascending, gaps where discharge is missing), decimal_year, discharge_m3s (daily mean discharge, m3/s, every "
    "day), sample_index (float indices into day of the sampled days: one random sensor day per calendar month plus four random "
    "days per water year with discharge in the site's top 20 percent), sample_nitrate_mg_l (the sensor daily means on those "
    "days), lat, lon and drainage_area_km2. Sensor concentrations on other days are never provided. " + sandbox(120) + ". Score: "
    "mean over site-months (calendar months with at least 25 approved sensor days, 959 in all) of the absolute relative error "
    "(percent) of the monthly load sum(C * Q) over the sensor days, using the predicted instead of the sensor concentrations; "
    "lower is better. Missing sites, wrong shapes, NaN or values outside [0, 100] mg/L are invalid")

SNOW_SEED = '''import datetime

import numpy as np


def season_day(day):
    """Days since 1 January of the snow season (negative in October-December); day counts from 1970-01-01."""
    out = []
    for d in day:
        date = datetime.date(1970, 1, 1) + datetime.timedelta(days=int(d))
        out.append((date - datetime.date(date.year + (date.month >= 10), 1, 1)).days)
    return np.array(out, float)


def features(station, index):
    depth = station["depth_cm"][index]
    return np.column_stack([np.ones(len(index)), season_day(station["day"][index]), np.log(depth), np.full(len(index), station["elevation_m"] / 1000.0)])


def estimate_swe(train, test):
    """Bulk density as a linear function of season day, log depth and elevation, fitted on the training stations."""
    x, y = [], []
    for station in train.values():
        index = station["target_index"].astype(int)
        x.append(features(station, index))
        y.append(station["swe_mm"][index] / (10.0 * station["depth_cm"][index]))
    beta, *_ = np.linalg.lstsq(np.vstack(x), np.concatenate(y), rcond=None)
    out = {}
    for name, station in test.items():
        index = station["target_index"].astype(int)
        density = np.clip(features(station, index) @ beta, 0.05, 0.65)
        out[name] = density * 10.0 * station["depth_cm"][index]
    return out
'''

SNOW_CONTRACT = (
    "estimate_swe(train, test) -> dict {station_triplet: float array (n_targets,)} of snow water equivalent (mm, 0 to 10000) on "
    "the held-out target days of each test station. train and test map SNOTEL station triplets to dicts with state, lat, lon, "
    "elevation_m, precip_normal_mm (median water-year precipitation 2006-2015), day (days since 1970-01-01 of every day with a "
    "valid or edited snow-depth value, water years 2006-2025), depth_cm (snow depth on those days) and target_index (float "
    "indices into day of the scored days: depth >= 10.16 cm, SWE >= 10.16 mm, bulk density 0.05-0.65, both values flagged valid); "
    "train stations (114) also hold swe_mm (snow-pillow SWE on every day, NaN when not valid), test stations (48, 30 percent of "
    "each state) do not. Depth on all days, including later ones, may be used. " + sandbox(180) + ". Score: root-mean-square "
    "error (mm) over the 103150 held-out target days; lower is better. Missing stations, wrong shapes, NaN or values outside "
    "[0, 10000] mm are invalid")

ICEDRIFT_SEED = '''import numpy as np


class FreeDrift:
    """Ice velocity = complex factor times the geostrophic wind plus a mean current (Thorndike and Colony 1982)."""

    def __init__(self, factor, current):
        self.factor, self.current = factor, current

    def forecast(self, history, today):
        w = self.factor * (today["ug"] + 1j * today["vg"]) + self.current
        return np.column_stack([w.real, w.imag])


def fit_drift_model(training):
    wind = training["ug"] + 1j * training["vg"]
    ice = training["u"] + 1j * training["v"]
    (factor, current), *_ = np.linalg.lstsq(np.column_stack([wind, np.ones_like(wind)]), ice, rcond=None)
    return FreeDrift(factor, current)
'''

ICEDRIFT_CONTRACT = (
    "fit_drift_model(training) -> model; model.forecast(history, today) -> float array (n, 2) of the eastward and northward "
    "ice velocity (cm/s) of each buoy listed in today over that day (displacement from 00 UTC to 00 UTC of the next day). "
    "training and history are dicts of numpy arrays, one row per buoy-day, with day (days since 2000-01-01), buoy (id), lat "
    "and lon (00 UTC position, deg; buoys at 70-90 N from the IABP product C), slp_hpa, ug and vg (geostrophic wind, m/s "
    "east and north, from a weighted plane fit to NCEP/NCAR daily-mean sea-level pressure within 500 km, air density 1.3) and "
    "u, v (the observed velocity, cm/s); training covers 2000-2014. Forecasts are requested in order for every day of 2015-2024 "
    "with active buoys; today holds day, buoy, lat, lon, slp_hpa, ug and vg of that day's buoys (the geostrophic wind is the "
    "daily mean over the forecast day); history holds all rows of earlier days, including the previous day's velocities, and "
    "nothing later. " + sandbox(240) + ". Score: root-mean-square vector error sqrt(mean((u - u_obs)^2 + (v - v_obs)^2)) in "
    "cm/s over all 356683 buoy-days; lower is better. Wrong shapes, NaN or values outside [-200, 200] cm/s are invalid")

FAMILIES = [
    dict(name="earth_research_river_nitrate", module="earth_nitrate", direction="minimize", contract=NITRATE_CONTRACT,
         body=body("earth_nitrate", "score(module, cpu_seconds=120)", "minimize"),
         seed=NITRATE_SEED, timeout=240, protocol="recreated", notes=NOTES),
    dict(name="earth_research_snow_depth_to_swe", module="earth_snow", direction="minimize", contract=SNOW_CONTRACT,
         body=body("earth_snow", "score(module, cpu_seconds=180)", "minimize"),
         seed=SNOW_SEED, requires=("py:scipy",), timeout=360, protocol="recreated", notes=NOTES),
    dict(name="earth_research_sea_ice_drift", module="earth_icedrift", direction="minimize", contract=ICEDRIFT_CONTRACT,
         body=body("earth_icedrift", "score(module, cpu_seconds=240)", "minimize"),
         seed=ICEDRIFT_SEED, timeout=480, protocol="recreated", notes=NOTES),
]
