"""Contracts, seeds and scoring bodies of the climate and ocean families (earth research collection)."""
from .earth_contracts import NOTES, body, sandbox

ENSO_SEED = '''import numpy as np

LEADS = 12


class DampedPersistence:
    """Nino 3.4 anomaly persistence damped by lag regressions fitted per calendar month."""

    def __init__(self, climatology, damping):
        self.climatology, self.damping = climatology, damping

    def forecast(self, history):
        month = int(history["month"][-1]) - 1
        anomaly = history["nino34"][-1] - self.climatology[month]
        targets = (month + np.arange(1, LEADS + 1)) % 12
        return self.climatology[targets] + anomaly * self.damping[month]


def fit_enso_model(training):
    nino, month = np.asarray(training["nino34"]), np.asarray(training["month"]) - 1
    recent = slice(len(nino) - 360, len(nino))
    climatology = np.array([nino[recent][month[recent] == m].mean() for m in range(12)])
    anomaly = nino - climatology[month]
    damping = np.zeros((12, LEADS))
    for m in range(12):
        starts = np.where(month[:-LEADS] == m)[0]
        for lead in range(1, LEADS + 1):
            x, y = anomaly[starts], anomaly[starts + lead]
            damping[m, lead - 1] = np.dot(x, y) / np.dot(x, x)
    return DampedPersistence(climatology, damping)
'''

ENSO_CONTRACT = (
    "fit_enso_model(training) -> model; model.forecast(history) -> float array (12,) of the Nino 3.4 area-mean sea-surface "
    "temperature (deg C, ERSSTv5) for each of the 12 months after the last month in history. training and history are dicts "
    "of numpy arrays over consecutive months: year, month (1-12), nino12, nino3, nino34 and nino4 (cosine-weighted mean SST, "
    "deg C, over grid cells centred in 0-10S 90-80W, 5N-5S 150-90W, 5N-5S 170-120W and 5N-5S 160E-150W) and sst (months, 31, "
    "86): ERSSTv5 SST on its 2-degree grid for 30S-30N (latitude ascending) and 120E-70W (longitude 120 to 290 deg E), NaN "
    "over land; training also holds lat (31,) and lon (86,). training covers 1950-01 to 1999-12. Forecasts are then requested "
    "in order for every origin month from 2000-01 to 2024-12; history holds all months from 1950-01 up to and including the "
    "origin month and nothing later. " + sandbox(120) + ". Score: mean over leads 1-12 of the root-mean-square error "
    "(deg C) over the 300 origins; lower is better. Wrong shapes, NaN or values outside [10, 40] deg C are invalid")

GMST_SEED = '''import numpy as np


def predict_gmst(training, inputs):
    """Linear regression of the temperature anomaly on total effective radiative forcing."""
    years = inputs["forcing_year"]
    total = inputs["forcing"]["total"]
    fit = np.isin(years, training["year"])
    slope, intercept = np.polyfit(total[fit], training["gmst"], 1)
    return intercept + slope * total[np.isin(years, inputs["predict_years"])]
'''

GMST_CONTRACT = (
    "predict_gmst(training, inputs) -> float array (45,) of annual global mean near-surface temperature anomalies (deg C from "
    "1961-1990, HadCRUT5 analysis) for 1980-2024. training holds year (1850-1979), gmst and its 95% range gmst_low, gmst_high. "
    "inputs holds forcing_year (1750-2024) and forcing, a dict of annual effective radiative forcing series (W m-2, Forster et al. "
    "2025 update of IPCC AR6) for CO2, CH4, N2O, halogen, minor, O3, H2O_stratospheric, contrails, aerosol-radiation_interactions, "
    "aerosol-cloud_interactions, BC_on_snow, land_use, solar, volcanic, anthro and total; enso_year, enso_month and "
    "relative_nino34 (1854-01 to 2024-12: ERSSTv5 Nino 3.4 anomaly minus the 20S-20N mean SST anomaly, from 1951-1980 monthly "
    "climatologies); and predict_years (1980-2024). No temperature after 1979 is provided. " + sandbox(60) + ". Score: "
    "root-mean-square error (deg C) of the 45 predicted anomalies against HadCRUT5; lower is better. Wrong shapes, NaN or values "
    "outside [-5, 5] deg C are invalid")

WAVES_SEED = '''import numpy as np


def hindcast_waves(train, test):
    """Per buoy, least-squares fit of wave height to the square of the concurrent wind speed."""
    out = {}
    for buoy, past in train.items():
        ok = np.isfinite(past["wvht"]) & np.isfinite(past["wspd"])
        x = np.column_stack([np.ones(ok.sum()), past["wspd"][ok] ** 2])
        a, b = np.linalg.lstsq(x, past["wvht"][ok], rcond=None)[0]
        now = test[buoy]
        index = now["target_index"].astype(int)
        wind = now["wspd"][index]
        wind = np.where(np.isfinite(wind), wind, np.nanmean(past["wspd"]))
        out[buoy] = np.clip(a + b * wind ** 2, 0.0, 20.0)
    return out
'''

WAVES_CONTRACT = (
    "hindcast_waves(train, test) -> dict {buoy: float array (n_targets,)} of significant wave height (m, 0 to 20) at the "
    "target hours of each buoy. train and test map the NDBC buoys 45001, 45006 (Lake Superior), 45002, 45007 (Lake Michigan), "
    "45003, 45008 (Lake Huron) and 45005 (Lake Erie) to dicts with lat, lon, hour (hours since 2009-01-01 00 UTC, one value per "
    "observed hour, ascending) and hourly arrays wdir (deg true, direction the wind comes from), wspd and gst (m/s, at the "
    "buoy's anemometer height), pres (hPa), atmp, wtmp and dewp (deg C), NaN when missing (for each field the valid value "
    "closest to the full hour). train covers 2009-2018 and also holds the wave fields wvht (significant wave height, m), dpd "
    "and apd (dominant and average period, s) and mwd (deg); test covers 2019-2024 without wave fields and holds target_index "
    "(float indices into hour where a wave height was observed). Meteorology at any test hour, earlier or later, may be used. "
    + sandbox(180) + ". Score: root-mean-square error (m) over all 177719 target hours; lower is better. Missing buoys, wrong "
    "shapes, NaN or values outside [0, 20] m are invalid")

HOMOG_SEED = '''import numpy as np


def snht(z):
    """Largest SNHT statistic and the first index after the most likely shift (Alexandersson 1986)."""
    n = len(z)
    k = np.arange(1, n)
    c = np.cumsum(z)[:-1]
    t = k * (c / k) ** 2 + (n - k) * ((z.sum() - c) / (n - k)) ** 2
    i = int(np.argmax(t))
    return i + 1, float(t[i])


def breakpoints(diff, threshold=10.0, min_years=5):
    """Binary segmentation of an annual difference series; returns sorted start indices of segments."""
    found, stack = set(), [(0, len(diff))]
    while stack:
        a, b = stack.pop()
        idx = np.flatnonzero(np.isfinite(diff[a:b])) + a
        if len(idx) < 2 * min_years:
            continue
        x = diff[idx]
        sd = x.std()
        if sd == 0:
            continue
        pos, stat = snht((x - x.mean()) / sd)
        if stat > threshold and min_years <= pos <= len(x) - min_years:
            cut = int(idx[pos])
            found.add(cut)
            stack += [(a, cut), (cut, b)]
    return sorted(found)


def homogenize(networks, calendar):
    out = []
    for obs in networks:
        n_st, n_mo = obs.shape
        months = n_mo // 12
        clim = np.array([[np.nanmean(obs[s, m::12]) for m in range(12)] for s in range(n_st)])
        anom = obs - np.tile(clim, months)
        result = obs.copy()
        for s in range(n_st):
            others = np.delete(anom, s, axis=0)
            reference = np.nanmedian(others, axis=0)
            d = anom[s] - reference
            mad = np.nanmedian(np.abs(d - np.nanmedian(d))) + 1e-9
            bad = np.abs(d - np.nanmedian(d)) > 6 * mad
            result[s, bad] = (np.tile(clim[s], months) + reference + np.nanmedian(d))[bad]
            d[bad] = np.nan
            yearly = np.array([np.nanmean(d[12 * y:12 * y + 12]) if np.isfinite(d[12 * y:12 * y + 12]).sum() >= 10 else np.nan
                               for y in range(months)])
            cuts = [0] + breakpoints(yearly) + [months]
            last = np.nanmean(yearly[cuts[-2]:cuts[-1]])
            for a, b in zip(cuts[:-2], cuts[1:-1]):
                shift = last - np.nanmean(yearly[a:b])
                if np.isfinite(shift):
                    result[s, 12 * a:12 * b] += shift
        out.append(result)
    return out
'''

HOMOG_CONTRACT = (
    "homogenize(networks, calendar) -> list of 40 float arrays (10, 1200): homogenised monthly temperatures (deg C) of each "
    "network's stations. networks is a list of 40 arrays (10 stations, 1200 months) of observed monthly mean temperatures (deg C, "
    "NaN where missing) of 100-year synthetic networks; calendar holds year (1901-2000) and month (1-12) arrays (1200,). The "
    "observations contain non-climatic breaks (about five per century per station, sizes of standard deviation 0.8 deg C with "
    "a seasonal cycle; the most recent segment is unbiased), occasional network-wide clustered breaks, gradual drifts, outliers "
    "(1 percent, 3-5 deg C) and gaps (late starts, 2 percent random). Returned values at missing months are ignored. "
    + sandbox(120) + ". Score: mean over the 400 stations of the centred root-mean-square difference between homogenised and "
    "true annual means (years with at least 10 observed months, computed over the observed months); lower is better. A wrong "
    "list length or array shape, or non-finite or implausible (|value| >= 100) values at observed months are invalid")

FAMILIES = [
    dict(name="earth_research_enso", module="earth_enso", direction="minimize", contract=ENSO_CONTRACT,
         body=body("earth_enso", "score(module, cpu_seconds=120)", "minimize"),
         seed=ENSO_SEED, timeout=240, protocol="recreated", notes=NOTES),
    dict(name="earth_research_gmst_emulation", module="earth_gmst", direction="minimize", contract=GMST_CONTRACT,
         body=body("earth_gmst", "score(module, cpu_seconds=60)", "minimize"),
         seed=GMST_SEED, timeout=150, protocol="recreated", notes=NOTES),
    dict(name="earth_research_great_lakes_waves", module="earth_waves", direction="minimize", contract=WAVES_CONTRACT,
         body=body("earth_waves", "score(module, cpu_seconds=180)", "minimize"),
         seed=WAVES_SEED, timeout=360, protocol="recreated", notes=NOTES),
    dict(name="earth_research_homogenization", module="earth_homog", direction="minimize", contract=HOMOG_CONTRACT,
         body=body("earth_homog", "score(module, cpu_seconds=120)", "minimize"),
         seed=HOMOG_SEED, timeout=240, protocol="recreated", notes=NOTES),
]
