"""Contracts, seeds and scoring bodies of the ecology and environmental-monitoring families (earth research collection)."""
from .earth_contracts import NOTES, body, sandbox

SDM_SEED = '''import numpy as np


def gaussian_ratio(presence, background):
    """Per-covariate Gaussian log-density ratio of presences to background (naive Bayes)."""
    mu_p, sd_p = np.nanmean(presence, axis=0), np.nanstd(presence, axis=0) + 1e-6
    mu_b, sd_b = np.nanmean(background, axis=0), np.nanstd(background, axis=0) + 1e-6

    def score(x):
        x = np.where(np.isnan(x), mu_b, x)
        lp = -0.5 * ((x - mu_p) / sd_p) ** 2 - np.log(sd_p)
        lb = -0.5 * ((x - mu_b) / sd_b) ** 2 - np.log(sd_b)
        return np.sum(lp - lb, axis=1)
    return score


def predict_distributions(regions):
    out = {}
    for name, region in regions.items():
        keep = [i for i, c in enumerate(region["covariates"]) if c not in region["categorical"]]
        background = region["background"]["x"][:, keep]
        out[name] = {}
        for group in region["sites"].values():
            sites = group["x"][:, keep]
            for species in group["species"]:
                model = gaussian_ratio(region["presence"][species]["x"][:, keep], background)
                out[name][species] = model(sites)
    return out
'''

SDM_CONTRACT = (
    "predict_distributions(regions) -> dict {region: {species_id: float array (n_sites,)}} of habitat-suitability scores (any "
    "finite real numbers; only their ranking matters) at the presence-absence survey sites of each species' biological group. "
    "regions maps AWT, CAN, NSW, NZ, SA and SWI to dicts with covariates (list of k names), categorical (names of categorical "
    "covariates: CAN ontveg, NSW vegsys, NZ age and toxicats, SWI calc), coordinates (text naming the x/y system), presence "
    "{species_id: {'x': (n, k) covariate values, 'xy': (n, 2) coordinates}} of presence-only records, background {'x': (m, k), "
    "'xy': (m, 2)} of random background points, and sites {group: {'x': (s, k), 'xy': (s, 2), 'species': [ids of the species "
    "evaluated at these sites]}}; NaN marks a missing covariate value. Presence-absence outcomes at the sites are never provided. "
    + sandbox(300) + ". Score: mean over the 226 species of the area under the ROC curve (tied scores count one half) of the site "
    "scores against the observed presences and absences; higher is better. Missing species, wrong shapes or non-finite scores "
    "are invalid")

CO2_SEED = '''import numpy as np

LEADS = 12


def design(t):
    """Quadratic trend and two annual harmonics in decimal time t (years)."""
    w = 2 * np.pi * t
    return np.column_stack([np.ones_like(t), t, t ** 2, np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)])


class TrendAndCycle:
    """Refit a quadratic trend plus mean seasonal cycle to the last ten years before every forecast."""

    def forecast(self, history):
        t = history["year"] + (history["month"] - 0.5) / 12.0
        recent = slice(len(t) - 120, len(t))
        origin = t[-1]
        x = design(t[recent] - origin)
        beta, *_ = np.linalg.lstsq(x, history["co2_ppm"][recent], rcond=None)
        future = np.arange(1, LEADS + 1) / 12.0
        return design(future) @ beta


def fit_co2_model(training):
    return TrendAndCycle()
'''

CO2_CONTRACT = (
    "fit_co2_model(training) -> model; model.forecast(history) -> float array (12,) of monthly mean atmospheric CO2 at Mauna Loa "
    "(ppm, NOAA GML/SIO record) for each of the 12 months after the last month in history. training and history are dicts of "
    "numpy arrays over consecutive months from 1958-03: year, month, co2_ppm, measured_days (number of measurement days; -1 "
    "for interpolated months and for the 1958-1974 Scripps values) and relative_nino34 (ERSSTv5 Nino 3.4 anomaly minus the "
    "20S-20N mean SST anomaly, from 1951-1980 monthly climatologies). training ends in 1999-12. Forecasts are then requested in "
    "order for every origin month from 2000-01 to 2024-12; history holds all months up to and including the origin month and "
    "nothing later. " + sandbox(120) + ". Score: mean over leads 1-12 of the root-mean-square error (ppm) over the 300 origins, "
    "using only measured (not interpolated) verifying months; lower is better. Wrong shapes, NaN or values outside [250, 600] "
    "ppm are invalid")

FAMILIES = [
    dict(name="earth_research_species_distribution", module="earth_sdm", direction="maximize", contract=SDM_CONTRACT,
         body=body("earth_sdm", "score(module, cpu_seconds=300)", "maximize"),
         seed=SDM_SEED, timeout=600, protocol="recreated", notes=NOTES),
    dict(name="earth_research_co2_forecast", module="earth_co2", direction="minimize", contract=CO2_CONTRACT,
         body=body("earth_co2", "score(module, cpu_seconds=120)", "minimize"),
         seed=CO2_SEED, timeout=240, protocol="recreated", notes=NOTES),
]
