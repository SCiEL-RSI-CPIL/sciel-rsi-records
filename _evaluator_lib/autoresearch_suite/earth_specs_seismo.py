"""Contracts, seeds and scoring bodies of the seismology families (earth research collection)."""
from .earth_contracts import NOTES, body, sandbox

QUAKE_SEED = '''import numpy as np


class SmoothedSeismicity:
    """Time-independent forecast: Gaussian-smoothed past epicentres scaled to the past target rate."""

    def __init__(self, rates):
        self.rates = rates

    def forecast(self, history, day):
        return self.rates


def fit_quake_model(training, grid):
    lat_e, lon_e = np.asarray(grid["lat_edges"]), np.asarray(grid["lon_edges"])
    lat_c, lon_c = (lat_e[:-1] + lat_e[1:]) / 2, (lon_e[:-1] + lon_e[1:]) / 2
    shallow = training["depth"] <= grid["target_max_depth_km"]
    lat, lon = training["lat"][shallow], training["lon"][shallow]
    w_lat = np.exp(-0.5 * ((lat_c[:, None] - lat[None, :]) / 0.1) ** 2)
    w_lon = np.exp(-0.5 * ((lon_c[:, None] - lon[None, :]) / 0.1) ** 2)
    density = w_lat @ w_lon.T + 1e-3
    inside = ((training["mag"] >= grid["target_min_magnitude"]) & shallow & (training["lat"] >= lat_e[0])
              & (training["lat"] < lat_e[-1]) & (training["lon"] >= lon_e[0]) & (training["lon"] < lon_e[-1]))
    daily_rate = inside.sum() / grid["first_forecast_day"]
    return SmoothedSeismicity(daily_rate * density / density.sum())
'''

QUAKE_CONTRACT = (
    "fit_quake_model(training, grid) -> model; model.forecast(history, day) -> float array (50, 70) of the expected number of "
    "target earthquakes (magnitude >= 3.45, depth <= 30 km) during [day, day + 1) in each 0.1-degree cell: row i is latitude "
    "32.0 + 0.1 i to 32.1 + 0.1 i deg N, column j is longitude -121.0 + 0.1 j to -120.9 + 0.1 j deg E (grid['lat_edges'] (51,), "
    "grid['lon_edges'] (71,)). training and history are dicts of numpy arrays t (days since 1981-01-01 00:00 UTC), lat, lon (deg), "
    "depth (km) and mag of all ComCat earthquakes with magnitude >= 2.5 in 31-38 N, 122-113 W, sorted by time; training holds "
    "the events before 2016-01-01. grid also gives target_min_magnitude 3.45, target_max_depth_km 30, first_forecast_day 12783 "
    "(2016-01-01) and last_forecast_day 16070 (2024-12-31). Forecasts are requested in order for every day from 2016-01-01 to "
    "2024-12-31 (day is the float day number); history then holds every event before 00:00 UTC of that day and nothing later. "
    + sandbox(300) + ". Score: information gain per target earthquake (nats) of the joint Poisson log-likelihood of the observed "
    "daily cell counts (1047 target events) over the evaluator's time-independent reference (1981-2015 epicentres smoothed with "
    "a 0.15-degree Gaussian kernel and scaled to the 1981-2015 target rate); higher is better. Rates below 1e-10, NaN, wrong "
    "shapes or daily totals above 1e4 are invalid")

AFTERSHOCK_SEED = '''import math

import numpy as np


def expected_count(a, p, magnitude, offset, length, c=0.05):
    """Reasenberg-Jones (1989) expected number of M >= 5 aftershocks in [offset, offset + length) days (b = 1)."""
    integral = ((offset + length + c) ** (1 - p) - (offset + c) ** (1 - p)) / (1 - p)
    return 10 ** (a + magnitude - 5.0) * integral


class PoissonReasenbergJones:
    def __init__(self, a, p, edges):
        self.a, self.p, self.edges = a, p, [int(e) for e in edges]

    def forecast(self, history, case):
        mean = expected_count(self.a, self.p, case["main_mag"], case["start"] - case["main_t"], case["window_days"])
        n = np.arange(self.edges[-1])
        log_pmf = n * math.log(mean) - mean - np.array([math.lgamma(k + 1.0) for k in n])
        pmf = np.exp(log_pmf)
        probs = [pmf[self.edges[i]:self.edges[i + 1]].sum() for i in range(len(self.edges) - 1)] + [max(0.0, 1.0 - pmf.sum())]
        probs = np.maximum(np.array(probs), 1e-6)
        return probs / probs.sum()


def fit_aftershock_model(history, training_cases, info):
    """Poisson maximum likelihood of the productivity a and decay p on the training cases (grid search)."""
    offsets = training_cases["start"] - training_cases["main_t"]
    counts = training_cases["count"]
    best = None
    for p in np.arange(0.75, 1.40, 0.05):
        for a in np.arange(-3.5, -1.0, 0.05):
            mean = expected_count(a, p, training_cases["main_mag"], offsets, training_cases["window_days"])
            ll = np.sum(counts * np.log(mean) - mean)
            if best is None or ll > best[0]:
                best = (ll, a, p)
    return PoissonReasenbergJones(best[1], best[2], info["bin_edges"])
'''

AFTERSHOCK_CONTRACT = (
    "fit_aftershock_model(history, training_cases, info) -> model; model.forecast(history, case) -> float array (17,) of "
    "probabilities (each >= 1e-9, summing to 1 within 1e-6) that the number of target earthquakes falls in the bins [0], [1], "
    "..., [9], [10-14], [15-19], [20-29], [30-49], [50-99], [100-199], [200 or more] (info['bin_edges'] = 0, 1, ..., 10, 15, 20, "
    "30, 50, 100, 200). history is a dict of numpy arrays t (days since 1980-01-01 00:00 UTC), lat, lon, depth (km) and mag of all "
    "ComCat earthquakes with magnitude >= 5 worldwide, sorted by time. A case is a dict of floats main_t, main_lat, main_lon, "
    "main_depth, main_mag (a shallow, depth <= 70 km, magnitude >= 6 mainshock that is not within the zone of an equal or larger "
    "event of the previous 365 days), start (main_t + 1 or main_t + 7 days), window_days (7 or 30) and radius_km = max(50, "
    "2 * 10^(0.5 main_mag - 1.8)); the target is the number of magnitude >= 5 events at any depth within radius_km of the "
    "mainshock epicentre during [start, start + window_days). training_cases holds the same fields plus the observed count for "
    "the 4207 cases with start before 2015-01-01, and the fit-time history holds the events before 2015-01-01. Forecasts are then "
    "requested in order of start for the 1443 cases starting from 2015-01-01 to 2024-11-22; history then holds every event before "
    "the case's start and nothing later. " + sandbox(240) + ". Score: mean natural-log probability assigned to the observed bins; "
    "higher is better. Wrong shapes, NaN, probabilities below 1e-9 or not summing to 1 are invalid")

MC_SEED = '''import numpy as np

BIN = 0.1


def estimate_b_and_mc(catalogues):
    """Maximum-curvature Mc plus 0.2 and the Aki-Utsu maximum-likelihood b above it (Woessner and Wiemer 2005)."""
    out = []
    for magnitudes in catalogues:
        values, counts = np.unique(np.round(magnitudes, 1), return_counts=True)
        mc = values[np.argmax(counts)] + 0.2
        above = magnitudes[magnitudes >= mc - 1e-9]
        b = np.log10(np.e) / max(above.mean() - (mc - BIN / 2), 1e-3) if len(above) > 1 else 1.0
        out.append([float(np.clip(b, 0.1, 3.0)), float(mc)])
    return np.array(out)
'''

MC_CONTRACT = (
    "estimate_b_and_mc(catalogues) -> float array (600, 2) of [b-value, magnitude of completeness] for each catalogue. "
    "catalogues is a list of 600 float arrays of earthquake magnitudes reported in 0.1 bins. Each synthetic catalogue has "
    "Gutenberg-Richter magnitudes (b drawn from 0.6-1.4) starting 3 sigma below mu and thinned by the detection probability "
    "Phi((m - mu) / sigma) (mu from 0.5-3.0, sigma from 0.05-0.5), with 150-5000 detected events. " + sandbox(120) + ". "
    "Score: mean absolute error of b over the 600 catalogues; lower is better. The completeness estimate is compared with "
    "the 95 percent detection magnitude mu + 1.645 sigma and reported but not scored. Wrong shapes, NaN, b outside [0.1, 3] or "
    "Mc outside [-2, 10] are invalid")

FAMILIES = [
    dict(name="earth_research_socal_quakes", module="earth_quakes", direction="maximize", contract=QUAKE_CONTRACT,
         body=body("earth_quakes", "score(module, cpu_seconds=300)", "maximize"),
         seed=QUAKE_SEED, timeout=600, protocol="recreated", notes=NOTES),
    dict(name="earth_research_aftershock_counts", module="earth_aftershocks", direction="maximize", contract=AFTERSHOCK_CONTRACT,
         body=body("earth_aftershocks", "score(module, cpu_seconds=240)", "maximize"),
         seed=AFTERSHOCK_SEED, requires=("py:scipy",), timeout=480, protocol="recreated", notes=NOTES),
    dict(name="earth_research_b_value", module="earth_mc", direction="minimize", contract=MC_CONTRACT,
         body=body("earth_mc", "score(module, cpu_seconds=120)", "minimize"),
         seed=MC_SEED, timeout=240, protocol="recreated", notes=NOTES),
]
