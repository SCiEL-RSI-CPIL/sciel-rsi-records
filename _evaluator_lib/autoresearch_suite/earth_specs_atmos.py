"""Contracts, seeds and scoring bodies of the atmospheric families (earth research collection)."""
from .earth_contracts import NOTES, body, sandbox

TWOSTREAM_SEED = '''import numpy as np


def two_stream_coefficients(omega, g, mu0):
    """Delta-Eddington (Joseph, Wiscombe and Weinman 1976): Eddington coefficients after delta-scaling with f = g^2."""
    f = g ** 2
    omega_s = omega * (1 - f) / (1 - omega * f)
    g_s = (g - f) / (1 - f)
    gamma1 = (7 - omega_s * (4 + 3 * g_s)) / 4
    gamma2 = -(1 - omega_s * (4 - 3 * g_s)) / 4
    gamma3 = (2 - 3 * g_s * mu0) / 4
    return gamma1, gamma2, gamma3, f
'''

TWOSTREAM_CONTRACT = (
    "two_stream_coefficients(omega, g, mu0) -> (gamma1, gamma2, gamma3, f): four float arrays (n,) for n layers given by float "
    "arrays omega (single-scattering albedo, 0.5 to 1, exactly 1 for conservative layers), g (Henyey-Greenstein asymmetry "
    "parameter, 0 to 0.95) and mu0 (cosine of the solar zenith angle, 0.05 to 1). For each layer the evaluator delta-scales with "
    "the forward fraction f (tau' = (1 - omega f) tau, omega' = omega (1 - f) / (1 - omega f)) and solves exactly the two-stream "
    "equations dFup/dtau' = gamma1 Fup - gamma2 Fdown - gamma3 omega' exp(-tau'/mu0) and dFdown/dtau' = gamma2 Fup - gamma1 Fdown "
    "+ (1 - gamma3) omega' exp(-tau'/mu0) (Meador and Weaver 1980; unit beam irradiance, no diffuse light entering at the top, "
    "black surface; omega' is capped at 1 - 1e-10) for the layer's optical depth tau, on which the coefficients cannot depend. "
    + sandbox(60) + ". Score: mean over 12000 fixed random layers (tau log-uniform in 0.01-100, a quarter conservative) of "
    "|R - R_ref| + |T - T_ref|, where R is the reflectance, T the total (direct plus diffuse) transmittance and the references "
    "come from a 96-stream delta-M discrete-ordinate solution; lower is better. Coefficients must satisfy gamma1 > 0, gamma1 >= "
    "|gamma2|, 0 <= gamma3 <= 1 and 0 <= f < 1; NaN or wrong shapes are invalid")

RADII_SEED = '''import numpy as np


class Persistence:
    """Keep the current 34-kt wind radii at every lead."""

    def forecast(self, history, future):
        return np.tile(history["r34"][-1], (len(future["lead_hours"]), 1))


def fit_radii_model(training_storms):
    return Persistence()
'''

RADII_CONTRACT = (
    "fit_radii_model(training_storms) -> model; model.forecast(history, future) -> float array (5, 4) of 34-kt wind radii (n mi) "
    "in the NE, SE, SW and NW quadrants at 12, 24, 36, 48 and 72 h. training_storms is a list of the 2004-2014 Atlantic HURDAT2 "
    "storms as dicts with numpy arrays time_hours (hours since 2004-01-01 00 UTC), lat (deg N), lon (deg E, west negative), "
    "vmax_kt, mslp_hpa (NaN when missing) and r34, r50, r64 ((n, 4) radii in n mi for NE, SE, SW, NW; 0 where the threshold "
    "is not reached in a quadrant, NaN when not analysed), plus status (list of HURDAT2 codes) and year, one entry per 6-hourly "
    "synoptic record. Forecasts are requested in chronological order from every 6-hourly record of a 2015-2024 storm that is "
    "TS, HU or SS with maximum wind >= 34 kt and analysed 34-kt radii and that verifies at one or more leads; history holds "
    "that storm's records up to and including the forecast time (same fields); future holds lead_hours, verifies (1 or 0) "
    "and the best-track lat, lon, vmax_kt and mslp_hpa at each lead (NaN where the lead does not verify). A lead verifies when "
    "the storm is then TS, HU or SS with maximum wind >= 34 kt and analysed 34-kt radii. " + sandbox(120) + ". Score: mean over "
    "the five leads of the mean absolute error (n mi) over verifying cases and the four quadrants; lower is better. Wrong "
    "shapes, NaN or values outside [0, 1000] n mi are invalid")

SOLAR_SEED = '''import numpy as np


def clearness(station, index):
    return np.clip(station["ghi"][index] / np.maximum(station["e0_horizontal"][index], 1.0), 0.0, 1.2)


def estimate_diffuse(train, test):
    """Logistic diffuse fraction kd = 1 / (1 + exp(a + b kt)) fitted by least squares in logit space."""
    kt, kd = [], []
    for station in train.values():
        index = station["target_index"].astype(int)
        kt.append(clearness(station, index))
        kd.append(station["dhi"][index] / station["ghi"][index])
    kt, kd = np.concatenate(kt), np.clip(np.concatenate(kd), 0.02, 0.98)
    b, a = np.polyfit(kt, np.log(1.0 / kd - 1.0), 1)
    out = {}
    for name, station in test.items():
        index = station["target_index"].astype(int)
        fraction = 1.0 / (1.0 + np.exp(a + b * clearness(station, index)))
        out[name] = fraction * station["ghi"][index]
    return out
'''

SOLAR_CONTRACT = (
    "estimate_diffuse(train, test) -> dict {station: float array (n_targets,)} of 1-minute diffuse horizontal irradiance "
    "(W m-2, 0 to 1500) at the target minutes of each test station. train (Bondville, Desert Rock, Fort Peck, Goodwin Creek: "
    "bon, dra, fpk, gwn) and test (Penn State, Sioux Falls, Table Mountain: psu, sxf, tbl) map station codes to dicts with "
    "lat, lon, elevation_m and arrays over every daytime minute (solar zenith < 90 deg) of days 8, 23, ..., 353 of 2022 and "
    "2023: day (days since 2022-01-01), minute (UTC minute of day), zen (solar zenith angle, deg), ghi (global horizontal "
    "irradiance), e0_horizontal (1361 (1 + 0.033 cos(2 pi doy/365)) cos(zen)), temp (deg C), rh (%), pres (hPa), NaN where "
    "SURFRAD's quality flag is not 0, and target_index (float indices of the scored minutes). train also holds dni (direct "
    "normal) and dhi (diffuse) irradiance; test does not. Measurements at any minute of a test day may be used. "
    + sandbox(180) + ". Score: root-mean-square error (W m-2) over the 87316 test-station target minutes (zenith < 85 deg, "
    "GHI >= 10 W m-2, all three components flagged good and closing within max(20 W m-2, 8 percent of GHI)); lower is better. "
    "Missing stations, wrong shapes, NaN or values outside [0, 1500] are invalid")

FAMILIES = [
    dict(name="earth_research_two_stream", module="earth_twostream", direction="minimize", contract=TWOSTREAM_CONTRACT,
         body=body("earth_twostream", "score(module, cpu_seconds=60)", "minimize"),
         seed=TWOSTREAM_SEED, timeout=150, protocol="recreated", notes=NOTES),
    dict(name="earth_research_tc_wind_radii", module="earth_radii", direction="minimize", contract=RADII_CONTRACT,
         body=body("earth_radii", "score(module, cpu_seconds=120)", "minimize"),
         seed=RADII_SEED, timeout=240, protocol="recreated", notes=NOTES),
    dict(name="earth_research_solar_separation", module="earth_solar", direction="minimize", contract=SOLAR_CONTRACT,
         body=body("earth_solar", "score(module, cpu_seconds=180)", "minimize"),
         seed=SOLAR_SEED, timeout=360, protocol="recreated", notes=NOTES),
]
