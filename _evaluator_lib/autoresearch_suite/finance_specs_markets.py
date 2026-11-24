"""Family specifications of the finance collection, part 3: risk estimation and forecasting on market data."""

COVARIANCE_CONTRACT = (
    "estimate_covariance(returns) -> (49, 49) symmetric positive-definite float array. returns is a (126, 49) float array of "
    "the previous 126 daily returns (decimal, oldest first) of the 49 Fama-French industry portfolios. Called every 21 trading "
    "days from 1971-09 to 2025-09 (649 times); the evaluator forms the global minimum-variance weights "
    "w = S^-1 1 / (1' S^-1 1) from the estimate, holds them for the next 21 days and scores the annualized standard deviation "
    "(percent) of the 13,629 daily out-of-sample portfolio returns (minimize). The estimate must be finite, symmetric "
    "(1e-10 relative) and positive definite with condition number below 1e12"
)

COVARIANCE_SEED = '''import numpy as np


def estimate_covariance(returns):
    """Sample-covariance seed."""
    return np.cov(returns, rowvar=False)
'''

VOLATILITY_CONTRACT = (
    "make_forecaster(training_returns, names) -> object with forecast() and update(returns). training_returns is a (7280, 50) "
    "float array of daily returns (decimal) from 1971-03-12 to 1999-12-31: column 0 is the CRSP value-weighted market "
    "(Mkt-RF + RF), columns 1-49 the value-weighted Fama-French industries; names lists the 50 series. The evaluator then "
    "walks through the 6,475 trading days 2000-01-03..2025-09-30: forecast() must return a (50,) array of next-day return "
    "variances in [1e-10, 1]; afterwards update(r) receives that day's (50,) returns. Score: mean QLIKE loss "
    "log(h) + r^2/h over all days and series (minimize); the RiskMetrics EWMA benchmark (lambda 0.94), the difference and a "
    "Diebold-Mariano statistic are reported"
)

VOLATILITY_SEED = '''import numpy as np


class RollingVariance:
    """Seed: mean squared return of the last 63 trading days for every series."""

    def __init__(self, training_returns):
        self.window = list(training_returns[-63:])

    def forecast(self):
        return np.mean(np.square(self.window), axis=0)

    def update(self, returns):
        self.window = self.window[1:] + [returns]


def make_forecaster(training_returns, names):
    return RollingVariance(training_returns)
'''

YIELD_CONTRACT = (
    "forecast_yields(history, horizons) -> (3, 10) float array: forecasts (percent) of the zero-coupon yields at maturities "
    "1..10 years, 1, 6 and 12 months after the origin (rows follow horizons = (1, 6, 12)). history = {'yyyymm': (T,) ints, "
    "'maturities': array 1.0..10.0 (years), 'yields': (T, 10) end-of-month Gurkaynak-Sack-Wright continuously compounded "
    "zero-coupon yields (percent) from 1972-01 through the origin month}. Called at the 415 month-end origins 1990-01..2024-07; "
    "|forecast| <= 30. Score: RMSE of the candidate divided by the RMSE of the random walk (no-change forecast), averaged over "
    "the three horizons and the maturities 1, 2, 3, 5, 7 and 10 years (minimize; the random-walk seed scores exactly 1)"
)

YIELD_SEED = '''import numpy as np


def forecast_yields(history, horizons):
    """Random-walk seed: the latest curve is the forecast for every horizon."""
    return np.repeat(history["yields"][-1][None, :], len(horizons), axis=0)
'''

MACRO_CONTRACT = (
    "forecast_target(history, horizons) -> array of 3 floats: forecasts of the task's target 1, 6 and 12 months after the "
    "origin (horizons = (1, 6, 12)). Targets: for INDPRO and CPIAUCSL the annualized average growth 1200/h * ln(x_{t+h}/x_t) "
    "(percent per year); for UNRATE the change u_{t+h} - u_t (percentage points). history = {'yyyymm': (T,) ints, 'series': "
    "list of the 126 FRED-MD mnemonics, 'tcodes': (126,) McCracken-Ng transformation codes, 'panel': (T, 126) raw levels from "
    "1959-01 through the origin month (NaN = missing), 'target': mnemonic, 'target_kind': 'growth' or 'difference'}. Called "
    "at the 404 month-end origins 1990-01..2023-08 of the 2024-10 vintage (pseudo-real-time); |forecast| <= 1000. Score: "
    "mean over horizons of RMSE(candidate) / RMSE(direct autoregression with BIC lag order 0-6 estimated from 1960), "
    "excluding forecasts whose target window includes 2020-03..2020-12 (minimize; the autoregressive seed scores exactly 1)"
)

MACRO_SEED = '''def forecast_target(history, horizons):
    """Seed: the benchmark direct autoregression with BIC lag selection (scores exactly 1)."""
    from autoresearch_suite.finance_macro import ar_bic
    return ar_bic(history, horizons)
'''

FAMILIES = [
    dict(name="science_finance_covariance_gmv", module="finance_covariance", direction="minimize",
         contract=COVARIANCE_CONTRACT, seed=COVARIANCE_SEED, timeout=300, protocol="recreated",
         body="score, details = finance_covariance.covariance_score(module.estimate_covariance)\n"
              "return runtime.success(score, 'minimize', **details)",
         notes="Out-of-sample global minimum-variance criterion of Ledoit and Wolf (2017) with monthly (21-day) rebalancing on "
               "daily industry-portfolio returns instead of their individual CRSP stocks, a 126-day window instead of 1,260 "
               "days, and N = 49. No published number is reproduced. Local references: sample covariance 11.97, Ledoit-Wolf "
               "shrinkage to the identity 10.82 (matches scikit-learn's LedoitWolf to 1e-19) and to constant correlation 10.90, "
               "an implementation of their analytical nonlinear shrinkage 10.80, and 1/N 16.79 (annualized percent)."),
    dict(name="science_finance_volatility_forecast", module="finance_volatility", direction="minimize",
         contract=VOLATILITY_CONTRACT, seed=VOLATILITY_SEED, timeout=600, protocol="recreated",
         body="score, details = finance_volatility.volatility_score(module.make_forecaster)\n"
              "return runtime.success(score, 'minimize', **details)",
         notes="Out-of-sample comparison of daily variance forecasts in the spirit of Hansen and Lunde (2005), with squared "
               "daily returns as the volatility proxy and the QLIKE loss, which Patton (2011) shows ranks forecasts "
               "consistently with such noisy proxies. The evaluator enforces causality by revealing each day's returns only "
               "after that day's forecasts. Local references: rolling 63-day variance (seed) -7.563, RiskMetrics -7.6125, "
               "GARCH(1,1) and GJR-GARCH(1,1) estimated on 1990-1999 and kept fixed -7.598 and -7.610. No published number is "
               "reproduced: Hansen and Lunde use other assets, intraday realized-variance proxies and other periods."),
    dict(name="science_finance_yield_curve_forecast", module="finance_yields", direction="minimize",
         contract=YIELD_CONTRACT, seed=YIELD_SEED, timeout=300, protocol="recreated",
         body="score, details = finance_yields.yield_score(module.forecast_yields)\n"
              "return runtime.success(score, 'minimize', **details)",
         notes="Recursive out-of-sample yield-curve forecasting as in Diebold and Li (2006), scored by RMSE relative to the "
               "random walk, on Gurkaynak-Sack-Wright fitted zero-coupon yields instead of Fama-Bliss unsmoothed yields, with "
               "1- to 10-year maturities and origins 1990-01..2024-07 instead of 3-month to 10-year maturities and 1994-2000. "
               "Local references: Diebold-Li dynamic Nelson-Siegel with AR(1) factors (15-year window) 1.171; a random walk "
               "plus 0.1 times the change over the horizon length 0.993. No published number is reproduced."),
    dict(name="science_economics_fredmd_forecast", module="finance_macro", direction="minimize",
         contract=MACRO_CONTRACT, seed=MACRO_SEED, timeout=600, protocol="recreated",
         body="score, details = finance_macro.macro_score(module.forecast_target, P['target'])\n"
              "return runtime.success(score, 'minimize', **details)",
         notes="Pseudo-out-of-sample forecasting with many predictors as in Stock and Watson (2002) on the FRED-MD database of "
               "McCracken and Ng (2016): direct h-step forecasts, recursive estimation and RMSE relative to an autoregressive "
               "benchmark. Deviations: one data vintage (2024-10) instead of real-time vintages, origins 1990-01..2023-08, and "
               "target windows touching March-December 2020 excluded. Local references (mean RMSE ratio): a four-factor "
               "diffusion index with two target lags 1.060 (INDPRO), 1.044 (CPIAUCSL), 1.008 (UNRATE); its equal-weight "
               "combination with the benchmark 1.003, 0.985 and 0.969. No published number is reproduced."),
]
