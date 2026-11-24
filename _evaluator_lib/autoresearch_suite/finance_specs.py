"""Family specifications (contracts, seeds, scoring bodies) of the finance collection, part 1.

Registered by scripts/science_finance_expansion.py; kept here so that every
source file stays small. Bodies run inside the generated evaluator with the
candidate ``module`` and parameters ``P``.
"""

PORTFOLIO_CONTRACT = (
    "choose_weights(excess_returns, context) -> array of N finite positions x. excess_returns is a (120, N) float array "
    "of the previous 120 monthly excess returns (decimal, oldest first) of the task's N assets; context = {'cost_rate': 0.005, "
    "'window': 120, 'max_gross': 20.0, 'risk_free': (120,) monthly T-bill returns, 'previous_weights': drifted relative "
    "weights just before rebalancing (None in the first month)}. The evaluator forms DeMiguel-Garlappi-Uppal relative "
    "weights w = x/|sum(x)| (sum(x) must be nonzero and sum|w| <= 20), holds w for the next month, charges 0.5% of "
    "sum|w - previous_weights| per rebalance and requires wealth to stay positive. Score: monthly Sharpe ratio of the "
    "net out-of-sample excess returns over every month of the task period (maximize); the 1/N rule is recomputed on the "
    "same months for comparison"
)

PORTFOLIO_SEED = '''import numpy as np


def choose_weights(excess_returns, context):
    """1/N seed: equal positions in every asset, the benchmark of DeMiguel, Garlappi and Uppal (2009)."""
    return np.ones(excess_returns.shape[1])
'''

PORTFOLIO_BODY = (
    "score, details = finance_portfolio.portfolio_choice_score(module.choose_weights, P['dataset'], start=P['start'], "
    "end=P['end'], window=P['window'], cost=P['cost'], max_gross=P['max_gross'])\n"
    "return runtime.success(score, 'maximize', **details)"
)

PREMIUM_CONTRACT = (
    "forecast_premium(history) -> float: forecast of next month's log equity premium log(1+R_m) - log(1+R_f) (decimal, "
    "|forecast| <= 0.5). history is a dict of 1-D float arrays from 1871-01 through the forecast origin month t (NaN where a "
    "series is unavailable): the Welch-Goyal columns 'Index', 'D12', 'E12', 'b/m', 'tbl', 'AAA', 'BAA', 'lty', 'ntis', "
    "'Rfree', 'infl', 'ltr', 'corpr', 'svar', 'csp', 'CRSP_SPvw', 'CRSP_SPvwx' (decimal rates; inflation of month t is "
    "withheld because the CPI is published with a lag), 'yyyymm' (integers) and 'equity_premium' (log excess return of "
    "each month, NaN before 1926-01). Called once per origin for the 732 targets 1965-01..2025-12. Score: Campbell-Thompson "
    "out-of-sample R^2 in percent against the prevailing mean of the equity premium since 1926-01 (maximize; the seed "
    "scores exactly 0)"
)

PREMIUM_SEED = '''import numpy as np


def forecast_premium(history):
    """Prevailing-mean seed (the Welch-Goyal benchmark): average log equity premium since 1926-01."""
    premium = history["equity_premium"]
    return float(np.mean(premium[history["yyyymm"] >= 192601]))
'''

EXECUTION_CONTRACT = (
    "trade_schedule(problem) -> array of N nonnegative trade sizes n_1..n_N (shares sold in each period) summing to X "
    "(within 1e-6 relative). problem = {'shares': X, 'periods': N, 'horizon_days': T, 'tau': T/N, 'price': 50.0, "
    "'sigma': (N,) volatility per period ($/share/day^0.5), 'eta': (N,) temporary-impact coefficients, 'beta': impact "
    "exponent (1 = linear), 'epsilon': fixed cost ($/share), 'gamma': linear permanent impact ($/share^2), "
    "'risk_aversion': lambda (1/$), 'name': str}. Discrete Almgren-Chriss objective: E = gamma*X^2/2 - gamma*sum(n_k^2)/2 "
    "+ epsilon*sum|n_k| + sum_k tau*eta_k*|n_k/tau|^(1+beta); V = tau*sum_k sigma_k^2*x_k^2 with holdings "
    "x_k = X - (n_1+...+n_k); U = E + lambda*V. Twelve fixed instances: Almgren-Chriss Table 1 parameters with varied N, "
    "lambda and volatility, power-law impact (beta 0.6 and 0.5) and U-shaped intraday liquidity and volatility. Score: mean "
    "over instances of 100*(U - U*)/U*, where U* is the exact optimum (closed form for constant linear impact, otherwise "
    "a convex solve); minimize, 0 is optimal"
)

EXECUTION_SEED = '''import numpy as np


def trade_schedule(problem):
    """TWAP seed: sell the same number of shares in every period."""
    return np.full(problem["periods"], problem["shares"] / problem["periods"])
'''

SVI_CONTRACT = (
    "fit_surface(quotes) -> (8, 5) array of raw SVI parameters [a, b, rho, m, sigma], one row per maturity in increasing "
    "order; total implied variance w(k) = a + b*(rho*(k - m) + sqrt((k - m)^2 + sigma^2)) in log-forward moneyness "
    "k = ln(K/F). quotes = {'spot': 4468.17, 'maturities': (8,) years (days/365), 'maturity_days', 'zero_rates', 'forwards' "
    "(spot*exp(r*T), no dividends), 'strikes': (13,), 'implied_vol': (8, 13), 'log_moneyness': (8, 13), "
    "'total_variance': (8, 13)} for DAX index options on 2002-07-05. Valid only without static arbitrage: b >= 0, |rho| < 1, "
    "sigma >= 1e-4, a + b*sigma*sqrt(1 - rho^2) > 0, wing slopes b(1 + |rho|) <= 2, Durrleman's g(k) >= -1e-10 and "
    "w_{i+1}(k) - w_i(k) >= -1e-10 on a dense grid of |k| <= 6 refined near every vertex, and wing slopes b(1 +- rho) "
    "non-decreasing in maturity. Score: root-mean-square error of the fitted implied volatilities sqrt(w/T) against the "
    "104 quotes, in volatility points (minimize)"
)

SVI_SEED = '''import numpy as np


def fit_surface(quotes):
    """Flat-smile seed: each slice's total variance equals its quote nearest the money (b = 0)."""
    params, previous = [], 0.0
    for i in range(len(quotes["maturities"])):
        j = int(np.argmin(np.abs(quotes["log_moneyness"][i])))
        level = max(float(quotes["total_variance"][i][j]), previous + 1e-6)  # keep calendar order
        previous = level
        params.append([level, 0.0, 0.0, 0.0, 0.1])
    return np.array(params)
'''


FAMILIES = [
    dict(name="science_finance_portfolio_choice_dgu", module="finance_portfolio", direction="maximize",
           contract=PORTFOLIO_CONTRACT, body=PORTFOLIO_BODY, seed=PORTFOLIO_SEED, timeout=300,
           protocol="recreated_verified",
           notes="Rolling-window backtest of DeMiguel, Garlappi and Uppal (2009): 120-month windows, relative weights, "
                 "Sharpe ratio of out-of-sample excess returns and 50 bp proportional costs on turnover from drifted weights. "
                 "Reference check: on DGU's sample (1963-07 to 2004-11) the evaluator's 1/N strategy reproduces DGU's published "
                 "gross monthly Sharpe ratios 0.1353 (industry, exact to four decimals) and 0.1613 versus 0.1623 (FF-1-factor) "
                 "and 1/N turnovers 0.0220 versus 0.0216 and 0.0164 versus 0.0162 with the current CRSP 202509 vintage of the "
                 "French data (validation/finance-checks.json). Deviations: the scored period is 1973-07 to 2025-09, returns are "
                 "net of costs, the first allocation is free, gross exposure is capped at 20 and a strategy that loses all wealth "
                 "is invalid (DGU's unconstrained sample mean-variance policy violates the last two)."),
    dict(name="science_finance_portfolio_choice", module="finance_portfolio", direction="maximize",
           contract=PORTFOLIO_CONTRACT, body=PORTFOLIO_BODY, seed=PORTFOLIO_SEED, timeout=300, protocol="recreated",
           notes="Same rolling-window backtest as the DGU datasets, applied to a dataset DGU did not use; the machinery is "
                 "checked against DGU's published 1/N values on their datasets only."),
    dict(name="science_finance_equity_premium", module="finance_premium", direction="maximize",
           contract=PREMIUM_CONTRACT, seed=PREMIUM_SEED, timeout=300, protocol="recreated",
           body="score, details = finance_premium.premium_score(module.forecast_premium, start=P['start'], end=P['end'])\n"
                "return runtime.success(score, 'maximize', **details)",
           notes="Recursive (expanding-window) monthly forecasts as in Welch and Goyal (2008) and Campbell and Thompson (2008) "
                 "on the 2025 update of the Welch-Goyal data; out-of-sample R^2 is unadjusted and uses log equity premia. "
                 "Published tables use other samples, adjusted R^2 or simple returns, so no published value is reproduced; the "
                 "prevailing-mean benchmark is checked to score exactly 0 and the statistics are checked on synthetic data."),
    dict(name="science_finance_optimal_execution", module="finance_execution", direction="minimize",
           contract=EXECUTION_CONTRACT, seed=EXECUTION_SEED, timeout=120, protocol="recreated_verified", requires=("py:cvxpy",),
           body="score, details = finance_execution.execution_score(module.trade_schedule)\n"
                "return runtime.success(score, 'minimize', **details)",
           notes="Discrete-time model of Almgren and Chriss (2000) with the power-law temporary impact of Almgren (2003) and a "
                 "stylized U-shaped intraday profile. Reference checks: for AC Table 1 parameters the closed form gives "
                 "kappa = 0.607/day and kappa*T = 3.04 (AC state kappa about 0.6/day, kappa*T about 3); the closed form and the "
                 "CVXPY/Clarabel convex solve agree to 1e-15 relative on constant-impact instances, and an independent SLSQP "
                 "solve matches every reference optimum to 1e-10 relative. Permanent impact is set to zero in the power-law "
                 "instances so that the objective stays convex; buying back shares is not allowed."),
    dict(name="science_finance_svi_surface", module="finance_volsurface", direction="minimize",
           contract=SVI_CONTRACT, seed=SVI_SEED, timeout=300, protocol="recreated_verified",
           body="score, details = finance_volsurface.surface_score(module.fit_surface)\n"
                "return runtime.success(score, 'minimize', **details)",
           notes="Static no-arbitrage conditions of Gatheral and Jacquier (2014) for raw SVI slices, checked numerically on a "
                 "dense log-moneyness grid with tolerance 1e-10 plus exact wing conditions. Reference checks: the evaluator "
                 "flags Gatheral and Jacquier's arbitrageable example (Vogt's parameters) with g(k) < 0 for k in about "
                 "[0.64, 1.26]; the sign of g agrees with an independent finite-difference density of the implied Black "
                 "prices; and an independent Heston pricer and Levenberg-Marquardt calibration on the same DAX quotes "
                 "reproduces QuantLib's published calibration error 177.2 (177.23), validating forwards, rates and "
                 "maturities. The arbitrage check is a dense numerical check on |k| <= 6, not a proof for every strike."),
]
