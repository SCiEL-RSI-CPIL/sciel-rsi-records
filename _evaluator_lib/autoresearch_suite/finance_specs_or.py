"""Family specifications of the finance collection, part 4: OR-Library portfolio benchmarks."""

CCEF_CONTRACT = (
    "build_frontier(problem) -> (51, N) float array: one portfolio per target return. problem = {'name': market, 'mean': (N,) "
    "expected weekly returns, 'cov': (N, N) covariance, 'K': 10, 'min_weight': 0.01, 'max_weight': 1.0, 'target_returns': (51,) "
    "evenly spaced from the return of the unconstrained minimum-variance portfolio to the highest return attainable with the "
    "constraints}. Every portfolio must hold exactly 10 assets (|w| <= 1e-12 counts as not held), each held weight in "
    "[0.01, 1], weights summing to 1 and expected return equal to its target (all within 1e-8). Called once for each "
    "OR-Library market: Hang Seng (N = 31), DAX 100 (85), FTSE 100 (89), S&P 100 (98), Nikkei 225 (225). Score: Chang et al.'s "
    "percentage error of each portfolio against the published unconstrained efficient frontier, min(100|s - s*(r)|/s*(r), "
    "100|r - r*(s)|/r*(s)) by linear interpolation on the 2000 published frontier points (s = standard deviation, r = return), "
    "averaged over the 51 targets and then over the five markets (minimize)"
)

CCEF_SEED = '''import cvxpy as cp
import numpy as np


def _restricted(problem, support, target):
    mu, cov = problem["mean"][support], problem["cov"][np.ix_(support, support)]
    w = cp.Variable(len(support))
    constraints = [cp.sum(w) == 1, mu @ w == target, w >= problem["min_weight"], w <= problem["max_weight"]]
    prob = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov))), constraints)
    prob.solve(solver="CLARABEL")
    return None if prob.status != "optimal" else w.value


def build_frontier(problem):
    """Seed: keep the K largest positions of the unconstrained frontier portfolio at each target and re-optimize them
    with the holding bounds; fall back to the K assets with the highest mean."""
    mu, cov, K = problem["mean"], problem["cov"], problem["K"]
    n = len(mu)
    w = cp.Variable(n)
    target = cp.Parameter()
    unconstrained = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov))), [cp.sum(w) == 1, w >= 0, mu @ w == target])
    rows = []
    for goal in problem["target_returns"]:
        target.value = goal
        unconstrained.solve(solver="CLARABEL")
        for support in (np.sort(np.argsort(-w.value)[:K]), np.sort(np.argsort(-mu)[:K])):
            x = _restricted(problem, support, goal)
            if x is not None:
                row = np.zeros(n)
                row[support] = x
                rows.append(row)
                break
        else:
            raise RuntimeError("no feasible support for target %r" % goal)
    return np.array(rows)
'''

TRACKING_CONTRACT = (
    "rebalance(state) -> array of N target weights, or None to keep the current shares. Called at weeks 145, 158, ..., 288 "
    "(every 13 weeks) for each OR-Library market: Hang Seng (N = 31), DAX 100 (85), FTSE 100 (89), S&P 100 (98), Nikkei 225 "
    "(225). state = {'week': t, 'index_prices': (t+1,) weekly index levels for weeks 0..t, 'stock_prices': (t+1, N), "
    "'holdings': (N,) shares held, 'portfolio_value': value before trading, 'K': 10, 'min_weight': 0.01, 'max_weight': 1.0, "
    "'cost_rate': 0.01, 'rebalance_every': 13}. Weights: at most 10 stocks held (|w| <= 1e-12 counts as not held), each held "
    "weight in [0.01, 1], summing to 1; a portfolio is required at week 145. The first purchase is free, later trades pay 1% of "
    "the traded value, and shares are held fixed between rebalances. Score: out-of-sample tracking error, the root-mean-square "
    "difference between weekly log returns of the portfolio (net of costs) and of the index over weeks 146..290, in percent, "
    "averaged over the five markets (minimize)"
)

TRACKING_SEED = '''import numpy as np
from scipy.optimize import nnls


def rebalance(state):
    """Seed: at week 145 buy the 10 stocks most correlated with the index, weighted by non-negative least squares of
    index returns on their returns (each at least 1%); then buy and hold."""
    if state["week"] != 145:
        return None
    index_returns = np.diff(np.log(state["index_prices"]))
    stock_returns = np.diff(np.log(state["stock_prices"]), axis=0)
    corr = np.array([np.corrcoef(stock_returns[:, j], index_returns)[0, 1] for j in range(stock_returns.shape[1])])
    chosen = np.argsort(-corr)[:state["K"]]
    coef, _ = nnls(stock_returns[:, chosen], index_returns)
    share = np.maximum(coef, 0.0) + 1e-12
    w = np.zeros(stock_returns.shape[1])
    w[chosen] = state["min_weight"] + (1.0 - state["min_weight"] * len(chosen)) * share / share.sum()
    return w
'''

FAMILIES = [
    dict(name="science_finance_cardinality_frontier", module="finance_ccef", direction="minimize",
         contract=CCEF_CONTRACT, seed=CCEF_SEED, timeout=600, protocol="recreated", requires=("py:cvxpy",),
         body="score, details = finance_ccef.frontier_score(module.build_frontier)\n"
              "return runtime.success(score, 'minimize', **details)",
         notes="Cardinality-constrained mean-variance model of Chang, Meade, Beasley and Sharaiha (2000) on their five OR-Library "
               "markets with their parameters (K = 10, holdings 0.01 to 1) and their percentage-error measure against the "
               "published unconstrained efficient frontier. Deviation: portfolios are required at 51 fixed target returns "
               "(epsilon-constraint form) instead of the 51 risk-aversion weights of their lambda sweep, so that coverage of the "
               "frontier is enforced and the error cannot be lowered by clustering points; published mean percentage errors are "
               "therefore not directly comparable. Check: an independent long-only quadratic program on the parsed means and "
               "correlations reproduces OR-Library's published frontier points to 2.5e-5 relative variance."),
    dict(name="science_finance_index_tracking", module="finance_tracking", direction="minimize",
         contract=TRACKING_CONTRACT, seed=TRACKING_SEED, timeout=600, protocol="recreated", requires=("py:scipy",),
         body="score, details = finance_tracking.tracking_score(module.rebalance)\n"
              "return runtime.success(score, 'minimize', **details)",
         notes="Index tracking of Beasley, Meade and Chang (2003) on their five OR-Library markets: buy-and-hold positions in at "
               "most K = 10 stocks (holdings 1% to 100%), the first 145 weeks as the estimation period and the last 145 weeks "
               "for out-of-sample evaluation, root-mean-square tracking error of weekly log returns (their alpha = 2), "
               "proportional transaction costs of 1%. Deviations: optional rebalancing every 13 weeks with costs charged to the "
               "portfolio value (instead of their single rebalance with a cost budget and their excess-return trade-off), a "
               "free initial purchase and an at-most-K constraint. No published number is reproduced. Local references: the "
               "correlation/NNLS buy-and-hold seed 1.087; greedy forward selection on 104 weeks refreshed every 26 weeks 0.764."),
]
