"""Family specifications of the finance collection, part 5: trading and hedging models."""

MARKET_MAKING_CONTRACT = (
    "quote(t, inventory, mid, params) -> (bid_depths, ask_depths): two float arrays of shape (4000,), one entry per simulated "
    "path, the distances below and above the mid price at which to quote in this step (np.inf = no quote; values >= -3/k). "
    "Called at every step n = 0..999 of each regime with t = n*dt, inventory (4000,) ints in [-Q, Q], mid (4000,) prices and "
    "params = {'sigma', 'A', 'k', 'gamma', 'T', 'steps', 'Q'}. Model: the bid is hit with probability 1 - exp(-A exp(-k "
    "bid_depth) dt) and the ask lifted likewise, independently; each fill earns its depth and moves inventory by one unit "
    "within |q| <= Q = 30 (quotes that would breach the bound are ignored); the mid moves by sigma*sqrt(dt)*N(0,1). Objective "
    "per path: spread captured minus (gamma/2)*sigma^2*sum(q^2 dt). Score: mean over three regimes (Avellaneda-Stoikov's "
    "example sigma 2, A 140, k 1.5, T 1 with gamma 0.05 and 0.5, and a thinner market) of the mean objective divided by that of "
    "the exact optimal policy of this discrete model on the same random numbers (maximize; about 1 at the optimum)"
)

MARKET_MAKING_SEED = '''import numpy as np


def quote(t, inventory, mid, params):
    """Seed: quote both sides at the risk-neutral depth 1/k, ignoring inventory."""
    depth = np.full(len(inventory), 1.0 / params["k"])
    return depth, depth.copy()
'''

FAMILIES = [
    dict(name="science_finance_market_making", module="finance_marketmaking", direction="maximize",
         contract=MARKET_MAKING_CONTRACT, seed=MARKET_MAKING_SEED, timeout=300, protocol="recreated_verified",
         body="score, details = finance_marketmaking.market_making_score(module.quote)\n"
              "return runtime.success(score, 'maximize', **details)",
         notes="Avellaneda-Stoikov dealer model in discrete time with the risk-adjusted objective of Gueant (2017) (running "
               "inventory penalty instead of exponential utility) and inventory bounds as in Gueant, Lehalle and Fernandez-Tapia "
               "(2013). The normalizing policy is the exact optimum of the discrete model by backward induction. Checks: the "
               "dynamic-programming value agrees with the simulated mean of its own policy within two standard errors in every "
               "regime; the closed-form approximation 1/k +- (2q +- 1)/2 * sqrt(gamma sigma^2 e / (2 A k)) scores 0.998 and the "
               "inventory-blind seed 0.742. Scores are Monte Carlo estimates on 4000 fixed paths per regime."),
]
