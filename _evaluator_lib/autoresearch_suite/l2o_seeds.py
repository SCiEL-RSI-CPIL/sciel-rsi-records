"""Initial programs of the l2o tasks: simple pure-NumPy optimisers, one per problem class.

``scripts/build_suite.py`` writes ``seed_program(kind)`` as each task's initial program. Every seed
obeys the l2o import policy (standard library and NumPy only), is deterministic, returns a feasible
point on all five instances of its class within the time limit, and leaves a positive gap (or
residual) for program search to remove. They replace a seed that called scipy.optimize SLSQP, which
already matched the references on most convex and LP classes.
"""

BARRIER = '''import numpy as np
from autoresearch_suite import l2o


def _inequalities(problem):
    """g(x) <= 0 for the box, linear, quadratic and second-order-cone constraints: values and gradients (rows)."""
    n, form = problem['n'], problem['form']
    lb, ub, eye = problem['lb'], problem['ub'], np.eye(problem['n'])

    def g(x):
        values, grads = [lb - x, x - ub], [-eye, eye]
        if form == 'qp' and len(problem['h']):
            values.append(problem['G'] @ x - problem['h'])
            grads.append(problem['G'])
        if form == 'qcqp':
            hx = problem['H'] @ x
            values.append(0.5 * hx @ x + problem['g'] @ x - problem['r'])
            grads.append(hx + problem['g'])
        if form == 'socp':
            for A_i, b_i, c_i, d_i in problem['cones']:
                v = A_i @ x + b_i
                norm = np.sqrt(v @ v) + 1e-12
                values.append(np.array([norm - c_i @ x - d_i]))
                grads.append((A_i.T @ v / norm - c_i)[None, :])
        return np.concatenate(values), np.vstack(grads)
    return g


def _gradient(problem, x):
    if problem['form'] == 'lp':
        return problem['c']
    return problem['Q'] @ x + problem['p'] + problem['sin_weight'] * np.cos(x) + problem['l1_weight'] * np.sign(x)


def solve(problem, time_limit):
    # Log-barrier gradient descent in the null space of the equality constraints (x = x0 + N z keeps A x = b).
    # Phase 1 finds a strictly feasible point; phase 2 follows the barrier path for a fixed number of steps.
    n = problem['n']
    A, b = (problem['A_eq'], problem['b_eq']) if problem['form'] == 'lp' else (problem['A'], problem['b'])
    if len(b):
        x0 = np.linalg.lstsq(A, b, rcond=None)[0]
        _, s, vt = np.linalg.svd(A)
        null = vt[int(np.sum(s > 1e-10)):].T
    else:
        x0, null = np.zeros(n), np.eye(n)
    g = _inequalities(problem)
    z = np.zeros(null.shape[1])

    def excess(z):
        values, grads = g(x0 + null @ z)
        over = np.maximum(values + 1e-3, 0.0)
        return 0.5 * over @ over, null.T @ (grads.T @ over)
    step = 1.0
    for _ in range(3000):
        value, grad = excess(z)
        if value == 0.0:
            break
        while step > 1e-12 and excess(z - step * grad)[0] > value - 0.5 * step * grad @ grad:
            step *= 0.5
        z, step = z - step * grad, step * 2.0

    def barrier(z, t):
        x = x0 + null @ z
        values, grads = g(x)
        if np.any(values >= 0):
            return np.inf, None
        return t * l2o.objective(problem, x) - np.sum(np.log(-values)), null.T @ (t * _gradient(problem, x) - grads.T @ (1.0 / values))
    t, step = 1.0, 1.0
    for _ in range(6):
        for _ in range(150):
            value, grad = barrier(z, t)
            if grad is None:
                break
            while step > 1e-14 and barrier(z - step * grad, t)[0] > value - 1e-4 * step * grad @ grad:
                step *= 0.5
            z, step = z - step * grad, step * 2.0
        t *= 10.0
    return x0 + null @ z
'''

SET_COVER = '''import numpy as np


def solve(problem, time_limit):
    # Greedy set cover (cheapest cost per newly covered element), then drop redundant sets. Integral, so not LP-optimal.
    cover = -problem['A_ub']  # elements x sets; a feasible x satisfies cover @ x >= 1
    cost = problem['c']
    x = np.zeros(problem['n'])
    uncovered = np.ones(cover.shape[0], dtype=bool)
    while uncovered.any():
        gain = cover[uncovered].sum(axis=0)
        j = int(np.argmin(np.where(gain > 0, cost / np.maximum(gain, 1e-12), np.inf)))
        x[j] = 1.0
        uncovered &= cover[:, j] == 0
    for j in np.argsort(-cost):
        if x[j] and np.all(cover @ x - cover[:, j] >= 1):
            x[j] = 0.0
    return x
'''

INDEPENDENT_SET = '''import numpy as np


def solve(problem, time_limit):
    # Greedy maximal independent set (minimum remaining degree first). Integral, so not LP-optimal.
    edges = problem['A_ub']  # one row per edge: x_i + x_j <= 1
    n = problem['n']
    adjacent = (edges.T @ edges > 0) & ~np.eye(n, dtype=bool)
    x = np.zeros(n)
    free = np.ones(n, dtype=bool)
    while free.any():
        degree = (adjacent & free[None, :]).sum(axis=1)
        v = int(np.argmin(np.where(free, degree, n + 1)))
        x[v] = 1.0
        free &= ~adjacent[v]
        free[v] = False
    return x
'''

AUCTION = '''import numpy as np


def solve(problem, time_limit):
    # Greedy winner determination: accept bids by price per square root of bundle size while items are free.
    bundles = problem['A_ub']  # items x bids; each item is sold at most once
    price = -problem['c']
    order = np.argsort(-price / np.sqrt(bundles.sum(axis=0)), kind='stable')
    sold = np.zeros(bundles.shape[0], dtype=bool)
    x = np.zeros(problem['n'])
    for j in order:
        items = bundles[:, j] > 0
        if not np.any(sold & items):
            x[j] = 1.0
            sold |= items
    return x
'''

VERTEX_COVER = '''import numpy as np


def solve(problem, time_limit):
    # Greedy vertex cover (highest uncovered degree first), then drop vertices whose edges stay covered.
    incidence = -problem['A_ub']  # edges x vertices; a cover satisfies incidence @ x >= 1
    x = np.zeros(problem['n'])
    uncovered = np.ones(incidence.shape[0], dtype=bool)
    while uncovered.any():
        v = int(np.argmax(incidence[uncovered].sum(axis=0)))
        x[v] = 1.0
        uncovered &= incidence[:, v] == 0
    for v in np.argsort(incidence.sum(axis=0), kind='stable'):
        if x[v]:
            x[v] = 0.0
            if np.any(incidence @ x < 1):
                x[v] = 1.0
    return x
'''

PAGERANK = '''import numpy as np


def solve(problem, time_limit):
    # Power iteration x <- alpha * P^T x + (1 - alpha) / n from the uniform distribution (5 sweeps).
    n = problem['n']
    damped = np.eye(n) - problem['A_eq'][:n]  # alpha * P^T
    teleport = problem['b_eq'][:n]
    x = np.full(n, 1.0 / n)
    for _ in range(5):
        x = damped @ x + teleport
    x = np.clip(x, 0.0, None)
    return x / x.sum()
'''

SEEDS = {"set_cover_lp": SET_COVER, "independent_set_lp": INDEPENDENT_SET, "combinatorial_auction_lp": AUCTION,
         "combinatorial_auction_milp": AUCTION, "min_vertex_cover_milp": VERTEX_COVER, "pagerank_lp": PAGERANK}


def seed_program(kind):
    """Initial program for an l2o problem class (the barrier seed covers QP, QCQP, SOCP and the generic LP)."""
    return SEEDS.get(kind, BARRIER)
