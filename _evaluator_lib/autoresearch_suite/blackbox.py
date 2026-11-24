"""Black-box optimization families (recreated protocols).

* ``BBOB-like`` single-objective functions f1-f24 with the standard function
  definitions, a random optimum shift and (where the original uses one) a random
  rotation, in a fixed dimension. These follow the COCO/BBOB definitions but are
  not COCO's official instances; scores are comparable within this suite only.
* An AOCC score (area over the convergence curve) as used by LLaMEA-BO.
* A numpy Gaussian-process Bayesian-optimization loop whose acquisition function
  is the candidate (FunBO-style), plus a cost-aware variant with a documented
  synthetic cost model (EvolCAF-style, cost model differs from the paper).
* Bi- and tri-objective test problems (ZDT1-6, DTLZ1/2/4/7) with exact 2D and
  3D hypervolume for multi-objective optimizer candidates (LLaMEA-MOBO-style).
"""
from __future__ import annotations

import math

import numpy as np

from .runtime import CandidateError, require


# ---------------------------------------------------------------------------
# BBOB-like functions
# ---------------------------------------------------------------------------

def _rotation(rng, d):
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.sign(np.diag(r))


def _lambda(alpha, d):
    return np.diag(alpha ** (0.5 * np.arange(d) / max(d - 1, 1)))


def _tosz(x):
    xh = np.where(x != 0, np.log(np.abs(x)), 0.0)
    c1 = np.where(x > 0, 10.0, 5.5)
    c2 = np.where(x > 0, 7.9, 3.1)
    return np.sign(x) * np.exp(xh + 0.049 * (np.sin(c1 * xh) + np.sin(c2 * xh)))


def _tasy(x, beta):
    d = len(x)
    idx = np.arange(d) / max(d - 1, 1)
    out = x.copy()
    pos = x > 0
    out[pos] = x[pos] ** (1 + beta * idx[pos] * np.sqrt(x[pos]))
    return out


def _fpen(x):
    return float(np.sum(np.maximum(0, np.abs(x) - 5) ** 2))


class BBOBFunction:
    """One of the 24 BBOB functions, dimension d, random shift/rotation from a seed."""

    NAMES = {1: "Sphere", 2: "Ellipsoidal", 3: "Rastrigin", 4: "Büche-Rastrigin", 5: "Linear slope", 6: "Attractive sector",
             7: "Step ellipsoidal", 8: "Rosenbrock", 9: "Rosenbrock rotated", 10: "Ellipsoidal rotated", 11: "Discus", 12: "Bent cigar",
             13: "Sharp ridge", 14: "Different powers", 15: "Rastrigin rotated", 16: "Weierstrass", 17: "Schaffers F7", 18: "Schaffers F7 ill-conditioned",
             19: "Griewank-Rosenbrock", 20: "Schwefel", 21: "Gallagher 101 peaks", 22: "Gallagher 21 peaks", 23: "Katsuura", 24: "Lunacek bi-Rastrigin"}

    def __init__(self, fid, dim, instance=1):
        require(1 <= fid <= 24, "BBOB function id must be in 1..24")
        self.fid, self.dim = fid, dim
        rng = np.random.default_rng(1000 * fid + instance)
        self.xopt = rng.uniform(-4, 4, dim)
        self.fopt = float(np.round(rng.uniform(-100, 100), 2))
        self.R, self.Q = _rotation(rng, dim), _rotation(rng, dim)
        self.bounds = (-5.0, 5.0)
        if fid in (21, 22):
            n = 101 if fid == 21 else 21
            self.peaks = rng.uniform(-4.9, 4.9, (n, dim))
            self.peaks[0] = self.xopt
            self.weights = np.concatenate(([10.0], 1.1 + 8 * np.arange(1, n) / (n - 2)))
            alphas = 1000 ** (2 * np.arange(n) / (n - 1))
            rng.shuffle(alphas)
            alphas[0] = 1000.0
            self.C = [_lambda(a, dim) / a ** 0.25 for a in alphas]
        if fid == 24:
            self.xopt = 2.5 * np.sign(rng.standard_normal(dim)) * 0.5 * np.ones(dim) * np.sign(self.xopt + 1e-9)

    def __call__(self, x):
        x = np.asarray(x, dtype=float).ravel()
        require(x.shape == (self.dim,), f"expected a point of dimension {self.dim}")
        return float(self.raw(x) + self.fopt)

    def raw(self, x):  # noqa: C901 - one branch per BBOB function
        d, fid = self.dim, self.fid
        z = x - self.xopt
        if fid == 1:
            return float(np.sum(z ** 2))
        if fid == 2:
            z = _tosz(z)
            return float(np.sum(1e6 ** (np.arange(d) / max(d - 1, 1)) * z ** 2))
        if fid == 3:
            z = _lambda(10, d) @ _tasy(_tosz(z), 0.2)
            return float(10 * (d - np.sum(np.cos(2 * np.pi * z))) + np.sum(z ** 2))
        if fid == 4:
            z = _tosz(z)
            # COCO f4 scales selected positive coordinates by 10 before
            # squaring in the objective, not by 100.
            s = np.where((np.arange(d) % 2 == 0) & (z > 0), 10.0, 1.0) * 10 ** (0.5 * np.arange(d) / max(d - 1, 1))
            z = s * z
            return float(10 * (d - np.sum(np.cos(2 * np.pi * z))) + np.sum(z ** 2) + 100 * _fpen(x))
        if fid == 5:
            xo = 5 * np.sign(self.xopt + 1e-9)
            s = np.sign(xo) * 10 ** (np.arange(d) / max(d - 1, 1))
            zz = np.where(x * xo < 25, x, xo)
            return float(np.sum(5 * np.abs(s) - s * zz))
        if fid == 6:
            z = self.Q @ (_lambda(10, d) @ (self.R @ z))
            s = np.where(z * self.xopt > 0, 100.0, 1.0)
            return float(_tosz(np.array([np.sum((s * z) ** 2)]))[0] ** 0.9)
        if fid == 7:
            zh = _lambda(10, d) @ (self.R @ z)
            zt = np.where(np.abs(zh) > 0.5, np.floor(0.5 + zh), np.floor(0.5 + 10 * zh) / 10)
            zq = self.Q @ zt
            return float(0.1 * max(abs(zh[0]) / 1e4, np.sum(100 ** (np.arange(d) / max(d - 1, 1)) * zq ** 2)) + _fpen(x))
        if fid == 8:
            zz = max(1, math.sqrt(d) / 8) * z + 1
            return float(np.sum(100 * (zz[:-1] ** 2 - zz[1:]) ** 2 + (zz[:-1] - 1) ** 2))
        if fid == 9:
            zz = max(1, math.sqrt(d) / 8) * (self.R @ x) + 0.5
            return float(np.sum(100 * (zz[:-1] ** 2 - zz[1:]) ** 2 + (zz[:-1] - 1) ** 2))
        if fid == 10:
            zz = _tosz(self.R @ z)
            return float(np.sum(1e6 ** (np.arange(d) / max(d - 1, 1)) * zz ** 2))
        if fid == 11:
            zz = _tosz(self.R @ z)
            return float(1e6 * zz[0] ** 2 + np.sum(zz[1:] ** 2))
        if fid == 12:
            zz = self.R @ _tasy(self.R @ z, 0.5)
            return float(zz[0] ** 2 + 1e6 * np.sum(zz[1:] ** 2))
        if fid == 13:
            zz = self.Q @ (_lambda(10, d) @ (self.R @ z))
            return float(zz[0] ** 2 + 100 * math.sqrt(np.sum(zz[1:] ** 2)))
        if fid == 14:
            zz = self.R @ z
            return float(math.sqrt(np.sum(np.abs(zz) ** (2 + 4 * np.arange(d) / max(d - 1, 1)))))
        if fid == 15:
            zz = self.R @ (_lambda(10, d) @ (self.Q @ _tasy(_tosz(self.R @ z), 0.2)))
            return float(10 * (d - np.sum(np.cos(2 * np.pi * zz))) + np.sum(zz ** 2))
        if fid == 16:
            zz = self.R @ (_lambda(1 / 100, d) @ (self.Q @ _tosz(self.R @ z)))
            k = np.arange(12)
            f0 = np.sum(0.5 ** k * np.cos(2 * np.pi * 3 ** k * 0.5))
            total = sum(np.sum(0.5 ** k * np.cos(2 * np.pi * 3 ** k * (zi + 0.5))) for zi in zz)
            return float(10 * (total / d - f0) ** 3 + 10 / d * _fpen(x))
        if fid in (17, 18):
            cond = 10 if fid == 17 else 1000
            zz = _lambda(cond, d) @ (self.Q @ _tasy(self.R @ z, 0.5))
            s = np.sqrt(zz[:-1] ** 2 + zz[1:] ** 2)
            val = np.mean(np.sqrt(s) + np.sqrt(s) * np.sin(50 * s ** 0.2) ** 2) ** 2
            return float(val + 10 * _fpen(x))
        if fid == 19:
            zz = max(1, math.sqrt(d) / 8) * (self.R @ x) + 0.5
            s = 100 * (zz[:-1] ** 2 - zz[1:]) ** 2 + (zz[:-1] - 1) ** 2
            return float(10 / (d - 1) * np.sum(s / 4000 - np.cos(s)) + 10)
        if fid == 20:
            xh = 2 * np.sign(self.xopt + 1e-9) * x
            zh = xh.copy()
            zh[1:] = xh[1:] + 0.25 * (xh[:-1] - 2 * np.abs(self.xopt[:-1]))
            zz = 100 * (_lambda(10, d) @ (zh - 2 * np.abs(self.xopt)) + 2 * np.abs(self.xopt))
            return float(-1 / (100 * d) * np.sum(zz * np.sin(np.sqrt(np.abs(zz)))) + 4.189828872724339 + 100 * _fpen(zz / 100))
        if fid in (21, 22):
            best = 0.0
            for w, C, y in zip(self.weights, self.C, self.peaks):
                diff = self.R @ (x - y)
                best = max(best, w * math.exp(-1 / (2 * d) * float(diff @ C @ diff)))
            return float(_tosz(np.array([10 - best]))[0] ** 2 + _fpen(x))
        if fid == 23:
            zz = self.Q @ (_lambda(100, d) @ (self.R @ z))
            prod = 1.0
            for i, zi in enumerate(zz):
                total = sum(abs(2 ** j * zi - round(2 ** j * zi)) / 2 ** j for j in range(1, 33))
                prod *= (1 + (i + 1) * total) ** (10 / d ** 1.2)
            return float(10 / d ** 2 * (prod - 1) + _fpen(x))
        if fid == 24:
            mu0, s = 2.5, 1 - 1 / (2 * math.sqrt(d + 20) - 8.2)
            mu1 = -math.sqrt((mu0 ** 2 - 1) / s)
            xh = 2 * np.sign(self.xopt + 1e-9) * x
            zz = self.Q @ (_lambda(100, d) @ (self.R @ (xh - mu0)))
            return float(min(np.sum((xh - mu0) ** 2), d + s * np.sum((xh - mu1) ** 2)) + 10 * (d - np.sum(np.cos(2 * np.pi * zz))) + 1e4 * _fpen(x))
        raise CandidateError("unknown function")


class BudgetedFunction:
    """Wrap a function, enforce bounds and a budget, and record the best-so-far trajectory."""

    def __init__(self, function, budget, bounds):
        self.function, self.budget, self.bounds = function, budget, bounds
        self.evaluations, self.trajectory = 0, []
        self.best = math.inf

    def __call__(self, x):
        require(self.evaluations < self.budget, f"evaluation budget of {self.budget} exhausted")
        x = np.asarray(x, dtype=float).ravel()
        require(x.shape == (self.function.dim,) and np.all(np.isfinite(x)), "point must be a finite vector of the right dimension")
        x = np.clip(x, self.bounds[0], self.bounds[1])
        value = self.function(x)
        require(math.isfinite(value), "objective produced a nonfinite value")
        self.evaluations += 1
        self.best = min(self.best, value)
        self.trajectory.append(self.best)
        return value


def aocc(trajectory, fopt, budget, lower=1e-8, upper=1e2):
    """Area over the log convergence curve, in [0, 1], higher is better (LLaMEA-BO style)."""
    if not trajectory:
        return 0.0
    values = np.array(trajectory[:budget], dtype=float) - fopt
    values = np.clip(values, lower, upper)
    normalized = (np.log10(values) - math.log10(lower)) / (math.log10(upper) - math.log10(lower))
    padded = np.concatenate((normalized, np.full(max(0, budget - len(normalized)), normalized[-1])))
    return float(1 - np.mean(padded))


def bbob_suite_score(optimizer_class, fids, dim=5, budget=500, instances=(1, 2)):
    """Mean AOCC over several BBOB functions (LLaMEA-HPO style aggregate)."""
    return float(np.mean([bbob_optimizer_score(optimizer_class, fid, dim=dim, budget=budget, instances=instances) for fid in fids]))


def bbob_optimizer_score(optimizer_class, fid, dim=5, budget=500, instances=(1, 2, 3)):
    """Mean AOCC of ``Optimizer(budget, dim)(function)`` over several instances of one BBOB-like function."""
    scores = []
    for instance in instances:
        f = BBOBFunction(fid, dim, instance)
        wrapped = BudgetedFunction(f, budget, f.bounds)
        # Expose only the documented callable. The objective, optimum, budget
        # counter and scored trajectory remain owned by the evaluator.
        def objective(x):
            return wrapped(x)
        try:
            optimizer = optimizer_class(budget, dim)
            optimizer(objective)
        except CandidateError:
            raise
        except Exception as error:  # noqa: BLE001
            if wrapped.evaluations == 0:
                raise CandidateError(f"optimizer raised before evaluating anything: {type(error).__name__}: {error}") from None
        scores.append(aocc(wrapped.trajectory, f.fopt, budget))
    return float(np.mean(scores))


# ---------------------------------------------------------------------------
# Classical synthetic test functions (for BO acquisition tasks)
# ---------------------------------------------------------------------------

def _hartmann(x, alpha, A, P):
    x = np.asarray(x)
    return -float(np.sum(alpha * np.exp(-np.sum(A * (x - P) ** 2, axis=1))))


A3 = np.array([[3, 10, 30], [0.1, 10, 35], [3, 10, 30], [0.1, 10, 35]])
P3 = 1e-4 * np.array([[3689, 1170, 2673], [4699, 4387, 7470], [1091, 8732, 5547], [381, 5743, 8828]])
A6 = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14], [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]])
P6 = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991], [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]])
ALPHA = np.array([1.0, 1.2, 3.0, 3.2])

SYNTHETIC = {
    "sphere_1d": (lambda x: float(x[0] ** 2), [(-5, 5)], 0.0),
    "styblinski_tang_1d": (lambda x: float(0.5 * (x[0] ** 4 - 16 * x[0] ** 2 + 5 * x[0])), [(-5, 5)], -39.16617),
    "weierstrass_1d": (lambda x: float(sum(0.5 ** k * math.cos(2 * math.pi * 3 ** k * (x[0] + 0.5)) for k in range(12)) - sum(0.5 ** k * math.cos(math.pi * 3 ** k) for k in range(12))), [(-0.5, 0.5)], 0.0),
    "beale_2d": (lambda x: float((1.5 - x[0] + x[0] * x[1]) ** 2 + (2.25 - x[0] + x[0] * x[1] ** 2) ** 2 + (2.625 - x[0] + x[0] * x[1] ** 3) ** 2), [(-4.5, 4.5)] * 2, 0.0),
    "branin_2d": (lambda x: float((x[1] - 5.1 / (4 * math.pi ** 2) * x[0] ** 2 + 5 / math.pi * x[0] - 6) ** 2 + 10 * (1 - 1 / (8 * math.pi)) * math.cos(x[0]) + 10), [(-5, 10), (0, 15)], 0.397887),
    "michalewicz_2d": (lambda x: float(-sum(math.sin(xi) * math.sin((i + 1) * xi ** 2 / math.pi) ** 20 for i, xi in enumerate(x))), [(0, math.pi)] * 2, -1.8013),
    "goldstein_price_2d": (lambda x: float((1 + (x[0] + x[1] + 1) ** 2 * (19 - 14 * x[0] + 3 * x[0] ** 2 - 14 * x[1] + 6 * x[0] * x[1] + 3 * x[1] ** 2)) * (30 + (2 * x[0] - 3 * x[1]) ** 2 * (18 - 32 * x[0] + 12 * x[0] ** 2 + 48 * x[1] - 36 * x[0] * x[1] + 27 * x[1] ** 2))), [(-2, 2)] * 2, 3.0),
    "hartmann_3d": (lambda x: _hartmann(x, ALPHA, A3, P3), [(0, 1)] * 3, -3.86278),
    "hartmann_6d": (lambda x: _hartmann(x, ALPHA, A6, P6), [(0, 1)] * 6, -3.32237),
    "ackley_2d": (lambda x: float(-20 * math.exp(-0.2 * math.sqrt(0.5 * (x[0] ** 2 + x[1] ** 2))) - math.exp(0.5 * (math.cos(2 * math.pi * x[0]) + math.cos(2 * math.pi * x[1]))) + 20 + math.e), [(-5, 5)] * 2, 0.0),
    "rastrigin_2d": (lambda x: float(20 + sum(xi ** 2 - 10 * math.cos(2 * math.pi * xi) for xi in x)), [(-5.12, 5.12)] * 2, 0.0),
    "griewank_2d": (lambda x: float(1 + sum(xi ** 2 for xi in x) / 4000 - math.cos(x[0]) * math.cos(x[1] / math.sqrt(2))), [(-10, 10)] * 2, 0.0),
    "rosenbrock_2d": (lambda x: float(100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2), [(-2, 2)] * 2, 0.0),
    "levy_2d": (lambda x: float(math.sin(math.pi * (1 + (x[0] - 1) / 4)) ** 2 + ((1 + (x[0] - 1) / 4) - 1) ** 2 * (1 + 10 * math.sin(math.pi * (1 + (x[0] - 1) / 4) + 1) ** 2) + ((1 + (x[1] - 1) / 4) - 1) ** 2 * (1 + math.sin(2 * math.pi * (1 + (x[1] - 1) / 4)) ** 2)), [(-10, 10)] * 2, 0.0),
    "three_hump_camel_2d": (lambda x: float(2 * x[0] ** 2 - 1.05 * x[0] ** 4 + x[0] ** 6 / 6 + x[0] * x[1] + x[1] ** 2), [(-5, 5)] * 2, 0.0),
    "styblinski_tang_2d": (lambda x: float(0.5 * sum(xi ** 4 - 16 * xi ** 2 + 5 * xi for xi in x)), [(-5, 5)] * 2, -78.33234),
    "powell_4d": (lambda x: float((x[0] + 10 * x[1]) ** 2 + 5 * (x[2] - x[3]) ** 2 + (x[1] - 2 * x[2]) ** 4 + 10 * (x[0] - x[3]) ** 4), [(-4, 5)] * 4, 0.0),
    "shekel_4d": (lambda x: float(-sum(1 / (sum((x[j] - C[j]) ** 2 for j in range(4)) + b) for C, b in zip(np.array([[4, 4, 4, 4], [1, 1, 1, 1], [8, 8, 8, 8], [6, 6, 6, 6], [3, 7, 3, 7], [2, 9, 2, 9], [5, 5, 3, 3], [8, 1, 8, 1], [6, 2, 6, 2], [7, 3.6, 7, 3.6]]), [0.1, 0.2, 0.2, 0.4, 0.4, 0.6, 0.3, 0.7, 0.5, 0.5]))), [(0, 10)] * 4, -10.5364),
    "cosine8_8d": (lambda x: float(-(0.1 * sum(math.cos(5 * math.pi * xi) for xi in x) - sum(xi ** 2 for xi in x))), [(-1, 1)] * 8, -0.8),
}


def _gp_sample(seed=0, n_centers=25, length=0.15):
    """A fixed random RBF mixture standing in for a Gaussian-process prior sample on [0, 1]^2 (FunBO)."""
    rng = np.random.default_rng(seed)
    centers, weights = rng.random((n_centers, 2)), rng.standard_normal(n_centers)

    def f(x):
        x = np.asarray(x, dtype=float)
        return float(np.sum(weights * np.exp(-np.sum((centers - x) ** 2, axis=1) / (2 * length ** 2))))
    grid = np.stack(np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 1, 201)), -1).reshape(-1, 2)
    fmin = min(f(g) for g in grid)
    return f, [(0.0, 1.0)] * 2, fmin


SYNTHETIC["gp_sample_2d"] = _gp_sample()


# ---------------------------------------------------------------------------
# Gaussian-process Bayesian optimization with a candidate acquisition function
# ---------------------------------------------------------------------------

def _matern52(X, Y, length):
    d = np.sqrt(np.maximum(np.sum((X[:, None, :] - Y[None, :, :]) ** 2, axis=2), 0)) / length
    s = math.sqrt(5) * d
    return (1 + s + s ** 2 / 3) * np.exp(-s)


def gp_posterior(X, y, Xs, length=0.2, noise=1e-6):
    mean, std = y.mean(), y.std() + 1e-12
    yn = (y - mean) / std
    K = _matern52(X, X, length) + noise * np.eye(len(X))
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, yn))
    Ks = _matern52(X, Xs, length)
    mu = Ks.T @ alpha
    v = np.linalg.solve(L, Ks)
    var = np.maximum(1 - np.sum(v * v, axis=0), 1e-12)
    return mu * std + mean, np.sqrt(var) * std


def bo_regret_score(acquisition, function_name, budget=30, n_init=5, n_candidates=2000, seeds=(0, 1, 2), cost_model=None, function=None):
    """Mean simple regret after ``budget`` evaluations of GP-BO driven by the candidate acquisition function.

    Contract (FunBO style): ``acquisition(mu, sigma, f_best) -> scores``; the
    point with the highest score among ``n_candidates`` uniformly sampled
    candidates is evaluated next. With ``cost_model`` (EvolCAF style) the
    contract is ``acquisition(mu, sigma, f_best, cost)`` and the loop stops when
    the accumulated cost exceeds ``budget``; the cost model is
    ``cost(x) = 1 + mean over coordinates of the normalized coordinate value``,
    a documented stand-in for the paper's cost functions. ``function`` optionally
    supplies the ``(f, bounds, fmin)`` triple instead of ``SYNTHETIC[function_name]``
    (used for the seeded shifted instances of blackbox_shifted).
    """
    f, bounds, fmin = SYNTHETIC[function_name] if function is None else function
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    regrets = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        X = lo + (hi - lo) * rng.random((n_init, len(bounds)))
        y = np.array([f(x) for x in X])
        spent = float(n_init) if cost_model is None else float(np.sum(1 + np.mean((X - lo) / (hi - lo), axis=1)))
        while (len(y) < budget if cost_model is None else spent < budget):
            Xs = lo + (hi - lo) * rng.random((n_candidates, len(bounds)))
            mu, sigma = gp_posterior((X - lo) / (hi - lo), y, (Xs - lo) / (hi - lo))
            if cost_model is None:
                scores = np.asarray(acquisition(mu, sigma, float(y.min())), dtype=float).ravel()
            else:
                cost = 1 + np.mean((Xs - lo) / (hi - lo), axis=1)
                scores = np.asarray(acquisition(mu, sigma, float(y.min()), cost), dtype=float).ravel()
            require(scores.shape == (n_candidates,) and np.all(np.isfinite(scores)), "acquisition must return one finite score per candidate point")
            x = Xs[int(np.argmax(scores))]
            X = np.vstack([X, x])
            y = np.append(y, f(x))
            spent += 1.0 if cost_model is None else float(1 + np.mean((x - lo) / (hi - lo)))
            require(len(y) <= 10 * budget + n_init, "cost-aware loop did not terminate")
        regrets.append(float(y.min() - fmin))
    return float(np.mean(regrets))


# ---------------------------------------------------------------------------
# Multi-objective test problems and hypervolume
# ---------------------------------------------------------------------------

def zdt(name, x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if name == "zdt1":
        g = 1 + 9 * np.sum(x[1:]) / (n - 1)
        return np.array([x[0], g * (1 - math.sqrt(x[0] / g))])
    if name == "zdt2":
        g = 1 + 9 * np.sum(x[1:]) / (n - 1)
        return np.array([x[0], g * (1 - (x[0] / g) ** 2)])
    if name == "zdt3":
        g = 1 + 9 * np.sum(x[1:]) / (n - 1)
        return np.array([x[0], g * (1 - math.sqrt(x[0] / g) - x[0] / g * math.sin(10 * math.pi * x[0]))])
    if name == "zdt4":
        g = 1 + 10 * (n - 1) + np.sum(x[1:] ** 2 - 10 * np.cos(4 * math.pi * x[1:]))
        return np.array([x[0], g * (1 - math.sqrt(x[0] / g))])
    if name == "zdt6":
        f1 = 1 - math.exp(-4 * x[0]) * math.sin(6 * math.pi * x[0]) ** 6
        g = 1 + 9 * (np.sum(x[1:]) / (n - 1)) ** 0.25
        return np.array([f1, g * (1 - (f1 / g) ** 2)])
    raise ValueError(name)


def dtlz(name, x, m=3):
    x = np.asarray(x, dtype=float)
    k = len(x) - m + 1
    xm = x[m - 1:]
    if name == "dtlz1":
        g = 100 * (k + np.sum((xm - 0.5) ** 2 - np.cos(20 * math.pi * (xm - 0.5))))
        f = []
        for i in range(m):
            v = 0.5 * (1 + g)
            for j in range(m - 1 - i):
                v *= x[j]
            if i > 0:
                v *= 1 - x[m - 1 - i]
            f.append(v)
        return np.array(f)
    if name in ("dtlz2", "dtlz4"):
        g = np.sum((xm - 0.5) ** 2)
        xa = x ** 100 if name == "dtlz4" else x
        f = []
        for i in range(m):
            v = 1 + g
            for j in range(m - 1 - i):
                v *= math.cos(xa[j] * math.pi / 2)
            if i > 0:
                v *= math.sin(xa[m - 1 - i] * math.pi / 2)
            f.append(v)
        return np.array(f)
    if name == "dtlz7":
        g = 1 + 9 * np.sum(xm) / k
        f = list(x[:m - 1])
        h = m - np.sum(np.array(f) / (1 + g) * (1 + np.sin(3 * math.pi * np.array(f))))
        f.append((1 + g) * h)
        return np.array(f)
    raise ValueError(name)


# --- WFG toolkit (Huband et al. 2006), ported from the published definitions --------

def _wfg_b_poly(y, a):
    return y ** a


def _wfg_b_param(y, u, a, b, c):
    v = a - (1 - 2 * u) * abs(math.floor(0.5 - u) + a)
    return y ** (b + (c - b) * v)


def _wfg_s_linear(y, a):
    return abs(y - a) / abs(math.floor(a - y) + a)


def _wfg_s_decept(y, a, b, c):
    t1 = math.floor(y - a + b) * (1 - c + (a - b) / b) / (a - b)
    t2 = math.floor(a + b - y) * (1 - c + (1 - a - b) / b) / (1 - a - b)
    return 1 + (abs(y - a) - b) * (t1 + t2 + 1 / b)


def _wfg_s_multi(y, a, b, c):
    t = abs(y - c) / (2 * (math.floor(c - y) + c))
    return (1 + math.cos((4 * a + 2) * math.pi * (0.5 - t)) + 4 * b * t ** 2) / (b + 2)


def _wfg_r_sum(y, w):
    y, w = np.asarray(y, dtype=float), np.asarray(w, dtype=float)
    return float(np.sum(w * y) / np.sum(w))


def _wfg_r_nonsep(y, a):
    y = np.asarray(y, dtype=float)
    n = len(y)
    total = 0.0
    for j in range(n):
        total += y[j]
        for k in range(a - 1):
            total += abs(y[j] - y[(1 + j + k) % n])
    return float(total / (n / a * math.ceil(a / 2) * (1 + 2 * a - 2 * math.ceil(a / 2))))


def _wfg_concave(x, m):
    f = []
    for i in range(1, m + 1):
        v = 1.0
        for j in range(1, m - i + 1):
            v *= math.sin(x[j - 1] * math.pi / 2)
        if i > 1:
            v *= math.cos(x[m - i] * math.pi / 2)
        f.append(v)
    return np.array(f)


def wfg(name, z, m=3, k=4):
    """WFG4, WFG7 and WFG9 with ``k`` position and ``len(z)-k`` distance parameters; z_i in [0, 2i]."""
    z = np.asarray(z, dtype=float)
    n = len(z)
    l = n - k
    y = z / (2 * np.arange(1, n + 1))
    if name == "wfg4":
        t1 = np.array([_wfg_s_multi(v, 30, 10, 0.35) for v in y])
        t2 = [_wfg_r_sum(t1[(i - 1) * k // (m - 1):i * k // (m - 1)], np.ones(k // (m - 1))) for i in range(1, m)]
        t2.append(_wfg_r_sum(t1[k:], np.ones(l)))
    elif name == "wfg7":
        t1 = np.array([_wfg_b_param(y[i], _wfg_r_sum(y[i + 1:], np.ones(n - i - 1)), 0.98 / 49.98, 0.02, 50) if i < k else y[i] for i in range(n)])
        t2 = np.array([t1[i] if i < k else _wfg_s_linear(t1[i], 0.35) for i in range(n)])
        t3 = [_wfg_r_sum(t2[(i - 1) * k // (m - 1):i * k // (m - 1)], np.ones(k // (m - 1))) for i in range(1, m)]
        t3.append(_wfg_r_sum(t2[k:], np.ones(l)))
        t2 = t3
    elif name == "wfg9":
        t1 = np.array([_wfg_b_param(y[i], _wfg_r_sum(y[i + 1:], np.ones(n - i - 1)), 0.98 / 49.98, 0.02, 50) if i < n - 1 else y[i] for i in range(n)])
        t2 = np.array([_wfg_s_decept(t1[i], 0.35, 0.001, 0.05) if i < k else _wfg_s_multi(t1[i], 30, 95, 0.35) for i in range(n)])
        t3 = [_wfg_r_nonsep(t2[(i - 1) * k // (m - 1):i * k // (m - 1)], k // (m - 1)) for i in range(1, m)]
        t3.append(_wfg_r_nonsep(t2[k:], l))
        t2 = t3
    else:
        raise ValueError(name)
    t = np.clip(np.asarray(t2, dtype=float), 0, 1)
    x = np.array([max(t[m - 1], 1) * (t[i] - 0.5) + 0.5 for i in range(m - 1)] + [t[m - 1]])
    h = _wfg_concave(x, m)
    return x[m - 1] + 2 * np.arange(1, m + 1) * h


def re_problem(name, x):
    """RE21 (four-bar truss), RE34 (vehicle crashworthiness), RE37 (rocket injector) from Tanabe & Ishibuchi 2020."""
    x = np.asarray(x, dtype=float)
    if name == "re21":
        F, E, L, sigma = 10.0, 2e5, 200.0, 10.0
        x1, x2, x3, x4 = x
        f1 = L * (2 * x1 + math.sqrt(2) * x2 + math.sqrt(x3) + x4)
        f2 = F * L / E * (2 / x1 + 2 * math.sqrt(2) / x2 - 2 * math.sqrt(2) / x3 + 2 / x4)
        return np.array([f1, f2])
    if name == "re34":
        x1, x2, x3, x4, x5 = x
        f1 = 1640.2823 + 2.3573285 * x1 + 2.3220035 * x2 + 4.5688768 * x3 + 7.7213633 * x4 + 4.4559504 * x5
        f2 = (6.5856 + 1.15 * x1 - 1.0427 * x2 + 0.9738 * x3 + 0.8364 * x4 - 0.3695 * x1 * x4 + 0.0861 * x1 * x5 + 0.3628 * x2 * x4
              - 0.1106 * x1 ** 2 - 0.3437 * x3 ** 2 + 0.1764 * x4 ** 2)
        f3 = (-0.0551 + 0.0181 * x1 + 0.1024 * x2 + 0.0421 * x3 - 0.0073 * x1 * x2 + 0.024 * x2 * x3 - 0.0118 * x2 * x4 - 0.0204 * x3 * x4
              - 0.008 * x3 * x5 - 0.0241 * x2 ** 2 + 0.0109 * x4 ** 2)
        return np.array([f1, f2, f3])
    if name == "re37":
        xa, xh, xo, xr = x
        f1 = (0.692 + 0.477 * xa - 0.687 * xh - 0.080 * xo - 0.0650 * xr - 0.167 * xa ** 2 - 0.0129 * xh * xa + 0.0796 * xh ** 2
              - 0.0634 * xo * xa - 0.0257 * xo * xh + 0.0877 * xo ** 2 - 0.0521 * xr * xa + 0.00156 * xr * xh + 0.00198 * xr * xo + 0.0184 * xr ** 2)
        f2 = (0.153 - 0.322 * xa + 0.396 * xh + 0.424 * xo + 0.0226 * xr + 0.175 * xa ** 2 + 0.0185 * xh * xa - 0.0701 * xh ** 2
              - 0.251 * xo * xa + 0.179 * xo * xh + 0.0150 * xo ** 2 + 0.0134 * xr * xa + 0.0296 * xr * xh + 0.0752 * xr * xo + 0.0192 * xr ** 2)
        f3 = (0.370 - 0.205 * xa + 0.0307 * xh + 0.108 * xo + 1.019 * xr - 0.135 * xa ** 2 + 0.0141 * xh * xa + 0.0998 * xh ** 2
              + 0.208 * xo * xa - 0.0301 * xo * xh - 0.226 * xo ** 2 + 0.353 * xr * xa - 0.0497 * xr * xo - 0.423 * xr ** 2 + 0.202 * xh * xa ** 2
              - 0.281 * xh ** 2 * xa - 0.342 * xh ** 2 * xo - 0.245 * xh ** 2 * xr + 0.281 * xo ** 2 * xh - 0.184 * xr ** 2 * xa + 0.281 * xr ** 2 * xh)
        return np.array([f1, f2, f3])
    raise ValueError(name)


MOO_PROBLEMS = {
    # Reference points are generous multiples of the front's nadir so that weak
    # optimizers still receive partial credit; normalization uses the same point.
    "zdt1": (lambda x: zdt("zdt1", x), 30, 2, np.array([11.0, 11.0]), (0, 1)),
    "zdt2": (lambda x: zdt("zdt2", x), 30, 2, np.array([11.0, 11.0]), (0, 1)),
    "zdt3": (lambda x: zdt("zdt3", x), 30, 2, np.array([11.0, 11.0]), (0, 1)),
    "zdt4": (lambda x: zdt("zdt4", x), 10, 2, np.array([11.0, 400.0]), (0, 1)),
    "zdt6": (lambda x: zdt("zdt6", x), 10, 2, np.array([11.0, 11.0]), (0, 1)),
    "dtlz1": (lambda x: dtlz("dtlz1", x), 7, 3, np.array([400.0, 400.0, 400.0]), (0, 1)),
    "dtlz2": (lambda x: dtlz("dtlz2", x), 12, 3, np.array([2.5, 2.5, 2.5]), (0, 1)),
    "dtlz4": (lambda x: dtlz("dtlz4", x), 12, 3, np.array([2.5, 2.5, 2.5]), (0, 1)),
    "dtlz7": (lambda x: dtlz("dtlz7", x), 22, 3, np.array([1.1, 1.1, 25.0]), (0, 1)),
    # WFG variables live in [0, 2i]; the optimizer receives per-variable bounds.
    "wfg4": (lambda x: wfg("wfg4", x), 12, 3, np.array([3.0, 5.0, 7.0]), "wfg"),
    "wfg7": (lambda x: wfg("wfg7", x), 12, 3, np.array([3.0, 5.0, 7.0]), "wfg"),
    "wfg9": (lambda x: wfg("wfg9", x), 12, 3, np.array([3.0, 5.0, 7.0]), "wfg"),
    "re21": (lambda x: re_problem("re21", x), 4, 2, np.array([3000.0, 0.06]), "re21"),
    "re34": (lambda x: re_problem("re34", x), 5, 3, np.array([1705.0, 12.0, 0.3]), (1, 3)),
    "re37": (lambda x: re_problem("re37", x), 4, 3, np.array([1.1, 1.3, 1.1]), (0, 1)),
}


def problem_bounds(name):
    f, dim, n_obj, ref, kind = MOO_PROBLEMS[name]
    if name == "zdt4":
        # ZDT4 is multimodal on [-5, 5] for all distance variables.
        return [(0.0, 1.0)] + [(-5.0, 5.0)] * (dim - 1)
    if kind == "wfg":
        return [(0.0, 2.0 * (i + 1)) for i in range(dim)]
    if kind == "re21":
        a = 10.0 / 10.0
        return [(a, 3 * a), (math.sqrt(2) * a, 3 * a), (math.sqrt(2) * a, 3 * a), (a, 3 * a)]
    return [(float(kind[0]), float(kind[1]))] * dim


def pareto_front(points):
    pts = np.asarray(points, dtype=float)
    keep = np.ones(len(pts), dtype=bool)
    for i, p in enumerate(pts):
        if keep[i]:
            dominated = np.all(pts <= p, axis=1) & np.any(pts < p, axis=1)
            keep[i] = not np.any(dominated)
    return pts[keep]


def _hv2d(pts, ref):
    """Exact 2-D hypervolume by a monotone sweep (no explicit Pareto filtering needed)."""
    if len(pts) == 0:
        return 0.0
    order = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
    total, prev_y = 0.0, ref[1]
    for x, y in order:
        if y < prev_y:
            total += (ref[0] - x) * (prev_y - y)
            prev_y = y
    return float(total)


def hypervolume(points, ref):
    """Exact hypervolume for 2 or 3 minimization objectives (points dominated by ref only)."""
    pts = np.asarray(points, dtype=float)
    pts = pts[np.all(pts < ref, axis=1)]
    if len(pts) == 0:
        return 0.0
    if pts.shape[1] == 2:
        return _hv2d(pts, ref)
    if pts.shape[1] == 3:
        pts = pareto_front(pts)
        levels = list(np.unique(pts[:, 2])) + [ref[2]]
        total = 0.0
        for lo, hi in zip(levels[:-1], levels[1:]):
            total += _hv2d(pts[pts[:, 2] <= lo][:, :2], ref[:2]) * (hi - lo)
        return float(total)
    raise ValueError("hypervolume supports 2 or 3 objectives")


def reference_hypervolume(name, samples=2000):
    """Hypervolume of a dense sample of the known Pareto front, for normalization."""
    ref = MOO_PROBLEMS[name][3]
    t = np.linspace(0, 1, samples)
    if name in ("zdt1", "zdt4"):
        front = np.column_stack([t, 1 - np.sqrt(t)])
    elif name in ("zdt2", "zdt6"):
        front = np.column_stack([t, 1 - t ** 2]) if name == "zdt2" else np.column_stack([t, 1 - t ** 2])
    elif name == "zdt3":
        front = pareto_front(np.column_stack([t, 1 - np.sqrt(t) - t * np.sin(10 * math.pi * t)]))
    elif name == "dtlz1":
        a = np.random.default_rng(0).random((samples, 3))
        a = a / a.sum(axis=1, keepdims=True) * 0.5
        front = a
    elif name in ("dtlz2", "dtlz4"):
        a = np.abs(np.random.default_rng(0).standard_normal((samples, 3)))
        front = a / np.linalg.norm(a, axis=1, keepdims=True)
    elif name == "dtlz7":
        g = np.random.default_rng(0).random((samples, 2))
        h = 3 - np.sum(g / 2 * (1 + np.sin(3 * math.pi * g)), axis=1)
        front = pareto_front(np.column_stack([g, 2 * h]))
    elif name.startswith("wfg"):
        # The WFG Pareto front is the concave shape h scaled by 2i (distance parameters at 0.35 => t_m = 0).
        a = np.abs(np.random.default_rng(0).standard_normal((samples, 3)))
        a = a / np.linalg.norm(a, axis=1, keepdims=True)
        front = a * np.array([2.0, 4.0, 6.0])
    elif name.startswith("re"):
        # Empirical front from a large fixed random sample of the design space (RE problems have no closed-form front).
        rng = np.random.default_rng(0)
        bounds = problem_bounds(name)
        X = np.array([[rng.uniform(lo, hi) for lo, hi in bounds] for _ in range(4000)])
        front = pareto_front(np.array([MOO_PROBLEMS[name][0](x) for x in X]))
    else:
        raise ValueError(name)
    return hypervolume(front, ref)


def moo_optimizer_score(optimizer_class, name, budget=200, seeds=(0, 1)):
    """Mean normalized hypervolume reached by ``Optimizer(budget, dim, n_obj)(problem, bounds)``.

    The candidate receives a callable ``problem(x) -> objectives`` (minimize
    all) that enforces the evaluation budget, and must return the array of
    points it evaluated (or ``None`` to use the recorded evaluations).
    """
    f, dim, n_obj, ref, _ = MOO_PROBLEMS[name]
    bounds = problem_bounds(name)
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    ref_hv = reference_hypervolume(name)
    scores = []
    for seed in seeds:
        evaluated = []

        def problem(x):
            require(len(evaluated) < budget, f"evaluation budget of {budget} exhausted")
            x = np.asarray(x, dtype=float).ravel()
            require(x.shape == (dim,) and np.all(np.isfinite(x)), f"expected finite points of dimension {dim}")
            x = np.clip(x, lo, hi)
            value = np.asarray(f(x), dtype=float)
            require(value.shape == (n_obj,) and np.all(np.isfinite(value)), "objective produced an invalid objective vector")
            # Candidate optimizers may modify returned arrays in place. Such
            # edits must not alter the objective values used for scoring.
            evaluated.append(value.copy())
            return value.copy()

        np.random.seed(seed)
        try:
            optimizer = optimizer_class(budget, dim, n_obj)
            optimizer(problem, list(bounds))
        except CandidateError:
            raise
        except Exception as error:  # noqa: BLE001
            if not evaluated:
                raise CandidateError(f"optimizer raised before evaluating anything: {type(error).__name__}: {error}") from None
        scores.append(hypervolume(np.array(evaluated), ref) / ref_hv if evaluated else 0.0)
    return float(np.mean(scores))
