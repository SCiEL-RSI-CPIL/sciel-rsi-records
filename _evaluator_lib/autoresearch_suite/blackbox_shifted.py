"""Seeded shifted instances of the synthetic test functions for the cost-aware BO tasks (EvolCAF family).

The textbook functions of ``blackbox.SYNTHETIC`` put the global minimiser at or near the centre of
the box for several of them (Ackley, Rastrigin, Griewank, three-hump camel, Powell, cosine8; the
Hartmann-3 minimiser lies on the hyperplane through the centre). The cost-aware acquisition sees
``cost(x) = 1 + mean normalized coordinate``, i.e. the position along the box diagonal, so an
acquisition that prefers cost 1.5 restricts the search to the hyperplane through the centre and
wins on those functions without modelling anything.

Every function is therefore evaluated on ``INSTANCES`` fixed, seeded shifted instances
``f_k(x) = f(x - s_k)``: the shift moves a known global minimiser ``x*`` to a point drawn uniformly
from the inner 80 % of each coordinate range of the original box, so the box, the evaluation
budget and the cost model are unchanged, and the textbook minimum value is attained at the shifted
minimiser and stays the minimum over the box (checked numerically for every instance, see
validation/integrity_fixes-checks.json; the shifted functions are evaluated outside their textbook
box where the shift requires it). Instance ``k`` runs the BO loop with seed ``k``; the score is
the mean simple regret over instances (and over functions for multi-function tasks).
"""
from __future__ import annotations

import zlib

import numpy as np

from . import blackbox
from .runtime import require

INSTANCES = 5
MARGIN = 0.1
# One global minimiser per function (textbook values; Shekel's lies within 1e-3 of (4, 4, 4, 4)).
MINIMIZERS = {
    "ackley_2d": (0.0, 0.0),
    "rastrigin_2d": (0.0, 0.0),
    "griewank_2d": (0.0, 0.0),
    "rosenbrock_2d": (1.0, 1.0),
    "levy_2d": (1.0, 1.0),
    "three_hump_camel_2d": (0.0, 0.0),
    "styblinski_tang_2d": (-2.903534027771178, -2.903534027771178),
    "hartmann_3d": (0.114614, 0.555649, 0.852547),
    "powell_4d": (0.0, 0.0, 0.0, 0.0),
    "shekel_4d": (4.00074671, 4.00059326, 3.99966290, 3.99950981),
    "hartmann_6d": (0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573),
    "cosine8_8d": (0.0,) * 8,
}


def shifted(name, index):
    """Instance ``index`` of function ``name``: (f_shifted, bounds, fmin, shifted minimiser)."""
    require(name in MINIMIZERS, f"no shifted instances defined for {name}")
    f, bounds, fmin = blackbox.SYNTHETIC[name]
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    rng = np.random.default_rng([zlib.crc32(name.encode("utf-8")), int(index)])
    target = lo + (hi - lo) * rng.uniform(MARGIN, 1.0 - MARGIN, size=len(bounds))
    shift = target - np.asarray(MINIMIZERS[name], dtype=float)

    def g(x):
        return f(np.asarray(x, dtype=float) - shift)
    return g, bounds, fmin, target


def cost_aware_score(acquisition, names, budget=30, instances=INSTANCES):
    """Mean simple regret of the cost-aware BO loop over the shifted instances of each named function."""
    per_function, per_instance = {}, {}
    for name in names:
        regrets = []
        for index in range(instances):
            g, bounds, fmin, _ = shifted(name, index)
            regrets.append(blackbox.bo_regret_score(acquisition, name, budget=budget, seeds=(index,), cost_model=True,
                                                    function=(g, bounds, fmin)))
        per_function[name] = float(np.mean(regrets))
        per_instance[name] = [float(r) for r in regrets]
    value = float(np.mean(list(per_function.values())))
    return value, {"per_function": per_function, "per_instance": per_instance, "instances": instances,
                   "instance_protocol": "seeded shifted optima (inner 80% of the box), one BO seed per instance"}
