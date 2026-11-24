"""Candidate-facing helpers of the l2o tasks: objective, constraint violation and SLSQP-style constraints.

This module is self-contained (NumPy only). ``l2o`` re-exports it, and the sandboxed child process
that runs a candidate's ``solve`` executes this file's source as ``autoresearch_suite.l2o``, so
``from autoresearch_suite import l2o`` gives candidates exactly these names and nothing of the
evaluator (no instance references, no scoring code).
"""
import numpy as np

FEAS_TOL = 1e-4


def objective(problem, x):
    x = np.asarray(x, dtype=float)
    if problem["form"] in ("lp", "milp"):
        return float(problem["c"] @ x)
    value = 0.5 * x @ problem["Q"] @ x + problem["p"] @ x
    value += problem["sin_weight"] * float(np.sum(np.sin(x)))
    value += problem["l1_weight"] * float(np.sum(np.abs(x)))
    return float(value)


def violation(problem, x):
    """Maximum constraint violation (absolute, in the instance's own units)."""
    x = np.asarray(x, dtype=float)
    worst = max(float(np.max(problem["lb"] - x, initial=0.0)), float(np.max(x - problem["ub"], initial=0.0)))
    if problem["form"] in ("lp", "milp"):
        if len(problem["b_ub"]):
            worst = max(worst, float(np.max(problem["A_ub"] @ x - problem["b_ub"], initial=0.0)))
        if len(problem["b_eq"]):
            worst = max(worst, float(np.max(np.abs(problem["A_eq"] @ x - problem["b_eq"]), initial=0.0)))
        if problem["form"] == "milp":
            worst = max(worst, float(np.max(np.abs(x - np.round(x)), initial=0.0)))
        return worst
    if len(problem["b"]):
        worst = max(worst, float(np.max(np.abs(problem["A"] @ x - problem["b"]), initial=0.0)))
    if len(problem["h"]):
        worst = max(worst, float(np.max(problem["G"] @ x - problem["h"], initial=0.0)))
    if problem["form"] == "qcqp":
        for h_i, g_i, r_i in zip(problem["H"], problem["g"], problem["r"]):
            worst = max(worst, float(0.5 * x @ h_i @ x + g_i @ x - r_i))
    if problem["form"] == "socp":
        for A_i, b_i, c_i, d_i in problem["cones"]:
            worst = max(worst, float(np.linalg.norm(A_i @ x + b_i) - c_i @ x - d_i))
    return worst


def scipy_constraints(problem):
    """Constraint dictionaries for scipy.optimize.minimize (SLSQP style) plus bounds.

    Kept for trusted callers; scipy itself is refused inside candidate processes.
    """
    cons = []
    if problem["form"] in ("lp", "milp"):
        if len(problem["b_ub"]):
            cons.append({"type": "ineq", "fun": lambda x: problem["b_ub"] - problem["A_ub"] @ x})
        if len(problem["b_eq"]):
            cons.append({"type": "eq", "fun": lambda x: problem["A_eq"] @ x - problem["b_eq"]})
    else:
        if len(problem["b"]):
            cons.append({"type": "eq", "fun": lambda x: problem["A"] @ x - problem["b"]})
        if len(problem["h"]):
            cons.append({"type": "ineq", "fun": lambda x: problem["h"] - problem["G"] @ x})
        if problem["form"] == "qcqp":
            for h_i, g_i, r_i in zip(problem["H"], problem["g"], problem["r"]):
                cons.append({"type": "ineq", "fun": (lambda x, h_i=h_i, g_i=g_i, r_i=r_i: r_i - 0.5 * x @ h_i @ x - g_i @ x)})
        if problem["form"] == "socp":
            for A_i, b_i, c_i, d_i in problem["cones"]:
                cons.append({"type": "ineq", "fun": (lambda x, A_i=A_i, b_i=b_i, c_i=c_i, d_i=d_i: c_i @ x + d_i - np.linalg.norm(A_i @ x + b_i))})
    return cons, list(zip(problem["lb"], problem["ub"]))
