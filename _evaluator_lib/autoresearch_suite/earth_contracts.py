"""Shared contract wording of the earth research families (no heavy imports: loaded at registration time)."""

NOTES = ("Scores are recomputed from pinned public data prepared by scripts/prepare_earth.py; held-out data never enter the "
         "candidate's sandboxed process. The held-out observations are public, so a fixed candidate should be checked on later "
         "data before any scientific claim.")


def sandbox(cpu_seconds):
    """Contract sentence describing where and under which limits candidate code runs."""
    return (f"The candidate runs in a separate sandboxed process (numpy, scipy, scikit-learn and pandas importable; no file, "
            f"network or subprocess access; one thread) with {cpu_seconds} s of CPU time for fitting and all predictions together; "
            "seed any randomness so that results are deterministic")


def body(module, call, direction, valid=True):
    """Evaluator body: score the candidate with ``module.call`` and wrap the result."""
    flag = "" if valid else ", valid=None"
    return f"value, details = {module}.{call}\nreturn runtime.success(value, '{direction}'{flag}, **details)"
