"""Family registration data for the constrained covering-array (CIT) tasks."""
from pathlib import Path

SEED = Path(__file__).with_name("software_seed_cit.py").read_text(encoding="utf-8")

CONTRACT = (
    "generate(model) -> list of rows. model = {'name': str, 'strength': t, 'values': [v_0, ..., v_{k-1}], "
    "'forbidden': [[[p, level], ...], ...]}: parameter p takes a level in 0..v_p-1 and each forbidden entry lists "
    "parameter-level pairs that must not all occur in one row. Return a list of rows, each a list of k Python ints. "
    "Every row must avoid all forbidden combinations, and the rows together must contain every combination of levels "
    "of t distinct parameters that occurs in at least one valid configuration (the evaluator decides feasibility "
    "exactly). Score: number of rows, minimised; an array that misses a feasible combination or contains a forbidden "
    "one is invalid. generate() runs in a sandboxed subprocess (no files, network or subprocesses; CPU limit "
    "60 s for pairwise and 120 s for 3-way tasks, 2 GB); it should be deterministic (seed any randomness, do not read clocks)."
)

FAMILIES = [
    dict(name="science_software_cit", module="software_cit", direction="minimize", contract=CONTRACT,
         body=("score, details = software_cit.cit_score(module, P['instance'], cpu_seconds=P['cpu_seconds'], "
               "reference=P.get('reference'), lower_bound=P.get('lower_bound'))\n"
               "return runtime.success(score, 'minimize', **details)"),
         seed=SEED, requires=("py:numpy",), timeout=300, protocol="recreated_verified",
         notes=("Models and constraints are the CASA-format files of the ICSE 2015 CIT benchmark archive (Zenodo 581657); "
                "their 1-based level numbers are converted to 0-based. Feasible t-way combinations are decided exactly at "
                "preparation time (backtracking search); an independent Z3 recomputation agreed on every required combination of "
                "all five models (validation/software-checks.json), hence recreated_verified. The candidate gets a fixed "
                "CPU budget in a Python sandbox, unlike the published C++ solvers (1000 s to 5 h per run), so sizes are "
                "comparable with the published values but run times are not.")),
]
