"""Family registration data for loop-invariant inference on the Code2Inv benchmark."""
from pathlib import Path

SEED = Path(__file__).with_name("software_seed_invariants.py").read_text(encoding="utf-8")

CONTRACT = (
    "synthesize(problem, oracle) -> str. problem = {'name': str, 'c_source': str (declarations, pre-condition "
    "assignments, one while loop and a post-condition assert), 'variables': [names of the integer program variables], "
    "'definitions': str (the Code2Inv SMT-LIB definitions of pre-f, trans-f and post-f over the variables, their "
    "primed next-state copies and SSA auxiliaries), 'max_queries': 50}. Return a loop invariant as one SMT-LIB Boolean "
    "term over the variables using integer literals (write negative numbers as (- n)), true, false and the operators "
    "and, or, not, =>, ite, =, <, <=, >, >=, +, -, * (at most one non-constant factor), div and mod (positive literal "
    "divisor), i.e. linear integer arithmetic. It is correct when Z3 proves initiation (pre-f implies it), consecution "
    "(it and trans-f imply it for the primed variables) and safety (it implies post-f), each within a fixed resource "
    "limit. oracle(invariant) performs the same check and returns {'valid': bool, 'failed': 'initiation', "
    "'consecution', 'safety', 'syntax' or a budget message, 'state': a counterexample assignment of the variables or "
    "None, 'next': the successor assignment for consecution failures or None, 'queries_left': int, 'error': parse "
    "error if any}; each problem allows 50 queries and all queries share a fixed Z3 resource budget. Score: fraction "
    "of the 124 valid programs whose returned invariant is correct, maximised; a returned str that does not parse counts "
    "as not proven, a non-str answer makes the evaluation invalid. synthesize() is called once per "
    "program, all programs in one sandboxed subprocess (no files, network or subprocesses, so Z3 is not available "
    "there; 180 s CPU in total, 2 GB); it should be deterministic (seed any randomness, do not read clocks)."
)

FAMILIES = [
    dict(name="science_software_loop_invariants", module="software_invariants", direction="maximize", contract=CONTRACT,
         body=("score, details = software_invariants.invariant_score(module, cpu_seconds=P['cpu_seconds'], budget=P['max_queries'])\n"
               "return runtime.success(score, 'maximize', **details)"),
         seed=SEED, requires=("py:z3",), timeout=600, protocol="recreated_verified",
         notes=("Programs and verification conditions are those of the Code2Inv repository (PL-ML/code2inv at commit "
                "336a7063; no licence stated, fetched and never redistributed). Bounded model checking (up to 8 loop "
                "steps, Z3) finds a post-condition violation in exactly 9 of the 133 programs (26, 27, 31, 32, 61, 62, "
                "72, 75, 106), matching the 9 invalid programs reported by Ryan et al. (ICLR 2020); the remaining 124 are "
                "scored, hence recreated_verified. Candidate terms are parsed with a whitelist and restricted to linear "
                "arithmetic; the published tools had one hour per problem and unbounded solver calls, while here the "
                "candidate gets 50 verification queries per problem and a shared CPU budget.")),
]
