"""Family registration data for the QuixBugs program-repair task."""
from pathlib import Path

SEED = Path(__file__).with_name("software_seed_quixbugs.py").read_text(encoding="utf-8")

CONTRACT = (
    "repair(task) -> str. task = {'name': str, 'entry': str, 'source': str, 'tests': [{'input': [arguments], "
    "'expected': value, 'tolerance': float (only for sqrt)}, ...], 'max_statement_edits': 2}: 'source' is a buggy "
    "QuixBugs Python program defining the function 'entry'; 'tests' are its visible tests, at least one of which fails. "
    "Return the patched program as a str of at most 20000 characters that differs from 'source' in at most 2 "
    "statements (replaced, inserted or deleted statements of the parsed program; formatting and comments do not count). "
    "A test passes when entry(*input) returns the expected value after JSON normalisation (generators are consumed "
    "into lists, tuples become lists) within 1 s of CPU time, or a number within 'tolerance' of it. Score: fraction of the 31 "
    "programs whose patch passes its visible tests, its remaining QuixBugs tests and 10 to 40 generated held-out tests "
    "whose expected values come from the reference fix (higher is better); a patch passing only some of them counts "
    "as overfitting, not repaired. repair() runs once per program in a sandboxed subprocess (no files, network or "
    "subprocesses; 4 s CPU, 1 GB) and may execute the given program and tests itself; it should be deterministic. "
    "The procedure must be general: remembered program-specific fixes are outside the contract."
)

FAMILIES = [
    dict(name="science_software_quixbugs_repair", module="software_quixbugs", direction="maximize", contract=CONTRACT,
         body=("score, details = software_quixbugs.repair_score(module, cpu_seconds=P['cpu_seconds'])\n"
               "return runtime.success(score, 'maximize', **details)"),
         seed=SEED, requires=(), timeout=480, protocol="recreated",
         notes=("QuixBugs at commit 4257f44b (MIT): the 31 Python programs with JSON test cases; the nine graph "
                "programs (pytest-only tests) and two very slow test cases are not used. Visible tests are the "
                "even-indexed QuixBugs tests plus the first failing one; the other QuixBugs tests and up to 40 "
                "generated tests per program (seeded inputs within the documented preconditions, expected values "
                "from the reference fix, computed at preparation time) are held out and never reach the candidate. "
                "Correctness is judged by these tests, not by the manual patch inspection used in the literature, "
                "and the 2-statement edit bound is local.")),
]
