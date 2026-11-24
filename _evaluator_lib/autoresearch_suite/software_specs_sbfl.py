"""Family registration data for spectrum-based fault localisation on seeded faults."""
from pathlib import Path

SEED = Path(__file__).with_name("software_seed_sbfl.py").read_text(encoding="utf-8")

CONTRACT = (
    "localize(spectrum) -> list of float. spectrum = {'subject': 'textwrap', 'urllib.parse' or 'fractions', "
    "'blocks': n, 'failed': F, 'passed': P, 'ef': [n ints], 'ep': [n ints]} describes one faulty version of the "
    "module: F of its pool tests fail (their outcome differs from the correct module's) and P pass, and ef[b] (ep[b]) "
    "is the number of failing (passing) tests that execute block b, where blocks are the evaluator's block probes "
    "(function entries, branch outcomes, loop bodies and exits, handlers) in a fixed order per module. Return n finite "
    "numbers, a suspiciousness per block (higher means more likely faulty). Score: mean EXAM over the 532 faults, i.e. "
    "the faulty block's rank (ties count as their average rank) divided by n, minimised. localize() is called once "
    "per fault, all faults in one sandboxed subprocess (no files, network or subprocesses; 120 s CPU in total, 2 GB); "
    "it should be deterministic (seed any randomness, do not read clocks)."
)

FAMILIES = [
    dict(name="science_software_fault_localization", module="software_sbfl", direction="minimize", contract=CONTRACT,
         body=("score, details = software_sbfl.sbfl_score(module, cpu_seconds=P['cpu_seconds'])\n"
               "return runtime.success(score, 'minimize', **details)"),
         seed=SEED, requires=(), timeout=300, protocol="recreated",
         notes=("Faults are the evaluator's first-order mutants of CPython 3.12.14's textwrap, urllib.parse and fractions "
                "(PSF licence), one fault per version, detected by a seeded 240-call test pool; spectra are block hit "
                "counts from the evaluator's own probes, and the faulty block is the statement-level block that contains "
                "the mutated statement. The literature mostly uses statement-level spectra of real or hand-seeded faults "
                "(Siemens, Defects4J), so absolute EXAM values are not comparable; Tarantula, Ochiai and DStar(2) are "
                "computed on the same data and reported in the details.")),
]
