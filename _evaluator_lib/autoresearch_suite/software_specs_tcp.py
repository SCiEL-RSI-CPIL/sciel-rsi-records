"""Family registration data for history-based test prioritisation in continuous integration."""
from pathlib import Path

SEED = Path(__file__).with_name("software_seed_tcp.py").read_text(encoding="utf-8")

CONTRACT = (
    "prioritize(cycle, history) -> list of int. cycle = {'cycle': int, 'tests': [{'id': int, 'duration': int}, ...]} "
    "lists the test cases of one continuous-integration cycle, sorted by id (durations are the data set's approximate "
    "run times). history lists every earlier cycle in order as {'cycle': int, 'tests': [{'id', 'duration', "
    "'failed': bool}, ...]}. Return a permutation of the cycle's test ids, the test to run first first. A cycle's "
    "verdicts are revealed, by appending it to history, only after its order has been committed. Score: mean APFD "
    "over the cycles that contain both failing and passing tests, maximised; APFD = 1 - (sum of the 1-based "
    "positions of the m failing tests) / (n m) + 1 / (2 n) for a cycle of n tests, so a random order scores 0.5 "
    "in expectation. prioritize() is called once per cycle, all cycles in one sandboxed subprocess (no files, network "
    "or subprocesses; 60 s CPU in total, 2 GB); module-level state persists between calls. It should be "
    "deterministic (seed any randomness, do not read clocks); an invalid order makes the evaluation invalid."
)

FAMILIES = [
    dict(name="science_software_ci_prioritization", module="software_tcp", direction="maximize", contract=CONTRACT,
         body=("score, details = software_tcp.tcp_score(module, P['dataset'], cpu_seconds=P['cpu_seconds'])\n"
               "return runtime.success(score, 'maximize', **details)"),
         seed=SEED, requires=(), timeout=240, protocol="recreated",
         notes=("Data: the ABB Paint Control and IOF/ROL CI data sets of Spieker et al. (ISSTA 2017) from "
                "HelgeS/atcs-data (MIT) at commit 85bae8b6. Repeated executions of a test within one cycle are "
                "merged (failed if any execution failed). The metric is plain APFD over cycles with both outcomes; "
                "the source paper reports NAPFD under a 50 % time budget and other studies use APFD over all failing "
                "cycles (reported in the details), so published numbers are not directly comparable. Each failing "
                "test is counted as one fault because the data sets do not link failures to faults.")),
]
