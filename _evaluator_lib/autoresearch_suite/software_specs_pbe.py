"""Family registration data for programming by example on the SyGuS-Comp PBE string tasks."""
from pathlib import Path

SEED = Path(__file__).with_name("software_seed_pbe.py").read_text(encoding="utf-8")

CONTRACT = (
    "synthesize(task) -> str. task = {'name': str, 'function': str, 'params': [[name, sort], ...], 'sort': 'String', "
    "'start': nonterminal, 'grammar': [[nonterminal, sort, [productions]], ...], 'examples': [[[argument strings], "
    "output string], ...]} is a SyGuS PBE string problem: productions are parameter names, literals (string literals "
    "as {'str': value}, integers, true, false), other nonterminals or operator lists such as ['str.substr', 'ntString', "
    "'ntInt', 'ntInt']. Return one SMT-LIB term (an S-expression string; string literals in double quotes with \"\" for "
    "a quote, negative numbers as -1 or (- 1)) that the grammar derives from 'start'. Operations follow SMT-LIB 2.6 "
    "string semantics (str.++, str.len, str.at, str.substr, str.indexof, str.replace, str.to.int, int.to.str, "
    "str.prefixof, str.suffixof, str.contains, +, -, =, ite, with the edge cases of the standard, e.g. out-of-range "
    "str.at and str.substr give \"\" and str.to.int of a non-numeral gives -1). A task is solved when the term "
    "reproduces the given examples and the held-out examples of the benchmark's '-long' variant. Score: fraction of the "
    "27 tasks solved, maximised; a term that does not parse or leaves the grammar counts as unsolved, a non-str answer "
    "makes the evaluation invalid. synthesize() is called once per task, all tasks in one sandboxed subprocess (no "
    "files, network or subprocesses; 120 s CPU in total, 2 GB); it should be deterministic (seed any randomness, do "
    "not read clocks)."
)

FAMILIES = [
    dict(name="science_software_pbe_strings", module="software_pbe", direction="maximize", contract=CONTRACT,
         body=("score, details = software_pbe.pbe_score(module, cpu_seconds=P['cpu_seconds'])\n"
               "return runtime.success(score, 'maximize', **details)"),
         seed=SEED, requires=(), timeout=300, protocol="recreated",
         notes=("Tasks are the 27 problems of SyGuS-Org/benchmarks lib/PBE_SLIA_Track/from_2018 (commit 13c8deb6; no "
                "licence stated, fetched and never redistributed) that have a '-long' variant: the base file's examples "
                "and grammar are given, the long variant's other examples are held out (8 to 94 per task; no example "
                "conflicts with the base file). The competition scored consistency with the given examples and solving "
                "time; generalisation to held-out examples is this dataset's criterion. The interpreter agrees with Z3's "
                "string theory on 400 random terms and the standard's edge cases (tests).")),
]
