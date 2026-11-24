"""Family registration data for coverage-guided fuzzing and mutation-based test generation on stdlib modules."""
from pathlib import Path

FUZZ_SEED = Path(__file__).with_name("software_seed_fuzz.py").read_text(encoding="utf-8")
MUTATION_SEED = Path(__file__).with_name("software_seed_mutation.py").read_text(encoding="utf-8")

FUZZ_CONTRACT = (
    "fuzz(target) -> list of str. target = {'subject': str, 'entry': str (how one input is executed), 'files': {path: "
    "source} (the subject's CPython 3.12.14 files as the evaluator loads them), 'instrumented': [paths whose coverage "
    "counts], 'max_inputs': 1000, 'max_chars': 2000}. Return at most max_inputs strings of at most max_chars characters. "
    "The evaluator imports the files under a private package name, inserts a numbered probe at the start of every block "
    "inside the functions of the instrumented files (function entry; if and else branches, including an empty else; "
    "loop bodies and normal loop exits; try bodies, else and finally blocks; exception handlers; with bodies; match "
    "cases; both branches of conditional expressions), runs the entry on every input (exceptions are expected and "
    "ignored; 0.5 s of CPU time per input) and counts the distinct probes reached. Entries: tomllib -> tomllib.loads(text); re -> "
    "re._compiler.compile(text, 0), i.e. regular-expression parsing and compilation; html.parser -> for convert_charrefs "
    "in (True, False): HTMLParser(convert_charrefs).feed(text) then close(); plistlib -> plistlib.loads(text.encode("
    "'latin-1')), so each character U+0000-U+00FF is one byte and the XML or binary format is detected from the bytes "
    "(characters above U+00FF only raise the encoding error). Score: number of distinct probes reached, "
    "maximised; replaying all inputs may take at most 120 s of CPU time, otherwise the evaluation is invalid. fuzz() "
    "runs in a sandboxed subprocess (no files, network or subprocesses; 60 s CPU, 2 GB) and may load "
    "and run the given files itself, for example to trace coverage; it should be deterministic (seed any randomness, "
    "do not read clocks)."
)

MUTATION_CONTRACT = (
    "generate_tests(subject) -> list of tests. subject = {'subject': str, 'files': {path: source} (CPython 3.12.14), "
    "'target': path of the mutated module, 'api': {call: [argument kinds]}, 'mutants': [{'unit', 'operator', 'line', "
    "'start', 'end', 'replacement'}, ...], 'max_tests': 30}. A test is {'call': name, 'args': [values]}. Argument kinds: "
    "'str' (at most 500 characters), 'int' (|n| <= 10000), 'opt_int' (such an int or None), 'bool', 'float' (finite, "
    "|x| <= 1e6), 'fraction' (a str of at most 30 characters for Fraction(), with an exponent of at most two digits), "
    "'spec' (a format spec of at most 12 characters without runs of four digits), 'number' (a 'fraction' str, an int "
    "with |n| <= 1000 or a float), 'numbers' (a list of at most 40 values, each a 'fraction' str, an int with "
    "|n| <= 10000 or a float with |x| <= 1e6), 'pairs' "
    "(at most 20 [str, str] pairs of at most 100 characters each), {'options': {keyword: kind}} (keyword arguments), "
    "{'strings': n} (exactly n strings), {'choice': [allowed values]}. Calls: textwrap: wrap/fill/shorten(text, width, "
    "options) -> textwrap.<call>(text, width, **options), dedent(text), indent(text, prefix); urllib.parse: each call "
    "is the function of that name with the arguments in order (urlparse/urlsplit(url, scheme, allow_fragments), "
    "urljoin(base, url, allow_fragments), parse_qs/parse_qsl(qs, keep_blank_values, strict_parsing, max_num_fields, "
    "separator), quote/quote_plus(string, safe)), urlunparse/urlunsplit get the strings as a tuple, urlencode(pairs, "
    "doseq, safe) passes the pairs as tuples; fractions: parse(s) -> Fraction(s), make(n, d) -> Fraction(n, d), "
    "from_float(x), binary(a, op, b) applies the operator (or divmod, max) to a and b with str operands converted by "
    "Fraction, limit_denominator(s, m), round(s, ndigits) (round(Fraction(s)) when ndigits is None), format(s, spec) "
    "-> format(Fraction(s), spec), method(s, name) -> getattr(Fraction(s), name)(); statistics (str values become "
    "Fraction): summary(name, data) -> statistics.<name>(data), median_grouped(data, interval), quantiles(data, n, "
    "method), weighted(name, data, weights) -> fmean or harmonic_mean with weights, spread_given_center(name, data, c) "
    "-> variance/pvariance/stdev/pstdev(data, c), bivariate(name, x, y) -> covariance, correlation (linear or ranked) or "
    "linear_regression (proportional or not), normal(mu, sigma, method, x) -> NormalDist(mu, sigma).method(x) "
    "(quantiles(int(x)) for 1 <= x <= 1000, overlap(NormalDist(x, 1.0))), from_samples(data). A mutant is the target file with "
    "lines start..end replaced by 'replacement'; it is killed when some test's outcome differs from the original "
    "module's outcome, where the outcome is a hash of the repr of the result (generators consumed, at most 10,001 "
    "items) or the type name of the raised exception, with 0.2 s of CPU time per call; tests that time out on the original are "
    "ignored. Score: killed mutants / all mutants, maximised (equivalent mutants make 1.0 unreachable); the whole "
    "mutation analysis may take at most 240 s of CPU time, otherwise the evaluation is invalid. "
    "generate_tests() runs in a sandboxed subprocess (no files, network or subprocesses; 60 s CPU, 2 GB) and may load "
    "the files and mutants itself; it should be deterministic (seed any randomness, do not read clocks). Invalid tests "
    "make the evaluation invalid."
)

FAMILIES = [
    dict(name="science_software_fuzz_coverage", module="software_pymod", direction="maximize", contract=FUZZ_CONTRACT,
         body=("score, details = software_pymod.fuzz_score(module, P['subject'], cpu_seconds=P['cpu_seconds'])\n"
               "return runtime.success(score, 'maximize', **details)"),
         seed=FUZZ_SEED, requires=(), timeout=300, protocol="recreated",
         notes=("Targets are pure-Python CPython 3.12.14 modules (PSF licence) imported from source under a private "
                "package name; html/parser.py is patched to import that copy of _markupbase. Coverage is counted "
                "with the evaluator's own block probes (no coverage.py), and the corpus is bounded by size instead of "
                "the wall-clock budgets of fuzzing benchmarks; probe counts depend on these sources, not on the "
                "interpreter's line events.")),
    dict(name="science_software_mutation_testgen", module="software_pymod", direction="maximize",
         contract=MUTATION_CONTRACT,
         body=("score, details = software_pymod.mutation_score(module, P['subject'], cpu_seconds=P['cpu_seconds'], "
               "max_tests=P['max_tests'])\n"
               "return runtime.success(score, 'maximize', **details)"),
         seed=MUTATION_SEED, requires=(), timeout=420, protocol="recreated",
         notes=("Subjects are pure-Python CPython 3.12.14 modules (PSF licence). Mutants are generated by the "
                "evaluator's own AST operators (AOR, ROR, LCR, ASR, UOD, CRP, BCR inside function bodies), with "
                "non-compiling, duplicate and trivially compiler-equivalent mutants removed; the remaining equivalent "
                "mutants are unknown. Test oracles compare observable outcomes with the original module "
                "(regression oracles), as in automated test generators, instead of hand-written assertions.")),
]
