"""Family specifications of the finance collection, part 2: market and mechanism design."""

KIDNEY_CONTRACT = (
    "select_exchanges(pool) -> list of cycles; each cycle is a list of 2 or 3 distinct pair indices [v1, ..., vk] such that "
    "the donor of v1 is compatible with the patient of v2, ..., and the donor of vk with the patient of v1, and no pair "
    "appears in two cycles. pool = {'name': str, 'pairs': n (256 or 512), 'edges': (E, 2) int array of compatible "
    "(donor_pair, patient_pair), 0-based, 'max_cycle_length': 3, 'time_limit_seconds': 60.0 (advisory)}. Called once for "
    "each of eight PrefLib kidney pools (00036-00000151..154 with 256 pairs, 00036-00000191..194 with 512 pairs, no "
    "altruists). Score: total transplants (pairs on the chosen cycles) divided by the total proven optimum, 1945 "
    "(maximize; 1 is optimal). The whole evaluation must finish within 600 s"
)

KIDNEY_SEED = '''def select_exchanges(pool):
    """Greedy seed: take mutually compatible pairs (2-cycles) in index order."""
    edges = set(map(tuple, pool["edges"].tolist()))
    used, cycles = set(), []
    for a, b in sorted(edges):
        if a < b and (b, a) in edges and a not in used and b not in used:
            used.update((a, b))
            cycles.append([a, b])
    return cycles
'''

FAIRDIV_CONTRACT = (
    "allocate(values) -> list of m agent indices, the owner of each good. values is an (n, m) int array; row i holds agent "
    "i's additive values for the m indivisible goods and sums to 1000 (Spliddit-style point split). Eight fixed instances "
    "with (n, m) = (4, 16), (5, 20), (6, 24), (8, 32), (10, 40), (12, 48), (15, 60), (15, 60). Nash welfare is the geometric "
    "mean of the agents' utilities (0 if any agent gets nothing). Score: mean over instances of Nash welfare divided by the "
    "proven maximum Nash welfare (maximize; 1 is optimal); envy-freeness up to one good is reported per instance"
)

FAIRDIV_SEED = '''def allocate(values):
    """Round-robin seed: agents take turns picking their most valued remaining good (envy-free up to one good)."""
    n, m = values.shape
    owner, free = [0] * m, set(range(m))
    turn = 0
    while free:
        agent = turn % n
        good = max(free, key=lambda g: (values[agent, g], -g))
        owner[good] = agent
        free.remove(good)
        turn += 1
    return owner
'''

SCHOOL_CONTRACT = (
    "assign_students(problem) -> array of S ints: the school of each student (-1 = unassigned). problem = {'students': S, "
    "'schools': C, 'list_length': L, 'preferences': (S, L) school indices from most to least preferred, 'priorities': (S, C) "
    "ints (higher = higher priority, equal = tie; walk-zone tiers and siblings), 'capacities': (C,), 'lottery': (S,) the "
    "single tie-breaking order used by the DA-STB benchmark (lottery[0] wins all ties)}. Valid only if every student gets a "
    "school on her list or nothing, capacities hold, and the matching is weakly stable: no student prefers a school that has "
    "a free seat or admits someone of strictly lower priority there. Six fixed instances (150 to 300 students). Score: "
    "(total rank under DA-STB - total rank of the candidate) / (total rank under DA-STB - proven minimum total rank over "
    "weakly stable matchings), summed over instances; rank 1 is a first choice and unassigned counts L + 1 (maximize; the "
    "DA-STB seed scores 0 and the optimum 1)"
)

SCHOOL_SEED = '''import numpy as np


def assign_students(problem):
    """DA-STB seed: student-proposing deferred acceptance with the given single tie-breaking lottery."""
    pref, prio, cap = problem["preferences"], problem["priorities"], problem["capacities"]
    S, L = pref.shape
    position = np.empty(S, dtype=int)
    position[problem["lottery"]] = np.arange(S)
    held = [[] for _ in range(problem["schools"])]
    next_choice, free = [0] * S, list(range(S))
    while free:
        s = free.pop()
        if next_choice[s] >= L:
            continue
        c = int(pref[s, next_choice[s]])
        next_choice[s] += 1
        held[c].append(s)
        if len(held[c]) > cap[c]:
            worst = min(held[c], key=lambda t: (prio[t, c], -position[t]))
            held[c].remove(worst)
            free.append(worst)
    match = np.full(S, -1)
    for c, admitted in enumerate(held):
        match[admitted] = c
    return match
'''

FAMILIES = [
    dict(name="science_economics_kidney_exchange", module="finance_kidney", direction="maximize",
         contract=KIDNEY_CONTRACT, seed=KIDNEY_SEED, timeout=600, protocol="recreated_verified",
         body="score, details = finance_kidney.kidney_score(module.select_exchanges)\n"
              "return runtime.success(score, 'maximize', **details)",
         notes="Cycle-cap-3 clearing problem of Abraham, Blum and Sandholm (2007) on public PrefLib pools generated with the "
               "Saidman et al. (2006) method. Reference check: the optimum of every pool was proven with HiGHS on the cycle "
               "formulation (all 2- and 3-cycles enumerated, relative MIP gap 0; 4 to 8 s for 256 pairs, 83 to 153 s for 512 "
               "pairs) and the optimal cycle sets pass the evaluator's independent edge-by-edge check. Chains started by "
               "altruistic donors, failure-aware weights and dynamic arrivals are not modelled."),
    dict(name="science_economics_nash_welfare", module="finance_fairdiv", direction="maximize",
         contract=FAIRDIV_CONTRACT, seed=FAIRDIV_SEED, timeout=300, protocol="recreated_verified",
         body="score, details = finance_fairdiv.fair_division_score(module.allocate)\n"
              "return runtime.success(score, 'maximize', **details)",
         notes="Maximum Nash welfare for additive valuations as computed on Spliddit by Caragiannis et al.: the reference "
               "optimum uses their integer-utility mixed-integer program (log utility replaced by secants between consecutive "
               "integers, exact at integer utilities) solved by HiGHS. Reference checks: the program matches brute force on "
               "small instances, and every computed optimum is envy-free up to one good, as their theorem predicts. "
               "Instances are synthetic Spliddit-style point splits from a fixed legacy NumPy random stream guarded by SHA-256."),
    dict(name="science_economics_school_choice", module="finance_school", direction="maximize",
         contract=SCHOOL_CONTRACT, seed=SCHOOL_SEED, timeout=300, protocol="recreated_verified",
         body="score, details = finance_school.school_score(module.assign_students)\n"
              "return runtime.success(score, 'maximize', **details)",
         notes="Efficiency loss of single tie-breaking in school choice with coarse priorities (Erdil and Ergin 2008; "
               "Abdulkadiroglu, Pathak and Roth 2009) on synthetic NYC-style instances. Reference checks: the minimum total "
               "rank over weakly stable matchings was proven for every instance with an integer program (HiGHS, gap 0, at "
               "most 4.2 s), the program matches brute-force enumeration on small instances, and both DA-STB and the optimal "
               "matchings pass the evaluator's exact blocking-pair check. Truthful preferences are assumed: the score "
               "ignores incentives, and no strategy-proof mechanism improves on DA-STB in general."),
]
