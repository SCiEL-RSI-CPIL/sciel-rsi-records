# SCiEL records

Results found by [SCiEL](https://sciel-rsi-cpil.github.io/), recursive self-improvement through cultural transmission:
populations of programs written by a language model, scored by an exact evaluator, with the search's own experience
fed back into how it searches. Each folder is self-contained: the claim, the construction, a checker that reproduces
the value, the search trace where we have one, and the sources the claim is compared against.

## Tao's optimization constants (teorth/optimizationproblems)

| Constant | Ours | Previous | Status | Folder |
|---|---|---|---|---|
| 22a, tight knot constant (upper) | 9.7519* | 9.889* (Klotz, #497), 9.9213 (Giroudin) | candidate, pull request pending | [tao/22a-tight-knot](tao/22a-tight-knot/README.md) |
| 22b, tight alternating knot constant (upper) | 7.0782077* (limit), 7.087035280* (n = 2) | 7.087559024* (Pinho, #347) | candidate, [#506](https://github.com/teorth/optimizationproblems/pull/506) | [tao/22b-tight-alternating-knot](tao/22b-tight-alternating-knot/README.md) |

An asterisk marks a candidate that no third party has verified yet, as in Tao's table.

## Benchmarks

Program-search problems from the AlphaEvolve family, run with the open-weight model `qwen3.8-27b` (thinking off),
100 to 400 evaluations per run.

| Problem | Ours | Best reported | Status |
|---|---|---|---|
| [Max/min distance ratio, 14 points in 3D](benchmarks/max_min_distance_ratio_n14_d3/README.md) | 4.16578353251 | 4.165783989 | matches the best known |
| [Max/min distance ratio, 16 points in 2D](benchmarks/max_min_distance_ratio_n16_d2/README.md) | 12.8892304194 | 12.889230201 | matches the best known |
| [C2 autocorrelation lower bound, 50 steps](benchmarks/second_autocorrelation_50_steps/README.md) | 0.904111055752 | 0.896279944155 (AlphaEvolve v1, 50 steps) | beats AlphaEvolve v1 at 50 steps; overall best 0.9626 |
| [Tensor rank of ⟨2,2,n⟩, n = 2 to 16](benchmarks/matmul_2x2x2/README.md) | ⌈7n/2⌉ | ⌈7n/2⌉ (Hopcroft and Kerr, 1971) | matches the known optimum, not a new result |

Reproduce a benchmark value:

```bash
pip install numpy scipy
cd benchmarks/max_min_distance_ratio_n14_d3/problem
PYTHONPATH=../../../lib python -c "import evaluator; print(evaluator.evaluate('../solution/best_program.py'))"
```

Benchmark programs are time-limited searches, so a rerun can land near but not exactly on the logged value;
`solution/construction.json` stores the verified output.

## Layout

```
tao/<constant>/          README (claim, how found, how checked), construction, verify/ or certificate/, figures/
benchmarks/<problem>/    problem/ (prompt, evaluator, seed), solution/, traces/ (full search trace)
lib/                     evaluator modules shared by the benchmarks (autoresearch-tasks, MIT)
records.json             the tables above, machine-readable
```

## Authors

Arina Kharlamova, Jikun Kang, Yusheng Zhao, Xue Liu, Bowei He (CPIL lab, MBZUAI).

## Licence

Constructions, certificates, traces and write-ups: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Checkers written for these records: MIT. Benchmark evaluators and seed programs: autoresearch-tasks (MIT), see `lib/`.
