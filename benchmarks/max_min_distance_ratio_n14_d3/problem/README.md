# Maximum-to-minimum distance ratio n=14 d=3

**Paper:** AlphaEvolve: A coding agent for scientific and algorithmic discovery (https://arxiv.org/pdf/2506.13131)\
**Paper:** AdaEvolve: Adaptive LLM Driven Zeroth-Order Optimization (https://arxiv.org/pdf/2602.20133)\
**Paper:** CodeEvolve: an open source evolutionary coding agent for algorithmic discovery and optimization (https://arxiv.org/pdf/2510.14150)\
**Paper:** CORAL: Towards Autonomous Multi-Agent Evolution for Open-Ended Discovery (https://arxiv.org/pdf/2604.01658)\
**Paper:** EvoX: Meta-Evolution for Automated Discovery (https://arxiv.org/pdf/2602.23413)\
**Task id:** `alphaevolve-maximum-to-minimum-distance-ratio-n-14-d-3`\
**Protocol:** `recreated_verified`\
**Direction:** minimize\

## Task

Place 14 distinct points in three-dimensional Euclidean space to minimize the squared ratio of maximum to minimum pairwise distance.

Benchmark named in the paper: Maximum-to-minimum distance ratio. Paper metric: (maximum pairwise distance / minimum pairwise distance)^2.

## Candidate interface

construct() -> array of shape (n, d): n distinct points; score is (max pairwise distance / min pairwise distance)^2

Parameters: `{"n": 14, "d": 3, "published": 4.1658497672256525}`

## Labels

Scientific contribution: `open_problem` (tier 1); artifact `construction`, domain `mathematics`, data `none`, verification `exact`, reference `published_value`, resources `cpu`. See [docs/LABELS.md](../../docs/LABELS.md).

## Importance to science

A task is important to science when it addresses a substantive scientific or real-world problem, and a cited research paper's main objective is to solve that problem or advance understanding of it. The evidence must explain why the problem matters and how the local task represents it. Using a task to evaluate an agent, framework, or general-purpose model, or citing only a benchmark, dataset, or tool, does not establish scientific importance.

Evidence status: **unreviewed**.


No qualifying paper whose main objective is this underlying scientific or real-world problem has been established in the evidence registry. A task's use in an agent/framework evaluation is insufficient. This label describes the available evidence, not proof that the task has no scientific value.

## Related paper and local records

These records are grouped under this local package. Sharing a local evaluator does not establish identical paper experiments, datasets or candidate contracts. Configured upstream routes remain reachable with `run.py evaluate alphaevolve-maximum-to-minimum-distance-ratio-n-14-d-3 --route upstream --paper <paper>`; local reference aliases retain their recorded native interfaces.

- AdaEvolve: Min-max distance dimension 3 (`adaevolve-min-max-distance-dimension-3`; AlphaEvolve math)
- CodeEvolve: Min-max distance 14 points 3D (`codeevolve-min-max-distance-14-points-3d`; AlphaEvolve math)
- CORAL: Min-max distance 14 points 3D (`coral-min-max-distance-14-points-3d`)
- EvoX: Min-max distance dimension 3 (`evox-min-max-distance-dimension-3`; AlphaEvolve math)

## Evaluation protocol

Locally implemented evaluator with recorded reference checks; consult the task-specific tests and evidence for their exact scope. This label alone does not establish reproduction of the paper's full experiment.

- Verification reimplemented from the AlphaEvolve mathematical_results notebook; the published construction agrees with its recorded value within the task's numerical tolerances (see tests/test_suite.py and reference validation records).
- The local objective is the SQUARED maximum/minimum pairwise-distance ratio, minimized for the explicit (n,d) parameters. The official notebook uses this squared convention; some merged sources maximize its reciprocal or report normalized fitness. Such scores require conversion and do not establish identical search protocols.
- AdaEvolve exact-instance attribution remains unresolved: the paper MinMax table has an ambiguous N=3 entry and a reciprocal-style score, while its pinned public tasks/min_max_dist evaluator explicitly enforces 16 points in 2 dimensions. Its merged citation establishes a related distance-ratio task only, not verified 14-point/3D experiment equivalence.

## Run

```
python evaluator.py initial_program.py
```

The evaluator prints a JSON result with `combined_score` (the value SCiEL maximizes), `score` (the task metric in its own direction), `valid` and `error`. `config.yaml` is a ready SCiEL configuration; copied SCiEL examples keep their upstream configuration.

## Requirements

- `py:numpy`

## Sources

- paper: https://arxiv.org/pdf/2506.13131 (Appendix B.8)
- repository: https://github.com/google-deepmind/alphaevolve_results/tree/4226acbf237ff9ad10ba7673a2af127a2d8a5971 (mathematical_results.ipynb)
- paper: https://arxiv.org/pdf/2602.20133 (Math results and task-definition appendix)
- repository: https://github.com/skydiscover-ai/skydiscover/tree/0d932b690670a7e544388ad362e9876c8bd256a0 (benchmarks/math/minimizing_max_min_dist/3)
- paper: https://arxiv.org/pdf/2510.14150 (Appendix A.1)
- repository: https://github.com/inter-co/science-codeevolve/tree/c077959e1ab24b060aaa6d4c563bca2e9cbe8617 (problems/alphaevolve_math_problems/minimizing_max_min_dist/3/input)
- paper: https://arxiv.org/pdf/2604.01658 (Section 4.1, Table 1)
- repository: https://github.com/Human-Agent-Society/CORAL/tree/0123dfb939b35228cf2c1fde224cd0561e727408 (examples/math/minimizing_max_min_dist_3d)
- paper: https://arxiv.org/pdf/2602.23413 (Math results and task-definition appendix)

## Limitations

- Paper reports over 50 mathematical problems but explicitly details 13 families in Appendix B. Unpublished full task inventory and internal Google assets prevent a complete runnable reproduction.
- Official result notebook provides mathematical constructions and verification, but no AlphaEvolve search implementation. It publishes a subset of all evaluated problems; the full >50 mathematical problem inventory is not disclosed.
- Execution interface inspected in pinned source. Full paper experiments have not been reproduced here.
- The local objective is the SQUARED maximum/minimum pairwise-distance ratio, minimized for the explicit (n,d) parameters. The official notebook uses this squared convention; some merged sources maximize its reciprocal or report normalized fitness. Such scores require conversion and do not establish identical search protocols.
- AdaEvolve exact-instance attribution remains unresolved: the paper MinMax table has an ambiguous N=3 entry and a reciprocal-style score, while its pinned public tasks/min_max_dist evaluator explicitly enforces 16 points in 2 dimensions. Its merged citation establishes a related distance-ratio task only, not verified 14-point/3D experiment equivalence.
