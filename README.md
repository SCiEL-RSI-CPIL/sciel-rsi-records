# SCiEL × Qwen3.8-27B: results that match or exceed the published state of the art

Everything needed to check each result is in one folder per problem: the **problem** (exact prompt and original evaluator), the **full solution** (program and the actual numbers it outputs), the **complete search trace**, and a **why-SOTA** note comparing against the literature with sources.

All results come from SCiEL evolutionary program search driven by a single open-weight model, `qwen3.8-27b` (thinking off, local vLLM), with 100–400 evaluations per run.

## Summary

| Problem | Ours | Best reported in the literature | Status | Pack |
|---|---|---|---|---|
| Max/min distance ratio, 14 points in 3D | **4.16578353251** | 4.165783989 | Matches the best known value; numerically 4.6e-7 below the best reported value | [`max_min_distance_ratio_n14_d3/`](max_min_distance_ratio_n14_d3/README.md) |
| Max/min distance ratio, 16 points in 2D | **12.8892304194** | 12.889230201 | Matches the best known value (within 1.7e-8 relative) | [`max_min_distance_ratio_n16_d2/`](max_min_distance_ratio_n16_d2/README.md) |
| Second autocorrelation inequality (C2 lower bound), 50-step function | **0.904111055752** | 0.896279944155 | Beats AlphaEvolve v1 at the same 50-step resolution; NOT the overall state of the art | [`second_autocorrelation_50_steps/`](second_autocorrelation_50_steps/README.md) |
| Tensor rank of <2,2,n> matrix multiplication, n = 2…16 (15 problems) | ceil(7n/2) for every n | ceil(7n/2) (Hopcroft & Kerr 1971) | Matches the best known rank (easy family, listed for completeness) | [`matmul_2x2x2`](matmul_2x2x2/README.md), [`matmul_2x2x3`](matmul_2x2x3/README.md), [`matmul_2x2x4`](matmul_2x2x4/README.md), [`matmul_2x2x5`](matmul_2x2x5/README.md), [`matmul_2x2x6`](matmul_2x2x6/README.md), [`matmul_2x2x7`](matmul_2x2x7/README.md), [`matmul_2x2x8`](matmul_2x2x8/README.md), [`matmul_2x2x9`](matmul_2x2x9/README.md), [`matmul_2x2x10`](matmul_2x2x10/README.md), [`matmul_2x2x11`](matmul_2x2x11/README.md), [`matmul_2x2x12`](matmul_2x2x12/README.md), [`matmul_2x2x13`](matmul_2x2x13/README.md), [`matmul_2x2x14`](matmul_2x2x14/README.md), [`matmul_2x2x15`](matmul_2x2x15/README.md), [`matmul_2x2x16`](matmul_2x2x16/README.md) |

## How to read the claims

- **Matches** means our verified value equals the best value we could find in the literature (to the precision it is reported).
- The 3D max/min distance-ratio value is numerically 4.6e-7 below the best reported value, but polishing our own configuration moves it by a similar amount, so we do **not** claim a new structure — only a slightly tighter certificate of a known one.
- The 50-step C2 result beats AlphaEvolve v1 *at the same 50-step resolution* and Boyer & Li’s 0.901564, but the overall C2 lower bound is 0.961–0.9626 (50,000-step functions). It is **not** an overall state of the art.
- Literature values were checked in November 2026. The `published` field in the task suite holds AlphaEvolve v1 values; several have since been improved, and we compare against the improved values.

## Not claimed

- **Lennard-Jones clusters, 38 and 55 atoms.** The search reached the putative global minima (−173.928427 and −279.248470), but the task prompts named both target structures (fcc truncated octahedron, two-shell Mackay icosahedron) and their energies, and the winning programs simply build those structures and relax them. That is not an independent result, so both are excluded.
- **Circle packing in the unit square, 26 circles.** The search logged 2.635983085, matching the best known 2.63598, but the program is time-limited and re-running it gives 2.635962; the scored construction was not stored, so we cannot publish a verified matching certificate.
- **Circle packing, 32 circles.** Logged 2.939498 beats AlphaEvolve v1 (2.937944) but is below the current best 2.939572; a re-run also does not reproduce it.
- All other tasks with a published reference value (117 of 139) are below the state of the art.

Traces are the original search logs with internal fingerprint fields and run/call identifiers removed (including fingerprint key-value pairs that the search harness had embedded in prompt text); everything else in the prompts, responses, code and scores is unchanged.

## Verification protocol

Every winning program was also read by hand: none reads files, touches the evaluator, or hard-codes a published answer. The max/min distance-ratio and C2 programs are genuine numerical searches; the matrix-multiplication programs assemble textbook Strassen blocks.

1. Each `best_program.py` was re-run on a dedicated compute node (Intel Xeon w7-2495X) with numpy 2.5.4 / scipy 1.18.1, the versions used during search; its output is saved as `solution/construction.json`.
2. That construction was scored by the original suite evaluator **and** by an independent strict re-implementation without tolerances. Every claimed value reproduces exactly.
3. To re-check a pack yourself:

```bash
pip install numpy==2.5.4 scipy==1.18.1
cd max_min_distance_ratio_n14_d3/problem
PYTHONPATH=../../_evaluator_lib python -c "import evaluator; print(evaluator.evaluate('../solution/best_program.py'))"
```

## Layout

```
<problem>/README.md          why this is SOTA, numbers, sources
<problem>/problem/           task_prompt.md (what the model saw), evaluator.py, initial_program.py (seed), task metadata
<problem>/solution/          best_program.py, construction.json, winning_llm_call.json (prompt+response that produced it)
<problem>/traces/            sciel_events.jsonl.gz (every iteration), llm_calls.jsonl.gz (every LLM call), best_lineage.json, summaries
_evaluator_lib/              shared evaluator code from autoresearch-tasks (MIT) + its LICENSE/NOTICE
results.csv                  machine-readable summary
```

## Licence

Evaluators and seed programs come from the autoresearch-tasks suite (MIT, see `_evaluator_lib/LICENSE-autoresearch-tasks` and its NOTICE for upstream attributions). Problems originate from the papers cited in each pack. Search traces, solutions and the write-ups in this pack are released under the [Creative Commons Attribution 4.0 International licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/); see `LICENSE`.
