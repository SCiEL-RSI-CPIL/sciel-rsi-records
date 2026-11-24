# SCiEL × Qwen3.8-27B: state-of-the-art records

Results from SCiEL evolutionary program search with a single open-weight model, `qwen3.8-27b` (thinking off), 100–400 evaluations per run. Each folder holds the problem, the full solution, the search trace and a why-SOTA note with sources.

| Problem | Ours | Best reported | Status |
|---|---|---|---|
| [Max/min distance ratio, 14 points in 3D](max_min_distance_ratio_n14_d3/README.md) | **4.16578353251** | 4.165783989 | Matches best known |
| [Max/min distance ratio, 16 points in 2D](max_min_distance_ratio_n16_d2/README.md) | **12.8892304194** | 12.889230201 | Matches best known |
| [C2 autocorrelation lower bound, 50 steps](second_autocorrelation_50_steps/README.md) | **0.904111055752** | 0.896279944155 (AlphaEvolve v1, 50 steps) | Beats AlphaEvolve v1 at 50 steps; overall best is 0.9626 |
| [Tensor rank ⟨2,2,n⟩, n = 2…16](matmul_2x2x2/README.md) | ⌈7n/2⌉ | ⌈7n/2⌉ (Hopcroft & Kerr 1971) | Matches best known |

## Reproduce

```bash
pip install numpy==2.5.4 scipy==1.18.1
cd max_min_distance_ratio_n14_d3/problem
PYTHONPATH=../../_evaluator_lib python -c "import evaluator; print(evaluator.evaluate('../solution/best_program.py'))"
```

Programs are time-limited searches; `solution/construction.json` stores the verified output.

## Layout

```
<problem>/problem/    task prompt, evaluator, seed program
<problem>/solution/   best_program.py, construction.json, winning_llm_call.json
<problem>/traces/     full search trace and summaries
_evaluator_lib/       shared evaluator code (autoresearch-tasks, MIT)
results.csv           summary table
```

## Licence

Solutions, traces and write-ups: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Evaluators and seed programs: autoresearch-tasks (MIT), see `_evaluator_lib/`.
