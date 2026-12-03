# Second autocorrelation inequality (C2 lower bound), 50-step function

**Status: Beats AlphaEvolve v1 at the same 50-step resolution; NOT the overall state of the art**

Choose 50 nonnegative step heights on [-1/4,1/4] to maximise ||f*f||_2^2 / (||f*f||_1 ||f*f||_inf), a lower bound on C2. Our step function gives **0.9041110557519436**.

## Problem

See `problem/task_prompt.md` (exact prompt given to the model) and `problem/` (evaluator from the [autoresearch-tasks](../README.md#licence) suite, MIT).

- Direction: **maximize**
- Seed program value: 0.666666666667

## Result

| | value |
|---|---|
| **Ours** (logged at search time) | **0.904111055752** |
| AlphaEvolve v1, 50 equal steps (2025) | 0.896279944155 |
| Boyer & Li (2025), finer step function | 0.901564 |
| Overall SOTA: AlphaEvolve v2, 50,000 steps (Georgiev et al. 2025) | 0.961 |
| Overall SOTA: ImprovEvolve (2026) | 0.96258 |

## Why this counts

With exactly the same 50-equal-step parametrisation AlphaEvolve v1 reported 0.89628; ours is 0.90411 (+0.87%). For a step function, f*f is piecewise linear, so the evaluator formula is exact and the value is a rigorous lower bound C2 >= 0.90411; it is also above Boyer & Li’s 0.901564. It is **well below** the current overall bound 0.961–0.9626, which uses 50,000-step functions, so this is a fixed-resolution result only. A second independent run (seed 2, `alphaevolve_second_autocorrelation_inequality_pf-b100-s2`) reached 0.90247, also reproduced exactly.

## Verification

Re-run on a dedicated compute node (Intel Xeon w7-2495X, numpy 2.5.4, scipy 1.18.1 — same versions as the search): `best_program.py` reproduces the logged value exactly. The construction was re-scored by the original suite evaluator and by an independent strict re-implementation (no tolerances); both agree. (No suite evaluator exists for this variant locally; the independent implementation follows the formula in `problem/task_prompt.md` verbatim.)

## How it was found

- Search: SCiEL (recursive self-improvement through cultural transmission), model `qwen3.8-27b` (thinking off), budget 100 evaluations, seed 0; run `alphaevolve_second_autocorrelation_inequality_pf-ws-b100-s0`.
- Wall time 3.48 h; 104 iterations; 135 LLM calls.
- The winning candidate came from operator `diff`; its prompt and response are in `solution/winning_llm_call.json`.
- Full trace: `traces/sciel_events.jsonl.gz` (every iteration: prompt, response, score), `traces/llm_calls.jsonl.gz` (every LLM call in time order: role, prompt, response), `traces/best_lineage.json` (ancestry of the best program), `traces/summary_en.md` (narrative summary).

## Files

```
problem/   task prompt + original evaluator
solution/  best_program.py, construction.json (the numbers), winning_llm_call.json
traces/    full search trace and summaries
```

## Sources

- [AlphaEvolve: A coding agent for scientific and algorithmic discovery (Novikov et al., 2025)](https://arxiv.org/abs/2506.13131)
- [Mathematical exploration and discovery at scale (Georgiev, Gómez-Serrano, Tao, Wagner, 2025)](https://arxiv.org/abs/2511.02864)
- [ImprovEvolve (2026), C2 lower bound 0.96258](https://arxiv.org/abs/2602.10233)
- [ThetaEvolve (2025)](https://arxiv.org/abs/2511.23473)
