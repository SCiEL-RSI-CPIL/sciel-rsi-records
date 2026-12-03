# Max/min distance ratio, 14 points in 3D

**Status: Matches the best known value; numerically 4.6e-7 below the best reported value**

Squared ratio of maximum to minimum pairwise distance of 14 points in R^3 (minimise). Our construction gives **4.165783532513954**.

## Problem

See `problem/task_prompt.md` (exact prompt given to the model) and `problem/` (evaluator from the [autoresearch-tasks](../README.md#licence) suite, MIT).

- Direction: **minimize**
- Seed program value: 9

## Result

| | value |
|---|---|
| **Ours** (logged at search time) | **4.16578353251** |
| Best reported: Berthold et al. / FICO Xpress global solver (2025–26) | 4.165783989 |
| AlphaEvolve (2025) | 4.165849767 |
| Cantrell (Friedman packing pages, 2009) | 4.168 |

## Why this counts

Our value is below AlphaEvolve (4.165849767, by 1.6e-5 relative) and below the best value we found reported in the literature, 4.165783989 by the FICO Xpress team / Berthold et al. (by 4.6e-7 absolute, 1.1e-7 relative). The problem has no constraints other than distinct points, so the value is exact and recomputed in rational arithmetic gives the same number. **Caveat:** a local SLSQP polish of our own configuration lowers it further to 4.16578347, so a margin of this size is polishing precision of what is very likely the same configuration, not a new structure. We therefore claim *matching* the state of the art, with a numerically slightly better certificate.

## Verification

Re-run on a dedicated compute node (Intel Xeon w7-2495X, numpy 2.5.4, scipy 1.18.1 — same versions as the search): `best_program.py` reproduces the logged value exactly. The construction was re-scored by the original suite evaluator and by an independent strict re-implementation (no tolerances); both agree.

## How it was found

- Search: SCiEL (recursive self-improvement through cultural transmission), model `qwen3.8-27b` (thinking off), budget 400 evaluations, seed 0; run `alphaevolve_maximum_to_minimum_distance_ratio_n_14_d_3-b400-s0`.
- Wall time 16.71 h; 420 iterations; 504 LLM calls.
- The winning candidate came from operator `cross`; its prompt and response are in `solution/winning_llm_call.json`.
- Full trace: `traces/sciel_events.jsonl.gz` (every iteration: prompt, response, score), `traces/llm_calls.jsonl.gz` (every LLM call in time order: role, prompt, response), `traces/best_lineage.json` (ancestry of the best program), `traces/summary_en.md` (narrative summary).

## Files

```
problem/   task prompt + original evaluator
solution/  best_program.py, construction.json (the numbers), winning_llm_call.json
traces/    full search trace and summaries
```

## Sources

- [Mathematical exploration and discovery at scale (Georgiev, Gómez-Serrano, Tao, Wagner, 2025)](https://arxiv.org/abs/2511.02864)
- [AlphaEvolve: A coding agent for scientific and algorithmic discovery (Novikov et al., 2025)](https://arxiv.org/abs/2506.13131)
- [FICO Xpress blog: Best Global Optimization Solver (Berthold et al., June 2025)](https://www.fico.com/blogs/best-global-optimization-solver)
- [Global Optimization for Combinatorial Geometry Problems Revisited in the Era of LLMs (Berthold et al., 2026)](https://arxiv.org/abs/2601.05943)
- [ZIB list of improved AlphaEvolve solutions](https://zib.de/userpage/berthold/alphaevolve/newsolutions.txt)
- [google-deepmind/alphaevolve_results issue #9: results improved since publication](https://github.com/google-deepmind/alphaevolve_results/issues/9)
