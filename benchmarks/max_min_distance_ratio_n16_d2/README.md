# Max/min distance ratio, 16 points in 2D

**Status: Matches the best known value (within 1.7e-8 relative)**

Squared ratio of maximum to minimum pairwise distance of 16 points in the plane (minimise). Our construction gives **12.889230419364536**.

## Problem

See `problem/task_prompt.md` (exact prompt given to the model) and `problem/` (evaluator from the [autoresearch-tasks](../README.md#licence) suite, MIT).

- Direction: **minimize**
- Seed program value: 18

## Result

| | value |
|---|---|
| **Ours** (logged at search time) | **12.8892304194** |
| Best reported: FM Agent (2025) | 12.889230201 |
| FICO Xpress / Berthold et al. (2025) | 12.889246743 |
| AlphaEvolve (2025) | 12.889266112 |
| Friedman packing pages (human) | 12.89 |

## Why this counts

Below AlphaEvolve (12.889266112) and FICO (12.889246743); 2.2e-7 above the best reported value 12.889230201 (FM Agent). A local polish of our configuration reaches 12.8892299, i.e. the same basin as the best reported value. We claim *matching* the state of the art.

## Verification

Re-run on a dedicated compute node (Intel Xeon w7-2495X, numpy 2.5.4, scipy 1.18.1 — same versions as the search): `best_program.py` reproduces the logged value exactly. The construction was re-scored by the original suite evaluator and by an independent strict re-implementation (no tolerances); both agree.

## How it was found

- Search: SCiEL (recursive self-improvement through cultural transmission), model `qwen3.8-27b` (thinking off), budget 400 evaluations, seed 0; run `alphaevolve_maximum_to_minimum_distance_ratio-b400-s0`.
- Wall time 12.1 h; 414 iterations; 525 LLM calls.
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
- [The FM Agent (2025)](https://arxiv.org/abs/2510.26144)
- [FICO Xpress blog: Best Global Optimization Solver (Berthold et al., June 2025)](https://www.fico.com/blogs/best-global-optimization-solver)
- [ZIB list of improved AlphaEvolve solutions](https://zib.de/userpage/berthold/alphaevolve/newsolutions.txt)
