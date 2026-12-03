# Tensor rank of <2,2,15> matrix multiplication

**Status: Matches the best known rank 53**

Find a low-rank decomposition of the <2,2,15> matrix-multiplication tensor. Our decomposition has rank **53**.

## Problem

See `problem/task_prompt.md` (exact prompt given to the model) and `problem/` (evaluator from the [autoresearch-tasks](../README.md#licence) suite, MIT).

- Direction: **minimize**
- Seed program value: 60

## Result

| | value |
|---|---|
| **Ours** (logged at search time) | **53** |
| Best known rank ceil(7n/2) (Hopcroft & Kerr 1971); AlphaEvolve matched it | 53 |

## Why this counts

Equals ceil(7n/2) = 53, the best known rank, which is tight over GF(2) (Hopcroft & Kerr 1971). This family is an easy, well-understood case (Strassen blocks plus one classical product for odd n); we list it for completeness, not as a discovery.

## Verification

Deterministic program; re-run reproduces the decomposition exactly and the original suite evaluator confirms the rank.

## How it was found

- Search: SCiEL (recursive self-improvement through cultural transmission), model `qwen3.8-27b` (thinking off), budget 400 evaluations, seed 0; run `alphaevolve_matrix_multiplication_2_2_15-b400-s0`.
- Wall time 31.65 h; 750 iterations; 1030 LLM calls.
- The winning candidate came from operator `full_rewrite`; its prompt and response are in `solution/winning_llm_call.json`.
- Full trace: `traces/sciel_events.jsonl.gz` (every iteration: prompt, response, score), `traces/llm_calls.jsonl.gz` (every LLM call in time order: role, prompt, response), `traces/best_lineage.json` (ancestry of the best program), `traces/summary_en.md` (narrative summary).

## Files

```
problem/   task prompt + original evaluator
solution/  best_program.py, construction.json (the numbers), winning_llm_call.json
traces/    full search trace and summaries
```

## Sources

- [Hopcroft & Kerr 1971, On minimizing the number of multiplications necessary for matrix multiplication](https://doi.org/10.1137/0120004)
- [AlphaEvolve: A coding agent for scientific and algorithmic discovery (Novikov et al., 2025)](https://arxiv.org/abs/2506.13131)
