"""Local independent validation for pinned AlgoTune numerical task classes.

The original SCiEL adapters remain byte-preserved beside each wrapper. This
adapter retains their trial seeds, sizes and minimum-time speedup convention,
but validates EVERY result using the separately pinned AlgoTune reference.
Thread dispatch is included in measured time; copying and validation are not.
The enclosing task runner enforces the process deadline. This is a correctness
check for ordinary candidate programs, not a hostile-code security sandbox.
"""
from __future__ import annotations

import copy
import importlib.util
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml


def _numeric_shape(value, reference):
    """Require the reference structure and finite numeric entries before checks."""
    if isinstance(reference, dict):
        return (isinstance(value, dict) and set(value) == set(reference)
                and all(_numeric_shape(value[k], v) for k, v in reference.items()))
    try:
        actual, expected = np.asarray(value), np.asarray(reference)
        return (actual.shape == expected.shape
                and actual.dtype.kind in "iufc"
                and bool(np.isfinite(actual).all()))
    except (TypeError, ValueError):
        return False


def _lists(value):
    if isinstance(value, dict):
        return {key: _lists(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_lists(item) for item in value]
    return value


def _timed(call, problem, timeout):
    # The candidate cannot change the oracle's problem through shared buffers.
    argument = copy.deepcopy(problem)
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as executor:
        answer = executor.submit(call, argument).result(timeout=timeout)
    elapsed = (time.perf_counter() - start) * 1000.0
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Nonpositive or nonfinite measured time")
    return answer, elapsed


def evaluate(program_path, task_class, config_path, *, config=None):
    """Score only when all warmups, timed outputs and trials are valid."""
    base_times, candidate_times, speedups = [], [], []
    checked = 0
    try:
        if config is None:
            config = yaml.safe_load(Path(config_path).read_text()) or {}
        settings = config.get("algotune", {})
        trials = int(settings.get("num_trials", 5))
        size = int(settings.get("data_size", 100))
        runs = int(settings.get("num_runs", 3))
        warmups = int(settings.get("warmup_runs", 1))
        timeout = float(settings.get("timeout", 300))
        if min(trials, size, runs) < 1 or warmups < 0 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Invalid trusted evaluator configuration")
        spec = importlib.util.spec_from_file_location("algotune_candidate", program_path)
        program = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(program)
        if not callable(getattr(program, "run_solver", None)):
            raise ValueError("Candidate must define run_solver(problem)")
        for seed in range(trials):
            task = task_class()
            problem = task.generate_problem(n=size, random_seed=seed)
            reference = task.solve(copy.deepcopy(problem))
            if not _numeric_shape(reference, reference):
                raise ValueError("Reference produced a nonfinite result")
            baseline, evolved = [], []
            for index in range(warmups + runs):
                _, duration = _timed(task.solve, problem, timeout)
                if index >= warmups:
                    baseline.append(duration)
            for index in range(warmups + runs):
                answer, duration = _timed(program.run_solver, problem, timeout)
                if not _numeric_shape(answer, reference):
                    raise ValueError(f"Trial {seed} run {index}: wrong structure or nonfinite output")
                if not bool(task.is_solution(copy.deepcopy(problem), _lists(copy.deepcopy(answer)))):
                    raise ValueError(f"Trial {seed} run {index}: trusted AlgoTune validator rejected output")
                checked += 1
                if index >= warmups:
                    evolved.append(duration)
            base_times.append(min(baseline))
            candidate_times.append(min(evolved))
            speedup = min(baseline) / min(evolved)
            if not math.isfinite(speedup):
                raise ValueError("Nonfinite speedup")
            speedups.append(speedup)
        mean_speedup = float(np.mean(speedups))
        performance = float(np.mean([1 / (1 + duration) for duration in candidate_times]))
        return {
            "valid": True, "correctness_score": 1.0,
            "performance_score": performance, "reliability_score": 1.0,
            "combined_score": 0.8 + 0.2 * performance,
            "speedup_score": mean_speedup, "success_rate": 1.0,
            "checked_outputs": checked,
            "baseline_comparison": {
                "mean_speedup": mean_speedup, "median_speedup": float(np.median(speedups)),
                "success_rate": 1.0, "baseline_times": base_times,
                "evolved_times": candidate_times, "speedups": speedups,
                "num_valid_solutions": trials, "num_total_trials": trials,
            },
            "validation_scope": "Every warmup and timed output, finite structure plus pinned AlgoTune checker",
        }
    except (Exception, SystemExit) as error:
        return {"valid": False, "correctness_score": 0.0, "performance_score": 0.0,
                "combined_score": 0.0, "speedup_score": 0.0, "success_rate": 0.0,
                "checked_outputs": checked, "error": f"{type(error).__name__}: {error}"}
