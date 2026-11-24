"""CP-SAT model-reformulation harness for the PDR / CSPLib tasks (package or_csp).

Candidates follow the contract evolved in "LLM-Guided Evolutionary Search for
Constraint Model Reformulation to Improve Solver Efficiency" (arXiv:2607.28268):
a CPMpy builder ``build_model(data) -> (model, extractor)`` whose extractor
returns the same JSON answer structure as the baseline model.

For every instance the candidate and the baseline go through the same pipeline:

1. ``build_model`` and the CPMpy -> OR-Tools transformation run in this
   process; their CPU time is measured with ``time.process_time``;
2. the transformed ``CpModelProto`` is solved in a separate clean interpreter
   (``or_csp_cpsat_worker.py``, which never imports candidate code) with one
   search worker and random seed 42; its CPU time inside ``Solve`` is measured
   there with ``getrusage``;
3. the solver values are written back into the CPMpy variables, the extractor
   runs (CPU time measured) and the answer is checked by an independent checker
   of the CSPLib definition.

The per-instance runtime is the sum of these CPU times. An instance that is not
solved within its cap counts twice the cap (PAR2). A wrong answer or a claim of
infeasibility (every instance is satisfiable) makes the candidate invalid.
"""
from __future__ import annotations

import ast
import copy
import gc
import json
import math
import os
import select
import struct
import subprocess
import sys
import time
from pathlib import Path

from .runtime import CandidateError

WORKER = Path(__file__).with_name("or_csp_cpsat_worker.py")
SOLVER_SEED = 42
ALLOWED_IMPORTS = {"cpmpy", "numpy", "math", "itertools", "collections", "functools", "operator", "typing",
                   "fractions", "heapq", "bisect", "dataclasses", "enum", "copy", "statistics", "string"}
FORBIDDEN_NAMES = {"__import__", "exec", "eval", "compile", "open", "input", "breakpoint", "globals", "vars", "locals"}


class Rng:
    """SplitMix64: a tiny generator whose stream never changes across Python or NumPy versions."""

    def __init__(self, seed):
        self.state = (int(seed) * 0x9E3779B97F4A7C15 + 0x632BE59BD9B4E019) & 0xFFFFFFFFFFFFFFFF

    def next64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)

    def randint(self, low, high):
        """Uniform integer in [low, high] (inclusive)."""
        return low + self.next64() % (high - low + 1)

    def random(self):
        return (self.next64() >> 11) / float(1 << 53)

    def shuffle(self, items):
        for i in range(len(items) - 1, 0, -1):
            j = self.randint(0, i)
            items[i], items[j] = items[j], items[i]
        return items

    def choice(self, items):
        return items[self.randint(0, len(items) - 1)]

    def sample(self, items, k):
        pool = list(items)
        self.shuffle(pool)
        return pool[:k]


def check_candidate_source(path):
    """Static guard (not a sandbox): cpmpy, numpy and a small standard-library subset only."""
    try:
        tree = ast.parse(Path(path).read_text())
    except (OSError, SyntaxError) as error:
        raise CandidateError(f"cannot parse candidate source: {error}") from error
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            roots = [(node.module or "").split(".")[0]] if node.level == 0 else ["<relative>"]
        else:
            roots = []
        bad = [root for root in roots if root not in ALLOWED_IMPORTS]
        if bad:
            raise CandidateError(f"import of {bad[0]!r} is not allowed (cpmpy, numpy and {sorted(ALLOWED_IMPORTS - {'cpmpy', 'numpy'})} only)")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise CandidateError(f"use of {node.id!r} is not allowed in model code")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__") and node.attr not in {"__init__", "__name__"}:
            raise CandidateError(f"access to dunder attribute {node.attr!r} is not allowed in model code")


class SolverWorker:
    """A persistent clean interpreter that solves serialized CP-SAT models."""

    def __init__(self, python=None):
        self.python = python or sys.executable
        self.process = None

    def _start(self):
        self.process = subprocess.Popen([self.python, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL)

    def close(self):
        if self.process is not None:
            for stream in (self.process.stdin, self.process.stdout):
                try:
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass
            try:
                self.process.kill()
                self.process.wait(timeout=5)
            except Exception:  # noqa: BLE001
                pass
            self.process = None

    def _read(self, size, deadline):
        data = b""
        fd = self.process.stdout.fileno()
        while len(data) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
                return None
            chunk = os.read(fd, size - len(data))
            if not chunk:
                return None
            data += chunk
        return data

    def solve(self, proto_bytes, time_limit, grace=60.0):
        if self.process is None or self.process.poll() is not None:
            self._start()
        header = json.dumps({"time_limit": max(0.01, float(time_limit)), "seed": SOLVER_SEED}).encode()
        try:
            self.process.stdin.write(struct.pack("<II", len(header), len(proto_bytes)) + header + proto_bytes)
            self.process.stdin.flush()
        except BrokenPipeError:
            self.close()
            return {"status": "WORKER_ERROR", "error": "solver process exited"}
        deadline = time.monotonic() + float(time_limit) + grace
        size = self._read(4, deadline)
        payload = self._read(struct.unpack("<I", size)[0], deadline) if size else None
        if payload is None:
            self.close()  # hung beyond the limit and grace: kill it and report a timeout
            return {"status": "UNKNOWN", "cpu_seconds": float(time_limit), "killed": True}
        return json.loads(payload)


def plain(value):
    """Convert numpy scalars/arrays inside an answer to JSON-native values."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    if isinstance(value, bool) or value is None or isinstance(value, (int, float, str)):
        return value
    raise CandidateError(f"extractor returned a non-JSON value of type {type(value).__name__}")


def run_model(builder, data, worker, cap, *, is_candidate=True):
    """Build, transform, solve and extract one instance; returns a record (no answer check)."""
    import cpmpy as cp
    from cpmpy.expressions.variables import _BoolVarImpl
    from cpmpy.solvers.ortools import CPM_ortools

    started = time.process_time()
    try:
        built = builder(copy.deepcopy(data))
    except CandidateError:
        raise
    except Exception as error:  # noqa: BLE001
        raise CandidateError(f"build_model failed: {type(error).__name__}: {error}") from error
    if not (isinstance(built, tuple) and len(built) == 2):
        raise CandidateError("build_model must return a (model, extractor) tuple")
    model, extractor = built
    if not isinstance(model, cp.Model) or not callable(extractor):
        raise CandidateError("build_model must return (cpmpy.Model, callable extractor)")
    if model.objective_ is not None:
        raise CandidateError("models must be satisfaction models (no objective), like the baseline")
    try:
        solver = CPM_ortools(model)
        user_vars = list(solver.user_vars)
        solver.solver_vars(user_vars)
        index = [(var, solver.solver_var(var).Index(), isinstance(var, _BoolVarImpl)) for var in user_vars]
    except Exception as error:  # noqa: BLE001
        raise CandidateError(f"CPMpy could not transform the model for OR-Tools: {type(error).__name__}: {error}") from error
    build_cpu = time.process_time() - started
    record = {"build_cpu": build_cpu}
    if build_cpu >= cap:
        record.update(status="TIMEOUT", runtime=build_cpu)
        return record, None
    proto = solver.ort_model.Proto().SerializeToString()
    reply = worker.solve(proto, cap - build_cpu)
    record.update(status=reply["status"], solve_cpu=reply.get("cpu_seconds"), deterministic_time=reply.get("deterministic_time"),
                  conflicts=reply.get("conflicts"), branches=reply.get("branches"), num_variables=reply.get("num_variables"),
                  num_constraints=reply.get("num_constraints"))
    if reply["status"] == "WORKER_ERROR":
        raise RuntimeError("CP-SAT worker failed: " + reply.get("error", ""))
    if reply["status"] == "MODEL_INVALID":
        raise CandidateError("OR-Tools rejected the transformed model: " + reply.get("validation", ""))
    if reply["status"] == "INFEASIBLE":
        if is_candidate:
            raise CandidateError("the model claims the (satisfiable) instance is infeasible")
        raise RuntimeError("baseline claims a generated instance is infeasible")
    if reply["status"] == "UNKNOWN":
        record.update(status="TIMEOUT", runtime=build_cpu + float(reply.get("cpu_seconds") or 0.0))
        return record, None
    solution = reply["solution"]
    started = time.process_time()
    for var, position, boolean in index:
        var._value = bool(solution[position]) if boolean else int(solution[position])
    try:
        answer = plain(extractor())
    except CandidateError:
        raise
    except Exception as error:  # noqa: BLE001
        raise CandidateError(f"extractor failed: {type(error).__name__}: {error}") from error
    finally:
        for var, _, _ in index:
            var._value = None
    record["extract_cpu"] = time.process_time() - started
    record["runtime"] = build_cpu + float(reply["cpu_seconds"]) + record["extract_cpu"]
    if record["runtime"] > cap:
        record["status"] = "TIMEOUT"
        return record, None
    record["status"] = "SOLVED"
    return record, answer


def load_builder(source, name):
    namespace = {"__name__": f"or_csp_baseline_{name}"}
    exec(compile(source, f"<baseline {name}>", "exec"), namespace)  # noqa: S102 - trusted baseline source
    return namespace["build_model"]


def reformulation_score(module, problem, params, *, generate, check, baseline_source):
    """PAR2 speedup of the candidate over the baseline model: sum(baseline) / sum(candidate)."""
    check_candidate_source(module.__file__)
    if not callable(getattr(module, "build_model", None)):
        raise CandidateError("candidate must define build_model(data) -> (model, extractor)")
    baseline = load_builder(baseline_source, problem)
    cap_factor, cap_floor = float(params["cap_factor"]), float(params["cap_floor"])
    baseline_cap = float(params.get("baseline_cap", 60.0))
    worker = SolverWorker()
    rows, excluded = [], []
    try:
        for spec in params["instances"]:
            data = generate(**spec)
            # The baseline is solved first because its runtime sets the candidate's cap; its answer
            # is checked and dropped (variable values are cleared) before the candidate starts.
            base_probe, base_answer = run_model(baseline, data, worker, baseline_cap, is_candidate=False)
            if base_probe["status"] != "SOLVED":
                excluded.append({"instance": spec, "reason": "baseline did not solve within the baseline cap"})
                continue
            check(data, base_answer)  # evaluator self-check: the baseline answer must be correct
            del base_answer
            gc.collect()
            cap = max(cap_floor, cap_factor * base_probe["runtime"])
            record, answer = run_model(module.build_model, data, worker, cap)
            if record["status"] == "SOLVED":
                try:
                    check(data, answer)
                except CandidateError as error:
                    raise CandidateError(f"instance {spec}: {error}") from error
                cand = record["runtime"]
            else:
                cand = 2.0 * cap
            rows.append({"instance": spec, "baseline_seconds": round(base_probe["runtime"], 6), "candidate_seconds": round(cand, 6),
                         "candidate_status": record["status"], "cap_seconds": round(cap, 6),
                         "candidate_deterministic_time": record.get("deterministic_time"),
                         "baseline_deterministic_time": base_probe.get("deterministic_time"),
                         "candidate_build_cpu": round(record["build_cpu"], 6), "baseline_build_cpu": round(base_probe["build_cpu"], 6)})
    finally:
        worker.close()
    if len(rows) < max(1, len(params["instances"]) // 2):
        raise RuntimeError(f"too many instances excluded because the baseline timed out: {excluded}")
    total_base = sum(r["baseline_seconds"] for r in rows)
    total_cand = sum(r["candidate_seconds"] for r in rows)
    geo = math.exp(sum(math.log(r["baseline_seconds"] / r["candidate_seconds"]) for r in rows) / len(rows))
    details = {"problem": problem, "instances_used": len(rows), "excluded": excluded,
               "baseline_total_seconds": round(total_base, 6), "candidate_total_seconds": round(total_cand, 6),
               "timeouts": sum(r["candidate_status"] == "TIMEOUT" for r in rows),
               "per_instance_geometric_mean_speedup": round(geo, 6), "per_instance": rows,
               "time_measure": "CPU seconds: build_model + CPMpy transformation + CP-SAT Solve (1 worker, seed 42) + extractor"}
    return total_base / total_cand, details
