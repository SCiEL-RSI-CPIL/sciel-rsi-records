"""Clean CP-SAT solving process for the or_csp reformulation tasks.

The evaluator starts this file as a separate interpreter (``python -I``). It
never imports candidate code: it receives serialized ``CpModelProto`` messages
on stdin, solves each with fixed parameters (one search worker, random seed 42,
wall-clock limit given by the caller) and replies with the status, the CPU
seconds spent inside ``CpSolver.Solve`` (``getrusage`` of this process), the
solver's own wall and deterministic time, search counters and the full solution
vector.

Framing: request = 8-byte header ``<II`` (JSON length, proto length), JSON,
proto bytes; reply = 4-byte ``<I`` length and a JSON document.
"""
import json
import resource
import struct
import sys

from ortools.sat import cp_model_pb2
from ortools.sat.python import cp_model

STATUS = {cp_model.OPTIMAL: "OPTIMAL", cp_model.FEASIBLE: "FEASIBLE", cp_model.INFEASIBLE: "INFEASIBLE",
          cp_model.MODEL_INVALID: "MODEL_INVALID", cp_model.UNKNOWN: "UNKNOWN"}


def cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def read_exact(stream, size):
    chunks, remaining = [], size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def solve(request, proto_bytes):
    proto = cp_model_pb2.CpModelProto()
    proto.ParseFromString(proto_bytes)
    model = cp_model.CpModel()
    model.Proto().CopyFrom(proto)
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = int(request["seed"])
    solver.parameters.max_time_in_seconds = float(request["time_limit"])
    solver.parameters.log_search_progress = False
    started = cpu_seconds()
    status = solver.Solve(model)
    elapsed = cpu_seconds() - started
    response = solver.ResponseProto()
    name = STATUS.get(status, str(status))
    reply = {"status": name, "cpu_seconds": elapsed, "wall_seconds": response.wall_time,
             "deterministic_time": response.deterministic_time, "conflicts": response.num_conflicts,
             "branches": response.num_branches, "num_variables": len(proto.variables),
             "num_constraints": len(proto.constraints)}
    if name in ("OPTIMAL", "FEASIBLE"):
        reply["solution"] = list(response.solution)
    if name == "MODEL_INVALID":
        reply["validation"] = model.Validate()[:500]
    return reply


def main():
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    while True:
        header = read_exact(stdin, 8)
        if header is None:
            return 0
        json_size, proto_size = struct.unpack("<II", header)
        request = json.loads(read_exact(stdin, json_size))
        proto_bytes = read_exact(stdin, proto_size)
        try:
            reply = solve(request, proto_bytes)
        except Exception as error:  # noqa: BLE001 - reported to the evaluator, never fatal here
            reply = {"status": "WORKER_ERROR", "error": f"{type(error).__name__}: {error}"[:500]}
        payload = json.dumps(reply).encode()
        stdout.write(struct.pack("<I", len(payload)) + payload)
        stdout.flush()


if __name__ == "__main__":
    sys.exit(main())
