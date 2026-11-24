"""Suite adapter of autoresearch-tasks for Arena's LMX SD1.4 evaluator (family lmx_sd_prompt).

Arena's evaluator.py calls lmx_sd.evaluate(program_path, channel) in a process
that never imports the candidate. The shared evaluator template of this
repository imports the candidate module before the family body runs, so the
body calls this adapter, which runs the evaluation in a fresh interpreter
(python -I) and returns that interpreter's result unchanged:

* LMX_SD_DEVICE unset or "cuda": lmx_sd.evaluate, Arena's GPU protocol
  arena.lmx-sd14-excess-rgb/1 (Linux, one CUDA device, Arena's pinned runtime);
* LMX_SD_DEVICE="cpu": lmx_sd_cpu.evaluate, the documented CPU float32 path
  (protocol arena.lmx-sd14-excess-rgb/1+cpu-float32; not comparable with GPU
  scores).

LMX_SD_PYTHON names the interpreter of the pinned runtime (default: the
current interpreter); LMX_SD_ASSETS_DIR names the verified asset directory
(see scripts/prepare_lmx_sd.py). Both protocols score the full 512 x 512 image
with the upstream excess-colour sum; this adapter adds no scoring of its own.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from . import runtime

ENTRY = {"cuda": "lmx_sd", "cpu": "lmx_sd_cpu"}
LIB = Path(__file__).resolve().parents[1]


def evaluate(program_path, channel, *, timeout=590):
    device = os.environ.get("LMX_SD_DEVICE", "cuda")
    if device not in ENTRY:
        return runtime.failure(f"LMX_SD_DEVICE must be one of {sorted(ENTRY)}", "maximize")
    python = os.environ.get("LMX_SD_PYTHON") or sys.executable
    adapter = {"fresh_interpreter": True, "device": device, "python": python}
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from autoresearch_suite import lmx_sd_suite; "
            "raise SystemExit(lmx_sd_suite.main(sys.argv[2:]))")
    process = subprocess.Popen([python, "-I", "-c", code, str(LIB), device, str(Path(program_path).resolve()), channel],
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        return runtime.failure(f"LMX evaluation exceeded {timeout} s", "maximize", adapter=adapter)
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        process.wait()
    try:
        result = json.loads(stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return runtime.failure(f"LMX evaluation process ended without a result (exit {process.returncode}): "
                               f"{stderr.strip()[-1500:]}", "maximize", adapter=adapter)
    if not isinstance(result, dict) or "combined_score" not in result:
        return runtime.failure("LMX evaluation process returned a malformed result", "maximize", adapter=adapter)
    result["adapter"] = adapter
    return result


def main(argv):
    """Child entry: evaluate in this fresh interpreter and print one JSON line on the original stdout."""
    device, program_path, channel = argv
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # library output must not corrupt the result line
    import importlib
    module = importlib.import_module(f"autoresearch_suite.{ENTRY[device]}")
    result = module.evaluate(program_path, channel)
    out.write(json.dumps(result, allow_nan=False, default=str) + "\n")
    out.flush()
    return 0
