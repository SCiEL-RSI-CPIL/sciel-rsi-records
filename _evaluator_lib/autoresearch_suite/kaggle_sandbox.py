"""Run a candidate's ``fit_predict`` in a child process that cannot see held-out labels.

``run_fit_predict(program_path, job)`` starts ``kaggle_worker.py`` with a clean environment (4 BLAS/OpenMP
threads, ``PYTHONHASHSEED=0``), an empty temporary working directory, a memory limit (resident-set
polling) and a wall-clock budget, and returns the candidate's predictions as float64 arrays.

Isolation of held-out labels:

* the job names only public input files (training data with labels, test inputs without labels);
  the label files of every task live in ``<data_dir>/<task>/private``;
* on macOS the child runs under ``sandbox-exec`` with a profile that denies reading the whole data
  directory except the task's public directory (and the raw download cache), denies writes outside
  the working directory and denies network access; this is enforced by the kernel and also covers
  native readers;
* everywhere, an audit hook in the child refuses Python-level reads outside the Python installation,
  the public directory and the working directory, writes outside the working directory, sockets and
  child processes.

Residual risks (documented in the task notes): the shared evaluator template imports the candidate
module once in the evaluator process before scoring, so module-level code runs unsandboxed there;
on systems without ``sandbox-exec`` deliberately hostile native code (ctypes, native file readers)
can bypass the audit hook. The budget clock starts when the child reports that the inputs are loaded
and the candidate module is executed; the child is killed ``GRACE_S`` seconds after the budget.
"""
from __future__ import annotations

import json
import os
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from .runtime import CandidateError

HEADER = struct.Struct(">Q")
WORKER = Path(__file__).resolve().with_name("kaggle_worker.py")
GRACE_S = 15.0
LOAD_LIMIT_S = 120.0
THREADS = 4
SANDBOX_EXEC = "/usr/bin/sandbox-exec"


def _write_frame(fd, message):
    payload = json.dumps(message, allow_nan=False, separators=(",", ":")).encode("utf-8")
    view = memoryview(HEADER.pack(len(payload)) + payload)
    while view:
        view = view[os.write(fd, view):]


class _Reader:
    def __init__(self, fd):
        self.fd, self.buffer = fd, bytearray()

    def feed(self):
        chunk = os.read(self.fd, 1 << 16)
        self.buffer += chunk
        return bool(chunk)

    def frame(self):
        if len(self.buffer) < HEADER.size:
            return None
        (size,) = HEADER.unpack(bytes(self.buffer[:HEADER.size]))
        if size > (1 << 20):
            raise CandidateError("sandboxed child sent an oversized message")
        if len(self.buffer) < HEADER.size + size:
            return None
        payload = bytes(self.buffer[HEADER.size:HEADER.size + size])
        del self.buffer[:HEADER.size + size]
        return json.loads(payload.decode("utf-8"))


def _rss_mb(pid):
    try:
        import psutil
        process = psutil.Process(pid)
        return sum(p.memory_info().rss for p in [process, *process.children(recursive=True)]) / (1 << 20)
    except Exception:  # noqa: BLE001 - psutil missing or process gone
        return 0.0


def _profile(deny_read, allow_read, workdir):
    def quoted(path):
        return json.dumps(os.path.realpath(path))
    rules = ["(version 1)", "(allow default)", "(deny network*)"]
    rules += [f"(deny file-read* (subpath {quoted(p)}))" for p in deny_read if Path(p).exists()]
    rules += [f"(allow file-read* (subpath {quoted(p)}))" for p in allow_read]
    rules += ["(deny file-write*)", f"(allow file-write* (subpath {quoted(workdir)}) (literal \"/dev/null\") (literal \"/dev/tty\"))"]
    return "".join(rules)


def _drain(stream, sink, limit=6000):
    for chunk in iter(lambda: stream.read(4096), b""):
        sink.append(chunk)
        while sum(map(len, sink)) > limit and len(sink) > 1:
            sink.pop(0)


def run_fit_predict(program_path, job, *, budget_s, deny_read, allow_read, memory_mb=3500, output="array"):
    """Run ``fit_predict`` from ``program_path`` on the job's public inputs; return a list of float64 arrays.

    ``job`` holds the worker's input specs (``train``, ``test``); ``deny_read`` lists directories the child
    must not read (the data root, raw caches); ``allow_read`` lists the public input directories.
    """
    source = Path(program_path).read_text(encoding="utf-8")
    workdir = os.path.realpath(tempfile.mkdtemp(prefix="artask-kaggle-"))
    env = {"PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "PATH": "/usr/bin:/bin",
           "HOME": workdir, "TMPDIR": workdir, "MPLCONFIGDIR": workdir, "OMP_NUM_THREADS": str(THREADS),
           "MKL_NUM_THREADS": str(THREADS), "OPENBLAS_NUM_THREADS": str(THREADS), "VECLIB_MAXIMUM_THREADS": str(THREADS),
           "NUMEXPR_MAX_THREADS": str(THREADS), "KMP_DUPLICATE_LIB_OK": "TRUE"}
    command = [sys.executable, "-s", str(WORKER)]
    sandboxed = os.path.exists(SANDBOX_EXEC) and sys.platform == "darwin"
    job_r, job_w = os.pipe()
    out_r, out_w = os.pipe()
    process, stderr_tail, drain = None, [], None
    started, phase = time.monotonic(), "load"
    try:
        argv = command + [str(job_r), str(out_w)]
        if sandboxed:
            argv = [SANDBOX_EXEC, "-p", _profile(deny_read, allow_read, workdir)] + argv
        process = subprocess.Popen(argv, pass_fds=(job_r, out_w), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.PIPE, cwd=workdir, env=env, start_new_session=True, close_fds=True)
        os.close(job_r)
        os.close(out_w)
        job_r = out_w = None
        drain = threading.Thread(target=_drain, args=(process.stderr, stderr_tail), daemon=True)
        drain.start()
        _write_frame(job_w, {**job, "source": source, "filename": Path(program_path).name, "budget_s": float(budget_s),
                             "threads": THREADS, "allow_read": [os.path.realpath(p) for p in allow_read], "output": output})
        reader, deadline = _Reader(out_r), started + LOAD_LIMIT_S
        budget_started = None
        while True:
            message = reader.frame()
            if message is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if phase == "load":
                        raise CandidateError(f"loading the inputs and the candidate module took more than {LOAD_LIMIT_S:.0f} s")
                    raise CandidateError(f"fit_predict exceeded the time budget of {budget_s:.0f} s (killed after {budget_s + GRACE_S:.0f} s)")
                ready, _, _ = select.select([out_r], [], [], min(remaining, 0.2))
                if memory_mb and _rss_mb(process.pid) > memory_mb:
                    raise CandidateError(f"fit_predict exceeded the {memory_mb} MB memory limit")
                if ready and not reader.feed():
                    process.wait(timeout=10)
                    tail = b"".join(stderr_tail).decode("utf-8", "replace").strip().splitlines()[-3:]
                    raise CandidateError(f"sandboxed child ended without a result (exit status {process.returncode}): {' | '.join(tail)}"[:1500])
                continue
            if message.get("type") == "ready":
                phase, budget_started = "fit", time.monotonic()
                deadline = budget_started + budget_s + GRACE_S
                continue
            if message.get("type") != "result":
                raise CandidateError("sandboxed child sent an unknown message")
            if not message.get("ok"):
                last = str(message.get("traceback", "")).strip().splitlines()[-1:] or [""]
                detail = f" ({last[0]})" if last[0] and last[0] not in str(message.get("error")) else ""
                raise CandidateError(f"fit_predict failed in the sandbox: {message.get('error')}{detail}"[:2000])
            path = Path(message["path"]).resolve()
            if path.parent != Path(workdir) or not path.is_file():
                raise CandidateError("sandboxed child reported an unexpected output path")
            with np.load(path, allow_pickle=False) as data:
                arrays = [np.asarray(data[f"a{i}"], dtype=np.float64) for i in range(len(data.files))]
            fit_seconds = time.monotonic() - budget_started if budget_started else None
            return arrays, {"fit_predict_seconds": round(fit_seconds or 0.0, 3), "load_seconds": round((budget_started or started) - started, 3),
                            "os_sandbox": "sandbox-exec" if sandboxed else "audit-hook-only"}
    finally:
        for fd in (job_r, job_w, out_r, out_w):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if process is not None:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, 9)
                except OSError:
                    pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            if drain is not None:
                drain.join(timeout=5)
            if process.stderr is not None:
                process.stderr.close()
        shutil.rmtree(workdir, ignore_errors=True)
