"""Frontier-CS algorithmic problem 0, "Pack the Polyominoes (Reflections Allowed)" (package or_csp).

The CORAL example examples/frontier_cs_algo/0 delegates grading to the
Frontier-CS judge (a go-judge Docker service). This module runs the same
ingredients locally from github.com/FrontierCS/Frontier-CS at commit
e6ef46eb4848d99c3c88505d0084284b291bba76 (MIT): the 70 test inputs of
algorithmic/problems/0/testdata and the unchanged testlib checker chk.cc
(compiled with GNU g++). The candidate's C++ program is compiled like the judge
compiles C++17 (``g++ -O2 -pipe -std=gnu++17``; ``-static -s`` are dropped
because macOS cannot link statically) and run per case with a 2 s CPU limit,
a 4 s wall-clock limit and a 256 MiB memory limit. A case's score is the
``Ratio:`` the checker reports when it accepts the output (total cells / W x H),
0 otherwise; the problem score is the mean ratio x 100, as in the judge engine
(algorithmic/judge/src/judge_engine.js).
"""
from __future__ import annotations

import concurrent.futures
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from .runtime import CandidateError

DATA = Path(__file__).resolve().parents[1] / "data" / "or_csp" / "frontier_cs_0"
CPP_FLAGS = ["-O2", "-pipe", "-std=gnu++17"]
RATIO = re.compile(r"Ratio: ([\d.]+)")
# Launcher: run the solution in a fresh grandchild with resource limits (no Python preexec_fn, safe with threads) and
# write that grandchild's own exit status and usage to a report file. Linux keeps a process's peak RSS across exec,
# so the usage of a process forked from the evaluator would include the evaluator's memory; the grandchild is forked
# from this small launcher instead.
RUNNER_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/time.h>
#include <sys/wait.h>
static void cap(int what, rlim_t soft, rlim_t hard) {
    struct rlimit old, lim;
    if (getrlimit(what, &old) != 0) return;
    if (old.rlim_max != RLIM_INFINITY && hard > old.rlim_max) hard = old.rlim_max;
    if (soft > hard) soft = hard;
    lim.rlim_cur = soft; lim.rlim_max = hard;
    setrlimit(what, &lim);
}
int main(int argc, char **argv) {
    if (argc < 6) return 125;
    rlim_t cpu = (rlim_t)atol(argv[1]), mem = (rlim_t)atoll(argv[2]), out = (rlim_t)atoll(argv[3]);
    const char *report = argv[4];
    pid_t pid = fork();
    if (pid < 0) return 125;
    if (pid == 0) {
        cap(RLIMIT_CPU, cpu, cpu + 1);
        cap(RLIMIT_FSIZE, out, out);
        cap(RLIMIT_STACK, mem, mem);
#ifdef __linux__
        cap(RLIMIT_AS, mem, mem);
#endif
        execv(argv[5], argv + 5);
        _exit(126);
    }
    int status = 0;
    struct rusage usage;
    if (wait4(pid, &status, 0, &usage) < 0) return 125;
    FILE *file = fopen(report, "w");
    if (!file) return 125;
    fprintf(file, "%d %d %ld.%06ld %ld.%06ld %ld\n", WIFEXITED(status) ? WEXITSTATUS(status) : -1,
            WIFSIGNALED(status) ? WTERMSIG(status) : 0, (long)usage.ru_utime.tv_sec, (long)usage.ru_utime.tv_usec,
            (long)usage.ru_stime.tv_sec, (long)usage.ru_stime.tv_usec, (long)usage.ru_maxrss);
    fclose(file);
    return 0;
}
"""


def find_gnu_compiler():
    """A GNU g++ (bits/stdc++.h needs libstdc++); Apple's g++ is clang and is skipped."""
    names = [f"g++-{v}" for v in range(20, 9, -1)] + ["g++"]
    for name in names:
        path = shutil.which(name) or (f"/opt/homebrew/bin/{name}" if Path(f"/opt/homebrew/bin/{name}").exists() else None)
        if not path:
            continue
        try:
            banner = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        if "Free Software Foundation" in banner:
            return path
    raise RuntimeError("no GNU g++ found (on macOS install Homebrew gcc, which provides g++-NN)")


def compile_cpp(compiler, source_path, binary, *, timeout=120, extra=()):
    proc = subprocess.run([compiler, *CPP_FLAGS, *extra, "-o", str(binary), str(source_path)], capture_output=True, text=True, timeout=timeout)
    return proc.returncode == 0, (proc.stderr or proc.stdout)[-1500:]


def run_case(runner, binary, case_in, out_path, cpu_s, wall_s, memory_bytes, output_bytes=128 << 20):
    """Run one case; returns (status, cpu_seconds, max_rss_bytes) of the solution process itself."""
    report = Path(str(out_path) + ".usage")
    report.unlink(missing_ok=True)
    with open(case_in, "rb") as stdin, open(out_path, "wb") as stdout:
        proc = subprocess.Popen([str(runner), str(int(cpu_s)), str(memory_bytes), str(output_bytes), str(report), str(binary)],
                                stdin=stdin, stdout=stdout, stderr=subprocess.DEVNULL, start_new_session=True)
        killed = threading.Event()

        def kill():
            killed.set()
            try:
                os.killpg(proc.pid, signal.SIGKILL)  # the launcher and the solution share this new session
            except ProcessLookupError:
                pass

        timer = threading.Timer(wall_s, kill)
        timer.start()
        try:
            proc.wait()
        finally:
            timer.cancel()
    try:
        code, sig, utime, stime, maxrss = report.read_text().split()
        code, sig, cpu, maxrss = int(code), int(sig), float(utime) + float(stime), int(maxrss)
    except (OSError, ValueError):
        return ("time_limit_exceeded" if killed.is_set() else "runtime_error"), 0.0, 0
    finally:
        report.unlink(missing_ok=True)
    rss = maxrss if sys.platform == "darwin" else maxrss * 1024
    if killed.is_set() or cpu > cpu_s or sig in (signal.SIGKILL, signal.SIGXCPU):
        return "time_limit_exceeded", cpu, rss
    if rss > memory_bytes:
        return "memory_limit_exceeded", cpu, rss
    if sig or code != 0:
        return "runtime_error", cpu, rss
    return "ran", cpu, rss


def check_case(checker, case_in, out_path, case_ans):
    proc = subprocess.run([str(checker), str(case_in), str(out_path), str(case_ans)], capture_output=True, text=True, timeout=60)
    message = (proc.stdout or "") + "\n" + (proc.stderr or "")
    match = RATIO.search(message) if proc.returncode in (0, 7) else None
    return (float(match.group(1)) if match else 0.0), message.strip()[:300]


def polyomino_score(module, params, data_dir=None):
    """Mean checker ratio x 100 over the test cases (maximize)."""
    source = getattr(module, "SOLUTION_CPP", None)
    if not isinstance(source, str) or "main" not in source:
        raise CandidateError("candidate must define SOLUTION_CPP, the C++17 source of a complete program")
    data = Path(data_dir or DATA)
    cases = sorted((p for p in data.glob("*.in")), key=lambda p: int(p.stem))
    if len(cases) != int(params["n_cases"]):
        raise FileNotFoundError(f"expected {params['n_cases']} cases in {data}; run scripts/prepare_or_csp.py")
    compiler = find_gnu_compiler()
    with tempfile.TemporaryDirectory(prefix="or_csp_frontier_") as tmp:
        tmp = Path(tmp)
        (tmp / "solution.cpp").write_text(source)
        ok, log = compile_cpp(compiler, tmp / "solution.cpp", tmp / "solution")
        if not ok:
            raise CandidateError("compilation failed: " + log)
        (tmp / "runner.c").write_text(RUNNER_C)
        if subprocess.run([compiler, "-x", "c", "-O2", "-o", str(tmp / "runner"), str(tmp / "runner.c")], capture_output=True).returncode:
            raise RuntimeError("could not build the case launcher")
        (tmp / "placeholder.ans").write_text("zzz\n")  # every testdata/*.ans holds this placeholder; chk.cc never reads it
        shutil.copy(data / "testlib.h", tmp / "testlib.h")
        shutil.copy(data / "chk.cc", tmp / "chk.cc")
        ok, log = compile_cpp(compiler, tmp / "chk.cc", tmp / "chk", extra=("-I", str(tmp)))
        if not ok:
            raise RuntimeError("could not build the official checker: " + log)

        def one(case):
            out = tmp / f"{case.stem}.out"
            status, cpu, rss = run_case(tmp / "runner", tmp / "solution", case, out, float(params["time_limit_s"]),
                                        2.0 * float(params["time_limit_s"]), int(params["memory_mb"]) << 20)
            ratio, message = 0.0, ""
            if status == "ran":
                ratio, message = check_case(tmp / "chk", case, out, tmp / "placeholder.ans")
                status = "accepted" if ratio > 0 else "rejected"
            out.unlink(missing_ok=True)
            return {"case": int(case.stem), "status": status, "ratio": ratio, "cpu_seconds": round(cpu, 3),
                    "max_rss_mb": round(rss / 2 ** 20, 1), "checker": message[:200]}

        workers = max(1, min(int(params.get("workers", 4)), os.cpu_count() or 1))
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(one, cases))
    score = 100.0 * sum(r["ratio"] for r in rows) / len(rows)
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return score, {"cases": rows, "status_counts": counts, "compiler": compiler, "flags": " ".join(CPP_FLAGS)}
