"""Import/file policy and sandboxed execution of l2o candidates.

The l2o tasks measure optimiser design. Before this module, ``solve`` ran inside the evaluator
process and could call the very solvers that compute the references (HiGHS, Clarabel/cvxpy,
SLSQP), or ``numpy.linalg.solve`` for the PageRank equations, and reach gap 0 without designing
anything. Now every ``solve(problem, time_limit)`` call runs in a fresh child process
(``l2o_worker.py``) that receives only the instance. Two layers enforce the policy:

* a static check of the candidate source (``static_violations``) before anything is run in the
  child: imports must be the standard library (minus the modules in ``STDLIB_DENIED``), numpy or
  ``autoresearch_suite.l2o``; dynamic-import and introspection escapes are refused; string
  constants naming a forbidden package are refused; for PageRank the NumPy factorisation entry
  points in ``PAGERANK_LINALG`` are refused;
* the child's runtime policy (meta-path finder, ``import`` audit event, file reads limited to numpy
  and the standard library, no processes or sockets, PageRank linear-algebra stubs).

Any recorded runtime violation rejects the candidate even when the candidate caught the error.
Each call is timed between the child's ``start`` and ``result`` frames (the larger of the parent's
and the child's clock), so the time limit covers the candidate's module code and ``solve`` but not
interpreter start-up. This is defence in
depth for honest program search, not a boundary against deliberately hostile native code; the
shared evaluator template still imports the candidate once in the evaluator process (module-level
code runs there), which the static check limits but cannot sandbox.
"""
from __future__ import annotations

import ast
import base64
import json
import math
import os
import select
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from .runtime import CandidateError
from .software_sandbox import HEADER, _drain, _rss_mb, _write_frame

WORKER = Path(__file__).resolve().with_name("l2o_worker.py")
PUBLIC = Path(__file__).resolve().with_name("l2o_public.py")
MAX_FRAME = 16 << 20
STARTUP_SECONDS = 60.0   # allowance for interpreter and NumPy start-up before the ``start`` frame
OVERRUN_SECONDS = 2.0    # kill this long after the eligibility limit (1.5 * time_limit) has passed
MEMORY_MB = 3000
HELPERS = frozenset(("objective", "violation", "scipy_constraints", "FEAS_TOL"))

# Packages refused by name (reason in the value). Everything else outside the standard library and
# numpy is refused as well (allowlist); these are named so that refusals are explicit and recorded.
FORBIDDEN = {
    "scipy": "scipy.optimize (HiGHS linprog/milp, SLSQP and the other minimisers; the references use HiGHS and SLSQP) and the scipy.linalg / scipy.sparse.linalg solvers",
    "cvxpy": "convex modelling layer of the convex reference", "clarabel": "conic interior-point solver of the convex reference",
    "highspy": "HiGHS LP/MILP solver of the LP and MILP references", "ortools": "LP, MILP and CP-SAT solvers",
    "cpmpy": "constraint modelling on OR-Tools", "pulp": "LP/MILP modelling with bundled CBC", "pyomo": "optimisation modelling",
    "gurobipy": "LP/QP/MILP solver", "mosek": "conic solver", "cplex": "LP/QP/MILP solver", "docplex": "CPLEX modelling",
    "xpress": "LP/MILP solver", "pyscipopt": "SCIP MILP solver", "mip": "Python-MIP (CBC)", "swiglpk": "GLPK", "cylp": "CLP/CBC",
    "osqp": "ADMM QP solver", "qdldl": "KKT factorisation of OSQP", "scs": "conic splitting solver", "ecos": "conic interior-point solver",
    "quadprog": "QP solver", "cvxopt": "cone and QP solvers", "qpsolvers": "QP solver front end", "proxsuite": "QP solver",
    "piqp": "QP solver", "daqp": "QP solver", "cyipopt": "IPOPT", "ipopt": "IPOPT", "casadi": "nonlinear optimisation (IPOPT)",
    "gekko": "nonlinear and MILP solvers", "nlopt": "nonlinear optimisers", "z3": "SMT solver with an optimisation engine",
    "sklearn": "estimators built on least-squares, coordinate-descent and QP solvers", "statsmodels": "scipy-based optimisers",
    "torch": "torch.linalg solvers and torch.optim", "jax": "jax.numpy.linalg / jax.scipy solvers", "jaxlib": "JAX runtime",
    "jaxopt": "optimisers", "optax": "optimisers", "flax": "JAX training stack", "tensorflow": "linear-algebra solvers and optimisers",
    "mlx": "mlx.core.linalg solvers", "cupy": "GPU linear algebra", "numba": "compiled numpy.linalg calls would bypass the PageRank restriction",
    "sympy": "linear-system solvers and a simplex LP solver", "mpmath": "lu_solve/qr_solve and root finders",
    "networkx": "PageRank and combinatorial algorithms (vertex cover, independent set, matching)",
}
# Standard-library modules that give process, network, foreign-function, import-machinery,
# serialized-code or garbage-collector access (refused statically; most of them also at run time).
STDLIB_DENIED = frozenset((
    "ctypes", "_ctypes", "subprocess", "_posixsubprocess", "multiprocessing", "_multiprocessing", "socket", "_socket", "ssl",
    "_ssl", "select", "selectors", "asyncio", "importlib", "imp", "pkgutil", "zipimport", "runpy", "code", "codeop", "gc", "pty",
    "mmap", "sqlite3", "_sqlite3", "urllib.request", "http.client", "http.server", "ftplib", "smtplib", "imaplib", "poplib",
    "nntplib", "telnetlib", "xmlrpc.client", "xmlrpc.server", "socketserver", "webbrowser", "_xxsubinterpreters", "_interpreters", "_xxinterpchannels", "_interpchannels", "_interpqueues",
    "_testcapi", "_testinternalcapi", "_testmultiphase", "_testsinglephase", "_testbuffer", "_testimportmultiple", "_testclinic",
    "builtins", "marshal", "_frozen_importlib", "_frozen_importlib_external", "_imp",
))
NUMPY_DENIED = frozenset(("numpy.f2py", "numpy.distutils", "numpy.ctypeslib", "numpy.linalg._umath_linalg", "numpy.linalg.lapack_lite"))
# PageRank: NumPy entry points that factorise a matrix or solve a linear system (each would give the
# stationary vector directly, e.g. Cramer's rule through det); they and every gufunc of
# numpy.linalg._umath_linalg are refused. Matrix products, matrix_power, norms of vectors and
# elementwise arithmetic stay available.
PAGERANK_LINALG = ("solve", "lstsq", "inv", "pinv", "tensorsolve", "tensorinv", "eig", "eigh", "eigvals", "eigvalsh", "svd",
                   "svdvals", "qr", "cholesky", "det", "slogdet")
DENIED_CALL_NAMES = frozenset(("__import__", "exec", "eval", "compile", "open", "breakpoint", "__builtins__", "__loader__", "__spec__"))
DENIED_ATTRIBUTES = frozenset(("__import__", "__builtins__", "__loader__", "__spec__", "__subclasses__", "__globals__", "__code__",
                               "__closure__", "f_globals", "f_locals", "f_back", "f_builtins", "tb_frame", "gi_frame", "cr_frame",
                               "_umath_linalg", "lapack_lite"))

POLICY_TEXT = ("Import policy (checked statically and enforced at import time in the separate process that runs solve): imports are "
               "limited to numpy (without numpy.f2py, numpy.distutils, numpy.ctypeslib and numpy.linalg's private _umath_linalg and "
               "lapack_lite), the Python standard library without " + ", ".join(sorted(n for n in STDLIB_DENIED if not n.startswith("_")))
               + ", concurrent.futures.process and their private underscore counterparts, and `from autoresearch_suite import l2o` "
               "for l2o.objective and l2o.violation; every other package is refused, in particular scipy (all of it), cvxpy, clarabel, "
               "highspy, osqp, scs, ecos, ortools, pulp, pyomo, gurobipy, mosek, cplex, quadprog, cvxopt, sklearn, torch, jax, sympy, "
               "mpmath, networkx and numba. The names open, exec, eval, compile, __import__, breakpoint and __builtins__ and "
               "introspection attributes (__subclasses__, __globals__, __code__, __closure__, frame attributes) are refused; files "
               "cannot be read or listed, processes and sockets cannot be created, and the evaluator's reference is not reachable")
PAGERANK_POLICY_TEXT = ("; in addition numpy.linalg.solve, lstsq, inv, pinv, tensorsolve, tensorinv, eig, eigh, eigvals, eigvalsh, svd, "
                        "svdvals, qr, cholesky, det and slogdet (and NumPy functions built on them) are unavailable, while array "
                        "arithmetic, matrix products and elementwise operations stay available")


def _stdlib_names():
    return frozenset(getattr(sys, "stdlib_module_names", ())) | frozenset(sys.builtin_module_names)


def _module_violation(name, stdlib):
    top = name.partition(".")[0]
    if top in FORBIDDEN:
        return f"import of {name} is forbidden ({FORBIDDEN[top]})"
    if top == "numpy":
        return f"import of {name} is not allowed" if name in NUMPY_DENIED or name.startswith("numpy.f2py.") else None
    if top == "autoresearch_suite":
        return None if name in ("autoresearch_suite", "autoresearch_suite.l2o") else f"import of {name} is not allowed (only autoresearch_suite.l2o)"
    if top in stdlib:
        denied = top in STDLIB_DENIED or name.startswith("concurrent.futures.process") or any(
            name == item or name.startswith(item + ".") for item in STDLIB_DENIED if "." in item)
        return f"import of {name} is not allowed (process, network, ctypes, import-machinery or gc access)" if denied else None
    return f"import of {name} is not allowed (only the Python standard library and numpy)"


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def static_violations(source, kind):
    """Policy violations visible in the candidate source (empty list when it passes)."""
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [f"syntax error: {error}"]
    stdlib, pagerank, found = _stdlib_names(), kind == "pagerank_lp", []
    linalg_aliases, l2o_aliases = {"numpy.linalg", "np.linalg"}, {"autoresearch_suite.l2o"}
    for node in ast.walk(tree):  # first pass: names bound to numpy.linalg or autoresearch_suite.l2o
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname and alias.name == "numpy.linalg":
                    linalg_aliases.add(alias.asname)
                if alias.asname and alias.name == "autoresearch_suite.l2o":
                    l2o_aliases.add(alias.asname)
                if alias.name == "numpy" and alias.asname:
                    linalg_aliases.add(alias.asname + ".linalg")
        elif isinstance(node, ast.ImportFrom) and not node.level:
            for alias in node.names:
                if node.module == "numpy" and alias.name == "linalg":
                    linalg_aliases.add(alias.asname or "linalg")
                if node.module == "autoresearch_suite" and alias.name == "l2o":
                    l2o_aliases.add(alias.asname or "l2o")
        elif isinstance(node, ast.Assign) and isinstance(node.value, (ast.Attribute, ast.Name)):
            target = _dotted(node.value)
            for item in node.targets:
                if isinstance(item, ast.Name) and target and (target.endswith(".linalg") or target in linalg_aliases):
                    linalg_aliases.add(item.id)
                if isinstance(item, ast.Name) and target in l2o_aliases:
                    l2o_aliases.add(item.id)
    forbidden_strings = set(FORBIDDEN) | ({"_umath_linalg", "lapack_lite"} if pagerank else set())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [v for v in (_module_violation(a.name, stdlib) for a in node.names) if v]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                found.append("relative imports are not allowed")
                continue
            module = node.module or ""
            problem = _module_violation(module, stdlib)
            if problem:
                found.append(problem)
                continue
            for alias in node.names:
                full = f"{module}.{alias.name}"
                problem = _module_violation(full, stdlib) if module.partition(".")[0] != "autoresearch_suite" else None
                if module == "autoresearch_suite" and alias.name != "l2o":
                    problem = f"import of {full} is not allowed (only autoresearch_suite.l2o)"
                if module == "autoresearch_suite.l2o" and alias.name not in HELPERS and alias.name != "*":
                    problem = f"{full} is not part of the candidate API (objective, violation, scipy_constraints, FEAS_TOL)"
                if pagerank and module == "numpy.linalg" and (alias.name in PAGERANK_LINALG or alias.name == "*"):
                    problem = f"numpy.linalg.{alias.name} is not available in the PageRank task"
                if problem:
                    found.append(problem)
        elif isinstance(node, ast.Name) and node.id in DENIED_CALL_NAMES:
            found.append(f"use of {node.id} is not allowed")
        elif isinstance(node, ast.Attribute):
            owner = _dotted(node.value)
            if node.attr in DENIED_ATTRIBUTES:
                found.append(f"attribute {node.attr} is not allowed")
            elif pagerank and node.attr in PAGERANK_LINALG and owner and (owner in linalg_aliases or owner.endswith(".linalg")):
                found.append(f"numpy.linalg.{node.attr} is not available in the PageRank task")
            elif owner in l2o_aliases and node.attr not in HELPERS:
                found.append(f"l2o.{node.attr} is not part of the candidate API (objective, violation, scipy_constraints, FEAS_TOL)")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value.strip()  # e.g. __import__-free dynamic imports such as sys.modules["scipy.optimize"]
            if " " not in text and text.partition(".")[0] in forbidden_strings and ("." in text or len(text) >= 5):
                found.append(f"string {text!r} names a forbidden module")
        elif pagerank and isinstance(node, ast.Call) and _dotted(node.func) in ("getattr", "builtins.getattr"):
            names = [a.value for a in node.args[1:2] if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            if names and names[0] in PAGERANK_LINALG:
                found.append(f"getattr(..., {names[0]!r}) is not allowed in the PageRank task")
    return list(dict.fromkeys(found))


def check_source(source, kind):
    found = static_violations(source, kind)
    if found:
        raise CandidateError("l2o import policy (static check): " + "; ".join(found[:6]) + (f"; and {len(found) - 6} more" if len(found) > 6 else ""))


def encode(value):
    """Instance objects -> JSON transport form (arrays as exact byte buffers, tuples marked)."""
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf":
            raise TypeError(f"cannot transport arrays of dtype {value.dtype}")
        array = np.ascontiguousarray(value)
        return {"__nd__": base64.b64encode(array.tobytes()).decode("ascii"), "dtype": array.dtype.str, "shape": list(array.shape)}
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else {"__float__": repr(float(value))}
    if isinstance(value, dict):
        return {str(key): encode(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return {"__tuple__": [encode(item) for item in value]}
    if isinstance(value, list):
        return [encode(item) for item in value]
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"cannot transport {type(value).__name__}")


def child_policy(kind):
    import numpy
    stdlib = _stdlib_names()
    paths = sysconfig.get_paths()
    stdlib_roots = sorted({os.path.realpath(p).rstrip(os.sep) + os.sep for p in (paths.get("stdlib"), paths.get("platstdlib")) if p})
    pagerank = kind == "pagerank_lp"
    dotted = {name for name in STDLIB_DENIED if "." in name}
    return {"allowed_tops": sorted((stdlib - STDLIB_DENIED) | {"numpy"}), "forbidden_tops": sorted(FORBIDDEN),
            "denied_names": sorted(NUMPY_DENIED | dotted | {"concurrent.futures.process"}),
            "denied_prefixes": ["numpy.f2py.", "numpy.distutils."] + (["numpy.linalg."] if pagerank else []),
            "priority_roots": [os.path.realpath(os.path.dirname(numpy.__file__)).rstrip(os.sep) + os.sep],
            "stdlib_roots": stdlib_roots, "linalg_blocked": list(PAGERANK_LINALG) if pagerank else []}


class _Reader:
    def __init__(self, fd):
        self.fd, self.buffer = fd, bytearray()

    def feed(self):
        chunk = os.read(self.fd, 1 << 20)
        self.buffer += chunk
        return bool(chunk)

    def frame(self):
        if len(self.buffer) < HEADER.size:
            return None
        (size,) = HEADER.unpack(bytes(self.buffer[:HEADER.size]))
        if size > MAX_FRAME:
            raise CandidateError(f"sandboxed solve sent a message of {size} bytes (limit {MAX_FRAME})")
        if len(self.buffer) < HEADER.size + size:
            return None
        payload = bytes(self.buffer[HEADER.size:HEADER.size + size])
        del self.buffer[:HEADER.size + size]
        try:
            message = json.loads(payload.decode("utf-8"))
        except ValueError as error:
            raise CandidateError(f"sandboxed solve sent a malformed message: {error}") from None
        if not isinstance(message, dict):
            raise CandidateError("sandboxed solve sent a malformed message")
        return message


def _decode_vector(value):
    try:
        raw = base64.b64decode(value["__nd__"], validate=True)
        if np.dtype(value["dtype"]) != np.float64:
            raise ValueError("not float64")
        return np.frombuffer(raw, dtype=np.float64).reshape([int(n) for n in value["shape"]]).copy()
    except (TypeError, ValueError, KeyError) as error:
        raise CandidateError(f"malformed solution vector from the sandboxed solve ({error})") from None


class Runner:
    """Runs a candidate module's ``solve`` on one instance per child process.

    ``Runner(module, kind)(problem, time_limit)`` returns ``(x, seconds, info)``: ``x`` the returned
    vector (float64, any shape) or ``None`` when the call was stopped after the time allowance,
    ``seconds`` the parent-measured duration of the candidate's code, ``info`` diagnostics.
    """

    def __init__(self, module, kind):
        if not callable(getattr(module, "solve", None)):
            raise CandidateError("candidate must define solve(problem, time_limit)")
        path = getattr(module, "__file__", None)
        if not path or not Path(path).is_file():
            raise CandidateError("candidate module has no source file")
        self.source, self.filename, self.kind = Path(path).read_text(encoding="utf-8"), Path(path).name, kind
        check_source(self.source, kind)
        self.policy, self.helpers = child_policy(kind), PUBLIC.read_text(encoding="utf-8")

    def __call__(self, problem, time_limit):
        allowance = 1.5 * float(time_limit)
        job = {"source": self.source, "filename": self.filename, "helpers": self.helpers, "problem": encode(problem),
               "time_limit": float(time_limit), "policy": self.policy, "max_size": 16 * int(problem["n"]) + 16,
               "limits": {"cpu_seconds": int(math.ceil(STARTUP_SECONDS + allowance + OVERRUN_SECONDS)), "memory_mb": MEMORY_MB}}
        message, seconds, stopped = self._execute(job, allowance)
        if stopped:
            return None, seconds, {"timed_out": True}
        violations = [str(v) for v in message.get("violations") or []]
        if violations:
            raise CandidateError("l2o import policy (sandbox): " + "; ".join(dict.fromkeys(violations[:6])))
        if not message.get("ok"):
            if message.get("kind") == "output":
                raise CandidateError(f"solve must return a numeric vector ({message.get('error')})")
            raise CandidateError(f"solve raised {message.get('error')}")
        child = message.get("elapsed")
        child = float(child) if isinstance(child, (int, float)) and math.isfinite(child) and child >= 0 else 0.0
        # The parent's clock bounds a tampered child report from below; the child's clock covers the case
        # where both frames reached a descheduled parent together.
        return _decode_vector(message.get("x")), max(seconds, child), {"parent_seconds": round(seconds, 4), "child_seconds": round(child, 4)}

    def _execute(self, job, allowance):
        """Run the job; returns (result message, seconds after the start frame, stopped_for_time)."""
        workdir = os.path.realpath(tempfile.mkdtemp(prefix="artask-l2o-"))
        env = {"PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "PATH": "/usr/bin:/bin",
               "HOME": workdir, "TMPDIR": workdir, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "VECLIB_MAXIMUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
        job_r, job_w = os.pipe()
        out_r, out_w = os.pipe()
        process = drain = None
        stderr_tail = []
        try:
            process = subprocess.Popen([sys.executable, "-s", str(WORKER), str(job_r), str(out_w)], pass_fds=(job_r, out_w),
                                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd=workdir,
                                       env=env, start_new_session=True, close_fds=True)
            os.close(job_r)
            os.close(out_w)
            job_r = out_w = None
            drain = threading.Thread(target=_drain, args=(process.stderr, stderr_tail), daemon=True)
            drain.start()
            _write_frame(job_w, job)
            reader, started = _Reader(out_r), None
            deadline = time.monotonic() + STARTUP_SECONDS
            while True:
                message = reader.frame()
                if message is not None:
                    if message.get("type") == "start" and started is None:
                        started = time.monotonic()
                        deadline = started + allowance + OVERRUN_SECONDS
                        continue
                    if message.get("type") == "result" and started is not None:
                        return message, time.monotonic() - started, False
                    raise CandidateError("sandboxed solve sent an unexpected message")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if started is None:
                        raise RuntimeError(f"the l2o sandbox did not start within {STARTUP_SECONDS:.0f} s")
                    return None, time.monotonic() - started, True
                ready, _, _ = select.select([out_r], [], [], min(remaining, 0.1))
                if _rss_mb(process.pid) > MEMORY_MB:
                    raise CandidateError(f"solve exceeded the {MEMORY_MB} MB memory limit")
                if ready and not reader.feed():
                    process.wait(timeout=5)
                    code = process.returncode
                    if code in (-24, -9) and started is not None:  # CPU-time limit or external kill
                        return None, time.monotonic() - started, True
                    tail = b"".join(stderr_tail).decode("utf-8", "replace").strip().splitlines()[-3:]
                    raise CandidateError(f"solve ended the sandboxed process without a result (exit status {code})"
                                         + (f": {' | '.join(tail)}" if tail else ""))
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
