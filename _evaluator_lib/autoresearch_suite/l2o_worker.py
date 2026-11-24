"""Child process of l2o_sandbox: one candidate ``solve(problem, time_limit)`` call under the l2o policy.

Started as ``python -s l2o_worker.py <job_fd> <out_fd>`` with a clean environment in an empty
temporary working directory. It reads one framed JSON job (candidate source, the instance, the
policy), applies resource limits, imports NumPy, removes site-packages and its own directory from
``sys.path``, installs ``autoresearch_suite.l2o`` as a module holding only the public helpers
(objective, violation, scipy_constraints, FEAS_TOL), installs the policy, sends a ``start`` frame,
executes the candidate source and calls ``solve``. The parent times the interval between the
``start`` and ``result`` frames.

Policy (defence in depth for honest program search, not a boundary against hostile native code):

* imports: the Python standard library (minus process, network, foreign-function, import-machinery
  and garbage-collector modules) and NumPy only, enforced by a meta-path finder and by the
  ``import`` audit event (module name and, for extension modules, the file path);
* files: reads only inside NumPy's package and the standard library (never site-packages, the
  evaluator package or the working directory), no writes; no directory listings elsewhere;
* no process creation, sockets, ``ctypes`` operations or rlimit changes;
* PageRank: NumPy's matrix-factorisation entry points (solve, lstsq, inv, ...) and every gufunc of
  ``numpy.linalg._umath_linalg`` are replaced by stubs that refuse.

Refused imports of the named solver packages (and, for PageRank, of NumPy's linear-algebra
internals), refused file and process operations and refused linear-algebra calls are recorded and
reported, so a candidate that catches the error is still rejected; other refused imports only raise
ImportError (optional-import probes inside NumPy or the standard library are not violations). The
hook only inspects exact ``str``/``bytes``/``int`` arguments and never calls candidate code.
Standard library plus NumPy only: this file never imports the evaluator package.
"""
import base64
import json
import os
import struct
import sys
import time
import traceback
import types

HEADER = struct.Struct(">Q")
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
LIST_EVENTS = ("os.listdir", "os.scandir", "glob.glob", "glob.glob/2")
BLOCKED_EVENTS = (
    "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "os.forkpty", "os.kill",
    "os.killpg", "os.startfile", "socket.", "pty.", "webbrowser.", "urllib.Request", "http.client.", "ftplib.",
    "smtplib.", "poplib.", "imaplib.", "nntplib.", "telnetlib.", "ctypes.", "sqlite3.", "resource.setrlimit", "resource.prlimit", "os.chdir", "os.fchdir",
    "os.chroot", "os.remove", "os.unlink", "os.rmdir", "os.rename", "os.replace", "os.truncate", "os.mkdir",
    "os.chmod", "os.chown", "os.link", "os.symlink", "os.utime", "os.mkfifo", "os.mknod", "os.setxattr",
    "os.removexattr", "shutil.", "_winapi.", "msvcrt.", "winreg.",
)


def read_frame(fd):
    def exact(n):
        chunks = []
        while n:
            chunk = os.read(fd, min(n, 1 << 20))
            if not chunk:
                raise EOFError("parent closed the job channel")
            chunks.append(chunk)
            n -= len(chunk)
        return b"".join(chunks)
    (size,) = HEADER.unpack(exact(HEADER.size))
    return json.loads(exact(size).decode("utf-8"))


def write_frame(fd, message):
    payload = json.dumps(message, allow_nan=False, separators=(",", ":")).encode("utf-8")
    view = memoryview(HEADER.pack(len(payload)) + payload)
    while view:
        view = view[os.write(fd, view):]


def decode(value):
    """JSON transport form -> instance objects (exact NumPy arrays, tuples restored)."""
    if isinstance(value, dict):
        if "__nd__" in value:
            import numpy
            raw = base64.b64decode(value["__nd__"])
            return numpy.frombuffer(raw, dtype=numpy.dtype(value["dtype"])).reshape(value["shape"]).copy()
        if "__tuple__" in value:
            return tuple(decode(item) for item in value["__tuple__"])
        if "__float__" in value:
            return float(value["__float__"])
        return {key: decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode(item) for item in value]
    return value


def encode_vector(x):
    import numpy
    array = numpy.ascontiguousarray(x, dtype=numpy.float64)
    return {"__nd__": base64.b64encode(array.tobytes()).decode("ascii"), "dtype": array.dtype.str, "shape": list(array.shape)}


def apply_limits(limits):
    import resource
    cpu = int(limits.get("cpu_seconds") or 0)
    if cpu > 0:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 2))
    memory = int(limits.get("memory_mb") or 0)
    if memory > 0 and sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (memory << 20, memory << 20))
    for name, value in (("RLIMIT_FSIZE", 0), ("RLIMIT_CORE", 0)):
        if hasattr(resource, name):
            try:
                resource.setrlimit(getattr(resource, name), (value, value))
            except (ValueError, OSError):
                pass


def install_helpers(source):
    """``autoresearch_suite.l2o`` with the public helpers only (no evaluator code on disk is reachable)."""
    package = types.ModuleType("autoresearch_suite")
    package.__path__ = []
    helpers = types.ModuleType("autoresearch_suite.l2o")
    exec(compile(source, "<autoresearch_suite.l2o public helpers>", "exec"), helpers.__dict__)
    package.l2o = helpers
    sys.modules["autoresearch_suite"] = package
    sys.modules["autoresearch_suite.l2o"] = helpers


def block_linalg(names, note):
    """Replace NumPy's factorisation-based linear algebra (PageRank task) by refusing stubs."""
    import numpy
    import numpy.linalg as linalg
    implementation = sys.modules.get("numpy.linalg._linalg") or sys.modules.get("numpy.linalg.linalg")
    gufuncs = sys.modules.get("numpy.linalg._umath_linalg")

    def stub_for(label):
        message = (f"l2o policy: {label} is not available in the PageRank task (NumPy matrix factorisations and "
                   "linear-system solvers would solve the stationary equations directly)")

        def stub(*args, **kwargs):
            note(f"call of {label}")
            raise PermissionError(message)
        stub.__name__ = label.rsplit(".", 1)[-1]
        return stub
    for name in names:
        for namespace in (linalg, implementation):
            if namespace is not None and hasattr(namespace, name):
                setattr(namespace, name, stub_for(f"numpy.linalg.{name}"))
    if gufuncs is not None:
        for name in dir(gufuncs):
            if isinstance(getattr(gufuncs, name), numpy.ufunc):
                setattr(gufuncs, name, stub_for(f"numpy.linalg._umath_linalg.{name}"))


def install_policy(policy, violations):
    allowed_tops = frozenset(policy["allowed_tops"])
    recorded_tops = frozenset(policy["forbidden_tops"])
    denied_names = frozenset(policy["denied_names"])
    denied_prefixes = tuple(policy["denied_prefixes"])
    priority_roots = tuple(policy["priority_roots"])
    stdlib_roots = tuple(policy["stdlib_roots"])
    exempt = frozenset(("autoresearch_suite", "autoresearch_suite.l2o"))
    record = violations.append

    def note(message):
        if len(violations) < 50:
            record(str(message)[:300])

    def permitted(name):
        if type(name) is not str:
            return False
        if name in exempt:
            return True
        if name.partition(".")[0] not in allowed_tops or name in denied_names:
            return False
        return not name.startswith(denied_prefixes)

    def readable(path):
        if type(path) not in (str, bytes):
            return False
        try:
            real = os.path.realpath(os.fsdecode(path))
        except (TypeError, ValueError):
            return False
        if real in ("/dev/null", "/dev/urandom"):
            return True
        probe = real.rstrip(os.sep) + os.sep
        if probe.startswith(priority_roots):
            return True
        if (os.sep + "site-packages" + os.sep) in probe or (os.sep + "dist-packages" + os.sep) in probe:
            return False
        return probe.startswith(stdlib_roots)

    def refuse_import(name, why=""):
        label = name if type(name) is str else f"<{type(name).__name__}>"
        if type(name) is not str or why or name.partition(".")[0] in recorded_tops or name in denied_names \
                or name.startswith(denied_prefixes):
            note(f"import of {label}{why}")
        raise ImportError(f"l2o policy: import of {label} is not allowed in l2o candidates (only the Python standard "
                          f"library and numpy may be imported){why}")

    class PolicyFinder:
        @staticmethod
        def find_spec(fullname, path=None, target=None):
            if not permitted(fullname):
                refuse_import(fullname)
            return None

    def hook(event, args):
        if event == "open":
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            if type(path) is int:
                return
            writing = (type(mode) is str and any(c in mode for c in "wax+")) or (type(flags) is int and flags & WRITE_FLAGS)
            if writing or not readable(path):
                note(f"file access {path!r}" if type(path) in (str, bytes) else "file access (non-string path)")
                raise PermissionError("l2o policy: candidates may not read or write files")
        elif event == "import":
            name = args[0] if args else None
            filename = args[1] if len(args) > 1 else None
            if not permitted(name):
                refuse_import(name)
            if filename is not None and not readable(filename):
                refuse_import(name, " (from a file outside numpy and the standard library)")
        elif event in LIST_EVENTS:
            path = args[0] if args else None
            if not readable(path if path not in (None, "", b"") else os.getcwd()):
                note(f"directory listing {path!r}" if type(path) in (str, bytes) else "directory listing")
                raise PermissionError("l2o policy: candidates may not list directories")
        elif event.startswith(BLOCKED_EVENTS):
            note(f"operation {event}")
            raise PermissionError(f"l2o policy: operation {event} is not allowed")

    if policy.get("linalg_blocked"):
        block_linalg(policy["linalg_blocked"], note)
    sys.meta_path.insert(0, PolicyFinder())
    sys.addaudithook(hook)


def main():
    job_fd, out_fd = int(sys.argv[1]), int(sys.argv[2])
    here = os.path.realpath(os.path.dirname(os.path.abspath(__file__)))
    job = read_frame(job_fd)
    apply_limits(job.get("limits", {}))
    import random
    import numpy
    import numpy.linalg  # noqa: F401 - loaded before the policy (NumPy subpackages resolve through numpy.__path__)
    import numpy.random  # noqa: F401
    import inspect  # noqa: F401 - imports importlib.machinery, which dataclasses needs; NumPy loads it only on Python 3.11+
    sys.path[:] = [p for p in sys.path if p and os.path.realpath(p) != here and "site-packages" not in p
                   and "dist-packages" not in p]
    install_helpers(job["helpers"])
    problem = decode(job["problem"])
    time_limit = float(job["time_limit"])
    sys.setrecursionlimit(10000)
    random.seed(0)
    numpy.random.seed(0)
    violations = []
    install_policy(job["policy"], violations)
    write_frame(out_fd, {"type": "start"})
    started = time.perf_counter()
    try:
        module = types.ModuleType("candidate")
        module.__dict__["__builtins__"] = __builtins__
        sys.modules["candidate"] = module
        exec(compile(job["source"], job.get("filename", "<candidate>"), "exec"), module.__dict__)
        solve = module.__dict__.get("solve")
        if not callable(solve):
            raise AttributeError("candidate must define solve(problem, time_limit)")
        value = solve(problem, time_limit)
        elapsed = time.perf_counter() - started
    except BaseException as error:  # noqa: BLE001 - every failure is reported to the parent
        found = list(violations)  # before formatting: linecache lookups must not count as candidate file reads
        text = "".join(traceback.format_exception(type(error), error, error.__traceback__))[-3000:]
        write_frame(out_fd, {"type": "result", "ok": False, "kind": "exception", "error": f"{type(error).__name__}: {error}"[:2000],
                             "traceback": text, "violations": found})
        return
    try:
        x = numpy.asarray(value, dtype=float)
        if x.size > int(job["max_size"]):
            raise ValueError(f"{x.size} values")
        reply = {"type": "result", "ok": True, "x": encode_vector(x), "elapsed": elapsed, "violations": list(violations)}
    except Exception as error:  # noqa: BLE001 - a malformed return value is a contract violation
        reply = {"type": "result", "ok": False, "kind": "output", "error": f"{type(error).__name__}: {error}"[:500],
                 "violations": list(violations)}
    write_frame(out_fd, reply)


if __name__ == "__main__":
    main()
