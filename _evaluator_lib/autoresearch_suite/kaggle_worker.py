"""Child process for kaggle_sandbox: loads one task's public inputs and runs the candidate's fit_predict.

Started as ``python -s kaggle_worker.py <job_fd> <out_fd>`` (on macOS inside ``sandbox-exec`` with a
profile that denies reading the task data except this task's public directory, denies writes outside
the working directory and denies network access). The job is one framed JSON message naming the
public input files; held-out labels are never named and live in a directory the child cannot read.

Order of events: load the public inputs, install a Python audit hook (no reads outside the Python
installation, the public directory and the working directory; no writes outside the working
directory; no sockets or child processes), execute the candidate source, report ``ready`` (the parent
starts the time budget), call ``fit_predict(train, test_inputs, time_budget_s)``, convert the result to
float64 arrays, save them in the working directory and report ``result``.

This file must stay self-contained (standard library, numpy and pandas only): it never imports the
evaluator package. The audit hook is defence in depth for honest program search, not a security
boundary against deliberately hostile native code (see kaggle_sandbox.py for the residual risks).
"""
import json
import os
import struct
import sys
import traceback

HEADER = struct.Struct(">Q")
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
BLOCKED_EVENTS = (
    "socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo", "subprocess.Popen",
    "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "os.forkpty", "os.kill", "os.killpg",
    "os.chdir", "os.fchdir", "os.chroot", "resource.setrlimit", "resource.prlimit", "webbrowser.open",
    "urllib.Request", "http.client.connect", "ftplib.connect", "smtplib.connect",
)
PATH_EVENTS = ("os.remove", "os.unlink", "os.rmdir", "os.rename", "os.replace", "os.mkdir", "os.truncate",
               "os.chmod", "os.chown", "os.link", "os.symlink", "os.utime", "shutil.rmtree", "shutil.move",
               "shutil.copyfile", "shutil.copytree")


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


def load_input(spec):
    """Public inputs: csv / jsonl tables (pandas.DataFrame), npz (dict of arrays) or npz_list (list of arrays)."""
    import numpy as np
    import pandas as pd
    kind, path = spec["kind"], spec.get("path")
    if kind == "csv":
        return pd.read_csv(path, dtype=spec.get("dtype"), keep_default_na=False, na_filter=False)
    if kind == "jsonl":
        return pd.read_json(path, lines=True, dtype=spec.get("dtype", True))
    if kind in ("npz", "npz_list"):
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        if kind == "npz":
            return arrays
        return [arrays[f"a{i}"] for i in range(len(arrays))]
    if kind == "bundle":  # dict of named parts, e.g. images plus an id table
        return {name: load_input(part) for name, part in spec["parts"].items()}
    raise ValueError(f"unknown input kind {kind!r}")


def install_policy(allow_read, workdir):
    roots = sorted({os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, *allow_read, workdir) if p})
    roots = tuple(r.rstrip(os.sep) + os.sep for r in roots)
    work = os.path.realpath(workdir).rstrip(os.sep) + os.sep

    def real(path):
        try:
            return os.path.realpath(os.fsdecode(path))
        except (TypeError, ValueError):
            return None

    def readable(path):
        if isinstance(path, int):
            return True
        target = real(path)
        return target is not None and (target in ("/dev/null", "/dev/urandom", "/dev/random") or (target + os.sep).startswith(roots))

    def writable(path):
        if isinstance(path, int):
            return True
        target = real(path)
        return target is not None and (target == "/dev/null" or (target + os.sep).startswith(work))

    def hook(event, args):
        if event == "open":
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(flags, int) and flags & WRITE_FLAGS)
            if (writing and not writable(path)) or not readable(path):
                raise PermissionError(f"sandbox: file access denied ({path!r}, mode {mode!r})")
        elif event in ("os.listdir", "os.scandir", "glob.glob", "glob.glob/2"):
            path = args[0] if args and args[0] not in (None, "") else "."
            if not readable(path):
                raise PermissionError(f"sandbox: directory listing denied ({path!r})")
        elif event in PATH_EVENTS:
            for path in args[:2]:
                if isinstance(path, (str, bytes, os.PathLike)) and not writable(path):
                    raise PermissionError(f"sandbox: operation {event} denied ({path!r})")
        elif event.startswith(BLOCKED_EVENTS):
            raise PermissionError(f"sandbox: operation {event} is not allowed")

    sys.addaudithook(hook)


def save_output(value, kind, workdir):
    import numpy as np
    path = os.path.join(workdir, "predictions.npz")
    if kind == "array_list":
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"fit_predict must return a list of arrays, got {type(value).__name__}")
        arrays = {f"a{i}": np.asarray(item, dtype=np.float64) for i, item in enumerate(value)}
    else:
        arrays = {"a0": np.asarray(value, dtype=np.float64)}
    np.savez(path, **arrays)
    return path


def main():
    job_fd, out_fd = int(sys.argv[1]), int(sys.argv[2])
    if sys.path and os.path.realpath(sys.path[0]) == os.path.realpath(os.path.dirname(os.path.abspath(__file__))):
        sys.path.pop(0)  # never expose the evaluator package directory
    job = read_frame(job_fd)
    workdir = os.getcwd()
    try:
        import random
        random.seed(int(job.get("seed", 0)))
        train = load_input(job["train"])
        test_inputs = load_input(job["test"])
        install_policy(job.get("allow_read", []), workdir)
        module = type(sys)("candidate")
        module.__dict__["__builtins__"] = __builtins__
        exec(compile(job["source"], job.get("filename", "<candidate>"), "exec"), module.__dict__)
        sys.modules["candidate"] = module
        function = module.__dict__.get("fit_predict")
        if not callable(function):
            raise AttributeError("candidate must define fit_predict(train, test_inputs, time_budget_s)")
        if "torch" in sys.modules:
            sys.modules["torch"].set_num_threads(int(job.get("threads", 4)))
        write_frame(out_fd, {"type": "ready"})
        value = function(train, test_inputs, float(job["budget_s"]))
        path = save_output(value, job.get("output", "array"), workdir)
        write_frame(out_fd, {"type": "result", "ok": True, "path": path})
    except BaseException as error:  # noqa: BLE001 - every failure is reported to the parent
        text = "".join(traceback.format_exception(type(error), error, error.__traceback__))[-3000:]
        write_frame(out_fd, {"type": "result", "ok": False, "error": f"{type(error).__name__}: {error}"[:1500], "traceback": text})


if __name__ == "__main__":
    main()
