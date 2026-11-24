"""Meta-TTL on tau2-bench: score a learned test-time adaptation policy by W-AUC (withdrawn family ``tau2_meta_ttl``).

Meta-TTL (arXiv 2604.00830) learns the adaptation policy of a language agent:
the meta-prompt that a meta-agent follows when it reads the frozen actor's
last attempt at a task and writes guidance for the next attempt. Here the
candidate supplies that meta-prompt's learnable strategy section::

    strategy() -> str

The evaluator runs, for each task of a fixed, seeded subset of tau2-bench's
official test split of one domain, a test-time-learning session of K episodes
(Meta-TTL: K = 3). Episodes are full customer-service conversations driven and
scored by tau2-bench itself (pinned commit, see ``scripts/prepare_tau2_bench.py``)
inside ``tau2_bench_server.py``; between episodes the meta-agent governed by
``FIXED_HEADER + strategy() + FIXED_FOOTER`` turns the rendered episode into
guidance for the actor. The score is Meta-TTL's W-AUC (Eq. 1, weights 1..K)
averaged over the tasks; higher is better.

The candidate's ``strategy()`` runs in the resource-limited sandbox
(``software_sandbox``) and only returns text; it never sees tau2's task files,
gold actions or rewards. All model calls (actor, user simulator, retail
natural-language assertion judge, meta-agent) go through one budgeted, cached
``tau2_bench_llm.ToolLLM`` per evaluation; the session servers have no network.

Status: not registered as a suite family. The airline, retail and telecom
tasks all failed the package's noise check (seed policy against a
no-adaptation policy, three independent replicas each;
validation/tau2_bench-checks.json), so the three Meta-TTL tau2 tasks were
withdrawn; this module is kept as the instrument of that check.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import software_sandbox
from . import tau2_bench_prompts as prompts
from .runtime import CandidateError
from .tau2_bench_llm import ToolLLM

LIB = Path(__file__).resolve().parents[1]
SERVER = Path(__file__).resolve().with_name("tau2_bench_server.py")
DOMAINS = ("airline", "retail", "telecom")
MAX_STRATEGY_CHARS = 20_000
# Defaults of Meta-TTL's tau2 evaluation (tau2_agent/evaluate.py at 6f657b4): actor temperature 0.5, user simulator 0.0,
# 50 conversation steps, 10 tool errors, 2 meta-feedback rounds after the baseline episode (K = 3), seed band 42 + 100 * repeat.
DEFAULTS = {"episodes": 3, "max_steps": 50, "max_errors": 10, "base_seed": 42, "actor_temperature": 0.5, "user_temperature": 0.0,
            "meta_temperature": 1.0, "meta_max_tokens": 4096, "turn_max_tokens": 4096, "judge_max_tokens": 4096,
            "budget_usd": 0.5, "workers": 4, "session_seconds": 1500}


def data_dir():
    return Path(__file__).resolve().parents[1] / "data" / "tau2_bench"


def interpreter():
    """Interpreter with tau2-bench installed (the suite interpreter unless ARTASK_TAU2_PYTHON names another)."""
    override = os.environ.get("ARTASK_TAU2_PYTHON")
    return Path(override) if override else Path(sys.executable)


def split_ids(domain):
    path = data_dir() / "tau2" / "domains" / domain / "split_tasks.json"
    if not path.is_file():
        raise RuntimeError(f"tau2 data missing: {path}; run `python scripts/prepare_tau2_bench.py`")
    return json.loads(path.read_text(encoding="utf-8"))


def candidate_strategy(module, cpu_seconds=20):
    """Run the candidate's strategy() in the sandbox and validate the returned text."""
    path = software_sandbox.require_entry(module, "strategy")
    source = Path(path).read_text(encoding="utf-8")
    try:
        value = software_sandbox.execute(source, "strategy", [], cpu_seconds=cpu_seconds, wall_seconds=cpu_seconds + 20,
                                         memory_mb=1024, filename="candidate.py")
    except software_sandbox.SandboxFailure as failure:
        raise CandidateError(f"strategy() failed in the sandbox ({failure.kind}): {str(failure)[:500]}") from None
    if not isinstance(value, str):
        raise CandidateError(f"strategy() must return a str, got {type(value).__name__}")
    if len(value) > MAX_STRATEGY_CHARS:
        raise CandidateError(f"strategy() returned {len(value)} characters; at most {MAX_STRATEGY_CHARS} are allowed")
    if "\x00" in value:
        raise CandidateError("strategy() must not contain NUL characters")
    return value


class Session:
    """One session server process; answers its model requests with the shared client."""

    def __init__(self, job, llm, settings, abort, timeout):
        self.job, self.llm, self.settings, self.abort, self.timeout = job, llm, settings, abort, timeout
        self.stderr_tail, self.lines = [], queue.Queue()
        self.workdir = tempfile.mkdtemp(prefix="artask-tau2-")
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": self.workdir, "TMPDIR": self.workdir, "PYTHONPATH": str(LIB),
               "TAU2_DATA_DIR": str(data_dir()), "LITELLM_LOCAL_MODEL_COST_MAP": "True", "PYTHON_DOTENV_DISABLED": "1",
               "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false", "NO_COLOR": "1"}
        python = interpreter()
        if not python.is_file():
            raise RuntimeError(f"tau2 interpreter missing: {python}")
        self.process = subprocess.Popen([str(python), "-u", str(SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, cwd=self.workdir, env=env, text=True, encoding="utf-8",
                                        start_new_session=True)
        threading.Thread(target=self._pump, args=(self.process.stdout, self.lines.put, True), daemon=True).start()
        threading.Thread(target=self._pump, args=(self.process.stderr, self._keep, False), daemon=True).start()

    @staticmethod
    def _pump(stream, sink, mark_end):
        for line in iter(stream.readline, ""):
            sink(line)
        if mark_end:
            sink(None)

    def _keep(self, line):
        self.stderr_tail.append(line)
        if len(self.stderr_tail) > 200:
            del self.stderr_tail[:100]

    def _answer(self, role, request):
        if self.abort.is_set():
            raise CandidateError("evaluation aborted: " + self.abort.reason)
        s = self.settings
        temperature = request.get("temperature")
        if role == "meta":
            temperature, max_tokens = s["meta_temperature"], s["meta_max_tokens"]
        else:
            max_tokens = request.get("max_tokens") or (s["judge_max_tokens"] if role == "judge" else s["turn_max_tokens"])
        reply = self.llm.complete(request["messages"], tools=request.get("tools"), tool_choice=request.get("tool_choice"),
                                  max_tokens=max_tokens, temperature=temperature, seed=request.get("seed"), role=role,
                                  json_mode=role == "judge")
        return reply

    def run(self):
        try:
            self.process.stdin.write(json.dumps(self.job) + "\n")
            self.process.stdin.flush()
            deadline = time.time() + self.timeout
            while True:
                try:
                    line = self.lines.get(timeout=max(1.0, deadline - time.time()))
                except queue.Empty:
                    raise RuntimeError(f"tau2 session for task {self.job['task_id']} exceeded {self.timeout} s") from None
                if line is None:
                    raise RuntimeError("tau2 session server exited: " + "".join(self.stderr_tail[-30:])[-2000:])
                message = json.loads(line)
                if message.get("op") == "llm":
                    try:
                        reply = {"id": message["id"], "response": self._answer(message["role"], message["request"])}
                    except CandidateError as error:
                        self.abort.reason = str(error)
                        self.abort.set()
                        reply = {"id": message["id"], "error": str(error), "fatal": "budget"}
                    except Exception as error:  # noqa: BLE001 - endpoint failure: the session stops, the evaluation fails
                        reply = {"id": message["id"], "error": f"{type(error).__name__}: {error}"[:1000], "fatal": "model"}
                    self.process.stdin.write(json.dumps(reply) + "\n")
                    self.process.stdin.flush()
                elif message.get("op") == "result":
                    return message["session"]
                elif message.get("op") == "fatal":
                    if message.get("kind") == "budget":
                        raise CandidateError(message["error"])
                    raise RuntimeError(f"tau2 session failed ({message.get('kind')}): {message.get('error')}\n{message.get('traceback', '')}"[:3000])
        finally:
            self.close()

    def close(self):
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, 9)
            except OSError:
                pass
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            try:
                stream.close()
            except (OSError, ValueError):
                pass
        shutil.rmtree(self.workdir, ignore_errors=True)


def run_sessions(meta_system_prompt, P, *, adaptation="meta", replica=0, llm=None):
    """Run one session per task id; returns (sessions, llm)."""
    settings = {**DEFAULTS, **P}
    domain = settings["domain"]
    if domain not in DOMAINS:
        raise ValueError(f"unknown tau2 domain {domain!r}")
    test_ids = set(split_ids(domain)["test"])
    task_ids = [str(t) for t in settings["task_ids"]]
    if not task_ids or not set(task_ids) <= test_ids:
        raise RuntimeError("task_ids must be a non-empty subset of the official test split")
    budget = float(os.environ.get("ARTASK_LLM_BUDGET_USD") or settings["budget_usd"])
    model = os.environ.get("ARTASK_LLM_MODEL") or settings.get("model") or "google/gemini-2.5-flash"
    llm = llm or ToolLLM(model=model, budget_usd=budget, max_tokens=settings["turn_max_tokens"], replica=replica)
    base_seed = int(settings["base_seed"]) + 100 * int(replica)
    jobs = [{"domain": domain, "task_id": task_id, "episodes": int(settings["episodes"]), "base_seed": base_seed,
             "max_steps": int(settings["max_steps"]), "max_errors": int(settings["max_errors"]),
             "actor_temperature": float(settings["actor_temperature"]), "user_temperature": float(settings["user_temperature"]),
             "initial_guidance": prompts.INITIAL_GUIDANCE, "meta_system_prompt": meta_system_prompt, "adaptation": adaptation}
            for task_id in task_ids]
    abort = threading.Event()
    abort.reason = ""
    workers = max(1, min(4, int(settings["workers"])))

    def one(job):
        return Session(job, llm, settings, abort, int(settings["session_seconds"])).run()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, job) for job in jobs]
        try:
            sessions = [future.result() for future in futures]
        except BaseException:
            abort.reason = abort.reason or "another session failed"
            abort.set()
            raise
    return sessions, llm


def summarize(sessions, llm, started):
    curves = [s["curve"] for s in sessions]
    k = len(curves[0])
    per_episode = [round(sum(c[i] for c in curves) / len(curves), 4) for i in range(k)]
    return {"tasks": len(sessions), "episodes_per_task": k, "w_auc_per_task": {s["task_id"]: round(s["w_auc"], 4) for s in sessions},
            "mean_reward_per_episode": per_episode, "avg_score": round(sum(map(sum, curves)) / (k * len(curves)), 4),
            "per_task": [{"task_id": s["task_id"], "curve": s["curve"],
                          "episodes": [{key: e.get(key) for key in ("reward", "termination", "breakdown", "guidance_chars", "guidance", "messages", "seconds", "error")}
                                       for e in s["episodes"]]} for s in sessions],
            "usage": llm.usage(), "seconds": round(time.time() - started, 1)}


def evaluate(module, P):
    """Family entry point: mean W-AUC of the candidate's adaptation policy over the task's fixed test subset."""
    started = time.time()
    strategy = candidate_strategy(module)
    replica = int(os.environ.get("ARTASK_TAU2_REPLICA", "0"))
    sessions, llm = run_sessions(prompts.meta_system_prompt(strategy), P, replica=replica)
    score = sum(s["w_auc"] for s in sessions) / len(sessions)
    return {"score": score, "details": {"strategy_chars": len(strategy), "replica": replica, **summarize(sessions, llm, started)}}
