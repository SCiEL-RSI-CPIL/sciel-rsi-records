"""M3ToolEval adapter (CodeAct's multi-turn tool-use benchmark, text-as-action mode).

The tasks, tools, prompt, output post-processing, parser and answer check are
CodeAct's own code (xingyaoww/code-act, scripts/eval/m3tooleval, MIT), fetched
at a pinned commit by ``scripts/prepare_agent_bench.py`` into
``suite/_lib/data/agent_bench/m3tooleval`` and imported here unchanged. The
episode loop follows CodeAct's ``run_task``: each agent turn is post-processed
and parsed; a tool call ('Action: name, arg, ... End Action') is executed and
its result returned; a wrong 'Answer:' is answered with CodeAct's
"incorrect, try again" message; the episode ends on a correct answer (or, for
single-tool tasks, a tool result equal to the expected output) or after 10
turns. Episode score: 1 when solved, else 0.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import sys
import types
from pathlib import Path

N_TURNS = 10
INCORRECT = "Your answer is incorrect. Please try again. Note that you should ONLY output the answer (e.g., single number), without any other text."


def data_dir():
    return Path(__file__).resolve().parents[1] / "data" / "agent_bench"


def load_tasks():
    """Import CodeAct's task package (the IPython-based REPL of the code-as-action mode is not needed)."""
    root = data_dir() / "m3tooleval"
    if not (root / "tasks" / "base.py").is_file():
        raise FileNotFoundError(f"{root} missing; run python scripts/prepare_agent_bench.py m3tooleval")
    stub = types.ModuleType("tasks.repl")
    stub.PythonREPL = None
    sys.modules["tasks.repl"] = stub
    sys.path.insert(0, str(root))
    with contextlib.redirect_stdout(io.StringIO()):  # CodeAct prints every task with its expected output when it is built
        import tasks  # noqa: F401 - registers every task iterator
        from tasks import base
    out = {}
    for iterator, _ in base.task_iterators:
        for task in iterator:
            out[task.name] = task
    return base, out


def postprocess(generation):
    """CodeAct's postprocess_fn: keep the first Answer/Action block of a generation."""
    import re
    generation = generation.lstrip()
    matches = list(re.finditer(r"(Answer:|Action:)", generation))
    if len(matches) <= 1:
        return generation
    trimmed = generation[:matches[1].start()].strip()
    first_action_end = trimmed.find("Action:") + len("Action:")
    end_action = trimmed.find("End Action", first_action_end)
    if end_action != -1:
        trimmed = trimmed[:end_action + len("End Action")].strip()
    next_thought = trimmed.find("Thought:", first_action_end)
    if next_thought != -1:
        trimmed = trimmed[:next_thought].strip()
    return trimmed


def ordered(names, seed):
    return sorted(names, key=lambda name: hashlib.sha256(f"{seed}|{name}".encode()).hexdigest())


class Adapter:
    def __init__(self, params):
        self.params = params
        self.base, self.tasks = load_tasks()
        self.task = None

    def episodes(self):
        names = sorted(self.tasks)
        domains = sorted({name.split("/")[0] for name in names})
        per_domain = int(self.params.get("per_domain", 4))
        chosen = []
        for domain in domains:
            chosen += ordered([n for n in names if n.split("/")[0] == domain], self.params.get("seed", 0))[:per_domain]
        return [{"id": name} for name in chosen]

    def reset(self, spec):
        self.task = self.tasks[spec["id"]]
        self.task.reset()
        self.turns, self.correct = 0, False
        prompt = self.task.get_prompt(self.base.ActionMode.TEXT_AS_ACTION)
        return {"instruction": prompt, "observation": "", "valid_actions": list(self.task.tools), "done": False}

    def step(self, generation):
        with contextlib.redirect_stdout(io.StringIO()):  # tool calls print their arguments and results
            return self._step(generation)

    def _step(self, generation):
        task = self.task
        generation = postprocess(generation)
        self.turns += 1
        parsed = task.parse_generation(generation)
        extra = parsed.get("extra_info") or ""
        if parsed["type"] == "action":
            result = task.execute_action(parsed["content"], self.base.ActionMode.TEXT_AS_ACTION)
            observation = str(result) + ("\n*Extra reminder: " + extra if extra else "")
            if task.is_single_tool_task and task.check_answer(result):
                self.correct = True
        elif parsed["type"] == "answer":
            self.correct = bool(task.check_answer(parsed["content"]))
            observation = "Correct." if self.correct else INCORRECT + ("\n*Extra reminder: " + extra if extra else "")
        else:
            observation = parsed["content"]
        done = self.correct or self.turns >= N_TURNS
        return {"observation": observation, "reward": float(self.correct), "done": done, "valid_actions": list(task.tools)}

    def score(self):
        return {"score": float(self.correct), "details": {"success": self.correct, "turns": self.turns, "domain": self.task.name.split("/")[0]}}
