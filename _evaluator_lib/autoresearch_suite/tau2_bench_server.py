"""Session server of the tau2_bench evaluators: one Meta-TTL test-time-learning session in tau2-bench (trusted code).

Started by ``tau2_bench.run_session`` as ``python -u tau2_bench_server.py`` under an
interpreter that has tau2-bench installed, with ``suite/_lib`` on ``PYTHONPATH``,
``TAU2_DATA_DIR`` pointing at the prepared domain data and
``LITELLM_LOCAL_MODEL_COST_MAP=True``. The first stdin line is the job (JSON).

The session replays one tau2 task for K episodes, as Meta-TTL's Tau2MetaEnv does:
episode 0 runs with Meta-TTL's initial guidance; after each episode except the
last, the meta-agent (system prompt = fixed header + candidate strategy + fixed
footer, cumulative chat) reads the rendered episode and its last ``<learn>``
block becomes the guidance appended to the agent's system prompt for the next
episode. Episodes are run and scored by tau2's own orchestrator, user
simulator and evaluator (``tau2.run.run_single_task`` with EvaluationType.ALL).

No model is called from this process. tau2's litellm ``completion`` is replaced
by a forwarder: every request (actor, user simulator, natural-language
assertion judge, meta-agent) is sent to the parent as one JSON line
``{"op": "llm", "id", "role", "request"}`` and answered with
``{"id", "response"}`` or ``{"id", "error", "fatal"}`` by the parent's budgeted,
cached client. An audit hook blocks sockets and DNS in this process, so tau2 and
litellm cannot reach the network. The last line is ``{"op": "result", ...}`` or
``{"op": "fatal", ...}``.
"""
import json
import os
import sys
import time
import traceback

if sys.path and os.path.realpath(sys.path[0]) == os.path.dirname(os.path.realpath(__file__)):
    sys.path.pop(0)  # sibling modules must not shadow tau2's or litellm's imports

ROLE_BY_MODEL = {"artask-actor": "actor", "artask-user": "user", "artask-judge": "judge"}
AGENT_NAME = "artask_meta_ttl_guided_agent"
GUIDANCE_PREVIEW = 1500  # characters of each episode's guidance reported back (the meta-agent's output, no gold data)
BLOCKED_EVENTS = ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyname_ex",
                  "socket.gethostbyaddr", "socket.bind", "socket.sendto", "socket.sendmsg")


class Fatal(Exception):
    """The parent refused a model request (budget exhausted or the model endpoint failed): stop the session."""

    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


def block_network():
    def hook(event, args):
        if event in BLOCKED_EVENTS:
            raise PermissionError(f"tau2_bench server: network access is blocked ({event})")
    sys.addaudithook(hook)


class Channel:
    """JSON-lines link to the parent (requests on the saved stdout, replies on stdin)."""

    def __init__(self, out):
        self.out, self.next_id = out, 0

    def send(self, message):
        self.out.write(json.dumps(message, allow_nan=False) + "\n")
        self.out.flush()

    def ask(self, role, request):
        self.next_id += 1
        self.send({"op": "llm", "id": self.next_id, "role": role, "request": request})
        line = sys.stdin.readline()
        if not line:
            raise Fatal("protocol", "parent closed the channel")
        reply = json.loads(line)
        if reply.get("id") != self.next_id:
            raise Fatal("protocol", "reply id mismatch")
        if reply.get("error"):
            raise Fatal(reply.get("fatal") or "model", reply["error"])
        return reply["response"]


def install_forwarder(channel):
    """Route tau2's litellm calls (tau2.utils.llm_utils.completion) through the parent."""
    import litellm
    import tau2.evaluator.evaluator_nl_assertions as nl_assertions
    import tau2.utils.llm_utils as llm_utils

    costs = {}

    def completion(model, messages, tools=None, tool_choice=None, **kwargs):
        role = ROLE_BY_MODEL.get(model)
        if role is None:
            raise Fatal("protocol", f"unexpected model request for {model!r}")
        request = {"messages": messages, "tools": tools, "tool_choice": tool_choice,
                   "temperature": kwargs.get("temperature"), "seed": kwargs.get("seed"), "max_tokens": kwargs.get("max_tokens")}
        reply = channel.ask(role, request)
        response = litellm.ModelResponse(
            id=f"artask-{channel.next_id}", model=model, object="chat.completion", created=int(time.time()),
            choices=[{"index": 0, "finish_reason": reply.get("finish_reason") or "stop",
                      "message": {"role": "assistant", "content": reply.get("content"), "tool_calls": reply.get("tool_calls")}}],
            usage={"prompt_tokens": reply.get("prompt_tokens", 0), "completion_tokens": reply.get("completion_tokens", 0),
                   "total_tokens": reply.get("prompt_tokens", 0) + reply.get("completion_tokens", 0)})
        costs[response.id] = float(reply.get("cost", 0.0))
        return response

    llm_utils.completion = completion
    llm_utils.completion_cost = lambda completion_response=None, **_: costs.get(getattr(completion_response, "id", None), 0.0)
    nl_assertions.DEFAULT_LLM_NL_ASSERTIONS = "artask-judge"
    nl_assertions.DEFAULT_LLM_NL_ASSERTIONS_ARGS = {"temperature": 0.0}


def register_guided_agent(slot):
    """Meta-TTL's GuidedLLMAgent: tau2's LLMAgent whose system prompt carries the current guidance block."""
    from tau2.agent.llm_agent import LLMAgent
    from tau2.registry import registry

    from autoresearch_suite import tau2_bench_prompts as prompts

    class GuidedLLMAgent(LLMAgent):
        @property
        def system_prompt(self):
            return prompts.guided_system_prompt(super().system_prompt, slot["guidance"])

    def factory(tools, domain_policy, llm=None, llm_args=None, task=None, **kwargs):
        return GuidedLLMAgent(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)

    if registry.get_agent_factory(AGENT_NAME) is None:
        registry.register_agent_factory(factory, AGENT_NAME)


def plain_messages(simulation):
    """tau2 messages as dicts with the fields Meta-TTL's transcript renderer reads."""
    out = []
    for message in simulation.messages or []:
        calls = [{"name": getattr(c, "name", "?"), "arguments": getattr(c, "arguments", {}), "requestor": getattr(c, "requestor", "assistant")}
                 for c in (getattr(message, "tool_calls", None) or [])]
        out.append({"role": getattr(message, "role", "?"), "content": getattr(message, "content", None), "tool_calls": calls,
                    "requestor": getattr(message, "requestor", None)})
    return out


def run_episode(job, task, seed):
    from tau2.data_model.simulation import TextRunConfig
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.run import run_single_task

    config = TextRunConfig(domain=job["domain"], agent=AGENT_NAME, llm_agent="artask-actor",
                           llm_args_agent={"temperature": job["actor_temperature"]}, user="user_simulator", llm_user="artask-user",
                           llm_args_user={"temperature": job["user_temperature"]}, max_steps=job["max_steps"],
                           max_errors=job["max_errors"], seed=seed, log_level="ERROR")
    return run_single_task(config, task, seed=seed, evaluation_type=EvaluationType.ALL)


def run_session(job, channel):
    from tau2.run import get_tasks

    from autoresearch_suite import tau2_bench_prompts as prompts

    tasks = {str(t.id): t for t in get_tasks(task_set_name=job["domain"], task_split_name="base")}
    task = tasks[job["task_id"]]
    slot = {"guidance": job["initial_guidance"]}
    register_guided_agent(slot)
    meta_messages = [{"role": "system", "content": job["meta_system_prompt"]}]
    episodes = []
    for k in range(job["episodes"]):
        seed = job["base_seed"] + k
        started = time.time()
        record = {"episode": k, "seed": seed, "guidance_chars": len(slot["guidance"]), "guidance": slot["guidance"][:GUIDANCE_PREVIEW]}
        try:
            simulation = run_episode(job, task, seed)
        except Fatal:
            raise
        except Exception as error:  # noqa: BLE001 - a broken episode (e.g. malformed tool-call JSON) scores 0
            simulation = None
            record.update(reward=0.0, termination="episode_error", error=f"{type(error).__name__}: {str(error)[:300]}")
        if simulation is not None:
            info = simulation.reward_info
            termination = getattr(simulation.termination_reason, "value", str(simulation.termination_reason))
            breakdown = {str(key): value for key, value in (info.reward_breakdown or {}).items()} if info is not None else None
            reward = float(info.reward) if info is not None and info.reward is not None else 0.0
            record.update(reward=reward, termination=termination, evaluation_valid=info is not None and info.reward is not None,
                          breakdown=breakdown, messages=len(simulation.messages or []))
        record["seconds"] = round(time.time() - started, 1)
        episodes.append(record)
        channel.send({"op": "episode", "record": record})
        if k == job["episodes"] - 1:
            break
        if job["adaptation"] == "none":
            slot["guidance"] = ""
            continue
        messages = plain_messages(simulation) if simulation is not None else [{"role": "error", "content": record.get("error")}]
        observation = prompts.render_episode(k, job["domain"], job["task_id"], slot["guidance"], messages, record["termination"],
                                             record["reward"], record.get("breakdown"))
        meta_messages.append({"role": "user", "content": prompts.meta_user_message(k, observation)})
        reply = channel.ask("meta", {"messages": meta_messages, "seed": seed})
        text = reply.get("content") or ""
        meta_messages.append({"role": "assistant", "content": text})
        slot["guidance"] = prompts.extract_last_learn_block(text)
    curve = [e["reward"] for e in episodes]
    return {"task_id": job["task_id"], "curve": curve, "w_auc": prompts.w_auc(curve), "episodes": episodes}


def main():
    protocol = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    channel = Channel(protocol)
    try:
        job = json.loads(sys.stdin.readline())
        block_network()
        from loguru import logger
        logger.remove()
        logger.add(sys.stderr, level="ERROR")
        install_forwarder(channel)
        channel.send({"op": "result", "session": run_session(job, channel)})
    except Fatal as error:
        channel.send({"op": "fatal", "kind": error.kind, "error": str(error)[:1500]})
    except Exception as error:  # noqa: BLE001 - reported to the parent
        channel.send({"op": "fatal", "kind": "server", "error": f"{type(error).__name__}: {error}"[:1500],
                      "traceback": traceback.format_exc()[-2500:]})


if __name__ == "__main__":
    main()
