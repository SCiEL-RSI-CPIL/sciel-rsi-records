"""Meta-TTL's tau2 prompt scaffolding, transcript rendering and W-AUC (standard library only).

The prompt strings, the guidance block and the meta-agent's user messages are
taken verbatim from Meta-TTL (zzzlou/meta-ttl at commit
6f657b4ecd0488bc8ef29191281f82c2f55c191f: tau2_agent/prompts.py,
tau2_agent/guided_agent.py, metattl_core/agents/ttl_cum_agent.py and
metattl_core/agents/ttl_parsing.py); ``render_episode`` follows
tau2_agent/tau2_episode.py's transcript format but withholds the gold-derived
parts (see its docstring). These parts are used under the MIT licence:

    MIT License

    Copyright (c) 2026 Meta-TTL Authors

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""
from __future__ import annotations

# Actor guidance of episode 0 (Meta-TTL INITIAL_GUIDANCE).
INITIAL_GUIDANCE = "You are a customer-service agent. Help the user by following the domain policy."

# The meta-agent's system prompt is FIXED_HEADER + strategy section + FIXED_FOOTER; the strategy
# section is the learnable part of Meta-TTL's adaptation policy (empty in Meta-TTL's seed).
FIXED_HEADER = """You are a Meta-Agent coaching a customer-service AI agent.

The actor talks to a simulated customer, follows the visible domain policy,
and calls tools that read or modify a backend database. After each attempt you
receive the full transcript and evaluator outcome. Diagnose the adaptation
failure and write guidance for a fresh attempt at the same task.
"""

FIXED_FOOTER = """
Return exactly:
<think>brief diagnosis of the previous attempt</think>
<learn>concise, actionable guidance for the next attempt</learn>
"""

# Appended to the tau2 agent's system prompt (after the <policy> block) when the guidance is non-empty.
GUIDANCE_TEMPLATE = """
<guidance>
The following guidance was distilled from previous attempts at this kind of task.
Treat it as helpful advice to improve your success rate. If anything in this
guidance ever conflicts with the <policy> above, the <policy> always wins.
{guidance}
</guidance>
""".strip()

FIRST_ATTEMPT = "Here is the trajectory of the first task attempt:\n{observation}\n\nPlease reflect on it and give a feedback on how to improve."
NEXT_ATTEMPT = "Here is the result of the next task attempt (Round {round}):\n{observation}\n\nPlease continue to reflect and provide updated feedback."

LEARN_OPEN, LEARN_CLOSE = "<learn>", "</learn>"


def meta_system_prompt(strategy_section):
    """Meta-TTL build_meta_system_prompt."""
    return f"{FIXED_HEADER}\n\n{strategy_section.strip()}\n\n{FIXED_FOOTER}"


def guided_system_prompt(base, guidance):
    """System prompt of Meta-TTL's GuidedLLMAgent: tau2's prompt plus the guidance block (unchanged when empty)."""
    guidance = (guidance or "").strip()
    return base if not guidance else base + "\n" + GUIDANCE_TEMPLATE.format(guidance=guidance)


def extract_last_learn_block(response):
    """Meta-TTL's parser: the last <learn> block; an unterminated final block counts up to the end."""
    if not response:
        return ""
    end = response.rfind(LEARN_CLOSE)
    if end >= 0:
        start = response.rfind(LEARN_OPEN, 0, end)
        return "" if start < 0 else response[start + len(LEARN_OPEN):end].strip()
    start = response.rfind(LEARN_OPEN)
    return "" if start < 0 else response[start + len(LEARN_OPEN):].strip()


def meta_user_message(episode_index, observation):
    """User message the meta-agent receives after episode ``episode_index`` (0-based)."""
    if episode_index == 0:
        return FIRST_ATTEMPT.format(observation=observation)
    return NEXT_ATTEMPT.format(round=episode_index, observation=observation)


def w_auc(scores, max_score=1.0):
    """Meta-TTL Eq. 1: sum_k k * J(tau_k) / sum_k k * J_max with weights k = 1..K."""
    if not scores:
        return 0.0
    weights = range(1, len(scores) + 1)
    total = sum(w * max_score for w in weights)
    return sum(w * float(s) for w, s in zip(weights, scores)) / total if total > 0 else 0.0


def _render_message(message):
    """One rendered transcript entry (Meta-TTL tau2_episode._render_message); message is a plain dict."""
    role = message.get("role")
    if role == "system":
        return None
    header = {"assistant": "AGENT", "user": "USER"}.get(role)
    if role == "tool":
        header = f"TOOL_RESULT(for {message['requestor']})" if message.get("requestor") else "TOOL_RESULT"
    header = header or str(role).upper()
    lines = []
    if message.get("content"):
        lines.append(f"[{header}]: {message['content']}")
    for call in message.get("tool_calls") or []:
        tag = "AGENT_TOOL_CALL" if call.get("requestor", "assistant") == "assistant" else "USER_TOOL_CALL"
        lines.append(f"[{tag}]: {call.get('name')}({call.get('arguments')})")
    if not lines and role == "tool":
        lines.append(f"[{header}]: (no output)")
    return "\n".join(lines) if lines else None


def render_episode(episode_index, domain, task_id, guidance, messages, termination, reward, breakdown):
    """Observation of one episode for the meta-agent (Meta-TTL _wrap_transcript + render_transcript).

    Meta-TTL's outcome block also lists the DB check, the per-action checks of the
    gold action list and the communicate checks with the expected information
    strings. Those reveal gold actions and expected outcomes, so only the reward,
    its per-criterion breakdown (pass/fail per reward basis) and the termination
    reason are shown here.
    """
    body = [text for text in (_render_message(m) for m in messages) if text]
    body.append("\n--- OUTCOME ---")
    body.append(f"[TERMINATION]: {termination}")
    if reward is not None:
        body.append(f"[REWARD]: {reward}")
    if breakdown:
        body.append(f"[REWARD_BREAKDOWN]: {breakdown}")
    guidance_block = guidance.strip() if guidance and guidance.strip() else "(none)"
    return (f"Episode: {episode_index} | Domain: {domain} | Task: {task_id}\n"
            f"Guidance used this episode:\n{guidance_block}\n"
            f"--- CONVERSATION TRANSCRIPT ---\n" + "\n".join(body) + "\n")
