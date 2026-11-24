"""Budgeted, cached chat client with tool calling for the tau2_bench evaluators.

tau2-bench's agent and user simulator call their model with OpenAI-style tool
schemas and expect tool calls back, which the plain text client in
``autoresearch_suite.llm`` does not support. ``ToolLLM`` extends that client
(same OpenRouter account and key lookup, same SQLite response cache, same
per-evaluation spending cap and reservation rule) with tool calls. Every
request of the tau2 evaluators (actor, user simulator, natural-language
assertion judge and meta-agent) goes through one ``ToolLLM`` instance per
evaluation, so the cap bounds the whole evaluation.

Responses are cached by model, messages, tools, sampling options, the request
seed and a ``replica`` tag. The replica tag lets independent re-evaluations of
the same candidate draw fresh samples (the noise check of this package);
evaluations with the same replica replay the cache and are reproducible.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.request

from . import llm as llm_client
from .runtime import CandidateError

NAMESPACE = "tau2_bench/v1"
ROLES = ("system", "user", "assistant", "tool")
MAX_TOKENS_CAP = 8192
MAX_MESSAGE_CHARS = 400_000


def _clean_tool_calls(calls):
    out = []
    for call in calls or []:
        function = call.get("function") or {}
        name, arguments = function.get("name"), function.get("arguments")
        if not isinstance(name, str) or not isinstance(arguments, str) or not isinstance(call.get("id"), str):
            raise ValueError("tool calls need an id, a function name and JSON-encoded arguments")
        out.append({"id": call["id"], "type": "function", "function": {"name": name, "arguments": arguments}})
    return out


def _failed_choice(payload):
    """A transient endpoint failure: an error choice, or an empty answer for which no tokens were generated or billed."""
    choice = payload["choices"][0]
    message = choice.get("message") or {}
    usage = payload.get("usage") or {}
    if choice.get("error") or choice.get("finish_reason") == "error":
        return True
    return not message.get("content") and not message.get("tool_calls") and not int(usage.get("completion_tokens") or 0)


def clean_messages(messages):
    """Copy of chat messages restricted to the fields the OpenAI chat format defines."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    out = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ROLES:
            raise ValueError("every message needs a role among " + ", ".join(ROLES))
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError("message content must be a string or null")
        item = {"role": message["role"], "content": content}
        if message["role"] == "assistant" and message.get("tool_calls"):
            item["tool_calls"] = _clean_tool_calls(message["tool_calls"])
        if message["role"] == "tool":
            if not isinstance(message.get("tool_call_id"), str):
                raise ValueError("tool messages need a tool_call_id")
            item["tool_call_id"] = message["tool_call_id"]
        if message["role"] != "assistant" and content is None:
            item["content"] = ""
        out.append(item)
    if sum(len(m["content"] or "") for m in out) > MAX_MESSAGE_CHARS:
        raise ValueError(f"conversation exceeds {MAX_MESSAGE_CHARS} characters")
    return out


class ToolLLM(llm_client.LLM):
    """``llm.LLM`` plus OpenAI-style tool calls; ``complete`` returns the assistant message as a dict."""

    def __init__(self, model=llm_client.DEFAULT_MODEL, budget_usd=llm_client.BUDGET_USD, max_tokens=4096, temperature=0.0,
                 cache=None, api_key=None, replica=0, reasoning=None):
        super().__init__(model=model, budget_usd=budget_usd, max_tokens=max_tokens, temperature=temperature, cache=cache, api_key=api_key)
        self.replica = int(replica)
        self.reasoning = reasoning
        self.lock = threading.Lock()
        self.by_role = {}
        self.reserved = 0.0

    def complete(self, messages, *, tools=None, tool_choice=None, max_tokens=None, temperature=None, seed=None, role="model", json_mode=False):
        """One chat completion; returns {"content", "tool_calls", "finish_reason", "cost", "prompt_tokens", "completion_tokens", "cached"}."""
        messages = clean_messages(messages)
        max_tokens = max(1, min(int(max_tokens or self.max_tokens), MAX_TOKENS_CAP))
        temperature = self.temperature if temperature is None else float(temperature)
        if tools is not None and (not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools)):
            raise ValueError("tools must be a list of OpenAI function schemas")
        seed = None if seed is None else int(seed)
        key = hashlib.sha256(json.dumps([NAMESPACE, self.model, messages, tools, tool_choice, max_tokens, temperature, seed,
                                         bool(json_mode), self.reasoning, self.replica], sort_keys=True).encode()).hexdigest()
        hit = self.cache.get(key)
        if hit:
            with self.lock:
                self.cached += 1
                self._count(role, 0.0, 0, 0, cached=True)
            reply = json.loads(hit[0])
            reply.update(cost=0.0, prompt_tokens=0, completion_tokens=0, cached=True)
            return reply
        prompt_price, completion_price = llm_client.PRICES.get(self.model, llm_client.UNKNOWN_PRICE)
        reservation = ((len(json.dumps(messages)) + len(json.dumps(tools or []))) / 3 * prompt_price + max_tokens * completion_price) / 1e6
        with self.lock:
            if self.cost + self.reserved + reservation > self.budget:
                raise CandidateError(f"per-evaluation model budget of ${self.budget:.2f} exhausted after {self.requests} requests (${self.cost:.4f} spent)")
            self.reserved += reservation
        try:
            payload = self._post(messages, tools, tool_choice, max_tokens, temperature, seed, json_mode)
        finally:
            with self.lock:
                self.reserved -= reservation
        choice = payload["choices"][0]
        message = choice.get("message") or {}
        reply = {"content": message.get("content"), "tool_calls": _clean_tool_calls(message.get("tool_calls")) or None,
                 "finish_reason": choice.get("finish_reason")}
        usage = payload.get("usage") or {}
        prompt_tokens, completion_tokens = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
        cost = float(usage.get("cost") or 0.0) or (prompt_tokens * prompt_price + completion_tokens * completion_price) / 1e6
        with self.lock:
            self.requests += 1
            self.cost += cost
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self._count(role, cost, prompt_tokens, completion_tokens)
        self.cache.put(key, self.model, json.dumps(reply, sort_keys=True), cost, prompt_tokens, completion_tokens)
        reply.update(cost=cost, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, cached=False)
        return reply

    def _count(self, role, cost, prompt_tokens, completion_tokens, cached=False):
        entry = self.by_role.setdefault(role, {"requests": 0, "cached": 0, "cost_usd": 0.0, "prompt_tokens": 0, "completion_tokens": 0})
        entry["cached" if cached else "requests"] += 1
        entry["cost_usd"] = round(entry["cost_usd"] + cost, 6)
        entry["prompt_tokens"] += prompt_tokens
        entry["completion_tokens"] += completion_tokens

    def _post(self, messages, tools, tool_choice, max_tokens, temperature, seed, json_mode=False):
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "usage": {"include": True}}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice or "auto"
        if seed is not None:
            body["seed"] = seed
        if self.reasoning is not None:
            body["reasoning"] = self.reasoning
        data = json.dumps(body).encode()
        last = empty = None
        for attempt in range(5):
            request = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=data, headers={
                "Authorization": "Bearer " + self.api_key, "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/autoresearch-tasks", "X-Title": "autoresearch-tasks"})
            try:
                with urllib.request.urlopen(request, timeout=180) as response:
                    payload = json.loads(response.read().decode())
                if payload.get("choices") and not _failed_choice(payload):
                    return payload
                empty = payload if payload.get("choices") else empty
                last = "empty or failed choice: " + json.dumps(payload)[:300]
            except urllib.error.HTTPError as error:
                last = f"HTTP {error.code}: {error.read()[:300].decode(errors='replace')}"
                if error.code in (400, 401, 402, 403):
                    raise (CandidateError if error.code != 400 else RuntimeError)("model request rejected: " + last) from None
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
                last = f"{type(error).__name__}: {error}"
            time.sleep(3 * (attempt + 1))
        if empty is not None:  # the endpoint keeps returning an empty answer: it counts as the model's (empty) reply
            return empty
        raise RuntimeError("model request failed after retries: " + str(last))

    def usage(self):
        out = super().usage()
        out.update({"replica": self.replica, "by_role": self.by_role})
        return out
