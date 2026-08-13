"""
llm_client.py — talks to Groq (primary) or Anthropic (fallback), with
retry-with-backoff on rate limits, AND (Day 3) supports tool calling —
the LLM can request a Python function be run and see its result before
giving a final answer.

Groq and Anthropic describe/return tool calls in genuinely different
JSON shapes. Rather than hide that difference, each provider function
below does its own conversion, and both feed into ONE shared, provider-
agnostic loop: run_agent_loop().
"""

import json
import time
import requests

import config

MAX_TOOL_ITERATIONS = 3  # hard cap so a confused model can't loop forever


class LLMError(Exception):
    pass


class _RateLimited(Exception):
    def __init__(self, retry_after):
        self.retry_after = retry_after


# ── Groq (OpenAI-compatible tool-calling format) ─────────────────────────

def _groq_tools_schema(tools):
    """Groq/OpenAI wants: {"type": "function", "function": {name, description, parameters}}"""
    return [{"type": "function", "function": t} for t in tools]


def _call_groq(messages, system_prompt, tools=None):
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {config.GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    body = {
        "model": config.GROQ_MODEL,
        "messages": [{"role": "system", "content": system_prompt}] + messages,
        "max_tokens": 1024,
        "temperature": 0.7,
    }
    if tools:
        body["tools"] = _groq_tools_schema(tools)
        body["tool_choice"] = "auto"

    resp = requests.post(url, headers=headers, json=body, timeout=30)
    if resp.status_code == 429:
        raise _RateLimited(resp.headers.get("retry-after"))
    resp.raise_for_status()

    message = resp.json()["choices"][0]["message"]

    # Normalize into a shape run_agent_loop() understands, regardless of provider.
    tool_calls = []
    for tc in message.get("tool_calls") or []:
        tool_calls.append({
            "id": tc["id"],
            "name": tc["function"]["name"],
            "arguments": json.loads(tc["function"]["arguments"] or "{}"),
        })

    return {
        "text": message.get("content") or "",
        "tool_calls": tool_calls,
        # kept so we can echo the assistant turn back exactly as Groq sent it
        "_raw_assistant_message": message,
    }


def _groq_followup_messages(assistant_result, tool_results):
    """Builds the extra messages needed to continue the conversation after
    tool(s) were run, in Groq/OpenAI's expected shape."""
    extra = [assistant_result["_raw_assistant_message"]]
    for call, result in tool_results:
        extra.append({
            "role": "tool",
            "tool_call_id": call["id"],
            "content": json.dumps(result),
        })
    return extra


# ── Anthropic (its own tool-calling format) ──────────────────────────────

def _anthropic_tools_schema(tools):
    """Anthropic wants: {name, description, input_schema} — same info, different key names."""
    return [
        {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
        for t in tools
    ]


def _call_anthropic(messages, system_prompt, tools=None):
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": config.ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    body = {
        "model": config.ANTHROPIC_MODEL,
        "system": system_prompt,
        "messages": messages,
        "max_tokens": 1024,
    }
    if tools:
        body["tools"] = _anthropic_tools_schema(tools)

    resp = requests.post(url, headers=headers, json=body, timeout=30)
    if resp.status_code == 429:
        raise _RateLimited(resp.headers.get("retry-after"))
    resp.raise_for_status()

    data = resp.json()
    content_blocks = data["content"]

    text_parts = [b["text"] for b in content_blocks if b["type"] == "text"]
    tool_calls = [
        {"id": b["id"], "name": b["name"], "arguments": b["input"]}
        for b in content_blocks if b["type"] == "tool_use"
    ]

    return {
        "text": " ".join(text_parts),
        "tool_calls": tool_calls,
        "_raw_assistant_content": content_blocks,
    }


def _anthropic_followup_messages(assistant_result, tool_results):
    """Anthropic expects the tool results as a 'user' message containing
    tool_result blocks, following the original assistant content blocks."""
    assistant_msg = {"role": "assistant", "content": assistant_result["_raw_assistant_content"]}
    tool_result_blocks = [
        {
            "type": "tool_result",
            "tool_use_id": call["id"],
            "content": json.dumps(result),
        }
        for call, result in tool_results
    ]
    user_msg = {"role": "user", "content": tool_result_blocks}
    return [assistant_msg, user_msg]


# ── Retry wrapper (shared by both providers) ─────────────────────────────

def _with_retries(fn, *args, **kwargs):
    delay = config.RETRY_BASE_DELAY_S
    last_error = None
    for attempt in range(config.MAX_RETRIES):
        try:
            return fn(*args, **kwargs)
        except _RateLimited as e:
            last_error = e
            wait = float(e.retry_after) if e.retry_after else delay
            print(f"  rate limited, retrying in {wait:.1f}s "
                  f"(attempt {attempt + 1}/{config.MAX_RETRIES})")
            time.sleep(wait)
            delay *= 2
        except requests.RequestException as e:
            last_error = e
            print(f"  request failed: {e}, retrying in {delay:.1f}s "
                  f"(attempt {attempt + 1}/{config.MAX_RETRIES})")
            time.sleep(delay)
            delay *= 2
    raise last_error


_PROVIDERS = {
    "groq": {
        "call": _call_groq,
        "followup": _groq_followup_messages,
        "key": lambda: config.GROQ_API_KEY,
    },
    "anthropic": {
        "call": _call_anthropic,
        "followup": _anthropic_followup_messages,
        "key": lambda: config.ANTHROPIC_API_KEY,
    },
}


def _pick_provider():
    """Returns (name, provider_dict) for the first configured provider,
    primary first — same fallback ordering as Day 1."""
    ordered = sorted(_PROVIDERS.items(), key=lambda p: p[0] != config.PRIMARY_PROVIDER)
    for name, provider in ordered:
        if provider["key"]():
            return name, provider
    raise LLMError("No LLM provider configured — set GROQ_API_KEY or "
                    "ANTHROPIC_API_KEY in your .env file.")


# ── The agent loop — provider-agnostic, this is the ReAct cycle ─────────

def run_agent_loop(messages, system_prompt, tools=None, tool_executor=None):
    """
    Runs the reason -> act -> observe cycle:
      1. Ask the LLM to respond, offering it `tools` it may call.
      2. If it asks to call one or more tools, run them via `tool_executor`.
      3. Feed the results back and ask again.
      4. Repeat until the LLM gives a final text answer, or MAX_TOOL_ITERATIONS
         is hit (safety valve against an infinite loop).

    Returns {"reply": str, "tools_used": [tool names actually called]}.
    """
    provider_name, provider = _pick_provider()
    conversation = list(messages)  # copy, so we don't mutate the caller's list
    tools_used = []

    for _ in range(MAX_TOOL_ITERATIONS):
        try:
            result = _with_retries(provider["call"], conversation, system_prompt, tools)
        except Exception as e:
            print(f"[llm] {provider_name} failed: {e}")
            # fall back to the OTHER provider, no tools this round —
            # keeps the chatbot answering even if one provider is down.
            fallback_name = "anthropic" if provider_name == "groq" else "groq"
            fallback = _PROVIDERS.get(fallback_name)
            if not fallback or not fallback["key"]():
                raise LLMError(f"All providers failed. Last error: {e}")
            result = _with_retries(fallback["call"], conversation, system_prompt, tools)
            provider_name, provider = fallback_name, fallback

        if not result["tool_calls"]:
            return {"reply": result["text"], "tools_used": tools_used}

        # Run every requested tool call, collect (call, result) pairs.
        tool_results = []
        for call in result["tool_calls"]:
            print(f"[agent] calling tool: {call['name']}({call['arguments']})")
            output = tool_executor(call["name"], call["arguments"])
            tool_results.append((call, output))
            tools_used.append(call["name"])

        conversation += provider["followup"](result, tool_results)

    # Hit the iteration cap without a final answer — ask one more time with
    # tools disabled, forcing a text-only reply instead of looping forever.
    final = _with_retries(provider["call"], conversation, system_prompt, None)
    return {"reply": final["text"], "tools_used": tools_used}