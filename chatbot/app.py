"""
app.py - the chatbot's Flask server.

Day 1: /chat with multi-turn memory and a resilient LLM call.
Day 2: /chat retrieves relevant chunks from the project's documentation
       before calling the LLM (RAG).
Day 3 (this file): /chat now ALSO offers the LLM tools that fetch live
       numbers from the dashboard (function calling). The LLM decides,
       per question, whether it needs retrieved docs, a live tool call,
       both, or neither - that decision-making is the ReAct pattern.
"""

import uuid
from flask import Flask, request, jsonify

import config
from memory import store
from llm_client import run_agent_loop, LLMError
from retriever import retrieve
from tools import TOOL_DEFINITIONS, execute_tool

app = Flask(__name__)


@app.after_request
def add_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    response.headers['Access-Control-Allow-Methods'] = 'POST, GET, OPTIONS'
    return response


@app.route('/health')
def health():
    return jsonify({
        'status': 'ok',
        'primary_provider': config.PRIMARY_PROVIDER,
    })


def build_system_prompt(hits):
    """Layers retrieved doc excerpts on top of the base SYSTEM_PROMPT.
    Falls back to the base prompt untouched when nothing was retrieved
    (empty knowledge base, or no chunk relevant enough)."""
    base = (
        f"{config.SYSTEM_PROMPT}\n\n"
        "You have access to tools that fetch LIVE, computed data from the "
        "dashboard (coverage, temperature, sea level, correlations, and a "
        "melt-year projection). Use a tool whenever the question needs a "
        "real number, trend, prediction, or list of years — don't guess. "
        "CRITICAL: if you need a tool, you must ACTUALLY CALL it in this "
        "same turn. Never write phrases like 'let me check', 'I'll try "
        "that', or 'let me use the tool' as plain text — that is not a "
        "tool call and the user cannot see it happen. Either call the "
        "tool now, or don't mention it at all. "
        "Never state a specific fact (a satellite name, a sensor, a "
        "methodology detail) unless it came from a tool result or the "
        "documentation excerpts below — if you don't actually know "
        "something, say so plainly instead of guessing. "
        "When you give a melt-year projection, briefly note it's a linear "
        "trend extrapolation from limited samples, not a full climate model."
    )

    if not hits:
        return base

    context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    return (
        f"{base}\n\n"
        "Additionally, use the following excerpts from the project's "
        "documentation if they're relevant to background/methodology "
        "questions. If they don't contain the answer, say so rather than "
        "inventing specifics that aren't in the excerpts.\n\n"
        f"{context}"
    )


@app.route('/chat', methods=['POST'])
def chat():
    body = request.get_json(silent=True) or {}
    user_message = body.get('message', '').strip()
    session_id = body.get('session_id') or str(uuid.uuid4())

    if not user_message:
        return jsonify({'error': 'message is required'}), 400

    history = store.get_history(session_id)

    # We don't persist the new user message until AFTER a successful
    # reply, so a failed call doesn't leave a dangling unanswered
    # message in history.
    messages = history + [{"role": "user", "content": user_message}]

    hits = retrieve(user_message)
    system_prompt = build_system_prompt(hits)

    try:
        result = run_agent_loop(
            messages,
            system_prompt=system_prompt,
            tools=TOOL_DEFINITIONS,
            tool_executor=execute_tool,
        )
    except LLMError as e:
        return jsonify({'error': str(e)}), 503

    reply = result["reply"]

    store.append(session_id, "user", user_message)
    store.append(session_id, "assistant", reply)

    return jsonify({
        'session_id': session_id,
        'reply': reply,
        'sources': sorted(set(h['source'] for h in hits)),
        'tools_used': result["tools_used"],
    })


@app.route('/chat/reset', methods=['POST'])
def reset():
    body = request.get_json(silent=True) or {}
    session_id = body.get('session_id')
    if not session_id:
        return jsonify({'error': 'session_id is required'}), 400
    store.clear(session_id)
    return jsonify({'status': 'cleared'})


if __name__ == '__main__':
    print(f"[chatbot] primary provider: {config.PRIMARY_PROVIDER}")
    app.run(debug=True, host=config.HOST, port=config.PORT)