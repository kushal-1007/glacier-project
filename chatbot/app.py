"""Chatbot Flask server - combines recent history, semantic recall, and
dashboard tool calls into one system prompt per request."""

import uuid
from flask import Flask, request, jsonify

import config
from memory import store
from semantic_memory import store_exchange, search_relevant_history, clear_session
from llm_client import run_agent_loop, LLMError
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


def build_system_prompt(remembered=None):
    base = (
        f"{config.SYSTEM_PROMPT}\n\n"
        "You have access to tools that fetch LIVE, computed data from the "
        "dashboard: aggregate trend/correlation stats, the full per-year "
        "coverage table, and ResNet18 image-classification results with "
        "confidence scores. Use a tool whenever the question needs a real "
        "number, trend, prediction, per-year value, or classification — "
        "don't guess. "
        "CRITICAL: if you need a tool, you must ACTUALLY CALL it in this "
        "same turn. Never write phrases like 'let me check', 'I'll try "
        "that', or 'let me use the tool' as plain text — that is not a "
        "tool call and the user cannot see it happen. Either call the "
        "tool now, or don't mention it at all. "
        "Never state a specific fact (a number, a year, a classification "
        "label) unless it came from a tool result — if you don't actually "
        "know something, say so plainly instead of guessing. "
        "When you give a melt-year projection, briefly note it's a linear "
        "trend extrapolation from limited samples, not a full climate model."
    )

    if not remembered:
        return base

    context = "\n\n".join(f"[Earlier in this conversation]\n{m['text']}" for m in remembered)
    return (
        f"{base}\n\n"
        "The following are earlier exchanges from this same conversation "
        "that may be relevant to the current question (they may be from "
        "before your visible chat history, e.g. after a server restart). "
        "Use them for continuity if relevant; ignore them if not.\n\n"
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

    remembered = search_relevant_history(session_id, user_message)
    system_prompt = build_system_prompt(remembered)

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
    store_exchange(session_id, user_message, reply)

    return jsonify({
        'session_id': session_id,
        'reply': reply,
        'tools_used': result["tools_used"],
    })


@app.route('/chat/reset', methods=['POST'])
def reset():
    body = request.get_json(silent=True) or {}
    session_id = body.get('session_id')
    if not session_id:
        return jsonify({'error': 'session_id is required'}), 400
    store.clear(session_id)
    clear_session(session_id)
    return jsonify({'status': 'cleared'})


if __name__ == '__main__':
    print(f"[chatbot] primary provider: {config.PRIMARY_PROVIDER}")
    app.run(debug=True, host=config.HOST, port=config.PORT)