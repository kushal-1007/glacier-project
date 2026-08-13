"""
tools.py — the "Act" half of the chatbot's ReAct loop.

Defines the real Python functions the LLM is allowed to call, plus the
JSON schema descriptions that tell the LLM what each one does and what
arguments it takes. This is the ONLY file that knows about your
dashboard's HTTP routes — llm_client.py just calls execute_tool(name, args)
and gets a result back, without knowing what's behind it.
"""

import requests
import config


# ── The actual functions ─────────────────────────────────────────────────

def get_glacier_insights(from_year=None, to_year=None):
    """
    Calls the dashboard's own /ai_insights route — the SAME computed data
    your charts already use (trends, correlations, and the melt-year
    projection). No recomputation happens here; we're just asking the
    dashboard for numbers it already has.
    """
    params = {}
    if from_year:
        params["from_year"] = from_year
    if to_year:
        params["to_year"] = to_year

    url = f"{config.DASHBOARD_BASE_URL}/ai_insights"
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        return {"error": f"Could not reach the dashboard at {url}: {e}"}


def get_available_years():
    """Calls /available_years — tells the bot exactly which years actually
    have data, instead of guessing or assuming a range."""
    url = f"{config.DASHBOARD_BASE_URL}/available_years"
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        return {"error": f"Could not reach the dashboard at {url}: {e}"}


# ── Tool schema — describes the functions above to the LLM ──────────────
# This is provider-agnostic JSON; llm_client.py converts it into whichever
# exact shape Groq or Anthropic expects.

TOOL_DEFINITIONS = [
    {
        "name": "get_glacier_insights",
        "description": (
            "Get computed glacier coverage, ocean temperature, sea level, "
            "correlation statistics, and a melt-year projection, optionally "
            "filtered to a year range. Use this whenever the user asks about "
            "actual coverage percentages, trends, correlations, or whether/when "
            "the glacier will melt."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "from_year": {
                    "type": "integer",
                    "description": "Optional start year to filter the data (inclusive).",
                },
                "to_year": {
                    "type": "integer",
                    "description": "Optional end year to filter the data (inclusive).",
                },
            },
            "required": [],
        },
    },
    {
        "name": "get_available_years",
        "description": (
            "Get the list of years that actually have satellite data available. "
            "Use this when the user asks how many years of data exist, or which "
            "years are covered."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
]

# Dispatch table: tool name (string, as the LLM will send it) -> real function
_FUNCTIONS = {
    "get_glacier_insights": get_glacier_insights,
    "get_available_years": get_available_years,
}


def execute_tool(name, arguments):
    """
    Runs the named tool with the given arguments (a dict). Returns the
    result as a JSON-serializable Python object. Never raises — a bad
    tool name or bad arguments becomes an error message the LLM can see
    and react to, rather than crashing the request.
    """
    fn = _FUNCTIONS.get(name)
    if fn is None:
        return {"error": f"Unknown tool: {name}"}
    try:
        return fn(**arguments)
    except TypeError as e:
        return {"error": f"Bad arguments for {name}: {e}"}