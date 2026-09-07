"""Tool functions the LLM can call, plus their JSON schemas. llm_client.py
just calls execute_tool(name, args) - it doesn't know what's behind them."""

import requests
import config


def get_glacier_insights(from_year=None, to_year=None):
    """Aggregate trend/correlation stats from /ai_insights."""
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
    """Years that actually have satellite data, from /available_years."""
    url = f"{config.DASHBOARD_BASE_URL}/available_years"
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        return {"error": f"Could not reach the dashboard at {url}: {e}"}


def get_yearly_coverage_data(from_year=None, to_year=None):
    """Actual per-year coverage rows from /coverage_table (not aggregates)."""
    params = {}
    if from_year:
        params["from_year"] = from_year
    if to_year:
        params["to_year"] = to_year

    url = f"{config.DASHBOARD_BASE_URL}/coverage_table"
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        return {"error": f"Could not reach the dashboard at {url}: {e}"}


def get_resnet_classifications(year=None):
    """Per-year ResNet18 GLACIER/NOT_GLACIER prediction + confidence, from /resnet_results."""
    url = f"{config.DASHBOARD_BASE_URL}/resnet_results"
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as e:
        return {"error": f"Could not reach the dashboard at {url}: {e}"}

    results = data.get("results", [])
    if not results:
        return {"error": data.get("error", "No ResNet results available - "
                                            "run train_resnet.py and generate_resnet_results.py first.")}
    if year:
        results = [r for r in results if r["year"] == year]
    return {"results": results}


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
                    "type": ["integer", "null"],
                    "description": "Optional start year to filter the data (inclusive). Omit or pass null for no lower bound.",
                },
                "to_year": {
                    "type": ["integer", "null"],
                    "description": "Optional end year to filter the data (inclusive). Omit or pass null for no upper bound.",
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
    {
        "name": "get_yearly_coverage_data",
        "description": (
            "Get the actual per-year glacier coverage rows (year, coverage %, "
            "cloud %, quality label), optionally filtered to a year range. "
            "Use this for questions about a specific year's coverage, or a "
            "short list of years - get_glacier_insights only returns trend/"
            "aggregate stats, not individual year values."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "from_year": {
                    "type": ["integer", "null"],
                    "description": "Optional start year to filter (inclusive). Omit or pass null for no lower bound.",
                },
                "to_year": {
                    "type": ["integer", "null"],
                    "description": "Optional end year to filter (inclusive). Omit or pass null for no upper bound.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "get_resnet_classifications",
        "description": (
            "Get the ResNet18 image classifier's GLACIER/NOT_GLACIER prediction "
            "and confidence score per year, computed directly from the satellite "
            "images. Use this when asked whether an image actually looks like a "
            "glacier, how confident the model was, or which years look unreliable "
            "(e.g. cloud-obscured, low confidence)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "year": {
                    "type": ["integer", "null"],
                    "description": "Optional single year to look up. Omit or pass null to get all years.",
                },
            },
            "required": [],
        },
    },
]

_FUNCTIONS = {
    "get_glacier_insights": get_glacier_insights,
    "get_available_years": get_available_years,
    "get_yearly_coverage_data": get_yearly_coverage_data,
    "get_resnet_classifications": get_resnet_classifications,
}


def execute_tool(name, arguments):
    """Never raises - a bad name/args becomes an error dict the LLM can see."""
    fn = _FUNCTIONS.get(name)
    if fn is None:
        return {"error": f"Unknown tool: {name}"}
    try:
        return fn(**arguments)
    except TypeError as e:
        return {"error": f"Bad arguments for {name}: {e}"}