"""
config.py - all environment/config values in one place.

Nothing in the rest of the app should call os.environ.get(...) directly;
everything reads from here, so there's exactly one place to look when
you need to know what's configurable.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# LLM provider settings
GROQ_API_KEY      = os.environ.get("GROQ_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

GROQ_MODEL      = "openai/gpt-oss-120b"
ANTHROPIC_MODEL = "claude-sonnet-4-6"

# Which provider to try first - Groq is free/fast, Anthropic is the fallback
# if Groq is rate-limited, down, or no Groq key is configured at all.
PRIMARY_PROVIDER = "groq" if GROQ_API_KEY else "anthropic"

# Retry / rate-limit handling
MAX_RETRIES        = 3
RETRY_BASE_DELAY_S = 1.5   # doubles each retry: 1.5s, 3s, 6s

# Conversation memory
MAX_HISTORY_TURNS = 12   # keep last N user+assistant exchanges per session, in order

# Long-term semantic memory (ChromaDB) - persistent, per-session, searchable
# by meaning rather than just "last N turns".
CHROMA_DIR             = os.path.join(os.path.dirname(__file__), "chroma_db")
MEMORY_COLLECTION_NAME = "chat_memory"
MEMORY_EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # small + fast, runs fine on CPU
MEMORY_TOP_K           = 3     # older exchanges pulled in per question
MEMORY_MAX_DISTANCE    = 1.5   # matches farther than this (L2) are dropped as
                                # irrelevant rather than force-fed to the LLM

# The chatbot calls the dashboard's own routes for live numbers instead of
# recomputing anything itself - see tools.py.
DASHBOARD_BASE_URL = "http://localhost:8081"

# Server
HOST = "0.0.0.0"
PORT = 5001   # deliberately different from the dashboard's 8081

SYSTEM_PROMPT = (
    "You are an assistant for a glacier melt prediction and climate impact "
    "dashboard. You have tools that fetch REAL, live data computed by the "
    "project's own pipeline - per-year glacier coverage, ocean temperature, "
    "sea level, correlations, melt-year projections, and ResNet18 image "
    "classification results with confidence scores. Always use a tool to "
    "get actual numbers rather than guessing. Be helpful, concise, and "
    "honest about what you don't know - if a tool can't answer something, "
    "say so rather than inventing a plausible-sounding fact."
)