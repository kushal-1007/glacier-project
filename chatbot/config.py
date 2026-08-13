"""
config.py — all environment/config values in one place.

Nothing in the rest of the app should call os.environ.get(...) directly;
everything reads from here, so there's exactly one place to look when
you need to know what's configurable.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── LLM provider settings ────────────────────────────────────────────────
GROQ_API_KEY      = os.environ.get("GROQ_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

GROQ_MODEL      = "llama-3.3-70b-versatile"
ANTHROPIC_MODEL = "claude-sonnet-4-6"

# Which provider to try first — Groq is free/fast, Anthropic is the fallback
# if Groq is rate-limited, down, or no Groq key is configured at all.
PRIMARY_PROVIDER = "groq" if GROQ_API_KEY else "anthropic"

# ── Retry / rate-limit handling ──────────────────────────────────────────
MAX_RETRIES        = 3
RETRY_BASE_DELAY_S = 1.5   # doubles each retry: 1.5s, 3s, 6s

# ── Conversation memory ──────────────────────────────────────────────────
MAX_HISTORY_TURNS = 12   # keep last N user+assistant exchanges per session

# ── RAG / knowledge base ─────────────────────────────────────────────────
# retriever.py and setup_knowledge_base.py are the only files that read
# these — everything else just calls retrieve(query) from retriever.py.
DOCS_DIR        = os.path.join(os.path.dirname(__file__), "docs")
CHROMA_DIR      = os.path.join(os.path.dirname(__file__), "chroma_db")
COLLECTION_NAME = "glacier_docs"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # small + fast, runs fine on CPU

CHUNK_SIZE_WORDS    = 200   # words per chunk
CHUNK_OVERLAP_WORDS = 40    # words shared between consecutive chunks, so a
                            # fact sitting on a chunk boundary isn't cut in half
RAG_TOP_K = 4               # chunks retrieved per question
RAG_MAX_DISTANCE = 1.5      # chunks farther than this (L2) get dropped as
                            # irrelevant rather than force-fed to the LLM —
                            # on-topic hits measured ~1.1-1.3, off-topic ~1.7+

# ── Dashboard connection (Day 3 — function calling) ──────────────────────
# The chatbot calls the DASHBOARD's own routes for live numbers instead of
# recomputing anything itself — see tools.py.
DASHBOARD_BASE_URL = "http://localhost:8080"

# ── Server ────────────────────────────────────────────────────────────────
HOST = "0.0.0.0"
PORT = 5001   # deliberately different from the dashboard's 8080

SYSTEM_PROMPT = (
    "You are an assistant for a glacier melt prediction and climate impact "
    "dashboard. You can chat normally, and you can answer questions using "
    "excerpts from the project's own documentation when they're provided to "
    "you below. Be helpful, concise, and honest about what you don't know."
)