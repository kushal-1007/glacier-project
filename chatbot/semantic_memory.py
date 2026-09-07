"""Persistent, semantically-searchable chat history (ChromaDB), scoped per
session. Complements memory.py's in-order recent-turns list."""

import time

import chromadb
from sentence_transformers import SentenceTransformer

import config

_embedder = None
_collection = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(config.MEMORY_EMBEDDING_MODEL)
    return _embedder


def get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=config.CHROMA_DIR)
        _collection = client.get_or_create_collection(config.MEMORY_COLLECTION_NAME)
    return _collection


def store_exchange(session_id, user_message, assistant_reply):
    """Embeds and persists one Q&A exchange, scoped to this session_id."""
    collection = get_collection()
    text = f"Q: {user_message}\nA: {assistant_reply}"
    embedding = get_embedder().encode([text]).tolist()[0]

    doc_id = f"{session_id}-{time.time_ns()}"
    collection.add(
        ids=[doc_id],
        documents=[text],
        embeddings=[embedding],
        metadatas=[{"session_id": session_id, "timestamp": time.time()}],
    )


def search_relevant_history(session_id, query, top_k=None):
    """Semantic search scoped to session_id. Returns [{"text", "distance"}], nearest first."""
    top_k = top_k or config.MEMORY_TOP_K
    collection = get_collection()
    if collection.count() == 0:
        return []

    query_embedding = get_embedder().encode([query]).tolist()[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        where={"session_id": session_id},
    )

    docs      = results.get("documents", [[]])[0]
    distances = results.get("distances", [[]])[0]
    return [
        {"text": doc, "distance": dist}
        for doc, dist in zip(docs, distances)
        if dist <= config.MEMORY_MAX_DISTANCE
    ]


def clear_session(session_id):
    """Deletes every stored exchange for this session."""
    collection = get_collection()
    collection.delete(where={"session_id": session_id})
