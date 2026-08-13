"""
retriever.py — the RAG engine: PDF loading, chunking, embedding, and
vector search over the project's own documentation.

Everything here is self-contained behind retrieve(query) -> chunks.
app.py never touches chromadb or the embedding model directly, so
swapping either one later doesn't require touching app.py.
"""

import os
import glob

from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer

import config

# Both the embedding model and the Chroma collection are expensive to
# create (model load, disk open), so each is built once per process and
# reused — not once per request.
_embedder = None
_collection = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(config.EMBEDDING_MODEL)
    return _embedder


def get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=config.CHROMA_DIR)
        _collection = client.get_or_create_collection(config.COLLECTION_NAME)
    return _collection


def load_pdf_text(path):
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_text(text, chunk_size=None, overlap=None):
    """Splits text into overlapping word-based chunks. Word-based (not
    char-based) so chunk_size roughly tracks token count regardless of
    how verbose the source text is."""
    chunk_size = chunk_size or config.CHUNK_SIZE_WORDS
    overlap = overlap or config.CHUNK_OVERLAP_WORDS

    words = text.split()
    if not words:
        return []

    chunks = []
    step = max(chunk_size - overlap, 1)
    for start in range(0, len(words), step):
        piece = " ".join(words[start:start + chunk_size])
        if piece.strip():
            chunks.append(piece)
        if start + chunk_size >= len(words):
            break
    return chunks


def load_documents(docs_dir=None):
    """Returns [{"source": filename, "text": chunk}, ...] for every PDF
    in docs_dir, already split into chunks."""
    docs_dir = docs_dir or config.DOCS_DIR
    records = []
    for path in sorted(glob.glob(os.path.join(docs_dir, "*.pdf"))):
        filename = os.path.basename(path)
        text = load_pdf_text(path)
        for chunk in chunk_text(text):
            records.append({"source": filename, "text": chunk})
    return records


def retrieve(query, top_k=None):
    """Returns the top_k most relevant chunks for `query`, nearest first:
    [{"text": ..., "source": ..., "distance": ...}, ...].

    Returns [] if the knowledge base hasn't been built yet (or is empty)
    instead of raising, so /chat degrades to a plain LLM call rather than
    erroring out when someone forgets to run setup_knowledge_base.py.
    """
    top_k = top_k or config.RAG_TOP_K
    collection = get_collection()
    if collection.count() == 0:
        return []

    query_embedding = get_embedder().encode(query).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
    )

    hits = []
    for text, meta, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        if distance <= config.RAG_MAX_DISTANCE:
            hits.append({"text": text, "source": meta["source"], "distance": distance})
    return hits
