"""
setup_knowledge_base.py — (re)builds the vector index retriever.py reads
from. Run it once to start, and again any time you add, remove, or
replace a PDF in docs/.

Usage:
    python setup_knowledge_base.py

It always rebuilds the collection from scratch rather than appending, so
a removed or replaced PDF can never leave stale chunks behind.
"""

import chromadb

import config
from retriever import load_documents, get_embedder


def main():
    records = load_documents()
    if not records:
        print(f"No PDFs found in {config.DOCS_DIR}/ — add some and rerun.")
        return

    sources = sorted(set(r["source"] for r in records))
    print(f"Loaded {len(records)} chunks from {len(sources)} file(s): "
          f"{', '.join(sources)}")

    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    existing = [c.name for c in client.list_collections()]
    if config.COLLECTION_NAME in existing:
        client.delete_collection(config.COLLECTION_NAME)
    collection = client.create_collection(config.COLLECTION_NAME)

    print(f"Embedding with {config.EMBEDDING_MODEL} (first run downloads "
          f"the model, ~90MB)...")
    embedder = get_embedder()
    embeddings = embedder.encode([r["text"] for r in records]).tolist()

    collection.add(
        ids=[f"chunk-{i}" for i in range(len(records))],
        documents=[r["text"] for r in records],
        metadatas=[{"source": r["source"]} for r in records],
        embeddings=embeddings,
    )

    print(f"Indexed {collection.count()} chunks into "
          f"'{config.COLLECTION_NAME}' at {config.CHROMA_DIR}/")


if __name__ == "__main__":
    main()
