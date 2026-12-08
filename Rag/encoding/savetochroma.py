"""Create and populate a persistent ChromaDB collection.

This module owns all ChromaDB-specific operations. The database is stored on
disk under the project's Rag/chromadb directory and remains available after
the Python process exits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection


ChromaMetadata = dict[str, str | int | float | bool]


# The project-relative database location is resolved from this module's location:
# Rag/encoding/savetochroma.py -> project root -> Rag/chromadb.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHROMA_PATH = PROJECT_ROOT / "Rag" / "chromadb"


def to_chroma_metadata(metadata: dict[str, Any]) -> ChromaMetadata:
    """Convert arbitrary JSON metadata into scalar values accepted by ChromaDB."""
    result: ChromaMetadata = {}

    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            result[key] = value
        elif isinstance(value, list):
            result[key] = " > ".join(str(item) for item in value)
        else:
            result[key] = json.dumps(value, ensure_ascii=False)

    return result


def create_collection(collection_name: str, chroma_path: Path | str | None = None) -> Collection:
    """Create or retrieve a persistent Chroma collection on disk."""
    # PersistentClient writes Chroma's SQLite and index files in this directory.
    database_path = Path(chroma_path).resolve() if chroma_path else DEFAULT_CHROMA_PATH
    database_path.mkdir(parents=True, exist_ok=True)
    print(f"ChromaDB database_path: {database_path}")

    client = chromadb.PersistentClient(path=str(database_path))
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def add_batch(
    collection: Collection,
    ids: list[str],
    documents: list[str],
    embeddings: list[list[float]],
    metadatas: list[ChromaMetadata],
) -> None:
    """Insert or update one batch of embedded documents in ChromaDB."""
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )


def query_collection(
    collection: Collection,
    query_embedding: list[float],
    result_count: int,
) -> dict[str, Any]:
    """Search a Chroma collection using a precomputed query embedding."""
    return collection.query(
        query_embeddings=[query_embedding],
        n_results=max(1, min(result_count, collection.count())),
    )


def get_collection_count(collection: Collection) -> int:
    """Return the number of vectors stored in the collection."""
    return collection.count()
