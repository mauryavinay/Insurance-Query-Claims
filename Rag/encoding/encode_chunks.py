"""Encode chunked policy text with Ollama BGE-M3 and store it in in-memory ChromaDB.

Run from the project root:
    python Rag/encoding/encode_chunks.py

The script reads the JSONL output produced by Rag/chunking/chunk_pdfs.py,
requests embeddings from the local Ollama server, and creates an in-memory
Chroma collection containing documents and searchable metadata.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import requests
from savetochroma import (
    add_batch,
    create_collection,
    get_collection_count,
    query_collection,
    to_chroma_metadata,
)


def read_chunks(jsonl_path: Path) -> Iterator[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Read JSONL chunks and yield a stable ID, document text, and metadata."""
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {jsonl_path}")

    with jsonl_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
                text = record["text"]
                metadata = record["metadata"]
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid chunk record at line {line_number}: {exc}") from exc

            if not isinstance(text, str) or not text.strip():
                continue
            if not isinstance(metadata, dict):
                raise ValueError(f"Invalid metadata at line {line_number}")

            # The line number is stable for this JSONL file and makes IDs unique.
            yield f"chunk-{line_number}", text.strip(), metadata


def get_embeddings(
    texts: list[str],
    ollama_url: str,
    model: str,
    timeout_seconds: float,
) -> list[list[float]]:
    """Request embeddings for a batch of texts from Ollama BGE-M3."""
    response = requests.post(
        f"{ollama_url.rstrip('/')}/api/embed",
        json={"model": model, "input": texts},
        timeout=timeout_seconds,
    )
    response.raise_for_status()

    payload = response.json()
    embeddings = payload.get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != len(texts):
        raise ValueError(
            f"Ollama returned {len(embeddings) if isinstance(embeddings, list) else 0} "
            f"embeddings for {len(texts)} texts"
        )

    return embeddings


def wait_for_ollama(ollama_url: str, timeout_seconds: float) -> None:
    """Wait briefly for Ollama to become available and report a clear error."""
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None

    while time.monotonic() < deadline:
        try:
            response = requests.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=3)
            response.raise_for_status()
            return
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(1)

    raise RuntimeError(
        f"Cannot reach Ollama at {ollama_url}. Start Ollama and retry."
    ) from last_error


def parse_args() -> argparse.Namespace:
    """Define command-line options for chunk encoding."""
    project_root = Path(__file__).resolve().parents[2]

    parser = argparse.ArgumentParser(
        description="Encode ACKO JSONL chunks with Ollama BGE-M3 and load in-memory ChromaDB"
    )
    parser.add_argument(
        "--chunks",
        default=str(project_root / "Rag" / "chunking" / "acko_chunks.jsonl"),
        help="JSONL chunk file produced by chunk_pdfs.py",
    )
    parser.add_argument(
        "--collection",
        default="acko_policy_chunks",
        help="Name of the persistent Chroma collection",
    )
    parser.add_argument(
        "--chroma-path",
        default=None,
        help="Directory for persistent ChromaDB storage (default: Rag/chromadb)",
    )
    parser.add_argument("--model", default="bge-m3", help="Ollama embedding model")
    parser.add_argument(
        "--ollama-url",
        default="http://127.0.0.1:11434",
        help="Base URL of the local Ollama server",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Chunks per Ollama embedding request")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds")
    parser.add_argument("--startup-wait", type=float, default=10.0, help="Seconds to wait for Ollama")
    return parser.parse_args()


def main() -> int:
    """Encode chunks in batches and persist them to ChromaDB on disk."""
    args = parse_args()

    if args.batch_size < 1:
        print("--batch-size must be greater than zero", file=sys.stderr)
        return 2

    wait_for_ollama(args.ollama_url, args.startup_wait)

    collection = create_collection(args.collection, args.chroma_path)

    batch_ids: list[str] = []
    batch_documents: list[str] = []
    batch_metadata: list[dict[str, str | int | float | bool]] = []
    encoded_count = 0

    for chunk_id, text, source_metadata in read_chunks(Path(args.chunks).resolve()):
        batch_ids.append(chunk_id)
        batch_documents.append(text)
        batch_metadata.append(to_chroma_metadata(source_metadata))

        if len(batch_documents) == args.batch_size:
            embeddings = get_embeddings(
                batch_documents, args.ollama_url, args.model, args.timeout
            )
            add_batch(
                collection,
                batch_ids,
                batch_documents,
                embeddings,
                batch_metadata,
            )
            encoded_count += len(batch_documents)
            print(f"Encoded {encoded_count} chunks")

            batch_ids = []
            batch_documents = []
            batch_metadata = []

    # Ollama and Chroma also receive the final partial batch.
    if batch_documents:
        embeddings = get_embeddings(
            batch_documents, args.ollama_url, args.model, args.timeout
        )
        add_batch(
            collection,
            batch_ids,
            batch_documents,
            embeddings,
            batch_metadata,
        )
        encoded_count += len(batch_documents)

    print(
        f"Saved persistent Chroma collection '{args.collection}' "
        f"with {encoded_count} new/updated chunks and "
        f"{get_collection_count(collection)} stored vectors"
    )

    # Verify a retrieval path using a short claim-processing query.
    test_query = "What is covered for in-patient hospitalization?"
    test_embedding = get_embeddings([test_query], args.ollama_url, args.model, args.timeout)[0]
    results = query_collection(collection, test_embedding, min(3, get_collection_count(collection)))

    print("Example retrieval:")
    for document, metadata in zip(results["documents"][0], results["metadatas"][0]):
        citation = metadata.get("citation", "unknown source")
        print(f"- {citation}: {document[:180].replace(chr(10), ' ')}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
