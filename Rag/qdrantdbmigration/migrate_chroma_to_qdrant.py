#!/usr/bin/env python3
"""Copy a persistent Chroma collection (documents, embeddings, metadata) into Qdrant.

Setup:
    pip install chromadb qdrant-client

Dry run first (reads Chroma only, writes nothing):
    python migrate_chroma_to_qdrant.py --chroma-path Rag/chromadb \
        --chroma-collection acko_policy_chunks --dry-run

Real run:
    python migrate_chroma_to_qdrant.py --chroma-path Rag/chromadb \
        --chroma-collection acko_policy_chunks --qdrant-collection acko_policy_chunks

Qdrant point IDs are UUIDs derived from stable Chroma IDs. The original Chroma ID
is retained in the payload as ``chroma_id`` and document text under ``text``.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import uuid
from pathlib import Path

import chromadb
from qdrant_client import QdrantClient, models

DISTANCES = {
    "cosine": models.Distance.COSINE,
    "l2": models.Distance.EUCLID,
    "ip": models.Distance.DOT,
}
DEFAULT_INDEX_FIELDS = "tenant_id,policy_id,doc_type,access_role,chunk_type,clause_id"


def point_id(chroma_id: str) -> str:
    """Stable UUID derived from the Chroma ID."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"chroma:{chroma_id}"))


def to_list(vector) -> list[float]:
    return vector.tolist() if hasattr(vector, "tolist") else list(vector)


def load_qdrant_config() -> tuple[str, str]:
    """Load Qdrant settings from environment variables or local JSON config."""
    config_path = Path(__file__).resolve().with_name("qdrant_config.json")
    config: dict[str, str] = {}

    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as source:
            loaded = json.load(source)
            if isinstance(loaded, dict):
                config = {
                    "url": str(loaded.get("url", "")),
                    "api_key": str(loaded.get("api_key", "")),
                }

    url = os.environ.get("QDRANT_URL") or config.get("url", "")
    api_key = os.environ.get("QDRANT_API_KEY") or config.get("api_key", "")
    return url, api_key


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chroma-path", required=True, help="Folder used by chromadb.PersistentClient")
    ap.add_argument("--chroma-collection", required=True)
    ap.add_argument("--qdrant-collection", default=None, help="Defaults to the Chroma collection name")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--recreate", action="store_true", help="Delete the Qdrant collection first if it exists")
    ap.add_argument("--index-fields", default=DEFAULT_INDEX_FIELDS,
                    help="Comma-separated payload fields to index for fast filtering")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    target = args.qdrant_collection or args.chroma_collection

    src = chromadb.PersistentClient(path=args.chroma_path).get_collection(args.chroma_collection)
    total = src.count()
    space = (src.metadata or {}).get("hnsw:space", "l2")
    print(f"Chroma '{args.chroma_collection}': {total} records, distance space = {space}")
    if total == 0:
        print("Nothing to migrate.")
        return 1

    first = src.get(limit=1, include=["embeddings", "metadatas"])
    if first["embeddings"] is None or len(first["embeddings"] ) == 0:
        print("This collection has no stored embeddings; re-embed the chunks instead.", file=sys.stderr)
        return 2
    dim = len(to_list(first["embeddings"][0]))
    print(f"Embedding dimension = {dim}; metadata fields = {sorted((first['metadatas'][0] or {}).keys())}")
    if args.dry_run:
        print("Dry run complete; nothing was written.")
        return 0

    qdrant_url, qdrant_api_key = load_qdrant_config()
    if not qdrant_url:
        print("Missing Qdrant URL in qdrant_config.json or QDRANT_URL.", file=sys.stderr)
        return 2
    if not qdrant_api_key:
        print("Missing Qdrant API key in qdrant_config.json or QDRANT_API_KEY.", file=sys.stderr)
        return 2

    dst = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    if args.recreate and dst.collection_exists(target):
        dst.delete_collection(target)
    if not dst.collection_exists(target):
        dst.create_collection(
            collection_name=target,
            vectors_config=models.VectorParams(size=dim, distance=DISTANCES.get(space, models.Distance.COSINE)),
        )

    done = 0
    while done < total:
        batch = src.get(limit=args.batch_size, offset=done, include=["documents", "metadatas", "embeddings"])
        ids = batch["ids"]
        if not ids:
            break
        points = []
        for i, cid in enumerate(ids):
            payload = dict(batch["metadatas"][i] or {})
            payload["text"] = batch["documents"][i]
            payload["chroma_id"] = cid
            points.append(models.PointStruct(
                id=point_id(cid),
                vector=to_list(batch["embeddings"][i]),
                payload=payload,
            ))
        dst.upsert(collection_name=target, points=points, wait=True)
        done += len(ids)
        print(f"  copied {done}/{total}")

    for field in [f.strip() for f in args.index_fields.split(",") if f.strip()]:
        if dst.collection_exists(target):
            dst.create_payload_index(target, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD)

    copied = dst.count(collection_name=target, exact=True).count
    print(f"Qdrant '{target}': {copied} points (Chroma had {total}) -> {'OK' if copied == total else 'MISMATCH'}")

    sample = src.get(limit=min(total, 200), include=["documents"])
    pick = random.sample(range(len(sample["ids"])), k=min(3, len(sample["ids"])))
    got = dst.retrieve(target, ids=[point_id(sample["ids"][i]) for i in pick], with_payload=True)
    by_id = {g.payload["chroma_id"]: g.payload["text"] for g in got if g.payload}
    ok = len(got) == len(pick) and all(
        by_id.get(sample["ids"][i]) == sample["documents"][i]
        for i in pick
    )
    print(f"Spot check of {len(pick)} records: {'OK' if ok else 'FAILED'}")
    return 0 if copied == total and ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
