from __future__ import annotations

import datetime
import shutil
from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_PATH = PROJECT_ROOT / "Rag" / "chromadb"
COLLECTION_NAME = "acko_policy_chunks"

stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
backup_path = PROJECT_ROOT / "Rag" / "chromadb_backups" / f"chromadb-{stamp}"
backup_path.parent.mkdir(parents=True, exist_ok=True)
shutil.copytree(CHROMA_PATH, backup_path)

client = chromadb.PersistentClient(path=str(CHROMA_PATH))
before = [(collection.name, collection.count()) for collection in client.list_collections()]

if any(collection.name == COLLECTION_NAME for collection in client.list_collections()):
    client.delete_collection(COLLECTION_NAME)

after = [(collection.name, collection.count()) for collection in client.list_collections()]
print(f"BACKUP={backup_path}")
print(f"BEFORE={before}")
print(f"AFTER={after}")
