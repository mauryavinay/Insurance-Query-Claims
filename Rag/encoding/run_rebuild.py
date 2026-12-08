from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import chromadb

project_root = Path(__file__).resolve().parents[2]
python = project_root / ".venv" / "Scripts" / "python.exe"
encoder = project_root / "Rag" / "encoding" / "encode_chunks.py"
chunks = project_root / "Rag" / "chunking" / "acko_chunks.jsonl"
chroma = project_root / "Rag" / "chromadb"

command = [
    str(python), str(encoder),
    "--chunks", str(chunks),
    "--collection", "acko_policy_chunks",
    "--chroma-path", str(chroma),
    "--model", "bge-m3",
    "--batch-size", "32",
    "--timeout", "300",
    "--startup-wait", "30",
]

completed = subprocess.run(command, capture_output=True, text=True, timeout=1200)
print(completed.stdout)
print(completed.stderr)
if completed.returncode != 0:
    raise SystemExit(completed.returncode)

client = chromadb.PersistentClient(path=str(chroma))
collections = [(collection.name, collection.count()) for collection in client.list_collections()]
print("FINAL_COLLECTIONS=" + str(collections))
