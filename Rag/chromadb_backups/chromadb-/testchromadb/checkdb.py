from pathlib import Path
import chromadb

# Resolve the database from the project root, regardless of terminal working directory.
project_root = Path(__file__).resolve().parents[3]
chroma_path = project_root / "Rag" / "chromadb"

client = chromadb.PersistentClient(path=str(chroma_path))

collections = client.list_collections()
print("Collections:", [collection.name for collection in collections])

col = client.get_collection("acko_policy_chunks")
print("Count:", col.count())

data = col.get(limit=5, include=["documents", "metadatas", "embeddings"])
for i, doc_id in enumerate(data["ids"]):
    print("ID:", doc_id)
    print("Metadata:", data["metadatas"][i])
    print("Text:", data["documents"][i][:200])
    print("Embedding dims:", len(data["embeddings"][i]))
    print("---")