from pathlib import Path
import chromadb

project_root = Path(__file__).resolve().parents[2]
chroma_path = project_root / "Rag" / "chromadb"
client = chromadb.PersistentClient(path=str(chroma_path))

print("CHROMA_PATH=" + str(chroma_path))
for collection in client.list_collections():
    print(f"COLLECTION={collection.name}; COUNT={collection.count()}")
