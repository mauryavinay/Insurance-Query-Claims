from pathlib import Path

chunk_file = Path(__file__).resolve().parents[1] / "chunking" / "acko_chunks.jsonl"
count = sum(1 for line in chunk_file.open("r", encoding="utf-8") if line.strip())
print(f"CHUNK_FILE={chunk_file}")
print(f"CHUNK_LINES={count}")
