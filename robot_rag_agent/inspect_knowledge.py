import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

path = BASE_DIR / "data" / "processed" / "chunks.json"

with open(path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

counts = {}

for item in chunks:
    model = item["model"]
    counts[model] = counts.get(model, 0) + 1

print("知识块总数：", len(chunks))
print("各型号数量：", counts)

print("\nS8第10页的知识编号：")

for item in chunks:
    if item["model"] == "S8" and item["page"] == 10:
        print(item["id"])