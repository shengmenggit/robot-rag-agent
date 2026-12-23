import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR / "data" / "processed" / "documents.json"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "chunks.json"


def build_chunks(documents):
    all_chunks = []
    for document in documents:
        content = clean_text(document["content"])
        chunks = split_text(
            content,chunk_size=500,overlap=100
        )
        for index,chunk in enumerate(chunks,start=1):
            item = {
                "id" : f"{document['id']}-C{index}",
                "model": f"{document['model']}",
                "source": document["source"],
                "source_url": document["source_url"],
                "page": document["page"],
                "content": chunk
            }

            all_chunks.append(item)
    return all_chunks

def clean_text(text):
    clean_lines=[]
    for line in text.splitlines():
        line =" ".join(line.split())
        if not line :
            continue
        clean_lines.append(line)
    return "\n".join(clean_lines)


def split_text(text,chunk_size=500,overlap=100):
    if chunk_size<=0:
        raise ValueError("切分长度必须大于0")
    if overlap <0 or overlap>=chunk_size:
        raise ValueError("重叠长度不合法")
    chunks = []
    start = 0
    while start <len(text):
        end = min(start+chunk_size,len(text))
        chunk = text[start:end]
        chunks.append(chunk)
        if end == len(text):
            break
        start = end -overlap
    return chunks


def check_chunks(chunks, max_size):

    report = {
        "total": len(chunks),
        "empty": 0,
        "too_long": 0
    }

    for item in chunks:

        text = item.get("content")

        if not text or not text.strip():
            report["empty"] += 1
            continue

        if len(text) > max_size:
            report["too_long"] += 1

    return report

if __name__ == "__main__":

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        documents = json.load(file)

    chunks = build_chunks(documents)

    report = check_chunks(chunks, max_size=500)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("输入文档记录数：", len(documents))
    print("切分后的知识块数量：", len(chunks))
    print("质量检查结果：", report)
    print("数据保存至：", OUTPUT_PATH)