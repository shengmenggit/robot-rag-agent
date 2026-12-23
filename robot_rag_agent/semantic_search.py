import os
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

os.environ["HF_HOME"] = str(
    BASE_DIR / ".cache" / "huggingface"
)


from sentence_transformers import SentenceTransformer
from vector_utils import cosine_similarity


CHUNKS_PATH = (
    BASE_DIR / "data" / "processed" / "chunks.json"
)


embedding_model = SentenceTransformer(
    "intfloat/multilingual-e5-small",
    device="cpu"
)


def get_score(item):
    return item["score"]


def get_score(item):
    return item["score"]


def filter_results(results, min_score, top_k):

    filtered = []

    for item in results:

        if item["score"] >= min_score:

            filtered.append(item)

    filtered = sorted(
        filtered,
        key=get_score,
        reverse=True
    )

    return filtered[:top_k]


def semantic_search(chunks, question, product_model, top_k=3):

    results = []

    question_vector = embedding_model.encode(
        "query: " + question
    )

    for item in chunks:

        # 保留之前的型号过滤功能
        if item["model"] != product_model:
            continue

        document_vector = embedding_model.encode(
            "passage: " + item["content"]
        )

        score = cosine_similarity(
            question_vector,
            document_vector
        )

        result = {
            "id": item["id"],
            "model": item["model"],
            "page": item["page"],
            "source": item["source"],
            "source_url": item["source_url"],
            "content": item["content"],
            "score": float(score)
        }

        results.append(result)

    results = sorted(
        results,
        key=get_score,
        reverse=True
    )

    return results[:top_k]


with open(CHUNKS_PATH, "r", encoding="utf-8") as file:

    chunks = json.load(file)


question = input("请输入你的问题：").strip()

product_model = input("请输入产品型号：").strip()


results = semantic_search(
    chunks,
    question,
    product_model,
    top_k=3
)


for item in results:

    print("知识编号：", item["id"])
    print("产品型号：", item["model"])
    print("相似度：", item["score"])
    print("来源页码：", item["page"])
    print("知识正文：", item["content"])
    print("--------------------")