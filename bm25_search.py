import json
from pathlib import Path

from rank_bm25 import BM25Okapi


BASE_DIR = Path(__file__).resolve().parent

CHUNKS_PATH = (
    BASE_DIR / "data" / "processed" / "chunks.json"
)


def tokenize(text):

    text = text.lower()

    punctuation = [
        ".", ",", ":", ";", "!", "?",
        "(", ")", "[", "]", "—", "–"
    ]

    for symbol in punctuation:
        text = text.replace(symbol, " ")

    return text.split()


def get_bm25_score(item):
    return item["bm25_score"]

def normalize_model(model):
    return model.strip().upper()

def search_bm25(chunks, query, product_model, top_k=3):

    if top_k <= 0:
        raise ValueError("top_k 必须大于0")
    product_model = normalize_model(product_model)
    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    # 1. 按型号筛选，并准备分词结果
    candidates = []
    tokenized_documents = []

    for item in chunks:
        item_model = normalize_model(item["model"])
        if item_model != product_model:
            continue

        tokens = tokenize(item["content"])

        if not tokens:
            continue

        candidates.append(item)
        tokenized_documents.append(tokens)

    if not candidates:
        return []

    # 2. 建立BM25统计并计算分数
    bm25 = BM25Okapi(tokenized_documents)

    scores = bm25.get_scores(query_tokens)

    results = []

    # 3. 将记录、分词结果、分数一一对应
    for item, tokens, score in zip(
        candidates,
        tokenized_documents,
        scores
    ):

        # 没有任何查询词匹配的记录，不加入候选结果
        has_match = False

        for word in query_tokens:
            if word in tokens:
                has_match = True
                break

        if not has_match:
            continue

        result = item.copy()
        result["bm25_score"] = float(score)

        results.append(result)

    # 4. 按分数降序排列，返回前K条
    results = sorted(
        results,
        key=get_bm25_score,
        reverse=True
    )

    return results[:top_k]


def main():

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    product_model = input("请输入产品型号：").strip()
    query = input("请输入检索词：").strip()

    if not product_model or not query:
        print("型号和检索词不能为空。")
        return

    results = search_bm25(
        chunks,
        query,
        product_model,
        top_k=3
    )

    if not results:
        print("没有匹配到查询词，请检查型号和查询语言。")
        return

    for item in results:

        print("知识编号：", item["id"])
        print("产品型号：", item["model"])
        print("BM25分数：", item["bm25_score"])
        print("来源页码：", item["page"])
        print("知识正文：", item["content"])
        print("--------------------")


if __name__ == "__main__":
    main()