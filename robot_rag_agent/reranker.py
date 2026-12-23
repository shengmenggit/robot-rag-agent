import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

HF_HOME = BASE_DIR / ".cache" / "huggingface"

os.environ["HF_HOME"] = str(HF_HOME)


from sentence_transformers import CrossEncoder


# 第一次使用时加载，之后在当前程序中复用
_reranker = None


def get_reranker():

    global _reranker

    if _reranker is None:

        print(
            "首次加载重排模型"
            "（如果没有本地缓存，需要先下载）……"
        )

        _reranker = CrossEncoder(
            "BAAI/bge-reranker-base",
            device="cpu",
            max_length=512,
            cache_folder=str(HF_HOME / "hub")
        )

        print("重排模型加载完成。")

    return _reranker


def get_rerank_score(item):
    return item["rerank_score"]


def rerank_results(query, results, top_k=3):

    if top_k <= 0:
        raise ValueError("top_k 必须大于0")

    query = query.strip()

    if not query:
        raise ValueError("重排查询不能为空")

    if not results:
        return []

    model = get_reranker()

    # 每一组输入包含：检索查询、候选正文
    pairs = []

    for item in results:

        pairs.append(
            (query, item["content"])
        )

    scores = model.predict(
        pairs,
        batch_size=4,
        show_progress_bar=False
    )

    ranked_results = []

    for item, score in zip(results, scores):

        result = item.copy()

        result["rerank_score"] = float(score)

        ranked_results.append(result)

    ranked_results = sorted(
        ranked_results,
        key=get_rerank_score,
        reverse=True
    )

    return ranked_results[:top_k]