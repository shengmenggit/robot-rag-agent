import json
from pathlib import Path

from chroma_store import search_index
from bm25_search import search_bm25


BASE_DIR = Path(__file__).resolve().parent

CHUNKS_PATH = (
    BASE_DIR / "data" / "processed" / "chunks.json"
)


def get_rrf_score(item):
    return item["rrf_score"]


def rrf_fuse(
    vector_results,
    bm25_results,
    rrf_k=60,
    top_k=3
):

    if rrf_k <= 0:
        raise ValueError("rrf_k 必须大于0")

    if top_k <= 0:
        raise ValueError("top_k 必须大于0")

    fused = {}

    result_groups = [
        ("vector", vector_results),
        ("bm25", bm25_results)
    ]

    for method, results in result_groups:

        seen_ids = []

        for rank, item in enumerate(results, start=1):

            item_id = item["id"]

            # 防止同一路中重复出现的编号被重复计分
            if item_id in seen_ids:
                continue

            seen_ids.append(item_id)

            if item_id not in fused:

                fused[item_id] = item.copy()

                fused[item_id]["rrf_score"] = 0.0
                fused[item_id]["vector_rank"] = None
                fused[item_id]["bm25_rank"] = None

            # RRF 使用排名计算贡献，不直接相加原始分数
            fused[item_id]["rrf_score"] += (
                1 / (rrf_k + rank)
            )

            if method == "vector":

                fused[item_id]["vector_rank"] = rank

                fused[item_id]["vector_score"] = (
                    item["vector_score"]
                )

            elif method == "bm25":

                fused[item_id]["bm25_rank"] = rank

                fused[item_id]["bm25_score"] = (
                    item["bm25_score"]
                )

    results = sorted(
        fused.values(),
        key=get_rrf_score,
        reverse=True
    )

    return results[:top_k]


def search_hybrid(
    question,
    product_model,
    keyword_query=None,
    recall_k=8,
    top_k=3
):

    if recall_k <= 0:
        raise ValueError("recall_k 必须大于0")

    if top_k <= 0:
        raise ValueError("top_k 必须大于0")

    question = question.strip()
    product_model = product_model.strip()

    if not question or not product_model:
        raise ValueError("问题和产品型号不能为空")

    # 暂时允许手动提供英文关键词。
    # 没有提供时，BM25 使用原问题检索。
    if keyword_query is None or not keyword_query.strip():

        keyword_query = question

    else:

        keyword_query = keyword_query.strip()

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    vector_results = search_index(
        question,
        product_model,
        top_k=recall_k
    )

    bm25_results = search_bm25(
        chunks,
        keyword_query,
        product_model,
        top_k=recall_k
    )

    results = rrf_fuse(
        vector_results,
        bm25_results,
        rrf_k=60,
        top_k=top_k
    )

    return {
        "vector_results": vector_results,
        "bm25_results": bm25_results,
        "results": results
    }


def main():

    product_model = input("请输入产品型号：").strip()

    question = input("请输入你的问题：").strip()

    keyword_query = input(
        "请输入BM25英文关键词（直接回车则使用原问题）："
    ).strip()

    if not product_model or not question:

        print("产品型号和问题不能为空。")
        return

    output = search_hybrid(
        question,
        product_model,
        keyword_query=keyword_query,
        recall_k=8,
        top_k=3
    )

    print()
    print(
        "向量检索候选数量：",
        len(output["vector_results"])
    )

    print(
        "BM25检索候选数量：",
        len(output["bm25_results"])
    )

    if not output["bm25_results"]:

        print(
            "提示：BM25没有匹配结果，"
            "本次融合结果仅来自向量检索。"
        )

    if not output["results"]:

        print("没有找到候选知识。")
        return

    print("\n========== RRF融合结果 ==========")

    for rank, item in enumerate(output["results"], start=1):

        print("最终排名：", rank)
        print("知识编号：", item["id"])
        print("产品型号：", item["model"])
        print("来源页码：", item["page"])

        print(
            "向量检索排名：",
            item["vector_rank"]
        )

        print(
            "BM25检索排名：",
            item["bm25_rank"]
        )

        print(
            "RRF融合分数：",
            round(item["rrf_score"], 6)
        )

        print("知识正文：", item["content"])
        print("--------------------")


if __name__ == "__main__":
    main()