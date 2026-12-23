import json
import time
from pathlib import Path
from threading import Lock

from langchain.tools import tool

from bm25_search import normalize_model
from hybrid_search import search_hybrid
from reranker import rerank_results


BASE_DIR = Path(__file__).resolve().parent

CHUNKS_PATH = (
    BASE_DIR / "data" / "processed" / "chunks.json"
)


def build_manual_tools(product_model):

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    available_models = {}

    for item in chunks:

        available_models[
            normalize_model(item["model"])
        ] = item["model"]

    model_key = normalize_model(product_model)

    if model_key not in available_models:
        raise ValueError("知识库中没有这个产品型号。")

    actual_model = available_models[model_key]

    # 每次Agent请求使用独立的证据和轨迹
    evidence = {}
    tool_trace = []

    # 防止同一Agent同时执行多个本地模型检索
    tool_lock = Lock()

    @tool
    def search_manual(query: str, english_keywords: str) -> str:
        """检索当前锁定型号的产品说明书。

        query是完整的检索问题。
        english_keywords是简短英文检索词。
        返回经过混合检索和重排的说明书资料。
        """

        with tool_lock:

            started = time.perf_counter()

            query = query.strip()
            english_keywords = english_keywords.strip()

            entry = {
                "tool": "search_manual",
                "product_model": actual_model,
                "query": query,
                "english_keywords": english_keywords,
                "status": "running",
                "ids": [],
                "elapsed_seconds": 0.0
            }

            tool_trace.append(entry)

            error = None

            if len(tool_trace) > 3:
                error = "检索次数已到上限，请根据已有资料完成回答或拒答。"

            elif not query or len(query) > 1000:
                error = "请提供不超过1000个字符的完整检索问题。"

            elif (
                not english_keywords
                or len(english_keywords) > 200
                or not english_keywords.isascii()
            ):
                error = "请提供不超过200个字符的英文检索词。"

            if error:

                entry["status"] = "blocked"
                entry["error"] = error

                return json.dumps(
                    {"error": error, "documents": []},
                    ensure_ascii=False
                )

            print(
                f"\n实际执行工具：search_manual"
                f" | 型号：{actual_model}",
                flush=True
            )

            search_output = search_hybrid(
                query,
                actual_model,
                keyword_query=english_keywords,
                recall_k=8,
                top_k=8
            )

            results = rerank_results(
                english_keywords,
                search_output["results"],
                top_k=3
            )

            documents = []

            for item in results:

                if normalize_model(item["model"]) != model_key:
                    raise ValueError("检索结果出现型号不一致。")

                evidence[item["id"]] = item

                documents.append({
                    "id": item["id"],
                    "model": item["model"],
                    "page": item["page"],
                    "source": item["source"],
                    "source_url": item["source_url"],
                    "content": item["content"]
                })

            entry["ids"] = [
                item["id"] for item in results
            ]

            entry["status"] = "ok" if results else "empty"

            entry["elapsed_seconds"] = round(
                time.perf_counter() - started,
                3
            )

            print(
                "工具返回知识编号：",
                entry["ids"],
                flush=True
            )

            return json.dumps(
                {
                    "product_model": actual_model,
                    "documents": documents
                },
                ensure_ascii=False
            )

    return (
        [search_manual],
        evidence,
        tool_trace,
        actual_model
    )