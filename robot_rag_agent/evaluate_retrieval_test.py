import hashlib
import json
import os
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean


BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR / "data" / "evaluation" / "acceptance_v1.json"
)

CHUNKS_PATH = (
    BASE_DIR / "data" / "processed" / "chunks.json"
)

EVAL_DIR = BASE_DIR / "data" / "evaluation"


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def score(items, groups):
    ids = [item["id"] for item in items[:5]]

    # 同组中的不同编号，是可以互相替代的证据。
    required = [set(group["ids"]) for group in groups]

    if not required or any(not group for group in required):
        raise ValueError("有依据问题的证据组不能为空。")

    relevant = set().union(*required)

    first_rank = next(
        (
            rank
            for rank, item_id in enumerate(ids, start=1)
            if item_id in relevant
        ),
        None
    )

    return {
        "ids": ids,
        "recall_at_3": mean(
            bool(set(ids[:3]) & group)
            for group in required
        ),
        "recall_at_5": mean(
            bool(set(ids) & group)
            for group in required
        ),
        "complete_at_3": int(
            all(set(ids[:3]) & group for group in required)
        ),
        "mrr_at_5": 1 / first_rank if first_rank else 0.0
    }


def load_dataset():
    data = json.loads(
        DATA_PATH.read_text(encoding="utf-8-sig")
    )

    payload = dict(data)
    fingerprint = payload.pop("dataset_sha256")

    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":")
    )

    if sha256(canonical.encode("utf-8")) != fingerprint:
        raise ValueError(
            "题集指纹不匹配，请保留原题集，"
            "不要按结果修改标准答案。"
        )

    raw = CHUNKS_PATH.read_bytes()

    if sha256(raw) != data["knowledge_sha256"]:
        raise ValueError(
            "当前chunks.json与题集记录的知识库版本不同，"
            "请先核对版本。"
        )

    chunks = json.loads(raw.decode("utf-8-sig"))
    lookup = {item["id"]: item for item in chunks}

    if (
        len(lookup) != len(chunks)
        or len(chunks) != data["knowledge_count"]
    ):
        raise ValueError("知识库数量或编号不正确。")

    cases = [
        case
        for case in data["cases"]
        if case["expected_status"] == "answered"
    ]

    if len(cases) != data["retrieval_denominator"]:
        raise ValueError("有依据问题数量不正确。")

    for case in cases:
        for group in case["evidence_groups"]:
            for item_id in group["ids"]:
                if (
                    item_id not in lookup
                    or lookup[item_id]["model"]
                    != case["product_model"]
                ):
                    raise ValueError(
                        f"标准证据缺失或型号错误：{item_id}"
                    )

    return data, cases, lookup


def main():
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")

    if not os.getenv("DEEPSEEK_API_KEY"):
        raise ValueError(
            "未读取到DEEPSEEK_API_KEY，请检查项目.env。"
        )

    data, cases, lookup = load_dataset()

    versions = {
        name: sha256((BASE_DIR / name).read_bytes())
        for name in (
            "query_rewrite.py",
            "chroma_store.py",
            "bm25_search.py",
            "hybrid_search.py",
            "reranker.py"
        )
    }

    rewrite_signature = json.dumps(
        {
            "source": versions["query_rewrite.py"],
            "model": os.getenv(
                "DEEPSEEK_MODEL",
                "deepseek-flash"
            ),
            "base_url": os.getenv(
                "DEEPSEEK_BASE_URL",
                "https://api.deepseek.com"
            )
        },
        sort_keys=True
    )

    cache_dir = EVAL_DIR / "query_cache" / (
        data["dataset_sha256"][:12]
        + "_"
        + sha256(rewrite_signature.encode("utf-8"))[:12]
    )

    cache_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"题集共100条；本轮评测有依据的{len(cases)}条。"
    )

    print(
        "首次运行会调用自动查询改写；已有缓存会复用。"
        "不会生成客服回答。",
        flush=True
    )

    started = time.perf_counter()

    from query_rewrite import rewrite_query
    from hybrid_search import search_hybrid
    from reranker import rerank_results
    from chroma_store import collection
    from evaluate_retrieval_dev import (
        DEV_CASES,
        validate_results
    )

    configuration = collection.configuration

    if configuration.get("hnsw", {}).get("space") != "cosine":
        raise ValueError("现有集合没有采用cosine，本轮停止。")

    if collection.count() != len(lookup):
        raise ValueError("数据库记录数量与知识库不一致。")

    # 用开发题预热，不计入正式成绩。
    first = DEV_CASES[0]

    warmup = search_hybrid(
        first["question"],
        first["product_model"],
        keyword_query=first["keyword_query"],
        recall_k=8,
        top_k=8
    )

    rerank_results(
        first["keyword_query"],
        warmup["results"],
        top_k=5
    )

    warmup_seconds = time.perf_counter() - started

    print(
        f"加载和预热完成：{warmup_seconds:.2f}秒。",
        flush=True
    )

    names = ("vector", "hybrid", "hybrid_rerank")

    rows = []
    new_rewrites = 0
    cache_hits = 0

    for index, case in enumerate(cases, start=1):
        cache_path = cache_dir / (case["id"] + ".json")
        stage = time.perf_counter()

        if cache_path.exists():
            cached = json.loads(
                cache_path.read_text(encoding="utf-8")
            )

            if (
                cached["question"] != case["question"]
                or cached["product_model"]
                != case["product_model"]
            ):
                raise ValueError("查询缓存与题目不一致。")

            rewritten = cached["rewrite"]
            cache_hits += 1
            cache_hit = True

        else:
            # 只提供问题和型号，不提供参考答案或标准证据。
            rewritten = rewrite_query(
                case["question"],
                history=[],
                product_model=case["product_model"]
            )

            new_rewrites += 1

            cached = {
                "question": case["question"],
                "product_model": case["product_model"],
                "rewrite": rewritten
            }

            temporary = cache_path.with_suffix(".tmp")

            temporary.write_text(
                json.dumps(
                    cached,
                    ensure_ascii=False,
                    indent=2
                ),
                encoding="utf-8"
            )

            temporary.replace(cache_path)
            cache_hit = False

        query_seconds = time.perf_counter() - stage
        groups = case["evidence_groups"]

        metrics = {
            name: score([], groups)
            for name in names
        }

        retrieval_seconds = None
        rerank_seconds = None

        blocked = bool(rewritten["needs_clarification"])

        # 有依据问题被错误要求澄清，也保留在分母中，
        # 本轮按没有检索到证据计分，不把它排除。
        if not blocked:
            question = rewritten["resolved_question"]
            keywords = rewritten["keyword_query"]

            stage = time.perf_counter()

            output = search_hybrid(
                question,
                case["product_model"],
                keyword_query=keywords,
                recall_k=8,
                top_k=8
            )

            retrieval_seconds = time.perf_counter() - stage

            for field in (
                "vector_results",
                "bm25_results",
                "results"
            ):
                validate_results(
                    output[field],
                    lookup,
                    case["product_model"]
                )

            stage = time.perf_counter()

            reranked = rerank_results(
                keywords,
                output["results"],
                top_k=5
            )

            rerank_seconds = time.perf_counter() - stage

            validate_results(
                reranked,
                lookup,
                case["product_model"]
            )

            methods = {
                "vector": output["vector_results"],
                "hybrid": output["results"],
                "hybrid_rerank": reranked
            }

            for name, items in methods.items():
                metrics[name] = score(items, groups)

        rows.append({
            "id": case["id"],
            "product_model": case["product_model"],
            "question": case["question"],
            "rewrite": rewritten,
            "rewrite_cache_hit": cache_hit,
            "query_preparation_seconds": query_seconds,
            "blocked_by_clarification": blocked,
            "hybrid_retrieval_seconds": retrieval_seconds,
            "rerank_seconds": rerank_seconds,
            "metrics": metrics
        })

        print(
            f"[{index:02d}/{len(cases)}] {case['id']} "
            f"| 改写:{rewritten['status']} "
            f"| Recall@5 "
            f"向量:{metrics['vector']['recall_at_5']:.0%} "
            f"混合:{metrics['hybrid']['recall_at_5']:.0%} "
            f"重排:{metrics['hybrid_rerank']['recall_at_5']:.0%}",
            flush=True
        )

    fields = (
        "recall_at_3",
        "recall_at_5",
        "complete_at_3",
        "mrr_at_5"
    )

    summary = {
        name: {
            field: mean(
                row["metrics"][name][field]
                for row in rows
            )
            for field in fields
        }
        for name in names
    }

    print("\n冻结题集：80条有依据问题的检索结果")
    print("方法                 Recall@3  Recall@5  完整证据@3  MRR@5")

    for name, values in summary.items():
        print(
            f"{name:<20} "
            f"{values['recall_at_3']:>7.1%}  "
            f"{values['recall_at_5']:>7.1%}  "
            f"{values['complete_at_3']:>9.1%}  "
            f"{values['mrr_at_5']:.3f}"
        )

    report = {
        "split": "test",
        "scope": (
            "自动改写后的检索评测；"
            "不包含最终回答、拒答或澄清正确率"
        ),
        "dataset_version": data["dataset_version"],
        "dataset_sha256": data["dataset_sha256"],
        "knowledge_sha256": data["knowledge_sha256"],
        "question_count": len(rows),
        "created_at": datetime.now().astimezone().isoformat(),
        "source_sha256": versions,
        "collection_configuration": configuration,
        "recall_per_route": 8,
        "rrf_candidates": 8,
        "evaluation_top_k": 5,
        "warmup_seconds": warmup_seconds,
        "new_rewrite_function_calls": new_rewrites,
        "rewrite_cache_hits": cache_hits,
        "rewrite_status_counts": dict(
            Counter(
                row["rewrite"]["status"]
                for row in rows
            )
        ),
        "blocked_by_clarification": sum(
            row["blocked_by_clarification"]
            for row in rows
        ),
        "summary": summary,
        "details": rows
    }

    report_dir = EVAL_DIR / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    report_path = report_dir / (
        f"retrieval_test_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    )

    with report_path.open("x", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

    print(
        "新增改写函数调用：",
        new_rewrites,
        "；缓存复用：",
        cache_hits
    )

    print(
        "被改写环节要求澄清、按漏检计入的有依据问题：",
        report["blocked_by_clarification"]
    )

    print("详细报告：", report_path)

    print(
        "本轮未评测最终回答，另外20条拒答/澄清题"
        "留待完整服务评测。"
    )


if __name__ == "__main__":
    main()