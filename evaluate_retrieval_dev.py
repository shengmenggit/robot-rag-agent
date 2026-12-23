import hashlib
import json
import platform
import time
from datetime import datetime
from pathlib import Path
from statistics import mean


BASE_DIR = Path(__file__).resolve().parent
CHUNKS_PATH = BASE_DIR / "data" / "processed" / "chunks.json"
REPORT_DIR = BASE_DIR / "data" / "evaluation" / "reports"

# 开发题用于调试，不能当作独立测试集。
# keyword_query 是固定人工检索词，不经过大模型改写。
# gold_ids 是标准证据，不会传给检索函数。
DEV_CASES = [
    {
        "id": "DEV001",
        "product_model": "S8",
        "question": "尘盒应该如何清理，清理频率是什么？",
        "keyword_query": "dustbin cleaning frequency how to clean",
        "gold_ids": ["S8-P10-S7-C1"],
        "expected_points": (
            "按需清理；取出、倒空、用清水清洗并晾干；不用清洁液。"
        )
    },
    {
        "id": "DEV002",
        "product_model": "S8",
        "question": "主刷建议多久清洁一次，多久更换一次？",
        "keyword_query": "main brushes clean replace interval",
        "gold_ids": ["S8-P10-S3-C1"],
        "expected_points": "每两周清洁一次，每6至12个月更换一次。"
    },
    {
        "id": "DEV003",
        "product_model": "S8",
        "question": "边刷多久清洁一次，多久更换一次？",
        "keyword_query": "side brush clean replace interval",
        "gold_ids": ["S8-P10-S4-C1"],
        "expected_points": "每月清洁一次，每3至6个月更换一次。"
    },
    {
        "id": "DEV004",
        "product_model": "S8",
        "question": "可水洗滤网多久清洁一次，多久更换一次？",
        "keyword_query": "washable filter clean replace interval",
        "gold_ids": ["S8-P10-S8-C1"],
        "expected_points": "每两周清洁一次，每6至12个月更换一次。"
    },
    {
        "id": "DEV005",
        "product_model": "S8",
        "question": "清扫能力下降或者漏灰，说明书列出了哪些可能原因？",
        "keyword_query": "poor cleaning ability dust falling out",
        "gold_ids": ["S8-P12-C5"],
        "expected_points": (
            "尘盒已满、滤网堵塞、主刷卡住，需要相应清空或清理。"
        )
    },
    {
        "id": "DEV006",
        "product_model": "Q5 Pro",
        "question": "尘盒和可水洗滤网多久清洁一次，滤网多久更换一次？",
        "keyword_query": "dustbin washable filter clean replace interval",
        "gold_ids": ["Q5 Pro-P9-C2"],
        "expected_points": "每周清洁，滤网每6至12个月更换一次。"
    },
    {
        "id": "DEV007",
        "product_model": "Q5 Pro",
        "question": "拖布多久清洁一次，多久更换一次？",
        "keyword_query": "mop cloth clean replace interval",
        "gold_ids": ["Q5 Pro-P9-C4"],
        "expected_points": "每次使用后清洁，每3至6个月更换一次。"
    },
    {
        "id": "DEV008",
        "product_model": "Q5 Pro",
        "question": "机器人长期不用时，应该如何处理电源，至少多久充一次电？",
        "keyword_query": (
            "battery long period unused turn off charge three months"
        ),
        "gold_ids": ["Q5 Pro-P9-C7"],
        "expected_points": (
            "关机，至少每三个月充一次电，以避免过度放电损坏电池。"
        )
    },
    {
        "id": "DEV009",
        "product_model": "Q5 Pro",
        "question": "说明书标注的充电时间是多少？",
        "keyword_query": "charging time hours",
        "gold_ids": ["Q5 Pro-P10-C1"],
        "expected_points": "小于6小时。"
    },
    {
        "id": "DEV010",
        "product_model": "Q5 Pro",
        "question": "怎样取出、倒空并用水清洗尘盒，清洗后何时装回？",
        "keyword_query": "dustbin remove empty clean water dry reinstall",
        "gold_ids": ["Q5 Pro-P9-C3", "Q5 Pro-P9-C4"],
        "expected_points": (
            "按卡扣向后滑出，取下滤网倒空，用清水轻摇清洗，"
            "彻底晾干再装回。"
        )
    }
]


def normalize_model(value):
    return value.strip().upper()


def load_and_check_cases():
    raw = CHUNKS_PATH.read_bytes()
    chunks = json.loads(raw.decode("utf-8-sig"))

    if not isinstance(chunks, list) or not chunks:
        raise ValueError("知识库必须是非空列表。")

    lookup = {}

    for item in chunks:
        item_id = item["id"]

        if item_id in lookup:
            raise ValueError(f"知识编号重复：{item_id}")

        lookup[item_id] = item

    case_ids = set()

    for case in DEV_CASES:
        if case["id"] in case_ids:
            raise ValueError("开发题编号重复。")

        case_ids.add(case["id"])

        if not case["gold_ids"]:
            raise ValueError("本轮只评测有标准证据的问题。")

        for item_id in case["gold_ids"]:
            if item_id not in lookup:
                raise ValueError(f"标准证据不存在：{item_id}")

            saved_model = normalize_model(lookup[item_id]["model"])
            requested_model = normalize_model(case["product_model"])

            if saved_model != requested_model:
                raise ValueError(f"标准证据型号不一致：{item_id}")

    knowledge_hash = hashlib.sha256(raw).hexdigest()

    return lookup, knowledge_hash


def validate_results(items, lookup, product_model):
    seen = set()

    for item in items:
        item_id = item["id"]

        if item_id in seen:
            raise ValueError(f"检索结果编号重复：{item_id}")

        seen.add(item_id)

        if item_id not in lookup:
            raise ValueError(
                f"数据库含有当前JSON中不存在的编号：{item_id}"
            )

        if item["content"] != lookup[item_id]["content"]:
            raise ValueError(
                f"索引正文与JSON不一致，请检查索引：{item_id}"
            )

        actual_model = normalize_model(item["model"])
        saved_model = normalize_model(lookup[item_id]["model"])

        if actual_model != saved_model:
            raise ValueError(f"索引型号与JSON不一致：{item_id}")

        if actual_model != normalize_model(product_model):
            raise ValueError(f"发现跨型号检索：{item_id}")


def calculate_metrics(items, gold_ids):
    ids = [item["id"] for item in items[:5]]
    gold = set(gold_ids)

    first_rank = next(
        (
            rank
            for rank, item_id in enumerate(ids, start=1)
            if item_id in gold
        ),
        None
    )

    return {
        "ids": ids,
        "recall_at_3": len(set(ids[:3]) & gold) / len(gold),
        "recall_at_5": len(set(ids) & gold) / len(gold),
        "complete_at_3": int(gold.issubset(set(ids[:3]))),
        "mrr_at_5": 1 / first_rank if first_rank else 0.0,
        "missing_at_5": sorted(gold - set(ids))
    }


def main():
    lookup, knowledge_hash = load_and_check_cases()

    print(f"知识块：{len(lookup)}；开发题：{len(DEV_CASES)}。")
    print(
        "加载已有模型并预热，不调用大模型回答接口……",
        flush=True
    )

    started = time.perf_counter()

    from hybrid_search import search_hybrid
    from reranker import rerank_results

    # 先运行一次，让模型加载完成。
    # 这次预热不计入逐题耗时和成绩。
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
        f"加载及预热完成：{warmup_seconds:.2f}秒；"
        "不计入下面的逐题耗时。",
        flush=True
    )

    rows = []

    for case in DEV_CASES:
        print(
            f"\n{case['id']} | {case['product_model']} | "
            f"{case['question']}",
            flush=True
        )

        started = time.perf_counter()

        output = search_hybrid(
            case["question"],
            case["product_model"],
            keyword_query=case["keyword_query"],
            recall_k=8,
            top_k=8
        )

        retrieval_seconds = time.perf_counter() - started

        for field in ("vector_results", "bm25_results", "results"):
            validate_results(
                output[field],
                lookup,
                case["product_model"]
            )

        started = time.perf_counter()

        reranked = rerank_results(
            case["keyword_query"],
            output["results"],
            top_k=5
        )

        rerank_seconds = time.perf_counter() - started

        validate_results(
            reranked,
            lookup,
            case["product_model"]
        )

        methods = {
            "vector": output["vector_results"][:5],
            "hybrid": output["results"][:5],
            "hybrid_rerank": reranked
        }

        metrics = {}

        for name, items in methods.items():
            metrics[name] = calculate_metrics(
                items,
                case["gold_ids"]
            )

            print(
                f"  {name}: {metrics[name]['ids']}",
                flush=True
            )

        rows.append({
            "case": case,
            "metrics": metrics,
            "hybrid_retrieval_seconds": retrieval_seconds,
            "rerank_seconds": rerank_seconds
        })

    names = ("vector", "hybrid", "hybrid_rerank")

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

    print("\n开发集汇总（不是独立测试集成绩）")
    print("方法                 Recall@3  Recall@5  完整证据@3  MRR@5")

    for name, result in summary.items():
        print(
            f"{name:<20} "
            f"{result['recall_at_3']:>7.1%}  "
            f"{result['recall_at_5']:>7.1%}  "
            f"{result['complete_at_3']:>9.1%}  "
            f"{result['mrr_at_5']:.3f}"
        )

    report = {
        "split": "development",
        "question_count": len(rows),
        "created_at": datetime.now().astimezone().isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "knowledge_count": len(lookup),
        "knowledge_sha256": knowledge_hash,
        "query_mode": "fixed_manual_english_keywords",
        "recall_per_route": 8,
        "rrf_candidates": 8,
        "evaluation_top_k": 5,
        "generation_evaluated": False,
        "warmup_seconds": warmup_seconds,
        "mean_hybrid_retrieval_seconds": mean(
            row["hybrid_retrieval_seconds"]
            for row in rows
        ),
        "mean_rerank_seconds": mean(
            row["rerank_seconds"]
            for row in rows
        ),
        "summary": summary,
        "details": rows
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    path = REPORT_DIR / (
        f"retrieval_dev_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    )

    with path.open("x", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

    print(
        "\n混合检索平均耗时："
        f"{report['mean_hybrid_retrieval_seconds']:.3f}秒"
    )

    print(
        "重排平均耗时："
        f"{report['mean_rerank_seconds']:.3f}秒"
    )

    print(f"详细报告已保存：{path}")


if __name__ == "__main__":
    main()