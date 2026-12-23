import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from statistics import mean


BASE_DIR = Path(__file__).resolve().parent
EVAL_DIR = BASE_DIR / "data" / "evaluation"

REPORT_PATH = (
    EVAL_DIR
    / "reports"
    / "retrieval_test_20261223_134504_607950.json"
)


def main():
    data = json.loads(
        (EVAL_DIR / "acceptance_v1_1.json").read_text(
            encoding="utf-8-sig"
        )
    )

    report = json.loads(
        REPORT_PATH.read_text(encoding="utf-8-sig")
    )

    payload = {
        key: value
        for key, value in data.items()
        if key != "dataset_sha256"
    }

    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":")
    )

    if (
        hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        != data["dataset_sha256"]
    ):
        raise ValueError("修订题集指纹不正确。")

    if (
        data["annotation_revision"]["parent_dataset_sha256"]
        != report["dataset_sha256"]
    ):
        raise ValueError("修订题集与原报告不匹配。")

    raw = (
        BASE_DIR / "data" / "processed" / "chunks.json"
    ).read_bytes()

    if (
        hashlib.sha256(raw).hexdigest()
        != data["knowledge_sha256"]
    ):
        raise ValueError("知识库版本已变化。")

    lookup = {
        item["id"]: item
        for item in json.loads(raw.decode("utf-8-sig"))
    }

    cases = {
        case["id"]: case
        for case in data["cases"]
        if case["expected_status"] == "answered"
    }

    row_ids = [
        row["id"]
        for row in report["details"]
    ]

    if (
        len(row_ids) != len(cases)
        or set(row_ids) != set(cases)
    ):
        raise ValueError("原报告存在漏题或重复题。")

    for row in report["details"]:
        case = cases[row["id"]]

        if (
            row["question"] != case["question"]
            or row["product_model"] != case["product_model"]
        ):
            raise ValueError("原报告与题目不一致。")

    source_hashes = {}

    for name in (
        "chroma_store.py",
        "bm25_search.py",
        "hybrid_search.py",
        "reranker.py"
    ):
        source_hashes[name] = hashlib.sha256(
            (BASE_DIR / name).read_bytes()
        ).hexdigest()

        if (
            source_hashes[name]
            != report["source_sha256"][name]
        ):
            raise ValueError(
                f"{name}与原实验版本不同，"
                "请先反馈，不要继续修改。"
            )

    print(
        f"回归对照：{len(cases)}题；"
        "复用原报告改写，不调用DeepSeek。",
        flush=True
    )

    print(
        "只比较重排前保留8条或最多16条；其他条件不变。",
        flush=True
    )

    started = time.perf_counter()

    from hybrid_search import search_hybrid
    from reranker import rerank_results
    from evaluate_retrieval_dev import (
        DEV_CASES,
        validate_results
    )
    from evaluate_retrieval_test import score

    first = DEV_CASES[0]

    warmup = search_hybrid(
        first["question"],
        first["product_model"],
        keyword_query=first["keyword_query"],
        recall_k=8,
        top_k=16
    )

    rerank_results(
        first["keyword_query"],
        warmup["results"],
        top_k=5
    )

    print(
        f"加载和预热完成："
        f"{time.perf_counter() - started:.2f}秒。",
        flush=True
    )

    rows = []

    for index, original in enumerate(
        report["details"],
        start=1
    ):
        case = cases[original["id"]]
        rewritten = original["rewrite"]

        results = {}
        retrieval_seconds = None

        if rewritten["needs_clarification"]:
            for name in ("rrf8", "rrf16"):
                results[name] = {
                    "metrics": score(
                        [],
                        case["evidence_groups"]
                    ),
                    "candidate_count": 0,
                    "rerank_seconds": None
                }

        else:
            started = time.perf_counter()

            output = search_hybrid(
                rewritten["resolved_question"],
                case["product_model"],
                keyword_query=rewritten["keyword_query"],
                recall_k=8,
                top_k=16
            )

            retrieval_seconds = (
                time.perf_counter() - started
            )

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

            pools = {
                "rrf8": output["results"][:8],
                "rrf16": output["results"]
            }

            # 交替执行两个方案，减少执行顺序的计时偏差。
            order = (
                ("rrf8", "rrf16")
                if index % 2
                else ("rrf16", "rrf8")
            )

            for name in order:
                started = time.perf_counter()

                ranked = rerank_results(
                    rewritten["keyword_query"],
                    pools[name],
                    top_k=5
                )

                seconds = (
                    time.perf_counter() - started
                )

                validate_results(
                    ranked,
                    lookup,
                    case["product_model"]
                )

                results[name] = {
                    "metrics": score(
                        ranked,
                        case["evidence_groups"]
                    ),
                    "candidate_count": len(pools[name]),
                    "rerank_seconds": seconds
                }

        reproduced = (
            results["rrf8"]["metrics"]["ids"]
            == original["metrics"]["hybrid_rerank"]["ids"]
        )

        rows.append({
            "id": case["id"],
            "question": case["question"],
            "product_model": case["product_model"],
            "rewrite": rewritten,
            "retrieval_seconds": retrieval_seconds,
            "baseline_top5_reproduced": reproduced,
            "results": results
        })

        print(
            f"[{index:02d}/{len(cases)}] {case['id']} | "
            "证据Recall@5："
            f"8条={results['rrf8']['metrics']['recall_at_5']:.0%} "
            f"16条={results['rrf16']['metrics']['recall_at_5']:.0%}",
            flush=True
        )

    fields = (
        "recall_at_3",
        "recall_at_5",
        "complete_at_3",
        "mrr_at_5"
    )

    summary = {}

    for name in ("rrf8", "rrf16"):
        values = {
            field: mean(
                row["results"][name]["metrics"][field]
                for row in rows
            )
            for field in fields
        }

        times = [
            row["results"][name]["rerank_seconds"]
            for row in rows
            if row["results"][name]["rerank_seconds"]
            is not None
        ]

        values["mean_rerank_seconds"] = (
            mean(times) if times else None
        )

        summary[name] = values

    print("\n回归对照结果（同一题集、同一批改写）")
    print(
        "候选预算   Recall@3  Recall@5  "
        "完整证据@3  MRR@5   平均重排耗时"
    )

    for name, values in summary.items():
        seconds = values["mean_rerank_seconds"]

        seconds_text = (
            f"{seconds:.3f}秒"
            if seconds is not None
            else "未执行"
        )

        print(
            f"{name:<9} "
            f"{values['recall_at_3']:>7.2%}  "
            f"{values['recall_at_5']:>7.2%}  "
            f"{values['complete_at_3']:>9.2%}  "
            f"{values['mrr_at_5']:.3f}  "
            f"{seconds_text}"
        )

    gains = [
        row["id"]
        for row in rows
        if (
            row["results"]["rrf16"]["metrics"]["recall_at_5"]
            > row["results"]["rrf8"]["metrics"]["recall_at_5"]
        )
    ]

    losses = [
        row["id"]
        for row in rows
        if (
            row["results"]["rrf16"]["metrics"]["recall_at_5"]
            < row["results"]["rrf8"]["metrics"]["recall_at_5"]
        )
    ]

    changed = [
        row["id"]
        for row in rows
        if not row["baseline_top5_reproduced"]
    ]

    path = EVAL_DIR / "reports" / (
        f"candidate_budget_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    )

    with path.open("x", encoding="utf-8") as file:
        json.dump(
            {
                "split": "regression_ablation",
                "scope": (
                    "仅比较重排候选预算；"
                    "未调用DeepSeek；未修改线上代码"
                ),
                "created_at": (
                    datetime.now().astimezone().isoformat()
                ),
                "dataset_sha256": data["dataset_sha256"],
                "source_sha256": source_hashes,
                "original_report": REPORT_PATH.name,
                "question_count": len(rows),
                "recall_per_route": 8,
                "summary": summary,
                "improved_at_5": gains,
                "regressed_at_5": losses,
                "baseline_top5_changed": changed,
                "details": rows
            },
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

    print("Recall@5改善题号：", gains)
    print("Recall@5退化题号：", losses)

    print(
        "8条方案与原报告前5排序不一致的题号：",
        changed
    )

    print("报告：", path)


if __name__ == "__main__":
    main()