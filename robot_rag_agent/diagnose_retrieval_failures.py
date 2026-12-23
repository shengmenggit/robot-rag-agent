import hashlib
import json
from datetime import datetime
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
EVAL_DIR = BASE_DIR / "data" / "evaluation"


def best_rank(items, acceptable_ids):
    accepted = set(acceptable_ids)

    return next(
        (
            rank
            for rank, item in enumerate(items, start=1)
            if item["id"] in accepted
        ),
        None
    )


def identify_stage(ranks):
    if (
        ranks["vector_8"] is None
        and ranks["bm25_8"] is None
    ):
        return "标准证据没有进入任一路前8条候选"

    if ranks["rrf_all"] is None:
        raise ValueError("融合结果丢失了已召回的编号。")

    if ranks["rrf_8"] is None:
        return "已召回，但被RRF前8条截断"

    if ranks["rerank_8"] is None:
        raise ValueError("重排结果丢失了输入候选编号。")

    if ranks["rerank_8"] > 5:
        return "已进入重排，但重排后落到前5条之外"

    return "当前前5条已包含标准证据"


def main():
    report_path = (
        EVAL_DIR
        / "reports"
        / "retrieval_test_20261223_134504_607950.json"
    )

    report = json.loads(
        report_path.read_text(encoding="utf-8-sig")
    )

    data = json.loads(
        (EVAL_DIR / "acceptance_v1_1.json").read_text(
            encoding="utf-8-sig"
        )
    )

    fingerprint_payload = {
        key: value
        for key, value in data.items()
        if key != "dataset_sha256"
    }

    canonical = json.dumps(
        fingerprint_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":")
    )

    actual_fingerprint = hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()

    if actual_fingerprint != data["dataset_sha256"]:
        raise ValueError("修订题集指纹不正确。")

    if (
        data["annotation_revision"]["parent_dataset_sha256"]
        != report["dataset_sha256"]
    ):
        raise ValueError("修订题集与原报告版本不匹配。")

    raw = (
        BASE_DIR / "data" / "processed" / "chunks.json"
    ).read_bytes()

    if (
        hashlib.sha256(raw).hexdigest()
        != data["knowledge_sha256"]
    ):
        raise ValueError("知识库版本已变化，停止复现。")

    lookup = {
        item["id"]: item
        for item in json.loads(raw.decode("utf-8-sig"))
    }

    for name in (
        "chroma_store.py",
        "bm25_search.py",
        "hybrid_search.py",
        "reranker.py"
    ):
        current_hash = hashlib.sha256(
            (BASE_DIR / name).read_bytes()
        ).hexdigest()

        if current_hash != report["source_sha256"][name]:
            raise ValueError(
                f"{name}与原实验版本不同，"
                "请先保留现状并反馈。"
            )

    cases = {
        case["id"]: case
        for case in data["cases"]
    }

    selected = []

    for row in report["details"]:
        found = set(
            row["metrics"]["hybrid_rerank"]["ids"]
        )

        groups = cases[row["id"]]["evidence_groups"]

        complete = all(
            found.intersection(group["ids"])
            for group in groups
        )

        if not complete or row["id"] == "TEST056":
            selected.append(row)

    print(
        f"复现{len(selected)}题；"
        "直接复用原报告改写，不调用DeepSeek。",
        flush=True
    )

    from hybrid_search import search_hybrid
    from reranker import rerank_results
    from evaluate_retrieval_dev import validate_results

    details = []

    for row in selected:
        query = row["rewrite"]

        # 每路仍取8条。
        # 为诊断保留最多16条融合结果，再取前8条，
        # 按原实验方式重排；不修改线上参数。
        output = search_hybrid(
            query["resolved_question"],
            row["product_model"],
            keyword_query=query["keyword_query"],
            recall_k=8,
            top_k=16
        )

        candidates = output["results"][:8]

        ranked = rerank_results(
            query["keyword_query"],
            candidates,
            top_k=8
        )

        for items in (
            output["vector_results"],
            output["bm25_results"],
            output["results"],
            ranked
        ):
            validate_results(
                items,
                lookup,
                row["product_model"]
            )

        reproduced = (
            [
                item["id"]
                for item in output["vector_results"][:5]
            ]
            == row["metrics"]["vector"]["ids"]
            and [
                item["id"]
                for item in candidates[:5]
            ]
            == row["metrics"]["hybrid"]["ids"]
            and [
                item["id"]
                for item in ranked[:5]
            ]
            == row["metrics"]["hybrid_rerank"]["ids"]
        )

        group_details = []

        for group in cases[row["id"]]["evidence_groups"]:
            ranks = {
                "vector_8": best_rank(
                    output["vector_results"],
                    group["ids"]
                ),
                "bm25_8": best_rank(
                    output["bm25_results"],
                    group["ids"]
                ),
                "rrf_all": best_rank(
                    output["results"],
                    group["ids"]
                ),
                "rrf_8": best_rank(
                    candidates,
                    group["ids"]
                ),
                "rerank_8": best_rank(
                    ranked,
                    group["ids"]
                )
            }

            group_details.append({
                "ids": group["ids"],
                "ranks": ranks,
                "stage": identify_stage(ranks)
            })

        details.append({
            "id": row["id"],
            "question": row["question"],
            "product_model": row["product_model"],
            "rewrite": query,
            "reproduced_original_top5": reproduced,
            "groups": group_details,
            "vector_results": output["vector_results"],
            "bm25_results": output["bm25_results"],
            "rrf_all": output["results"],
            "reranked_original_candidates": ranked
        })

        print(
            f"\n{row['id']} | "
            f"原三种方案的前5排名一致：{reproduced}",
            flush=True
        )

        for group in group_details:
            print("标准证据排名：", group["ranks"])
            print("当前定位：", group["stage"])

        if not reproduced:
            print(
                "本次排序与原报告不同，"
                "不能直接把当前定位当作原运行的确定原因。"
            )

    path = EVAL_DIR / "reports" / (
        f"failure_trace_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    )

    with path.open("x", encoding="utf-8") as file:
        json.dump(
            {
                "scope": (
                    "局部复现候选排名；"
                    "未修改算法；未调用DeepSeek"
                ),
                "original_report": report_path.name,
                "dataset_sha256": data["dataset_sha256"],
                "details": details
            },
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

    print("\n诊断报告：", path)


if __name__ == "__main__":
    main()
    