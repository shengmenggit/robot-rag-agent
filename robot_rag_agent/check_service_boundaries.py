import argparse
import hashlib
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


BASE_DIR = Path(__file__).resolve().parent
EVAL_DIR = BASE_DIR / "data" / "evaluation"

API_BASE = "http://127.0.0.1:8000"
EXPECTED_MODE = "agent"
RUNNER_VERSION = "full_service_acceptance_v1"

SOURCE_FILES = (
    "api.py",
    "rag_service.py",
    "query_rewrite.py",
    "hybrid_search.py",
    "chroma_store.py",
    "bm25_search.py",
    "reranker.py",
    "rag_chat.py",
    "agent_service.py",
    "agent_tools.py",
    "conversation_store.py"
)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def request_json(path, payload=None, timeout=300):
    body = (
        None
        if payload is None
        else json.dumps(
            payload,
            ensure_ascii=False
        ).encode("utf-8")
    )

    request = Request(
        API_BASE + path,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json"
        },
        method="GET" if payload is None else "POST"
    )

    with urlopen(request, timeout=timeout) as response:
        return json.loads(
            response.read().decode("utf-8-sig")
        )


def valid_session(value):
    return (
        isinstance(value, str)
        and len(value) == 32
        and all(
            char in "0123456789abcdef"
            for char in value
        )
    )


def check_response(case, response, lookup, seen_sessions):
    if not isinstance(response, dict):
        raise ValueError("接口没有返回JSON对象。")

    sid = response.get("session_id")

    fresh = (
        valid_session(sid)
        and sid not in seen_sessions
    )

    if valid_session(sid):
        seen_sessions.add(sid)

    model = response.get("product_model")
    sources = response.get("sources")

    sources_are_valid = isinstance(sources, list)
    ids = []

    if sources_are_valid:
        for source in sources:
            if not isinstance(source, dict):
                sources_are_valid = False
                break

            item_id = source.get("id")

            if (
                not isinstance(item_id, str)
                or item_id not in lookup
            ):
                sources_are_valid = False
                break

            saved = lookup[item_id]

            if (
                saved["model"].strip().upper()
                != case["product_model"].strip().upper()
            ):
                sources_are_valid = False

            for field in (
                "model",
                "page",
                "source",
                "source_url",
                "content"
            ):
                if source.get(field) != saved[field]:
                    sources_are_valid = False

            ids.append(item_id)

    unique_sources = len(ids) == len(set(ids))
    positive = case["expected_status"] == "answered"

    source_shape = (
        bool(sources)
        if positive
        else sources == []
    )

    checks = {
        "status_match": (
            response.get("status")
            in case["acceptable_statuses"]
        ),

        "answer_nonempty": (
            isinstance(response.get("answer"), str)
            and bool(response["answer"].strip())
        ),

        "mode_match": (
            response.get("mode") == EXPECTED_MODE
        ),

        "question_match": (
            response.get("question") == case["question"]
        ),

        "fresh_session": fresh,

        "history_empty": (
            type(response.get("history_count")) is int
            and response["history_count"] == 0
        ),

        "model_match": (
            isinstance(model, str)
            and model.strip().upper()
            == case["product_model"].strip().upper()
        ),

        "citation_structure_valid": (
            sources_are_valid
            and unique_sources
            and source_shape
        )
    }

    checks["all_auto_checks_passed"] = all(
        checks.values()
    )

    groups = case["evidence_groups"]

    coverage = (
        sum(
            bool(set(ids) & set(group["ids"]))
            for group in groups
        ) / len(groups)
        if positive
        else None
    )

    return checks, coverage


def save_report(path, report):
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--resume",
        help="继续本脚本已有报告中尚未执行的题目"
    )

    args = parser.parse_args(argv)

    data = json.loads(
        (EVAL_DIR / "acceptance_v1_1.json").read_text(
            encoding="utf-8-sig"
        )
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
        sha256(canonical.encode("utf-8"))
        != data["dataset_sha256"]
    ):
        raise ValueError("题集指纹不匹配。")

    raw = (
        BASE_DIR / "data" / "processed" / "chunks.json"
    ).read_bytes()

    if sha256(raw) != data["knowledge_sha256"]:
        raise ValueError("知识库版本不一致。")

    lookup = {
        item["id"]: item
        for item in json.loads(raw.decode("utf-8-sig"))
    }

    cases = data["cases"]

    expected_counts = Counter({
        "answered": 80,
        "refused": 10,
        "clarification": 10
    })

    if (
        len(cases) != 100
        or Counter(
            case["expected_status"]
            for case in cases
        ) != expected_counts
    ):
        raise ValueError("题集数量或类型不正确。")

    versions = {
        name: sha256((BASE_DIR / name).read_bytes())
        for name in SOURCE_FILES
    }

    if args.resume:
        path = Path(args.resume).resolve()

        report = json.loads(
            path.read_text(encoding="utf-8-sig")
        )

        if (
            report.get("runner_version") != RUNNER_VERSION
            or report.get("dataset_sha256")
            != data["dataset_sha256"]
        ):
            raise ValueError(
                "只能继续本脚本、同一题集生成的报告。"
            )

        if report.get("source_sha256") != versions:
            raise ValueError(
                "业务代码已变化，不能混入旧报告，"
                "请保留旧报告并新开评测。"
            )

        if (
            report.get("expected_mode") != EXPECTED_MODE
            or report.get("api_base") != API_BASE
        ):
            raise ValueError("接口或模式与原评测不同。")

    else:
        path = EVAL_DIR / "reports" / (
            f"service_acceptance_"
            f"{datetime.now():%Y%m%d_%H%M%S_%f}.json"
        )

        report = {
            "runner_version": RUNNER_VERSION,
            "dataset_sha256": data["dataset_sha256"],
            "knowledge_sha256": data["knowledge_sha256"],
            "source_sha256": versions,
            "created_at": (
                datetime.now().astimezone().isoformat()
            ),
            "api_base": API_BASE,
            "expected_mode": EXPECTED_MODE,
            "planned_count": 100,
            "details": []
        }

    done_ids = [
        row["id"]
        for row in report["details"]
    ]

    if (
        len(done_ids) != len(set(done_ids))
        or not set(done_ids).issubset(
            {case["id"] for case in cases}
        )
    ):
        raise ValueError("已有报告含重复或未知题号。")

    remaining = [
        case
        for case in cases
        if case["id"] not in set(done_ids)
    ]

    report["completed_count"] = len(done_ids)
    report["complete"] = len(done_ids) == 100
    report["stop_reason"] = None

    if remaining:
        health = request_json("/health", timeout=5)

        if (
            not isinstance(health, dict)
            or health.get("status") != "ok"
        ):
            raise ValueError("请先启动问答服务。")

    path.parent.mkdir(parents=True, exist_ok=True)
    save_report(path, report)

    print(
        f"已有记录{len(done_ids)}题，"
        f"本次继续{len(remaining)}题。"
    )

    print(
        "每题新会话；会调用模型并将完成的问答保存到MySQL。"
    )

    print("报告位置：", path, flush=True)

    seen = {
        row["response"]["session_id"]
        for row in report["details"]
        if (
            isinstance(row.get("response"), dict)
            and valid_session(
                row["response"].get("session_id")
            )
        )
    }

    consecutive_errors = 0

    for case in remaining:
        print(
            f"\n[{len(report['details']) + 1:03d}/100] "
            f"{case['id']} | {case['product_model']} | "
            "正在处理……",
            flush=True
        )

        row = {
            "id": case["id"],
            "question": case["question"],
            "product_model": case["product_model"],
            "expected_status": case["expected_status"],
            "acceptable_statuses": case["acceptable_statuses"],
            "expected_points": case["expected_points"],
            "reference_evidence_groups": (
                case["evidence_groups"]
            ),
            "api_success": False,
            "response": None,
            "checks": None,
            "reference_evidence_coverage": None,
            "error": None,
            "content_review": {
                "decision": None,
                "notes": "待依据原文复核"
            }
        }

        started = time.perf_counter()
        should_stop = False

        try:
            # 不提供参考答案、证据编号或预期状态。
            response = request_json(
                "/chat",
                {
                    "product_model": case["product_model"],
                    "question": case["question"],
                    "session_id": None
                }
            )

            row["response"] = response

            checks, coverage = check_response(
                case,
                response,
                lookup,
                seen
            )

            row.update({
                "api_success": True,
                "checks": checks,
                "reference_evidence_coverage": coverage
            })

            consecutive_errors = 0

            print(
                f"实际状态:{response.get('status')} | "
                f"自动检查:{checks['all_auto_checks_passed']}",
                flush=True
            )

            if not checks["mode_match"]:
                report["stop_reason"] = (
                    "服务没有运行在agent模式，"
                    "请先核对服务配置。"
                )

                should_stop = True

        except HTTPError as error:
            consecutive_errors += 1

            row["error"] = {
                "type": "HTTPError",
                "status_code": error.code,
                "message": error.read().decode(
                    "utf-8",
                    errors="replace"
                )[:500]
            }

            print(
                "HTTP错误：",
                error.code,
                flush=True
            )

        except KeyboardInterrupt:
            row["error"] = {
                "type": "InterruptedUnknown",
                "message": (
                    "用户中断，请求可能仍在服务端处理；"
                    "不会自动重试此题。"
                )
            }

            report["stop_reason"] = "用户中断"
            should_stop = True

        except Exception as error:
            consecutive_errors += 1

            row["error"] = {
                "type": type(error).__name__,
                "message": str(error)[:500]
            }

            print(
                "请求或结果错误：",
                type(error).__name__,
                flush=True
            )

        row["request_seconds"] = (
            time.perf_counter() - started
        )

        report["details"].append(row)

        report["completed_count"] = len(
            report["details"]
        )

        report["complete"] = (
            len(report["details"]) == 100
        )

        if consecutive_errors >= 3:
            report["stop_reason"] = (
                "连续3次接口或结果错误，停止继续请求。"
            )

            should_stop = True

        save_report(path, report)

        if should_stop:
            break

    summary = {}

    for status in (
        "answered",
        "refused",
        "clarification"
    ):
        rows = [
            row
            for row in report["details"]
            if row["expected_status"] == status
        ]

        total = sum(
            case["expected_status"] == status
            for case in cases
        )

        matched = sum(
            bool(
                row["checks"]
                and row["checks"]["status_match"]
            )
            for row in rows
        )

        passed = sum(
            bool(
                row["checks"]
                and row["checks"]["all_auto_checks_passed"]
            )
            for row in rows
        )

        summary[status] = {
            "planned": total,
            "completed": len(rows),
            "status_matched": matched,
            "auto_checks_passed": passed
        }

        print(
            f"{status}：已记录{len(rows)}/{total}；"
            f"状态匹配{matched}；"
            f"自动检查通过{passed}。"
        )

    report["summary"] = summary

    report["failed_auto_check_ids"] = [
        row["id"]
        for row in report["details"]
        if (
            not row["checks"]
            or not row["checks"]["all_auto_checks_passed"]
        )
    ]

    report["manual_review_pending"] = sum(
        row["content_review"]["decision"] is None
        for row in report["details"]
    )

    save_report(path, report)

    print(
        "本轮是否记录完100题：",
        report["complete"]
    )

    print(
        "自动检查未通过题号：",
        report["failed_auto_check_ids"]
    )

    if report["stop_reason"]:
        print(
            "停止原因：",
            report["stop_reason"]
        )

    print("报告：", path)

    print(
        "自动检查通过不等于回答正确；"
        "回答内容和引用支持性待复核。"
    )


if __name__ == "__main__":
    main()