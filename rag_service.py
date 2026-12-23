import os
import time

from query_rewrite import rewrite_query
from hybrid_search import search_hybrid
from reranker import rerank_results
from rag_chat import generate_answer
from agent_service import run_agent_events

from conversation_store import (
    create_session,
    get_session,
    get_history,
    save_turn,
    SessionNotFound
)


class InputError(ValueError):
    pass


class AnswerGenerationError(RuntimeError):
    pass


def progress_event(stage, message, session_id):

    return {
        "event": "progress",
        "data": {
            "stage": stage,
            "message": message,
            "session_id": session_id
        }
    }


def answer_question_events(
    question,
    product_model,
    session_id=None
):

    question = question.strip()
    product_model = product_model.strip()

    if not question or not product_model:
        raise InputError("问题和产品型号不能为空。")

    mode = os.getenv("RAG_MODE", "pipeline").strip().lower()

    if mode not in ("pipeline", "agent"):
        raise InputError("RAG_MODE只支持pipeline或agent。")

    total_started = time.perf_counter()

    # 1. 准备会话
    if session_id is None:

        session_id = create_session(product_model)

    else:

        session = get_session(session_id)

        if session is None:
            raise SessionNotFound("会话不存在，请新建会话。")

        saved_model = session["product_model"].strip().upper()
        requested_model = product_model.strip().upper()

        if saved_model != requested_model:

            raise InputError(
                "当前会话属于其他产品型号，请新建会话。"
            )

    yield progress_event(
        "session",
        "会话已就绪。",
        session_id
    )

    history = get_history(session_id, limit=6)

    # 2. 结合历史理解当前问题
    yield progress_event(
        "rewrite",
        "正在结合历史理解问题……",
        session_id
    )

    stage_started = time.perf_counter()

    rewrite_output = rewrite_query(
        question,
        history=history,
        product_model=product_model
    )

    resolved_question = rewrite_output["resolved_question"]
    keyword_query = rewrite_output["keyword_query"]

    timings = {
        "rewrite_seconds": time.perf_counter() - stage_started,
        "retrieval_seconds": 0.0,
        "rerank_seconds": 0.0,
        "generation_seconds": 0.0,
        "agent_seconds": 0.0
    }

    actual_model = product_model
    tool_trace = []
    agent_executed = False
    agent_model_rounds = 0

    retrieval_info = {
        "strategy": "none",
        "vector_count": 0,
        "bm25_count": 0,
        "rrf_count": 0,
        "ranked_candidates": []
    }

    # 3. 不明确的问题先澄清
    if rewrite_output["needs_clarification"]:

        yield progress_event(
            "clarification",
            "问题需要补充信息。",
            session_id
        )

        output = {
            "status": "clarification",
            "answer": rewrite_output["clarification_question"],
            "sources": []
        }

    # 4. Agent模式
    elif mode == "agent":

        agent_executed = True

        # Agent内的阶段暂不单独计时，用整体耗时与工具轨迹报告
        timings["retrieval_seconds"] = None
        timings["rerank_seconds"] = None
        timings["generation_seconds"] = None

        stage_started = time.perf_counter()
        agent_result = None

        try:

            for item in run_agent_events(
                resolved_question,
                product_model,
                keyword_query=keyword_query
            ):

                if item["event"] == "progress":

                    data = dict(item["data"])
                    data["session_id"] = session_id

                    yield {
                        "event": "progress",
                        "data": data
                    }

                elif item["event"] == "result":

                    # 内部结果先接住，保存数据库后再对外发送
                    agent_result = item["data"]

        except ValueError as error:

            raise AnswerGenerationError(
                "Agent处理或引用校验失败。"
            ) from error

        if agent_result is None:
            raise AnswerGenerationError("Agent没有返回最终结果。")

        timings["agent_seconds"] = (
            time.perf_counter() - stage_started
        )

        actual_model = agent_result["product_model"]
        tool_trace = agent_result["tool_trace"]
        agent_model_rounds = agent_result["model_rounds"]

        output = {
            "status": agent_result["status"],
            "answer": agent_result["answer"],
            "sources": agent_result["sources"]
        }

        retrieval_info = {
            "strategy": "agent_tools",
            "candidate_ids": agent_result["candidate_ids"]
        }

    # 5. 原有固定流程，保留用于对照
    else:

        yield progress_event(
            "retrieval",
            "正在检索说明书并融合结果……",
            session_id
        )

        stage_started = time.perf_counter()

        search_output = search_hybrid(
            resolved_question,
            product_model,
            keyword_query=keyword_query,
            recall_k=8,
            top_k=8
        )

        candidates = search_output["results"]

        timings["retrieval_seconds"] = (
            time.perf_counter() - stage_started
        )

        yield progress_event(
            "rerank",
            "正在对候选资料重排……",
            session_id
        )

        stage_started = time.perf_counter()

        results = rerank_results(
            keyword_query,
            candidates,
            top_k=3
        )

        timings["rerank_seconds"] = (
            time.perf_counter() - stage_started
        )

        actual_model = (
            results[0]["model"] if results else product_model
        )

        yield progress_event(
            "generation",
            "正在根据资料生成并校验回答……",
            session_id
        )

        stage_started = time.perf_counter()

        try:

            output = generate_answer(
                resolved_question,
                actual_model,
                results
            )

        except ValueError as error:

            raise AnswerGenerationError(
                "回答生成或输出校验失败。"
            ) from error

        timings["generation_seconds"] = (
            time.perf_counter() - stage_started
        )

        retrieval_info = {
            "strategy": "pipeline",
            "vector_count": len(search_output["vector_results"]),
            "bm25_count": len(search_output["bm25_results"]),
            "rrf_count": len(candidates),
            "ranked_candidates": [
                {
                    "id": item["id"],
                    "model": item["model"],
                    "page": item["page"],
                    "rrf_score": item["rrf_score"],
                    "rerank_score": item["rerank_score"]
                }
                for item in results
            ]
        }

    # 6. 整理已通过校验的引用
    sources = []

    for item in output["sources"]:

        sources.append({
            "id": item["id"],
            "model": item["model"],
            "page": item["page"],
            "source": item["source"],
            "source_url": item["source_url"],
            "content": item["content"]
        })

    # 7. 保存本轮问答
    yield progress_event(
        "saving",
        "正在保存本轮问答……",
        session_id
    )

    turn_id = save_turn(
        session_id=session_id,
        question=question,
        resolved_question=resolved_question,
        answer=output["answer"],
        status=output["status"],
        sources=sources
    )

    timings["total_seconds"] = (
        time.perf_counter() - total_started
    )

    result = {
        "session_id": session_id,
        "turn_id": turn_id,
        "history_count": len(history),
        "question": question,
        "resolved_question": resolved_question,
        "product_model": actual_model,
        "mode": mode,
        "agent_executed": agent_executed,
        "agent_model_rounds": agent_model_rounds,
        "tool_trace": tool_trace,
        "status": output["status"],
        "answer": output["answer"],
        "rewrite": rewrite_output,
        "retrieval": retrieval_info,
        "sources": sources,
        "timings": {
            key: round(value, 3) if value is not None else None
            for key, value in timings.items()
        }
    }

    yield {
        "event": "result",
        "data": result
    }


def answer_question(
    question,
    product_model,
    session_id=None
):

    for item in answer_question_events(
        question,
        product_model,
        session_id=session_id
    ):

        if item["event"] == "result":
            return item["data"]

    raise AnswerGenerationError("问答流程没有返回最终结果。")