import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from openai import OpenAIError

from rag_service import (
    answer_question,
    answer_question_events,
    InputError,
    AnswerGenerationError
)

from conversation_store import (
    engine,
    init_db,
    get_session,
    get_history,
    SessionNotFound
)


BASE_DIR = Path(__file__).resolve().parent

logger = logging.getLogger(__name__)

chat_lock = Lock()


@asynccontextmanager
async def lifespan(app):

    try:

        # 服务启动时检查并创建缺失的数据表
        init_db()

        yield

    finally:

        # 服务关闭时释放数据库连接池
        engine.dispose()


app = FastAPI(
    title="扫地机器人说明书问答",
    description="支持证据引用与会话记录的说明书问答接口",
    version="0.2.0",
    lifespan=lifespan
)


class ChatRequest(BaseModel):

    product_model: str = Field(
        min_length=1,
        max_length=50,
        examples=["S8"]
    )

    question: str = Field(
        min_length=1,
        max_length=1000,
        examples=["如何清理尘盒？"]
    )

    session_id: str | None = Field(
        default=None,
        min_length=32,
        max_length=32,
        pattern="^[0-9a-f]{32}$"
    )


@app.get("/", include_in_schema=False)
def home():

    return FileResponse(
        BASE_DIR / "web" / "index.html",
        media_type="text/html"
    )


@app.get("/health")
def health():

    return {
        "status": "ok",
        "service": "robot_rag_agent"
    }


@app.post("/chat")
def chat(request: ChatRequest):

    try:

        with chat_lock:

            return answer_question(
                question=request.question,
                product_model=request.product_model,
                session_id=request.session_id
            )

    except SessionNotFound as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        ) from error

    except InputError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except OpenAIError as error:

        raise HTTPException(
            status_code=503,
            detail="大模型服务请求失败，请检查网络或服务配置。"
        ) from error

    except AnswerGenerationError as error:

        raise HTTPException(
            status_code=502,
            detail="回答生成或校验失败，请检查服务终端。"
        ) from error

    except Exception as error:

        logger.exception("问答处理失败")

        raise HTTPException(
            status_code=500,
            detail="服务内部处理失败，请检查服务终端。"
        ) from error


@app.get("/sessions/{session_id}/history")
def read_history(session_id: str):

    session = get_session(session_id)

    if session is None:

        raise HTTPException(
            status_code=404,
            detail="会话不存在。"
        )

    return {
        "session": session,
        "history": get_history(session_id, limit=100)
    }

def encode_sse(event_name, data):

    payload = json.dumps(
        data,
        ensure_ascii=False,
        allow_nan=False
    )

    return (
        f"event: {event_name}\n"
        f"data: {payload}\n\n"
    )


def generate_chat_stream(request):

    yield encode_sse(
        "progress",
        {
            "stage": "queued",
            "message": "请求已收到，等待处理……",
            "session_id": request.session_id
        }
    )

    try:

        # 与普通/chat接口共用锁，复用本地模型
        with chat_lock:

            for item in answer_question_events(
                question=request.question,
                product_model=request.product_model,
                session_id=request.session_id
            ):

                yield encode_sse(
                    item["event"],
                    item["data"]
                )

    except Exception as error:

        if isinstance(error, SessionNotFound):

            code = 404
            message = str(error)

        elif isinstance(error, InputError):

            code = 400
            message = str(error)

        elif isinstance(error, OpenAIError):

            code = 503
            message = "大模型服务请求失败，请检查网络或服务配置。"

        elif isinstance(error, AnswerGenerationError):

            code = 502
            message = "回答生成或校验失败，请检查服务终端。"

        else:

            logger.exception("流式问答处理失败")

            code = 500
            message = "服务内部处理失败，请检查服务终端。"

        yield encode_sse(
            "error",
            {
                "code": code,
                "message": message
            }
        )


@app.post(
    "/chat/stream",
    response_class=StreamingResponse,
    responses={
        200: {
            "content": {
                "text/event-stream": {}
            }
        }
    }
)
def chat_stream(request: ChatRequest):

    return StreamingResponse(
        generate_chat_stream(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )