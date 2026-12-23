from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone

from dotenv import dotenv_values

from sqlalchemy import (
    create_engine,
    MetaData,
    Table,
    Column,
    String,
    Integer,
    Text,
    JSON,
    ForeignKey,
    Index,
    select,
    inspect
)

from sqlalchemy.engine import URL


BASE_DIR = Path(__file__).resolve().parent

# 直接读取配置，保留密码中的特殊字符
config = dotenv_values(
    BASE_DIR / ".env",
    interpolate=False
)

required_keys = (
    "MYSQL_HOST",
    "MYSQL_PORT",
    "MYSQL_DATABASE",
    "MYSQL_USER",
    "MYSQL_PASSWORD"
)

missing_keys = [
    key for key in required_keys
    if not config.get(key)
]

if missing_keys:
    raise RuntimeError(
        "缺少数据库配置：" + ", ".join(missing_keys)
    )


database_url = URL.create(
    drivername="mysql+pymysql",
    username=config["MYSQL_USER"],
    password=config["MYSQL_PASSWORD"],
    host=config["MYSQL_HOST"],
    port=int(config["MYSQL_PORT"]),
    database=config["MYSQL_DATABASE"],
    query={"charset": "utf8mb4"}
)

engine = create_engine(
    database_url,
    pool_pre_ping=True,
    pool_recycle=1800,
    hide_parameters=True,
    connect_args={"connect_timeout": 10}
)

metadata = MetaData()


# 会话表：每个会话绑定一个产品型号
sessions = Table(
    "chat_sessions",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("product_model", String(64), nullable=False),
    Column("created_at", String(40), nullable=False),
    Column("updated_at", String(40), nullable=False),
    mysql_engine="InnoDB",
    mysql_charset="utf8mb4"
)


# 问答表：一条记录保存一轮完整问答
turns = Table(
    "chat_turns",
    metadata,
    Column(
        "id",
        Integer,
        primary_key=True,
        autoincrement=True
    ),
    Column(
        "session_id",
        String(32),
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False
    ),
    Column("question", Text, nullable=False),
    Column("resolved_question", Text, nullable=False),
    Column("answer", Text, nullable=False),
    Column("status", String(20), nullable=False),
    Column("sources", JSON, nullable=False),
    Column("created_at", String(40), nullable=False),
    mysql_engine="InnoDB",
    mysql_charset="utf8mb4"
)

Index(
    "ix_chat_turns_session_id_id",
    turns.c.session_id,
    turns.c.id
)


class SessionNotFound(ValueError):
    pass


def current_time():

    return datetime.now(timezone.utc).isoformat()


def init_db():

    metadata.create_all(engine)


def create_session(product_model):

    product_model = product_model.strip()

    if not product_model or len(product_model) > 64:
        raise ValueError("产品型号不能为空或超过64个字符。")

    session_id = uuid4().hex
    now = current_time()

    with engine.begin() as connection:

        connection.execute(
            sessions.insert().values(
                id=session_id,
                product_model=product_model,
                created_at=now,
                updated_at=now
            )
        )

    return session_id


def get_session(session_id):

    with engine.connect() as connection:

        row = connection.execute(
            select(sessions).where(
                sessions.c.id == session_id
            )
        ).mappings().first()

    if row is None:
        return None

    return dict(row)


def save_turn(
    session_id,
    question,
    answer,
    status,
    sources,
    resolved_question=None
):

    question = question.strip()
    answer = answer.strip()

    if not question or not answer:
        raise ValueError("问题和回答不能为空。")

    if status not in (
        "answered",
        "refused",
        "no_results",
        "clarification"
    ):
        raise ValueError("回答状态不合法。")

    if not isinstance(sources, list):
        raise ValueError("引用来源必须是列表。")

    if resolved_question is None:
        resolved_question = question

    resolved_question = resolved_question.strip()

    if not resolved_question:
        raise ValueError("补全后的问题不能为空。")

    now = current_time()

    # 保存一轮问答和更新时间，放在同一个事务中
    with engine.begin() as connection:

        existing_session = connection.execute(
            select(sessions.c.id).where(
                sessions.c.id == session_id
            )
        ).first()

        if existing_session is None:
            raise SessionNotFound("会话不存在。")

        result = connection.execute(
            turns.insert().values(
                session_id=session_id,
                question=question,
                resolved_question=resolved_question,
                answer=answer,
                status=status,
                sources=sources,
                created_at=now
            )
        )

        connection.execute(
            sessions.update()
            .where(sessions.c.id == session_id)
            .values(updated_at=now)
        )

        turn_id = result.inserted_primary_key[0]

    return turn_id


def get_history(session_id, limit=6):

    if limit <= 0 or limit > 100:
        raise ValueError("历史记录数量必须在1到100之间。")

    if get_session(session_id) is None:
        raise SessionNotFound("会话不存在。")

    # 取最近几轮，再整理为从旧到新的顺序
    statement = (
        select(turns)
        .where(turns.c.session_id == session_id)
        .order_by(turns.c.id.desc())
        .limit(limit)
    )

    with engine.connect() as connection:

        rows = connection.execute(
            statement
        ).mappings().all()

    return [
        dict(row) for row in reversed(rows)
    ]


def delete_session(session_id):

    # 外键设置了CASCADE，会同时删除此会话的问答记录
    with engine.begin() as connection:

        connection.execute(
            sessions.delete().where(
                sessions.c.id == session_id
            )
        )


if __name__ == "__main__":

    init_db()

    print("MySQL会话表创建完成。")
    print("当前数据库：", engine.url.database)
    print("数据表：", inspect(engine).get_table_names())

    engine.dispose()