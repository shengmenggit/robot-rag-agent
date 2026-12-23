from conversation_store import (
    engine,
    init_db,
    create_session,
    get_session,
    save_turn,
    get_history,
    delete_session
)


def main():

    init_db()

    created_ids = []

    try:

        session_a = create_session("S8")
        created_ids.append(session_a)

        session_b = create_session("Q5 Pro")
        created_ids.append(session_b)

        save_turn(
            session_id=session_a,
            question="存储测试A：第一轮",
            answer="这是数据库测试回答A。",
            status="answered",
            sources=[
                {
                    "id": "TEST-A",
                    "content": "中文引用存储测试"
                }
            ]
        )

        save_turn(
            session_id=session_a,
            question="存储测试A：第二轮",
            resolved_question="会话A补全后的测试问题",
            answer="这是数据库测试回答A的第二轮。",
            status="answered",
            sources=[]
        )

        save_turn(
            session_id=session_b,
            question="存储测试B：第一轮",
            answer="这是数据库测试回答B。",
            status="answered",
            sources=[]
        )

        # 关闭现有连接池，后续查询重新建立连接
        engine.dispose()

        history_a = get_history(session_a)
        history_b = get_history(session_b)
        latest_a = get_history(session_a, limit=1)

        assert get_session(session_a)["product_model"] == "S8"
        assert get_session(session_b)["product_model"] == "Q5 Pro"

        assert len(history_a) == 2
        assert len(history_b) == 1

        assert history_a[0]["question"] == "存储测试A：第一轮"
        assert history_a[1]["question"] == "存储测试A：第二轮"
        assert history_b[0]["question"] == "存储测试B：第一轮"

        assert history_a[0]["sources"][0]["content"] == (
            "中文引用存储测试"
        )

        assert latest_a[0]["resolved_question"] == (
            "会话A补全后的测试问题"
        )

        print("会话创建检查通过。")
        print("中文问答和引用读写检查通过。")
        print("两个会话的记录隔离检查通过。")
        print("历史顺序和最近一轮读取检查通过。")
        print("重新建立连接后的记录读取检查通过。")

    finally:

        # 只清理本次检查创建的会话
        try:

            for session_id in created_ids:
                delete_session(session_id)

            print("本次测试会话已清理。")

        finally:

            engine.dispose()


if __name__ == "__main__":
    main()