import json
import time

from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


URL = "http://127.0.0.1:8000/chat/stream"


def main():

    product_model = input("请输入产品型号：").strip()
    question = input("请输入问题：").strip()

    if not product_model or not question:

        print("型号和问题不能为空。")
        return

    payload = {
        "product_model": product_model,
        "question": question,
        "session_id": None
    }

    request = Request(
        URL,
        data=json.dumps(
            payload,
            ensure_ascii=False
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream"
        },
        method="POST"
    )

    started = time.perf_counter()

    event_name = "message"
    data_lines = []

    try:

        with urlopen(request, timeout=180) as response:

            content_type = response.headers.get(
                "Content-Type", ""
            )

            if "text/event-stream" not in content_type:
                raise RuntimeError("接口没有返回SSE事件流。")

            for raw_line in response:

                line = raw_line.decode("utf-8").rstrip("\r\n")

                if line.startswith(":"):
                    continue

                if line == "":

                    if data_lines:

                        data = json.loads(
                            "\n".join(data_lines)
                        )

                        elapsed = time.perf_counter() - started

                        if event_name == "progress":

                            print(
                                f"[{elapsed:.2f}秒] "
                                f"{data['message']}",
                                flush=True
                            )

                            if data.get("stage") == "session":

                                print(
                                    "会话编号：",
                                    data["session_id"],
                                    flush=True
                                )

                        elif event_name == "result":

                            print("\n最终结果已收到。", flush=True)
                            print("回答状态：", data["status"])
                            print("回答：", data["answer"])

                            print(
                                "引用编号：",
                                [
                                    item["id"]
                                    for item in data["sources"]
                                ]
                            )

                            return

                        elif event_name == "error":

                            raise RuntimeError(
                                f"{data['code']}：{data['message']}"
                            )

                    event_name = "message"
                    data_lines = []

                    continue

                field, separator, value = line.partition(":")

                if not separator:
                    continue

                if value.startswith(" "):
                    value = value[1:]

                if field == "event":
                    event_name = value

                elif field == "data":
                    data_lines.append(value)

        raise RuntimeError(
            "连接已结束，但没有收到最终结果，请查询会话历史确认。"
        )

    except (
        HTTPError,
        URLError,
        TimeoutError,
        ValueError,
        RuntimeError
    ) as error:

        print("\n流式请求失败：", error)
        raise SystemExit(1)


if __name__ == "__main__":
    main()