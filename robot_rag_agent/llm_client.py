import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# 1. 定位并加载配置文件
BASE_DIR = Path(__file__).resolve().parent

ENV_PATH = BASE_DIR / ".env"

load_dotenv(ENV_PATH)


# 2. 获取配置
API_KEY = os.getenv("DEEPSEEK_API_KEY")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL")
MODEL = os.getenv("DEEPSEEK_MODEL")

def ask_llm(question,context):
    

    if not API_KEY:
        print("没有配置 API Key")
        return None
    else:

        # 2. 创建模型客户端
        client = OpenAI(
            api_key = API_KEY,
            base_url=BASE_URL
        )

        # 3. 调用大模型
        response = client.chat.completions.create(
            model="deepseek-flash",
            messages=[
                
                {
                    "role": "system",
                    "content": """
                    你是一名专业的扫地机器人售后客服。
                    回答要求：
                    1. 仅根据提供的参考资料回答问题。
                    2. 不得编造产品知识。
                    3. 资料不足时明确说明无法确定。
                    4. 使用中文回答。
                    5. 回答时标明所使用的知识编号。    
                    """
                },
                {
                    "role": "user",
                    "content": f"""
                参考资料{context}
                用户问题{question}
                 """
                }
            ],
            stream=False
        )
    return response.choices[0].message.content

if __name__ == "__main__":
    answer = ask_llm("你会修汽车吗？")
    print(answer)