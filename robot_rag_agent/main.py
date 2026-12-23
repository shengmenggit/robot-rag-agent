import json
from pathlib import Path
from llm_client import ask_llm
BASE_DIR = Path(__file__).resolve().parent

KNOWLEDGE_PATH = BASE_DIR/ "data" / "knowledge.json"
# 1. 加载知识库
def load_knowledge():
    with open(KNOWLEDGE_PATH,"r",encoding="utf-8") as file:
        knowledge = json.load(file)
    return knowledge

# 2. 检索知识库
# def search_knowledge(knowledge,keyword,model):
#     results =  []
#     for item in knowledge:
#         if item["model"] == model:
#             if keyword in item["title"] or keyword in item["content"]:
#                 results.append(item)
#     return results
# def search_knowledge(knowledge, keyword, model, category):
#     results =  []
#     for item in knowledge:
#         if item["model"] == model and category in item["category"]and (keyword in item["title"] or keyword in item["content"]):
#             results.append(item)
#     return results

def search_knowledge(knowledge, keyword, model):

    # 1. 输入标准化
    model = model.strip().upper()
    keyword = keyword.strip().lower()

    # 2. 输入校验
    if not model or not keyword:
        return []

    # 3. 创建结果列表
    results = []

    # 4. 遍历知识库
    for item in knowledge:

        item_model = item["model"].strip().upper()
        title = item["title"].lower()
        content = item["content"].lower()

        # 5. 元数据过滤与关键词检索
        if item_model == model:

            if keyword in title or keyword in content:

                results.append(item)

    # 6. 返回完整检索结果
    return results

def normalize_model(model):
    return model.strip().upper()

# def build_context(results):
#   context = ""
#   for item in results:
#       context +=f" 知识编号：{item["id"]}\n"
#       context +=f" 产品型号：{item["model"]}\n" 
#       context +=f" 知识标题：{item["title"]}\n" 
#       context +=f" 知识内容：{item["content"]}\n" 
#   return context

def build_context(results):
  context = ""
  for item in results:

      context += f"[{item['id']}] {item['content']}\n"
      context += "--------------------\n"
  return context

def main():
    knowledge = load_knowledge()

    print("知识库加载成功")
    print(f"当前知识数量：{len(knowledge)} 条")

    model = input("请输入产品型号：").strip()
    keyword = input("请输入检索关键词：").strip()
    question = input("请输入你的具体问题：").strip()

    if not keyword or not model or not question:
        print("没有输入关键词或型号")
    else:
        results = search_knowledge(knowledge, keyword, model)
        if not results:
            print("用户输入了关键词，但是知识库没有匹配结果")
        else:
            context = build_context(results)
            print ("检索到的参考资料")
            print(context)
            answer = ask_llm(question,context)

            if answer:
                print("ai客服回答：")
                print(answer)
            else :
                print("未能获得模型回答")
            

if __name__ == "__main__":
    main()