import os
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

os.environ["HF_HOME"] = str(
    BASE_DIR / ".cache" / "huggingface"
)


import chromadb
from sentence_transformers import SentenceTransformer


CHUNKS_PATH = (
    BASE_DIR / "data" / "processed" / "chunks.json"
)

CHROMA_PATH = BASE_DIR / "data" / "chroma"


embedding_model = SentenceTransformer(
    "intfloat/multilingual-e5-small",
    device="cpu"
)


client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)


collection = client.get_or_create_collection(
    name="robot_manuals_sections_v1",
    configuration={
        "hnsw": {
            "space": "cosine"
        }
    },
    embedding_function=None
)

def build_index():

    if collection.count() > 0:

        print("向量数据库中已有数据，无需重复构建。")

        return

    with open(
        CHUNKS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    if not chunks:

        print("没有可用于构建索引的知识。")

        return

    ids = []
    documents = []
    metadatas = []
    embedding_texts = []

    for item in chunks:

        ids.append(item["id"])

        documents.append(item["content"])

        metadatas.append({
            "model": item["model"],
            "page": item["page"],
            "source": item["source"],
            "source_url": item["source_url"]
        })

        embedding_texts.append(
            "passage: " + item["content"]
        )

    vectors = embedding_model.encode(
        embedding_texts,
        batch_size=16,
        show_progress_bar=True
    )

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=vectors.tolist()
    )

    print("向量数据库构建成功")

    print("当前知识数量：", collection.count())
def search_index(question, product_model, top_k=3):

    if top_k <= 0:
        raise ValueError("top_k 必须大于0")

    question = question.strip()
    product_model = product_model.strip().upper()

    if not question or not product_model:
        return []

    if collection.count() == 0:
        return []

    # 找到数据库中实际保存的型号名称。
    # 例如：用户输入 q5 pro，数据库中保存的是 Q5 Pro。
    stored = collection.get(
        include=["metadatas"]
    )

    actual_model = None
    model_count = 0

    for metadata in stored["metadatas"]:

        saved_model = metadata["model"]

        if saved_model.strip().upper() == product_model:

            actual_model = saved_model
            model_count += 1

    if actual_model is None:
        return []

    # 只计算本次问题的向量
    question_vector = embedding_model.encode(
        "query: " + question
    )

    result = collection.query(
        query_embeddings=[
            question_vector.tolist()
        ],
        n_results=min(top_k, model_count),
        where={
            "model": actual_model
        },
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    results = []

    for index, item_id in enumerate(result["ids"][0]):

        metadata = result["metadatas"][0][index]
        document = result["documents"][0][index]
        distance = result["distances"][0][index]

        item = {
            "id": item_id,
            "model": metadata["model"],
            "source": metadata["source"],
            "source_url": metadata["source_url"],
            "page": metadata["page"],
            "content": document,
            "vector_score": float(1 - distance)
        }

        results.append(item)

    return results
def verify_index():

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    # 读取数据库中的正文和元数据
    stored = collection.get(
        include=["documents", "metadatas"]
    )

    # 按知识编号整理，方便逐条查找
    stored_by_id = {}

    for item_id, content, metadata in zip(
        stored["ids"],
        stored["documents"],
        stored["metadatas"]
    ):
        stored_by_id[item_id] = {
            "content": content,
            "metadata": metadata
        }

    missing = []
    content_mismatch = []
    metadata_mismatch = []

    for item in chunks:

        item_id = item["id"]

        if item_id not in stored_by_id:
            missing.append(item_id)
            continue

        saved = stored_by_id[item_id]

        if saved["content"] != item["content"]:
            content_mismatch.append(item_id)

        for field in ("model", "page", "source", "source_url"):

            if saved["metadata"].get(field) != item[field]:
                metadata_mismatch.append(item_id)
                break

    print("JSON知识块数量：", len(chunks))
    print("数据库记录数量：", collection.count())
    print("数据库缺少的编号：", missing)
    print("正文不一致的编号：", content_mismatch)
    print("元数据不一致的编号：", metadata_mismatch)

if __name__ == "__main__":

    print("1. 构建向量数据库")
    print("2. 检索知识")

    choice = input("请选择操作：").strip()

    if choice == "1":

        build_index()
        verify_index()

    elif choice == "2":

        question = input("请输入问题：").strip()
        product_model = input("请输入产品型号：").strip()

        if not question or not product_model:

            print("问题和产品型号不能为空。")

        elif collection.count() == 0:

            print("请先构建向量索引。")

        else:

            results = search_index(
                question,
                product_model,
                top_k=3
            )

            if not results:
                print("未找到该型号的候选知识。")

            for item in results:

                print("知识编号：", item["id"])
                print("产品型号：", item["model"])
                print("来源页码：", item["page"])
                print("相似度：", item["vector_score"])
                print("知识正文：", item["content"])
                print("--------------------")

    else:

        print("无效操作")