import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

os.environ["HF_HOME"] = str(
    BASE_DIR / ".cache" / "huggingface"
)


from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "intfloat/multilingual-e5-small",
    device="cpu"
)


text = "query: 如何清洁扫地机器人的尘盒？"


vector = model.encode(text)


print("向量维度：", len(vector))

print("前10个数值：", vector[:10])



from vector_utils import cosine_similarity
question = "如何清理集尘盒？"
documents = [
    "Clean the dustbin regularly.",
    "Check the battery charging status.",
    "Clean the main brush."
]

question_vector = model.encode(
    "query: " + question
)

for document in documents:

    document_vector = model.encode(
        "passage: " + document
    )

    score = cosine_similarity(
        question_vector,
        document_vector
    )

    print("文档：", document)
    print("相似度：", score)
    print("--------------------")