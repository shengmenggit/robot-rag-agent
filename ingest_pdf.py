import json
from pathlib import Path

import pymupdf
from pypdf import PdfReader


BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "data" / "raw"

OUTPUT_PATH = (
    BASE_DIR / "data" / "processed" / "documents.json"
)


def split_sections(text):

    sections = []
    current = ""

    prefixes = (
        "C1 ", "C2 ", "C3 ",
        "C4 ", "C5 ", "C6 "
    )

    for line in text.splitlines():

        # 统一行内空白，兼容“C4     Main Wheels”
        line = " ".join(line.split())

        if line.startswith(prefixes):

            # 遇到新章节，先保存上一段内容
            if current.strip():
                sections.append(current.strip())

            current = ""

        current += line + "\n"

    # 循环结束后，保存最后一个章节
    if current.strip():
        sections.append(current.strip())

    return sections


def load_page_sections(pdf_path, page_number):

    sections = []

    with pymupdf.open(str(pdf_path)) as document:

        # 物理页码从1开始，Python下标从0开始
        page = document[page_number - 1]

        width = page.rect.width
        height = page.rect.height

        boundaries = [
            0,
            width / 3,
            width * 0.65,
            width
        ]

        for index in range(3):

            region = pymupdf.Rect(
                boundaries[index],
                0,
                boundaries[index + 1],
                height
            )

            text = page.get_text(
                "text",
                clip=region,
                sort=True
            )

            sections += split_sections(text)

    return sections


def load_pdf(filename, model, source_url):

    pdf_path = RAW_DIR / filename

    reader = PdfReader(pdf_path)

    documents = []

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        # 只处理已经验证过版面的S8第10页
        if model == "S8" and page_number == 10:

            sections = load_page_sections(
                pdf_path,
                page_number
            )

            for index, content in enumerate(
                sections,
                start=1
            ):

                documents.append({
                    "id": f"{model}-P{page_number}-S{index}",
                    "model": model,
                    "source": filename,
                    "source_url": source_url,
                    "page": page_number,
                    "content": content
                })

            # 本页已处理，不再执行下面的整页提取
            continue

        content = page.extract_text()

        if not content or not content.strip():
            continue

        documents.append({
            "id": f"{model}-P{page_number}",
            "model": model,
            "source": filename,
            "source_url": source_url,
            "page": page_number,
            "content": content
        })

    return documents


def count_documents(documents):

    counts = {}

    for document in documents:

        model = document.get("model")

        if not model:
            continue

        counts[model] = counts.get(model, 0) + 1

    return counts


if __name__ == "__main__":

    s8_documents = load_pdf(
        "S8.pdf",
        "S8",
        "https://support.roborock.com/hc/en-us/articles/46135371287193"
    )

    q5_documents = load_pdf(
        "Q5_Pro.pdf",
        "Q5 Pro",
        "https://support.roborock.com/hc/en-us/articles/46373590774809"
    )

    all_documents = s8_documents + q5_documents

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        json.dump(
            all_documents,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("解析记录总数：", len(all_documents))
    print("各型号记录数：", count_documents(all_documents))
    print("数据保存至：", OUTPUT_PATH)