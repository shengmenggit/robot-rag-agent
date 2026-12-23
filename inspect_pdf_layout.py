from pathlib import Path
import pymupdf


BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = BASE_DIR / "data" / "raw" / "S8.pdf"


with pymupdf.open(str(PDF_PATH)) as document:

    # PDF第10页，下标为9
    page = document[9]

    width = page.rect.width
    height = page.rect.height

    print("页面宽度：", width)
    print("页面高度：", height)

    # 将页面分成三栏
    boundaries = [
        0,
        width / 3,
        width * 0.65,
        width
    ]
    for index in range(3):

        left = boundaries[index]

        right = boundaries[index + 1]

        region = pymupdf.Rect(
            left, 0, right, height
        )

        text = page.get_text(
            "text",
            clip=region,
            sort=True
        )

        print(f"\n========== 第{index + 1}栏 ==========")

        print(text)