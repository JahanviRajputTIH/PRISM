import pandas as pd
import pytesseract
from PIL import Image
from bs4 import BeautifulSoup
import os
import re
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CSV_PATH = os.path.join(REPO_ROOT, "outputs", "tsr", "prism_tsr_results.csv")
OUT_CSV  = os.path.join(REPO_ROOT, "outputs", "tr", "prism_tesseract.csv")
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

# 🔹 Base directory where images actually live
IMAGE_BASE_DIR = os.path.join(REPO_ROOT, "data", "CUSTARD", "images")

# Load CSV
df = pd.read_csv(CSV_PATH)

def get_ocr_lang(filename):
    fname = filename.lower()
    if fname.startswith("pun"):
        return "pan"   # Punjabi
    if fname.startswith("tel"):
        return "tel"   # Telugu
    return "hin"       # Hindi

def ocr_td_cells(html, image_path, lang):
    img = Image.open(image_path)
    soup = BeautifulSoup(html, "lxml")

    for td in soup.find_all("td"):
        bbox = td.get("bbox")
        if not bbox:
            print('Bbox reading issue')
            continue

        try:
            x1, y1, x2, y2 = map(int, re.findall(r"\d+", bbox))
        except Exception:
            print('Bbox parsing issue')
            continue

        crop = img.crop((x1, y1, x2, y2))

        text = pytesseract.image_to_string(
            crop,
            lang=lang,
            config="--psm 6"
        )

        text = text.strip().replace("\n", " ")
        td.string = text  # replace TD content only

    return str(soup)

# Main loop with tqdm
new_html = []

for _, row in tqdm(df.iterrows(), total=len(df), desc="OCR-ing tables"):
    name = row["img_name"]
    html = row["html_string"]

    if 'hin' not in name and 'pun' not in name and 'tel' not in name:
        new_html.append("NA")
        continue

    image_path = os.path.join(IMAGE_BASE_DIR, name)
    if not os.path.exists(image_path):
        new_html.append(html)
        continue

    lang = get_ocr_lang(name)

    updated_html = ocr_td_cells(
        html=html,
        image_path=image_path,
        lang=lang
    )

    new_html.append(updated_html)

df["html"] = new_html
df.to_csv(OUT_CSV, index=False)

print(f"Saved OCR-updated CSV → {OUT_CSV}")
