from logical_tsr import align_otsl_from_rows_cols, convert_to_html
import json
from bs4 import BeautifulSoup
import os
import csv
import traceback
import cv2
import tqdm

def reduce(img_file):
    index = img_file.find(".rf")
    sprint_img_file = img_file[:index].replace("_", ".")
    return sprint_img_file

def get_cells_from_rows_cols(rows, cols):
    i = 1
    ordered_cells = {}
    for row in rows:
        cells = []
        for col in cols:
            # Extract the required values and construct a new sublist
            cell = [int(col[0]), int(row[1]), int(col[2]), int(row[3])]
            # Append the new sublist to the cells list
            cells.append(cell)
        ordered_cells[i] = cells
        i = i + 1
    return ordered_cells

def order_rows_cols(rows, cols):
    # Order rows from top to bottom based on y1 (second value in the bounding box)
    rows = sorted(rows, key=lambda x: x[1])
    # Order columns from left to right based on x1 (first value in the bounding box)
    cols = sorted(cols, key=lambda x: x[0])
    return rows, cols

def perform_tsr(img_file, x1, y1, struct_only, lang):
    """
    Performs Physical + Logical TSR using precomputed row/column bboxes
    """

    img = cv2.imread(img_file)
    h, w, _ = img.shape
    # --- Fetch rows & cols ---
    img_file = img_file.split('/')[-1]
    index = img_file.find(".rf")
    sprint_img_file = img_file[:index].replace("_", ".")

    if img_file not in bboxes_json:
        raise KeyError(f"BBoxes not found for image: {img_file}")

    rows = bboxes_json[img_file].get("rows", [])
    cols = bboxes_json[img_file].get("cols", [])

    # print("Physical TSR")
    # print(f"{len(rows)} rows detected")
    # print(f"{len(cols)} cols detected")

    if len(rows) == 0:
        rows.append([0, 0, w, h])
        # raise ValueError("No rows detected — cannot perform TSR")

    if len(cols) == 0:
        cols.append([0, 0, w, h])
        # raise ValueError("No cols detected — cannot perform TSR")

    # --- Order rows & columns ---
    rows, cols = order_rows_cols(rows, cols)

    # --- Extract grid cells ---
    cells = get_cells_from_rows_cols(rows, cols)

    if len(cells) == 0:
        raise ValueError("No cells extracted from rows/cols")

    # --- Logical TSR ---
    # print("Logical TSR")

    if sprint_img_file not in sprint_outputs:
        raise KeyError(f"OTSL not found for image: {img_file}")

    otsl_string = sprint_outputs[sprint_img_file]

    corrected_otsl = align_otsl_from_rows_cols(
        otsl_string, len(rows), len(cols)
    )

    # Normalize symbols
    corrected_otsl = corrected_otsl.replace("E", "C").replace("F", "C").replace("L", "C").replace("X", "C").replace("U", "C")

    # print("OTSL =>", otsl_string)
    # print("Corrected OTSL =>", corrected_otsl)

    # --- Convert to HTML ---
    html_string, struc_cells = convert_to_html(
        corrected_otsl,
        len(rows),
        len(cols),
        cells
    )

    soup = BeautifulSoup(
        f"<html>{html_string}</html>",
        "html.parser"
    )

    # --- OCR (only if structure + content required) ---
    # if not struct_only:
    #     cropped_img = cv2.imread(img_file)
    #     if cropped_img is None:
    #         raise IOError(f"Failed to read image: {img_file}")

    #     soup = get_table_ocr_all_at_once(
    #         cropped_img,
    #         soup,
    #         lang,
    #         x1,
    #         y1
    #     )

    return soup, struc_cells

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
fp = open(os.path.join(REPO_ROOT, 'predictions', 'sprint', 'sprint-all-preds.json'), 'r')
sprint_outputs = json.load(fp)

fpp = open(os.path.join(REPO_ROOT, 'predictions', 'physical_tsr', 'spectrum_preds.json'), 'r')
bboxes_json = json.load(fpp)

img_folder = os.path.join(REPO_ROOT, 'data', 'CUSTARD', 'roboflow')

# Output CSV
output_csv = os.path.join(REPO_ROOT, "outputs", "tsr", "prism_tsr_results.csv")
os.makedirs(os.path.dirname(output_csv), exist_ok=True)

results = []

for img_name in tqdm.tqdm(sorted(os.listdir(img_folder))):
    if not img_name.lower().endswith((".png", ".jpg", ".jpeg")):
        continue

    img_path = os.path.join(img_folder, img_name)

    try:
        soup, _ = perform_tsr(
            img_file=img_path,
            x1=0,
            y1=0,
            struct_only=True,   # structure-only as per your current code
            lang=None
        )

        html_string = str(soup)

        results.append({
            "img_name": reduce(img_name),
            "html_string": html_string
        })

        # print(f"[✓] Processed {img_name}")

    except Exception as e:
        print(f"[✗] Failed {img_name}: {e}")
        traceback.print_exc()

# --- Save to CSV ---
with open(output_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["img_name", "html_string"]
    )
    writer.writeheader()
    writer.writerows(results)

print(f"\nSaved TSR results to: {output_csv}")


