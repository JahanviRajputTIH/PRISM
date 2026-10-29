import json
import csv
from tqdm import tqdm
from teds import get_all_teds
from bs4 import BeautifulSoup
import os

def remove_bbox(html):
    soup = BeautifulSoup(html, "lxml")

    for td in soup.find_all("td"):
        if td.has_attr("bbox"):
            del td["bbox"]

    return str(soup)

# Paths
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
gt_json_path = os.path.join(REPO_ROOT, "data", "TRIFLE", "tr_gt.json")
pred_json_path = os.path.join(REPO_ROOT, "predictions", "tr", "prism_easyocr.json")

output_csv_path = os.path.join(REPO_ROOT, "outputs", "teds", "prism_easyocr.csv")

# Load JSONs
with open(gt_json_path, "r") as f:
    gt_json = json.load(f)

with open(pred_json_path, "r") as f:
    pred_json = json.load(f)

# Common keys
mega_common_keys = set(gt_json.keys()) & set(pred_json.keys())
langs = ['hin', 'pun', 'tel']
#['asm', 'ben', 'chi', 'guj', 'hin', 'kan', 'mal', 'ori', 'pun', 'tam', 'tel', 'urd']

# CSV rows
csv_rows = []

for lang in langs:
    common_keys = [k for k in mega_common_keys if lang in k]
    print(f"Found {len(common_keys)} samples for {lang}")

    teds_scores = []

    for key in tqdm(sorted(common_keys)):
        y_true_html = remove_bbox(gt_json[key])
        y_pred_html = remove_bbox(pred_json[key])

        try:
            teds_s, teds = get_all_teds(y_pred_html, y_true_html)

            teds_scores.append((teds_s, teds))

            csv_rows.append({
                "name": key,
                "teds_structure": teds_s,
                "teds": teds
            })

        except Exception as e:
            print(f"[✗] Failed {key}: {e}")

    # ---- per-language summary ----
    if teds_scores:
        avg_teds_s = sum(x[0] for x in teds_scores) / len(teds_scores)
        avg_teds = sum(x[1] for x in teds_scores) / len(teds_scores)

        print(f"\nAverage TEDS {lang} (structure): {avg_teds_s:.4f}")
        print(f"Average TEDS {lang} (full):      {avg_teds:.4f}")
        print("*" * 20)

# ---- write CSV ----
os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)

with open(output_csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["name", "teds_structure", "teds"])
    writer.writeheader()
    writer.writerows(csv_rows)

print(f"\nSaved CSV at: {output_csv_path}")