import json
import csv
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
csv_path = os.path.join(REPO_ROOT, "outputs", "tr", "prism_tesseract.csv")
json_path = os.path.join(REPO_ROOT, "outputs", "tr", "prism_tesseract.json")

data = {}

with open(csv_path, "r", newline="") as f:
    reader = csv.reader(f, delimiter=",")
    for row in reader:
        if not row:
            continue
        filename = row[0].strip()
        html = row[2].strip().replace("\n", "")
        if len(html) > 2:
            data[filename] = html

with open(json_path, "w") as f:
    json.dump(data, f, indent=2)

print(f"Saved JSON to {json_path}")
