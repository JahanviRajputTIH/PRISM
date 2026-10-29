import json
import csv
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
csv_path = os.path.join(REPO_ROOT, "predictions", "sprint", "sprint-all-preds.csv")
json_path = os.path.join(REPO_ROOT, "predictions", "sprint", "sprint-all-preds.json")

data = {}

with open(csv_path, "r", newline="") as f:
    reader = csv.reader(f, delimiter=" ")
    for row in reader:
        if not row:
            continue
        filename = row[0].strip()
        otsl = row[1].strip()
        data[filename] = otsl

with open(json_path, "w") as f:
    json.dump(data, f, indent=2)

print(f"Saved JSON to {json_path}")
