import json
import csv
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
csv_path = os.path.join(REPO_ROOT, "outputs", "tsr", "prism_tsr_results.csv")
json_path = os.path.join(REPO_ROOT, "outputs", "tsr", "prism_tsr_results.json")

data = {}

with open(csv_path, "r", newline="") as f:
    reader = csv.reader(f, delimiter=",")
    for row in reader:
        if not row:
            continue
        filename = row[0].strip()
        html = row[1].strip().strip().replace("\n", "").strip()
        # if "hin" in filename:
        #     html = '<html>' + html + '</html>'
        data[filename] = html

with open(json_path, "w") as f:
    json.dump(data, f, indent=2)

print(f"Saved JSON to {json_path}")
