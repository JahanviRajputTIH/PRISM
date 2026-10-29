import csv
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INPUT_FILE = os.path.join(REPO_ROOT, "predictions", "sprint", "sprint-all-preds.csv")
OUTPUT_FILE = os.path.join(REPO_ROOT, "predictions", "sprint", "sprint-all-row-col.csv")

def mean_periodicity(indices):
    if len(indices) < 2:
        return 0.0
    diffs = [j - i for i, j in zip(indices[:-1], indices[1:])]
    return int(sum(diffs) / len(diffs) - 1)

with open(INPUT_FILE, "r", encoding="utf-8") as in_f, \
     open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as out_f:

    reader = csv.reader(in_f, delimiter=' ')
    writer = csv.writer(out_f)

    for row in reader:
        if len(row) != 2:
            continue

        filename, otsl = row
        n_indices = [i for i, ch in enumerate(otsl) if ch == 'N']

        r = len(n_indices)
        c = mean_periodicity(n_indices)

        writer.writerow([filename, r, round(c, 4)])

print("✅ Output written to:", OUTPUT_FILE)
