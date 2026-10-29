import csv
import os
from pathlib import Path

FILE_PREFIX_MAP = {
    "assamese_all_merged_finetuned.csv": "asm-",
    "bengali_all_merged_finetuned.csv": "ben-",
    "chinese_all_merged_finetuned.csv": "chi-",
    "gujarati_all_merged_finetuned.csv": "guj-",
    "hindi_all_merged_finetuned.csv": "hin-",
    "kannada_all_merged_finetuned.csv": "kan-",
    "malayalam_all_merged_finetuned.csv": "mal-",
    "oriya_all_merged_finetuned.csv": "ori-",
    "punjabi_all_merged_finetuned.csv": "pun-",
    "tamil_all_merged_finetuned.csv": "tam-",
    "telugu_all_merged_finetuned.csv": "tel-",
    "urdu_all_merged_finetuned.csv": "urd-",
}

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SPRINT_DIR = os.path.join(REPO_ROOT, "predictions", "sprint")
OUTPUT_FILE = os.path.join(SPRINT_DIR, "all_languages_merged.csv")

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as out_f:
    writer = csv.writer(out_f)

    for file_name, prefix in FILE_PREFIX_MAP.items():
        path = Path(SPRINT_DIR) / "per_language" / file_name

        if not path.exists():
            print(f"⚠️ Missing file, skipping: {file_name}")
            continue

        with open(path, "r", newline="", encoding="utf-8") as in_f:
            reader = csv.reader(in_f)
            for row in reader:
                if not row:
                    continue
                row[0] = f"{prefix}{row[0]}"
                writer.writerow(row)

print(f"✅ All files merged into: {OUTPUT_FILE}")
