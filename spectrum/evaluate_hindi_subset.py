import json
import os
import re
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# =====================================================
# CONFIG
# =====================================================
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
COCO_GT_JSON = os.path.join(REPO_ROOT, "data", "CUSTARD", "annotations.json")
model = 'spectrum'   # spectrum | tatr | detr | yolov11
PRED_JSON = os.path.join(REPO_ROOT, "predictions", "physical_tsr", f"{model}_preds.json")

OUT_DIR = os.path.join(REPO_ROOT, "outputs", "physical_tsr", model)
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PRED_JSON = os.path.join(OUT_DIR, f"{model}_preds_coco_hin.json")
OUT_CSV = os.path.join(OUT_DIR, f"{model}_per_image_metrics_hin.csv")

FILTER_KEY = "hin"   # <<< CHANGE THIS (eng / hin / mar / pun)

IOU_THRESH = 0.5

COL_CAT_ID = 1   # column
ROW_CAT_ID = 2   # row

# =====================================================
# FILENAME NORMALIZATION
# =====================================================
def canonical(name):
    base = os.path.basename(name)
    base = os.path.splitext(base)[0]
    base = re.sub(r'_png\.rf\..*$', '', base)
    return base

# =====================================================
# LOAD COCO GT (FILTERED)
# =====================================================
coco_gt = COCO(COCO_GT_JSON)

canon2imgid = {}

for img in coco_gt.dataset["images"]:
    if FILTER_KEY in img["file_name"].lower():
        canon2imgid[canonical(img["file_name"])] = img["id"]

print(f"✔ Loaded {len(canon2imgid)} COCO images containing '{FILTER_KEY}'")

# =====================================================
# LOAD PREDICTIONS
# =====================================================
with open(PRED_JSON) as f:
    tatr_preds = json.load(f)

print(f"✔ Loaded {len(tatr_preds)} prediction entries")

# =====================================================
# CONVERT PREDICTIONS → COCO FORMAT (FILTERED)
# =====================================================
coco_preds = []

for img_name, data in tatr_preds.items():

    if FILTER_KEY not in img_name.lower():
        continue

    canon = canonical(img_name)

    if canon not in canon2imgid:
        continue

    image_id = canon2imgid[canon]

    # ROWS
    for x1, y1, x2, y2 in data.get("rows", []):
        if x2 > x1 and y2 > y1:
            coco_preds.append({
                "image_id": image_id,
                "category_id": ROW_CAT_ID,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": 1.0
            })

    # COLUMNS
    for x1, y1, x2, y2 in data.get("cols", []):
        if x2 > x1 and y2 > y1:
            coco_preds.append({
                "image_id": image_id,
                "category_id": COL_CAT_ID,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": 1.0
            })

assert len(coco_preds) > 0, "❌ No predictions after filtering!"

with open(OUT_PRED_JSON, "w") as f:
    json.dump(coco_preds, f)

print(f"✔ Saved {len(coco_preds)} filtered predictions")

# =====================================================
# COCO GLOBAL METRICS (FILTERED IMAGES ONLY)
# =====================================================
coco_dt = coco_gt.loadRes(OUT_PRED_JSON)
coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")

# Restrict evaluation to filtered image ids
coco_eval.params.imgIds = list(canon2imgid.values())

print("\n========== GLOBAL COCO METRICS ==========")
coco_eval.evaluate()
coco_eval.accumulate()
coco_eval.summarize()

# =====================================================
# PER-CLASS METRICS
# =====================================================
for cid, name in [(ROW_CAT_ID, "ROW"), (COL_CAT_ID, "COLUMN")]:
    print(f"\n========== {name} ==========")
    coco_eval.params.catIds = [cid]
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

# =====================================================
# PER-IMAGE METRICS (IoU = 0.5)
# =====================================================
def iou_xywh(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b

    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax2, bx2), min(ay2, by2)

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0

    return inter / (aw * ah + bw * bh - inter)

def match(gt, dt):
    used = set()
    TP = FP = 0

    for d in dt:
        best_iou, best_idx = 0, -1
        for i, g in enumerate(gt):
            if i in used:
                continue
            val = iou_xywh(g["bbox"], d["bbox"])
            if val > best_iou:
                best_iou, best_idx = val, i

        if best_iou >= IOU_THRESH:
            TP += 1
            used.add(best_idx)
        else:
            FP += 1

    FN = len(gt) - len(used)
    return TP, FP, FN

rows = []

for img_id in canon2imgid.values():

    img = coco_gt.loadImgs(img_id)[0]
    row = {
        "image_id": img_id,
        "image_name": img["file_name"]
    }

    for cid, cname in [(ROW_CAT_ID, "row"), (COL_CAT_ID, "column")]:
        gt_ids = coco_gt.getAnnIds(imgIds=[img_id], catIds=[cid])
        dt_ids = coco_dt.getAnnIds(imgIds=[img_id], catIds=[cid])

        gt = coco_gt.loadAnns(gt_ids)
        dt = coco_dt.loadAnns(dt_ids)

        TP, FP, FN = match(gt, dt)

        P = TP / (TP + FP) if TP + FP else 0
        R = TP / (TP + FN) if TP + FN else 0
        F1 = 2 * P * R / (P + R) if P + R else 0

        row.update({
            f"{cname}_gt": len(gt),
            f"{cname}_pred": len(dt),
            f"{cname}_TP": TP,
            f"{cname}_FP": FP,
            f"{cname}_FN": FN,
            f"{cname}_P": round(P, 4),
            f"{cname}_R": round(R, 4),
            f"{cname}_F1": round(F1, 4)
        })

    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)

print(f"\n✔ Per-image metrics CSV saved → {OUT_CSV}")
print(f"✔ Evaluation completed for subset: '{FILTER_KEY}'")
