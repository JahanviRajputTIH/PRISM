import json
import os
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# =====================================================
# CONFIG
# =====================================================
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
COCO_GT_JSON = os.path.join(REPO_ROOT, "data", "CUSTARD", "annotations.json")
PRED_JSON = os.path.join(REPO_ROOT, "predictions", "physical_tsr", "detr_preds.json")

TARGET_KEY = "pun-73"

# COCO CATEGORY IDS
COL_CAT_ID = 1   # column
ROW_CAT_ID = 2   # row

# =====================================================
# LOAD GT
# =====================================================
coco_gt = COCO(COCO_GT_JSON)

target_img = None
for img in coco_gt.dataset["images"]:
    if TARGET_KEY in img["file_name"]:
        target_img = img
        break

assert target_img is not None, f"❌ Image containing '{TARGET_KEY}' not found"

image_id = target_img["id"]
image_name = target_img["file_name"]

print(f"✔ Evaluating single image: {image_name} (id={image_id})")

# =====================================================
# LOAD TATR PREDS
# =====================================================
with open(PRED_JSON) as f:
    tatr_preds = json.load(f)

# =====================================================
# CONVERT PREDS → COCO FORMAT (SINGLE IMAGE)
# =====================================================
coco_preds = []

for img_name, data in tatr_preds.items():
    if TARGET_KEY not in img_name:
        continue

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

assert len(coco_preds) > 0, "❌ No predictions for target image"

# =====================================================
# LOAD DT INTO COCO
# =====================================================
coco_dt = coco_gt.loadRes(coco_preds)

# =====================================================
# COCOeval SETUP (AP@0.5, SINGLE IMAGE)
# =====================================================
coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")

coco_eval.params.imgIds = [image_id]
coco_eval.params.iouThrs = [0.5]     # AP50 only
#coco_eval.params.maxDets = [100]

# =====================================================
# mAP50 (ROW + COLUMN)
# =====================================================
print("\n========== mAP@0.5 (ROW + COLUMN) ==========")
coco_eval.evaluate()
coco_eval.accumulate()
coco_eval.summarize()

# =====================================================
# ROW AP50
# =====================================================
print("\n========== ROW AP@0.5 ==========")
coco_eval.params.catIds = [ROW_CAT_ID]
coco_eval.evaluate()
coco_eval.accumulate()
coco_eval.summarize()

# =====================================================
# COLUMN AP50
# =====================================================
print("\n========== COLUMN AP@0.5 ==========")
coco_eval.params.catIds = [COL_CAT_ID]
coco_eval.evaluate()
coco_eval.accumulate()
coco_eval.summarize()
