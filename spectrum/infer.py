import os
import json
import pathlib
import torch
import torchvision
from PIL import Image, ImageDraw
from tqdm import tqdm
from transformers import DetrImageProcessor, TableTransformerForObjectDetection

# =====================================================
# CONFIG
# =====================================================
model_name = "spectrum"

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IMAGE_DIR = os.path.join(REPO_ROOT, "data", "CUSTARD", "roboflow")
MODEL_PATH = os.path.join(REPO_ROOT, "checkpoints", f"{model_name}.pth")

OUTPUT_ROOT = os.path.join(REPO_ROOT, "outputs", "physical_tsr", model_name)
IMAGE_OUT_DIR = os.path.join(OUTPUT_ROOT, "images")
JSON_OUT_PATH = os.path.join(OUTPUT_ROOT, "preds.json")

os.makedirs(IMAGE_OUT_DIR, exist_ok=True)

# ---- class ids (FINETUNED MODEL – EXPLICIT) ----
ROW_LABEL = 2
COL_LABEL = 1

ROW_THRESH = 0.25
COL_THRESH = 0.25
ROW_NMS_IOU = 0.25
COL_NMS_IOU = 0.1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =====================================================
# MODEL
# =====================================================
processor = DetrImageProcessor()
model = TableTransformerForObjectDetection.from_pretrained(
    "microsoft/table-transformer-structure-recognition-v1.1-all"
)
state = torch.load(MODEL_PATH, map_location="cpu")
model.load_state_dict(state, strict=False)
model.to(DEVICE)
model.eval()

# =====================================================
# GEOMETRY HELPERS
# =====================================================
def sanitize_box(box, w, h, min_size=2):
    x1, y1, x2, y2 = box

    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(0, min(int(x2), w - 1))
    y2 = max(0, min(int(y2), h - 1))

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    if (x2 - x1) < min_size or (y2 - y1) < min_size:
        return None

    return [x1, y1, x2, y2]


# =====================================================
# CONTIGUITY ENFORCEMENT (AS REQUESTED)
# =====================================================
# def make_rows_contiguous(rows, img_w, img_h):
#     if not rows:
#         return [[0, 0, img_w, img_h]]

#     rows = sorted(rows, key=lambda r: r[1])
#     clean = []

#     y = 0
#     for r in rows:
#         y2 = max(y + 1, r[3])
#         clean.append([0, y, img_w, y2])
#         y = y2

#     # clean[-1][3] = img_h
#     return clean

def make_cols_contiguous(cols, img_w, img_h):
    if not cols:
        return [[0, 0, img_w, img_h]]

    cols = sorted(cols, key=lambda c: c[0])
    clean = []

    x = 0
    for c in cols:
        x2 = max(x + 1, c[2])
        clean.append([x, 0, x2, img_h])
        x = x2

    clean[-1][2] = img_w
    return clean


# =====================================================
# INFERENCE HELPERS
# =====================================================
def run_tatr(image):
    encoding = processor(image, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = model(**encoding)
    target_sizes = [image.size[::-1]]
    return processor.post_process_object_detection(
        outputs, target_sizes=target_sizes
    )[0]


def get_boxes(results, label_id, score_thresh, img_w, img_h, nms):
    scores, boxes = [], []

    for score, label, box in zip(
        results["scores"].tolist(),
        results["labels"].tolist(),
        results["boxes"].tolist(),
    ):
        if score < score_thresh:
            continue
        if label == label_id:
            scores.append(score)
            boxes.append(box)

    if not boxes:
        return []

    keep = torchvision.ops.nms(
        torch.tensor(boxes),
        torch.tensor(scores),
        iou_threshold=nms,
    )

    clean = []
    for i in keep:
        b = sanitize_box(boxes[i], img_w, img_h)
        if b:
            clean.append(b)

    return clean


def draw(image, rows, cols, save_path):
    draw = ImageDraw.Draw(image)

    for b in rows:
        draw.rectangle(b, outline="blue", width=2)

    for b in cols:
        draw.rectangle(b, outline="red", width=2)

    image.save(save_path)


# =====================================================
# MAIN LOOP
# =====================================================
preds = {}

images = sorted([
    p for p in pathlib.Path(IMAGE_DIR).iterdir()
    if p.suffix.lower() in [".png", ".jpg", ".jpeg"]
])

for img_path in tqdm(images, desc=f"Running TATR [{model_name}]"):
    image = Image.open(img_path).convert("RGB")
    w, h = image.size

    results = run_tatr(image)

    rows = get_boxes(results, ROW_LABEL, ROW_THRESH, w, h, ROW_NMS_IOU)
    cols = get_boxes(results, COL_LABEL, COL_THRESH, w, h, COL_NMS_IOU)

    # ---- contiguity enforcement ----
    # rows = make_rows_contiguous(rows, w, h)
    cols = make_cols_contiguous(cols, w, h)

    preds[img_path.name] = {
        "rows": rows,
        "cols": cols,
    }

    draw(
        image.copy(),
        rows,
        cols,
        os.path.join(IMAGE_OUT_DIR, img_path.name),
    )

    with open(JSON_OUT_PATH, "w") as f:
        json.dump(preds, f, indent=2)

print("\n✔ Done")
print(f"Images → {IMAGE_OUT_DIR}")
print(f"JSON   → {JSON_OUT_PATH}")
