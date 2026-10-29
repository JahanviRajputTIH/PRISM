import json
import pathlib
from PIL import Image
import tqdm

# ─────────────────────────────────────────────
# Your imports + functions (unchanged)
# ─────────────────────────────────────────────
import torchvision
from PIL import Image
import torch
from transformers import DetrImageProcessor, TableTransformerForObjectDetection

CURRENT_DIR = pathlib.Path(__file__).parent.absolute()
feature_extractor = DetrImageProcessor()
model = TableTransformerForObjectDetection.from_pretrained(
    "microsoft/table-transformer-structure-recognition-v1.1-all"
)

def get_cols_from_tatr(img_file, col_thresh=0.7, col_nms=0.1):
    image = Image.open(img_file).convert("RGB")
    width, height = image.size
    image.resize((int(width * 0.5), int(height * 0.5)))
    encoding = feature_extractor(image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**encoding)
    target_sizes = [image.size[::-1]]

    col_results = feature_extractor.post_process_object_detection(
        outputs, threshold=col_thresh, target_sizes=target_sizes
    )[0]

    col_scores_t = col_results["scores"]
    col_labels_t = col_results["labels"]
    col_boxes_t = col_results["boxes"]

    col_scores, col_boxes = [], []
    for score, label, (xmin, ymin, xmax, ymax) in zip(
        col_scores_t.tolist(),
        col_labels_t.tolist(),
        col_boxes_t.tolist()
    ):
        if model.config.id2label[label] == "table column":
            col_scores.append(score)
            col_boxes.append((xmin, ymin, xmax, ymax))

    try:
        keep = torchvision.ops.nms(
            torch.tensor(col_boxes), torch.tensor(col_scores), iou_threshold=col_nms
        )
        final = torch.tensor(col_boxes)[keep]
    except:
        return []

    return final.tolist()


def get_rows_from_tatr(img_file, col_thresh=0.7, col_nms=0.1):
    image = Image.open(img_file).convert("RGB")
    width, height = image.size
    image.resize((int(width * 0.5), int(height * 0.5)))
    encoding = feature_extractor(image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**encoding)
    target_sizes = [image.size[::-1]]

    col_results = feature_extractor.post_process_object_detection(
        outputs, threshold=col_thresh, target_sizes=target_sizes
    )[0]

    col_scores_t = col_results["scores"]
    col_labels_t = col_results["labels"]
    col_boxes_t = col_results["boxes"]

    col_scores, col_boxes = [], []
    for score, label, (xmin, ymin, xmax, ymax) in zip(
        col_scores_t.tolist(),
        col_labels_t.tolist(),
        col_boxes_t.tolist()
    ):
        if model.config.id2label[label] == "table row":
            col_scores.append(score)
            col_boxes.append((xmin, ymin, xmax, ymax))

    try:
        keep = torchvision.ops.nms(
            torch.tensor(col_boxes), torch.tensor(col_scores), iou_threshold=col_nms
        )
        final = torch.tensor(col_boxes)[keep]
    except:
        return []

    return final.tolist()

# ─────────────────────────────────────────────
# Convert xyxy → COCO bbox
# ─────────────────────────────────────────────
def xyxy_to_coco(xmin, ymin, xmax, ymax):
    return [
        float(xmin),
        float(ymin),
        float(xmax - xmin),
        float(ymax - ymin)
    ]

# ─────────────────────────────────────────────
# COCO generator
# ─────────────────────────────────────────────
def create_coco_annotations(image_folder, output_json="coco_output.json"):

    image_dir = pathlib.Path(image_folder)
    valid_ext = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}

    coco = {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": 1, "name": "column", "supercategory": "table"},
            {"id": 2, "name": "row", "supercategory": "table"}
        ]
    }

    ann_id = 1
    img_id = 1

    for img_path in tqdm.tqdm(sorted(image_dir.iterdir())):
        if img_path.suffix.lower() not in valid_ext:
            continue

        # Load image info
        with Image.open(img_path) as img:
            width, height = img.size

        coco["images"].append({
            "id": img_id,
            "file_name": img_path.name,
            "width": width,
            "height": height
        })

        print(f"Processing: {img_path.name}")

        cols = get_cols_from_tatr(img_path)
        rows = get_rows_from_tatr(img_path)

        # Columns
        for (xmin, ymin, xmax, ymax) in cols:
            bbox = xyxy_to_coco(xmin, ymin, xmax, ymax)
            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,   # column
                "bbox": bbox,
                "area": bbox[2] * bbox[3],
                "iscrowd": 0
            })
            ann_id += 1

        # Rows
        for (xmin, ymin, xmax, ymax) in rows:
            bbox = xyxy_to_coco(xmin, ymin, xmax, ymax)
            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 2,   # row
                "bbox": bbox,
                "area": bbox[2] * bbox[3],
                "iscrowd": 0
            })
            ann_id += 1

        img_id += 1

    pathlib.Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(coco, f, indent=4)

    print(f"\n✅ COCO annotations saved to: {output_json}")


# ─────────────────────────────────────────────
# Execute
# ─────────────────────────────────────────────
if __name__ == "__main__":
    create_coco_annotations(
        image_folder=CURRENT_DIR.parents[1] / "data" / "CUSTARD" / "images",
        output_json=CURRENT_DIR.parents[1] / "outputs" / "custard_preannotations.json"
    )
