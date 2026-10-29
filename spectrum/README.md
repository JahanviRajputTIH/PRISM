# SPECTRUM — Script-agnostic Physical TSR

SPECTRUM detects **rows** and **columns** of a table image as bounding boxes. It is the Table Transformer (TATR, `microsoft/table-transformer-structure-recognition-v1.1-all`) further fine-tuned on partially text-masked English tables (PubTables-1M + ICDAR-2013), so it learns geometry-centric cues that transfer to unseen scripts. No architectural change and no multilingual supervision is needed.

| File | Purpose | Paper |
|---|---|---|
| `infer.py` | Run SPECTRUM on a folder of images; writes `preds.json` and visualisations | §5.3 |
| `evaluate.py` | COCO AP/AR for rows and columns on all of CUSTARD | Table 5 |
| `evaluate_hindi_subset.py` | Same metrics restricted to images whose name contains `FILTER_KEY` (default `hin`) | Tables 3, 4 |
| `evaluate_single_image.py` | AP@0.5 for a single CUSTARD image (`TARGET_KEY`) | Fig. 6 |
| `baselines/qwen25vl_physical_tsr.ipynb` | Prompt-based Qwen2.5-VL row/column prediction (Colab notebook; edit the Drive paths) | Table 3 |

## Inference

```bash
python spectrum/infer.py
```

| Setting | Value |
|---|---|
| Input images | `data/CUSTARD/roboflow/` |
| Checkpoint | `checkpoints/spectrum.pth` |
| Output | `outputs/physical_tsr/spectrum/preds.json` + `images/` with drawn boxes |
| Class ids | column = 1, row = 2 |
| Score threshold | 0.25 (rows and columns) |
| NMS IoU | 0.25 (rows), 0.1 (columns) |

Columns are post-processed to be contiguous and full-height. The output format is:

```json
{ "image_name.jpg": { "rows": [[x1, y1, x2, y2], ...], "cols": [[x1, y1, x2, y2], ...] } }
```

## Evaluation

```bash
python spectrum/evaluate.py
```

Set `model` at the top of the script to `spectrum`, `tatr`, `detr` or `yolov11` to evaluate any of the released predictions in `predictions/physical_tsr/`. Ground truth is `data/CUSTARD/annotations.json`. Image names are matched through a canonical form, so both `asm-1.png` and Roboflow names like `asm-1_png.rf.<hash>.jpg` work.

## Training

SPECTRUM follows the default TATR fine-tuning configuration: 576 × 576 inputs, 64 epochs, AdamW with learning rate 1e-4, linear warm-up, batch size 8 and early stopping. The training set has 5,244 training and 498 validation images built from ~1,000 PubTables-1M samples, 258 ICDAR-2013 samples and 1,000 contour-masked PubTables-1M variants (Algorithm 1 in the paper), plus random grayscale (10%), Gaussian blur (≤ 1 px) and impulse noise (≤ 1.25% of pixels).
