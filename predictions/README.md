# Released predictions

Model outputs used to produce the paper's tables, so results can be reproduced without re-running inference.

| Path | Content | Used in |
|---|---|---|
| `physical_tsr/spectrum_preds.json` | SPECTRUM row/column boxes on CUSTARD | Table 5 |
| `physical_tsr/tatr_preds.json` | Pre-trained TATR | Table 5 |
| `physical_tsr/detr_preds.json` | RF-DETR trained on the masked dataset | Table 5 |
| `physical_tsr/yolov11_preds.json` | YOLOv11 trained on the masked dataset | Table 5 |
| `sprint/sprint-all-preds.{json,csv}` | SPRINT OTSL for all CUSTARD tables (input to PRISM) | Tables 7, 9 |
| `sprint/per_language/*.csv` | Raw per-language SPRINT outputs (before prefixing) | — |
| `tsr/prism.json` | PRISM structure HTML (SPECTRUM + SPRINT) | Table 7 |
| `tsr/delta.json` | DELTA structure HTML (TATR + SPRINT) | Table 7 |
| `tsr/mtl-tabnet/*.json` | MTL-TabNet structure predictions per language | Table 7 |
| `tr/prism_{tesseract,easyocr}.json` | PRISM + OCR reconstructions on TRIFLE | Table 9 |
| `tr/delta_{tesseract,easyocr}.json` | DELTA + OCR reconstructions on TRIFLE | Table 9 |
| `tr/mtl-tabnet/*.json` | MTL-TabNet end-to-end reconstructions (Hindi, Telugu) | Table 9 |

Physical TSR files use `{image: {"rows": [[x1,y1,x2,y2],...], "cols": [...]}}`. HTML files use `{image: html}`. MTL-TabNet files are keyed by the numeric image id within each language (e.g. `90.png`).
