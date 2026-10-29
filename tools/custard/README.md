# CUSTARD annotation tools

`preannotate_with_tatr.py` runs the off-the-shelf TATR (`table-transformer-structure-recognition-v1.1-all`, threshold 0.7, NMS 0.1) on `data/CUSTARD/images/` and writes COCO-format row/column boxes to `outputs/custard_preannotations.json` (category 1 = column, 2 = row).

These boxes were only a starting point: they were imported into Roboflow and every table was then manually corrected by six annotators and verified by two others. The final ground truth is `data/CUSTARD/annotations.json`.
