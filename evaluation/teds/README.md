# TEDS / TEDS-S evaluation

Tree-Edit-Distance-based Similarity. **TEDS** scores structure and cell text together; **TEDS-S** scores structure only (all cell text replaced by a constant).

| File | Purpose |
|---|---|
| `metric.py` | TEDS implementation (adapted from IBM PubTabNet, Apache 2.0) |
| `parallel.py` | Process-pool helper used by `metric.py` |
| `teds.py` | `get_all_teds(pred_html, true_html)` → `(teds_s, teds)` after normalising `<thead>`, `<th>`, whitespace and span attributes |
| `eval.py` | Per-language TEDS-S and TEDS over a GT/prediction JSON pair; writes a per-image CSV |

## Run

```bash
python evaluation/teds/eval.py
```

Defaults reproduce Table 9 (PRISM + EasyOCR on TRIFLE): `data/TRIFLE/tr_gt.json` vs `predictions/tr/prism_easyocr.json`, languages `hin`, `pun`, `tel`. Change the variables at the top of the script to evaluate other files:

| Paper result | `gt_json_path` | `pred_json_path` | `langs` |
|---|---|---|---|
| Table 9, PRISM + Tesseract | `data/TRIFLE/tr_gt.json` | `predictions/tr/prism_tesseract.json` | `hin, pun, tel` |
| Table 9, DELTA | `data/TRIFLE/tr_gt.json` | `predictions/tr/delta_{tesseract,easyocr}.json` | `hin, pun, tel` |
| Table 7, PRISM (TEDS-S) | `data/CUSTARD/html_gt.json` | `predictions/tsr/prism.json` | all 12 (commented list in the script) |
| Table 7, DELTA (TEDS-S) | `data/CUSTARD/html_gt.json` | `predictions/tsr/delta.json` | all 12 |

`bbox` attributes are stripped before scoring.
