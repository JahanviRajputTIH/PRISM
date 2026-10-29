# Table Reconstruction (TR)

Fills each bbox-attributed `<td>` produced by PRISM with OCR text, giving a complete machine-readable HTML table.

| File | Purpose |
|---|---|
| `get_ocr.py` | Crops every `<td bbox="x1 y1 x2 y2">` from the original image and runs Tesseract (`--psm 6`). Language is chosen from the file prefix: `pun` → `pan`, `tel` → `tel`, otherwise `hin`. Only Hindi, Punjabi and Telugu tables (TRIFLE) are processed |
| `ocr_csv_to_json.py` | Converts the OCR CSV into the `{image: html}` JSON used by TEDS |
| `tsr_csv_to_json.py` | Converts the structure-only PRISM CSV into `{image: html}` JSON (for TEDS-S) |

## Run

```bash
python table_reconstruction/get_ocr.py          # outputs/tsr/prism_tsr_results.csv → outputs/tr/prism_tesseract.csv
python table_reconstruction/ocr_csv_to_json.py  # → outputs/tr/prism_tesseract.json
```

Images are read from `data/CUSTARD/images/` using the original names (e.g. `hin-12.png`). The released reconstructions for both Tesseract and EasyOCR are in `predictions/tr/`.
