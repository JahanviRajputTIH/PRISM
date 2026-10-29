# PRISM — Decoupled multilingual TSR

PRISM combines two independently predicted, script-agnostic structures:

- **Physical structure**: row and column boxes from SPECTRUM (`predictions/physical_tsr/spectrum_preds.json`).
- **Logical structure**: an OTSL sequence per table from [SPRINT](https://arxiv.org/abs/2503.11932) (`predictions/sprint/sprint-all-preds.json`).

Rows and columns are sorted, intersected into a grid of cells, and the OTSL sequence is reshaped to that grid (physical structure wins on conflict). The result is HTML in which every `<td>` carries its grounded `bbox`, ready for cell-wise OCR.

| File | Purpose |
|---|---|
| `get_aligned_outputs.py` | Runs the alignment for every image in `data/CUSTARD/roboflow/` and writes `outputs/tsr/prism_tsr_results.csv` (`img_name`, `html_string`) |
| `logical_tsr.py` | OTSL utilities: `align_otsl_from_rows_cols` fixes the OTSL length / `N` positions to the detected grid; `convert_to_html` emits bbox-attributed HTML with spans |
| `sprint_utils/merge_and_prefix.py` | Merges per-language SPRINT outputs (`predictions/sprint/per_language/`) and adds the language prefix (`hin-`, `tel-`, …) |
| `sprint_utils/otsl_csv_to_json.py` | Converts the space-separated SPRINT CSV to the `{image: otsl}` JSON used by PRISM |
| `sprint_utils/compute_sprint_row_cols.py` | Row/column counts implied by each OTSL sequence (used for the Qwen + SPRINT baseline) |

## Run

```bash
python prism/get_aligned_outputs.py          # → outputs/tsr/prism_tsr_results.csv
python table_reconstruction/tsr_csv_to_json.py  # → outputs/tsr/prism_tsr_results.json
```

`get_aligned_outputs.py` expects image names in the Roboflow export format (`asm-1_png.rf.<hash>.jpg`); output keys are mapped back to `asm-1.png`. To use a different physical TSR model, point `fpp` at another file in `predictions/physical_tsr/`.

## OTSL tokens

SPRINT emits `F`/`E` (filled/empty cell), `L` (merge with left), `U` (merge with up), `X` (merge both) and `N` (new row). Leading `U` in the first row and `L` in the first column are invalid and are converted to cells before HTML conversion.
