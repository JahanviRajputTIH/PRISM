# PRISM: Pan-Script Table Structure Recognition by Invariant Spatial Modeling

**Jahanvi Rajput, Dhruv Kudale, Nitin Singh Patel, Saikiran Kasturi, Ganesh Ramakrishnan**
Indian Institute of Technology Bombay · BharatGen

[**Paper**](TODO-add-paper-link) | [**SPECTRUM weights**](TODO-add-weights-link) | [**CUSTARD**](https://universe.roboflow.com/delta-j3fai/custard-fmfwx) | [**TRIFLE**](TODO-add-trifle-link)

---

Existing Table Structure Recognition (TSR) models are largely English-centric and lean on script-specific textual cues, so they degrade on non-Latin tables. **PRISM** is a decoupled, script-agnostic TSR pipeline:

1. **SPECTRUM** (Physical TSR) detects row and column bounding boxes. It is a Table Transformer (TATR) fine-tuned on *text-masked* English tables, which forces it to rely on geometry (ruling lines, alignment, spacing) rather than glyphs.
2. **SPRINT** (Logical TSR) predicts the table's logical structure as an OTSL sequence.
3. **Grid-based alignment** reconciles the two into bounding-box-attributed HTML, which feeds OCR-based **Table Reconstruction (TR)** and LLM-based **Complex Table Reasoning (CTR)**.

We also release two benchmarks: **CUSTARD** (1,215 tables, 12 non-Latin languages, row/column + logical annotations) and **TRIFLE** (364 tables and 714 reasoning QA pairs in Hindi, Telugu and Punjabi).

## Repository structure

```
PRISM/
├── spectrum/               # Physical TSR: SPECTRUM inference + COCO evaluation (Tables 3–5)
│   └── baselines/          # Prompt-based Qwen2.5-VL physical TSR baseline (Table 3)
├── prism/                  # Grid-based alignment of SPECTRUM boxes + SPRINT OTSL → HTML
│   └── sprint_utils/       # Helpers to merge / convert SPRINT OTSL predictions
├── table_reconstruction/   # Cell-wise OCR on PRISM HTML → full reconstructed tables
├── evaluation/
│   └── teds/               # TEDS / TEDS-S metric and evaluation script (Tables 7, 9)
├── ctr/                    # Complex Table Reasoning with end-to-end VLMs on TRIFLE (Table 10)
│   └── single_image/       # Standalone single-image inference script per VLM
├── tools/custard/          # TATR-based pre-annotation used while building CUSTARD
├── data/                   # CUSTARD + TRIFLE ground truth (images downloaded separately)
├── predictions/            # Released model outputs used to produce the paper's tables
├── checkpoints/            # Place SPECTRUM weights and VLM checkpoints here
└── outputs/                # Created at runtime (git-ignored)
```

Every folder has its own README. All scripts resolve paths relative to the repository root, so they can be run from any working directory.

## Installation

```bash
git clone https://github.com/TODO/PRISM.git
cd PRISM
conda create -n prism python=3.10 -y && conda activate prism
pip install -r requirements.txt
```

Tesseract (with `hin`, `pan`, `tel` language packs) is needed only for table reconstruction:

```bash
sudo apt install tesseract-ocr tesseract-ocr-hin tesseract-ocr-pan tesseract-ocr-tel
```

## Data and checkpoints

1. Download CUSTARD from [Roboflow](https://universe.roboflow.com/delta-j3fai/custard-fmfwx) (COCO export) into `data/CUSTARD/roboflow/`, and the original PNGs into `data/CUSTARD/images/`.
2. Download the TRIFLE images and QA file into `data/TRIFLE/` (see [`data/README.md`](data/README.md)).
3. Download the SPECTRUM checkpoint to `checkpoints/spectrum.pth` (see [`checkpoints/README.md`](checkpoints/README.md)).

## Quick start

```bash
# 1. Physical TSR with SPECTRUM  →  outputs/physical_tsr/spectrum/preds.json
python spectrum/infer.py

# 2. Evaluate row/column detection on CUSTARD (Table 5)
python spectrum/evaluate.py

# 3. PRISM: align SPECTRUM boxes with SPRINT OTSL  →  outputs/tsr/prism_tsr_results.csv
python prism/get_aligned_outputs.py

# 4. Table reconstruction with cell-wise OCR  →  outputs/tr/prism_tesseract.json
python table_reconstruction/get_ocr.py
python table_reconstruction/ocr_csv_to_json.py

# 5. TEDS / TEDS-S evaluation (Tables 7 and 9)
python evaluation/teds/eval.py

# 6. Complex Table Reasoning with an end-to-end VLM on TRIFLE (Table 10)
python ctr/run_batch.py --model qwen3vl --resume
```

Steps 2, 3 and 5 run out of the box on the released files in `predictions/`, so the paper's physical TSR and TEDS numbers can be reproduced without a GPU. See [`predictions/README.md`](predictions/README.md) for which file maps to which table.

## Main results

**Physical TSR on CUSTARD (Table 5)**

| Model | Row AP50 | Row AP | Row AR | Col AP50 | Col AP | Col AR | mAP50 |
|---|---|---|---|---|---|---|---|
| YOLOv11 | 73.1 | 39.4 | 58.4 | 86.7 | 62.0 | 76.9 | 79.9 |
| DETR | 80.9 | 47.3 | 61.9 | 80.7 | 54.3 | 64.3 | 80.8 |
| TATR | 80.1 | 53.6 | 65.6 | 87.1 | 56.0 | 70.0 | 83.6 |
| **SPECTRUM** | **83.0** | **54.0** | **67.8** | **88.5** | 59.4 | 72.7 | **85.7** |

**TSR on CUSTARD, TEDS-S averaged over 12 languages (Table 7):** MTL-TabNet 74.3 · DELTA 80.6 · **PRISM 85.5**

**Table reconstruction on TRIFLE, TEDS (Table 9)**

| Method | OCR | Hindi | Telugu | Punjabi |
|---|---|---|---|---|
| DELTA | Tesseract | 55.9 | 63.2 | 60.5 |
| DELTA | EasyOCR | 67.7 | 71.0 | – |
| **PRISM** | Tesseract | 56.0 | 66.1 | 60.9 |
| **PRISM** | EasyOCR | **73.8** | **74.9** | – |

**Complex Table Reasoning on TRIFLE (Table 10, ANLS):** best end-to-end VLM (Qwen3-VL-8B) 46.8 · **PRISM + Qwen-3-8B 59.7** · ground-truth tables + Qwen-3-8B 84.8

## Citation

```bibtex
@inproceedings{rajput2026prism,
  title     = {PRISM: Pan-Script Table Structure Recognition by Invariant Spatial Modeling},
  author    = {Rajput, Jahanvi and Kudale, Dhruv and Patel, Nitin Singh and Kasturi, Saikiran and Ramakrishnan, Ganesh},
  booktitle = {TODO},
  year      = {2026}
}
```

## Acknowledgements

This work was supported by the Government of India through MeitY and DST via the BharatGen initiative. Jahanvi Rajput's PhD is supported by the Prime Minister's Research Fellowship (PMRF). PRISM builds on [Table Transformer](https://github.com/microsoft/table-transformer), [SPRINT](https://arxiv.org/abs/2503.11932) and DELTA (WACV 2026). The TEDS implementation in `evaluation/teds/` is adapted from IBM's [PubTabNet](https://github.com/ibm-aur-nlp/PubTabNet) (Apache 2.0).

## License

TODO: add a license (e.g. MIT or Apache-2.0 for code, CC BY 4.0 for CUSTARD/TRIFLE annotations).
