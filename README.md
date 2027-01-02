<h1 align="center">PRISM: Pan-Script Table Structure Recognition by Invariant Spatial Modeling</h1>

<p align="center">
  <b>Jahanvi Rajput, Dhruv Kudale, Nitin Singh Patel, Saikiran Kasturi, Ganesh Ramakrishnan</b><br>
  Indian Institute of Technology Bombay · BharatGen
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.39900">
    <img src="https://img.shields.io/badge/arXiv-2611.39900-b31b1b.svg" alt="arXiv">
  </a>
  <img src="https://img.shields.io/badge/WACV-2027-4b44ce.svg" alt="WACV 2027">
  <a href="https://huggingface.co/datasets/jahanvirajput/CUSTARD">
    <img src="https://img.shields.io/badge/CUSTARD-%F0%9F%A4%97%20HuggingFace-yellow.svg" alt="CUSTARD dataset">
  </a>
  <a href="https://huggingface.co/datasets/jahanvirajput/TRIFLE">
    <img src="https://img.shields.io/badge/TRIFLE-%F0%9F%A4%97%20HuggingFace-yellow.svg" alt="TRIFLE dataset">
  </a>
  <a href="https://github.com/JahanviRajputTIH/PRISM/releases">
    <img src="https://img.shields.io/badge/Models-Releases-blue.svg" alt="Models">
  </a>
</p>

---

## Abstract

**Table Structure Recognition (TSR)** is the foundation of table understanding, so its errors carry over into **Table Reconstruction (TR)** and **Complex Table Reasoning (CTR)**. Most TSR methods are built for English and rely on script-specific text cues, so they degrade on non-Latin tables. We present **PRISM**, a *decoupled, script-agnostic* TSR framework that predicts physical and logical structure separately and aligns them on a common grid. Its physical model, **SPECTRUM**, is trained on **text-masked** English tables. It learns from ruling lines, alignment, and spacing instead of glyphs, and transfers to unseen scripts **without any multilingual supervision**.

We also introduce two multilingual benchmarks: **CUSTARD** for TSR in 12 non-Latin languages, and **TRIFLE** for TR and CTR in Hindi, Telugu, and Punjabi. PRISM improves multilingual TSR by **4.9 percentage points**, with gains of **3.5** in TR and **2.8** in CTR, and stays competitive on English benchmarks.

---

## Repository Structure

```
├── spectrum/               # SPECTRUM: physical TSR inference and evaluation
├── prism/                  # PRISM: grid-based alignment of SPECTRUM and SPRINT outputs
├── table_reconstruction/   # Cell-wise OCR for full table reconstruction
├── ctr/                    # Complex table reasoning with VLMs on TRIFLE
├── evaluation/teds/        # TEDS and TEDS-S evaluation
├── data/                   # CUSTARD and TRIFLE ground truth and download script
└── predictions/            # Released model outputs behind the paper's tables
```

Each folder has its own README with details.

---

## Framework Overview

| Component | Description |
|---|---|
| **SPECTRUM** | Physical TSR. Detects rows and columns as bounding boxes. A Table Transformer (TATR) fine-tuned on text-masked English tables, with no change to the architecture. |
| **SPRINT** | Logical TSR. An existing [script-agnostic model](https://arxiv.org/abs/2503.11932) that predicts cell order and spans as an **OTSL** sequence. |
| **PRISM** | Aligns both outputs on a grid, with physical structure taking priority on conflicts. Produces **HTML in which every cell has a bounding box**. |
| **TR and CTR** | Cell-wise OCR fills the HTML to reconstruct the table, and an LLM then reasons over it. |

---

## Key Highlights

- **Script-agnostic by design** → trained only on English tables, tested on 12 non-Latin languages.
- **Better multilingual structure** → **85.5** TEDS-S on CUSTARD, against 80.6 for DELTA, with the best score in all 12 languages.
- **Better reconstruction** → **73.8** TEDS on Hindi and **74.9** on Telugu with EasyOCR, against 67.7 and 71.0 for DELTA.
- **Better reasoning** → PRISM with Qwen-3-8B reaches **59.7** ANLS on TRIFLE, against 46.8 for the best end-to-end VLM.

---

## Datasets

| Dataset | Description | Source |
|---|---|---|
| **CUSTARD** | 1,215 tables in 12 non-Latin languages, with row and column boxes and logical structure, for TSR | [Hugging Face](https://huggingface.co/datasets/jahanvirajput/CUSTARD) |
| **TRIFLE** | Reconstructed HTML and 714 reasoning QA pairs on Hindi, Telugu and Punjabi tables, for TR and CTR | [Hugging Face](https://huggingface.co/datasets/jahanvirajput/TRIFLE) |
| **PubTables-1M** | English scientific tables, for training and evaluation | [GitHub](https://github.com/microsoft/table-transformer) |
| **PubTabNet** | English scientific tables, for evaluation | [GitHub](https://github.com/ibm-aur-nlp/PubTabNet) |
| **FinTabNet** | English financial tables, for evaluation | [IBM Developer](https://developer.ibm.com/exchanges/data/all/fintabnet/) |

---

## Getting Started

### Installation

```bash
git clone https://github.com/JahanviRajputTIH/PRISM.git
cd PRISM
conda create -n prism python=3.10 -y && conda activate prism
pip install -r requirements.txt
```

Table reconstruction also needs Tesseract with the Hindi, Punjabi, and Telugu language packs:

```bash
sudo apt install tesseract-ocr tesseract-ocr-hin tesseract-ocr-pan tesseract-ocr-tel
```

### Data and Models

1. Download CUSTARD and TRIFLE into the folders the scripts expect (see [`data/README.md`](data/README.md)):

   ```bash
   python data/download.py
   ```

2. Download SPECTRUM from [Releases](https://github.com/JahanviRajputTIH/PRISM/releases) and save it as `checkpoints/spectrum.pth`. SPRINT is there too, but its outputs are already in `predictions/sprint/`.

### Usage

```bash
# 1. Detect rows and columns with SPECTRUM
python spectrum/infer.py

# 2. Evaluate row and column detection on CUSTARD
python spectrum/evaluate.py

# 3. Align SPECTRUM and SPRINT outputs into HTML
python prism/get_aligned_outputs.py

# 4. Reconstruct tables with cell-wise OCR
python table_reconstruction/get_ocr.py
python table_reconstruction/ocr_csv_to_json.py

# 5. Compute TEDS and TEDS-S
python evaluation/teds/eval.py

# 6. Run a VLM on the TRIFLE questions
python ctr/run_batch.py --model qwen3vl --resume
```

Steps 2 and 5 use the released files in `predictions/`, so they run without a GPU, images or model weights. [`predictions/README.md`](predictions/README.md) lists which file belongs to which table in the paper.

---

## Results

**Physical TSR on CUSTARD**

| Model | Row AP50 | Row AP | Row AR | Col AP50 | Col AP | Col AR | mAP50 |
|---|---|---|---|---|---|---|---|
| YOLOv11 | 73.1 | 39.4 | 58.4 | 86.7 | **62.0** | **76.9** | 79.9 |
| DETR | 80.9 | 47.3 | 61.9 | 80.7 | 54.3 | 64.3 | 80.8 |
| TATR | 80.1 | 53.6 | 65.6 | 87.1 | 56.0 | 70.0 | 83.6 |
| **SPECTRUM** | **83.0** | **54.0** | **67.8** | **88.5** | 59.4 | 72.7 | **85.7** |

**Multilingual TSR on CUSTARD (TEDS-S)**

| Language | MTL-TabNet | DELTA | PRISM |
|---|---|---|---|
| Assamese | 76.5 | 80.3 | **87.2** |
| Bengali | 61.4 | 68.6 | **76.7** |
| Chinese | 86.2 | 93.7 | **94.1** |
| Gujarati | 79.6 | 71.4 | **80.1** |
| Hindi | 75.1 | 80.9 | **87.5** |
| Kannada | 67.2 | 73.3 | **78.7** |
| Malayalam | 81.1 | 86.4 | **87.6** |
| Oriya | 82.8 | 88.8 | **91.6** |
| Punjabi | 51.5 | 77.9 | **82.8** |
| Tamil | 77.8 | 88.9 | **90.7** |
| Telugu | 82.2 | 84.2 | **89.6** |
| Urdu | 70.1 | 73.1 | **79.5** |
| **Overall** | 74.3 | 80.6 | **85.5** |

**English TSR (TEDS-S)**

| Method | FinTabNet | PubTabNet | PubTables-1M |
|---|---|---|---|
| MTL-TabNet | **98.8** | **97.9** | **96.7** |
| DELTA | 93.6 | 93.6 | 86.5 |
| PRISM | 93.8 | 93.8 | 86.5 |

**Table Reconstruction on TRIFLE (TEDS)**

| Method | OCR | Hindi | Telugu | Punjabi |
|---|---|---|---|---|
| MTL-TabNet | End-to-end | 44.3 | 50.1 | 27.4 |
| DELTA | Tesseract | 55.9 | 63.2 | 60.5 |
| DELTA | EasyOCR | 67.7 | 71.0 | – |
| PRISM | Tesseract | 56.0 | 66.1 | **60.9** |
| PRISM | EasyOCR | **73.8** | **74.9** | – |

**Complex Table Reasoning on TRIFLE (ANLS)**

| Approach | ANLS |
|---|---|
| Best end-to-end VLM (Qwen3-VL-8B) | 46.8 |
| **PRISM + Qwen-3-8B** | **59.7** |
| Ground-truth tables + Qwen-3-8B (upper bound) | 84.8 |

---

## Citation

If you use this paper, code, or data in your research, please cite:

```bibtex
@inproceedings{rajput2027prism,
  title     = {PRISM: Pan-Script Table Structure Recognition by Invariant Spatial Modeling},
  author    = {Rajput, Jahanvi and Kudale, Dhruv and Patel, Nitin Singh and Kasturi, Saikiran and Ramakrishnan, Ganesh},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

---

## License

The CUSTARD and TRIFLE annotations are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The TEDS code in `evaluation/teds/` is adapted from [PubTabNet](https://github.com/ibm-aur-nlp/PubTabNet) (Apache 2.0).

---

## Acknowledgements

This work was supported by the Government of India through MeitY and DST via the BharatGen initiative. Jahanvi Rajput's PhD is supported by the Prime Minister's Research Fellowship (PMRF). PRISM builds on [Table Transformer](https://github.com/microsoft/table-transformer), [SPRINT](https://arxiv.org/abs/2503.11932) and [DELTA](https://github.com/Bharatgen-Tech/Tables-Decoded).

---

## Contact

For questions, please open an issue or contact Jahanvi Rajput at [23d0378@iitb.ac.in](mailto:23d0378@iitb.ac.in).
