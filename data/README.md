# Data

Both datasets are on Hugging Face: [**CUSTARD**](https://huggingface.co/datasets/jahanvirajput/CUSTARD) and [**TRIFLE**](https://huggingface.co/datasets/jahanvirajput/TRIFLE).

## Download

Run this from the repository root. It downloads both datasets and places the files where the scripts expect them:

```bash
python data/download.py            # both datasets
python data/download.py custard    # or only one
python data/download.py trifle
```

To browse or load the datasets without this repository:

```python
from datasets import load_dataset

custard = load_dataset("jahanvirajput/CUSTARD", split="test")
trifle = load_dataset("jahanvirajput/TRIFLE", split="test")
```

## Folder structure

```
data/
├── download.py              # Downloads the files marked ← download
├── CUSTARD/
│   ├── annotations.json     # Row/column boxes, COCO format (1,215 images)
│   ├── logical_tsr_gt.json  # Logical structure, {image: OTSL}
│   ├── html_gt.json         # Structure HTML with cell bboxes, {image: html} (TEDS-S GT)
│   ├── roboflow/            # All table images, e.g. hin-12_png.rf.<hash>.jpg    ← download
│   └── images/              # Hindi, Telugu, Punjabi as PNG for OCR, e.g. hin-12.png  ← download
└── TRIFLE/
    ├── tr_gt.json           # Reconstructed HTML (structure + content) used for Table 9
    ├── trifle_qa.json       # Reasoning QA pairs                                 ← download
    └── images/{hin,tel,pun}/ # TRIFLE table images, e.g. hin-1.png               ← download
```

## CUSTARD

**[huggingface.co/datasets/jahanvirajput/CUSTARD](https://huggingface.co/datasets/jahanvirajput/CUSTARD)** (CC BY 4.0)

1,215 tables in 12 non-Latin languages (Assamese, Bengali, Chinese, Gujarati, Hindi, Kannada, Malayalam, Oriya, Punjabi, Tamil, Telugu, Urdu), built on [MUSTARD](https://huggingface.co/datasets/badrivishalk/MUSTARD). Images are named `<lang>-<id>` with prefixes `asm, ben, chi, guj, hin, kan, mal, ori, pun, tam, tel, urd`.

- **Images:** the released images are the JPG export that the row and column boxes were drawn on. `download.py` also saves the Hindi, Telugu and Punjabi ones as PNG for the OCR step.
- **COCO categories:** `1 = column`, `2 = row`. Each image entry keeps its original name in `extra.name`.
- **Mirror:** the images and boxes are also on [Roboflow Universe](https://universe.roboflow.com/delta-j3fai/custard-fmfwx).

## TRIFLE

**[huggingface.co/datasets/jahanvirajput/TRIFLE](https://huggingface.co/datasets/jahanvirajput/TRIFLE)** (CC BY 4.0)

714 manually verified reasoning QA pairs over tables in Hindi, Telugu and Punjabi. The Hindi images are taken from [TORQUE](https://huggingface.co/datasets/jahanvirajput/TORQUE), and the Telugu and Punjabi images from CUSTARD.

| Language | Tables on Hugging Face | QA pairs |
|---|---|---|
| Hindi | 161 | 312 |
| Telugu | 102 | 204 |
| Punjabi | 99 | 198 |
| **Total** | **362** | **714** |

The paper counts 364 tables (71 scanned, 293 digitally born), including 163 in Hindi. The Hugging Face release has the 362 tables that have at least one question.
