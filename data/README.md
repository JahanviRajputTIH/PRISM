# Data

```
data/
├── CUSTARD/
│   ├── annotations.json     # Row/column boxes, COCO format (Roboflow export, 1,215 images)
│   ├── logical_tsr_gt.json  # Logical structure, {image: OTSL}
│   ├── html_gt.json         # Structure HTML with cell bboxes, {image: html} (TEDS-S GT)
│   ├── images/              # Original images, e.g. hin-12.png        ← download
│   └── roboflow/            # Roboflow export, e.g. hin-12_png.rf.<hash>.jpg  ← download
└── TRIFLE/
    ├── tr_gt.json           # Reconstructed HTML (structure + content) for Hindi, Telugu, Punjabi
    ├── trifle_qa.json       # Reasoning QA pairs                       ← download
    └── images/{hin,tel,pun}/ # TRIFLE table images                     ← download
```

## CUSTARD

1,215 tables in 12 non-Latin languages (Assamese, Bengali, Chinese, Gujarati, Hindi, Kannada, Malayalam, Oriya, Punjabi, Tamil, Telugu, Urdu), built on MUSTARD. Images are named `<lang>-<id>.png` with prefixes `asm, ben, chi, guj, hin, kan, mal, ori, pun, tam, tel, urd`.

- **Images and COCO annotations:** [Roboflow Universe](https://universe.roboflow.com/delta-j3fai/custard-fmfwx) (CC BY 4.0). Export in COCO format and place the images in `roboflow/`.
- **Original PNGs** (used for OCR): TODO-add-link → `images/`.
- COCO categories: `1 = column`, `2 = row`. Each image entry keeps its original name in `extra.name`.

## TRIFLE

364 tables (71 scanned, 293 digitally born) and 714 manually verified reasoning QA pairs: Hindi 163 / 312, Telugu 102 / 204, Punjabi 99 / 198 (images / QA pairs).

- **Images and QA pairs:** TODO-add-link.
