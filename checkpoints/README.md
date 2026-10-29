# Checkpoints

```
checkpoints/
├── spectrum.pth          # SPECTRUM state dict (TATR v1.1-all architecture)
└── vlms/                 # Only needed for ctr/
    ├── Qwen3-VL-8B-Instruct/
    ├── Gemma-4-12B/
    ├── GLM-4.1V-9B-Thinking/
    ├── Llama-3.2-11B-Vision-Instruct/
    ├── Molmo-7B-D-0924/
    ├── Phi-4-multimodal-instruct/
    └── deepseek-vl2-tiny/
```

- **SPECTRUM:** download from TODO-add-link and save as `checkpoints/spectrum.pth`. It is loaded on top of `microsoft/table-transformer-structure-recognition-v1.1-all` with class ids column = 1, row = 2.
- **VLMs:** download from Hugging Face with `huggingface-cli download <repo-id> --local-dir checkpoints/vlms/<folder>`, or pass `--model-path` to the CTR scripts.
