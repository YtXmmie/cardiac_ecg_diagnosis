# Cardiac ECG Diagnosis — Quick Demo Guide

This folder contains a **fast end-to-end demo** of the cross-modal (CXR→ECG) cardiac diagnosis pipeline on a small subset of MIMIC data (512 samples). It runs the full three-stage training for both required ECG pretraining strategies and produces evaluation metrics + an interactive Streamlit demo.

## 1. Demo configs

| Config | Purpose |
|--------|---------|
| `configs/demo.yaml` | Strategy 1 (CroMoTEX-style contrastive) demo. `batch_size=32`, `num_workers=4`. |
| `configs/demo_mae.yaml` | Strategy 2 (ECCL-style MAE) demo. Uses a smaller MAE decoder and `batch_size=8`/`num_workers=0` to fit an 8 GB laptop GPU. |

Both configs write artifacts to `./checkpoints_demo` and `./outputs_demo` so they do **not** overwrite the full-report checkpoints.

## 2. Run the full demo pipelines

```powershell
# Strategy 1: contrastive
python train.py --config configs/demo.yaml --ecg_strategy contrastive --device cuda

# Strategy 2: MAE
python train.py --config configs/demo_mae.yaml --ecg_strategy mae --device cuda
```

Each run executes:

1. **Stage 1** – ECG self-supervised pretraining (contrastive or MAE) + CXR teacher supervised pretraining.
2. **Stage 2** – Cross-modal alignment with AHNP + prototype losses.
3. **Stage 3** – ECG-only fine-tuning, saving `final_ecg_model_<strategy>.pt`.

## 3. Evaluate

```powershell
# Contrastive
python evaluate.py --config configs/demo_mae.yaml `
  --checkpoint checkpoints_demo/final_ecg_model_contrastive.pt --split test --tsne

# MAE
python evaluate.py --config configs/demo_mae.yaml `
  --checkpoint checkpoints_demo/final_ecg_model_mae.pt --split test --tsne --ecg_strategy mae
```

Outputs:

- `outputs_demo/eval_contrastive.log`
- `outputs_demo/eval_mae.log`
- `outputs_demo/tsne_test_contrastive.png`
- `outputs_demo/tsne_test_mae.png`

> Note: metrics are intentionally modest because the demo uses only 512 samples and 2–3 epochs per stage. Use `configs/default.yaml` for the full experiment.

## 4. Interactive web demo

A Streamlit app is provided in `demo_app.py`.

```powershell
.\.venv\Scripts\activate
streamlit run demo_app.py
```

Then open http://localhost:8501. The sidebar lets you:

- Choose the strategy (`contrastive` or `mae`).
- Pick the checkpoint directory (`./checkpoints_demo`).
- Select a sample from `D:/MIMIC/test_matched_rechunked.h5`.
- Adjust the positive-class probability threshold.

The main panel shows predicted probabilities (bar chart + table) and plots Lead II of the selected ECG.

## 5. Key code changes for the demo

- `configs/demo_mae.yaml` – lighter MAE decoder (`decoder_embed_dim=256`, `decoder_depth=4`, `decoder_num_heads=8`) and `batch_size=8` to avoid OOM on 8 GB VRAM.
- `trainers/stage1_pretrain.py` – explicitly deletes the full MAE model and calls `torch.cuda.empty_cache()` after extracting the encoder, freeing memory before alignment.
- `trainers/*.py` + `evaluate.py` – `prefetch_factor` is now only set when `num_workers > 0`, allowing single-process demo loading.
- `evaluate.py` – added `--ecg_strategy` (with filename heuristic fallback) so MAE checkpoints load the correct ViT encoder.
- `inference/inference.py` + `demo_app.py` – new reusable inference module and Streamlit frontend.

## 6. Files produced

```text
checkpoints_demo/
  ├── final_ecg_model_contrastive.pt
  ├── final_ecg_model_mae.pt
  ├── ecg_encoder_contrastive.pt
  ├── ecg_encoder_mae.pt
  ├── ecg_mae.pt
  ├── cxr_teacher_pretrained.pt
  ├── alignment_weights_contrastive.pt
  └── alignment_weights_mae.pt

outputs_demo/
  ├── eval_contrastive.log
  ├── eval_mae.log
  ├── tsne_test_contrastive.png
  └── tsne_test_mae.png
```
