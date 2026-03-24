# 🛡️ Shoplifting Detection System

**Two-prong deep learning system for retail video shoplifting detection with minimum false positives.**

> **Philosophy: Innocent until proven guilty.** Every threshold, weight, and design decision errs toward classifying behavior as normal.

## Architecture

```
┌─────────────────────────────┐     ┌─────────────────────────────────┐
│  Prong 1: VideoMAE v2       │     │  Prong 2: YOLO + BotSORT        │
│  (Primary Classifier)       │     │  (Behavioral Analysis)          │
│                             │     │                                 │
│  16-frame clip → Transformer│     │  Per-frame detection → Tracking │
│  → Shoplifting probability  │     │  → Concealment / Trajectory /   │
│  (0-1)                      │     │    Dwell / Orientation → Score  │
└──────────┬──────────────────┘     └──────────┬──────────────────────┘
           │ 70% weight                        │ 30% weight
           └──────────┬───────────────────────-┘
                      ▼
           ┌────────────────────┐
           │  Fusion + Safety   │
           │  Net: Both prongs  │
           │  must agree for    │
           │  SHOPLIFTING label  │
           └────────────────────┘
```

## Quick Start

### 1. Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 2. Check Hardware
```bash
python main.py --hardware
```

### 3. Train (local or Colab)

**Option A — Local:**
```bash
python main.py --train --dataset ./dataset
```

**Option B — Google Colab:**
Upload `training/colab_notebook.ipynb` to Colab and follow the cells.

### 4. Analyze a Video
```bash
python main.py --video store_clip.mp4 --sensitivity 25 --visualize
```

### 5. Real-Time Webcam
```bash
python main.py --webcam --sensitivity 25
```

### 6. Streamlit UI
```bash
streamlit run app.py
```

## Dataset Structure

```
dataset/
├── normal/          # Normal shopping videos
│   ├── video_001.mp4
│   └── ...
└── shoplifting/     # Shoplifting videos
    ├── video_001.mp4
    └── ...
```

## CLI Reference

| Command | Description |
|---------|-------------|
| `--video <path>` | Analyze a video file |
| `--webcam` | Live webcam detection |
| `--stream <url>` | RTSP stream detection |
| `--train` | Fine-tune VideoMAE |
| `--evaluate` | Evaluate a trained model |
| `--export` | Export to ONNX/OpenVINO/CoreML |
| `--hardware` | Show detected hardware |

**Options:** `--sensitivity 0-100` (default 25), `--model <checkpoint>`, `--visualize`, `--output <path>`

## Evaluation Metrics (Priority Order)

1. **False Positive Rate** — MUST be < 5%, target < 2%
2. **Precision** — of all "shoplifting" flags, what % are correct?
3. **F1 Score** — precision-weighted
4. **Recall** — 60-80% acceptable (better to miss than false-flag)
5. **Inference Speed** — ≥10 FPS target

## Project Structure

```
├── config/
│   ├── config.yaml          # All hyperparameters and thresholds
│   └── hardware.py          # Auto-detect Intel/Apple/NVIDIA
├── data/
│   ├── dataset.py           # PyTorch video dataset
│   ├── preprocessing.py     # Frame sampling & normalization
│   └── augmentation.py      # Temporal + spatial augmentations
├── models/
│   ├── video_classifier.py  # Prong 1: VideoMAE wrapper + FocalLoss
│   ├── object_tracker.py    # Prong 2: YOLO + BotSORT
│   ├── behavior_analyzer.py # Prong 2: Behavioral features
│   └── fusion.py            # Weighted fusion + safety net
├── training/
│   ├── train_video_model.py # Fine-tuning script
│   ├── colab_notebook.ipynb # Self-contained Colab notebook
│   ├── evaluate.py          # Evaluation with FPR emphasis
│   └── export_models.py     # ONNX/OpenVINO/CoreML export
├── inference/
│   ├── pipeline.py          # Full inference pipeline
│   └── realtime.py          # Webcam/stream processing
├── app.py                   # Streamlit demo UI
├── main.py                  # CLI entry point
├── requirements.txt         # Local dependencies
└── requirements-colab.txt   # Colab dependencies
```

## Key Design Decisions

- **Asymmetric Focal Loss**: Normal class weighted 3x heavier — misclassifying a normal customer as shoplifting is penalized 3x more than missing actual shoplifting.
- **Dual-prong safety net**: Both VideoMAE AND behavioral analysis must show elevated scores for a "SHOPLIFTING" label. If only one fires, the result is capped at "SUSPICIOUS."
- **Conservative defaults**: Sensitivity defaults to 25/100 (conservative range). Thresholds default high. The system is designed to under-flag rather than over-flag.
- **Selective fine-tuning**: Only the last 4 transformer layers + classification head are trained, leveraging Kinetics-400 pretrained features for robust action understanding with minimal data.

## Hardware Support

| Platform | PyTorch Device | YOLO Backend | VideoMAE Backend |
|----------|---------------|--------------|-----------------|
| NVIDIA GPU | CUDA | PyTorch | PyTorch FP16 |
| Apple M1/M2/M3 | MPS | PyTorch | PyTorch FP32 |
| Intel + Iris Xe | CPU | OpenVINO FP16 | ONNX Runtime |
| CPU (fallback) | CPU | PyTorch | PyTorch FP32 |

## License

Internal project — all rights reserved.
