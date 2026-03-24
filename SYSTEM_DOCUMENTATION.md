# Shoplifting Detection System — Full Technical Documentation

---

## Table of Contents

1. [What This System Does](#1-what-this-system-does)
2. [Overall Architecture](#2-overall-architecture)
3. [Prong 1 — VideoMAE Classifier](#3-prong-1--videomae-classifier)
4. [Prong 2 — YOLO + BotSORT + Behavioral Analysis](#4-prong-2--yolo--botsort--behavioral-analysis)
5. [Fusion — Combining Both Prongs](#5-fusion--combining-both-prongs)
6. [Data Flow: Video Upload to Final Label](#6-data-flow-video-upload-to-final-label)
7. [Configuration Reference](#7-configuration-reference)
8. [The Bug We Found and Fixed](#8-the-bug-we-found-and-fixed)
9. [File Structure and What Each File Does](#9-file-structure-and-what-each-file-does)
10. [Sensitivity Slider Explained](#10-sensitivity-slider-explained)
11. [Training Notes](#11-training-notes)
12. [How to Run](#12-how-to-run)

---

## 1. What This System Does

This system analyzes retail CCTV footage and classifies it as **NORMAL**, **SUSPICIOUS**, or **SHOPLIFTING**.

It does not rely on a single model. It uses two independent detection methods running in parallel and combines their results. This is the "two-prong" architecture — if only one prong fires, the system is conservative. Both prongs must agree before escalating to SHOPLIFTING.

**Core philosophy: Innocent until proven guilty.** The system is deliberately tuned to minimize false positives (flagging normal customers). Missing a real theft is less bad than falsely accusing an innocent person.

---

## 2. Overall Architecture

```
Video File
    │
    ├──► Prong 1: VideoMAE Model ──────────────────────► video_score (0.0 to 1.0)
    │         (runs ONCE on full video)                        │
    │                                                          │
    └──► Prong 2: YOLO + BotSORT + Behavior ──────────► behavior_score (0.0 to 1.0)
              (runs EVERY frame, per person)                   │
                                                               │
                                                    ┌──────────▼──────────┐
                                                    │   Fusion Decider    │
                                                    │  (weighted average) │
                                                    └──────────┬──────────┘
                                                               │
                                                    NORMAL / SUSPICIOUS / SHOPLIFTING
```

- **Prong 1** looks at the video as a whole — it understands motion patterns at a clip level.
- **Prong 2** tracks individual people frame-by-frame and watches for suspicious physical behaviors.
- **Fusion** combines both scores with weights (70% video model, 30% behavior) and applies threshold logic.

---

## 3. Prong 1 — VideoMAE Classifier

### What is VideoMAE?

VideoMAE (Video Masked Autoencoder) is a transformer-based model from HuggingFace (`MCG-NJU/videomae-base-finetuned-kinetics`). It was originally pre-trained on Kinetics (a large action recognition dataset). We fine-tuned it for binary classification: **normal (0) vs shoplifting (1)**.

### How it works

1. Takes exactly **16 frames** from a video.
2. Passes them through a transformer backbone.
3. The classification head (a Dropout + Linear layer) outputs 2 logits.
4. A softmax converts logits to probabilities. Index 1 = shoplifting probability.
5. That probability is the `video_score` (0.0 = definitely normal, 1.0 = definitely shoplifting).

### Fine-tuning strategy

- The entire backbone is **frozen** except the last 4 transformer encoder layers.
- Only ~10% of parameters are trained — this prevents overfitting on a small dataset.
- A **Focal Loss** with asymmetric class weights is used:
  - Normal class weight: 3.0
  - Shoplifting class weight: 1.0
  - This means misclassifying a normal video as shoplifting is penalized 3× more than the reverse.
- Result: 0% false positive rate, 1.0 precision on validation.

### Critical: Frame sampling must match training

The model was trained using `np.linspace(0, total_frames-1, 16)` — 16 frames sampled **uniformly across the entire video**. This is not 16 consecutive frames. The spacing covers the full duration.

Inference MUST use the same sampling method. If you feed 16 consecutive frames, the model sees a tiny time window and gives wrong scores because its internal motion representations do not match what it was trained on.

This is handled by `data/preprocessing.py → video_to_clip()`:

```python
# sample_frames() internally does this:
indices = np.linspace(start_frame, end_frame, num_frames, dtype=int)
```

**Relevant files:**
- `models/video_classifier.py` — model class, `predict()`, `load_finetuned()`
- `data/preprocessing.py` — `video_to_clip()`, `sample_frames()`, `frames_to_tensor()`
- `checkpoints/best_model.pt` — fine-tuned weights

---

## 4. Prong 2 — YOLO + BotSORT + Behavioral Analysis

### Object Detection and Tracking

**YOLOv8n** runs on every frame and detects:
- Persons (class 0)
- Items of interest: handbag (26), backpack (24), suitcase (28), bottle (39), cell phone (67)

**BotSORT** tracker assigns consistent IDs to each detected person across frames. So "Person #3" in frame 1 is the same "Person #3" in frame 100.

Each person gets a `TrackHistory` object that accumulates their bounding boxes, positions, and timestamps over time.

### Behavioral Analysis

`models/behavior_analyzer.py → BehaviorAnalyzer.analyze()` runs on the accumulated track histories every frame. It computes 4 sub-scores per person:

| Signal | What it detects | Weight |
|--------|----------------|--------|
| **Concealment** | Person's bbox overlaps with an item's bbox, then item disappears for N frames | 0.35 |
| **Trajectory** | Person moves toward exit without passing through checkout zone | 0.30 |
| **Dwell** | Very short "still" period (item interaction) followed by rapid movement (grab-and-go) | 0.20 |
| **Orientation** | Frequent aspect-ratio and lateral position changes = looking around nervously | 0.15 |

```
behavior_overall_score = 0.35 × concealment + 0.30 × trajectory + 0.20 × dwell + 0.15 × orientation
```

The `behavior_score` ranges from 0 to 1. A score of 0 means none of these signals fired. A score of 1 means everything fired at maximum intensity.

**Note:** Behavioral analysis only works well if the video has items visible (handbags, bottles, etc.) and the person moves around enough for trajectory/dwell to activate. For short videos or videos with no trackable items, behavior_score will often be 0.

**Relevant files:**
- `models/object_tracker.py` — YOLOv8 wrapper, BotSORT, `TrackHistory`
- `models/behavior_analyzer.py` — 4 behavioral signals, weighted combination

---

## 5. Fusion — Combining Both Prongs

**File:** `models/fusion.py → FusionDecider`

### Step 1: Weighted fusion score

```python
final_score = 0.7 × video_score + 0.3 × behavior_score
```

The video model gets 70% weight because it is the more reliable signal (fine-tuned specifically for shoplifting). Behavioral analysis is supporting evidence (30%).

### Step 2: Threshold comparison

Thresholds depend on the sensitivity slider. At balanced (50), config.yaml values are used directly:

| Sensitivity | `high_threshold` | `medium_threshold` |
|---|---|---|
| 0–20 (very conservative) | 0.90 | 0.70 |
| 21–40 (conservative, default=25) | 0.80 | 0.60 |
| 41–60 (balanced) | **0.65** ← config | **0.40** ← config |
| 61–80 (aggressive) | 0.50 | 0.30 |
| 81–100 (very aggressive) | 0.40 | 0.20 |

### Step 3: Label determination

```
if final_score >= high_threshold AND both prongs elevated:
    → SHOPLIFTING

elif final_score >= medium_threshold OR (final_score >= high_threshold but only one prong elevated):
    → SUSPICIOUS

else:
    → NORMAL
```

"Both prongs elevated" means:
- `video_score >= video_minimum_for_shoplifting (0.40)` AND
- `behavior_score >= behavior_minimum_for_shoplifting (0.30)`

If only the video model fires but behavior is low — maximum label is SUSPICIOUS (not SHOPLIFTING). This is the "both must agree" safety rule.

### Step 4: Video-minimum upgrade rule (added in our fix)

```python
if label == "NORMAL" and video_score >= video_minimum_for_shoplifting (0.40):
    label = "SUSPICIOUS"
```

This ensures that if the video model clearly flags a clip (score ≥ 0.40), the result is never downgraded to NORMAL even if behavior score is zero. The video model's signal is too important to be silenced by a missing behavior score.

### Debug print (added for verification)

Every time fusion runs, it prints:
```
FUSION DEBUG: video=0.5625 behavior=0.0000 final=0.3938 label=SUSPICIOUS
```

Remove this line from `models/fusion.py:135` once you are done debugging.

---

## 6. Data Flow: Video Upload to Final Label

Here is the exact sequence when you upload a video in the Streamlit UI:

```
1. app.py: User uploads video → saved to /tmp/somevideoXXX.mp4

2. app.py: _run_analysis() called
   → Loads config/config.yaml
   → Creates InferencePipeline(video_model_path, config, sensitivity)

3. inference/pipeline.py: InferencePipeline.__init__()
   → Loads VideoMAEClassifier with fine-tuned weights from checkpoints/best_model.pt
   → Creates ObjectTracker (YOLOv8n)
   → Creates BehaviorAnalyzer
   → Creates FusionDecider.from_config(config)
      - high_threshold = 0.65 (from config)
      - medium_threshold = 0.40 (from config)
      - video_minimum_for_shoplifting = 0.40 (from config)

4. inference/pipeline.py: process_video() called
   ┌─────────────────────────────────────────────────────────────────┐
   │ PRONG 1 — Runs ONCE before the frame loop                       │
   │   video_to_clip(video_path, num_frames=16, size=224)            │
   │   → sample_frames(): np.linspace across full video              │
   │   → frames_to_tensor(): resize → float32 → normalize → tensor  │
   │   video_score = video_model.predict(clip_tensor)                │
   │   Prints: "VideoMAE score: 0.5625 (latency: 450.0ms)"          │
   └─────────────────────────────────────────────────────────────────┘

   ┌─────────────────────────────────────────────────────────────────┐
   │ PRONG 2 — Runs every frame in a loop                            │
   │   For each frame:                                               │
   │     YOLO detects persons and items                              │
   │     BotSORT assigns track IDs                                   │
   │     BehaviorAnalyzer.analyze() computes behavior_score per person│
   │                                                                 │
   │     For each detected person:                                   │
   │       FusionDecider.decide_detailed(                            │
   │           video_score,      ← same score from step above        │
   │           behavior_score,   ← per-person, updated each frame    │
   │           sensitivity=25,                                       │
   │       )                                                         │
   │       → If label != NORMAL: event is recorded                  │
   └─────────────────────────────────────────────────────────────────┘

5. app.py: result.events → displayed as warnings/errors in UI
   - SHOPLIFTING → st.error()  (red)
   - SUSPICIOUS  → st.warning() (yellow)
   - NORMAL events are never recorded, UI shows "No events"
```

### What determines the final label shown in the UI

The UI shows **events**. An event is created only when `fusion_result.label != "NORMAL"`. So:

- If video_score is high but NO person is detected by YOLO → no events → UI says "All clear"
- If a person is detected but label stays NORMAL → no events → UI says "All clear"
- If label is SUSPICIOUS or SHOPLIFTING → event recorded → shown in UI timeline

---

## 7. Configuration Reference

**File:** `config/config.yaml`

The important section is `fusion`:

```yaml
fusion:
  video_weight: 0.7                      # VideoMAE gets 70% of the final score
  behavior_weight: 0.3                   # Behavior gets 30%
  thresholds:
    high: 0.65                           # Above this + both agree = SHOPLIFTING
    medium: 0.40                         # Above this = SUSPICIOUS (at balanced sensitivity)
  video_minimum_for_shoplifting: 0.40    # VideoMAE must exceed this for SHOPLIFTING
  behavior_minimum_for_shoplifting: 0.30 # Behavior must exceed this for SHOPLIFTING
```

These `thresholds.high` and `thresholds.medium` values are used as the **balanced baseline** (sensitivity 41–60). At other sensitivity levels, fixed offsets are applied on top (see Section 5 table above).

**Important:** These config values were previously being ignored by the code. After our fix, they are now properly loaded and used.

---

## 8. The Bug We Found and Fixed

### The symptom

Uploading a shoplifting video in the Streamlit UI always showed "No suspicious events detected. All clear!" even though testing the model in isolation gave a correct score of 0.5625.

### Root cause analysis

**Trace with video_score=0.5625, behavior_score=0.0, sensitivity=25:**

```
final_score = 0.7 × 0.5625 + 0.3 × 0.0 = 0.394
```

**Bug 1: `_get_thresholds()` was ignoring config.yaml**

The old code had a hardcoded `SENSITIVITY_PRESETS` dict. At sensitivity=25 (conservative), it returned `high=0.80, medium=0.60`. These values were hardcoded. The config.yaml values (`high=0.65, medium=0.40`) were loaded into `self.high_threshold` and `self.medium_threshold` but `_get_thresholds()` never used those instance variables — it only used the hardcoded dict.

Result: `final_score=0.394 < medium=0.60 → NORMAL`

**Bug 2: No video-minimum upgrade rule**

Even if you corrected Bug 1 (so medium=0.40 at balanced), the math gives:
- `final_score = 0.394` (still just below `medium=0.40`)

There was no rule that said "if the video model alone flags this clip, at least say SUSPICIOUS." So a zero behavior score was mathematically pulling the final score below the threshold and silently producing NORMAL.

**Bug 3: Wrong fallback defaults**

`video_minimum_for_shoplifting` defaulted to `0.6` in `__init__` and `from_config()`. The config said `0.40`. If config loading ever failed, the fallback was wrong.

### The fix

**Fix 1 — `_get_thresholds()` now scales around config values:**

```python
def _get_thresholds(self, sensitivity):
    bh = self.high_threshold    # 0.65 from config
    bm = self.medium_threshold  # 0.40 from config

    if sensitivity <= 20:    return min(1.0, bh+0.25), min(1.0, bm+0.30)  # very conservative
    elif sensitivity <= 40:  return min(1.0, bh+0.15), min(1.0, bm+0.20)  # conservative
    elif sensitivity <= 60:  return bh, bm                                  # balanced ← config values
    elif sensitivity <= 80:  return max(0.05, bh-0.15), max(0.05, bm-0.10) # aggressive
    else:                    return max(0.05, bh-0.25), max(0.05, bm-0.20) # very aggressive
```

**Fix 2 — Video-minimum upgrade rule:**

```python
# After determining the initial label:
if label == "NORMAL" and video_score >= self.video_min:
    label = "SUSPICIOUS"
```

**Fix 3 — Corrected defaults:**

`video_minimum_for_shoplifting` default changed from `0.6` to `0.40` in both `__init__` and `from_config()`.

### Verified end-to-end trace after fix

```
video_score  = 0.5625
behavior_score = 0.0
sensitivity  = 25 → high=0.80, medium=0.60 (conservative offsets)

final_score  = 0.7 × 0.5625 + 0.3 × 0.0 = 0.394

0.394 >= 0.80? No
0.394 >= 0.60? No
→ Initial label: NORMAL

Video upgrade rule:
0.5625 >= video_min (0.40)? YES
→ label upgraded to: SUSPICIOUS ✓

Terminal output:
FUSION DEBUG: video=0.5625 behavior=0.0000 final=0.3938 label=SUSPICIOUS

UI: Shows yellow warning with SUSPICIOUS event ✓
```

---

## 9. File Structure and What Each File Does

```
VideoMAE2/
│
├── app.py                          Streamlit UI. Upload video, sensitivity slider,
│                                   displays event timeline.
│
├── main.py                         CLI entry point. Used for stream/batch processing.
│
├── config/
│   ├── config.yaml                 Central config. All thresholds, weights, paths here.
│   └── hardware.py                 Auto-detects CUDA / MPS / CPU.
│
├── data/
│   ├── preprocessing.py            sample_frames(), frames_to_tensor(), video_to_clip()
│   │                               CRITICAL: uses np.linspace for uniform sampling.
│   ├── dataset.py                  PyTorch Dataset for training (loads video clips).
│   └── augmentation.py             Training augmentations (flip, jitter, crop).
│
├── models/
│   ├── video_classifier.py         VideoMAEClassifier wrapper. predict(), load_finetuned().
│   │                               Also contains FocalLoss class.
│   ├── object_tracker.py           YOLOv8 + BotSORT wrapper. TrackHistory dataclass.
│   ├── behavior_analyzer.py        4 behavioral signals → weighted behavior_score.
│   └── fusion.py                   FusionDecider. Combines video+behavior → final label.
│
├── inference/
│   ├── pipeline.py                 Main InferencePipeline. process_video() and
│   │                               process_frame_single() for realtime.
│   └── realtime.py                 Realtime stream processing.
│
├── training/
│   ├── train_video_model.py        Fine-tuning loop (run in Colab).
│   ├── evaluate.py                 Validation metrics.
│   └── export_models.py            ONNX export utility.
│
└── checkpoints/
    └── best_model.pt               Fine-tuned VideoMAE weights. Loaded at inference time.
```

---

## 10. Sensitivity Slider Explained

The slider in the UI goes 0 to 100. It controls how aggressively the system flags events.

| Slider value | Preset | high_threshold | medium_threshold | Use case |
|---|---|---|---|---|
| 0–20 | Very Conservative | 0.90 | 0.70 | Almost nothing gets flagged. Very few alerts. |
| **21–40** | **Conservative** | **0.80** | **0.60** | **Default (25). Recommended for production.** |
| 41–60 | Balanced | 0.65 | 0.40 | Config values used directly. Good for testing. |
| 61–80 | Aggressive | 0.50 | 0.30 | More flags, more false positives. |
| 81–100 | Very Aggressive | 0.40 | 0.20 | Flags almost everything. Not suitable for production. |

The thresholds above assume config.yaml has `high: 0.65, medium: 0.40`. These are the balanced (sensitivity=50) values, and all other levels apply fixed offsets on top.

**Why default is 25 (Conservative)?**

Because the cost of falsely accusing a normal customer is very high. Production systems should err on the side of caution. You catch fewer actual thefts but you also do not harass innocent people.

---

## 11. Training Notes

The model was trained in Google Colab. Key decisions:

**Focal Loss with asymmetric class weights:**
- Normal class weight = 3.0, Shoplifting weight = 1.0
- This penalizes false positives (calling a normal video "shoplifting") 3× more than false negatives.
- Directly encodes the "innocent until proven guilty" principle in the loss function.

**Layer freezing:**
- Freeze entire VideoMAE backbone except last 4 transformer encoder layers + classifier head.
- Keeps ~90% of parameters frozen. Prevents overfitting on small dataset.
- Fine-tuning too many layers with small data causes the model to "forget" its pretrained visual features.

**Early stopping:**
- Monitors `val_precision` (not accuracy, not F1).
- Precision = TP / (TP + FP). Maximizing precision = minimizing false positives.
- Stopping criterion: precision stops improving for 5 consecutive epochs.

**Result:** 0% false positive rate, 1.0 precision on validation set.

---

## 12. How to Run

### Streamlit UI (recommended for demos)

```bash
streamlit run app.py
```

- Upload a video (mp4/avi/mov/mkv)
- Set sensitivity slider (default 25 = conservative)
- Enter checkpoint path `./checkpoints/best_model.pt` in the sidebar
- Click "Analyze Video"
- Check terminal for `FUSION DEBUG` lines
- Check event timeline in UI for SUSPICIOUS/SHOPLIFTING events

### CLI (for batch/headless processing)

```bash
python main.py --video path/to/video.mp4 \
               --model ./checkpoints/best_model.pt \
               --sensitivity 25 \
               --output ./annotated_output.mp4
```

### Testing VideoMAE in isolation

```bash
python -c "
from data.preprocessing import video_to_clip
from models.video_classifier import VideoMAEClassifier

model = VideoMAEClassifier()
model.load_finetuned('./checkpoints/best_model.pt')
clip = video_to_clip('your_video.mp4', num_frames=16)
score = model.predict(clip)
print(f'VideoMAE shoplifting score: {score:.4f}')
"
```

### Testing fusion logic in isolation

```bash
python models/fusion.py
```

Runs built-in test cases and prints pass/fail for each scenario.

---

## Quick Reference: Score Thresholds

| video_score | behavior_score | sensitivity=25 result | Why |
|---|---|---|---|
| 0.10 | 0.0 | NORMAL | Both prongs low |
| 0.56 | 0.0 | **SUSPICIOUS** | video_score ≥ video_min (0.40) → upgrade rule |
| 0.56 | 0.40 | SUSPICIOUS | final=0.51, below conservative medium (0.60) |
| 0.80 | 0.40 | SHOPLIFTING | final=0.68 ≥ high(0.80)? No. At balanced sensitivity(50): final=0.68 ≥ high(0.65) + both agree → SHOPLIFTING |
| 0.90 | 0.50 | SHOPLIFTING | final=0.78, both elevated, above high threshold |
| 0.10 | 0.80 | SUSPICIOUS | Behavior fires, video does not → max SUSPICIOUS |

---

*Document generated for the VideoMAE2 Shoplifting Detection project.*
*Last updated after fixing the fusion threshold bug (March 2026).*
