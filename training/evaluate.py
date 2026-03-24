"""
Model Evaluation Module

Comprehensive evaluation with emphasis on False Positive Rate.
Generates confusion matrix, ROC curves, threshold analysis,
and per-video predictions with confidence scores.
"""

import os
import sys
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, precision_score, recall_score, f1_score,
    accuracy_score,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.video_classifier import VideoMAEClassifier
from data.dataset import ShopliftingVideoDataset, create_train_val_split
from data.augmentation import get_val_transform
from config.hardware import detect_hardware, get_torch_device


def evaluate_model(
    model: VideoMAEClassifier,
    dataloader: DataLoader,
    device: torch.device,
    output_dir: str = "./evaluation",
    dataset: Optional[ShopliftingVideoDataset] = None,
) -> dict:
    """
    Run comprehensive model evaluation.

    Args:
        model: Trained VideoMAEClassifier.
        dataloader: Validation/test DataLoader.
        device: Target device.
        output_dir: Directory for saving plots and reports.
        dataset: Optional — original dataset for video-level info.

    Returns:
        Dict with all evaluation metrics and per-video scores.
    """
    os.makedirs(output_dir, exist_ok=True)

    model.eval()
    all_labels = []
    all_probs = []
    all_preds = []

    print("Running evaluation...")
    with torch.no_grad():
        for clips, labels in dataloader:
            clips = clips.to(device)
            logits = model(clips)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()

            all_labels.extend(labels.numpy())
            all_probs.extend(probs)
            all_preds.extend(preds)

    y_true = np.array(all_labels)
    y_probs = np.array(all_probs)
    y_pred = np.array(all_preds)

    # ---- Core Metrics ----
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "total_samples": len(y_true),
    }

    # ---- Print Results ----
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"\n📊 Core Metrics:")
    print(f"   Accuracy:  {metrics['accuracy']:.4f}")
    print(f"   Precision: {metrics['precision']:.4f}")
    print(f"   Recall:    {metrics['recall']:.4f}")
    print(f"   F1 Score:  {metrics['f1']:.4f}")

    print(f"\n🎯 FALSE POSITIVE RATE: {metrics['fpr']:.4f} "
          f"({'✅ PASS' if fpr < 0.05 else '❌ FAIL'} — target < 5%)")
    if fpr < 0.02:
        print(f"   ✅ Within 2% target!")

    print(f"\n📋 Confusion Matrix:")
    print(f"   True Normal / Pred Normal (TN):     {tn}")
    print(f"   True Normal / Pred Shoplifting (FP): {fp}  ← FALSE POSITIVES")
    print(f"   True Shoplifting / Pred Normal (FN): {fn}")
    print(f"   True Shoplifting / Pred Shoplift (TP): {tp}")

    # ---- 1. Confusion Matrix Plot ----
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Normal", "Shoplifting"],
        yticklabels=["Normal", "Shoplifting"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix (FPR: {fpr:.4f})")
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"\n📈 Confusion matrix saved: {cm_path}")

    # ---- 2. ROC Curve ----
    if len(np.unique(y_true)) > 1:
        fpr_curve, tpr_curve, roc_thresholds = roc_curve(y_true, y_probs)
        roc_auc = auc(fpr_curve, tpr_curve)
        metrics["auc"] = float(roc_auc)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr_curve, tpr_curve, "b-", lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
        ax.plot([0, 1], [0, 1], "r--", label="Random")
        ax.axvline(x=0.05, color="g", linestyle=":", label="5% FPR target")
        ax.axvline(x=0.02, color="orange", linestyle=":", label="2% FPR target")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        roc_path = os.path.join(output_dir, "roc_curve.png")
        plt.savefig(roc_path, dpi=150)
        plt.close()
        print(f"📈 ROC curve saved: {roc_path}")

    # ---- 3. Threshold Analysis ----
    thresholds_to_test = np.arange(0.1, 1.0, 0.05)
    threshold_results = []

    for t in thresholds_to_test:
        t_pred = (y_probs >= t).astype(int)
        t_cm = confusion_matrix(y_true, t_pred, labels=[0, 1])
        t_tn, t_fp, t_fn, t_tp = t_cm.ravel() if t_cm.size == 4 else (0, 0, 0, 0)
        t_fpr = t_fp / (t_fp + t_tn) if (t_fp + t_tn) > 0 else 0.0
        t_prec = t_tp / (t_tp + t_fp) if (t_tp + t_fp) > 0 else 0.0
        t_rec = t_tp / (t_tp + t_fn) if (t_tp + t_fn) > 0 else 0.0

        threshold_results.append({
            "threshold": float(t),
            "fpr": float(t_fpr),
            "precision": float(t_prec),
            "recall": float(t_rec),
            "tp": int(t_tp),
            "fp": int(t_fp),
        })

    metrics["threshold_analysis"] = threshold_results

    # Plot threshold analysis
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    thresholds = [r["threshold"] for r in threshold_results]
    fprs = [r["fpr"] for r in threshold_results]
    precs = [r["precision"] for r in threshold_results]
    recs = [r["recall"] for r in threshold_results]

    ax1.plot(thresholds, fprs, "r-o", label="FPR", markersize=3)
    ax1.axhline(y=0.05, color="g", linestyle="--", label="5% target")
    ax1.axhline(y=0.02, color="orange", linestyle="--", label="2% target")
    ax1.set_xlabel("Threshold")
    ax1.set_ylabel("False Positive Rate")
    ax1.set_title("FPR vs Threshold")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(thresholds, precs, "b-o", label="Precision", markersize=3)
    ax2.plot(thresholds, recs, "g-o", label="Recall", markersize=3)
    ax2.set_xlabel("Threshold")
    ax2.set_ylabel("Score")
    ax2.set_title("Precision & Recall vs Threshold")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    thresh_path = os.path.join(output_dir, "threshold_analysis.png")
    plt.savefig(thresh_path, dpi=150)
    plt.close()
    print(f"📈 Threshold analysis saved: {thresh_path}")

    # ---- 4. Per-Video Predictions ----
    per_video = []
    for i in range(len(y_true)):
        entry = {
            "index": i,
            "true_label": "shoplifting" if y_true[i] == 1 else "normal",
            "predicted_label": "shoplifting" if y_pred[i] == 1 else "normal",
            "shoplifting_probability": float(y_probs[i]),
            "correct": bool(y_true[i] == y_pred[i]),
        }
        per_video.append(entry)

    metrics["per_video_predictions"] = per_video

    # ---- 5. Save Full Report ----
    report_path = os.path.join(output_dir, "evaluation_report.json")
    with open(report_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n📄 Full report saved: {report_path}")

    # ---- 6. Find Optimal Threshold ----
    # Find the highest threshold where FPR < 5%
    valid_thresholds = [r for r in threshold_results if r["fpr"] <= 0.05]
    if valid_thresholds:
        # Among those, pick the one with best recall
        optimal = max(valid_thresholds, key=lambda r: r["recall"])
        print(f"\n🎯 Recommended threshold for FPR < 5%: {optimal['threshold']:.2f}")
        print(f"   At this threshold: FPR={optimal['fpr']:.3f}, "
              f"Precision={optimal['precision']:.3f}, Recall={optimal['recall']:.3f}")
        metrics["optimal_threshold"] = optimal["threshold"]
    else:
        print("\n⚠️ No threshold achieves FPR < 5% — model needs more training or data.")

    return metrics


if __name__ == "__main__":
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Evaluate VideoMAE model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--dataset", type=str, default="./dataset", help="Dataset directory")
    parser.add_argument("--config", type=str, default=None, help="Config YAML file")
    parser.add_argument("--output", type=str, default="./evaluation", help="Output directory")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/mps/cpu)")
    args = parser.parse_args()

    config_path = args.config or str(PROJECT_ROOT / "config" / "config.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)

    hw = detect_hardware(args.device or "auto")
    device = get_torch_device(hw)

    # Load model
    model_cfg = config.get("video_model", {})
    model = VideoMAEClassifier(
        model_name=model_cfg.get("model_name", "MCG-NJU/videomae-base-finetuned-kinetics"),
        num_classes=model_cfg.get("num_classes", 2),
    )
    model.load_finetuned(args.checkpoint)
    model.to(device)

    # Load dataset
    val_transform = get_val_transform(config)
    dataset = ShopliftingVideoDataset(
        root_dir=args.dataset,
        num_frames=config.get("preprocessing", {}).get("num_frames", 16),
    )
    _, val_subset = create_train_val_split(dataset)

    from training.train_video_model import TransformSubset
    val_dataset = TransformSubset(val_subset, val_transform)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

    # Evaluate
    results = evaluate_model(model, val_loader, device, args.output, dataset)
