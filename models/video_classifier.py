"""
VideoMAE Classifier Module (Prong 1)

Wraps the HuggingFace VideoMAE v2 model for binary classification:
shoplifting (1) vs. normal (0). Supports fine-tuning with frozen backbone
layers, inference, checkpoint loading, and ONNX export.
"""

import os
from typing import Optional

import torch
import torch.nn as nn
import numpy as np

from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor


class VideoMAEClassifier(nn.Module):
    """
    VideoMAE v2 wrapper for binary shoplifting detection.

    The model processes 16-frame video clips and outputs a probability
    score from 0 (normal) to 1 (shoplifting).
    """

    LABEL_MAP = {0: "normal", 1: "shoplifting"}

    def __init__(
        self,
        model_name: str = "MCG-NJU/videomae-base-finetuned-kinetics",
        num_classes: int = 2,
        num_layers_to_unfreeze: int = 4,
        dropout: float = 0.3,
        device: Optional[str] = None,
    ):
        """
        Args:
            model_name: HuggingFace model identifier.
            num_classes: Number of output classes (2 for binary).
            num_layers_to_unfreeze: Number of transformer layers to fine-tune.
            dropout: Dropout rate for the classification head.
            device: Target device (auto-detected if None).
        """
        super().__init__()

        self.model_name = model_name
        self.num_classes = num_classes
        self.num_layers_to_unfreeze = num_layers_to_unfreeze

        # Load pretrained model
        self.model = VideoMAEForVideoClassification.from_pretrained(
            model_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )

        # Replace classifier head with custom head including dropout
        hidden_size = self.model.config.hidden_size
        self.model.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

        # Freeze backbone, unfreeze last N layers
        self.freeze_backbone(num_layers_to_unfreeze)

        # Load the image processor for inference preprocessing
        self.processor = VideoMAEImageProcessor.from_pretrained(model_name)

        # Device
        if device is None:
            if torch.cuda.is_available():
                self.device_name = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device_name = "mps"
            else:
                self.device_name = "cpu"
        else:
            self.device_name = device

    def freeze_backbone(self, num_layers_to_unfreeze: int = 4):
        """
        Freeze all backbone layers except the last N transformer layers
        and the classification head.

        Args:
            num_layers_to_unfreeze: Number of transformer encoder layers to keep trainable.
        """
        # Freeze everything first
        for param in self.model.parameters():
            param.requires_grad = False

        # Unfreeze classifier head
        for param in self.model.classifier.parameters():
            param.requires_grad = True

        # Unfreeze the fc_norm (layer norm before classifier)
        if hasattr(self.model.videomae, "fc_norm"):
            for param in self.model.videomae.fc_norm.parameters():
                param.requires_grad = True

        # Unfreeze last N encoder layers
        encoder_layers = self.model.videomae.encoder.layer
        total_layers = len(encoder_layers)
        for i in range(max(0, total_layers - num_layers_to_unfreeze), total_layers):
            for param in encoder_layers[i].parameters():
                param.requires_grad = True

        # Count trainable params
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        print(f"Trainable parameters: {trainable:,} / {total:,} "
              f"({100*trainable/total:.1f}%)")

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            pixel_values: Tensor of shape (B, T, C, H, W) or (B, C, T, H, W).

        Returns:
            Logits tensor of shape (B, num_classes).
        """
        # VideoMAE expects (B, T, C, H, W) — some dataloaders give (B, C, T, H, W)
        if pixel_values.dim() == 5:
            # Check if channels are in position 1 (B, C, T, H, W) -- C is usually 3
            if pixel_values.shape[1] == 3 and pixel_values.shape[2] != 3:
                # (B, C, T, H, W) → (B, T, C, H, W)
                pixel_values = pixel_values.permute(0, 2, 1, 3, 4)

        outputs = self.model(pixel_values=pixel_values)
        return outputs.logits

    def predict(self, clip_tensor: torch.Tensor) -> float:
        """
        Predict shoplifting probability for a single clip.

        Args:
            clip_tensor: Tensor of shape (T, C, H, W) — a single video clip.

        Returns:
            Float probability of shoplifting (0-1).
        """
        self.eval()
        device = next(self.parameters()).device

        with torch.no_grad():
            # Add batch dimension
            x = clip_tensor.unsqueeze(0).to(device)
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=1)
            # Index 1 = shoplifting probability
            shoplifting_prob = probs[0, 1].item()

        return shoplifting_prob

    def predict_batch(self, clips: torch.Tensor) -> np.ndarray:
        """
        Predict shoplifting probabilities for a batch of clips.

        Args:
            clips: Tensor of shape (B, T, C, H, W).

        Returns:
            Numpy array of shoplifting probabilities, shape (B,).
        """
        self.eval()
        device = next(self.parameters()).device

        with torch.no_grad():
            x = clips.to(device)
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=1)
            return probs[:, 1].cpu().numpy()

    def preprocess_for_inference(self, frames: list) -> torch.Tensor:
        """
        Preprocess raw frames using the HuggingFace processor for inference.

        Args:
            frames: List of numpy arrays (H, W, C) in RGB, uint8.

        Returns:
            Tensor of shape (T, C, H, W) ready for predict().
        """
        inputs = self.processor(
            list(frames),
            return_tensors="pt",
        )
        # Output shape: (1, T, C, H, W) → squeeze batch dim
        pixel_values = inputs["pixel_values"].squeeze(0)
        return pixel_values

    def load_finetuned(self, checkpoint_path: str):
        """
        Load fine-tuned weights from a checkpoint.

        Args:
            checkpoint_path: Path to the .pt/.pth checkpoint file.
        """
        try:
            # PyTorch 2.6+ defaults to weights_only=True which rejects numpy objects
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except TypeError:
            # Fallback for older PyTorch versions
            checkpoint = torch.load(checkpoint_path, map_location="cpu")

        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        elif "state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["state_dict"])
        else:
            self.model.load_state_dict(checkpoint)

        print(f"Loaded fine-tuned weights from: {checkpoint_path}")

    def save_checkpoint(self, path: str, **extra):
        """
        Save model checkpoint.

        Args:
            path: Output file path.
            **extra: Additional data to include (e.g., epoch, metrics).
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "model_name": self.model_name,
            "num_classes": self.num_classes,
            **extra,
        }
        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")

    def export_onnx(self, output_path: str, num_frames: int = 16, size: int = 224):
        """
        Export the model to ONNX format.

        Args:
            output_path: Path for the ONNX file.
            num_frames: Number of input frames.
            size: Spatial resolution.
        """
        self.eval()
        self.to("cpu")

        dummy_input = torch.randn(1, num_frames, 3, size, size)

        torch.onnx.export(
            self.model,
            (dummy_input,),
            output_path,
            opset_version=14,
            input_names=["pixel_values"],
            output_names=["logits"],
            dynamic_axes={
                "pixel_values": {0: "batch_size"},
                "logits": {0: "batch_size"},
            },
        )
        print(f"ONNX model exported: {output_path}")

    def get_trainable_params(self) -> list:
        """Return list of trainable parameter groups for optimizer."""
        return [p for p in self.model.parameters() if p.requires_grad]


class FocalLoss(nn.Module):
    """
    Focal Loss with asymmetric class weights.

    Penalizes false positives (normal → shoplifting) more heavily than
    false negatives (shoplifting → normal), encoding the "innocent until
    proven guilty" philosophy.

    Loss = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(
        self,
        gamma: float = 2.0,
        class_weights: Optional[list] = None,
        reduction: str = "mean",
    ):
        """
        Args:
            gamma: Focusing parameter. Higher = more focus on hard examples.
            class_weights: Per-class weights [weight_normal, weight_shoplifting].
                           Higher weight on normal class penalizes FPs more.
            reduction: 'mean', 'sum', or 'none'.
        """
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

        if class_weights is not None:
            self.register_buffer(
                "class_weights",
                torch.tensor(class_weights, dtype=torch.float32),
            )
        else:
            # Default: penalize FP 3x more than FN
            self.register_buffer(
                "class_weights",
                torch.tensor([3.0, 1.0], dtype=torch.float32),
            )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            logits: Model output, shape (B, num_classes).
            targets: Ground truth labels, shape (B,), values in {0, 1}.

        Returns:
            Scalar loss.
        """
        probs = torch.softmax(logits, dim=1)
        targets_one_hot = torch.zeros_like(probs)
        targets_one_hot.scatter_(1, targets.unsqueeze(1), 1)

        # Get class weights for each sample
        alpha = self.class_weights.to(logits.device)
        alpha_t = alpha.unsqueeze(0) * targets_one_hot  # (B, C)
        alpha_t = alpha_t.sum(dim=1)  # (B,)

        # Focal modulator
        p_t = (probs * targets_one_hot).sum(dim=1)  # (B,) — prob of true class
        focal_weight = (1 - p_t) ** self.gamma

        # Cross-entropy
        ce_loss = -torch.log(p_t + 1e-8)

        # Combined
        loss = alpha_t * focal_weight * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


if __name__ == "__main__":
    print("Loading VideoMAE classifier...")
    model = VideoMAEClassifier()
    print(f"\nModel loaded on device: {model.device_name}")
    print(f"Number of classes: {model.num_classes}")

    # Test with random input
    dummy = torch.randn(1, 16, 3, 224, 224)
    model.eval()
    with torch.no_grad():
        logits = model(dummy)
    print(f"Output logits shape: {logits.shape}")
    print(f"Predictions: {torch.softmax(logits, dim=1)}")
