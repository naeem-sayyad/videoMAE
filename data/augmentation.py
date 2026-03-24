"""
Video Augmentation Module

Temporal and spatial augmentations applied consistently across all frames
in a video clip. Designed for training the VideoMAE fine-tuning pipeline.
"""

import random
import cv2
import numpy as np
import torch
from typing import Optional

from data.preprocessing import IMAGENET_MEAN, IMAGENET_STD, resize_frames


class TemporalJitter:
    """
    Randomly shift frame indices within a window to add temporal noise.
    Applied before frame loading — works on frame index lists.
    """

    def __init__(self, max_shift: int = 2):
        self.max_shift = max_shift

    def __call__(self, indices: np.ndarray, total_frames: int) -> np.ndarray:
        jittered = indices.copy()
        for i in range(len(jittered)):
            shift = random.randint(-self.max_shift, self.max_shift)
            jittered[i] = np.clip(jittered[i] + shift, 0, total_frames - 1)
        return jittered


class VideoTransform:
    """
    Consistent spatial + color augmentations applied identically across
    all frames in a clip. This is critical — random per-frame transforms
    would destroy temporal coherence.
    """

    def __init__(
        self,
        size: int = 224,
        horizontal_flip_prob: float = 0.5,
        color_jitter: Optional[dict] = None,
        random_crop_scale: tuple = (0.8, 1.0),
        random_crop_ratio: tuple = (0.9, 1.1),
        normalize: bool = True,
    ):
        self.size = size
        self.horizontal_flip_prob = horizontal_flip_prob
        self.color_jitter = color_jitter or {
            "brightness": 0.3,
            "contrast": 0.3,
            "saturation": 0.3,
            "hue": 0.1,
        }
        self.random_crop_scale = random_crop_scale
        self.random_crop_ratio = random_crop_ratio
        self.normalize = normalize

    def __call__(self, frames: list) -> torch.Tensor:
        """
        Apply augmentations to a list of frames.

        Args:
            frames: List of numpy arrays (H, W, C) in RGB, uint8.

        Returns:
            Tensor of shape (num_frames, 3, size, size), float32.
        """
        # Decide augmentation parameters ONCE for the entire clip
        do_flip = random.random() < self.horizontal_flip_prob
        crop_params = self._get_crop_params(frames[0].shape[:2])
        color_params = self._get_color_params()

        augmented = []
        for frame in frames:
            # Random resized crop
            frame = self._apply_crop(frame, crop_params)

            # Resize to target size
            frame = cv2.resize(frame, (self.size, self.size))

            # Horizontal flip
            if do_flip:
                frame = np.fliplr(frame).copy()

            # Color jitter
            frame = self._apply_color_jitter(frame, color_params)

            augmented.append(frame)

        # Convert to tensor
        arr = np.stack(augmented, axis=0).astype(np.float32) / 255.0

        if self.normalize:
            arr = (arr - IMAGENET_MEAN) / IMAGENET_STD

        # (T, H, W, C) → (T, C, H, W)
        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2)

        return tensor

    def _get_crop_params(self, frame_shape: tuple) -> dict:
        """Calculate random crop parameters (applied to all frames identically)."""
        h, w = frame_shape
        scale = random.uniform(*self.random_crop_scale)
        ratio = random.uniform(*self.random_crop_ratio)

        crop_h = int(h * scale)
        crop_w = int(crop_h * ratio)
        crop_w = min(crop_w, w)
        crop_h = min(crop_h, h)

        top = random.randint(0, h - crop_h)
        left = random.randint(0, w - crop_w)

        return {"top": top, "left": left, "height": crop_h, "width": crop_w}

    def _apply_crop(self, frame: np.ndarray, params: dict) -> np.ndarray:
        """Apply crop with pre-computed parameters."""
        t, l, h, w = params["top"], params["left"], params["height"], params["width"]
        return frame[t : t + h, l : l + w]

    def _get_color_params(self) -> dict:
        """Sample random color jitter parameters (applied to all frames)."""
        return {
            "brightness": 1.0 + random.uniform(
                -self.color_jitter["brightness"],
                self.color_jitter["brightness"]
            ),
            "contrast": 1.0 + random.uniform(
                -self.color_jitter["contrast"],
                self.color_jitter["contrast"]
            ),
            "saturation": 1.0 + random.uniform(
                -self.color_jitter["saturation"],
                self.color_jitter["saturation"]
            ),
            "hue": random.uniform(
                -self.color_jitter["hue"],
                self.color_jitter["hue"]
            ),
        }

    def _apply_color_jitter(self, frame: np.ndarray, params: dict) -> np.ndarray:
        """Apply color jitter with pre-computed parameters."""
        frame = frame.astype(np.float32)

        # Brightness
        frame = frame * params["brightness"]

        # Contrast
        mean = frame.mean()
        frame = (frame - mean) * params["contrast"] + mean

        # Saturation
        gray = np.mean(frame, axis=2, keepdims=True)
        frame = gray + (frame - gray) * params["saturation"]

        # Hue shift (approximate via RGB rotation)
        if abs(params["hue"]) > 0.01:
            hsv = cv2.cvtColor(
                np.clip(frame, 0, 255).astype(np.uint8),
                cv2.COLOR_RGB2HSV
            ).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + params["hue"] * 180) % 180
            frame = cv2.cvtColor(
                hsv.astype(np.uint8),
                cv2.COLOR_HSV2RGB
            ).astype(np.float32)

        return np.clip(frame, 0, 255).astype(np.uint8)


class ValTransform:
    """
    Validation/inference transform — deterministic center crop + resize.
    No random augmentations.
    """

    def __init__(self, size: int = 224, normalize: bool = True):
        self.size = size
        self.normalize = normalize

    def __call__(self, frames: list) -> torch.Tensor:
        """
        Apply deterministic preprocessing to a list of frames.

        Args:
            frames: List of numpy arrays (H, W, C) in RGB, uint8.

        Returns:
            Tensor of shape (num_frames, 3, size, size), float32.
        """
        processed = []
        for frame in frames:
            # Center crop to square
            h, w = frame.shape[:2]
            if h != w:
                min_dim = min(h, w)
                top = (h - min_dim) // 2
                left = (w - min_dim) // 2
                frame = frame[top : top + min_dim, left : left + min_dim]

            # Resize
            frame = cv2.resize(frame, (self.size, self.size))
            processed.append(frame)

        # Convert to tensor
        arr = np.stack(processed, axis=0).astype(np.float32) / 255.0

        if self.normalize:
            arr = (arr - IMAGENET_MEAN) / IMAGENET_STD

        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2)
        return tensor


def get_train_transform(config: Optional[dict] = None) -> VideoTransform:
    """
    Create the training augmentation pipeline from config.

    Args:
        config: Optional dict with augmentation params from config.yaml.

    Returns:
        VideoTransform instance.
    """
    if config is None:
        config = {}

    aug = config.get("augmentation", {})
    return VideoTransform(
        size=config.get("preprocessing", {}).get("image_size", 224),
        horizontal_flip_prob=aug.get("random_horizontal_flip", 0.5),
        color_jitter=aug.get("color_jitter", None),
        random_crop_scale=tuple(aug.get("random_resized_crop", {}).get("scale", [0.8, 1.0])),
        random_crop_ratio=tuple(aug.get("random_resized_crop", {}).get("ratio", [0.9, 1.1])),
        normalize=True,
    )


def get_val_transform(config: Optional[dict] = None) -> ValTransform:
    """
    Create the validation transform from config.

    Args:
        config: Optional dict with preprocessing params from config.yaml.

    Returns:
        ValTransform instance.
    """
    if config is None:
        config = {}

    size = config.get("preprocessing", {}).get("image_size", 224)
    return ValTransform(size=size, normalize=True)
