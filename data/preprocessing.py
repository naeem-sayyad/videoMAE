"""
Video Preprocessing Module

Frame sampling, resizing, normalization, and end-to-end video-to-tensor
pipelines for both training and inference.
"""

import cv2
import numpy as np
import torch
from typing import Optional


# ImageNet normalization (used by VideoMAE)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def sample_frames(
    video_path: str,
    num_frames: int = 16,
    start_ratio: float = 0.0,
    end_ratio: float = 1.0,
) -> list:
    """
    Uniformly sample frames from a video file.

    Args:
        video_path: Path to the video file.
        num_frames: Number of frames to sample.
        start_ratio: Start position as fraction of video length (0-1).
        end_ratio: End position as fraction of video length (0-1).

    Returns:
        List of numpy arrays (H, W, C) in RGB format.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise ValueError(f"Video has 0 frames: {video_path}")

    # Calculate frame range
    start_frame = int(total_frames * start_ratio)
    end_frame = int(total_frames * end_ratio) - 1
    end_frame = max(end_frame, start_frame)

    available = end_frame - start_frame + 1

    if available >= num_frames:
        indices = np.linspace(start_frame, end_frame, num_frames, dtype=int)
    else:
        # Repeat frames if too few available
        indices = np.linspace(start_frame, end_frame, available, dtype=int)
        indices = np.pad(indices, (0, num_frames - available), mode="wrap")

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        elif frames:
            frames.append(frames[-1].copy())
        else:
            frames.append(np.zeros((224, 224, 3), dtype=np.uint8))

    cap.release()
    return frames


def resize_frames(
    frames: list,
    size: int = 224,
    interpolation: int = cv2.INTER_LINEAR,
) -> list:
    """
    Resize all frames to (size, size).

    Args:
        frames: List of numpy arrays (H, W, C).
        size: Target spatial dimension.
        interpolation: OpenCV interpolation method.

    Returns:
        List of resized numpy arrays (size, size, C).
    """
    return [cv2.resize(f, (size, size), interpolation=interpolation) for f in frames]


def normalize_frames(
    frames: np.ndarray,
    mean: Optional[np.ndarray] = None,
    std: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Normalize frames with mean and std (ImageNet defaults).

    Args:
        frames: Array of shape (T, H, W, C) or (H, W, C), float32, range [0, 1].
        mean: Per-channel mean. Defaults to ImageNet mean.
        std: Per-channel std. Defaults to ImageNet std.

    Returns:
        Normalized array of same shape.
    """
    if mean is None:
        mean = IMAGENET_MEAN
    if std is None:
        std = IMAGENET_STD

    return (frames - mean) / std


def frames_to_tensor(
    frames: list,
    size: int = 224,
    normalize: bool = True,
) -> torch.Tensor:
    """
    Convert a list of RGB frames to a normalized PyTorch tensor.

    Args:
        frames: List of numpy arrays (H, W, C) in RGB, uint8.
        size: Target spatial dimension.
        normalize: Whether to apply ImageNet normalization.

    Returns:
        Tensor of shape (num_frames, 3, size, size), float32.
    """
    # Resize
    frames = resize_frames(frames, size)

    # Stack to (T, H, W, C) and convert to float
    arr = np.stack(frames, axis=0).astype(np.float32) / 255.0

    # Normalize
    if normalize:
        arr = normalize_frames(arr)

    # Convert to tensor: (T, H, W, C) → (T, C, H, W)
    tensor = torch.from_numpy(arr).permute(0, 3, 1, 2)

    return tensor


def video_to_clip(
    video_path: str,
    num_frames: int = 16,
    size: int = 224,
    normalize: bool = True,
) -> torch.Tensor:
    """
    End-to-end: video file → normalized tensor clip.

    Args:
        video_path: Path to video file.
        num_frames: Number of frames to sample.
        size: Target spatial dimension.
        normalize: Whether to apply ImageNet normalization.

    Returns:
        Tensor of shape (num_frames, 3, size, size), float32.
    """
    frames = sample_frames(video_path, num_frames)
    return frames_to_tensor(frames, size, normalize)


def get_video_info(video_path: str) -> dict:
    """
    Extract metadata from a video file.

    Returns:
        Dict with keys: total_frames, fps, width, height, duration_seconds.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    info = {
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    info["duration_seconds"] = (
        info["total_frames"] / info["fps"] if info["fps"] > 0 else 0
    )

    cap.release()
    return info


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python preprocessing.py <video_path>")
        sys.exit(1)

    path = sys.argv[1]
    info = get_video_info(path)
    print(f"Video info: {info}")

    clip = video_to_clip(path, num_frames=16)
    print(f"Clip tensor shape: {clip.shape}")
    print(f"Value range: [{clip.min():.3f}, {clip.max():.3f}]")
