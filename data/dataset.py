"""
Video Dataset Module

PyTorch Dataset for loading and sampling 16-frame clips from labeled
shoplifting/normal video files. Supports stratified train/val splitting.
"""

import os
import random
from pathlib import Path
from typing import Optional, Callable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from sklearn.model_selection import StratifiedShuffleSplit


class ShopliftingVideoDataset(Dataset):
    """
    PyTorch Dataset that loads video files and samples fixed-length clips.

    Expected directory structure:
        root_dir/
        ├── normal/
        │   ├── video_001.mp4
        │   └── ...
        └── shoplifting/
            ├── video_001.mp4
            └── ...

    Labels:
        0 = normal
        1 = shoplifting
    """

    LABEL_MAP = {"normal": 0, "shoplifting": 1}
    LABEL_NAMES = {0: "normal", 1: "shoplifting"}

    def __init__(
        self,
        root_dir: str,
        num_frames: int = 16,
        transform: Optional[Callable] = None,
        video_extensions: Optional[list] = None,
    ):
        """
        Args:
            root_dir: Path to dataset root containing class subdirectories.
            num_frames: Number of frames to uniformly sample from each video.
            transform: Optional transform applied to the list of frames.
            video_extensions: Allowed video file extensions.
        """
        self.root_dir = Path(root_dir)
        self.num_frames = num_frames
        self.transform = transform
        self.video_extensions = video_extensions or [".mp4", ".avi", ".mov", ".mkv"]

        self.samples = []   # List of (video_path, label)
        self.labels = []    # For stratified splitting

        self._scan_directory()

    def _scan_directory(self):
        """Scan root directory for video files organized by class."""
        for class_name, label in self.LABEL_MAP.items():
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                print(f"Warning: Class directory {class_dir} not found, skipping.")
                continue

            video_files = sorted([
                f for f in class_dir.iterdir()
                if f.is_file() and f.suffix.lower() in self.video_extensions
            ])

            for vf in video_files:
                self.samples.append((str(vf), label))
                self.labels.append(label)

        if not self.samples:
            raise ValueError(
                f"No videos found in {self.root_dir}. "
                f"Expected subdirectories: {list(self.LABEL_MAP.keys())}"
            )

        print(f"Dataset loaded: {len(self.samples)} videos")
        for class_name, label in self.LABEL_MAP.items():
            count = self.labels.count(label)
            print(f"  {class_name}: {count} videos")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple:
        """
        Load a video clip and its label.

        Returns:
            (clip, label) where clip is a tensor of shape (C, T, H, W) or
            (T, C, H, W) depending on the transform, and label is an int.
        """
        video_path, label = self.samples[idx]
        frames = self._load_frames(video_path)

        if self.transform is not None:
            frames = self.transform(frames)
        else:
            # Default: convert to tensor (T, C, H, W)
            frames = np.stack(frames, axis=0)  # (T, H, W, C)
            frames = frames.astype(np.float32) / 255.0
            frames = torch.from_numpy(frames).permute(0, 3, 1, 2)  # (T, C, H, W)

        return frames, label

    def _load_frames(self, video_path: str) -> list:
        """
        Load video and uniformly sample `num_frames` frames.

        Returns:
            List of numpy arrays (H, W, C) in BGR format, each resized to 224x224.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise ValueError(f"Video has 0 frames: {video_path}")

        # Uniform temporal sampling
        if total_frames >= self.num_frames:
            indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        else:
            # If video is shorter than num_frames, repeat frames
            indices = np.arange(total_frames)
            indices = np.pad(
                indices,
                (0, self.num_frames - total_frames),
                mode="wrap"
            )

        frames = []
        for frame_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ret, frame = cap.read()
            if not ret:
                # If frame read fails, use last successful frame or black frame
                if frames:
                    frames.append(frames[-1].copy())
                else:
                    frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
                continue
            # Convert BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

        cap.release()
        return frames

    def get_class_distribution(self) -> dict:
        """Return the count of each class in the dataset."""
        dist = {}
        for class_name, label in self.LABEL_MAP.items():
            dist[class_name] = self.labels.count(label)
        return dist


def create_train_val_split(
    dataset: ShopliftingVideoDataset,
    train_ratio: float = 0.8,
    random_state: int = 42,
) -> tuple:
    """
    Create stratified train/val split from the dataset.

    Args:
        dataset: ShopliftingVideoDataset instance.
        train_ratio: Fraction of data for training.
        random_state: Random seed for reproducibility.

    Returns:
        (train_subset, val_subset) — PyTorch Subset objects.
    """
    labels = np.array(dataset.labels)
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=train_ratio,
        random_state=random_state,
    )

    train_indices, val_indices = next(splitter.split(np.zeros(len(labels)), labels))

    train_subset = Subset(dataset, train_indices.tolist())
    val_subset = Subset(dataset, val_indices.tolist())

    print(f"\nTrain/Val split:")
    print(f"  Train: {len(train_subset)} videos")
    print(f"  Val:   {len(val_subset)} videos")

    # Show class distribution in each split
    for split_name, indices in [("Train", train_indices), ("Val", val_indices)]:
        split_labels = labels[indices]
        for class_name, label in dataset.LABEL_MAP.items():
            count = (split_labels == label).sum()
            print(f"    {split_name} - {class_name}: {count}")

    return train_subset, val_subset


if __name__ == "__main__":
    # Quick test
    import sys
    dataset_dir = sys.argv[1] if len(sys.argv) > 1 else "./dataset"
    ds = ShopliftingVideoDataset(dataset_dir)
    print(f"\nClass distribution: {ds.get_class_distribution()}")
    train_ds, val_ds = create_train_val_split(ds)
    print(f"\nLoading first sample...")
    clip, label = ds[0]
    print(f"Clip shape: {clip.shape}, Label: {label} ({ds.LABEL_NAMES[label]})")
