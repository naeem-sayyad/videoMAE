"""
Object Tracker Module (Prong 2 — Detection & Tracking)

YOLO + BotSORT for detecting and tracking persons and items across
video frames. Provides persistent track IDs for behavioral analysis.
"""

import time
from dataclasses import dataclass, field
from typing import Optional
from collections import defaultdict

import cv2
import numpy as np


@dataclass
class TrackedObject:
    """A single detected and tracked object in a frame."""
    track_id: int
    class_id: int
    class_name: str
    bbox: tuple  # (x1, y1, x2, y2)
    confidence: float
    center: tuple = (0, 0)
    frame_idx: int = 0
    timestamp: float = 0.0

    def __post_init__(self):
        x1, y1, x2, y2 = self.bbox
        self.center = ((x1 + x2) / 2, (y1 + y2) / 2)


@dataclass
class TrackHistory:
    """Complete history of a tracked object across frames."""
    track_id: int
    class_name: str
    positions: list = field(default_factory=list)      # List of (cx, cy)
    bboxes: list = field(default_factory=list)          # List of (x1,y1,x2,y2)
    timestamps: list = field(default_factory=list)      # Frame timestamps
    frame_indices: list = field(default_factory=list)   # Frame numbers
    confidences: list = field(default_factory=list)

    @property
    def last_seen(self) -> float:
        return self.timestamps[-1] if self.timestamps else 0.0

    @property
    def first_seen(self) -> float:
        return self.timestamps[0] if self.timestamps else 0.0

    @property
    def duration(self) -> float:
        return self.last_seen - self.first_seen

    @property
    def last_bbox(self) -> Optional[tuple]:
        return self.bboxes[-1] if self.bboxes else None

    @property
    def last_position(self) -> Optional[tuple]:
        return self.positions[-1] if self.positions else None

    def add_detection(self, obj: TrackedObject):
        """Add a new detection to this track's history."""
        self.positions.append(obj.center)
        self.bboxes.append(obj.bbox)
        self.timestamps.append(obj.timestamp)
        self.frame_indices.append(obj.frame_idx)
        self.confidences.append(obj.confidence)


class ObjectTracker:
    """
    YOLO + BotSORT tracker for detecting and tracking persons and items.

    Uses Ultralytics YOLOv8 with BotSORT for multi-object tracking.
    Maintains persistent track histories for behavioral analysis.
    """

    # COCO class names for items of interest
    TARGET_CLASSES = {
        0: "person",
        24: "backpack",
        26: "handbag",
        28: "suitcase",
        39: "bottle",
        67: "cell_phone",
    }

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.4,
        iou_threshold: float = 0.5,
        tracker_config: str = "botsort.yaml",
        input_size: int = 640,
        target_classes: Optional[dict] = None,
    ):
        """
        Args:
            model_path: YOLO model weights path or name.
            confidence_threshold: Minimum detection confidence.
            iou_threshold: NMS IoU threshold.
            tracker_config: Tracker configuration file.
            input_size: Input resolution for detection.
            target_classes: Dict mapping class_id to class_name.
        """
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.tracker_config = tracker_config
        self.input_size = input_size
        self.target_classes = target_classes or self.TARGET_CLASSES

        # Track histories: track_id → TrackHistory
        self.track_histories: dict[int, TrackHistory] = {}
        self.frame_count = 0
        self.fps = 0.0
        self._last_process_time = 0.0

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: float = 0.0,
    ) -> list[TrackedObject]:
        """
        Detect and track objects in a single frame.

        Args:
            frame: BGR image as numpy array (H, W, C).
            timestamp: Frame timestamp in seconds.

        Returns:
            List of TrackedObject instances detected in this frame.
        """
        start_time = time.time()
        self.frame_count += 1

        # Run YOLO with tracking
        results = self.model.track(
            frame,
            persist=True,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            imgsz=self.input_size,
            tracker=self.tracker_config,
            verbose=False,
            classes=list(self.target_classes.keys()),
        )

        tracked_objects = []

        if results and len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes

            for box in boxes:
                # Get track ID (may be None if tracking failed)
                track_id = int(box.id.item()) if box.id is not None else -1
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                class_name = self.target_classes.get(class_id, f"class_{class_id}")

                obj = TrackedObject(
                    track_id=track_id,
                    class_id=class_id,
                    class_name=class_name,
                    bbox=(x1, y1, x2, y2),
                    confidence=confidence,
                    frame_idx=self.frame_count,
                    timestamp=timestamp,
                )
                tracked_objects.append(obj)

                # Update track history
                if track_id >= 0:
                    if track_id not in self.track_histories:
                        self.track_histories[track_id] = TrackHistory(
                            track_id=track_id,
                            class_name=class_name,
                        )
                    self.track_histories[track_id].add_detection(obj)

        # Calculate FPS
        elapsed = time.time() - start_time
        self._last_process_time = elapsed
        self.fps = 1.0 / elapsed if elapsed > 0 else 0.0

        return tracked_objects

    def get_persons(self, tracked_objects: list[TrackedObject]) -> list[TrackedObject]:
        """Filter tracked objects to only persons."""
        return [obj for obj in tracked_objects if obj.class_name == "person"]

    def get_items(self, tracked_objects: list[TrackedObject]) -> list[TrackedObject]:
        """Filter tracked objects to only items (non-person)."""
        return [obj for obj in tracked_objects if obj.class_name != "person"]

    def get_person_histories(self) -> dict[int, TrackHistory]:
        """Get track histories for persons only."""
        return {
            tid: history
            for tid, history in self.track_histories.items()
            if history.class_name == "person"
        }

    def get_item_histories(self) -> dict[int, TrackHistory]:
        """Get track histories for items only."""
        return {
            tid: history
            for tid, history in self.track_histories.items()
            if history.class_name != "person"
        }

    def get_active_tracks(self, max_age_seconds: float = 2.0) -> dict[int, TrackHistory]:
        """Get tracks that have been seen recently."""
        if not self.track_histories:
            return {}

        latest_ts = max(h.last_seen for h in self.track_histories.values())
        return {
            tid: h
            for tid, h in self.track_histories.items()
            if latest_ts - h.last_seen <= max_age_seconds
        }

    def reset(self):
        """Reset all tracking state."""
        self.track_histories.clear()
        self.frame_count = 0
        self.model.predictor = None  # Reset tracker state

    def draw_annotations(
        self,
        frame: np.ndarray,
        tracked_objects: list[TrackedObject],
        statuses: Optional[dict] = None,
        show_trajectory: bool = False,
    ) -> np.ndarray:
        """
        Draw bounding boxes, labels, and optional trajectories on frame.

        Args:
            frame: BGR image to annotate.
            tracked_objects: Current frame detections.
            statuses: Optional dict mapping track_id → status ("normal"/"suspicious"/"shoplifting").
            show_trajectory: Whether to draw movement trajectories.

        Returns:
            Annotated frame.
        """
        COLOR_MAP = {
            "normal": (0, 255, 0),        # Green
            "suspicious": (0, 255, 255),   # Yellow
            "shoplifting": (0, 0, 255),    # Red
            "default": (255, 255, 255),    # White
        }

        annotated = frame.copy()

        for obj in tracked_objects:
            status = "default"
            if statuses and obj.track_id in statuses:
                status = statuses[obj.track_id]

            color = COLOR_MAP.get(status, COLOR_MAP["default"])
            x1, y1, x2, y2 = [int(v) for v in obj.bbox]

            # Draw bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Draw label
            label = f"ID:{obj.track_id} {obj.class_name}"
            if status != "default":
                label += f" [{status.upper()}]"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)
            cv2.putText(
                annotated, label, (x1, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
            )

            # Draw trajectory
            if show_trajectory and obj.track_id in self.track_histories:
                history = self.track_histories[obj.track_id]
                points = [(int(p[0]), int(p[1])) for p in history.positions[-30:]]
                for i in range(1, len(points)):
                    alpha = i / len(points)
                    line_color = tuple(int(c * alpha) for c in color)
                    cv2.line(annotated, points[i - 1], points[i], line_color, 2)

        return annotated


if __name__ == "__main__":
    import sys

    # Quick test with a video file
    video_path = sys.argv[1] if len(sys.argv) > 1 else None
    if video_path is None:
        print("Usage: python object_tracker.py <video_path>")
        print("Testing tracker initialization...")
        tracker = ObjectTracker()
        print("Tracker initialized successfully.")
        sys.exit(0)

    tracker = ObjectTracker()
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_count / fps
        objects = tracker.process_frame(frame, timestamp)
        persons = tracker.get_persons(objects)

        print(f"Frame {frame_count}: {len(persons)} persons, "
              f"{len(objects) - len(persons)} items, "
              f"FPS: {tracker.fps:.1f}")

        frame_count += 1
        if frame_count > 100:
            break

    cap.release()
    print(f"\nTotal unique tracks: {len(tracker.track_histories)}")
