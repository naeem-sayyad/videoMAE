"""
Full Inference Pipeline

End-to-end: video file → Prong 1 (VideoMAE) + Prong 2 (YOLO + Behavior) → Fusion → Results

Key design:
- YOLO runs every frame for continuous tracking
- VideoMAE runs periodically on buffered 16-frame clips
- Both prongs can run in parallel via threading
- Events are timestamped and include explanations
"""

import os
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"

import sys
import time
import threading
from pathlib import Path
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.video_classifier import VideoMAEClassifier
from models.object_tracker import ObjectTracker, TrackedObject
from models.behavior_analyzer import BehaviorAnalyzer, BehavioralSignals
from models.fusion import FusionDecider, FusionResult
from data.preprocessing import frames_to_tensor, video_to_clip
from config.hardware import detect_hardware, get_torch_device


@dataclass
class DetectionEvent:
    """A single detection event with full details."""
    timestamp: float
    frame_idx: int
    person_id: int
    label: str
    final_score: float
    video_score: float
    behavior_score: float
    explanation: str
    bbox: Optional[tuple] = None

    def __str__(self):
        time_str = f"{int(self.timestamp // 60):02d}:{self.timestamp % 60:05.2f}"
        return (f"{self.label} @ {time_str} | "
                f"Video: {self.video_score:.2f} | "
                f"Behavior: {self.behavior_score:.2f} | "
                f"{self.explanation}")


@dataclass
class PipelineResult:
    """Complete results from processing a video."""
    events: list = field(default_factory=list)
    total_frames: int = 0
    total_persons: int = 0
    avg_fps: float = 0.0
    video_model_latency_ms: float = 0.0
    tracker_latency_ms: float = 0.0
    annotated_frames: Optional[list] = None  # Only if save_frames=True


class InferencePipeline:
    """
    Full shoplifting detection inference pipeline.

    Combines VideoMAE (Prong 1) and YOLO+BotSORT+BehaviorAnalysis (Prong 2)
    with weighted fusion for final decisions.
    """

    def __init__(
        self,
        video_model_path: Optional[str] = None,
        yolo_model: str = "yolov8n.pt",
        config: Optional[dict] = None,
        sensitivity: int = 25,
        device: Optional[str] = None,
    ):
        """
        Args:
            video_model_path: Path to fine-tuned VideoMAE checkpoint.
                              If None, uses pretrained model directly.
            yolo_model: YOLO model name or path.
            config: Config dictionary (from config.yaml).
            sensitivity: Sensitivity slider (0-100).
            device: Device override.
        """
        self.config = config or {}
        self.sensitivity = sensitivity

        # Hardware
        hw = detect_hardware(device or "auto")
        self.device = get_torch_device(hw)
        print(f"Pipeline device: {self.device}")

        # Prong 1: VideoMAE
        model_cfg = self.config.get("video_model", {})
        self.video_model = VideoMAEClassifier(
            model_name=model_cfg.get("model_name", "MCG-NJU/videomae-base-finetuned-kinetics"),
            num_classes=model_cfg.get("num_classes", 2),
            dropout=model_cfg.get("dropout", 0.3),
        )
        
        # Load weights
        final_video_model_path = video_model_path or model_cfg.get("weights_path")
        if final_video_model_path and os.path.exists(final_video_model_path):
            self.video_model.load_finetuned(final_video_model_path)
            print(f"Loaded VideoMAE weights from {final_video_model_path}")
        else:
            print(f"Using standard VideoMAE pretrained model (no fine-tuned weights loaded)")
            
        self.video_model.to(self.device)
        self.video_model.eval()

        # Prong 2: YOLO Tracker
        yolo_cfg = self.config.get("yolo", {})
        self.tracker = ObjectTracker(
            model_path=yolo_cfg.get("model", yolo_model),
            confidence_threshold=yolo_cfg.get("confidence_threshold", 0.4),
            iou_threshold=yolo_cfg.get("iou_threshold", 0.5),
            input_size=yolo_cfg.get("input_size", 640),
        )

        # Prong 2: Behavior Analyzer
        beh_cfg = self.config.get("behavior", {})
        conc_cfg = beh_cfg.get("concealment", {})
        self.behavior_analyzer = BehaviorAnalyzer(
            concealment_iou_threshold=conc_cfg.get("iou_threshold", 0.3),
            concealment_disappear_frames=conc_cfg.get("disappear_frames", 10),
            rapid_exit_threshold=beh_cfg.get("dwell", {}).get("rapid_exit_threshold", 3.0),
            orientation_window_seconds=beh_cfg.get("orientation", {}).get("window_seconds", 3.0),
            orientation_shift_threshold=beh_cfg.get("orientation", {}).get("shift_threshold", 5),
            checkout_zone=beh_cfg.get("trajectory", {}).get("checkout_zone"),
            exit_zone=beh_cfg.get("trajectory", {}).get("exit_zone"),
        )

        # Fusion
        self.fusion = FusionDecider.from_config(self.config)

        # State for VideoMAE
        self.num_frames = self.config.get("preprocessing", {}).get("num_frames", 16)
        self._last_video_score = 0.0
        
        # State for single frame mode (realtime)
        self._frame_buffer = []  # List instead of deque to enforce run-once
        self._single_frame_counter = 0
        self._video_model_run_once = False

    def process_video(
        self,
        video_path: str,
        save_annotated: bool = False,
        output_path: Optional[str] = None,
        max_frames: Optional[int] = None,
        progress_callback=None,
    ) -> PipelineResult:
        """
        Process an entire video file through the pipeline.

        Args:
            video_path: Path to the video file.
            save_annotated: Whether to save annotated output video.
            output_path: Path for the annotated output video.
            max_frames: Optional limit on frames to process.
            progress_callback: Optional callback(frame_idx, total_frames).

        Returns:
            PipelineResult with events, metrics, and optional annotated frames.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if max_frames:
            total_frames = min(total_frames, max_frames)

        # Video writer for annotated output
        writer = None
        if save_annotated and output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

        result = PipelineResult()
        result.total_frames = total_frames

        # ---- Prong 1: VideoMAE (Run ONCE before the frame loop) ----
        # Sample uniformly across the entire video to match training conditions
        t0 = time.time()
        clip_tensor = video_to_clip(
            video_path,
            num_frames=self.num_frames,
            size=224,
            normalize=True
        )
        self._last_video_score = self.video_model.predict(clip_tensor)
        video_latency = (time.time() - t0) * 1000
        print(f"VideoMAE score: {self._last_video_score:.4f} (latency: {video_latency:.1f}ms)")

        # Processing state for tracking
        person_statuses = {}
        start_time = time.time()
        tracker_latencies = []

        self.tracker.reset()
        self.behavior_analyzer.reset()

        frame_idx = 0
        while cap.isOpened() and (max_frames is None or frame_idx < max_frames):
            ret, frame = cap.read()
            if not ret:
                break

            timestamp = frame_idx / fps

            # ---- Prong 2: YOLO Tracking (every frame) ----
            t0 = time.time()
            tracked_objects = self.tracker.process_frame(frame, timestamp)
            tracker_latencies.append((time.time() - t0) * 1000)

            persons = self.tracker.get_persons(tracked_objects)

            # ---- Prong 2: Behavioral Analysis ----
            person_histories = self.tracker.get_person_histories()
            item_histories = self.tracker.get_item_histories()

            behavior_results = self.behavior_analyzer.analyze(
                person_histories, item_histories, frame_width, frame_height
            )

            # ---- Fusion per person ----
            for person in persons:
                person_behavior = behavior_results.get(
                    person.track_id, BehavioralSignals()
                )
                behavior_explanation = person_behavior.get_explanation()

                fusion_result = self.fusion.decide_detailed(
                    video_score=self._last_video_score,
                    behavior_score=person_behavior.overall_score,
                    sensitivity=self.sensitivity,
                    behavior_explanation=behavior_explanation,
                )

                person_statuses[person.track_id] = fusion_result.label.lower()

                # Record events for non-normal classifications
                if fusion_result.label != "NORMAL":
                    event = DetectionEvent(
                        timestamp=timestamp,
                        frame_idx=frame_idx,
                        person_id=person.track_id,
                        label=fusion_result.label,
                        final_score=fusion_result.final_score,
                        video_score=fusion_result.video_score,
                        behavior_score=fusion_result.behavior_score,
                        explanation=fusion_result.explanation,
                        bbox=person.bbox,
                    )
                    result.events.append(event)

            # ---- Annotate Frame ----
            if save_annotated or progress_callback:
                annotated = self.tracker.draw_annotations(
                    frame, tracked_objects,
                    statuses=person_statuses,
                    show_trajectory=True,
                )
                if writer:
                    writer.write(annotated)

            # Progress callback
            if progress_callback and frame_idx % 30 == 0:
                progress_callback(frame_idx, total_frames)

            frame_idx += 1

        cap.release()
        if writer:
            writer.release()

        # Compute summary metrics
        elapsed = time.time() - start_time
        result.avg_fps = frame_idx / elapsed if elapsed > 0 else 0
        result.total_persons = len(self.tracker.get_person_histories())
        result.video_model_latency_ms = video_latency
        result.tracker_latency_ms = (
            np.mean(tracker_latencies) if tracker_latencies else 0
        )

        # Deduplicate events (keep most severe per person per time window)
        result.events = self._deduplicate_events(result.events)

        return result

    def process_frame_single(
        self,
        frame: np.ndarray,
        timestamp: float = 0.0,
    ) -> tuple[list[TrackedObject], dict, np.ndarray]:
        """
        Process a single frame (for realtime use).

        Returns:
            (tracked_objects, person_statuses, annotated_frame)
        """
        tracked_objects = self.tracker.process_frame(frame, timestamp)

        # Accumulate frames and run VideoMAE only once to simulate the global video context
        if not self._video_model_run_once:
            # Sample every 5th frame to get a wider spread in realtime
            if self._single_frame_counter % 5 == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self._frame_buffer.append(frame_rgb)
            self._single_frame_counter += 1

            # Run VideoMAE if enough frames buffered
            if len(self._frame_buffer) >= self.num_frames:
                clip_tensor = frames_to_tensor(self._frame_buffer, size=224, normalize=True)
                self._last_video_score = self.video_model.predict(clip_tensor)
                self._video_model_run_once = True
                print(f"VideoMAE score (realtime): {self._last_video_score:.4f}")

        # Behavior analysis
        person_histories = self.tracker.get_person_histories()
        item_histories = self.tracker.get_item_histories()
        frame_h, frame_w = frame.shape[:2]
        behavior_results = self.behavior_analyzer.analyze(
            person_histories, item_histories, frame_w, frame_h
        )

        # Fusion
        person_statuses = {}
        persons = self.tracker.get_persons(tracked_objects)
        for person in persons:
            person_behavior = behavior_results.get(person.track_id, BehavioralSignals())
            fusion_result = self.fusion.decide_detailed(
                self._last_video_score,
                person_behavior.overall_score,
                self.sensitivity,
                person_behavior.get_explanation(),
            )
            person_statuses[person.track_id] = fusion_result.label.lower()

        annotated = self.tracker.draw_annotations(
            frame, tracked_objects, person_statuses, show_trajectory=True
        )

        return tracked_objects, person_statuses, annotated

    @staticmethod
    def _deduplicate_events(
        events: list,
        time_window: float = 3.0,
    ) -> list:
        """Remove duplicate events for the same person within a time window."""
        if not events:
            return events

        severity = {"NORMAL": 0, "SUSPICIOUS": 1, "SHOPLIFTING": 2}
        deduped = []

        events_by_person = {}
        for event in events:
            if event.person_id not in events_by_person:
                events_by_person[event.person_id] = []
            events_by_person[event.person_id].append(event)

        for person_id, person_events in events_by_person.items():
            person_events.sort(key=lambda e: e.timestamp)

            current_window_start = person_events[0].timestamp
            current_best = person_events[0]

            for event in person_events[1:]:
                if event.timestamp - current_window_start <= time_window:
                    if severity.get(event.label, 0) > severity.get(current_best.label, 0):
                        current_best = event
                else:
                    deduped.append(current_best)
                    current_window_start = event.timestamp
                    current_best = event

            deduped.append(current_best)

        deduped.sort(key=lambda e: e.timestamp)
        return deduped


if __name__ == "__main__":
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Run inference pipeline")
    parser.add_argument("--video", type=str, required=True, help="Video file path")
    parser.add_argument("--model", type=str, default=None, help="VideoMAE checkpoint")
    parser.add_argument("--config", type=str, default=None, help="Config YAML")
    parser.add_argument("--sensitivity", type=int, default=25, help="Sensitivity (0-100)")
    parser.add_argument("--output", type=str, default=None, help="Annotated output path")
    args = parser.parse_args()

    config = {}
    config_path = args.config or str(PROJECT_ROOT / "config" / "config.yaml")
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = yaml.safe_load(f)

    pipeline = InferencePipeline(
        video_model_path=args.model,
        config=config,
        sensitivity=args.sensitivity,
    )

    result = pipeline.process_video(
        args.video,
        save_annotated=args.output is not None,
        output_path=args.output,
    )

    print(f"\n{'='*60}")
    print("Pipeline Results")
    print(f"{'='*60}")
    print(f"Total frames: {result.total_frames}")
    print(f"Total persons: {result.total_persons}")
    print(f"Average FPS: {result.avg_fps:.1f}")
    print(f"VideoMAE latency: {result.video_model_latency_ms:.1f} ms")
    print(f"Tracker latency: {result.tracker_latency_ms:.1f} ms")
    print(f"\nEvents ({len(result.events)}):")
    for event in result.events:
        print(f"  {event}")
