"""
Realtime Inference Module

Webcam / RTSP stream processing with live visualization.
Uses the InferencePipeline in single-frame mode for continuous
detection with buffered VideoMAE clip inference.
"""

import os
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference.pipeline import InferencePipeline


class RealtimeDetector:
    """
    Real-time shoplifting detection from webcam or RTSP stream.

    Provides a live OpenCV window with annotated bounding boxes,
    FPS counter, and detection status overlay.
    """

    def __init__(
        self,
        video_model_path: Optional[str] = None,
        yolo_model: str = "yolov8n.pt",
        config: Optional[dict] = None,
        sensitivity: int = 25,
        device: Optional[str] = None,
    ):
        self.pipeline = InferencePipeline(
            video_model_path=video_model_path,
            yolo_model=yolo_model,
            config=config,
            sensitivity=sensitivity,
            device=device,
        )
        self.sensitivity = sensitivity
        self.running = False

    def run(
        self,
        source: int | str = 0,
        window_name: str = "Shoplifting Detection — Realtime",
        display: bool = True,
        record_path: Optional[str] = None,
        max_duration_seconds: Optional[float] = None,
    ):
        """
        Start real-time detection.

        Args:
            source: 0 for webcam, or RTSP/video URL string.
            window_name: OpenCV window title.
            display: Whether to show the annotated video window.
            record_path: Optional path to save the annotated output.
            max_duration_seconds: Optional max run duration.
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise IOError(f"Cannot open video source: {source}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = None
        if record_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(record_path, fourcc, fps, (frame_width, frame_height))

        self.running = True
        frame_idx = 0
        start_time = time.time()
        fps_counter = []

        print(f"\n{'='*50}")
        print(f"Realtime Detection Started")
        print(f"{'='*50}")
        print(f"Source: {'Webcam' if isinstance(source, int) else source}")
        print(f"Sensitivity: {self.sensitivity}/100")
        print(f"Press 'q' to quit, '+'/'-' to adjust sensitivity")
        print()

        try:
            while self.running and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    if isinstance(source, int):
                        continue  # Webcam may drop frames
                    break

                timestamp = frame_idx / fps
                t0 = time.time()

                # Process frame
                tracked, statuses, annotated = self.pipeline.process_frame_single(
                    frame, timestamp
                )

                frame_time = time.time() - t0
                fps_counter.append(1.0 / frame_time if frame_time > 0 else 0)
                if len(fps_counter) > 30:
                    fps_counter.pop(0)

                current_fps = np.mean(fps_counter)

                # Draw HUD overlay
                annotated = self._draw_hud(
                    annotated, current_fps, len(tracked),
                    statuses, self.sensitivity
                )

                if display:
                    cv2.imshow(window_name, annotated)

                if writer:
                    writer.write(annotated)

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("+") or key == ord("="):
                    self.sensitivity = min(100, self.sensitivity + 5)
                    self.pipeline.sensitivity = self.sensitivity
                    print(f"Sensitivity: {self.sensitivity}")
                elif key == ord("-"):
                    self.sensitivity = max(0, self.sensitivity - 5)
                    self.pipeline.sensitivity = self.sensitivity
                    print(f"Sensitivity: {self.sensitivity}")

                # Check max duration
                if max_duration_seconds and (time.time() - start_time) > max_duration_seconds:
                    break

                frame_idx += 1

        except KeyboardInterrupt:
            print("\nStopped by user.")
        finally:
            self.running = False
            cap.release()
            if writer:
                writer.release()
            if display:
                cv2.destroyAllWindows()

        elapsed = time.time() - start_time
        print(f"\nProcessed {frame_idx} frames in {elapsed:.1f}s "
              f"(avg {frame_idx / elapsed:.1f} FPS)")

    @staticmethod
    def _draw_hud(
        frame: np.ndarray,
        fps: float,
        num_tracked: int,
        statuses: dict,
        sensitivity: int,
    ) -> np.ndarray:
        """Draw heads-up display with metrics on the frame."""
        h, w = frame.shape[:2]

        # Background panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (320, 140), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        # Text
        font = cv2.FONT_HERSHEY_SIMPLEX
        color = (255, 255, 255)
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 35), font, 0.6, color, 1)
        cv2.putText(frame, f"Tracked: {num_tracked}", (20, 60), font, 0.6, color, 1)
        cv2.putText(frame, f"Sensitivity: {sensitivity}/100", (20, 85), font, 0.6, color, 1)

        # Count statuses
        shoplifting_count = sum(1 for s in statuses.values() if s == "shoplifting")
        suspicious_count = sum(1 for s in statuses.values() if s == "suspicious")

        if shoplifting_count > 0:
            cv2.putText(frame, f"⚠ SHOPLIFTING: {shoplifting_count}",
                        (20, 115), font, 0.6, (0, 0, 255), 2)
        elif suspicious_count > 0:
            cv2.putText(frame, f"⚡ Suspicious: {suspicious_count}",
                        (20, 115), font, 0.6, (0, 255, 255), 1)
        else:
            cv2.putText(frame, "✅ All Clear",
                        (20, 115), font, 0.6, (0, 255, 0), 1)

        # Controls hint
        cv2.putText(frame, "q: quit | +/-: sensitivity",
                    (w - 300, h - 15), font, 0.4, (180, 180, 180), 1)

        return frame


if __name__ == "__main__":
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Real-time shoplifting detection")
    parser.add_argument("--source", type=str, default="0",
                        help="Video source: 0 for webcam, or RTSP URL")
    parser.add_argument("--model", type=str, default=None, help="VideoMAE checkpoint")
    parser.add_argument("--config", type=str, default=None, help="Config YAML")
    parser.add_argument("--sensitivity", type=int, default=25, help="Sensitivity (0-100)")
    parser.add_argument("--record", type=str, default=None, help="Output recording path")
    parser.add_argument("--no-display", action="store_true", help="Run without display")
    args = parser.parse_args()

    config = {}
    config_path = args.config or str(PROJECT_ROOT / "config" / "config.yaml")
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = yaml.safe_load(f)

    source = int(args.source) if args.source.isdigit() else args.source

    detector = RealtimeDetector(
        video_model_path=args.model,
        config=config,
        sensitivity=args.sensitivity,
    )
    detector.run(
        source=source,
        display=not args.no_display,
        record_path=args.record,
    )
