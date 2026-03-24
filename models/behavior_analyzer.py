"""
Behavioral Analysis Module (Prong 2 — Feature Extraction)

Extracts temporal behavioral signals from tracked objects to produce
a suspicion score. Analyzes concealment, trajectory, dwell patterns,
and orientation shifts — provides interpretable supporting evidence.
"""

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class BehavioralSignals:
    """Container for individual behavioral signal scores and explanations."""
    concealment_score: float = 0.0
    concealment_reason: str = ""
    trajectory_score: float = 0.0
    trajectory_reason: str = ""
    dwell_score: float = 0.0
    dwell_reason: str = ""
    orientation_score: float = 0.0
    orientation_reason: str = ""
    overall_score: float = 0.0

    def get_explanation(self) -> str:
        """Return human-readable explanation of the behavioral signals."""
        parts = []
        if self.concealment_score > 0.3:
            parts.append(self.concealment_reason or "item concealment detected")
        if self.trajectory_score > 0.3:
            parts.append(self.trajectory_reason or "suspicious trajectory")
        if self.dwell_score > 0.3:
            parts.append(self.dwell_reason or "unusual dwell pattern")
        if self.orientation_score > 0.3:
            parts.append(self.orientation_reason or "frequent orientation shifts")
        return ", ".join(parts) if parts else "no suspicious behaviors detected"


class BehaviorAnalyzer:
    """
    Temporal behavioral feature extractor.

    Analyzes tracked persons and items to compute a suspicion score
    based on concealment, trajectory, dwell patterns, and orientation.
    """

    def __init__(
        self,
        concealment_iou_threshold: float = 0.3,
        concealment_disappear_frames: int = 10,
        rapid_exit_threshold: float = 3.0,
        orientation_window_seconds: float = 3.0,
        orientation_shift_threshold: int = 5,
        checkout_zone: Optional[tuple] = None,
        exit_zone: Optional[tuple] = None,
        weights: Optional[dict] = None,
    ):
        """
        Args:
            concealment_iou_threshold: IoU threshold for person-item overlap.
            concealment_disappear_frames: Frames item must vanish to count as concealed.
            rapid_exit_threshold: Seconds — grab-and-go detection threshold.
            orientation_window_seconds: Time window for orientation analysis.
            orientation_shift_threshold: Number of shifts to flag as suspicious.
            checkout_zone: (x1, y1, x2, y2) of checkout area, or None.
            exit_zone: (x1, y1, x2, y2) of exit area, or None.
            weights: Dict with keys concealment, trajectory, dwell, orientation.
        """
        self.concealment_iou_threshold = concealment_iou_threshold
        self.concealment_disappear_frames = concealment_disappear_frames
        self.rapid_exit_threshold = rapid_exit_threshold
        self.orientation_window_seconds = orientation_window_seconds
        self.orientation_shift_threshold = orientation_shift_threshold
        self.checkout_zone = checkout_zone
        self.exit_zone = exit_zone

        default_weights = {
            "concealment": 0.35,
            "trajectory": 0.30,
            "dwell": 0.20,
            "orientation": 0.15,
        }
        self.weights = weights or default_weights

        # Internal state
        self._concealment_events = {}  # track_id → list of concealment events
        self._last_signals = {}        # track_id → BehavioralSignals

    def analyze(
        self,
        person_histories: dict,
        item_histories: dict,
        frame_width: int = 1920,
        frame_height: int = 1080,
    ) -> dict:
        """
        Analyze all tracked persons and return per-person suspicion scores.

        Args:
            person_histories: Dict of track_id → TrackHistory for persons.
            item_histories: Dict of track_id → TrackHistory for items.
            frame_width: Video frame width (for zone estimation).
            frame_height: Video frame height (for zone estimation).

        Returns:
            Dict mapping person track_id → BehavioralSignals.
        """
        results = {}

        for person_id, person_hist in person_histories.items():
            if len(person_hist.positions) < 3:
                # Need minimum history for analysis
                results[person_id] = BehavioralSignals()
                continue

            signals = BehavioralSignals()

            # 1. Concealment analysis
            signals.concealment_score, signals.concealment_reason = (
                self._analyze_concealment(person_hist, item_histories)
            )

            # 2. Trajectory analysis
            signals.trajectory_score, signals.trajectory_reason = (
                self._analyze_trajectory(person_hist, frame_width, frame_height)
            )

            # 3. Dwell pattern analysis
            signals.dwell_score, signals.dwell_reason = (
                self._analyze_dwell(person_hist)
            )

            # 4. Orientation shift analysis
            signals.orientation_score, signals.orientation_reason = (
                self._analyze_orientation(person_hist)
            )

            # Weighted combination
            signals.overall_score = (
                self.weights["concealment"] * signals.concealment_score
                + self.weights["trajectory"] * signals.trajectory_score
                + self.weights["dwell"] * signals.dwell_score
                + self.weights["orientation"] * signals.orientation_score
            )
            signals.overall_score = min(1.0, max(0.0, signals.overall_score))

            results[person_id] = signals
            self._last_signals[person_id] = signals

        return results

    def analyze_single(
        self,
        person_history,
        item_histories: dict,
        frame_width: int = 1920,
        frame_height: int = 1080,
    ) -> float:
        """
        Analyze a single person and return overall suspicion score.

        Returns:
            Float suspicion score (0-1).
        """
        result = self.analyze(
            {person_history.track_id: person_history},
            item_histories,
            frame_width,
            frame_height,
        )
        if person_history.track_id in result:
            return result[person_history.track_id].overall_score
        return 0.0

    def get_explanation(self, person_id: int) -> str:
        """Get human-readable explanation for a person's behavioral signals."""
        if person_id in self._last_signals:
            return self._last_signals[person_id].get_explanation()
        return "no behavioral data available"

    # ---- Private Analysis Methods ----

    def _analyze_concealment(
        self,
        person_hist,
        item_histories: dict,
    ) -> tuple[float, str]:
        """
        Detect item concealment: item bbox overlaps with person,
        then item disappears (not detected for several frames).

        Returns:
            (score, reason) tuple.
        """
        if not item_histories:
            return 0.0, ""

        concealment_events = 0
        person_bboxes = person_hist.bboxes
        person_frames = person_hist.frame_indices

        for item_id, item_hist in item_histories.items():
            item_frames = set(item_hist.frame_indices)

            # Check for overlap followed by disappearance
            for i, p_frame in enumerate(person_frames):
                if p_frame not in item_frames:
                    continue

                # Find the corresponding item bbox for this frame
                item_frame_idx = item_hist.frame_indices.index(p_frame)
                iou = self._compute_iou(
                    person_bboxes[i],
                    item_hist.bboxes[item_frame_idx],
                )

                if iou >= self.concealment_iou_threshold:
                    # Check if item disappears after this overlap
                    subsequent_frames = [
                        f for f in person_frames[i + 1 :]
                        if f > p_frame
                    ][:self.concealment_disappear_frames]

                    if len(subsequent_frames) >= self.concealment_disappear_frames // 2:
                        item_visible_after = sum(
                            1 for f in subsequent_frames if f in item_frames
                        )
                        if item_visible_after <= len(subsequent_frames) * 0.3:
                            concealment_events += 1
                            break  # One event per item is enough

        if concealment_events == 0:
            return 0.0, ""

        score = min(1.0, concealment_events * 0.5)
        reason = f"{concealment_events} item concealment event(s) detected"
        return score, reason

    def _analyze_trajectory(
        self,
        person_hist,
        frame_width: int,
        frame_height: int,
    ) -> tuple[float, str]:
        """
        Analyze if person moves toward exit without passing through checkout.

        If zones are defined, checks whether the trajectory goes through
        checkout or directly to exit. If zones are not defined, uses
        heuristic based on movement toward frame edges.

        Returns:
            (score, reason) tuple.
        """
        positions = person_hist.positions
        if len(positions) < 5:
            return 0.0, ""

        # Use the last 30% of positions for direction analysis
        recent_start = max(0, len(positions) - int(len(positions) * 0.3))
        recent_positions = positions[recent_start:]

        if len(recent_positions) < 2:
            return 0.0, ""

        # Movement direction (last segment)
        start_pos = np.array(recent_positions[0])
        end_pos = np.array(recent_positions[-1])
        movement = end_pos - start_pos

        if self.checkout_zone and self.exit_zone:
            # Check if trajectory passes through checkout zone
            checkout_center = np.array([
                (self.checkout_zone[0] + self.checkout_zone[2]) / 2,
                (self.checkout_zone[1] + self.checkout_zone[3]) / 2,
            ])
            exit_center = np.array([
                (self.exit_zone[0] + self.exit_zone[2]) / 2,
                (self.exit_zone[1] + self.exit_zone[3]) / 2,
            ])

            # Distance to exit vs checkout
            dist_to_exit = np.linalg.norm(end_pos - exit_center)
            dist_to_checkout = np.linalg.norm(end_pos - checkout_center)

            # Check if person ever passed near checkout
            min_dist_to_checkout = min(
                np.linalg.norm(np.array(p) - checkout_center)
                for p in positions
            )
            checkout_proximity = frame_width * 0.15  # 15% of frame width

            if dist_to_exit < dist_to_checkout and min_dist_to_checkout > checkout_proximity:
                score = min(1.0, 0.7 + (dist_to_checkout - dist_to_exit) / frame_width)
                return score, "exit trajectory without checkout"

            return 0.0, ""

        else:
            # Heuristic: moving toward edges rapidly
            speed = np.linalg.norm(movement) / max(1, len(recent_positions))
            toward_edge = (
                end_pos[0] < frame_width * 0.1
                or end_pos[0] > frame_width * 0.9
                or end_pos[1] > frame_height * 0.9
            )

            if toward_edge and speed > frame_width * 0.01:
                return 0.4, "rapid movement toward exit area"

            return 0.0, ""

    def _analyze_dwell(self, person_hist) -> tuple[float, str]:
        """
        Analyze dwell patterns: quick grab-and-go vs normal browsing.

        A very short interaction followed by rapid movement is suspicious.

        Returns:
            (score, reason) tuple.
        """
        timestamps = person_hist.timestamps
        if len(timestamps) < 5:
            return 0.0, ""

        total_duration = timestamps[-1] - timestamps[0]

        # Look for periods of low movement (item interaction zones)
        positions = np.array(person_hist.positions)
        movements = np.linalg.norm(np.diff(positions, axis=0), axis=1)

        # Find "still" periods (potential item interaction)
        mean_movement = movements.mean()
        still_mask = movements < mean_movement * 0.3
        still_periods = self._find_contiguous_regions(still_mask)

        if not still_periods:
            return 0.0, ""

        # Check for short interaction followed by rapid movement
        for start, end in still_periods:
            interaction_duration = timestamps[min(end + 1, len(timestamps) - 1)] - timestamps[start]

            # After the still period, check for rapid movement
            post_interaction = movements[min(end + 1, len(movements) - 1) :]
            if len(post_interaction) > 0:
                post_speed = post_interaction.mean()

                if (
                    interaction_duration < self.rapid_exit_threshold
                    and post_speed > mean_movement * 1.5
                ):
                    return 0.6, "rapid post-pickup movement"

        return 0.0, ""

    def _analyze_orientation(self, person_hist) -> tuple[float, str]:
        """
        Detect frequent orientation changes (looking around nervously).

        Approximated by changes in bbox aspect ratio and position jitter.

        Returns:
            (score, reason) tuple.
        """
        bboxes = person_hist.bboxes
        timestamps = person_hist.timestamps

        if len(bboxes) < 10:
            return 0.0, ""

        # Use a sliding window around potential interaction times
        window_frames = int(
            self.orientation_window_seconds
            * len(bboxes)
            / max(1, timestamps[-1] - timestamps[0])
        )
        window_frames = max(5, min(window_frames, len(bboxes)))

        # Compute aspect ratio changes
        aspect_ratios = []
        for bbox in bboxes:
            x1, y1, x2, y2 = bbox
            w = x2 - x1
            h = y2 - y1
            aspect_ratios.append(w / max(h, 1))

        aspect_ratios = np.array(aspect_ratios)
        ar_changes = np.abs(np.diff(aspect_ratios))

        # Also compute center-of-bbox jitter (lateral movement)
        centers = np.array([(b[0] + b[2]) / 2 for b in bboxes])
        lateral_jitter = np.abs(np.diff(centers))

        # Count significant orientation shifts in rolling windows
        max_shifts = 0
        for i in range(len(ar_changes) - window_frames + 1):
            window_ar = ar_changes[i : i + window_frames]
            window_jitter = lateral_jitter[i : i + window_frames]

            # A shift = significant AR change + lateral movement
            shifts = np.sum(
                (window_ar > np.mean(ar_changes) + np.std(ar_changes))
                & (window_jitter > np.mean(lateral_jitter))
            )
            max_shifts = max(max_shifts, shifts)

        if max_shifts >= self.orientation_shift_threshold:
            score = min(1.0, max_shifts / (self.orientation_shift_threshold * 2))
            return score, f"frequent orientation shifts ({max_shifts} in window)"

        return 0.0, ""

    # ---- Utility Methods ----

    @staticmethod
    def _compute_iou(bbox1: tuple, bbox2: tuple) -> float:
        """Compute IoU between two bounding boxes."""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        if intersection == 0:
            return 0.0

        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    @staticmethod
    def _find_contiguous_regions(mask: np.ndarray) -> list[tuple[int, int]]:
        """Find contiguous True regions in a boolean mask."""
        regions = []
        start = None
        for i, val in enumerate(mask):
            if val and start is None:
                start = i
            elif not val and start is not None:
                regions.append((start, i - 1))
                start = None
        if start is not None:
            regions.append((start, len(mask) - 1))
        return regions

    def reset(self):
        """Reset internal analysis state."""
        self._concealment_events.clear()
        self._last_signals.clear()


if __name__ == "__main__":
    # Quick test with synthetic data
    analyzer = BehaviorAnalyzer()

    # Create mock track histories
    from models.object_tracker import TrackHistory, TrackedObject

    # Normal person history — steady browsing
    normal_person = TrackHistory(track_id=1, class_name="person")
    for i in range(50):
        normal_person.positions.append((100 + i * 2, 300 + i))
        normal_person.bboxes.append((80 + i * 2, 200 + i, 180 + i * 2, 500 + i))
        normal_person.timestamps.append(i * 0.033)
        normal_person.frame_indices.append(i)

    signals = analyzer.analyze(
        {1: normal_person}, {}, frame_width=1920, frame_height=1080
    )
    print(f"Normal person score: {signals[1].overall_score:.3f}")
    print(f"Explanation: {signals[1].get_explanation()}")
