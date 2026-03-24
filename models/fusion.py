"""
Fusion Module — Final Decision Logic

Combines VideoMAE (Prong 1) and Behavioral Analysis (Prong 2)
predictions using weighted fusion with conservative thresholds
and a safety-net requiring both prongs to agree.

Philosophy: "Innocent until proven guilty."
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class FusionResult:
    """Result of the fusion decision."""
    label: str                  # "NORMAL", "SUSPICIOUS", "SHOPLIFTING"
    final_score: float          # Combined score (0-1)
    video_score: float          # Prong 1 score
    behavior_score: float       # Prong 2 score
    explanation: str            # Human-readable explanation
    confidence: float           # Decision confidence


class FusionDecider:
    """
    Combines both prong scores into a final decision.

    Key safety rule: BOTH prongs must show elevated scores for a
    "SHOPLIFTING" label. If only one prong fires, the result is
    capped at "SUSPICIOUS" regardless of how high that single score is.

    Threshold scaling: The balanced baseline comes from config (self.high_threshold,
    self.medium_threshold). Sensitivity slider adjusts offsets around that baseline.
    """

    def __init__(
        self,
        video_weight: float = 0.7,
        behavior_weight: float = 0.3,
        high_threshold: float = 0.75,
        medium_threshold: float = 0.50,
        video_minimum_for_shoplifting: float = 0.40,
        behavior_minimum_for_shoplifting: float = 0.3,
    ):
        """
        Args:
            video_weight: Weight for VideoMAE score in fusion.
            behavior_weight: Weight for behavior score in fusion.
            high_threshold: Score above this → SHOPLIFTING (before safety net).
            medium_threshold: Score above this → SUSPICIOUS.
            video_minimum_for_shoplifting: Video model must exceed this for SHOPLIFTING.
            behavior_minimum_for_shoplifting: Behavior must exceed this for SHOPLIFTING.
        """
        self.video_weight = video_weight
        self.behavior_weight = behavior_weight
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold
        self.video_min = video_minimum_for_shoplifting
        self.behavior_min = behavior_minimum_for_shoplifting

    def decide(
        self,
        video_score: float,
        behavior_score: float,
        sensitivity: int = 25,
        behavior_explanation: str = "",
    ) -> tuple[str, float, str]:
        """
        Make a fusion decision.

        Args:
            video_score: VideoMAE output (0=normal, 1=shoplifting).
            behavior_score: Behavioral analysis output (0=normal, 1=suspicious).
            sensitivity: UI slider value (0=very conservative, 100=very aggressive).
            behavior_explanation: Explanation string from behavior analyzer.

        Returns:
            (label, final_score, explanation) tuple.
        """
        result = self.decide_detailed(
            video_score, behavior_score, sensitivity, behavior_explanation
        )
        return result.label, result.final_score, result.explanation

    def decide_detailed(
        self,
        video_score: float,
        behavior_score: float,
        sensitivity: int = 25,
        behavior_explanation: str = "",
    ) -> FusionResult:
        """
        Make a detailed fusion decision.

        Args:
            video_score: VideoMAE output (0=normal, 1=shoplifting).
            behavior_score: Behavioral analysis output (0=normal, 1=suspicious).
            sensitivity: UI slider value (0-100).
            behavior_explanation: Explanation from behavior analyzer.

        Returns:
            FusionResult with label, scores, and explanation.
        """
        # Get thresholds based on sensitivity
        high_t, med_t = self._get_thresholds(sensitivity)

        # Weighted fusion
        final_score = (
            self.video_weight * video_score
            + self.behavior_weight * behavior_score
        )

        # --- Safety Net Logic ---
        # Rule: Both prongs must agree for SHOPLIFTING
        video_elevated = video_score >= self.video_min
        behavior_elevated = behavior_score >= self.behavior_min
        both_agree = video_elevated and behavior_elevated

        # Determine label
        if final_score >= high_t and both_agree:
            label = "SHOPLIFTING"
        elif final_score >= med_t or (final_score >= high_t and not both_agree):
            label = "SUSPICIOUS"
        else:
            label = "NORMAL"

        # Safety upgrade: if the video model alone flags the clip, escalate to
        # SUSPICIOUS even if the fusion score is below the medium threshold.
        # This prevents a zero behavior score from drowning out a clear model signal.
        if label == "NORMAL" and video_score >= self.video_min:
            label = "SUSPICIOUS"

        print(f"FUSION DEBUG: video={video_score:.4f} behavior={behavior_score:.4f} "
              f"final={final_score:.4f} label={label}")

        # Calculate decision confidence
        if label == "SHOPLIFTING":
            confidence = min(1.0, (final_score - high_t) / (1.0 - high_t) + 0.5)
        elif label == "SUSPICIOUS":
            confidence = min(1.0, (final_score - med_t) / (high_t - med_t) * 0.5 + 0.3)
        else:
            confidence = min(1.0, 1.0 - final_score / med_t)

        # Build explanation
        explanation = self._build_explanation(
            label, final_score, video_score, behavior_score,
            both_agree, behavior_explanation,
        )

        return FusionResult(
            label=label,
            final_score=final_score,
            video_score=video_score,
            behavior_score=behavior_score,
            explanation=explanation,
            confidence=confidence,
        )

    def _get_thresholds(self, sensitivity: int) -> tuple[float, float]:
        """Map sensitivity slider (0-100) to (high_threshold, medium_threshold).

        The config-derived self.high_threshold / self.medium_threshold serve as the
        balanced (sensitivity=40-60) baseline.  Offsets are added/subtracted for
        more conservative or more aggressive settings.
        """
        sensitivity = max(0, min(100, sensitivity))
        bh = self.high_threshold    # balanced base (from config, e.g. 0.65)
        bm = self.medium_threshold  # balanced base (from config, e.g. 0.40)

        if sensitivity <= 20:    # very conservative
            return min(1.0, bh + 0.25), min(1.0, bm + 0.30)
        elif sensitivity <= 40:  # conservative
            return min(1.0, bh + 0.15), min(1.0, bm + 0.20)
        elif sensitivity <= 60:  # balanced — use config values directly
            return bh, bm
        elif sensitivity <= 80:  # aggressive
            return max(0.05, bh - 0.15), max(0.05, bm - 0.10)
        else:                    # very aggressive
            return max(0.05, bh - 0.25), max(0.05, bm - 0.20)

    def _build_explanation(
        self,
        label: str,
        final_score: float,
        video_score: float,
        behavior_score: float,
        both_agree: bool,
        behavior_explanation: str,
    ) -> str:
        """Build a human-readable explanation for the decision."""
        parts = [
            f"Video: {video_score:.2f}",
            f"Behavior: {behavior_score:.2f}",
            f"Combined: {final_score:.2f}",
        ]

        if label == "SHOPLIFTING":
            parts.insert(0, "⚠️ SHOPLIFTING DETECTED")
            if behavior_explanation:
                parts.append(f"Reasons: {behavior_explanation}")
        elif label == "SUSPICIOUS":
            parts.insert(0, "⚡ SUSPICIOUS ACTIVITY")
            if not both_agree:
                if video_score >= self.video_min:
                    parts.append("Note: video model flagged but behavior analysis did not corroborate")
                else:
                    parts.append("Note: behavioral signals detected but video model score is low")
            if behavior_explanation:
                parts.append(f"Signals: {behavior_explanation}")
        else:
            parts.insert(0, "✅ NORMAL")

        return " | ".join(parts)

    @classmethod
    def from_config(cls, config: dict) -> "FusionDecider":
        """Create a FusionDecider from a config dictionary."""
        fusion_cfg = config.get("fusion", {})
        thresholds = fusion_cfg.get("thresholds", {})

        return cls(
            video_weight=fusion_cfg.get("video_weight", 0.7),
            behavior_weight=fusion_cfg.get("behavior_weight", 0.3),
            high_threshold=thresholds.get("high", 0.75),
            medium_threshold=thresholds.get("medium", 0.50),
            video_minimum_for_shoplifting=fusion_cfg.get(
                "video_minimum_for_shoplifting", 0.40
            ),
            behavior_minimum_for_shoplifting=fusion_cfg.get(
                "behavior_minimum_for_shoplifting", 0.3
            ),
        )


if __name__ == "__main__":
    # Test fusion logic
    decider = FusionDecider()

    test_cases = [
        # (video_score, behavior_score, expected_label)
        (0.9, 0.8, "SHOPLIFTING"),  # Both high → SHOPLIFTING
        (0.85, 0.1, "SUSPICIOUS"),  # Video high, behavior low → safety net → SUSPICIOUS
        (0.1, 0.9, "SUSPICIOUS"),   # Video low, behavior high → SUSPICIOUS
        (0.1, 0.1, "NORMAL"),       # Both low → NORMAL
        (0.5, 0.5, "SUSPICIOUS"),   # Both medium → SUSPICIOUS
        (0.3, 0.3, "NORMAL"),       # Both slightly elevated → still NORMAL
    ]

    print("=" * 70)
    print("Fusion Logic Tests (sensitivity=50, balanced)")
    print("=" * 70)

    all_passed = True
    for video, behavior, expected in test_cases:
        label, score, explanation = decider.decide(video, behavior, sensitivity=50)
        status = "✅" if label == expected else "❌"
        if label != expected:
            all_passed = False
        print(f"{status} Video={video:.1f} Behavior={behavior:.1f} "
              f"→ {label} (score={score:.2f}) [expected: {expected}]")
        print(f"   {explanation}")
        print()

    if all_passed:
        print("All fusion tests passed!")
    else:
        print("Some tests failed — review thresholds")
