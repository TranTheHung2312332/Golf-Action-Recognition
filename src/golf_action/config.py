from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal


Strategy = Literal["score_fusion", "direct_gate"]


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Inference settings copied from the selected Baseline 3 experiment."""

    pose_confidence: float = 0.20
    pose_low_confidence: float = 0.10
    pose_image_size: int = 1280
    target_fps: float = 10.0
    body_keypoints: int = 17
    num_keypoints: int = 20
    keypoint_confidence: float = 0.10

    classifier_context_seconds: float = 0.5
    classifier_sequence_length: int = 64
    classifier_batch_size: int = 128

    minimum_track_duration: float = 0.80
    stitch_max_gap_seconds: float = 0.10
    stitch_min_iou: float = 0.50
    stitch_max_center_jump: float = 0.05
    stitch_max_keypoint_jump: float = 0.10
    cluster_overlap: float = 0.50

    gate_target_fps: float = 10.0
    gate_window_length: int = 64
    gate_window_stride: int = 32
    gate_missing_confidence: float = 0.01
    gate_velocity_mode: str = "robust_relative_central"
    gate_position_median_window: int = 3
    gate_scale_median_window: int = 5
    gate_batch_size: int = 48
    direct_gate_threshold: float = 0.49907925724983215

    strategy: Strategy = "score_fusion"
    score_threshold: float = 0.80
    pose_weight: float = 0.1875
    classifier_weight: float = 0.5625
    stroke_weight: float = 0.25
    suppress_overlapping_candidates: bool = True
    device: str = "cuda:0"
    cache_enabled: bool = True

    @property
    def gate_input_dim(self) -> int:
        return self.num_keypoints * 5 + 5

    def with_strategy(self, strategy: Strategy) -> "PipelineConfig":
        values = asdict(self)
        values["strategy"] = strategy
        if strategy == "direct_gate":
            values.update(
                score_threshold=0.75,
                pose_weight=0.50,
                classifier_weight=0.50,
                stroke_weight=0.00,
            )
        else:
            values.update(
                score_threshold=0.80,
                pose_weight=0.1875,
                classifier_weight=0.5625,
                stroke_weight=0.25,
            )
        return type(self)(**values)

    def validate(self, tracker_path: Path) -> None:
        if self.strategy not in {"score_fusion", "direct_gate"}:
            raise ValueError(f"Unsupported strategy: {self.strategy}")
        if not tracker_path.is_file():
            raise FileNotFoundError(f"Tracker config not found: {tracker_path}")
        if self.num_keypoints != 20 or self.gate_input_dim != 105:
            raise ValueError("The supplied checkpoints require 20 keypoints and 105 gate features")
        if self.gate_velocity_mode != "robust_relative_central":
            raise ValueError("The Baseline 3b checkpoint requires robust_relative_central velocity")
        for name, window in (
            ("gate_position_median_window", self.gate_position_median_window),
            ("gate_scale_median_window", self.gate_scale_median_window),
        ):
            if window < 1 or window % 2 == 0:
                raise ValueError(f"{name} must be a positive odd integer")
        weight_sum = self.pose_weight + self.classifier_weight + self.stroke_weight
        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(f"Score weights must sum to one, got {weight_sum}")
        if not 0.0 <= self.score_threshold <= 1.0:
            raise ValueError("score_threshold must be in [0, 1]")

    def public_dict(self) -> dict[str, object]:
        return asdict(self)
