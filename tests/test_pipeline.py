from __future__ import annotations

import numpy as np
import torch

from golf_action.config import PipelineConfig
from golf_action.models import TCNTransformerMIL
from golf_action.pipeline import (
    Track,
    _bbox_normalized_xy,
    _box_iou,
    _continuous_confidence_velocity,
    _linear_resample,
    _nearest_indices,
    _normalize_sequence,
    _pad_or_trim,
    _keep_first_non_overlapping_candidates,
    _rolling_median,
)


def test_selected_baseline32c_defaults() -> None:
    config = PipelineConfig()
    assert config.strategy == "score_fusion"
    assert config.device == "cuda:0"
    assert config.num_keypoints == 20
    assert config.gate_input_dim == 105
    assert config.keypoint_confidence == 0.01
    assert config.classifier_target_fps == 20.0
    assert config.gate_velocity_mode == "bbox_normalized_central_continuous_confidence"
    assert config.gate_position_median_window == 3
    assert config.gate_architecture == "tcn_transformer_mil_v1"
    assert (config.pose_weight, config.classifier_weight, config.stroke_weight) == (0.0, 0.75, 0.25)
    assert config.score_threshold == 0.90
    assert np.isclose(config.direct_gate_threshold, 0.30061304569244385)
    assert config.suppress_overlapping_candidates is True


def test_direct_gate_preset() -> None:
    config = PipelineConfig().with_strategy("direct_gate")
    assert config.score_threshold == 0.85
    assert (config.pose_weight, config.classifier_weight, config.stroke_weight) == (
        0.0,
        1.0,
        0.0,
    )


def test_score_fusion_preset() -> None:
    config = PipelineConfig().with_strategy("score_fusion")
    assert config.score_threshold == 0.90
    assert (config.pose_weight, config.classifier_weight, config.stroke_weight) == (
        0.0,
        0.75,
        0.25,
    )


def test_tcn_transformer_mil_handles_multiple_masked_windows() -> None:
    gate = TCNTransformerMIL()
    x = torch.zeros((2, 2, 64, 105), dtype=torch.float32)
    frame_mask = torch.ones((2, 2, 64), dtype=torch.bool)
    window_mask = torch.tensor([[True, False], [True, True]])
    track_logits, window_logits = gate(x, frame_mask, window_mask)
    assert track_logits.shape == (2,)
    assert window_logits.shape == (2, 2)
    assert torch.isfinite(track_logits).all()
    assert window_logits[0, 1] == -1e4


def test_nearest_indices_chooses_earlier_on_tie() -> None:
    times = np.asarray([0.0, 1.0, 2.0], dtype=np.float32)
    targets = np.asarray([0.49, 0.5, 1.51], dtype=np.float32)
    np.testing.assert_array_equal(_nearest_indices(times, targets), [0, 0, 2])


def test_pad_or_trim_shape_and_center_padding() -> None:
    sequence = np.arange(2 * 20 * 3, dtype=np.float32).reshape(2, 20, 3)
    padded = _pad_or_trim(sequence, 4)
    assert padded.shape == (4, 20, 3)
    np.testing.assert_array_equal(padded[0], sequence[0])
    np.testing.assert_array_equal(padded[-1], sequence[-1])


def test_normalization_centers_visible_hips() -> None:
    sequence = np.zeros((1, 20, 3), dtype=np.float32)
    sequence[0, 11] = [10.0, 20.0, 1.0]
    sequence[0, 12] = [14.0, 20.0, 1.0]
    sequence[0, 5] = [10.0, 10.0, 1.0]
    sequence[0, 6] = [14.0, 10.0, 1.0]
    normalized = _normalize_sequence(sequence)
    np.testing.assert_allclose(normalized[0, 11, :2], [-0.5, 0.0])
    np.testing.assert_allclose(normalized[0, 12, :2], [0.5, 0.0])


def test_box_iou() -> None:
    first = np.asarray([0, 0, 10, 10], dtype=np.float32)
    second = np.asarray([5, 0, 15, 10], dtype=np.float32)
    assert np.isclose(_box_iou(first, second), 1 / 3)


def _moving_pose() -> tuple[np.ndarray, np.ndarray]:
    sequence = np.zeros((5, 20, 3), dtype=np.float32)
    sequence[:, :, 2] = 1.0
    sequence[:, 5, :2] = [-1.0, -1.0]
    sequence[:, 6, :2] = [1.0, -1.0]
    sequence[:, 11, :2] = [-1.0, 0.0]
    sequence[:, 12, :2] = [1.0, 0.0]
    boxes = np.tile(np.asarray([-2.0, -2.0, 2.0, 2.0], dtype=np.float32), (5, 1))
    return sequence, boxes


def _gate_velocity(sequence: np.ndarray, boxes: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    config = PipelineConfig()
    xy = _rolling_median(
        _bbox_normalized_xy(sequence, boxes, config.gate_xy_clip),
        config.gate_position_median_window,
    )
    return _continuous_confidence_velocity(
        xy, confidence, config.gate_target_fps, config.gate_velocity_clip
    )


def test_baseline32b_velocity_is_invariant_to_camera_translation() -> None:
    sequence, boxes = _moving_pose()
    for frame_index in range(len(sequence)):
        translation = np.asarray([3.0 * frame_index, 2.0 * frame_index], dtype=np.float32)
        sequence[frame_index, :, :2] += translation
        boxes[frame_index, [0, 2]] += translation[0]
        boxes[frame_index, [1, 3]] += translation[1]
    velocity = _gate_velocity(sequence, boxes, sequence[:, :, 2].copy())
    np.testing.assert_allclose(velocity, 0.0, atol=1e-6)


def test_baseline32b_velocity_uses_central_difference_and_continuous_confidence() -> None:
    sequence, boxes = _moving_pose()
    sequence[:, 0, 0] = np.arange(5, dtype=np.float32)
    original_confidence = sequence[:, :, 2].copy()
    velocity = _gate_velocity(sequence, boxes, original_confidence)
    assert np.isclose(velocity[2, 0, 0], 5.0)

    original_confidence[0, 0] = 0.0
    masked = _gate_velocity(sequence, boxes, original_confidence)
    assert masked[0, 0, 0] == 0.0
    assert masked[1, 0, 0] == 0.0


def test_classifier_resample_is_linear_at_20_fps() -> None:
    times = np.asarray([0.0, 0.2], dtype=np.float32)
    keypoints = np.zeros((2, 20, 3), dtype=np.float32)
    keypoints[0, :, 0] = 0.0
    keypoints[1, :, 0] = 3.0
    resampled = _linear_resample(times, keypoints, target_fps=20.0)
    assert resampled is not None
    assert len(resampled) == 4
    np.testing.assert_allclose(resampled[:, 0, 0], [0.0, 1.0, 2.0, 3.0])


def test_candidate_overlap_keeps_first_interval_not_highest_score() -> None:
    candidates = [
        {"start_seconds": 4.766667, "end_seconds": 9.166667, "score": 0.99},
        {"start_seconds": 0.066667, "end_seconds": 6.066667, "score": 0.80},
        {"start_seconds": 10.0, "end_seconds": 12.0, "score": 0.90},
    ]
    kept, suppressed = _keep_first_non_overlapping_candidates(candidates)
    assert suppressed == 1
    assert [(item["start_seconds"], item["end_seconds"]) for item in kept] == [
        (0.066667, 6.066667),
        (10.0, 12.0),
    ]


def test_touching_candidate_boundaries_are_not_overlap() -> None:
    candidates = [
        {"start_seconds": 0.0, "end_seconds": 2.0},
        {"start_seconds": 2.0, "end_seconds": 4.0},
    ]
    kept, suppressed = _keep_first_non_overlapping_candidates(candidates)
    assert kept == candidates
    assert suppressed == 0
