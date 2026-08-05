from __future__ import annotations

import numpy as np

from golf_action.config import PipelineConfig
from golf_action.pipeline import (
    Track,
    _box_iou,
    _nearest_indices,
    _normalize_sequence,
    _pad_or_trim,
)


def test_selected_baseline3_defaults() -> None:
    config = PipelineConfig()
    assert config.strategy == "score_fusion"
    assert config.device == "cuda:0"
    assert config.num_keypoints == 20
    assert config.gate_input_dim == 105
    assert (config.pose_weight, config.classifier_weight, config.stroke_weight) == (
        0.0,
        0.25,
        0.75,
    )
    assert config.score_threshold == 0.90


def test_direct_gate_preset() -> None:
    config = PipelineConfig().with_strategy("direct_gate")
    assert config.score_threshold == 0.75
    assert (config.pose_weight, config.classifier_weight, config.stroke_weight) == (
        0.5,
        0.5,
        0.0,
    )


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
    normalized = _normalize_sequence(sequence, body_keypoints=17)
    np.testing.assert_allclose(normalized[0, 11, :2], [-0.5, 0.0])
    np.testing.assert_allclose(normalized[0, 12, :2], [0.5, 0.0])


def test_box_iou() -> None:
    first = np.asarray([0, 0, 10, 10], dtype=np.float32)
    second = np.asarray([5, 0, 15, 10], dtype=np.float32)
    assert np.isclose(_box_iou(first, second), 1 / 3)
