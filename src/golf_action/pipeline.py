from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# Ultralytics creates its settings file during import. Keep that side effect in a
# writable runtime directory so importing the service works in read-only images.
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "golf-action"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "golf-action-matplotlib"))

from ultralytics import YOLO

from .config import PipelineConfig
from .models import LSTMAttentionClassifier, SimCCPose20, TCNTransformerMIL


CACHE_VERSION = 2
CLASS_NAMES = ("swing", "putt")
EXPECTED_KEYPOINTS = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle", "club_head", "club_tail", "ball",
)
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12


@dataclass(slots=True)
class Track:
    uid: str
    track_ids: tuple[int, ...]
    start_time: float
    end_time: float
    duration: float
    n_observations: int
    track_coverage: float
    mean_pose_confidence: float
    max_pose_confidence: float
    swing_probability: float = 0.0
    putt_probability: float = 0.0
    label: str = ""
    classifier_confidence: float = 0.0
    stroke_probability: float = 0.0
    stroke_best_window_start_seconds: float = 0.0
    stroke_best_window_probability: float = 0.0


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _golfer_class_id(model: YOLO) -> int:
    names = model.names
    items = names.items() if isinstance(names, dict) else enumerate(names)
    normalized = {int(key): str(value).strip().lower() for key, value in items}
    matches = [key for key, value in normalized.items() if value == "golfer"]
    if matches:
        return matches[0]
    if len(normalized) == 1:
        return next(iter(normalized))
    raise ValueError(f"Cannot identify golfer class from model.names={names}")


def _box_iou(first: np.ndarray, second: np.ndarray) -> float:
    x1, y1 = max(float(first[0]), float(second[0])), max(float(first[1]), float(second[1]))
    x2, y2 = min(float(first[2]), float(second[2])), min(float(first[3]), float(second[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, float(first[2] - first[0])) * max(0.0, float(first[3] - first[1]))
    second_area = max(0.0, float(second[2] - second[0])) * max(0.0, float(second[3] - second[1]))
    return intersection / max(first_area + second_area - intersection, 1e-9)


def _normalized_center_jump(first: np.ndarray, second: np.ndarray) -> float:
    first_center = np.array([(first[0] + first[2]) / 2, (first[1] + first[3]) / 2])
    second_center = np.array([(second[0] + second[2]) / 2, (second[1] + second[3]) / 2])
    diagonal = np.linalg.norm([first[2] - first[0], first[3] - first[1]])
    return float(np.linalg.norm(second_center - first_center) / max(diagonal, 1e-9))


def _normalized_keypoint_jump(
    first: np.ndarray,
    second: np.ndarray,
    reference_box: np.ndarray,
    config: PipelineConfig,
) -> float | None:
    first_body = first[: config.body_keypoints]
    second_body = second[: config.body_keypoints]
    visible = (first_body[:, 2] >= config.keypoint_confidence) & (
        second_body[:, 2] >= config.keypoint_confidence
    )
    if not visible.any():
        return None
    diagonal = np.linalg.norm(
        [reference_box[2] - reference_box[0], reference_box[3] - reference_box[1]]
    )
    distances = np.linalg.norm(second_body[visible, :2] - first_body[visible, :2], axis=1)
    return float(distances.mean() / max(diagonal, 1e-9))


def _interpolate_missing(sequence: np.ndarray, keypoint_confidence: float) -> np.ndarray:
    filled = sequence.copy()
    target_index = np.arange(len(sequence))
    for keypoint_index in range(sequence.shape[1]):
        valid = sequence[:, keypoint_index, 2] >= keypoint_confidence
        if valid.sum() < 2:
            continue
        valid_index = np.flatnonzero(valid)
        for channel in range(2):
            filled[:, keypoint_index, channel] = np.interp(
                target_index, valid_index, sequence[valid_index, keypoint_index, channel]
            )
        filled[~valid, keypoint_index, 2] = 0.0
    return filled


def _normalize_sequence(sequence: np.ndarray, keypoint_confidence: float = 0.01) -> np.ndarray:
    normalized = sequence.copy()
    for frame_index, frame in enumerate(sequence):
        confidence = frame[:, 2]
        visible = confidence >= keypoint_confidence
        if visible[L_HIP] and visible[R_HIP]:
            center = (frame[L_HIP, :2] + frame[R_HIP, :2]) / 2
        elif visible[L_HIP]:
            center = frame[L_HIP, :2]
        elif visible[R_HIP]:
            center = frame[R_HIP, :2]
        elif visible.any():
            center = frame[visible, :2].mean(axis=0)
        else:
            center = np.zeros(2, dtype=np.float32)

        if visible[L_SHOULDER] and visible[R_SHOULDER]:
            scale = np.linalg.norm(frame[L_SHOULDER, :2] - frame[R_SHOULDER, :2])
        else:
            scale = 1.0
        scale = max(float(scale), 1e-6)
        normalized[frame_index, :, :2] = (frame[:, :2] - center) / scale
    return normalized


def _linear_resample(
    times: np.ndarray,
    keypoints: np.ndarray,
    target_fps: float,
) -> np.ndarray | None:
    if len(times) < 2:
        return None
    order = np.argsort(times)
    source_times = np.asarray(times[order], dtype=np.float64)
    source_keypoints = np.asarray(keypoints[order], dtype=np.float32)
    source_times, unique_index = np.unique(source_times, return_index=True)
    source_keypoints = source_keypoints[unique_index]
    if len(source_times) < 2:
        return None
    duration = float(source_times[-1] - source_times[0])
    target_count = max(2, int(round(duration * target_fps)))
    target_times = np.linspace(source_times[0], source_times[-1], target_count)
    right = np.clip(np.searchsorted(source_times, target_times, side="left"), 0, len(source_times) - 1)
    left = np.clip(right - 1, 0, len(source_times) - 1)
    denominator = source_times[right] - source_times[left]
    weight = np.divide(
        target_times - source_times[left],
        denominator,
        out=np.zeros_like(target_times),
        where=denominator > 0,
    ).astype(np.float32)
    flat = source_keypoints.reshape(len(source_keypoints), -1)
    return (
        flat[left] * (1.0 - weight[:, None]) + flat[right] * weight[:, None]
    ).reshape(target_count, source_keypoints.shape[1], source_keypoints.shape[2])


def _pad_or_trim(sequence: np.ndarray, target_length: int) -> np.ndarray:
    length = len(sequence)
    if length == target_length:
        return sequence
    if length < target_length:
        left = (target_length - length) // 2
        right = target_length - length - left
        return np.pad(sequence, ((left, right), (0, 0), (0, 0)), mode="edge")
    return sequence[np.linspace(0, length - 1, target_length, dtype=int)]


def _nearest_indices(times: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    right = np.clip(np.searchsorted(times, target_times, side="left"), 0, len(times) - 1)
    left = np.clip(right - 1, 0, len(times) - 1)
    choose_left = np.abs(target_times - times[left]) <= np.abs(times[right] - target_times)
    return np.where(choose_left, left, right)


def _rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    radius = window // 2
    result = np.empty_like(values, dtype=np.float32)
    for frame_index in range(len(values)):
        start = max(0, frame_index - radius)
        end = min(len(values), frame_index + radius + 1)
        result[frame_index] = np.median(values[start:end], axis=0)
    return result


def _bbox_normalized_xy(
    keypoints: np.ndarray, boxes: np.ndarray, xy_clip: float
) -> np.ndarray:
    width = np.maximum(boxes[:, 2] - boxes[:, 0], 2.0)
    height = np.maximum(boxes[:, 3] - boxes[:, 1], 2.0)
    center_x = (boxes[:, 0] + boxes[:, 2]) / 2.0
    center_y = (boxes[:, 1] + boxes[:, 3]) / 2.0
    xy = np.empty_like(keypoints[:, :, :2], dtype=np.float32)
    xy[:, :, 0] = (keypoints[:, :, 0] - center_x[:, None]) / (width[:, None] / 2.0)
    xy[:, :, 1] = (keypoints[:, :, 1] - center_y[:, None]) / (height[:, None] / 2.0)
    return np.clip(xy, -xy_clip, xy_clip)


def _continuous_confidence_velocity(
    smoothed_xy: np.ndarray,
    confidence: np.ndarray,
    target_fps: float,
    velocity_clip: float,
) -> np.ndarray:
    velocity = np.zeros_like(smoothed_xy, dtype=np.float32)
    weight = np.zeros_like(confidence, dtype=np.float32)
    if len(smoothed_xy) > 1:
        velocity[0] = (smoothed_xy[1] - smoothed_xy[0]) * target_fps
        velocity[-1] = (smoothed_xy[-1] - smoothed_xy[-2]) * target_fps
        weight[0] = np.sqrt(confidence[0] * confidence[1])
        weight[-1] = np.sqrt(confidence[-1] * confidence[-2])
    if len(smoothed_xy) > 2:
        velocity[1:-1] = (smoothed_xy[2:] - smoothed_xy[:-2]) * (target_fps / 2.0)
        weight[1:-1] = np.sqrt(
            confidence[1:-1] * np.minimum(confidence[:-2], confidence[2:])
        )
    return np.clip(velocity * weight[:, :, None], -velocity_clip, velocity_clip)


def _pose_crop_box(box: np.ndarray, config: PipelineConfig) -> np.ndarray:
    x1, y1, x2, y2 = map(float, box)
    center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    width = max((x2 - x1) * config.pose_crop_factor, 2.0)
    height = max((y2 - y1) * config.pose_crop_factor, 2.0)
    ratio = config.pose_input_width / config.pose_input_height
    if width / height > ratio:
        height = width / ratio
    else:
        width = height * ratio
    return np.asarray(
        [center_x - width / 2, center_y - height / 2, center_x + width / 2, center_y + height / 2],
        dtype=np.float32,
    )


def _warp_pose_crop(rgb: np.ndarray, box: np.ndarray, config: PipelineConfig) -> np.ndarray:
    x1, y1, x2, y2 = map(float, box)
    scale_x = config.pose_input_width / (x2 - x1)
    scale_y = config.pose_input_height / (y2 - y1)
    matrix = np.asarray(
        [[scale_x, 0, -x1 * scale_x], [0, scale_y, -y1 * scale_y]], dtype=np.float32
    )
    return cv2.warpAffine(
        rgb,
        matrix,
        (config.pose_input_width, config.pose_input_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def _pose_to_image(points: np.ndarray, box: np.ndarray, config: PipelineConfig) -> np.ndarray:
    x1, y1, x2, y2 = map(float, box)
    result = points.copy().astype(np.float32)
    result[:, 0] = x1 + result[:, 0] * (x2 - x1) / config.pose_input_width
    result[:, 1] = y1 + result[:, 1] * (y2 - y1) / config.pose_input_height
    return result


def _collate_gate_samples(
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]], config: PipelineConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    max_windows = max(len(sample[0]) for sample in samples)
    x = np.zeros(
        (len(samples), max_windows, config.gate_window_length, config.gate_input_dim),
        dtype=np.float32,
    )
    frame_mask = np.zeros(
        (len(samples), max_windows, config.gate_window_length), dtype=bool
    )
    window_mask = np.zeros((len(samples), max_windows), dtype=bool)
    for index, (windows, masks, _) in enumerate(samples):
        count = len(windows)
        x[index, :count] = windows
        frame_mask[index, :count] = masks
        window_mask[index, :count] = True
    return x, frame_mask, window_mask


def _keep_first_non_overlapping_candidates(
    candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Keep the earliest candidate whenever accepted output intervals overlap."""
    ordered = sorted(candidates, key=lambda item: (item["start_seconds"], item["end_seconds"]))
    kept: list[dict[str, Any]] = []
    suppressed = 0
    for candidate in ordered:
        if kept and float(candidate["start_seconds"]) < float(kept[-1]["end_seconds"]):
            suppressed += 1
            continue
        kept.append(candidate)
    return kept, suppressed


class GolfActionPipeline:
    """Reusable, model-resident Baseline 3.2c inference service."""

    def __init__(
        self,
        detector_model_path: Path,
        pose_model_path: Path,
        classifier_model_path: Path,
        gate_model_path: Path,
        tracker_path: Path,
        cache_dir: Path,
        config: PipelineConfig | None = None,
    ) -> None:
        self.detector_model_path = Path(detector_model_path).resolve()
        self.pose_model_path = Path(pose_model_path).resolve()
        self.classifier_model_path = Path(classifier_model_path).resolve()
        self.gate_model_path = Path(gate_model_path).resolve()
        self.tracker_path = Path(tracker_path).resolve()
        self.cache_dir = Path(cache_dir).resolve()
        self.config = config or PipelineConfig()
        self.config.validate(self.tracker_path)
        for path in (
            self.detector_model_path,
            self.pose_model_path,
            self.classifier_model_path,
            self.gate_model_path,
        ):
            if not path.is_file():
                raise FileNotFoundError(f"Model checkpoint not found: {path}")
        if self.config.cache_enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        if self.config.device == "auto":
            device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            device_name = self.config.device
        self.device = torch.device(device_name)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA được yêu cầu nhưng PyTorch hiện tại không có CUDA. "
                "Hãy cài bản PyTorch CUDA hoặc chạy --device cpu chỉ để debug."
            )
        self.yolo_device: int | str = self.device.index or 0 if self.device.type == "cuda" else "cpu"

        self.detector_model = YOLO(str(self.detector_model_path))
        self.golfer_class = _golfer_class_id(self.detector_model)

        pose_checkpoint = torch.load(
            self.pose_model_path, map_location="cpu", weights_only=True
        )
        pose_config = pose_checkpoint.get("config", {})
        if list(pose_config.get("input_size", [])) != [
            self.config.pose_input_width,
            self.config.pose_input_height,
        ]:
            raise ValueError(
                f"Pose input_size mismatch: {pose_config.get('input_size')}"
            )
        if list(pose_config.get("keypoints", [])) != list(EXPECTED_KEYPOINTS):
            raise ValueError("Pose checkpoint keypoint order does not match the pipeline")
        if pose_config.get("version") != self.config.pose_version:
            raise ValueError(
                f"Pose version mismatch: expected {self.config.pose_version}, "
                f"got {pose_config.get('version')}"
            )
        self.pose_model = SimCCPose20(
            num_keypoints=self.config.num_keypoints,
            input_width=self.config.pose_input_width,
            input_height=self.config.pose_input_height,
            split_ratio=int(self.config.pose_split_ratio),
        )
        self.pose_model.load_state_dict(pose_checkpoint["model_state_dict"], strict=True)
        self.pose_model.to(self.device).eval()

        classifier_checkpoint = torch.load(
            self.classifier_model_path, map_location=self.device, weights_only=True
        )
        expected_classifier = {
            "model_type": "lstm",
            "keypoint_conf_threshold": self.config.keypoint_confidence,
            "sequence_fps": self.config.classifier_target_fps,
            "fixed_length": self.config.classifier_sequence_length,
            "class_names": list(CLASS_NAMES),
        }
        actual_classifier = {
            key: classifier_checkpoint.get(key) for key in expected_classifier
        }
        if actual_classifier != expected_classifier:
            raise ValueError(
                f"Classifier metadata mismatch. Expected {expected_classifier}, "
                f"got {actual_classifier}"
            )
        self.classifier = LSTMAttentionClassifier(input_dim=self.config.num_keypoints * 3)
        self.classifier.load_state_dict(classifier_checkpoint["model_state_dict"], strict=True)
        self.classifier.to(self.device).eval()

        gate_checkpoint = torch.load(self.gate_model_path, map_location=self.device, weights_only=True)
        if gate_checkpoint.get("architecture") != self.config.gate_architecture:
            raise ValueError(
                f"Gate architecture mismatch: expected {self.config.gate_architecture}, "
                f"got {gate_checkpoint.get('architecture')}"
            )
        expected_preprocess = {
            "version": 1,
            "raw_cache_version": 1,
            "pose_version": self.config.pose_version,
            "coordinate_mode": self.config.gate_coordinate_mode,
            "xy_clip": self.config.gate_xy_clip,
            "confidence_mode": self.config.gate_confidence_mode,
            "velocity_mode": self.config.gate_velocity_mode,
            "position_median_window": self.config.gate_position_median_window,
            "velocity_clip": self.config.gate_velocity_clip,
            "num_keypoints": self.config.num_keypoints,
            "target_fps": self.config.gate_target_fps,
            "window_length": self.config.gate_window_length,
            "window_stride": self.config.gate_window_stride,
            "input_dim": self.config.gate_input_dim,
        }
        actual_preprocess = gate_checkpoint.get("preprocess_config", {})
        actual_contract = {key: actual_preprocess.get(key) for key in expected_preprocess}
        if actual_contract != expected_preprocess:
            raise ValueError(
                f"Gate preprocessing mismatch. Expected {expected_preprocess}, got {actual_contract}"
            )
        self.gate_confidence_q90 = np.asarray(
            actual_preprocess.get("confidence_q90"), dtype=np.float32
        )
        if (
            self.gate_confidence_q90.shape != (self.config.num_keypoints,)
            or not np.isfinite(self.gate_confidence_q90).all()
            or (self.gate_confidence_q90 <= 0).any()
        ):
            raise ValueError("Gate confidence_q90 must contain one positive value per keypoint")
        selected_threshold = float(gate_checkpoint.get("selected_threshold", float("nan")))
        if not np.isfinite(selected_threshold):
            raise ValueError("Gate checkpoint has no valid selected_threshold")
        if not np.isclose(selected_threshold, self.config.direct_gate_threshold):
            raise ValueError(
                f"Direct-gate threshold mismatch: checkpoint={selected_threshold}, "
                f"config={self.config.direct_gate_threshold}"
            )
        self.direct_gate_threshold = selected_threshold
        gate_model_config = dict(gate_checkpoint["model_config"])
        if gate_model_config.get("input_dim") != self.config.gate_input_dim:
            raise ValueError(
                f"Gate model input_dim mismatch: {gate_model_config.get('input_dim')}"
            )
        if gate_model_config.get("window_length") != self.config.gate_window_length:
            raise ValueError(
                "Gate model window_length does not match the preprocessing contract"
            )
        self.gate = TCNTransformerMIL(**gate_model_config)
        self.gate.load_state_dict(gate_checkpoint["model_state_dict"], strict=True)
        self.gate.to(self.device).eval()

    def _cache_key(self, video_path: Path) -> str:
        def fingerprint(path: Path) -> dict[str, Any]:
            stat = path.stat()
            return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

        payload = {
            "version": CACHE_VERSION,
            "video": fingerprint(video_path),
            "detector": fingerprint(self.detector_model_path),
            "pose": fingerprint(self.pose_model_path),
            "tracker": fingerprint(self.tracker_path),
            "detector_confidence": self.config.detector_confidence,
            "detector_low_confidence": self.config.detector_low_confidence,
            "detector_image_size": self.config.detector_image_size,
            "tracking_target_fps": self.config.tracking_target_fps,
            "num_keypoints": self.config.num_keypoints,
            "pose_version": self.config.pose_version,
            "pose_input_size": [self.config.pose_input_width, self.config.pose_input_height],
            "pose_crop_factor": self.config.pose_crop_factor,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _cache_path(self, video_path: Path) -> Path:
        source_token = hashlib.sha1(str(video_path).encode("utf-8")).hexdigest()[:12]
        return self.cache_dir / f"{video_path.stem}_{source_token}.npz"

    def _load_or_scan(self, video_path: Path) -> tuple[dict[str, np.ndarray], bool]:
        cache_key = self._cache_key(video_path)
        cache_path = self._cache_path(video_path)
        if self.config.cache_enabled and cache_path.is_file():
            try:
                with np.load(cache_path, allow_pickle=False) as cached:
                    if str(cached["cache_key"].item()) == cache_key:
                        return {key: cached[key].copy() for key in cached.files if key != "cache_key"}, True
            except (OSError, KeyError, ValueError):
                pass

        data = self._scan_video(video_path)
        if self.config.cache_enabled:
            temporary = cache_path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez(stream, cache_key=np.asarray(cache_key), **data)
            os.replace(temporary, cache_path)
        return data, False

    def _scan_video(self, video_path: Path) -> dict[str, np.ndarray]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if not np.isfinite(fps) or fps <= 0 or n_frames <= 0 or width <= 0 or height <= 0:
            raise RuntimeError(f"Invalid video metadata: {video_path}")

        track_stride = min(
            n_frames, max(1, int(np.ceil(fps / self.config.tracking_target_fps)))
        )
        frames: list[int] = []
        track_ids: list[int] = []
        detection_confidences: list[float] = []
        boxes: list[np.ndarray] = []
        keypoints: list[np.ndarray] = []
        pending_crops: list[np.ndarray] = []
        pending_meta: list[tuple[int, int, float, np.ndarray, np.ndarray]] = []
        simcc_fp32_fallback_batches = 0

        def flush_pose_batch() -> None:
            nonlocal simcc_fp32_fallback_batches
            if not pending_crops:
                return
            tensor = torch.from_numpy(
                np.stack(pending_crops).astype(np.float32, copy=False)
            ).to(self.device)
            with torch.inference_mode(), torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=self.device.type == "cuda",
            ):
                x_logits, y_logits = self.pose_model(tensor)
            if not (torch.isfinite(x_logits).all() and torch.isfinite(y_logits).all()):
                # Older CUDA GPUs can overflow in Transformer attention under FP16.
                # Re-run only the affected batch in CUDA FP32 to preserve valid output.
                with torch.inference_mode():
                    x_logits, y_logits = self.pose_model(tensor.float())
                simcc_fp32_fallback_batches += 1
            if not (torch.isfinite(x_logits).all() and torch.isfinite(y_logits).all()):
                raise RuntimeError("SimCC produced NaN/Inf logits in both FP16 and FP32")
            px = F.softmax(x_logits.float(), dim=-1)
            py = F.softmax(y_logits.float(), dim=-1)
            score_x, index_x = px.max(dim=-1)
            score_y, index_y = py.max(dim=-1)
            pose_xy = torch.stack(
                [
                    index_x.float() / self.config.pose_split_ratio,
                    index_y.float() / self.config.pose_split_ratio,
                ],
                dim=-1,
            ).cpu().numpy()
            pose_scores = torch.sqrt(score_x * score_y).cpu().numpy()
            for current_xy, current_scores, meta in zip(
                pose_xy, pose_scores, pending_meta
            ):
                frame_index, track_id, det_conf, det_box, crop_box = meta
                image_xy = _pose_to_image(current_xy, crop_box, self.config)
                current_pose = np.concatenate(
                    [image_xy, np.clip(current_scores, 0.0, 1.0)[:, None]], axis=1
                ).astype(np.float32)
                frames.append(frame_index)
                track_ids.append(track_id)
                detection_confidences.append(det_conf)
                boxes.append(det_box)
                keypoints.append(current_pose)
            pending_crops.clear()
            pending_meta.clear()

        results = self.detector_model.track(
            source=str(video_path),
            stream=True,
            persist=False,
            tracker=str(self.tracker_path),
            conf=self.config.detector_low_confidence,
            imgsz=self.config.detector_image_size,
            classes=[self.golfer_class],
            device=self.yolo_device,
            vid_stride=track_stride,
            verbose=False,
        )
        for processed_index, result in enumerate(results):
            if (
                result.boxes is None
                or len(result.boxes) == 0
                or result.boxes.id is None
            ):
                continue
            confidence = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
            classes = result.boxes.cls.detach().cpu().numpy().astype(np.int32)
            ids = result.boxes.id.detach().cpu().numpy().astype(np.int32)
            xyxy = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
            valid = np.where(
                (classes == self.golfer_class)
                & (confidence >= self.config.detector_confidence)
            )[0]
            if len(valid) == 0:
                continue
            best = int(valid[np.argmax(confidence[valid])])
            detector_box = xyxy[best].copy()
            crop_box = _pose_crop_box(detector_box, self.config)
            rgb = cv2.cvtColor(result.orig_img, cv2.COLOR_BGR2RGB)
            crop = _warp_pose_crop(rgb, crop_box, self.config).astype(np.float32) / 255.0
            crop = (crop - IMAGENET_MEAN) / IMAGENET_STD
            pending_crops.append(np.ascontiguousarray(crop.transpose(2, 0, 1)))
            pending_meta.append(
                (
                    min((processed_index + 1) * track_stride - 1, n_frames - 1),
                    int(ids[best]),
                    float(confidence[best]),
                    detector_box,
                    crop_box,
                )
            )
            if len(pending_crops) >= self.config.pose_batch_size:
                flush_pose_batch()
        flush_pose_batch()
        return {
            "fps": np.asarray(fps, dtype=np.float32),
            "n_frames": np.asarray(n_frames, dtype=np.int32),
            "width": np.asarray(width, dtype=np.int32),
            "height": np.asarray(height, dtype=np.int32),
            "track_stride": np.asarray(track_stride, dtype=np.int32),
            "tracking_fps": np.asarray(fps / track_stride, dtype=np.float32),
            "frames": np.asarray(frames, dtype=np.int32),
            "track_ids": np.asarray(track_ids, dtype=np.int32),
            "det_confs": np.asarray(detection_confidences, dtype=np.float32),
            "boxes_xyxy": np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            "keypoints": np.asarray(keypoints, dtype=np.float32).reshape(
                -1, self.config.num_keypoints, 3
            ),
            "pose_version": np.asarray(self.config.pose_version),
            "detector_version": np.asarray("pose_v1_bbox"),
            "keypoint_score_mode": np.asarray("simcc_raw"),
            "cache_version": np.asarray(CACHE_VERSION, dtype=np.int32),
            "simcc_fp32_fallback_batches": np.asarray(
                simcc_fp32_fallback_batches, dtype=np.int32
            ),
        }

    def _stitch_tracklets(self, data: dict[str, np.ndarray]) -> list[dict[str, Any]]:
        specs = []
        for track_id in np.unique(data["track_ids"]):
            indices = np.where(data["track_ids"] == track_id)[0]
            specs.append(
                {
                    "track_id": int(track_id),
                    "indices": indices,
                    "first_frame": int(data["frames"][indices].min()),
                    "last_frame": int(data["frames"][indices].max()),
                }
            )
        track_stride = int(data["track_stride"])
        maximum_gap_observations = max(
            1, int(round(self.config.stitch_max_gap_seconds * float(data["tracking_fps"])))
        )
        candidates = []
        for first in specs:
            for second in specs:
                delta_frames = second["first_frame"] - first["last_frame"]
                gap_observations = int(round(delta_frames / track_stride)) - 1
                if gap_observations < 0 or gap_observations > maximum_gap_observations:
                    continue
                first_index = first["indices"][np.argmax(data["frames"][first["indices"]])]
                second_index = second["indices"][np.argmin(data["frames"][second["indices"]])]
                first_box, second_box = data["boxes_xyxy"][first_index], data["boxes_xyxy"][second_index]
                overlap = _box_iou(first_box, second_box)
                center_jump = _normalized_center_jump(first_box, second_box)
                pose_jump = _normalized_keypoint_jump(
                    data["keypoints"][first_index], data["keypoints"][second_index], first_box, self.config
                )
                spatial_match = overlap >= self.config.stitch_min_iou or center_jump <= self.config.stitch_max_center_jump
                if spatial_match and pose_jump is not None and pose_jump <= self.config.stitch_max_keypoint_jump:
                    candidates.append(
                        (delta_frames - track_stride, -overlap, pose_jump, first["track_id"], second["track_id"])
                    )
        candidates.sort()
        incoming: set[int] = set()
        outgoing: dict[int, int] = {}
        for _, _, _, source, target in candidates:
            if source in outgoing or target in incoming:
                continue
            outgoing[source] = target
            incoming.add(target)
        by_id = {spec["track_id"]: spec for spec in specs}
        stitched = []
        for root in [track_id for track_id in by_id if track_id not in incoming]:
            chain = [root]
            while chain[-1] in outgoing:
                chain.append(outgoing[chain[-1]])
            indices = np.concatenate([by_id[track_id]["indices"] for track_id in chain])
            indices = indices[np.argsort(data["frames"][indices])]
            stitched.append({"track_ids": tuple(chain), "indices": indices})
        return stitched

    def _build_tracks(self, video_path: Path, data: dict[str, np.ndarray]) -> list[Track]:
        if len(data["track_ids"]) == 0:
            return []
        fps = float(data["fps"])
        stride = int(data["track_stride"])
        duration = int(data["n_frames"]) / fps
        tracks = []
        for spec in self._stitch_tracklets(data):
            indices = spec["indices"]
            first_frame = int(data["frames"][indices].min())
            last_frame = int(data["frames"][indices].max())
            start = first_frame / fps
            end = min(duration, (last_frame + stride) / fps)
            expected = (last_frame - first_frame) // stride + 1
            ids = spec["track_ids"]
            tracks.append(
                Track(
                    uid=f"{video_path.stem}_t{'-'.join(map(str, ids))}",
                    track_ids=ids,
                    start_time=start,
                    end_time=end,
                    duration=end - start,
                    n_observations=len(indices),
                    track_coverage=len(indices) / expected,
                    mean_pose_confidence=float(data["det_confs"][indices].mean()),
                    max_pose_confidence=float(data["det_confs"][indices].max()),
                )
            )
        return tracks

    @staticmethod
    def _track_indices(data: dict[str, np.ndarray], track: Track) -> np.ndarray:
        return np.where(np.isin(data["track_ids"], np.asarray(track.track_ids, dtype=np.int32)))[0]

    def _classifier_sample(self, data: dict[str, np.ndarray], track: Track) -> np.ndarray:
        indices = self._track_indices(data, track)
        times = data["frames"][indices].astype(np.float32) / float(data["fps"])
        order = np.argsort(times)
        times, keypoints = times[order], data["keypoints"][indices][order]
        start = max(float(times[0]), track.start_time - self.config.classifier_context_seconds)
        end = min(float(times[-1]), track.end_time + self.config.classifier_context_seconds)
        mask = (times >= start) & (times <= end)
        source_times, source_keypoints = times[mask], keypoints[mask]
        sequence = _linear_resample(
            source_times, source_keypoints, self.config.classifier_target_fps
        )
        if sequence is None:
            raise ValueError(f"Track {track.uid} has fewer than two pose observations")
        sequence = _interpolate_missing(sequence, self.config.keypoint_confidence)
        sequence = _normalize_sequence(sequence, self.config.keypoint_confidence)
        return _pad_or_trim(sequence, self.config.classifier_sequence_length).astype(np.float32)

    @torch.inference_mode()
    def _classify_tracks(self, data: dict[str, np.ndarray], tracks: list[Track]) -> None:
        for start in range(0, len(tracks), self.config.classifier_batch_size):
            current = tracks[start : start + self.config.classifier_batch_size]
            array = np.stack([self._classifier_sample(data, track) for track in current])
            tensor = torch.from_numpy(array).to(self.device)
            logits = self.classifier(
                tensor.reshape(len(current), self.config.classifier_sequence_length, -1)
            )
            probabilities = F.softmax(logits, dim=1).cpu().numpy()
            for track, probability in zip(current, probabilities):
                index = int(np.argmax(probability))
                track.swing_probability = float(probability[0])
                track.putt_probability = float(probability[1])
                track.label = CLASS_NAMES[index]
                track.classifier_confidence = float(probability[index])

    def _gate_sample(
        self, data: dict[str, np.ndarray], track: Track
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        indices = self._track_indices(data, track)
        times = data["frames"][indices].astype(np.float32) / float(data["fps"])
        order = np.argsort(times)
        times = times[order]
        arrays = [
            data["keypoints"][indices][order],
            data["boxes_xyxy"][indices][order],
            data["det_confs"][indices][order],
        ]
        unique_times, unique_indices = np.unique(times, return_index=True)
        times = unique_times
        arrays = [array[unique_indices] for array in arrays]
        if len(times) > 1:
            target_times = np.arange(
                float(times[0]), float(times[-1]) + 1e-9, 1.0 / self.config.gate_target_fps,
                dtype=np.float32,
            )
            nearest = _nearest_indices(times, target_times)
            arrays = [array[nearest] for array in arrays]
        keypoints, boxes, detection_confidence = arrays
        xy = _rolling_median(
            _bbox_normalized_xy(keypoints, boxes, self.config.gate_xy_clip),
            self.config.gate_position_median_window,
        )
        confidence = np.clip(
            keypoints[:, :, 2] / self.gate_confidence_q90[None, :], 0.0, 1.0
        ).astype(np.float32)
        velocity = _continuous_confidence_velocity(
            xy,
            confidence,
            self.config.gate_target_fps,
            self.config.gate_velocity_clip,
        )
        per_keypoint = np.concatenate(
            [xy, confidence[:, :, None], velocity], axis=2
        ).reshape(len(keypoints), -1)
        width = np.clip(
            (boxes[:, 2] - boxes[:, 0]) / max(float(data["width"]), 1.0), 0.0, 2.0
        )
        height = np.clip(
            (boxes[:, 3] - boxes[:, 1]) / max(float(data["height"]), 1.0), 0.0, 2.0
        )
        global_features = np.stack(
            [
                width,
                height,
                width * height,
                np.clip(detection_confidence, 0.0, 1.0),
                confidence[:, : self.config.body_keypoints].mean(axis=1),
            ],
            axis=1,
        ).astype(np.float32)
        features = np.concatenate([per_keypoint.astype(np.float32), global_features], axis=1)
        if features.shape[1] != self.config.gate_input_dim:
            raise RuntimeError(
                f"Gate feature dimension {features.shape[1]} != {self.config.gate_input_dim}"
            )
        if not np.isfinite(features).all():
            raise RuntimeError("Gate features contain NaN/Inf")
        length = len(features)
        if length <= self.config.gate_window_length:
            windows = np.zeros(
                (1, self.config.gate_window_length, self.config.gate_input_dim), dtype=np.float32
            )
            masks = np.zeros((1, self.config.gate_window_length), dtype=bool)
            windows[0, :length] = features
            masks[0, :length] = True
            return windows, masks, np.asarray([0], dtype=np.int32)
        starts = list(
            range(
                0,
                length - self.config.gate_window_length + 1,
                self.config.gate_window_stride,
            )
        )
        last_start = length - self.config.gate_window_length
        if starts[-1] != last_start:
            starts.append(last_start)
        windows = np.stack(
            [features[start : start + self.config.gate_window_length] for start in starts]
        ).astype(np.float32)
        masks = np.ones((len(starts), self.config.gate_window_length), dtype=bool)
        return windows, masks, np.asarray(starts, dtype=np.int32)

    @torch.inference_mode()
    def _score_stroke_gate(self, data: dict[str, np.ndarray], tracks: list[Track]) -> None:
        samples = [self._gate_sample(data, track) for track in tracks]
        for start in range(0, len(tracks), self.config.gate_batch_size):
            current_tracks = tracks[start : start + self.config.gate_batch_size]
            current_samples = samples[start : start + self.config.gate_batch_size]
            x, frame_mask, window_mask = _collate_gate_samples(current_samples, self.config)
            track_logits, window_logits = self.gate(
                torch.from_numpy(x).to(self.device),
                torch.from_numpy(frame_mask).to(self.device),
                torch.from_numpy(window_mask).to(self.device),
            )
            probabilities = torch.sigmoid(track_logits).cpu().numpy()
            window_probabilities = torch.sigmoid(window_logits).cpu().numpy()
            for index, (track, sample) in enumerate(zip(current_tracks, current_samples)):
                count = len(sample[0])
                best = int(np.argmax(window_probabilities[index, :count]))
                track.stroke_probability = float(probabilities[index])
                track.stroke_best_window_start_seconds = float(
                    sample[2][best] / self.config.gate_target_fps
                )
                track.stroke_best_window_probability = float(window_probabilities[index, best])

    @staticmethod
    def _overlap_fraction(track: Track, cluster_start: float, cluster_end: float) -> float:
        overlap = max(0.0, min(cluster_end, track.end_time) - max(cluster_start, track.start_time))
        return overlap / max(track.duration, 1e-9)

    def _clusters(self, tracks: list[Track]) -> list[tuple[float, float, list[Track]]]:
        remaining = sorted(tracks, key=lambda item: (-item.duration, -item.mean_pose_confidence))
        clusters = []
        while remaining:
            anchor = remaining[0]
            members = [anchor]
            unassigned = []
            for track in remaining[1:]:
                if self._overlap_fraction(track, anchor.start_time, anchor.end_time) >= self.config.cluster_overlap:
                    members.append(track)
                else:
                    unassigned.append(track)
            clusters.append((anchor.start_time, anchor.end_time, members))
            remaining = unassigned
        return clusters

    def _select_candidates(self, tracks: list[Track]) -> tuple[list[dict[str, Any]], int]:
        if self.config.strategy == "direct_gate":
            tracks = [
                track
                for track in tracks
                if track.stroke_probability >= self.direct_gate_threshold
            ]
        candidates = []
        for cluster_start, cluster_end, members in self._clusters(tracks):
            def combined_score(track: Track) -> float:
                return (
                    self.config.pose_weight * track.mean_pose_confidence
                    + self.config.classifier_weight * track.classifier_confidence
                    + self.config.stroke_weight * track.stroke_probability
                )

            representative = max(members, key=combined_score)
            score = combined_score(representative)
            if score < self.config.score_threshold:
                continue
            candidates.append(
                {
                    "start_seconds": round(cluster_start, 6),
                    "end_seconds": round(cluster_end, 6),
                    "duration_seconds": round(cluster_end - cluster_start, 6),
                    "label": representative.label,
                    "score": round(score, 8),
                    "classifier_confidence": round(representative.classifier_confidence, 8),
                    "swing_probability": round(representative.swing_probability, 8),
                    "putt_probability": round(representative.putt_probability, 8),
                    "stroke_probability": round(representative.stroke_probability, 8),
                    "pose_confidence": round(representative.mean_pose_confidence, 8),
                    "track_uid": representative.uid,
                    "cluster_tracks": len(members),
                    "track_coverage": round(representative.track_coverage, 8),
                    "stroke_best_window_start_seconds": round(
                        representative.stroke_best_window_start_seconds, 6
                    ),
                    "stroke_best_window_probability": round(
                        representative.stroke_best_window_probability, 8
                    ),
                }
            )
        candidates.sort(key=lambda item: (item["start_seconds"], item["end_seconds"]))
        suppressed_count = 0
        if self.config.suppress_overlapping_candidates:
            candidates, suppressed_count = _keep_first_non_overlapping_candidates(candidates)
        for index, candidate in enumerate(candidates):
            candidate["id"] = f"candidate_{index:03d}"
        return candidates, suppressed_count

    def process(self, video_path: Path) -> dict[str, Any]:
        video_path = Path(video_path).resolve()
        if not video_path.is_file():
            raise FileNotFoundError(f"Input video not found: {video_path}")
        total_started = time.perf_counter()
        stage_started = time.perf_counter()
        data, cache_hit = self._load_or_scan(video_path)
        pose_seconds = time.perf_counter() - stage_started

        stage_started = time.perf_counter()
        all_tracks = self._build_tracks(video_path, data)
        tracks = [track for track in all_tracks if track.duration >= self.config.minimum_track_duration]
        tracking_seconds = time.perf_counter() - stage_started

        classifier_seconds = gate_seconds = 0.0
        if tracks:
            stage_started = time.perf_counter()
            self._classify_tracks(data, tracks)
            _sync_cuda(self.device)
            classifier_seconds = time.perf_counter() - stage_started
            stage_started = time.perf_counter()
            self._score_stroke_gate(data, tracks)
            _sync_cuda(self.device)
            gate_seconds = time.perf_counter() - stage_started

        stage_started = time.perf_counter()
        candidates, overlap_suppressed_count = self._select_candidates(tracks)
        selection_seconds = time.perf_counter() - stage_started
        total_seconds = time.perf_counter() - total_started
        source_duration = int(data["n_frames"]) / float(data["fps"])
        return {
            "schema_version": "1.0",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "input": {
                "path": str(video_path),
                "filename": video_path.name,
                "fps": round(float(data["fps"]), 6),
                "frames": int(data["n_frames"]),
                "width": int(data["width"]),
                "height": int(data["height"]),
                "duration_seconds": round(source_duration, 6),
            },
            "pipeline": {
                "strategy": self.config.strategy,
                "device": str(self.device),
                "runtime": {
                    "torch_version": torch.__version__,
                    "cuda_runtime": torch.version.cuda,
                    "gpu_name": (
                        torch.cuda.get_device_name(self.device)
                        if self.device.type == "cuda"
                        else None
                    ),
                },
                "models": {
                    "detector": str(self.detector_model_path),
                    "pose": str(self.pose_model_path),
                    "classifier": str(self.classifier_model_path),
                    "stroke_gate": str(self.gate_model_path),
                },
                "config": self.config.public_dict(),
            },
            "candidates": candidates,
            "diagnostics": {
                "cache_hit": cache_hit,
                "pose_observations": len(data["frames"]),
                "simcc_fp32_fallback_batches": int(
                    data.get("simcc_fp32_fallback_batches", np.asarray(0))
                ),
                "tracks_before_duration_filter": len(all_tracks),
                "tracks_after_duration_filter": len(tracks),
                "candidate_count": len(candidates),
                "overlap_suppressed_count": overlap_suppressed_count,
                "timing_seconds": {
                    "pose_and_tracking": round(pose_seconds, 6),
                    "track_building": round(tracking_seconds, 6),
                    "action_classifier": round(classifier_seconds, 6),
                    "stroke_gate": round(gate_seconds, 6),
                    "candidate_selection": round(selection_seconds, 6),
                    "total": round(total_seconds, 6),
                },
                "real_time_factor": round(total_seconds / max(source_duration, 1e-9), 6),
            },
        }


def write_result(result: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output_path)


def supported_videos(paths: Iterable[Path]) -> list[Path]:
    extensions = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}
    videos: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            videos.extend(
                candidate
                for candidate in path.rglob("*")
                if candidate.is_file() and candidate.suffix.lower() in extensions
            )
        elif path.is_file() and path.suffix.lower() in extensions:
            videos.append(path)
        else:
            raise FileNotFoundError(f"Unsupported or missing input: {path}")
    return sorted({video.resolve() for video in videos})
