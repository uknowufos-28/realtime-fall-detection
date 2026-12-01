"""Extract labeled pose sequences from class-organized video directories."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np

from src.pose_features import FEATURE_COUNT, VISIBILITY_INDEX, extract_pose_features

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
LABELS = {"non_fall": 0, "fall": 1}


def extract_video(
    video_path: Path,
    sample_fps: float,
    pose_model: object,
) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(source_fps) or source_fps <= 0:
        capture.release()
        raise RuntimeError(f"Could not read a valid frame rate from: {video_path}")

    frame_interval = 1.0 / sample_fps
    next_sample_time = 0.0
    frame_index = 0
    rows: List[np.ndarray] = []
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            timestamp = frame_index / source_fps
            frame_index += 1
            if timestamp + 1e-9 < next_sample_time:
                continue
            next_sample_time += frame_interval
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose_model.process(rgb_frame)
            rows.append(extract_pose_features(result.pose_landmarks))
    finally:
        capture.release()

    if not rows:
        return np.empty((0, FEATURE_COUNT), dtype=np.float32)
    return np.stack(rows).astype(np.float32, copy=False)


def make_windows(
    rows: np.ndarray,
    sequence_length: int,
    stride: int,
    minimum_valid_fraction: float,
) -> List[np.ndarray]:
    windows = []
    for start in range(0, len(rows) - sequence_length + 1, stride):
        window = rows[start : start + sequence_length]
        if np.mean(window[:, VISIBILITY_INDEX] >= 0.25) >= minimum_valid_fraction:
            windows.append(window)
    return windows


def collect_dataset(
    dataset_root: Path,
    sequence_length: int = 30,
    stride: int = 10,
    sample_fps: float = 10.0,
    minimum_valid_fraction: float = 0.7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if sequence_length < 2 or stride < 1:
        raise ValueError("sequence_length must be >= 2 and stride must be >= 1")
    if sample_fps <= 0:
        raise ValueError("sample_fps must be positive")
    if not 0.0 <= minimum_valid_fraction <= 1.0:
        raise ValueError("minimum_valid_fraction must be between 0 and 1")
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")

    video_files = []
    for class_name in LABELS:
        class_dir = dataset_root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class directory: {class_dir}")
        video_files.extend(
            (path, LABELS[class_name])
            for path in sorted(class_dir.rglob("*"))
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        )
    if not video_files:
        raise ValueError(f"No supported videos found under {dataset_root}")

    all_windows: List[np.ndarray] = []
    labels: List[int] = []
    groups: List[str] = []
    pose = mp.solutions.pose
    for video_path, label in video_files:
        with pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose_model:
            rows = extract_video(video_path, sample_fps, pose_model)
        windows = make_windows(rows, sequence_length, stride, minimum_valid_fraction)
        if not windows:
            print(f"Skipping {video_path}: no valid pose windows")
            continue
        group = video_path.relative_to(dataset_root).as_posix()
        all_windows.extend(windows)
        labels.extend([label] * len(windows))
        groups.extend([group] * len(windows))
        print(f"{group}: {len(windows)} windows")

    if not all_windows:
        raise ValueError("No valid pose windows were extracted from the dataset")
    return (
        np.stack(all_windows).astype(np.float32, copy=False),
        np.asarray(labels, dtype=np.int64),
        np.asarray(groups, dtype=str),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Root containing fall/ and non_fall/ folders")
    parser.add_argument("--output", type=Path, default=Path("data/processed/pose_sequences.npz"))
    parser.add_argument("--sequence-length", type=int, default=30)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--sample-fps", type=float, default=10.0)
    parser.add_argument("--minimum-valid-fraction", type=float, default=0.7)
    args = parser.parse_args()

    features, labels, groups = collect_dataset(
        args.dataset,
        sequence_length=args.sequence_length,
        stride=args.stride,
        sample_fps=args.sample_fps,
        minimum_valid_fraction=args.minimum_valid_fraction,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        X=features,
        y=labels,
        groups=groups,
        sample_fps=np.asarray(args.sample_fps, dtype=np.float32),
    )
    print(f"Saved {len(labels)} sequences to {args.output}")
    print(f"Class counts: non_fall={np.sum(labels == 0)}, fall={np.sum(labels == 1)}")


if __name__ == "__main__":
    main()
