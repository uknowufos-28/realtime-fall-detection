"""Generate clearly synthetic pose sequences to smoke-test the ML pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.pose_features import FEATURE_COUNT, TORSO_ANGLE_INDEX, VISIBILITY_INDEX


def make_synthetic_data(
    videos_per_class: int = 8,
    windows_per_video: int = 8,
    sequence_length: int = 30,
    seed: int = 42,
):
    if videos_per_class < 2 or windows_per_video < 1 or sequence_length < 2:
        raise ValueError("Need >=2 videos per class, >=1 window per video, and >=2 frames")
    rng = np.random.default_rng(seed)
    features = []
    labels = []
    groups = []

    for label, class_name in ((0, "non_fall"), (1, "fall")):
        for video_index in range(videos_per_class):
            group = f"synthetic/{class_name}_{video_index:03d}.mp4"
            for _ in range(windows_per_video):
                sequence = rng.normal(0.0, 0.015, size=(sequence_length, FEATURE_COUNT)).astype(np.float32)
                sequence[:, 3::4] = 0.9
                sequence[:, VISIBILITY_INDEX] = 0.9
                if label == 0:
                    angle = rng.uniform(0.04, 0.3)
                    center_y = rng.uniform(0.25, 0.62)
                    hip_y = min(center_y + 0.1, 0.85)
                    sequence[:, TORSO_ANGLE_INDEX] += angle
                    sequence[:, TORSO_ANGLE_INDEX + 1] += center_y
                    sequence[:, TORSO_ANGLE_INDEX + 2] += rng.uniform(0.2, 0.4)
                    sequence[:, TORSO_ANGLE_INDEX + 3] += hip_y
                else:
                    transition = max(1, sequence_length // 4)
                    progress = np.linspace(0.0, 1.0, transition, dtype=np.float32)
                    angles = np.concatenate(
                        [np.full(sequence_length - transition, 0.82), 0.1 + 0.72 * progress]
                    )
                    centers = np.concatenate(
                        [np.full(sequence_length - transition, 0.78), 0.4 + 0.38 * progress]
                    )
                    sequence[:, TORSO_ANGLE_INDEX] += angles + rng.normal(0, 0.025, sequence_length)
                    sequence[:, TORSO_ANGLE_INDEX + 1] += centers
                    sequence[:, TORSO_ANGLE_INDEX + 2] += 0.3
                    sequence[:, TORSO_ANGLE_INDEX + 3] += 0.86
                features.append(sequence)
                labels.append(label)
                groups.append(group)

    return (
        np.stack(features),
        np.asarray(labels, dtype=np.int64),
        np.asarray(groups, dtype=str),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/processed/synthetic.npz"))
    parser.add_argument("--videos-per-class", type=int, default=8)
    parser.add_argument("--windows-per-video", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    features, labels, groups = make_synthetic_data(
        args.videos_per_class,
        args.windows_per_video,
        args.sequence_length,
        args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        X=features,
        y=labels,
        groups=groups,
        sample_fps=np.asarray(10.0, dtype=np.float32),
    )
    print(
        f"Saved {len(labels)} SYNTHETIC sequences to {args.output}; "
        f"do not use synthetic results as real-world accuracy"
    )


if __name__ == "__main__":
    main()
