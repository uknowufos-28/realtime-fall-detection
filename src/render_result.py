"""Render an offline, annotated model-inference result from a video clip."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import joblib
import mediapipe as mp
import numpy as np

from src.pose_features import FEATURE_COUNT, VISIBILITY_INDEX, extract_pose_features


def render_result(
    source: Path,
    model_path: Path,
    output: Path,
    confirmation_seconds: float = 0.7,
    recovery_seconds: float = 1.5,
) -> dict[str, object]:
    if confirmation_seconds <= 0.0 or recovery_seconds <= 0.0:
        raise ValueError("confirmation and recovery periods must be positive")
    if not source.is_file():
        raise FileNotFoundError(f"Video source not found: {source}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    bundle = joblib.load(model_path)
    if bundle.get("feature_count") != FEATURE_COUNT:
        raise ValueError("Model feature count does not match the pose feature extractor")
    model = bundle["model"]
    sequence_length = int(bundle["sequence_length"])
    sample_fps = float(bundle.get("sample_fps", 10.0))
    threshold = float(bundle.get("positive_threshold", 0.5))
    if sample_fps <= 0.0 or not 0.0 < threshold < 1.0:
        raise ValueError("Model sampling rate and fall threshold must be valid")

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open video source: {source}")
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(source_fps) or source_fps <= 0.0:
        capture.release()
        raise RuntimeError(f"Could not read a valid frame rate from: {source}")

    output.parent.mkdir(parents=True, exist_ok=True)
    writer: Optional[cv2.VideoWriter] = None
    history = deque(maxlen=sequence_length)
    latest_landmarks = None
    probability: Optional[float] = None
    candidate_since: Optional[float] = None
    upright_since: Optional[float] = None
    fall_confirmed = False
    max_probability = 0.0
    frame_index = 0
    sampled_frames = 0
    next_sample_time = 0.0
    next_log_time = 0.0
    pose = mp.solutions.pose

    try:
        with pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose_model:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                timestamp = frame_index / source_fps
                frame_index += 1
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(output),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        source_fps,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not create output video: {output}")

                if timestamp + 1e-9 >= next_sample_time:
                    next_sample_time = timestamp + 1.0 / sample_fps
                    result = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    latest_landmarks = result.pose_landmarks
                    history.append(extract_pose_features(latest_landmarks))
                    sampled_frames += 1
                    probability = None
                    if (
                        len(history) == sequence_length
                        and np.mean(np.asarray(history)[:, VISIBILITY_INDEX] >= 0.25) >= 0.7
                    ):
                        sample = np.asarray(history, dtype=np.float32).reshape(1, -1)
                        probability = float(model.predict_proba(sample)[0, 1])
                        max_probability = max(max_probability, probability)

                    if probability is not None and probability >= threshold:
                        upright_since = None
                        if not fall_confirmed:
                            if candidate_since is None:
                                candidate_since = timestamp
                            elif timestamp - candidate_since >= confirmation_seconds:
                                fall_confirmed = True
                    elif probability is not None:
                        candidate_since = None
                        if fall_confirmed and probability < 0.3:
                            if upright_since is None:
                                upright_since = timestamp
                            elif timestamp - upright_since >= recovery_seconds:
                                fall_confirmed = False
                                upright_since = None
                        elif fall_confirmed:
                            upright_since = None
                    else:
                        candidate_since = None
                        if fall_confirmed:
                            upright_since = None

                    if timestamp >= next_log_time:
                        print(
                            f"{timestamp:6.2f}s: "
                            f"probability={'--' if probability is None else f'{probability:.3f}'}, "
                            f"status={'FALL DETECTED' if fall_confirmed else 'MONITORING'}"
                        )
                        next_log_time = timestamp + 2.0

                if fall_confirmed:
                    status, color = "FALL DETECTED", (0, 0, 255)
                elif candidate_since is not None:
                    status, color = "POSSIBLE FALL", (0, 165, 255)
                else:
                    status, color = "MONITORING", (0, 220, 0)

                cv2.rectangle(frame, (0, 0), (frame.shape[1], 92), (20, 20, 20), -1)
                cv2.putText(frame, status, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
                probability_text = (
                    "Waiting for a clear pose"
                    if probability is None
                    else f"Fall probability: {probability:.2f}"
                )
                cv2.putText(
                    frame,
                    probability_text,
                    (16, 67),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                )
                if latest_landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame, latest_landmarks, pose.POSE_CONNECTIONS
                    )

                footer = (
                    f"URFD research demo | {source.name} | CC BY-NC-SA 4.0 | "
                    "Not for safety use"
                )
                cv2.putText(
                    frame,
                    footer,
                    (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (255, 255, 255),
                    1,
                )
                writer.write(frame)
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if writer is None or frame_index == 0:
        raise RuntimeError(f"No frames were rendered from {source}")

    summary = {
        "source": source.name,
        "output": str(output),
        "source_fps": float(source_fps),
        "sample_fps": sample_fps,
        "frames": frame_index,
        "sampled_frames": sampled_frames,
        "duration_seconds": frame_index / source_fps,
        "max_fall_probability": max_probability,
        "fall_confirmed": fall_confirmed,
        "confirmation_seconds": confirmation_seconds,
        "threshold": threshold,
    }
    print(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Input video clip")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("artifacts/urfd/urfd_fall_detector.joblib"),
    )
    parser.add_argument("--output", type=Path, required=True, help="Annotated MP4 output path")
    parser.add_argument("--confirmation-seconds", type=float, default=0.7)
    parser.add_argument("--recovery-seconds", type=float, default=1.5)
    args = parser.parse_args()
    render_result(
        args.source,
        args.model,
        args.output,
        confirmation_seconds=args.confirmation_seconds,
        recovery_seconds=args.recovery_seconds,
    )


if __name__ == "__main__":
    main()
