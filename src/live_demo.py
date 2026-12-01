"""Run real-time fall classification from a trained pose-sequence model."""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import joblib
import mediapipe as mp
import numpy as np

from src.pose_features import FEATURE_COUNT, VISIBILITY_INDEX, extract_pose_features


def run(
    model_path: Path,
    source: str,
    threshold: Optional[float] = None,
    confirmation_seconds: float = 0.7,
    recovery_seconds: float = 1.5,
) -> None:
    if confirmation_seconds <= 0.0 or recovery_seconds <= 0.0:
        raise ValueError("confirmation and recovery periods must be positive")
    bundle = joblib.load(model_path)
    model = bundle["model"]
    sequence_length = int(bundle["sequence_length"])
    sample_fps = float(bundle.get("sample_fps", 10.0))
    if bundle.get("feature_count") != FEATURE_COUNT:
        raise ValueError("Model feature count does not match the live pose feature extractor")
    positive_threshold = float(
        bundle["positive_threshold"] if threshold is None else threshold
    )
    if not 0.0 < positive_threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1")

    try:
        camera_index = int(source)
        video_source = camera_index
    except ValueError:
        if not Path(source).is_file():
            raise FileNotFoundError(f"Video source not found: {source}")
        video_source = source

    capture = cv2.VideoCapture(video_source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open video source: {source}")

    if sample_fps <= 0.0:
        raise ValueError("Model sample_fps must be positive")

    history = deque(maxlen=sequence_length)
    candidate_since: Optional[float] = None
    upright_since: Optional[float] = None
    fall_confirmed = False
    latest_pose_landmarks = None
    probability = None
    next_sample_time = 0.0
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

                video_time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                is_camera = isinstance(video_source, int)
                now = time.monotonic() if is_camera else video_time
                if now >= next_sample_time:
                    next_sample_time = now + 1.0 / sample_fps
                    result = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    latest_pose_landmarks = result.pose_landmarks
                    features = extract_pose_features(latest_pose_landmarks)
                    history.append(features)
                    probability = None
                    if (
                        len(history) == sequence_length
                        and np.mean(np.asarray(history)[:, VISIBILITY_INDEX] >= 0.25) >= 0.7
                    ):
                        sample = np.asarray(history, dtype=np.float32).reshape(1, -1)
                        probability = float(model.predict_proba(sample)[0, 1])

                    if probability is not None and probability >= positive_threshold:
                        upright_since = None
                        if not fall_confirmed:
                            if candidate_since is None:
                                candidate_since = now
                            elif now - candidate_since >= confirmation_seconds:
                                fall_confirmed = True
                                print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Fall detected")
                    elif probability is not None:
                        candidate_since = None
                        if fall_confirmed and probability < 0.3:
                            if upright_since is None:
                                upright_since = now
                            elif now - upright_since >= recovery_seconds:
                                fall_confirmed = False
                                upright_since = None
                        elif fall_confirmed:
                            upright_since = None
                    else:
                        candidate_since = None
                        if fall_confirmed:
                            upright_since = None

                if fall_confirmed:
                    status, color = "FALL DETECTED", (0, 0, 255)
                elif candidate_since is not None:
                    status, color = "POSSIBLE FALL", (0, 165, 255)
                else:
                    status, color = "MONITORING", (0, 220, 0)
                cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                probability_text = (
                    "Waiting for a clear pose"
                    if probability is None
                    else f"Fall probability: {probability:.2f} ({sample_fps:g} samples/s)"
                )
                cv2.putText(
                    frame,
                    probability_text,
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )
                if latest_pose_landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame, latest_pose_landmarks, pose.POSE_CONNECTIONS
                    )
                cv2.imshow("Trained Fall Classifier", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/fall_detector.joblib"))
    parser.add_argument("--source", default="0", help="Webcam index or video file path")
    parser.add_argument("--threshold", type=float, help="Override the model's fall probability threshold")
    parser.add_argument("--confirmation-seconds", type=float, default=0.7)
    parser.add_argument("--recovery-seconds", type=float, default=1.5)
    args = parser.parse_args()
    if not args.model.is_file():
        raise FileNotFoundError(f"Model not found: {args.model}; train a model first")
    run(
        args.model,
        args.source,
        threshold=args.threshold,
        confirmation_seconds=args.confirmation_seconds,
        recovery_seconds=args.recovery_seconds,
    )


if __name__ == "__main__":
    main()
