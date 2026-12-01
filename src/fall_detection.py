"""Real-time fall detection using MediaPipe Pose and OpenCV."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional, Union

import cv2
import mediapipe as mp


class DetectorState(Enum):
    MONITORING = "MONITORING"
    POSSIBLE_FALL = "POSSIBLE FALL"
    FALLEN = "FALL DETECTED"


@dataclass(frozen=True)
class PoseMetrics:
    torso_angle: float
    torso_center_y: float


class FallDetector:
    """Confirm sustained horizontal, low-torso postures as fall events."""

    def __init__(
        self,
        fall_angle: float = 55.0,
        low_torso_y: float = 0.45,
        confirmation_seconds: float = 0.8,
        recovery_seconds: float = 1.5,
    ) -> None:
        if not 0.0 < fall_angle < 90.0:
            raise ValueError("fall_angle must be between 0 and 90 degrees")
        if not 0.0 <= low_torso_y <= 1.0:
            raise ValueError("low_torso_y must be between 0 and 1")
        if confirmation_seconds <= 0.0 or recovery_seconds <= 0.0:
            raise ValueError("confirmation and recovery periods must be positive")

        self.fall_angle = fall_angle
        self.low_torso_y = low_torso_y
        self.confirmation_seconds = confirmation_seconds
        self.recovery_seconds = recovery_seconds
        self.state = DetectorState.MONITORING
        self._candidate_since: Optional[float] = None
        self._upright_since: Optional[float] = None

    def update(
        self,
        metrics: Optional[PoseMetrics],
        now: Optional[float] = None,
    ) -> bool:
        """Update detector state; return True only on the frame a fall is confirmed."""
        timestamp = time.monotonic() if now is None else now
        if metrics is None:
            self._candidate_since = None
            self._upright_since = None
            if self.state is not DetectorState.FALLEN:
                self.state = DetectorState.MONITORING
            return False

        candidate = (
            metrics.torso_angle >= self.fall_angle
            and metrics.torso_center_y >= self.low_torso_y
        )
        upright = metrics.torso_angle < self.fall_angle * 0.65

        if self.state is DetectorState.FALLEN:
            if upright:
                if self._upright_since is None:
                    self._upright_since = timestamp
                elif timestamp - self._upright_since >= self.recovery_seconds:
                    self.state = DetectorState.MONITORING
                    self._candidate_since = None
                    self._upright_since = None
            else:
                self._upright_since = None
            return False

        if not candidate:
            self._candidate_since = None
            self.state = DetectorState.MONITORING
            return False

        if self._candidate_since is None:
            self._candidate_since = timestamp
            self.state = DetectorState.POSSIBLE_FALL
            return False

        if timestamp - self._candidate_since >= self.confirmation_seconds:
            self.state = DetectorState.FALLEN
            self._upright_since = None
            return True

        self.state = DetectorState.POSSIBLE_FALL
        return False


def pose_metrics(pose_landmarks: object) -> Optional[PoseMetrics]:
    """Extract torso angle and vertical midpoint from MediaPipe pose landmarks."""
    landmarks = pose_landmarks.landmark
    pose = mp.solutions.pose
    required = (
        pose.PoseLandmark.LEFT_SHOULDER,
        pose.PoseLandmark.RIGHT_SHOULDER,
        pose.PoseLandmark.LEFT_HIP,
        pose.PoseLandmark.RIGHT_HIP,
    )
    if any(landmarks[index.value].visibility < 0.5 for index in required):
        return None

    left_shoulder = landmarks[pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = landmarks[pose.PoseLandmark.RIGHT_SHOULDER.value]
    left_hip = landmarks[pose.PoseLandmark.LEFT_HIP.value]
    right_hip = landmarks[pose.PoseLandmark.RIGHT_HIP.value]
    shoulder_x = (left_shoulder.x + right_shoulder.x) / 2.0
    shoulder_y = (left_shoulder.y + right_shoulder.y) / 2.0
    hip_x = (left_hip.x + right_hip.x) / 2.0
    hip_y = (left_hip.y + right_hip.y) / 2.0

    delta_x = shoulder_x - hip_x
    delta_y = shoulder_y - hip_y
    angle = math.degrees(math.atan2(abs(delta_x), abs(delta_y)))
    return PoseMetrics(torso_angle=angle, torso_center_y=(shoulder_y + hip_y) / 2.0)


def parse_source(value: str) -> Union[int, str]:
    """Interpret numeric sources as camera indices and other values as paths."""
    try:
        return int(value)
    except ValueError:
        return value


def run(args: argparse.Namespace) -> None:
    source = parse_source(args.source)
    if isinstance(source, str) and not Path(source).is_file():
        raise FileNotFoundError(f"Video source not found: {source}")

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open video source: {args.source}")

    detector = FallDetector(
        fall_angle=args.fall_angle,
        low_torso_y=args.low_torso_y,
        confirmation_seconds=args.confirmation_seconds,
        recovery_seconds=args.recovery_seconds,
    )
    pose = mp.solutions.pose
    try:
        with pose.Pose(
            min_detection_confidence=args.min_confidence,
            min_tracking_confidence=args.min_confidence,
        ) as pose_model:
            while True:
                success, frame = capture.read()
                if not success:
                    break

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose_model.process(rgb_frame)
                metrics = pose_metrics(result.pose_landmarks) if result.pose_landmarks else None
                just_detected = detector.update(metrics)

                if result.pose_landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame,
                        result.pose_landmarks,
                        pose.POSE_CONNECTIONS,
                    )

                color = (0, 0, 255) if detector.state is DetectorState.FALLEN else (0, 220, 0)
                cv2.putText(
                    frame,
                    detector.state.value,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                if metrics is not None:
                    cv2.putText(
                        frame,
                        f"Torso angle: {metrics.torso_angle:.0f} deg",
                        (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

                if just_detected:
                    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Fall detected")

                cv2.imshow("Real-Time Fall Detection", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Real-time pose-based fall detection")
    parser.add_argument("--source", default="0", help="Webcam index or video file path (default: 0)")
    parser.add_argument("--fall-angle", type=float, default=55.0, help="Horizontal torso threshold in degrees")
    parser.add_argument("--low-torso-y", type=float, default=0.45, help="Minimum normalized torso midpoint y-coordinate")
    parser.add_argument("--confirmation-seconds", type=float, default=0.8, help="Seconds a fall candidate must persist")
    parser.add_argument("--recovery-seconds", type=float, default=1.5, help="Upright seconds required to rearm")
    parser.add_argument("--min-confidence", type=float, default=0.5, help="MediaPipe detection and tracking confidence")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
