"""Shared fixed-size feature extraction for MediaPipe Pose landmarks."""

from __future__ import annotations

import math
from math import atan2, degrees
from typing import Optional

import numpy as np

LANDMARK_COUNT = 33
FEATURES_PER_LANDMARK = 4
GLOBAL_FEATURE_COUNT = 5
FEATURE_COUNT = LANDMARK_COUNT * FEATURES_PER_LANDMARK + GLOBAL_FEATURE_COUNT
TORSO_ANGLE_INDEX = LANDMARK_COUNT * FEATURES_PER_LANDMARK
VISIBILITY_INDEX = FEATURE_COUNT - 1


def extract_pose_features(pose_landmarks: Optional[object]) -> np.ndarray:
    """Return 33 (x, y, z, visibility) landmark tuples and five torso features."""
    features = np.zeros(FEATURE_COUNT, dtype=np.float32)
    if pose_landmarks is None:
        return features

    landmarks = pose_landmarks.landmark
    if len(landmarks) != LANDMARK_COUNT:
        raise ValueError(f"Expected {LANDMARK_COUNT} pose landmarks, got {len(landmarks)}")

    for index, landmark in enumerate(landmarks):
        values = (landmark.x, landmark.y, landmark.z, landmark.visibility)
        if not all(math.isfinite(value) for value in values):
            continue
        start = index * FEATURES_PER_LANDMARK
        features[start : start + FEATURES_PER_LANDMARK] = values

    left_shoulder, right_shoulder, left_hip, right_hip = (
        landmarks[11],
        landmarks[12],
        landmarks[23],
        landmarks[24],
    )
    visibility = min(
        left_shoulder.visibility,
        right_shoulder.visibility,
        left_hip.visibility,
        right_hip.visibility,
    )
    if visibility < 0.25:
        return features

    shoulder_x = (left_shoulder.x + right_shoulder.x) / 2.0
    shoulder_y = (left_shoulder.y + right_shoulder.y) / 2.0
    hip_x = (left_hip.x + right_hip.x) / 2.0
    hip_y = (left_hip.y + right_hip.y) / 2.0
    torso_angle = degrees(
        atan2(abs(shoulder_x - hip_x), abs(shoulder_y - hip_y))
    )
    torso_length = math.hypot(shoulder_x - hip_x, shoulder_y - hip_y)
    features[TORSO_ANGLE_INDEX:] = (
        torso_angle / 90.0,
        (shoulder_y + hip_y) / 2.0,
        torso_length,
        hip_y,
        visibility,
    )
    return features
