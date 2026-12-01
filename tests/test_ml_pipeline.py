import math

import numpy as np
import pytest

from src.generate_synthetic_dataset import make_synthetic_data
from src.pose_features import (
    FEATURE_COUNT,
    TORSO_ANGLE_INDEX,
    VISIBILITY_INDEX,
    extract_pose_features,
)
from src.train_model import grouped_holdout, train_and_evaluate


class Landmark:
    def __init__(self, x=0.5, y=0.5, z=0.0, visibility=0.9):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


class Pose:
    def __init__(self, landmarks):
        self.landmark = landmarks


def test_missing_pose_returns_zero_feature_vector():
    features = extract_pose_features(None)

    assert features.shape == (FEATURE_COUNT,)
    assert np.isfinite(features).all()
    assert np.count_nonzero(features) == 0


def test_pose_features_include_torso_geometry_and_visibility():
    landmarks = [Landmark() for _ in range(33)]
    landmarks[11] = Landmark(x=0.6, y=0.3)
    landmarks[12] = Landmark(x=0.6, y=0.3)
    landmarks[23] = Landmark(x=0.5, y=0.6)
    landmarks[24] = Landmark(x=0.5, y=0.6)

    features = extract_pose_features(Pose(landmarks))

    assert features.shape == (FEATURE_COUNT,)
    assert features[TORSO_ANGLE_INDEX] == pytest.approx(
        math.degrees(math.atan2(0.1, 0.3)) / 90.0,
        abs=1e-5,
    )
    assert features[VISIBILITY_INDEX] == pytest.approx(0.9)
    assert np.isfinite(features).all()


def test_invalid_landmark_count_is_rejected():
    with pytest.raises(ValueError, match="Expected 33"):
        extract_pose_features(Pose([Landmark()]))


def test_group_split_keeps_source_videos_disjoint_and_classes_present():
    labels = np.repeat([0, 0, 0, 0, 1, 1, 1, 1], 3)
    groups = np.repeat(
        ["n0", "n1", "n2", "n3", "f0", "f1", "f2", "f3"],
        3,
    )

    train, test = grouped_holdout(labels, groups, random_state=4)

    assert set(groups[train]).isdisjoint(groups[test])
    assert set(labels[train]) == {0, 1}
    assert set(labels[test]) == {0, 1}


def test_group_split_requires_multiple_videos_per_class():
    labels = np.array([0, 0, 1, 1])
    groups = np.array(["n0", "n0", "f0", "f0"])

    with pytest.raises(ValueError, match="at least two distinct source videos"):
        grouped_holdout(labels, groups)


def test_synthetic_dataset_can_train_evaluate_and_predict():
    features, labels, groups = make_synthetic_data(
        videos_per_class=4,
        windows_per_video=2,
        sequence_length=6,
        seed=3,
    )

    bundle, report = train_and_evaluate(
        features,
        labels,
        groups,
        n_estimators=20,
        random_state=3,
    )
    sample = features[:1].reshape(1, -1)

    assert bundle["sequence_length"] == 6
    assert bundle["feature_count"] == FEATURE_COUNT
    assert bundle["model"].predict_proba(sample).shape == (1, 2)
    assert report["test_sequences"] > 0
    assert sum(map(sum, report["confusion_matrix"])) == report["test_sequences"]
    assert report["test_videos"] == len(report["test_source_videos"])
    assert sum(map(sum, report["video_level_confusion_matrix"])) == report["test_videos"]
    assert set(report["train_source_videos"]).isdisjoint(report["test_source_videos"])


@pytest.mark.parametrize(
    "features, labels, groups, message",
    [
        (np.zeros((2, 3)), np.array([0, 1]), np.array(["a", "b"]), "Expected features shaped"),
        (
            np.zeros((2, 2, FEATURE_COUNT)),
            np.array([0]),
            np.array(["a", "b"]),
            "sample counts must match",
        ),
    ],
)
def test_training_rejects_malformed_datasets(features, labels, groups, message):
    with pytest.raises(ValueError, match=message):
        train_and_evaluate(features, labels, groups)
