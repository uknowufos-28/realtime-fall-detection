"""Train and evaluate a group-split fall classifier from pose sequences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from src.pose_features import FEATURE_COUNT


def grouped_holdout(
    labels: np.ndarray,
    groups: np.ndarray,
    test_size: float = 0.25,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    if labels.ndim != 1 or groups.ndim != 1 or len(labels) != len(groups):
        raise ValueError("labels and groups must be one-dimensional arrays of equal length")
    classes = np.unique(labels)
    if not np.array_equal(classes, np.array([0, 1])):
        raise ValueError("Training data must contain both non_fall (0) and fall (1) labels")
    unique_groups, group_indices = np.unique(groups, return_inverse=True)
    group_labels = np.empty(len(unique_groups), dtype=np.int64)
    for group_index, group in enumerate(unique_groups):
        group_targets = np.unique(labels[group_indices == group_index])
        if len(group_targets) != 1:
            raise ValueError(f"Source group {group!r} contains conflicting labels")
        group_labels[group_index] = group_targets[0]
    if min(np.sum(group_labels == 0), np.sum(group_labels == 1)) < 2:
        raise ValueError("Need at least two distinct source videos for each class to evaluate")

    splitter = GroupShuffleSplit(n_splits=100, test_size=test_size, random_state=random_state)
    for train_groups, test_groups in splitter.split(unique_groups, group_labels, unique_groups):
        train_labels = group_labels[train_groups]
        test_labels = group_labels[test_groups]
        if len(np.unique(train_labels)) == 2 and len(np.unique(test_labels)) == 2:
            train_mask = np.isin(group_indices, train_groups)
            test_mask = np.isin(group_indices, test_groups)
            return np.flatnonzero(train_mask), np.flatnonzero(test_mask)
    raise ValueError(
        "Could not create a group-independent split containing both classes; "
        "add videos to each class or adjust the test size"
    )


def train_and_evaluate(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    test_size: float = 0.25,
    random_state: int = 42,
    n_estimators: int = 200,
    sample_fps: float = 10.0,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    if features.ndim != 3 or features.shape[2] != FEATURE_COUNT:
        raise ValueError(f"Expected features shaped (samples, frames, {FEATURE_COUNT})")
    if len(features) != len(labels) or len(labels) != len(groups):
        raise ValueError("Feature, label, and group sample counts must match")
    if features.shape[1] < 2:
        raise ValueError("Each sequence must contain at least two frames")
    if sample_fps <= 0.0:
        raise ValueError("sample_fps must be positive")
    if not np.isfinite(features).all():
        raise ValueError("Features contain NaN or infinite values")

    train_indices, test_indices = grouped_holdout(labels, groups, test_size, random_state)
    x_train = features[train_indices].reshape(len(train_indices), -1)
    x_test = features[test_indices].reshape(len(test_indices), -1)
    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=random_state,
    )
    classifier.fit(x_train, labels[train_indices])
    predictions = classifier.predict(x_test)
    probabilities = classifier.predict_proba(x_test)[:, 1]
    test_groups = groups[test_indices]
    event_groups = np.unique(test_groups)
    event_labels = np.asarray(
        [labels[test_indices][test_groups == group][0] for group in event_groups],
        dtype=np.int64,
    )
    event_probabilities = np.asarray(
        [np.max(probabilities[test_groups == group]) for group in event_groups],
        dtype=np.float64,
    )
    positive_threshold = 0.5
    event_predictions = (event_probabilities >= positive_threshold).astype(np.int64)

    report: Dict[str, object] = {
        "test_sequences": int(len(test_indices)),
        "train_source_videos": sorted(np.unique(groups[train_indices]).tolist()),
        "test_source_videos": sorted(np.unique(groups[test_indices]).tolist()),
        "confusion_matrix": confusion_matrix(labels[test_indices], predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            labels[test_indices],
            predictions,
            labels=[0, 1],
            target_names=["non_fall", "fall"],
            output_dict=True,
            zero_division=0,
        ),
        "roc_auc": float(roc_auc_score(labels[test_indices], probabilities)),
        "test_videos": int(len(event_groups)),
        "video_level_aggregation": "maximum fall probability across each source video",
        "video_level_decision_threshold": positive_threshold,
        "video_level_confusion_matrix": confusion_matrix(
            event_labels, event_predictions, labels=[0, 1]
        ).tolist(),
        "video_level_classification_report": classification_report(
            event_labels,
            event_predictions,
            labels=[0, 1],
            target_names=["non_fall", "fall"],
            output_dict=True,
            zero_division=0,
        ),
        "video_level_roc_auc": float(roc_auc_score(event_labels, event_probabilities)),
    }
    bundle: Dict[str, object] = {
        "model": classifier,
        "sequence_length": int(features.shape[1]),
        "feature_count": FEATURE_COUNT,
        "sample_fps": float(sample_fps),
        "classes": {"non_fall": 0, "fall": 1},
        "positive_threshold": positive_threshold,
    }
    return bundle, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="NPZ created by prepare_dataset")
    parser.add_argument("--model-out", type=Path, default=Path("models/fall_detector.joblib"))
    parser.add_argument("--report-out", type=Path, default=Path("reports/evaluation.json"))
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trees", type=int, default=200)
    args = parser.parse_args()
    if not 0.0 < args.test_size < 1.0:
        parser.error("--test-size must be between 0 and 1")
    if args.trees < 1:
        parser.error("--trees must be positive")

    with np.load(args.data, allow_pickle=False) as data:
        features, labels, groups = data["X"], data["y"], data["groups"]
        sample_fps = float(data["sample_fps"].item()) if "sample_fps" in data else 10.0
    bundle, report = train_and_evaluate(
        features,
        labels,
        groups,
        test_size=args.test_size,
        random_state=args.seed,
        n_estimators=args.trees,
        sample_fps=sample_fps,
    )
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.model_out)
    args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved model: {args.model_out}")
    print(f"Saved evaluation: {args.report_out}")


if __name__ == "__main__":
    main()
