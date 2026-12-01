# Real-Time Fall Detection: Pose-Sequence ML Project

An end-to-end research prototype that extracts body-pose sequences from labeled videos, trains a fall classifier, evaluates it on videos held out by source recording, and runs the trained model on a webcam or video. MediaPipe Pose supplies landmarks; a Random Forest classifies short temporal sequences.

> **Safety and research note:** This is a learning/research prototype, not a medical or emergency-response device. The included synthetic smoke-test data is not real human data and its scores are not meaningful evidence of real-world performance. Use a properly licensed, representative dataset, report its limitations, and never rely on this system for safety-critical decisions.

## What is included

- Video-to-pose dataset preparation with labeled `fall` and `non_fall` classes.
- Fixed-length pose sequences sampled at a configurable frame rate.
- Random Forest training and evaluation, including confusion matrix, per-class precision/recall/F1, and ROC AUC.
- Group-independent train/test split by original video to reduce frame/window leakage.
- Real-time webcam/video inference with pose overlay, fall probability, and confirmation/recovery timing.
- A simulation-only active-view planner that navigates around obstacles, selects a clearer viewing point, and reports false alarms, verification time, and resolved uncertain cases.
- A synthetic-data generator to exercise the full pipeline without downloading a dataset.
- Unit tests covering feature extraction, data validation, group splitting, and model inference shapes.

## Setup (Windows PowerShell)

Python 3.10 or later is recommended.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Smoke-test the complete ML pipeline

The generated data is artificial and intended only to verify that preparation, training, evaluation, and inference commands run end-to-end:

```powershell
python -m src.generate_synthetic_dataset
python -m src.train_model --data data/processed/synthetic.npz
```

This writes `models/fall_detector.joblib` and `reports/evaluation.json`. Do not cite synthetic metrics as classifier accuracy.

## Train using real video

Arrange videos by their clip-level label. Put multiple independent recordings in each class; the evaluation requires at least two source videos per class.

```text
data/raw/
  fall/
    fall_video_01.mp4
    fall_video_02.mp4
  non_fall/
    daily_activity_01.mp4
    daily_activity_02.mp4
```

Supported extensions: MP4, AVI, MOV, MKV, and WEBM.

```powershell
python -m src.prepare_dataset --dataset data/raw --output data/processed/pose_sequences.npz
python -m src.train_model --data data/processed/pose_sequences.npz
```

Optional preparation settings:

```powershell
python -m src.prepare_dataset --dataset data/raw --sequence-length 30 --stride 10 --sample-fps 10
```

Each extracted sequence inherits the label of its source clip. For meaningful evaluation, source clips should have reliable labels and enough variation in people, camera viewpoints, backgrounds, and activities. If clips contain long periods unrelated to their assigned event, annotate/crop them first or add event-level annotation support before using them for research. Keep all windows from one source video in the same split; the trainer enforces this.

Training writes a reusable model bundle and a JSON report. The evaluation report lists the exact train/test video groups so the split can be audited. Adjust the test size and random seed with `--test-size` and `--seed`.

## Run the trained model

Train a model first, then start with the default webcam:

```powershell
python -m src.live_demo --model models/fall_detector.joblib --source 0
```

Use another webcam or a video file:

```powershell
python -m src.live_demo --source 1
python -m src.live_demo --source path\to\video.mp4
```

The model's probability threshold defaults to `0.7`. Override it and tune temporal confirmation/recovery periods as needed:

```powershell
python -m src.live_demo --threshold 0.8 --confirmation-seconds 0.7 --recovery-seconds 1.5
```

Press **Q** or **Esc** in the window to stop. Alerts are printed once per confirmed event. Validate thresholds on held-out recordings from your target setup; webcam inference performance depends on lighting, occlusion, camera angle, and the training data.

## Active-view verification simulation

The novel contribution is explored in a **software-only simulator**: an uncertain initial observation triggers a search for a clear, reachable viewpoint. The robot uses a grid-based safe path around furniture, then combines several simulated observations before deciding whether to escalate. No physical robot is controlled.

```powershell
python -m src.active_view_simulation --scenarios 500 --seed 42
```

The report includes accuracy and false-alarm rates for both the active-view policy and a single-view baseline, missed-fall rate, repositioning frequency, fraction of uncertain cases resolved, safe-route availability, route length, and mean verification time. The simulator uses a synthetic probability sensor; these numbers demonstrate the planner and evaluation pipeline only. They are **not** measured model accuracy or evidence of real-world robot performance. Evaluating with a real robot or video-derived observations would require a separately validated simulator/robot interface, additional safety testing, and appropriate consent.

## Tests

```powershell
python -m pytest
```

## Dataset and privacy

This repository does not bundle a human video dataset. Obtain data only from sources whose terms permit your research and intended use. Keep consent, privacy, and dataset licenses in mind; do not commit identifiable videos or generated model files. The `.gitignore` excludes local `data/`, `models/`, and `reports/` artifacts.

## Existing baseline

`src/fall_detection.py` is retained as a simple geometry-based baseline for comparison. The trained temporal-classifier workflow is implemented by `prepare_dataset`, `train_model`, and `live_demo`.
