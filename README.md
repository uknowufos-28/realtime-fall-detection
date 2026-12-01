# Real-Time Fall Detection

A real-time, camera-based fall-detection demo using MediaPipe Pose and OpenCV. It estimates the upper-body orientation from shoulder and hip landmarks, then uses a short confirmation window and recovery state to avoid reporting a fall from a single frame.

> **Scope:** This is an educational prototype, not a medical or emergency-response device. It can miss falls or report false positives. Do not rely on it for personal safety or clinical decisions.

## Features

- Live pose estimation from a webcam or a video file.
- Fall candidate detection from torso orientation and image position.
- Configurable confirmation and recovery periods.
- One console alert per detected event, with an on-screen status overlay.
- Unit tests for fall confirmation and recovery behavior.

## Requirements

- Python 3.10 or later
- A webcam for live camera mode

## Setup

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

Start with the default webcam:

```powershell
python src/fall_detection.py
```

Use another camera index or a video file:

```powershell
python src/fall_detection.py --source 1
python src/fall_detection.py --source path\to\video.mp4
```

Tune detection thresholds:

```powershell
python src/fall_detection.py --fall-angle 55 --confirmation-seconds 0.8 --recovery-seconds 1.5
```

Press **Q** or **Esc** in the video window to exit. A fall is reported only after the torso has remained sufficiently horizontal and low in the frame for the configured confirmation period. The detector rearms after an upright posture is sustained for the recovery period.

## Tests

```powershell
python -m pytest
```

## How it works

MediaPipe Pose supplies shoulder and hip landmarks for each frame. The detector computes the angle of the shoulder-to-hip line relative to vertical and the midpoint's vertical position. A candidate requires both a sufficiently horizontal torso and a sufficiently low torso midpoint. The candidate must persist for the confirmation interval before an event is emitted. After an event, the detector waits for a stable upright posture before rearming.

The thresholds are scene-dependent: camera angle, subject distance, occlusion, and lighting affect landmark quality and the meaning of normalized image position. Validate and adjust them for any demonstration environment.
