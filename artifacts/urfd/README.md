# URFD trained artifacts

This directory contains pose features extracted from the UR Fall Detection
Dataset (URFD), a trained classifier, and its held-out evaluation report.

## Attribution and terms

The source dataset is provided by Bogdan Kwolek and Michal Kepski and is
licensed under **CC BY-NC-SA 4.0** for non-commercial academic use. These
derived pose sequences and the model trained from them are shared under the
same terms. Do not use or redistribute them commercially without permission
from the dataset authors. The original video clips are deliberately not
included in this repository.

Please cite:

> Bogdan Kwolek and Michal Kepski, “Human fall detection on embedded platform
> using depth maps and wireless accelerometer,” *Computer Methods and Programs
> in Biomedicine*, 117(3), 489–501, 2014.
> https://doi.org/10.1016/j.cmpb.2014.09.005

Official dataset page and license:  
https://fenix.ur.edu.pl/~mkepski/ds/uf.html

## Files

- `pose_sequences.npz`: 351 sequences of 20 frames, 137 pose features per
  frame, labels, and source-video group identifiers.
- `urfd_fall_detector.joblib`: Random Forest model bundle for live inference.
- `evaluation.json`: clip-grouped held-out metrics and exact source-video split.
- `demo/fall-02-detected.mp4`: rendered output from a held-out fall clip; peak
  fall probability 0.763 and event confirmed.
- `demo/adl-10-no-fall.mp4`: rendered output from a held-out daily activity
  clip; peak fall probability 0.458 and no event confirmed.

The MP4 examples are annotated results rendered from the official URFD video
clips, not original/unmodified clips. They were evaluated with the published
model, sampling at 10 fps and using a 0.5 probability threshold and 0.7-second
confirmation period. Source clips and their class labels were part of the
held-out set; inspect `evaluation.json` for the split and video-level results.
The text overlay contains dataset attribution and the CC BY-NC-SA 4.0 notice.

Metrics are from a single split of a small, controlled dataset. This model is a
research prototype, not a safety device or clinically validated system.
