import pytest

from src.fall_detection import DetectorState, FallDetector, PoseMetrics


def fallen_posture():
    return PoseMetrics(torso_angle=70.0, torso_center_y=0.7)


def upright_posture():
    return PoseMetrics(torso_angle=10.0, torso_center_y=0.4)


def test_fall_requires_sustained_candidate_and_emits_once():
    detector = FallDetector(confirmation_seconds=0.8)

    assert not detector.update(fallen_posture(), now=0.0)
    assert detector.state is DetectorState.POSSIBLE_FALL
    assert not detector.update(fallen_posture(), now=0.79)
    assert detector.update(fallen_posture(), now=0.8)
    assert detector.state is DetectorState.FALLEN
    assert not detector.update(fallen_posture(), now=1.0)


def test_upright_posture_during_confirmation_cancels_candidate():
    detector = FallDetector(confirmation_seconds=0.8)

    assert not detector.update(fallen_posture(), now=0.0)
    assert not detector.update(upright_posture(), now=0.4)
    assert detector.state is DetectorState.MONITORING
    assert not detector.update(fallen_posture(), now=0.5)
    assert not detector.update(fallen_posture(), now=1.0)
    assert detector.update(fallen_posture(), now=1.3)


def test_fall_requires_torso_to_be_low_in_frame():
    detector = FallDetector(confirmation_seconds=0.2)
    high_horizontal_posture = PoseMetrics(torso_angle=75.0, torso_center_y=0.3)

    assert not detector.update(high_horizontal_posture, now=0.0)
    assert detector.state is DetectorState.MONITORING
    assert not detector.update(high_horizontal_posture, now=1.0)


def test_missing_pose_cancels_candidate_but_preserves_fallen_state():
    detector = FallDetector(confirmation_seconds=0.2, recovery_seconds=0.5)
    detector.update(fallen_posture(), now=0.0)
    assert detector.update(fallen_posture(), now=0.2)

    assert not detector.update(None, now=0.3)
    assert detector.state is DetectorState.FALLEN
    assert not detector.update(upright_posture(), now=0.4)
    assert not detector.update(upright_posture(), now=0.9)
    assert detector.state is DetectorState.MONITORING


@pytest.mark.parametrize(
    "options",
    [
        {"fall_angle": 0.0},
        {"fall_angle": 90.0},
        {"low_torso_y": -0.1},
        {"low_torso_y": 1.1},
        {"confirmation_seconds": 0.0},
        {"recovery_seconds": -1.0},
    ],
)
def test_rejects_invalid_configuration(options):
    with pytest.raises(ValueError):
        FallDetector(**options)
