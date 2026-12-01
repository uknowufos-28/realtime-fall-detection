import math

import pytest

from src.active_view_simulation import (
    ActiveViewPlanner,
    Obstacle,
    SimulationConfig,
    simulate_scenarios,
)


def test_planner_routes_around_obstacle_to_visible_viewpoint():
    obstacle = Obstacle(4.5, 1.0, 5.0, 5.5)
    planner = ActiveViewPlanner([obstacle], SimulationConfig())

    plan = planner.choose_viewpoint((2.0, 4.0), (7.0, 4.0))

    assert plan is not None
    viewpoint, path = plan
    assert len(path) > 2
    assert planner._line_of_sight(viewpoint, (7.0, 4.0))
    assert all(
        not obstacle.contains(point, margin=planner.config.robot_radius)
        for point in path
    )
    assert math.dist(viewpoint, (7.0, 4.0)) == pytest.approx(
        planner.config.view_radius, abs=planner.config.resolution
    )


def test_simulation_is_reproducible_and_reports_requested_metrics():
    first = simulate_scenarios(scenarios=40, seed=7)
    second = simulate_scenarios(scenarios=40, seed=7)

    assert first == second
    assert first["simulation_only"] is True
    assert first["initial_view_occluded"] is True
    assert first["scenarios"] == 40
    assert first["repositioned_scenarios"] > 0
    assert first["safe_routes_found"] <= first["repositioned_scenarios"]
    assert 0.0 <= first["accuracy"] <= 1.0
    assert 0.0 <= first["false_alarm_rate"] <= 1.0
    assert 0.0 <= first["missed_fall_rate"] <= 1.0
    assert 0.0 <= first["single_view_baseline_accuracy"] <= 1.0
    assert 0.0 <= first["single_view_baseline_false_alarm_rate"] <= 1.0
    assert first["mean_verification_seconds"] > 0.0
    assert "not a trained vision detector" in first["sensor_model"]


def test_simulation_rejects_invalid_scenario_count():
    with pytest.raises(ValueError, match="scenarios must be positive"):
        simulate_scenarios(scenarios=0)
