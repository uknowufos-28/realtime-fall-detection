"""Simulate safe active-view planning for fall-event verification.

The simulator does not control hardware or process real camera imagery. It models
visibility, robot navigation, and noisy fall probabilities to evaluate the
verification policy reproducibly.
"""

from __future__ import annotations

import argparse
from collections import deque
import heapq
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

Point = Tuple[float, float]
GridPoint = Tuple[int, int]


@dataclass(frozen=True)
class Obstacle:
    min_x: float
    min_y: float
    max_x: float
    max_y: float

    def contains(self, point: Point, margin: float = 0.0) -> bool:
        return (
            self.min_x - margin <= point[0] <= self.max_x + margin
            and self.min_y - margin <= point[1] <= self.max_y + margin
        )


@dataclass(frozen=True)
class SimulationConfig:
    width: float = 10.0
    height: float = 8.0
    resolution: float = 0.25
    robot_radius: float = 0.2
    move_speed: float = 0.4
    reposition_threshold: float = 0.8
    no_fall_threshold: float = 0.2
    verification_threshold: float = 0.65
    verification_views: int = 3
    view_radius: float = 1.5


class ActiveViewPlanner:
    def __init__(self, obstacles: List[Obstacle], config: SimulationConfig):
        if config.resolution <= 0.0 or config.move_speed <= 0.0:
            raise ValueError("resolution and move speed must be positive")
        self.obstacles = obstacles
        self.config = config
        self.max_x = round(config.width / config.resolution)
        self.max_y = round(config.height / config.resolution)

    def _to_grid(self, point: Point) -> GridPoint:
        return (
            round(point[0] / self.config.resolution),
            round(point[1] / self.config.resolution),
        )

    def _to_world(self, point: GridPoint) -> Point:
        return (
            point[0] * self.config.resolution,
            point[1] * self.config.resolution,
        )

    def _is_free(self, point: GridPoint) -> bool:
        if not (0 <= point[0] <= self.max_x and 0 <= point[1] <= self.max_y):
            return False
        world_point = self._to_world(point)
        return not any(
            obstacle.contains(world_point, margin=self.config.robot_radius)
            for obstacle in self.obstacles
        )

    def _line_of_sight(self, start: Point, end: Point) -> bool:
        distance = math.dist(start, end)
        steps = max(1, math.ceil(distance / (self.config.resolution / 4)))
        for index in range(1, steps):
            fraction = index / steps
            point = (
                start[0] + (end[0] - start[0]) * fraction,
                start[1] + (end[1] - start[1]) * fraction,
            )
            if any(obstacle.contains(point) for obstacle in self.obstacles):
                return False
        return True

    def plan_path(self, start: Point, goal: Point) -> Optional[List[Point]]:
        start_grid, goal_grid = self._to_grid(start), self._to_grid(goal)
        if not self._is_free(start_grid) or not self._is_free(goal_grid):
            return None

        queue = [(0.0, start_grid)]
        came_from: Dict[GridPoint, Optional[GridPoint]] = {start_grid: None}
        cost_so_far = {start_grid: 0.0}
        neighbors = ((1, 0), (-1, 0), (0, 1), (0, -1))
        while queue:
            _, current = heapq.heappop(queue)
            if current == goal_grid:
                path = []
                cursor: Optional[GridPoint] = current
                while cursor is not None:
                    path.append(self._to_world(cursor))
                    cursor = came_from[cursor]
                return list(reversed(path))

            for dx, dy in neighbors:
                neighbor = (current[0] + dx, current[1] + dy)
                if not self._is_free(neighbor):
                    continue
                next_cost = cost_so_far[current] + self.config.resolution
                if next_cost >= cost_so_far.get(neighbor, math.inf):
                    continue
                cost_so_far[neighbor] = next_cost
                came_from[neighbor] = current
                heuristic = math.dist(self._to_world(neighbor), self._to_world(goal_grid))
                heapq.heappush(queue, (next_cost + heuristic, neighbor))
        return None

    def choose_viewpoint(
        self,
        robot_position: Point,
        person_position: Point,
    ) -> Optional[Tuple[Point, List[Point]]]:
        candidates = []
        for index in range(32):
            angle = 2.0 * math.pi * index / 32
            candidate = (
                person_position[0] + self.config.view_radius * math.cos(angle),
                person_position[1] + self.config.view_radius * math.sin(angle),
            )
            grid_candidate = self._to_grid(candidate)
            viewpoint = self._to_world(grid_candidate)
            if not self._is_free(grid_candidate):
                continue
            if not self._line_of_sight(viewpoint, person_position):
                continue
            candidates.append((grid_candidate, viewpoint))
        if not candidates:
            return None

        start_grid = self._to_grid(robot_position)
        if not self._is_free(start_grid):
            return None
        came_from: Dict[GridPoint, Optional[GridPoint]] = {start_grid: None}
        distances = {start_grid: 0}
        queue = deque([start_grid])
        while queue:
            current = queue.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                neighbor = (current[0] + dx, current[1] + dy)
                if neighbor in came_from or not self._is_free(neighbor):
                    continue
                came_from[neighbor] = current
                distances[neighbor] = distances[current] + 1
                queue.append(neighbor)

        reachable = [candidate for candidate in candidates if candidate[0] in came_from]
        if not reachable:
            return None
        goal_grid, viewpoint = min(reachable, key=lambda item: distances[item[0]])
        path: List[Point] = []
        cursor: Optional[GridPoint] = goal_grid
        while cursor is not None:
            path.append(self._to_world(cursor))
            cursor = came_from[cursor]
        path.reverse()
        return viewpoint, path


def simulate_scenarios(
    scenarios: int = 200,
    seed: int = 42,
    config: SimulationConfig = SimulationConfig(),
) -> Dict[str, object]:
    if scenarios < 1:
        raise ValueError("scenarios must be positive")
    if not 0.0 < config.no_fall_threshold < config.reposition_threshold < 1.0:
        raise ValueError("thresholds must satisfy 0 < no_fall < reposition < 1")
    if not 0.0 < config.verification_threshold < 1.0:
        raise ValueError("verification threshold must be between 0 and 1")
    if config.verification_views < 1:
        raise ValueError("verification_views must be positive")

    rng = np.random.default_rng(seed)
    obstacles = [
        Obstacle(min_x=5.2, min_y=2.5, max_x=5.7, max_y=5.5),
        Obstacle(min_x=3.0, min_y=0.8, max_x=4.2, max_y=1.8),
    ]
    planner = ActiveViewPlanner(obstacles, config)
    robot_start, person_position = (2.0, 4.0), (7.0, 4.0)
    initially_visible = planner._line_of_sight(robot_start, person_position)

    true_falls = rng.integers(0, 2, size=scenarios)
    fall_predictions = []
    single_view_predictions = []
    repositioned = 0
    resolved_after_reposition = 0
    verification_times = []
    safe_routes = 0
    route_lengths = []

    for true_fall in true_falls:
        # A blocked view has poor evidence for either class. These probabilities
        # are a simulator sensor model, not predictions from a trained vision model.
        initial_mean = (0.45 if true_fall else 0.1) + (0.5 if initially_visible else 0.15)
        initial_probability = float(np.clip(rng.normal(initial_mean, 0.07), 0.0, 1.0))
        single_view_predictions.append(
            int(initial_probability >= config.verification_threshold)
        )

        if initial_probability >= config.reposition_threshold:
            fall_predictions.append(1)
            continue
        if initial_probability <= config.no_fall_threshold:
            fall_predictions.append(0)
            continue

        repositioned += 1
        plan = planner.choose_viewpoint(robot_start, person_position)
        if plan is None:
            # No safe path/view means no escalation from uncertain evidence.
            fall_predictions.append(0)
            continue

        viewpoint, path = plan
        safe_routes += 1
        path_length = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        route_lengths.append(path_length)
        verification_times.append(path_length / config.move_speed + 2.0)

        clear_view = planner._line_of_sight(viewpoint, person_position)
        view_quality = 1.0 if clear_view else 0.15
        class_mean = (0.45 if true_fall else 0.1) + 0.5 * view_quality
        probabilities = np.clip(
            rng.normal(class_mean, 0.07, size=config.verification_views),
            0.0,
            1.0,
        )
        verified_probability = float(np.mean(probabilities))
        prediction = int(verified_probability >= config.verification_threshold)
        fall_predictions.append(prediction)
        if prediction == int(true_fall):
            resolved_after_reposition += 1

    targets = true_falls.astype(np.int64)
    predictions = np.asarray(fall_predictions, dtype=np.int64)
    single_view = np.asarray(single_view_predictions, dtype=np.int64)
    true_positive = int(np.sum((targets == 1) & (predictions == 1)))
    false_positive = int(np.sum((targets == 0) & (predictions == 1)))
    true_negative = int(np.sum((targets == 0) & (predictions == 0)))
    false_negative = int(np.sum((targets == 1) & (predictions == 0)))
    single_view_false_positive = int(np.sum((targets == 0) & (single_view == 1)))
    fall_count = int(np.sum(targets == 1))
    non_fall_count = scenarios - fall_count
    return {
        "simulation_only": True,
        "scenarios": scenarios,
        "seed": seed,
        "initial_view_occluded": not initially_visible,
        "repositioned_scenarios": repositioned,
        "safe_routes_found": safe_routes,
        "reposition_resolved_fraction": (
            resolved_after_reposition / repositioned if repositioned else 0.0
        ),
        "mean_verification_seconds": (
            float(np.mean(verification_times)) if verification_times else 0.0
        ),
        "mean_route_length_m": float(np.mean(route_lengths)) if route_lengths else 0.0,
        "accuracy": float(np.mean(targets == predictions)),
        "false_alarm_rate": false_positive / non_fall_count if non_fall_count else 0.0,
        "missed_fall_rate": false_negative / fall_count if fall_count else 0.0,
        "confusion_matrix": [[true_negative, false_positive], [false_negative, true_positive]],
        "single_view_baseline_accuracy": float(np.mean(targets == single_view)),
        "single_view_baseline_false_alarm_rate": (
            single_view_false_positive / non_fall_count if non_fall_count else 0.0
        ),
        "sensor_model": (
            "Synthetic class-conditioned probability with visibility-dependent noise; "
            "not a trained vision detector or real-world performance estimate."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("reports/active_view_simulation.json"))
    args = parser.parse_args()
    report = simulate_scenarios(args.scenarios, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved simulation report: {args.output}")


if __name__ == "__main__":
    main()
