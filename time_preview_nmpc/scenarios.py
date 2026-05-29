from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .reference import ReferenceConfig, ReferenceTrajectory, build_reference_from_path, integrate_motion_primitives


@dataclass(frozen=True)
class BoxObstacle:
    name: str
    center: tuple[float, float]
    half_size: tuple[float, float]
    yaw: float = 0.0


@dataclass(frozen=True)
class Scenario:
    name: str
    reference: ReferenceTrajectory
    raw_x: np.ndarray
    raw_y: np.ndarray
    raw_yaw: np.ndarray
    raw_gear: np.ndarray
    max_time: float = 45.0
    obstacles: tuple[BoxObstacle, ...] = field(default_factory=tuple)


def available_scenarios() -> list[str]:
    return [
        "s_curve",
        "minimum_radius_u_turn",
        "reverse_bay_parking",
        "parallel_parking",
        "multi_point_turn",
    ]


def build_scenario(name: str, dt: float = 0.05) -> Scenario:
    if name == "s_curve":
        return _build_s_curve(dt)
    if name == "minimum_radius_u_turn":
        return _build_minimum_radius_u_turn(dt)
    if name == "reverse_bay_parking":
        return _build_motion_primitive_scenario(
            name=name,
            start_pose=(-2.30, -1.70, 0.0),
            primitives=[
                (1, 0.55, 0.00),
                (1, 0.85, -0.22),
                (1, 0.85, 0.22),
                (1, 0.45, 0.00),
                (-1, 2.12, 0.70),
                (-1, 1.40, 0.00),
            ],
            cfg=ReferenceConfig(
                dt=dt,
                spatial_ds=0.03,
                nominal_speed=0.60,
                max_speed=0.70,
                min_timing_speed=0.05,
                max_accel=0.80,
                max_decel=0.80,
                max_lateral_accel=0.45,
                max_abs_curvature=1.05,
                max_curvature_rate=3.00,
                s_curve_retime=False,
            ),
        )
    if name == "parallel_parking":
        return _build_motion_primitive_scenario(
            name=name,
            start_pose=(-2.50, -1.945, 0.0),
            primitives=[
                (1, 2.249, 0.00),
                (-1, 1.125, -0.539),
                (-1, 1.101, 0.735),
                (1, 0.842, -0.045),
                (-1, 0.153, 0.029),
            ],
            cfg=ReferenceConfig(
                dt=dt,
                spatial_ds=0.03,
                nominal_speed=0.55,
                max_speed=0.65,
                min_timing_speed=0.05,
                max_accel=0.75,
                max_decel=0.75,
                max_lateral_accel=0.42,
                max_abs_curvature=1.05,
                max_curvature_rate=3.00,
                s_curve_retime=False,
            ),
            obstacles=(
                BoxObstacle("rear_parked_car", (-3.65, -3.05), (0.38, 0.31), 0.0),
                BoxObstacle("front_parked_car", (0.30, -3.05), (0.34, 0.31), 0.0),
                BoxObstacle("inner_curb", (-1.55, -3.48), (1.65, 0.035), 0.0),
            ),
        )
    if name == "multi_point_turn":
        return _build_motion_primitive_scenario(
            name=name,
            start_pose=(-1.45, -0.20, 0.0),
            primitives=[
                (1, 0.35, 0.00),
                (1, 1.35, 0.72),
                (-1, 1.45, -0.78),
                (1, 1.20, 0.70),
                (-1, 0.45, -0.25),
                (1, 0.80, 0.20),
            ],
            cfg=ReferenceConfig(
                dt=dt,
                spatial_ds=0.03,
                nominal_speed=0.55,
                max_speed=0.65,
                min_timing_speed=0.05,
                max_accel=0.75,
                max_decel=0.75,
                max_lateral_accel=0.42,
                max_abs_curvature=1.05,
                max_curvature_rate=3.00,
                s_curve_retime=False,
            ),
        )
    raise ValueError(f"unknown scenario: {name}")


def _build_s_curve(dt: float) -> Scenario:
    length = 12.0
    amplitude = 1.0
    cycles = 1.5
    x = np.linspace(0.0, length, 240)
    y = amplitude * np.sin(2.0 * np.pi * cycles * x / length)
    dy_dx = amplitude * (2.0 * np.pi * cycles / length) * np.cos(2.0 * np.pi * cycles * x / length)
    yaw = np.arctan2(dy_dx, np.ones_like(dy_dx))
    gear = np.ones_like(x, dtype=int)
    cfg = ReferenceConfig(
        dt=dt,
        spatial_ds=0.04,
        nominal_speed=1.00,
        max_speed=1.00,
        min_timing_speed=0.07,
        max_accel=2.00,
        max_decel=2.00,
        max_lateral_accel=0.75,
        max_abs_curvature=1.05,
        max_curvature_rate=3.00,
        s_curve_retime=False,
    )
    ref = build_reference_from_path("s_curve", x, y, yaw, cfg, gear=gear)
    return Scenario("s_curve", ref, x, y, yaw, gear)


def _build_minimum_radius_u_turn(dt: float) -> Scenario:
    radius = 1.65
    primitives = [
        (1, 2.0, 0.0),
        (1, np.pi * radius, 1.0 / radius),
        (1, 2.0, 0.0),
    ]
    cfg = ReferenceConfig(
        dt=dt,
        spatial_ds=0.04,
        nominal_speed=1.00,
        max_speed=1.00,
        min_timing_speed=0.07,
        max_accel=2.00,
        max_decel=2.00,
        max_lateral_accel=0.65,
        max_abs_curvature=1.05,
        max_curvature_rate=3.00,
        s_curve_retime=False,
    )
    return _build_motion_primitive_scenario(
        name="minimum_radius_u_turn",
        start_pose=(-2.0, -radius, 0.0),
        primitives=primitives,
        cfg=cfg,
    )


def _build_motion_primitive_scenario(
    name: str,
    start_pose: tuple[float, float, float],
    primitives: list[tuple[int, float, float]],
    cfg: ReferenceConfig,
    obstacles: tuple[BoxObstacle, ...] = (),
) -> Scenario:
    raw_x, raw_y, raw_yaw, raw_gear = integrate_motion_primitives(start_pose, primitives, ds=cfg.spatial_ds)
    ref = build_reference_from_path(name, raw_x, raw_y, raw_yaw, cfg, gear=raw_gear)
    return Scenario(name, ref, raw_x, raw_y, raw_yaw, raw_gear, obstacles=obstacles)
