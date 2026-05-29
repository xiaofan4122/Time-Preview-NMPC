from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from .math_utils import interp_angle, wrap_angle, wrap_angle_scalar


@dataclass(frozen=True)
class ReferenceConfig:
    dt: float = 0.05
    spatial_ds: float = 0.04
    nominal_speed: float = 0.65
    max_speed: float = 0.75
    min_timing_speed: float = 0.05
    max_accel: float = 0.8
    max_decel: float = 0.8
    max_lateral_accel: float = 0.45
    max_abs_curvature: float = 1.05
    max_curvature_rate: float = 3.0
    s_curve_retime: bool = True
    max_jerk_for_smoothing: float = 2.5
    insert_cusp_curvature_bridge: bool = True


@dataclass(frozen=True)
class ReferenceSample:
    time: float
    x: float
    y: float
    yaw: float
    v: float
    kappa: float
    gear: int
    segment: int


@dataclass
class ReferenceTrajectory:
    name: str
    time: np.ndarray
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    v: np.ndarray
    kappa: np.ndarray
    gear: np.ndarray
    segment: np.ndarray

    @property
    def duration(self) -> float:
        return float(self.time[-1])

    @property
    def final_pose(self) -> tuple[float, float, float]:
        return float(self.x[-1]), float(self.y[-1]), float(self.yaw[-1])

    @property
    def a(self) -> np.ndarray:
        return _derivative(self.time, self.v)

    @property
    def jerk(self) -> np.ndarray:
        return _derivative(self.time, self.a)

    @property
    def kappa_dot(self) -> np.ndarray:
        return _derivative(self.time, self.kappa)

    @property
    def kappa_ddot(self) -> np.ndarray:
        return _derivative(self.time, self.kappa_dot)

    def segment_start_index(self, segment_id: int) -> int:
        idx = np.flatnonzero(self.segment == int(segment_id))
        if idx.size == 0:
            raise ValueError(f"unknown segment: {segment_id}")
        return int(idx[0])

    def segment_end_index(self, segment_id: int) -> int:
        idx = np.flatnonzero(self.segment == int(segment_id))
        if idx.size == 0:
            raise ValueError(f"unknown segment: {segment_id}")
        return int(idx[-1])

    def segment_end_time(self, segment_id: int) -> float:
        return float(self.time[self.segment_end_index(segment_id)])

    def sample_index(self, index: int) -> ReferenceSample:
        i = int(np.clip(index, 0, len(self.time) - 1))
        return ReferenceSample(
            time=float(self.time[i]),
            x=float(self.x[i]),
            y=float(self.y[i]),
            yaw=float(self.yaw[i]),
            v=float(self.v[i]),
            kappa=float(self.kappa[i]),
            gear=int(self.gear[i]),
            segment=int(self.segment[i]),
        )

    def sample_time(self, time_s: float) -> ReferenceSample:
        t = float(np.clip(time_s, self.time[0], self.time[-1]))
        idx = int(np.clip(np.searchsorted(self.time, t, side="left"), 0, len(self.time) - 1))
        return ReferenceSample(
            time=t,
            x=float(np.interp(t, self.time, self.x)),
            y=float(np.interp(t, self.time, self.y)),
            yaw=float(interp_angle(t, self.time, self.yaw)),
            v=float(np.interp(t, self.time, self.v)),
            kappa=float(np.interp(t, self.time, self.kappa)),
            gear=int(np.sign(self.gear[idx]) or 1),
            segment=int(self.segment[idx]),
        )

    def write_csv(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        columns = {
            "time": self.time,
            "x": self.x,
            "y": self.y,
            "yaw": self.yaw,
            "v": self.v,
            "a": self.a,
            "jerk": self.jerk,
            "kappa": self.kappa,
            "kappa_dot": self.kappa_dot,
            "kappa_ddot": self.kappa_ddot,
            "gear": self.gear,
            "segment": self.segment,
        }
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns))
            writer.writeheader()
            for i in range(len(self.time)):
                writer.writerow({key: value[i] for key, value in columns.items()})
        return output


@dataclass(frozen=True)
class _PathSegment:
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    gear: int


@dataclass(frozen=True)
class _SegmentReference:
    time: np.ndarray
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    v: np.ndarray
    kappa: np.ndarray
    gear: np.ndarray


def build_reference_from_path(
    name: str,
    x: np.ndarray,
    y: np.ndarray,
    yaw: np.ndarray,
    config: ReferenceConfig | None = None,
    gear: np.ndarray | None = None,
) -> ReferenceTrajectory:
    """Build a segmented, time-parameterized reference from raw planner poses.

    Parameters
    ----------
    x, y, yaw:
        Raw planner rear-axle-center poses. Yaw is the vehicle heading.
    gear:
        Optional point-wise gear labels. If absent, gear is inferred by
        comparing heading and local path tangent.
    """
    cfg = config or ReferenceConfig()
    x, y, yaw = _remove_duplicates(np.asarray(x), np.asarray(y), np.asarray(yaw), min_dist=1e-4)
    if gear is None:
        segments = _split_by_inferred_gear(x, y, yaw)
    else:
        gear = np.asarray(gear, dtype=int)[: len(x)]
        segments = _split_by_given_gear(x, y, yaw, gear)
    if not segments:
        raise ValueError("input path does not contain a valid segment")
    refs = [_fit_segment(seg, cfg) for seg in segments]
    return _stitch_segments(name, refs, cfg)


def _fit_segment(segment: _PathSegment, cfg: ReferenceConfig) -> _SegmentReference:
    s_raw = _arc_length(segment.x, segment.y)
    length = float(s_raw[-1])
    if length <= 1e-8:
        raise ValueError("zero-length segment")

    gear = int(segment.gear)
    theta0 = float(segment.yaw[0] + (gear < 0) * np.pi)
    theta1 = float(segment.yaw[-1] + (gear < 0) * np.pi)
    sx = CubicSpline(s_raw, segment.x, bc_type=((1, math.cos(theta0)), (1, math.cos(theta1))))
    sy = CubicSpline(s_raw, segment.y, bc_type=((1, math.sin(theta0)), (1, math.sin(theta1))))

    s = _uniform_grid(length, cfg.spatial_ds)
    x = sx(s)
    y = sy(s)
    dx = sx(s, 1)
    dy = sy(s, 1)
    ddx = sx(s, 2)
    ddy = sy(s, 2)

    path_yaw = np.arctan2(dy, dx)
    yaw = wrap_angle(path_yaw + (gear < 0) * np.pi)
    denom = np.power(dx * dx + dy * dy, 1.5)
    geom_kappa = np.divide(dx * ddy - dy * ddx, denom, out=np.zeros_like(s), where=denom > 1e-9)
    kappa = np.clip(gear * geom_kappa, -cfg.max_abs_curvature, cfg.max_abs_curvature)
    speed = _space_speed_profile(s, kappa, cfg)
    return _time_resample_segment(s, x, y, yaw, gear * speed, kappa, gear, cfg)


def _space_speed_profile(s: np.ndarray, kappa: np.ndarray, cfg: ReferenceConfig) -> np.ndarray:
    curve_speed = np.sqrt(cfg.max_lateral_accel / (np.abs(kappa) + 1e-6))
    dkappa_ds = np.gradient(kappa, s, edge_order=1) if len(s) > 2 else np.zeros_like(s)
    kappa_rate_speed = cfg.max_curvature_rate / (np.abs(dkappa_ds) + 1e-6)
    v_lim = np.minimum(cfg.nominal_speed, np.minimum(cfg.max_speed, np.minimum(curve_speed, kappa_rate_speed)))

    v_fwd = np.zeros_like(s)
    for i in range(1, len(s)):
        ds = max(float(s[i] - s[i - 1]), 0.0)
        v_fwd[i] = min(math.sqrt(max(v_fwd[i - 1] ** 2 + 2.0 * cfg.max_accel * ds, 0.0)), v_lim[i])

    v_bwd = np.zeros_like(s)
    for i in range(len(s) - 2, -1, -1):
        ds = max(float(s[i + 1] - s[i]), 0.0)
        v_bwd[i] = min(math.sqrt(max(v_bwd[i + 1] ** 2 + 2.0 * cfg.max_decel * ds, 0.0)), v_lim[i])
    return np.minimum(v_fwd, v_bwd)


def _time_resample_segment(
    s_space: np.ndarray,
    x_space: np.ndarray,
    y_space: np.ndarray,
    yaw_space: np.ndarray,
    signed_speed_space: np.ndarray,
    kappa_space: np.ndarray,
    gear: int,
    cfg: ReferenceConfig,
) -> _SegmentReference:
    speed_abs = np.abs(signed_speed_space)
    interval_speed = np.maximum(0.5 * (speed_abs[1:] + speed_abs[:-1]), cfg.min_timing_speed)
    time_space = np.zeros_like(s_space)
    time_space[1:] = np.cumsum(np.diff(s_space) / interval_speed)
    time = _sample_time_grid(float(time_space[-1]), cfg.dt)

    s_rough = np.interp(time, time_space, s_space)
    speed_rough = np.interp(time, time_space, speed_abs)
    speed_final, s_final = _smooth_and_reintegrate_speed(time, s_rough, speed_rough, float(s_space[-1]), cfg)

    x = np.interp(s_final, s_space, x_space)
    y = np.interp(s_final, s_space, y_space)
    yaw = interp_angle(s_final, s_space, yaw_space)
    kappa = np.interp(s_final, s_space, kappa_space)
    v = int(gear) * speed_final
    gear_arr = np.full_like(time, int(gear), dtype=int)
    return _SegmentReference(time, s_final, x, y, yaw, v, kappa, gear_arr)


def _smooth_and_reintegrate_speed(
    time: np.ndarray,
    s_rough: np.ndarray,
    speed_rough: np.ndarray,
    length: float,
    cfg: ReferenceConfig,
) -> tuple[np.ndarray, np.ndarray]:
    if len(time) < 3 or not cfg.s_curve_retime:
        return speed_rough, np.clip(s_rough, 0.0, length)

    window = max(3, int(round((cfg.max_accel / max(cfg.max_jerk_for_smoothing, 0.1)) / cfg.dt)))
    if window % 2 == 0:
        window += 1
    padded = np.pad(speed_rough, (window // 2, window // 2), mode="edge")
    speed = np.convolve(padded, np.ones(window) / window, mode="valid")
    speed[0] = 0.0
    speed[-1] = 0.0
    speed = np.clip(speed, 0.0, cfg.max_speed)

    s_int = np.zeros_like(time)
    s_int[1:] = np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(time))
    if s_int[-1] <= 1e-9:
        return speed_rough, np.clip(s_rough, 0.0, length)
    scale = length / s_int[-1]
    speed = np.clip(scale * speed, 0.0, cfg.max_speed)
    s_final = np.clip(scale * s_int, 0.0, length)
    s_final[-1] = length
    speed[0] = 0.0
    speed[-1] = 0.0
    return speed, s_final


def _stitch_segments(name: str, refs: list[_SegmentReference], cfg: ReferenceConfig) -> ReferenceTrajectory:
    parts: dict[str, list[np.ndarray]] = {key: [] for key in ["time", "s", "x", "y", "yaw", "v", "kappa", "gear", "segment"]}
    time_offset = 0.0
    s_offset = 0.0
    last_x = last_y = last_yaw = last_kappa = None

    for segment_id, ref in enumerate(refs):
        if (
            cfg.insert_cusp_curvature_bridge
            and last_x is not None
            and last_y is not None
            and last_yaw is not None
            and last_kappa is not None
        ):
            delta = float(ref.kappa[0] - last_kappa)
            steps = max(0, int(math.ceil(abs(delta) / max(cfg.max_curvature_rate * cfg.dt, 1e-9))) - 1)
            if steps:
                ratio = np.linspace(1.0 / (steps + 1), steps / (steps + 1), steps)
                parts["time"].append(time_offset + cfg.dt * np.arange(steps))
                parts["s"].append(np.full(steps, s_offset))
                parts["x"].append(np.full(steps, last_x))
                parts["y"].append(np.full(steps, last_y))
                parts["yaw"].append(np.full(steps, last_yaw))
                parts["v"].append(np.zeros(steps))
                parts["kappa"].append(last_kappa + ratio * delta)
                parts["gear"].append(np.full(steps, int(ref.gear[0]), dtype=int))
                parts["segment"].append(np.full(steps, segment_id, dtype=int))
                time_offset = float(parts["time"][-1][-1] + cfg.dt)

        if last_x is not None and last_y is not None:
            s_offset += float(np.hypot(ref.x[0] - last_x, ref.y[0] - last_y))

        parts["time"].append(ref.time + time_offset)
        parts["s"].append(ref.s + s_offset)
        parts["x"].append(ref.x)
        parts["y"].append(ref.y)
        parts["yaw"].append(ref.yaw)
        parts["v"].append(ref.v)
        parts["kappa"].append(ref.kappa)
        parts["gear"].append(ref.gear)
        parts["segment"].append(np.full(ref.time.shape, segment_id, dtype=int))

        time_offset = float(parts["time"][-1][-1] + cfg.dt)
        s_offset = float(parts["s"][-1][-1])
        last_x = float(ref.x[-1])
        last_y = float(ref.y[-1])
        last_yaw = float(ref.yaw[-1])
        last_kappa = float(ref.kappa[-1])

    return ReferenceTrajectory(
        name=name,
        time=np.concatenate(parts["time"]),
        s=np.concatenate(parts["s"]),
        x=np.concatenate(parts["x"]),
        y=np.concatenate(parts["y"]),
        yaw=np.concatenate(parts["yaw"]),
        v=np.concatenate(parts["v"]),
        kappa=np.concatenate(parts["kappa"]),
        gear=np.concatenate(parts["gear"]),
        segment=np.concatenate(parts["segment"]),
    )


def _split_by_inferred_gear(x: np.ndarray, y: np.ndarray, yaw: np.ndarray) -> list[_PathSegment]:
    dx = np.diff(x)
    dy = np.diff(y)
    motion_yaw = np.arctan2(dy, dx)
    gear_edges = np.where(np.abs(wrap_angle(yaw[:-1] - motion_yaw)) > 0.5 * np.pi, -1, 1)
    return _split_by_edge_gears(x, y, yaw, gear_edges)


def _split_by_given_gear(x: np.ndarray, y: np.ndarray, yaw: np.ndarray, gear: np.ndarray) -> list[_PathSegment]:
    if len(gear) == len(x):
        gear_edges = gear[:-1]
    else:
        gear_edges = gear[: len(x) - 1]
    gear_edges = np.where(gear_edges < 0, -1, 1)
    return _split_by_edge_gears(x, y, yaw, gear_edges)


def _split_by_edge_gears(x: np.ndarray, y: np.ndarray, yaw: np.ndarray, gear_edges: np.ndarray) -> list[_PathSegment]:
    if len(gear_edges) == 0:
        return []
    segments: list[_PathSegment] = []
    start_edge = 0
    for edge in range(1, len(gear_edges)):
        if int(gear_edges[edge]) != int(gear_edges[edge - 1]):
            segments.append(_make_segment(x, y, yaw, start_edge, edge, int(gear_edges[edge - 1])))
            start_edge = edge
    segments.append(_make_segment(x, y, yaw, start_edge, len(gear_edges), int(gear_edges[-1])))
    return [seg for seg in segments if len(seg.x) >= 2]


def _make_segment(x: np.ndarray, y: np.ndarray, yaw: np.ndarray, start_edge: int, end_edge: int, gear: int) -> _PathSegment:
    return _PathSegment(x[start_edge : end_edge + 1], y[start_edge : end_edge + 1], yaw[start_edge : end_edge + 1], gear)


def _remove_duplicates(x: np.ndarray, y: np.ndarray, yaw: np.ndarray, min_dist: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keep = np.ones(len(x), dtype=bool)
    keep[1:] = np.hypot(np.diff(x), np.diff(y)) > min_dist
    return x[keep].astype(float), y[keep].astype(float), yaw[keep].astype(float)


def _arc_length(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])


def _uniform_grid(length: float, ds: float) -> np.ndarray:
    grid = np.arange(0.0, length, max(float(ds), 1e-3))
    if grid.size == 0 or not np.isclose(grid[-1], length):
        grid = np.append(grid, length)
    return grid


def _sample_time_grid(duration: float, dt: float) -> np.ndarray:
    if duration <= dt:
        return np.array([0.0, dt], dtype=float)
    time = np.arange(0.0, duration, dt, dtype=float)
    if duration - time[-1] < 0.5 * dt and time.size >= 2:
        time[-1] = duration
        return time
    return np.append(time, duration)


def _derivative(time: np.ndarray, value: np.ndarray) -> np.ndarray:
    if len(time) < 2:
        return np.zeros_like(value)
    return np.gradient(value, time, edge_order=1)


def integrate_motion_primitives(
    start_pose: tuple[float, float, float],
    primitives: list[tuple[int, float, float]],
    ds: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate raw Hybrid-A*-like poses from constant-curvature primitives.

    Each primitive is ``(gear, length_m, curvature_1pm)``.
    """
    x, y, yaw = map(float, start_pose)
    xs = [x]
    ys = [y]
    yaws = [yaw]
    gears = [int(primitives[0][0]) if primitives else 1]
    for gear, length, kappa in primitives:
        n = max(1, int(math.ceil(abs(length) / max(ds, 1e-3))))
        local_ds = float(length) / n
        for _ in range(n):
            yaw_next = yaw + float(gear) * float(kappa) * local_ds
            if abs(kappa) < 1e-9:
                x_next = x + float(gear) * local_ds * math.cos(yaw)
                y_next = y + float(gear) * local_ds * math.sin(yaw)
            else:
                x_next = x + (math.sin(yaw_next) - math.sin(yaw)) / float(kappa)
                y_next = y + (-math.cos(yaw_next) + math.cos(yaw)) / float(kappa)
            x, y, yaw = x_next, y_next, wrap_angle_scalar(yaw_next)
            xs.append(x)
            ys.append(y)
            yaws.append(yaw)
            gears.append(int(gear))
    return np.asarray(xs), np.asarray(ys), np.asarray(yaws), np.asarray(gears)

