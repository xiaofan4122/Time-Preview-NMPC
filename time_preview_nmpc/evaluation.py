from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .math_utils import wrap_angle_scalar
from .nmpc import NMPCConfig, TimePreviewNMPC
from .plant import DelayedAckermannPlant, PlantConfig
from .reference import ReferenceTrajectory
from .scenarios import BoxObstacle, Scenario, available_scenarios, build_scenario


@dataclass(frozen=True)
class EvaluationConfig:
    dt: float = 0.05
    max_time: float = 45.0
    final_position_error: float = 0.25
    final_yaw_error: float = 0.20
    final_speed: float = 0.05
    initial_xy_std: float = 0.0
    initial_yaw_std: float = 0.0
    save_plots: bool = True


def run_experiment(
    output_dir: str | Path,
    scenarios: list[str] | None = None,
    controllers: list[str] | None = None,
    seeds: list[int] | None = None,
    config: EvaluationConfig | None = None,
) -> list[dict[str, object]]:
    cfg = config or EvaluationConfig()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    scenario_names = scenarios or available_scenarios()
    controller_names = controllers or ["proposed"]
    seed_values = seeds or [0]

    rows: list[dict[str, object]] = []
    for scenario_name in scenario_names:
        scenario = build_scenario(scenario_name, dt=cfg.dt)
        scenario_dir = output / scenario_name
        scenario_dir.mkdir(parents=True, exist_ok=True)
        scenario.reference.write_csv(scenario_dir / "reference.csv")
        _write_raw_plan(scenario, scenario_dir / "raw_plan.csv")
        for controller_name in controller_names:
            for seed in seed_values:
                result = run_trial(scenario, controller_name, seed, scenario_dir, cfg)
                rows.append(result)

    _write_summary(output / "summary.csv", rows)
    _write_aggregate(output / "main_metrics.csv", rows)
    return rows


def run_trial(
    scenario: Scenario,
    controller_name: str,
    seed: int,
    output_dir: str | Path,
    config: EvaluationConfig | None = None,
) -> dict[str, object]:
    cfg = config or EvaluationConfig()
    rng = np.random.default_rng(seed)
    ref = scenario.reference
    plant_cfg = PlantConfig(dt=cfg.dt)
    controller_cfg = _controller_config(controller_name, cfg.dt, scenario.reference)
    plant = DelayedAckermannPlant(plant_cfg)
    x0 = float(ref.x[0] + rng.normal(0.0, cfg.initial_xy_std))
    y0 = float(ref.y[0] + rng.normal(0.0, cfg.initial_xy_std))
    yaw0 = float(ref.yaw[0] + rng.normal(0.0, cfg.initial_yaw_std))
    plant.reset(x0, y0, yaw0)
    controller = TimePreviewNMPC(controller_cfg)

    output = Path(output_dir)
    trace_rows: list[dict[str, object]] = []
    progress_idx = 0
    collided = False
    collision_obstacle = ""
    max_steps = int(math.ceil(min(cfg.max_time, scenario.max_time) / cfg.dt))
    success = False

    for step in range(max_steps):
        t = step * cfg.dt
        obs = plant.observe()
        cmd = controller.compute(obs, ref)
        info = plant.step(cmd.v, cmd.kappa)
        progress_idx = _nearest_progress_index(ref, plant.state.x, plant.state.y, progress_idx)
        ref_sample = ref.sample_index(progress_idx)
        pos_error = float(np.hypot(plant.state.x - ref_sample.x, plant.state.y - ref_sample.y))
        path_error = float(np.min(np.hypot(ref.x - plant.state.x, ref.y - plant.state.y)))
        final_pos = float(np.hypot(plant.state.x - ref.x[-1], plant.state.y - ref.y[-1]))
        final_yaw = abs(wrap_angle_scalar(plant.state.yaw - ref.yaw[-1]))
        coll, obs_name = check_collision(plant.state.x, plant.state.y, plant.state.yaw, scenario.obstacles)
        collided = collided or coll
        if coll and not collision_obstacle:
            collision_obstacle = obs_name

        trace_rows.append(
            {
                "time": t,
                "x": plant.state.x,
                "y": plant.state.y,
                "yaw": plant.state.yaw,
                "actual_v": info.actual_v,
                "actual_kappa": info.actual_kappa,
                "cmd_v": cmd.v,
                "cmd_kappa": cmd.kappa,
                "delayed_v": info.delayed_v,
                "delayed_kappa": info.delayed_kappa,
                "ref_x": ref_sample.x,
                "ref_y": ref_sample.y,
                "ref_yaw": ref_sample.yaw,
                "ref_v": ref_sample.v,
                "ref_kappa": ref_sample.kappa,
                "ref_segment": ref_sample.segment,
                "controller_segment": cmd.current_segment,
                "progress_index": progress_idx,
                "pos_error": pos_error,
                "path_error": path_error,
                "final_pos_error": final_pos,
                "final_yaw_error": final_yaw,
                "solve_time_ms": cmd.solve_time_ms,
                "status": cmd.status,
                "collision": coll,
                "collision_obstacle": obs_name,
            }
        )
        if (
            final_pos <= cfg.final_position_error
            and final_yaw <= cfg.final_yaw_error
            and abs(plant.state.v) <= cfg.final_speed
            and cmd.current_segment == int(ref.segment[-1])
        ):
            success = not collided
            break
        if coll:
            break

    stem = f"{controller_name}_seed_{seed:02d}"
    trace_path = output / f"{stem}.csv"
    _write_trace(trace_path, trace_rows)
    if cfg.save_plots:
        _plot_trial(scenario, trace_rows, output / f"{stem}.png")

    return _compute_metrics(scenario.name, controller_name, seed, success, collided, collision_obstacle, trace_rows, trace_path)


def _controller_config(controller_name: str, dt: float, reference: ReferenceTrajectory) -> NMPCConfig:
    enable_delay = controller_name not in {"no_delay", "nmpc_no_delay"}
    terminal_only = controller_name in {"terminal_only", "nmpc_terminal_strict"}
    ref_speed = float(np.max(np.abs(reference.v))) if reference.v.size else 0.5
    command_speed_limit = min(1.0, max(0.35, ref_speed + 0.10))
    return NMPCConfig(
        dt=dt,
        horizon=30,
        lookahead_time=1.50,
        v_min=-command_speed_limit,
        v_max=command_speed_limit,
        enable_delay_model=enable_delay,
        w_stage_pos=0.0 if terminal_only else 8.0,
        w_stage_yaw=0.0 if terminal_only else 4.0,
        w_stage_speed=0.0 if terminal_only else 4.0,
        w_terminal_pos=50.0,
        w_terminal_yaw=80.0,
        w_terminal_speed=0.0 if terminal_only else 40.0,
        segment_switch_yaw_error=0.75,
        segment_stop_radius=0.50,
        segment_switch_overshoot_speed=0.70,
    )


def _compute_metrics(
    scenario: str,
    controller: str,
    seed: int,
    success: bool,
    collided: bool,
    collision_obstacle: str,
    rows: list[dict[str, object]],
    trace_path: Path,
) -> dict[str, object]:
    if not rows:
        raise ValueError("trial produced no rows")
    pos_errors = np.asarray([float(r["pos_error"]) for r in rows])
    path_errors = np.asarray([float(r["path_error"]) for r in rows])
    solve = np.asarray([float(r["solve_time_ms"]) for r in rows])
    last = rows[-1]
    return {
        "scenario": scenario,
        "controller": controller,
        "seed": seed,
        "success": bool(success),
        "collision": bool(collided),
        "collision_obstacle": collision_obstacle,
        "duration_s": float(last["time"]),
        "rms_position_error_m": float(np.sqrt(np.mean(pos_errors**2))),
        "max_position_error_m": float(np.max(pos_errors)),
        "rms_path_error_m": float(np.sqrt(np.mean(path_errors**2))),
        "max_path_error_m": float(np.max(path_errors)),
        "final_position_error_m": float(last["final_pos_error"]),
        "final_yaw_error_rad": float(last["final_yaw_error"]),
        "mean_solve_time_ms": float(np.mean(solve)),
        "p95_solve_time_ms": float(np.percentile(solve, 95)),
        "num_steps": len(rows),
        "trace_path": str(trace_path),
    }


def _nearest_progress_index(ref: ReferenceTrajectory, x: float, y: float, previous: int) -> int:
    start = max(0, previous - 8)
    end = min(len(ref.x), previous + 180)
    local = np.hypot(ref.x[start:end] - x, ref.y[start:end] - y)
    idx = start + int(np.argmin(local))
    return max(previous, idx)


def check_collision(
    x: float,
    y: float,
    yaw: float,
    obstacles: tuple[BoxObstacle, ...],
    front: float = 0.72,
    rear: float = -0.10,
    half_width: float = 0.31,
    safety_margin: float = 0.02,
) -> tuple[bool, str]:
    if not obstacles:
        return False, ""
    footprint = _vehicle_polygon(x, y, yaw, front, rear, half_width + safety_margin)
    for obs in obstacles:
        if _polygons_intersect(footprint, _box_polygon(obs)):
            return True, obs.name
    return False, ""


def _vehicle_polygon(x: float, y: float, yaw: float, front: float, rear: float, half_width: float) -> np.ndarray:
    local = np.array([[front, half_width], [front, -half_width], [rear, -half_width], [rear, half_width]], dtype=float)
    c = math.cos(yaw)
    s = math.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.array([x, y])


def _box_polygon(obs: BoxObstacle) -> np.ndarray:
    hx, hy = obs.half_size
    local = np.array([[hx, hy], [hx, -hy], [-hx, -hy], [-hx, hy]], dtype=float)
    c = math.cos(obs.yaw)
    s = math.sin(obs.yaw)
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.asarray(obs.center, dtype=float)


def _polygons_intersect(poly_a: np.ndarray, poly_b: np.ndarray) -> bool:
    for poly in (poly_a, poly_b):
        for i in range(len(poly)):
            edge = poly[(i + 1) % len(poly)] - poly[i]
            axis = np.array([-edge[1], edge[0]], dtype=float)
            norm = float(np.linalg.norm(axis))
            if norm <= 1e-12:
                continue
            axis /= norm
            a_proj = poly_a @ axis
            b_proj = poly_b @ axis
            if float(a_proj.max()) < float(b_proj.min()) or float(b_proj.max()) < float(a_proj.min()):
                return False
    return True


def _write_raw_plan(scenario: Scenario, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["x", "y", "yaw", "gear"])
        writer.writeheader()
        for i in range(len(scenario.raw_x)):
            writer.writerow(
                {
                    "x": scenario.raw_x[i],
                    "y": scenario.raw_y[i],
                    "yaw": scenario.raw_yaw[i],
                    "gear": scenario.raw_gear[i],
                }
            )


def _write_trace(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_aggregate(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["scenario"]), str(row["controller"])), []).append(row)
    fieldnames = [
        "scenario",
        "controller",
        "success_rate",
        "collision_count",
        "rms_position_error_m_mean",
        "final_position_error_m_mean",
        "final_yaw_error_rad_mean",
        "mean_solve_time_ms_mean",
        "p95_solve_time_ms_mean",
        "trials",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for (scenario, controller), group in sorted(groups.items()):
            writer.writerow(
                {
                    "scenario": scenario,
                    "controller": controller,
                    "success_rate": np.mean([bool(r["success"]) for r in group]),
                    "collision_count": sum(bool(r["collision"]) for r in group),
                    "rms_position_error_m_mean": np.mean([float(r["rms_position_error_m"]) for r in group]),
                    "final_position_error_m_mean": np.mean([float(r["final_position_error_m"]) for r in group]),
                    "final_yaw_error_rad_mean": np.mean([float(r["final_yaw_error_rad"]) for r in group]),
                    "mean_solve_time_ms_mean": np.mean([float(r["mean_solve_time_ms"]) for r in group]),
                    "p95_solve_time_ms_mean": np.mean([float(r["p95_solve_time_ms"]) for r in group]),
                    "trials": len(group),
                }
            )


def _plot_trial(scenario: Scenario, rows: list[dict[str, object]], path: Path) -> None:
    mpl_config_dir = path.parent / ".matplotlib"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_config_dir))
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    if not rows:
        return
    x = np.asarray([float(r["x"]) for r in rows])
    y = np.asarray([float(r["y"]) for r in rows])
    t = np.asarray([float(r["time"]) for r in rows])
    v = np.asarray([float(r["actual_v"]) for r in rows])
    cmd_v = np.asarray([float(r["cmd_v"]) for r in rows])
    kappa = np.asarray([float(r["actual_kappa"]) for r in rows])
    cmd_kappa = np.asarray([float(r["cmd_kappa"]) for r in rows])

    fig, axs = plt.subplots(3, 1, figsize=(7.2, 7.2))
    axs[0].plot(scenario.reference.x, scenario.reference.y, "k--", lw=1.3, label="reference")
    axs[0].plot(x, y, lw=1.7, label="actual")
    axs[0].scatter([scenario.reference.x[0]], [scenario.reference.y[0]], c="#2ca02c", s=38, label="start")
    axs[0].scatter([scenario.reference.x[-1]], [scenario.reference.y[-1]], c="#d62728", marker="x", s=46, label="goal")
    for obs in scenario.obstacles:
        axs[0].add_patch(Polygon(_box_polygon(obs), closed=True, color="#c44e52", alpha=0.25))
    axs[0].axis("equal")
    axs[0].grid(True, alpha=0.3)
    axs[0].legend(loc="best")
    axs[0].set_ylabel("y [m]")
    axs[1].plot(t, cmd_v, label="cmd v")
    axs[1].plot(t, v, label="actual v")
    axs[1].grid(True, alpha=0.3)
    axs[1].legend(loc="best")
    axs[1].set_ylabel("v [m/s]")
    axs[2].plot(t, cmd_kappa, label="cmd kappa")
    axs[2].plot(t, kappa, label="actual kappa")
    axs[2].grid(True, alpha=0.3)
    axs[2].legend(loc="best")
    axs[2].set_xlabel("time [s]")
    axs[2].set_ylabel("kappa [1/m]")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
