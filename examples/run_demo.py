from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from time_preview_nmpc import DelayedAckermannPlant, NMPCConfig, PlantConfig, ReferenceConfig, TimePreviewNMPC
from time_preview_nmpc.reference import build_reference_from_path, integrate_motion_primitives


def make_demo_reference():
    start = (-2.50, -1.95, 0.0)
    primitives = [
        (1, 1.30, 0.00),
        (-1, 0.95, -0.55),
        (-1, 0.95, 0.74),
        (1, 0.55, -0.05),
    ]
    raw_x, raw_y, raw_yaw, raw_gear = integrate_motion_primitives(start, primitives, ds=0.05)
    cfg = ReferenceConfig(
        dt=0.05,
        spatial_ds=0.035,
        nominal_speed=0.45,
        max_speed=0.55,
        max_accel=0.75,
        max_decel=0.75,
        max_lateral_accel=0.42,
        max_curvature_rate=3.0,
    )
    return build_reference_from_path("demo_parallel_cusp", raw_x, raw_y, raw_yaw, cfg, gear=raw_gear)


def run_demo(output_dir: Path, no_plot: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ref = make_demo_reference()
    ref.write_csv(output_dir / "reference.csv")

    plant_cfg = PlantConfig(
        dt=0.05,
        v_min=-0.8,
        v_max=0.8,
        kappa_max=1.05,
        max_accel=2.0,
        max_kappa_rate=3.0,
        velocity_delay=0.322,
        curvature_delay=0.178,
        tau_velocity=0.195,
        tau_curvature=0.186,
    )
    ctrl_cfg = NMPCConfig(
        dt=plant_cfg.dt,
        horizon=20,
        lookahead_time=1.0,
        v_min=plant_cfg.v_min,
        v_max=plant_cfg.v_max,
        kappa_max=plant_cfg.kappa_max,
        max_accel=plant_cfg.max_accel,
        max_kappa_rate=plant_cfg.max_kappa_rate,
        velocity_delay=plant_cfg.velocity_delay,
        curvature_delay=plant_cfg.curvature_delay,
        tau_velocity=plant_cfg.tau_velocity,
        tau_curvature=plant_cfg.tau_curvature,
    )
    plant = DelayedAckermannPlant(plant_cfg)
    plant.reset(ref.x[0], ref.y[0], ref.yaw[0])
    controller = TimePreviewNMPC(ctrl_cfg)

    rows = []
    max_steps = int((ref.duration + 4.0) / plant_cfg.dt)
    for step in range(max_steps):
        obs = plant.observe()
        cmd = controller.compute(obs, ref)
        info = plant.step(cmd.v, cmd.kappa)
        rows.append(
            {
                "time": step * plant_cfg.dt,
                "x": plant.state.x,
                "y": plant.state.y,
                "yaw": plant.state.yaw,
                "actual_v": info.actual_v,
                "actual_kappa": info.actual_kappa,
                "cmd_v": cmd.v,
                "cmd_kappa": cmd.kappa,
                "segment": cmd.current_segment,
                "ref_time": cmd.current_ref_time,
                "target_time": cmd.target_time,
                "solve_time_ms": cmd.solve_time_ms,
                "status": cmd.status,
            }
        )
        final_pos = np.hypot(plant.state.x - ref.x[-1], plant.state.y - ref.y[-1])
        final_yaw = abs(((plant.state.yaw - ref.yaw[-1] + np.pi) % (2 * np.pi)) - np.pi)
        if final_pos < 0.08 and final_yaw < 0.12 and abs(plant.state.v) < 0.05 and cmd.current_segment == int(ref.segment[-1]):
            break

    trace_path = output_dir / "trace.csv"
    with trace_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    final_pos = float(np.hypot(plant.state.x - ref.x[-1], plant.state.y - ref.y[-1]))
    final_yaw = float(abs(((plant.state.yaw - ref.yaw[-1] + np.pi) % (2 * np.pi)) - np.pi))
    mean_solve = float(np.mean([row["solve_time_ms"] for row in rows]))
    print(f"steps: {len(rows)}")
    print(f"reference duration: {ref.duration:.2f} s")
    print(f"final position error: {final_pos:.3f} m")
    print(f"final yaw error: {final_yaw:.3f} rad")
    print(f"mean solve time: {mean_solve:.1f} ms")
    print(f"wrote: {trace_path}")

    if not no_plot:
        _plot_result(ref, rows, output_dir / "demo_result.png")


def _plot_result(ref, rows, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    t = np.array([r["time"] for r in rows])
    x = np.array([r["x"] for r in rows])
    y = np.array([r["y"] for r in rows])
    v = np.array([r["actual_v"] for r in rows])
    cmd_v = np.array([r["cmd_v"] for r in rows])
    kappa = np.array([r["actual_kappa"] for r in rows])
    cmd_kappa = np.array([r["cmd_kappa"] for r in rows])

    fig, axs = plt.subplots(3, 1, figsize=(7.2, 7.0))
    axs[0].plot(ref.x, ref.y, "k--", label="reference")
    axs[0].plot(x, y, label="closed loop")
    axs[0].axis("equal")
    axs[0].grid(True, alpha=0.3)
    axs[0].legend()
    axs[0].set_ylabel("y [m]")
    axs[1].plot(t, cmd_v, label="cmd v")
    axs[1].plot(t, v, label="actual v")
    axs[1].grid(True, alpha=0.3)
    axs[1].legend()
    axs[1].set_ylabel("v [m/s]")
    axs[2].plot(t, cmd_kappa, label="cmd kappa")
    axs[2].plot(t, kappa, label="actual kappa")
    axs[2].grid(True, alpha=0.3)
    axs[2].legend()
    axs[2].set_xlabel("time [s]")
    axs[2].set_ylabel("kappa [1/m]")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    print(f"wrote: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/demo")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    run_demo(Path(args.output_dir), no_plot=args.no_plot)


if __name__ == "__main__":
    main()
