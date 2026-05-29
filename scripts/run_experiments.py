from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from time_preview_nmpc.evaluation import EvaluationConfig, run_experiment
from time_preview_nmpc.scenarios import available_scenarios


def _parse_ints(text: str) -> list[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run minimal Time-Preview NMPC experiments.")
    parser.add_argument("--output-dir", default="outputs/experiments")
    parser.add_argument("--scenario", action="append", choices=available_scenarios())
    parser.add_argument("--controller", action="append", choices=["proposed", "no_delay", "terminal_only"])
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--max-time", type=float, default=45.0)
    parser.add_argument("--final-position-error", type=float, default=0.25)
    parser.add_argument("--final-yaw-error", type=float, default=0.20)
    parser.add_argument("--final-speed", type=float, default=0.05)
    parser.add_argument("--initial-xy-std", type=float, default=0.0)
    parser.add_argument("--initial-yaw-std", type=float, default=0.0)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    cfg = EvaluationConfig(
        dt=args.dt,
        max_time=args.max_time,
        final_position_error=args.final_position_error,
        final_yaw_error=args.final_yaw_error,
        final_speed=args.final_speed,
        initial_xy_std=args.initial_xy_std,
        initial_yaw_std=args.initial_yaw_std,
        save_plots=not args.no_plots,
    )
    rows = run_experiment(
        output_dir=args.output_dir,
        scenarios=args.scenario,
        controllers=args.controller,
        seeds=_parse_ints(args.seeds),
        config=cfg,
    )
    for row in rows:
        status = "OK" if row["success"] else "FAIL"
        print(
            f"{status:4s} {row['scenario']:24s} {row['controller']:12s} seed={row['seed']} "
            f"final={float(row['final_position_error_m']):.3f}m "
            f"yaw={float(row['final_yaw_error_rad']):.3f}rad "
            f"rms={float(row['rms_position_error_m']):.3f}m "
            f"solve={float(row['mean_solve_time_ms']):.1f}ms"
        )
    print(f"wrote: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
