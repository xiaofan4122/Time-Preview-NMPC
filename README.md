# Time-Preview-NMPC

Minimal reproducible implementation of the core algorithm used in the CVCI
Ackermann path-tracking experiments.

The repository intentionally excludes MuJoCo scenes, ROS integration, paper
drafts, residual-learning experiments, and visualization assets. It keeps only
the reusable algorithmic core:

1. Gear-aware cusp segmentation from a raw planner path.
2. Clamped cubic-spline fitting for each forward or reverse segment.
3. Constraint-aware time parameterization with signed velocity.
4. A delayed Ackermann plant with pure input delay and first-order actuator
   response on velocity and curvature.
5. Segment-aware time-preview NMPC with a fixed-step delay model.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For development-style imports:

```bash
pip install -e .
```

## Run the Demo

```bash
python examples/run_demo.py
```

The demo generates a short parallel-parking-like cusp path, builds the
segmented reference, tracks it with delay-aware time-preview NMPC, and writes:

```text
outputs/demo/reference.csv
outputs/demo/trace.csv
outputs/demo/demo_result.png
```

For headless checks:

```bash
python examples/run_demo.py --no-plot
```

## Run the Five-Scenario Experiment

The minimal repository also includes the five self-contained scenarios used by
the paper draft:

```bash
python scripts/run_experiments.py --no-plots
```

This writes:

```text
outputs/experiments/main_metrics.csv
outputs/experiments/summary.csv
outputs/experiments/<scenario>/reference.csv
outputs/experiments/<scenario>/<controller>_seed_XX.csv
outputs/experiments/<scenario>/<controller>_seed_XX.png
```

Useful variants:

```bash
# Three deterministic seeds, proposed controller only.
python scripts/run_experiments.py --seeds 0,1,2 --no-plots

# Add two ablations.
python scripts/run_experiments.py --controller proposed --controller no_delay --controller terminal_only --no-plots

# Run one scenario with plots.
python scripts/run_experiments.py --scenario parallel_parking

# Use stricter paper-style terminal tolerances.
python scripts/run_experiments.py --final-position-error 0.10 --final-yaw-error 0.12 --no-plots
```

The default batch script uses `0.25 m` and `0.20 rad` terminal tolerances as a
smoke-test setting for this standalone minimal implementation. All raw final
errors are still written to `summary.csv` and `main_metrics.csv`.

## Algorithm Summary

### 1. Gear Inference and Cusp Splitting

For planner poses `(x_i, y_i, yaw_i)`, the local motion direction is

```text
phi_i = atan2(y_{i+1} - y_i, x_{i+1} - x_i)
```

The gear is inferred from the heading and motion direction:

```text
gear_i = +1, if |wrap(yaw_i - phi_i)| <= pi / 2
gear_i = -1, otherwise
```

The path is split when the gear changes. The cusp pose is shared by the two
neighboring segments.

### 2. Clamped Cubic Spline per Segment

Each segment is parameterized by arc length `s`. Two cubic splines `x(s)` and
`y(s)` are fitted. Endpoint derivatives are clamped by the vehicle heading.
For reverse gear, the geometric tangent is opposite to the vehicle heading:

```text
theta = yaw + pi, if gear < 0
theta = yaw,      otherwise
dx/ds = cos(theta)
dy/ds = sin(theta)
```

The spline curvature is then computed from derivatives:

```text
kappa = (x' y'' - y' x'') / (x'^2 + y'^2)^(3/2)
```

The stored vehicle curvature is signed consistently with signed velocity, so
the Ackermann relation is always:

```text
yaw_dot = v * kappa
```

### 3. Speed and Time Parameterization

The speed envelope is constrained by speed, lateral acceleration, longitudinal
acceleration, and curvature-rate limits:

```text
|v| <= v_max
|a| <= a_max
|v^2 kappa| <= a_lat_max
|kappa_dot| = |dkappa/ds * ds/dt| <= kappa_dot_max
```

Forward and backward scans enforce acceleration and deceleration feasibility.
The segment is then sampled on a fixed time grid and stitched with neighboring
segments. If needed, the implementation can insert zero-speed curvature bridge
samples at cusps to respect the curvature-rate limit.

### 4. Delay-Aware Plant

The plant uses the same discrete model as the NMPC prediction:

```text
v_{k+1}     = v_k     + alpha_v (v_eff,k     - v_k)
kappa_{k+1} = kappa_k + alpha_k (kappa_eff,k - kappa_k)
x_{k+1}     = x_k + dt v_{k+1} cos(yaw_k)
y_{k+1}     = y_k + dt v_{k+1} sin(yaw_k)
yaw_{k+1}   = yaw_k + dt v_{k+1} kappa_{k+1}
```

where `v_eff,k` and `kappa_eff,k` come from delay queues.

### 5. Fixed-Step Delay NMPC

The NMPC state remains compact:

```text
X = [x, y, yaw, v, kappa]
U = [v_cmd, kappa_cmd]
```

The already-issued command queues are parameters, not optimization states. At
prediction step `k`:

```text
v_eff,k =
    queue_v[d_v - 1 - k],   if k < d_v
    v_cmd[k - d_v],         otherwise

kappa_eff,k =
    queue_k[d_k - 1 - k],   if k < d_k
    kappa_cmd[k - d_k],     otherwise
```

The objective combines running stabilization and a terminal preview target
clamped to the active segment end:

```text
J = stage position/yaw/speed tracking
  + terminal preview position/yaw/speed tracking
  + command magnitude and command-rate regularization
```

## Main Files

```text
time_preview_nmpc/reference.py  # cusp segmentation, spline fitting, retiming
time_preview_nmpc/plant.py      # delayed Ackermann plant
time_preview_nmpc/nmpc.py       # fixed-step delay time-preview NMPC
time_preview_nmpc/scenarios.py  # five reproducible path-tracking scenarios
time_preview_nmpc/evaluation.py # closed-loop runner, metrics, plots
examples/run_demo.py            # minimal closed-loop reproduction
scripts/run_experiments.py      # five-scenario batch experiment
```

## Notes

- This repository is a minimal algorithm reproduction. It is not the full
  MuJoCo experiment workspace.
- The demo path is generated from simple constant-curvature primitives to make
  the example self-contained.
- `casadi` and IPOPT are required for the NMPC solve.
