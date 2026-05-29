from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from .math_utils import wrap_angle_scalar
from .reference import ReferenceTrajectory


@dataclass(frozen=True)
class NMPCConfig:
    dt: float = 0.05
    horizon: int = 20
    lookahead_time: float = 1.0
    v_min: float = -1.0
    v_max: float = 1.0
    kappa_max: float = 1.05
    max_accel: float = 2.0
    max_kappa_rate: float = 3.0
    velocity_delay: float = 0.322
    curvature_delay: float = 0.178
    tau_velocity: float = 0.195
    tau_curvature: float = 0.186
    enable_delay_model: bool = True
    w_stage_pos: float = 8.0
    w_stage_yaw: float = 4.0
    w_stage_speed: float = 4.0
    w_terminal_pos: float = 50.0
    w_terminal_yaw: float = 80.0
    w_terminal_speed: float = 40.0
    r_v: float = 0.5
    r_kappa: float = 0.3
    r_dv: float = 2.0
    r_dkappa: float = 1.5
    nearest_backtrack: int = 8
    nearest_forward: int = 180
    segment_switch_position_error: float = 0.06
    segment_switch_yaw_error: float = 0.18
    segment_switch_speed: float = 0.03
    segment_stop_radius: float = 0.35
    segment_switch_overshoot_speed: float = 0.35


@dataclass(frozen=True)
class Command:
    v: float
    kappa: float
    status: str
    solve_time_ms: float
    current_segment: int
    current_ref_time: float
    target_time: float


class TimePreviewNMPC:
    """Segment-aware terminal-preview NMPC with fixed-step input delay."""

    def __init__(self, config: NMPCConfig | None = None) -> None:
        self.cfg = config or NMPCConfig()
        self.N = int(self.cfg.horizon)
        if self.cfg.enable_delay_model:
            self.dv = max(1, int(round(self.cfg.velocity_delay / self.cfg.dt)))
            self.dkappa = max(1, int(round(self.cfg.curvature_delay / self.cfg.dt)))
        else:
            self.dv = 0
            self.dkappa = 0
        self.v_queue: deque[float] = deque([0.0] * max(1, self.dv), maxlen=max(1, self.dv))
        self.kappa_queue: deque[float] = deque([0.0] * max(1, self.dkappa), maxlen=max(1, self.dkappa))
        self.prev_v_cmd = 0.0
        self.prev_kappa_cmd = 0.0
        self.active_segment = 0
        self.last_nearest_idx = 0
        self._warm_X = None
        self._warm_U = None
        self._build_solver()

    def reset(self) -> None:
        self.v_queue.clear()
        self.kappa_queue.clear()
        self.v_queue.extend([0.0] * max(1, self.dv))
        self.kappa_queue.extend([0.0] * max(1, self.dkappa))
        self.prev_v_cmd = 0.0
        self.prev_kappa_cmd = 0.0
        self.active_segment = 0
        self.last_nearest_idx = 0
        self._warm_X = None
        self._warm_U = None

    def compute(self, observation: dict[str, float], reference: ReferenceTrajectory) -> Command:
        start = time.perf_counter()
        pose = np.array([observation["x"], observation["y"], observation["yaw"]], dtype=float)
        speed = float(observation.get("v", observation.get("vx", 0.0)))
        kappa = float(observation.get("kappa", observation.get("actual_kappa", 0.0)))
        self._maybe_switch_segment(reference, pose, speed)
        nearest = self._nearest_progress_index(reference, pose[0], pose[1])
        current = reference.sample_index(nearest)

        segment_end_time = reference.segment_end_time(current.segment)
        target_time = min(current.time + self.cfg.lookahead_time, segment_end_time)
        target = reference.sample_time(target_time)
        X0 = np.array([pose[0], pose[1], pose[2], speed, kappa], dtype=float)

        ref_pos = np.zeros((2, self.N + 1))
        ref_yaw_raw = []
        ref_v = np.zeros((1, self.N + 1))
        for i in range(self.N + 1):
            t_ref = min(current.time + i * self.cfg.dt, segment_end_time)
            sample = reference.sample_time(t_ref)
            ref_pos[:, i] = [sample.x, sample.y]
            ref_yaw_raw.append(sample.yaw)
            ref_v[0, i] = sample.v
        ref_yaw = np.unwrap(np.array([X0[2], *ref_yaw_raw]))[1:].reshape(1, -1)
        xg = np.array([target.x, target.y, _yaw_near(target.yaw, ref_yaw[0, -1])], dtype=float)

        opti = self._opti
        opti.set_value(self._p_X0, X0)
        opti.set_value(self._p_xg, xg)
        opti.set_value(self._p_u_prev, np.array([self.prev_v_cmd, self.prev_kappa_cmd]))
        opti.set_value(self._p_ref_pos, ref_pos)
        opti.set_value(self._p_ref_yaw, ref_yaw)
        opti.set_value(self._p_ref_v, ref_v)
        if self.cfg.enable_delay_model:
            opti.set_value(self._p_vq_init, np.asarray(self.v_queue, dtype=float))
            opti.set_value(self._p_kq_init, np.asarray(self.kappa_queue, dtype=float))
        if self._warm_X is not None:
            opti.set_initial(self._X, self._warm_X)
            opti.set_initial(self._U, self._warm_U)
        else:
            opti.set_initial(self._X, np.tile(X0.reshape(-1, 1), (1, self.N + 1)))
            opti.set_initial(self._U, np.tile(np.array([[self.prev_v_cmd], [self.prev_kappa_cmd]]), (1, self.N)))

        status = "ok"
        try:
            sol = opti.solve()
            v_opt = float(sol.value(self._U[0, 0]))
            kappa_opt = float(sol.value(self._U[1, 0]))
            X_sol = np.asarray(sol.value(self._X), dtype=float)
            U_sol = np.asarray(sol.value(self._U), dtype=float)
            self._warm_X = np.column_stack([X_sol[:, 1:], X_sol[:, -1]])
            self._warm_U = np.column_stack([U_sol[:, 1:], U_sol[:, -1]])
        except Exception:
            v_opt = self.prev_v_cmd
            kappa_opt = self.prev_kappa_cmd
            status = "solve_failed"

        self.v_queue.appendleft(v_opt)
        self.kappa_queue.appendleft(kappa_opt)
        self.prev_v_cmd = v_opt
        self.prev_kappa_cmd = kappa_opt
        return Command(
            v=float(v_opt),
            kappa=float(kappa_opt),
            status=status,
            solve_time_ms=1000.0 * (time.perf_counter() - start),
            current_segment=int(current.segment),
            current_ref_time=float(current.time),
            target_time=float(target_time),
        )

    def _build_solver(self) -> None:
        import casadi as ca

        opti = ca.Opti()
        nx, nu, N = 5, 2, self.N
        self._p_X0 = opti.parameter(nx)
        self._p_xg = opti.parameter(3)
        self._p_u_prev = opti.parameter(nu)
        self._p_ref_pos = opti.parameter(2, N + 1)
        self._p_ref_yaw = opti.parameter(1, N + 1)
        self._p_ref_v = opti.parameter(1, N + 1)
        if self.cfg.enable_delay_model:
            self._p_vq_init = opti.parameter(self.dv)
            self._p_kq_init = opti.parameter(self.dkappa)

        X = opti.variable(nx, N + 1)
        U = opti.variable(nu, N)
        opti.subject_to(X[:, 0] == self._p_X0)
        cost = 0.0
        for k in range(N):
            v_cmd = U[0, k]
            kappa_cmd = U[1, k]
            opti.subject_to(opti.bounded(self.cfg.v_min, v_cmd, self.cfg.v_max))
            opti.subject_to(opti.bounded(-self.cfg.kappa_max, kappa_cmd, self.cfg.kappa_max))
            if k == 0:
                dv_cmd = v_cmd - self._p_u_prev[0]
                dk_cmd = kappa_cmd - self._p_u_prev[1]
            else:
                dv_cmd = v_cmd - U[0, k - 1]
                dk_cmd = kappa_cmd - U[1, k - 1]
            opti.subject_to(opti.bounded(-self.cfg.max_accel * self.cfg.dt, dv_cmd, self.cfg.max_accel * self.cfg.dt))
            opti.subject_to(opti.bounded(-self.cfg.max_kappa_rate * self.cfg.dt, dk_cmd, self.cfg.max_kappa_rate * self.cfg.dt))

            if not self.cfg.enable_delay_model:
                v_eff = v_cmd
                k_eff = kappa_cmd
            else:
                v_eff = self._p_vq_init[self.dv - 1 - k] if k < self.dv else U[0, k - self.dv]
                k_eff = self._p_kq_init[self.dkappa - 1 - k] if k < self.dkappa else U[1, k - self.dkappa]
            x_next = self._dynamics_step(X[:, k], v_eff, k_eff, ca)
            opti.subject_to(X[:, k + 1] == x_next)

            dx = X[0, k + 1] - self._p_ref_pos[0, k + 1]
            dy = X[1, k + 1] - self._p_ref_pos[1, k + 1]
            dyaw = X[2, k + 1] - self._p_ref_yaw[0, k + 1]
            dv_ref = X[3, k + 1] - self._p_ref_v[0, k + 1]
            cost += self.cfg.w_stage_pos * (dx**2 + dy**2)
            cost += self.cfg.w_stage_yaw * dyaw**2
            cost += self.cfg.w_stage_speed * dv_ref**2
            cost += self.cfg.r_v * v_cmd**2 + self.cfg.r_kappa * kappa_cmd**2
            cost += self.cfg.r_dv * dv_cmd**2 + self.cfg.r_dkappa * dk_cmd**2

        dx_t = X[0, N] - self._p_xg[0]
        dy_t = X[1, N] - self._p_xg[1]
        dyaw_t = X[2, N] - self._p_xg[2]
        dv_t = X[3, N] - self._p_ref_v[0, N]
        cost += self.cfg.w_terminal_pos * (dx_t**2 + dy_t**2)
        cost += self.cfg.w_terminal_yaw * dyaw_t**2
        cost += self.cfg.w_terminal_speed * dv_t**2

        opti.minimize(cost)
        opti.solver(
            "ipopt",
            {
                "print_time": 0,
                "ipopt.print_level": 0,
                "ipopt.max_iter": 120,
                "ipopt.tol": 1e-4,
                "ipopt.acceptable_tol": 1e-3,
            },
        )
        self._opti = opti
        self._X = X
        self._U = U

    def _dynamics_step(self, x, v_eff, kappa_eff, ca):
        av = min(self.cfg.dt / max(self.cfg.tau_velocity, 1e-6), 1.0)
        ak = min(self.cfg.dt / max(self.cfg.tau_curvature, 1e-6), 1.0)
        v_next = x[3] + av * (v_eff - x[3])
        kappa_next = x[4] + ak * (kappa_eff - x[4])
        x_next = x[0] + self.cfg.dt * v_next * ca.cos(x[2])
        y_next = x[1] + self.cfg.dt * v_next * ca.sin(x[2])
        yaw_next = x[2] + self.cfg.dt * v_next * kappa_next
        return ca.vertcat(x_next, y_next, yaw_next, v_next, kappa_next)

    def _maybe_switch_segment(self, reference: ReferenceTrajectory, pose: np.ndarray, speed: float) -> None:
        last_segment = int(np.max(reference.segment))
        while self.active_segment < last_segment:
            end_idx = reference.segment_end_index(self.active_segment)
            end = reference.sample_index(end_idx)
            pos_err = float(np.hypot(end.x - pose[0], end.y - pose[1]))
            yaw_err = abs(wrap_angle_scalar(end.yaw - pose[2]))
            speed_err = abs(float(speed))
            exact_switch = (
                pos_err <= self.cfg.segment_switch_position_error
                and yaw_err <= self.cfg.segment_switch_yaw_error
                and speed_err <= self.cfg.segment_switch_speed
            )
            overshoot_switch = (
                self._segment_end_overrun(reference, self.active_segment, pose) >= self.cfg.segment_switch_position_error
                and pos_err <= self.cfg.segment_stop_radius
                and yaw_err <= self.cfg.segment_switch_yaw_error
                and speed_err <= self.cfg.segment_switch_overshoot_speed
            )
            near_end_switch = (
                self._last_progress_near_segment_end(reference, self.active_segment)
                and pos_err <= self.cfg.segment_stop_radius
                and yaw_err <= self.cfg.segment_switch_yaw_error
                and speed_err <= self.cfg.segment_switch_overshoot_speed
            )
            future_segment = self._near_future_segment(reference, pose)
            future_segment_switch = (
                future_segment is not None
                and future_segment == self.active_segment + 1
                and pos_err <= self.cfg.segment_stop_radius
                and yaw_err <= self.cfg.segment_switch_yaw_error
                and speed_err <= self.cfg.segment_switch_overshoot_speed
            )
            if exact_switch or overshoot_switch or near_end_switch:
                self.active_segment += 1
                self.last_nearest_idx = reference.segment_start_index(self.active_segment)
                continue
            if future_segment_switch:
                self.active_segment += 1
                self.last_nearest_idx = reference.segment_start_index(self.active_segment)
            break

    def _nearest_progress_index(self, reference: ReferenceTrajectory, x: float, y: float) -> int:
        start_seg = reference.segment_start_index(self.active_segment)
        end_seg = reference.segment_end_index(self.active_segment) + 1
        self.last_nearest_idx = int(np.clip(self.last_nearest_idx, start_seg, end_seg - 1))
        start = max(start_seg, self.last_nearest_idx - self.cfg.nearest_backtrack)
        end = min(end_seg, self.last_nearest_idx + max(self.cfg.nearest_forward, self.cfg.nearest_backtrack + 1))
        dist = (reference.x[start:end] - x) ** 2 + (reference.y[start:end] - y) ** 2
        idx = max(self.last_nearest_idx, start + int(np.argmin(dist)))
        idx = int(np.clip(idx, start_seg, end_seg - 1))
        self.last_nearest_idx = idx
        return idx

    def _near_future_segment(self, reference: ReferenceTrajectory, pose: np.ndarray) -> int | None:
        future_start = reference.segment_end_index(self.active_segment) + 1
        if future_start >= len(reference.time):
            return None
        future_end = min(len(reference.time), future_start + max(self.cfg.nearest_forward, self.cfg.nearest_backtrack + 1))
        dist = (reference.x[future_start:future_end] - pose[0]) ** 2 + (reference.y[future_start:future_end] - pose[1]) ** 2
        if dist.size == 0:
            return None
        local_idx = int(np.argmin(dist))
        if float(np.sqrt(dist[local_idx])) > self.cfg.segment_stop_radius:
            return None
        segment = int(reference.segment[future_start + local_idx])
        if segment <= self.active_segment:
            return None
        return segment

    def _last_progress_near_segment_end(self, reference: ReferenceTrajectory, segment_id: int) -> bool:
        start_idx = reference.segment_start_index(segment_id)
        end_idx = reference.segment_end_index(segment_id)
        window = max(2, int(self.cfg.nearest_backtrack))
        return start_idx <= self.last_nearest_idx and self.last_nearest_idx >= end_idx - window

    def _segment_end_overrun(self, reference: ReferenceTrajectory, segment_id: int, pose: np.ndarray) -> float:
        end_idx = reference.segment_end_index(segment_id)
        start_idx = reference.segment_start_index(segment_id)
        prev_idx = max(start_idx, end_idx - 1)
        tangent = np.array(
            [
                reference.x[end_idx] - reference.x[prev_idx],
                reference.y[end_idx] - reference.y[prev_idx],
            ],
            dtype=float,
        )
        norm = float(np.linalg.norm(tangent))
        if norm < 1e-9:
            return -np.inf
        offset = np.array([pose[0] - reference.x[end_idx], pose[1] - reference.y[end_idx]], dtype=float)
        return float(np.dot(offset, tangent / norm))


def _yaw_near(yaw: float, anchor: float) -> float:
    return float(anchor + wrap_angle_scalar(yaw - anchor))
