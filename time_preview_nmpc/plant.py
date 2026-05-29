from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .math_utils import clamp, wrap_angle_scalar


@dataclass(frozen=True)
class PlantConfig:
    dt: float = 0.05
    v_min: float = -1.0
    v_max: float = 1.0
    kappa_max: float = 1.05
    max_accel: float = 2.0
    max_kappa_rate: float = 3.0
    velocity_delay: float = 0.322
    curvature_delay: float = 0.178
    tau_velocity: float = 0.195
    tau_curvature: float = 0.186


@dataclass
class PlantState:
    x: float
    y: float
    yaw: float
    v: float = 0.0
    kappa: float = 0.0

    def as_observation(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "yaw": self.yaw, "v": self.v, "kappa": self.kappa}


@dataclass(frozen=True)
class PlantStepInfo:
    delayed_v: float
    delayed_kappa: float
    actual_v: float
    actual_kappa: float


class DelayedAckermannPlant:
    """Ackermann plant with pure command delay and first-order actuator response."""

    def __init__(self, config: PlantConfig | None = None) -> None:
        self.cfg = config or PlantConfig()
        self.dv = max(1, int(round(self.cfg.velocity_delay / self.cfg.dt)))
        self.dkappa = max(1, int(round(self.cfg.curvature_delay / self.cfg.dt)))
        self.v_queue: deque[float] = deque([0.0] * self.dv, maxlen=self.dv)
        self.kappa_queue: deque[float] = deque([0.0] * self.dkappa, maxlen=self.dkappa)
        self.last_cmd_v = 0.0
        self.last_cmd_kappa = 0.0
        self.state = PlantState(0.0, 0.0, 0.0)

    def reset(self, x: float, y: float, yaw: float) -> None:
        self.state = PlantState(float(x), float(y), wrap_angle_scalar(yaw), 0.0, 0.0)
        self.v_queue.clear()
        self.kappa_queue.clear()
        self.v_queue.extend([0.0] * self.dv)
        self.kappa_queue.extend([0.0] * self.dkappa)
        self.last_cmd_v = 0.0
        self.last_cmd_kappa = 0.0

    def observe(self) -> dict[str, float]:
        return self.state.as_observation()

    def step(self, cmd_v: float, cmd_kappa: float) -> PlantStepInfo:
        cmd_v = self._limit_v_command(cmd_v)
        cmd_kappa = self._limit_kappa_command(cmd_kappa)

        delayed_v = float(self.v_queue[-1])
        delayed_kappa = float(self.kappa_queue[-1])
        alpha_v = min(self.cfg.dt / max(self.cfg.tau_velocity, 1e-6), 1.0)
        alpha_k = min(self.cfg.dt / max(self.cfg.tau_curvature, 1e-6), 1.0)
        v = self.state.v + alpha_v * (delayed_v - self.state.v)
        kappa = self.state.kappa + alpha_k * (delayed_kappa - self.state.kappa)
        v = clamp(v, self.cfg.v_min, self.cfg.v_max)
        kappa = clamp(kappa, -self.cfg.kappa_max, self.cfg.kappa_max)

        x = self.state.x + self.cfg.dt * v * np.cos(self.state.yaw)
        y = self.state.y + self.cfg.dt * v * np.sin(self.state.yaw)
        yaw = wrap_angle_scalar(self.state.yaw + self.cfg.dt * v * kappa)
        self.state = PlantState(float(x), float(y), yaw, float(v), float(kappa))

        self.v_queue.appendleft(cmd_v)
        self.kappa_queue.appendleft(cmd_kappa)
        self.last_cmd_v = cmd_v
        self.last_cmd_kappa = cmd_kappa
        return PlantStepInfo(delayed_v, delayed_kappa, float(v), float(kappa))

    def _limit_v_command(self, cmd_v: float) -> float:
        max_delta = self.cfg.max_accel * self.cfg.dt
        limited = clamp(cmd_v, self.last_cmd_v - max_delta, self.last_cmd_v + max_delta)
        return clamp(limited, self.cfg.v_min, self.cfg.v_max)

    def _limit_kappa_command(self, cmd_kappa: float) -> float:
        max_delta = self.cfg.max_kappa_rate * self.cfg.dt
        limited = clamp(cmd_kappa, self.last_cmd_kappa - max_delta, self.last_cmd_kappa + max_delta)
        return clamp(limited, -self.cfg.kappa_max, self.cfg.kappa_max)

