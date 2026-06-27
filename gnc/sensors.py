import numpy as np
from dataclasses import dataclass
from .dual_quaternion import quat_mul, quat_conj, quat_normalize, quat_from_small_angle

@dataclass
class SensorConfig:
    gyro_noise: float = 2e-4
    accel_noise: float = 2e-3
    pose_noise: float = 5e-4
    pose_rate_hz: float = 10.0
    gyro_bias_rw: float = 1e-6
    accel_bias_rw: float = 1e-5

class SensorSuite:
    def __init__(self, cfg: SensorConfig, rng=None):
        self.cfg = cfg
        self.rng = np.random.default_rng() if rng is None else rng
        self.bg = np.zeros(3, dtype=float)
        self.ba = np.zeros(3, dtype=float)
        self._pose_timer = 0.0

    def step_bias(self, dt):
        self.bg += self.rng.normal(0.0, self.cfg.gyro_bias_rw * np.sqrt(dt), 3)
        self.ba += self.rng.normal(0.0, self.cfg.accel_bias_rw * np.sqrt(dt), 3)

    def gyro(self, omega_true):
        return omega_true + self.bg + self.rng.normal(0.0, self.cfg.gyro_noise, 3)

    def accel(self, accel_true):
        return accel_true + self.ba + self.rng.normal(0.0, self.cfg.accel_noise, 3)

    def pose_available(self, dt):
        self._pose_timer += dt
        if self._pose_timer >= 1.0 / self.cfg.pose_rate_hz:
            self._pose_timer = 0.0
            return True
        return False

    def pose(self, q_true, p_true):
        dq = quat_from_small_angle(self.rng.normal(0.0, self.cfg.pose_noise, 3))
        q_meas = quat_normalize(quat_mul(dq, q_true))
        p_meas = p_true + self.rng.normal(0.0, self.cfg.pose_noise * 10.0, 3)
        return q_meas, p_meas
