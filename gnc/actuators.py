import numpy as np
from dataclasses import dataclass

@dataclass
class ActuatorConfig:
    force_max: float = 40.0
    torque_max: float = 12.0
    wheel_torque_max: float = 0.18

class ActuatorSuite:
    def __init__(self, cfg: ActuatorConfig):
        self.cfg = cfg

    def saturate(self, force_cmd, torque_cmd):
        F = np.clip(force_cmd, -self.cfg.force_max, self.cfg.force_max)
        T = np.clip(torque_cmd, -self.cfg.torque_max, self.cfg.torque_max)
        return F, T
