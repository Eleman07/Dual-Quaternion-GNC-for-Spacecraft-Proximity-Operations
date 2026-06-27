from dataclasses import dataclass
import numpy as np

@dataclass
class MissionConfig:
    name: str
    duration: float
    dt: float
    n_orbit: float
    mass: float = 1200.0

MISSIONS = {
    "tracking": MissionConfig("tracking", duration=260.0, dt=0.2, n_orbit=0.0011, mass=1200.0),
    "rendezvous": MissionConfig("rendezvous", duration=260.0, dt=0.2, n_orbit=0.0011, mass=1200.0),
    "docking": MissionConfig("docking", duration=180.0, dt=0.15, n_orbit=0.0011, mass=1200.0),
}

def initial_conditions(name):
    if name == "tracking":
        return dict(r=np.array([-55.0, 18.0, 8.0]), v=np.array([0.0, -0.05, 0.0]), q=np.array([1.0, 0.0, 0.0, 0.0]), w=np.array([0.02, 0.01, 0.015]))
    if name == "rendezvous":
        return dict(r=np.array([230.0, -160.0, 120.0]), v=np.array([-0.25, 0.10, -0.05]), q=np.array([0.99, 0.02, -0.03, 0.01]), w=np.array([0.03, -0.01, 0.015]))
    if name == "docking":
        return dict(r=np.array([35.0, -10.0, 5.0]), v=np.array([-0.08, 0.02, -0.03]), q=np.array([0.98, -0.05, 0.03, 0.02]), w=np.array([0.02, -0.015, 0.01]))
    raise ValueError(f"Unknown mission {name}")
