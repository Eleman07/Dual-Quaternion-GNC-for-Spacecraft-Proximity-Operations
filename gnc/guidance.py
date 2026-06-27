from dataclasses import dataclass
import numpy as np
from .dual_quaternion import quat_from_small_angle, dq_from_pose

@dataclass
class Reference:
    dq: np.ndarray
    r: np.ndarray
    v: np.ndarray
    a: np.ndarray
    omega: np.ndarray
    alpha: np.ndarray

def guide_tracking(t):
    from .orbital_dynamics import ellipse_reference
    r, v, a = ellipse_reference(t, radius=45.0, period=280.0, z_amp=10.0)
    q = quat_from_small_angle([0.05*np.sin(0.01*t), 0.05*np.cos(0.013*t), 0.35*np.sin(0.02*t)])
    omega = np.array([0.01*np.cos(0.01*t), -0.013*np.sin(0.013*t), 0.35*0.02*np.cos(0.02*t)], dtype=float)
    dq = dq_from_pose(q, r)
    return Reference(dq=dq, r=r, v=v, a=a, omega=omega, alpha=np.zeros(3))

def guide_rendezvous(t):
    tf = 260.0
    s = np.clip(t/tf, 0.0, 1.0)
    r0 = np.array([250.0, -180.0, 120.0], dtype=float)
    r = (1 - s)**2 * r0
    v = -2 * (1 - s) / tf * r0
    a = 2 * r0 / (tf * tf)
    q = quat_from_small_angle([0.15*(1-s), -0.08*(1-s), 0.12*np.sin(0.4*np.pi*s)])
    dq = dq_from_pose(q, r)
    return Reference(dq=dq, r=r, v=v, a=a, omega=np.zeros(3), alpha=np.zeros(3))

def guide_docking(t):
    tf = 180.0
    s = np.clip(t/tf, 0.0, 1.0)
    r0 = np.array([40.0, -12.0, 6.0], dtype=float)
    r = (1 - s)**3 * r0
    v = -3 * (1 - s)**2 * r0 / tf
    a = 6 * (1 - s) * r0 / (tf * tf)
    q = quat_from_small_angle([0.06*(1-s), 0.03*(1-s), -0.04*(1-s)])
    dq = dq_from_pose(q, r)
    return Reference(dq=dq, r=r, v=v, a=a, omega=np.zeros(3), alpha=np.zeros(3))

GUIDANCE = {
    "tracking": guide_tracking,
    "rendezvous": guide_rendezvous,
    "docking": guide_docking,
}
