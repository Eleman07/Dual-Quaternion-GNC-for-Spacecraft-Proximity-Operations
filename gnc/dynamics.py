"""
dynamics.py — SpacecraftDynamics with RK4 integration.

Translational dynamics include the Clohessy-Wiltshire acceleration
so the relative-frame equations of motion are physically consistent.
Rotational dynamics use Euler's equation with RK4.
"""

import numpy as np
from .dual_quaternion import (
    quat_mul, quat_normalize, quat_from_small_angle,
    dq_from_pose, dq_to_matrix,
)
from .orbital_dynamics import cw_acceleration


class SpacecraftDynamics:
    """
    6-DOF spacecraft in the CW (LVLH) relative frame.

    Translation:
        ṙ = v
        v̇ = F/m + a_CW(r, v; n)

    Rotation (Euler's equation):
        J ω̇ = τ − ω × Jω

    Both ODEs are integrated with classical RK4 at each step.

    Parameters
    ----------
    mass    : float    Chaser mass [kg].
    inertia : (3,3)   Inertia tensor [kg·m²].  Diagonal if None.
    dt      : float   Default time step [s].
    n_orbit : float   Orbital mean motion [rad/s].
    """

    def __init__(self, mass=1200.0, inertia=None, dt=0.1, n_orbit=0.0011):
        self.m     = float(mass)
        self.J     = np.diag([900.0, 850.0, 700.0]) if inertia is None \
                     else np.asarray(inertia, dtype=float)
        self.Jinv  = np.linalg.inv(self.J)
        self.dt    = float(dt)
        self.n     = float(n_orbit)

        # State
        self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self.r = np.zeros(3, dtype=float)
        self.v = np.zeros(3, dtype=float)
        self.w = np.zeros(3, dtype=float)

    # ------------------------------------------------------------------

    def pose_dq(self):
        return dq_from_pose(self.q, self.r)

    def body_to_world(self):
        return dq_to_matrix(self.pose_dq())

    # ------------------------------------------------------------------
    # RK4 integration
    # ------------------------------------------------------------------

    def _trans_deriv(self, r, v, force):
        """Translational derivatives including CW acceleration."""
        a_cw = cw_acceleration(r, v, self.n)
        rdot = v
        vdot = force / self.m + a_cw
        return rdot, vdot

    def _rot_deriv(self, q, w, torque):
        """Rotational derivatives (Euler's equation + quaternion kinematics)."""
        wdot  = self.Jinv @ (torque - np.cross(w, self.J @ w))
        # Quaternion kinematics:  q̇ = 0.5 * q ⊗ [0, w]
        omega_quat = np.array([0.0, w[0], w[1], w[2]])
        qdot  = 0.5 * quat_mul(q, omega_quat)
        return qdot, wdot

    def step(self, force, torque, ref_accel=None, dt=None):
        """
        Advance dynamics by one time step using RK4.

        Parameters
        ----------
        force      : (3,) control force  [N]   in world/LVLH frame
        torque     : (3,) control torque [N·m] in body frame
        ref_accel  : ignored (kept for API compatibility)
        dt         : override time step [s]
        """
        dt = self.dt if dt is None else float(dt)
        r, v, q, w = self.r.copy(), self.v.copy(), self.q.copy(), self.w.copy()

        # --- Translational RK4 ---
        k1r, k1v = self._trans_deriv(r, v, force)
        k2r, k2v = self._trans_deriv(r + 0.5*dt*k1r, v + 0.5*dt*k1v, force)
        k3r, k3v = self._trans_deriv(r + 0.5*dt*k2r, v + 0.5*dt*k2v, force)
        k4r, k4v = self._trans_deriv(r +     dt*k3r, v +     dt*k3v, force)

        self.r = r + (dt/6.0) * (k1r + 2*k2r + 2*k3r + k4r)
        self.v = v + (dt/6.0) * (k1v + 2*k2v + 2*k3v + k4v)

        # --- Rotational RK4 ---
        k1q, k1w = self._rot_deriv(q, w, torque)
        k2q, k2w = self._rot_deriv(
            quat_normalize(q + 0.5*dt*k1q), w + 0.5*dt*k1w, torque)
        k3q, k3w = self._rot_deriv(
            quat_normalize(q + 0.5*dt*k2q), w + 0.5*dt*k2w, torque)
        k4q, k4w = self._rot_deriv(
            quat_normalize(q +     dt*k3q), w +     dt*k3w, torque)

        self.q = quat_normalize(q + (dt/6.0) * (k1q + 2*k2q + 2*k3q + k4q))
        self.w = w + (dt/6.0) * (k1w + 2*k2w + 2*k3w + k4w)

        return self.state()

    def state(self):
        return dict(
            q  = self.q.copy(),
            r  = self.r.copy(),
            v  = self.v.copy(),
            w  = self.w.copy(),
            dq = self.pose_dq(),
        )
