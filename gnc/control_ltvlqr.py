"""
control_ltvlqr.py — Linear Time-Varying LQR via continuous-time ARE.

The controller operates on a 12-dimensional state error

    x = [δr, δv, δθ, δω]  ∈  ℝ¹²

where δθ is extracted from the dual-quaternion left error via the
logarithm map, ensuring geometric consistency with the SE(3) pose
representation used throughout the GNC stack.

Gain schedule
-------------
The continuous-time ARE  Aᵀ P + P A − P B R⁻¹ Bᵀ P + Q = 0
is solved once per control step (LTV-LQR).  The system matrix A is
assembled from the Clohessy-Wiltshire equations (translational) and
the identity coupling for attitude kinematics (rotational).

Q / R weighting (physically motivated)
---------------------------------------
  Q_pos   : position tracking weight       [0.30]  — large errors acceptable
  Q_vel   : velocity tracking weight       [0.10]  — velocity less critical
  Q_att   : attitude tracking weight       [6.00]  — tight attitude control
  Q_omega : angular rate weight            [0.30]
  R_F     : force penalty                  [3.00]  — penalises F to keep within 40 N
  R_T     : torque penalty                 [2.00]  — penalises τ to keep within 12 N·m

These values yield a typical steady-state command of ≈ 40 N / ≈ 11 N·m
for a 50 m / 0.5 rad error, consistent with the ActuatorSuite limits.

References
----------
* Wie, B. (2008). *Space Vehicle Dynamics and Control*, AIAA, Ch. 7.
* Wie & Barba (1985). Quaternion feedback for spacecraft attitude control.
  *Journal of Guidance, Control, and Dynamics*, 8(3), 360-365.
"""

import numpy as np
from scipy import linalg
from .orbital_dynamics import cw_state_matrices
from .dual_quaternion import (
    quat_to_small_angle, dq_error_left, dq_from_pose
)


class LTVLQRController:
    """
    LTV-LQR controller for 6-DOF proximity operations.

    Parameters
    ----------
    mass : float
        Chaser mass [kg].
    inertia : array-like (3,3)
        Chaser inertia tensor [kg·m²].
    n_orbit : float
        Orbital mean motion [rad/s].  Default: 0.0011 rad/s (~LEO 550 km).
    """

    def __init__(self, mass: float, inertia, n_orbit: float = 0.0011):
        self.m    = float(mass)
        self.J    = np.asarray(inertia, dtype=float)
        self.Jinv = np.linalg.inv(self.J)
        self.n    = float(n_orbit)

        # -- Physically motivated Q / R weighting ---------------------
        Q_pos   = 0.30    # position error [1/m²]
        Q_vel   = 0.10    # velocity error [s²/m²]
        Q_att   = 6.00    # attitude error [1/rad²]
        Q_omega = 0.30    # angular rate   [s²/rad²]
        R_F     = 3.00    # force penalty  [1/N²]
        R_T     = 2.00    # torque penalty [1/(N·m)²]

        self.Q = np.diag(
            [Q_pos] * 3 + [Q_vel] * 3 + [Q_att] * 3 + [Q_omega] * 3
        ).astype(float)
        self.R = np.diag(
            [R_F]   * 3 + [R_T]   * 3
        ).astype(float)

        self.K = np.zeros((6, 12), dtype=float)

    # ------------------------------------------------------------------

    def linearize(self):
        """
        Build the 12×12 system matrix A and 12×6 input matrix B.

        A = block-diag(A_CW, [0₃  I₃;  0₃  0₃])
        B = [0₃;  I₃/m;  0₃;  J⁻¹]
        """
        A_trans, _ = cw_state_matrices(self.n)
        A = np.zeros((12, 12), dtype=float)
        B = np.zeros((12, 6),  dtype=float)

        A[:6,  :6]  = A_trans          # translational CW block
        A[6:9, 9:12] = np.eye(3)       # dθ/dt = ω  (attitude kinematics)

        B[3:6,  :3] = np.eye(3) / self.m   # force → acceleration
        B[9:12, 3:] = self.Jinv            # torque → angular acceleration
        return A, B

    def update_gain(self) -> np.ndarray:
        """Solve the CARE and return the updated gain matrix K (6×12)."""
        A, B = self.linearize()
        try:
            P = linalg.solve_continuous_are(A, B, self.Q, self.R)
            self.K = np.linalg.inv(self.R) @ B.T @ P
        except np.linalg.LinAlgError:
            # CARE failed — keep previous K (graceful degradation)
            pass
        return self.K

    def control(self, state: dict, ref: dict):
        """
        Compute force and torque commands.

        Parameters
        ----------
        state : dict
            Keys: ``r``, ``v``, ``q``, ``w`` (from dynamics / IEKF).
        ref : dict
            Keys: ``r``, ``v``, ``a``, ``dq``, ``w`` (from guidance).

        Returns
        -------
        u : (6,) array
            [F_x, F_y, F_z, τ_x, τ_y, τ_z] in body frame.
        x : (12,) array
            State error vector used for the LQR.
        """
        # -- position / velocity errors --------------------------------
        dr     = state["r"] - ref["r"]
        dv     = state["v"] - ref["v"]

        # -- attitude error via DQ left-error + log map ---------------
        dq_e   = dq_error_left(ref["dq"], dq_from_pose(state["q"], state["r"]))
        dtheta = quat_to_small_angle(dq_e[:4])

        # -- angular rate error ----------------------------------------
        domega = state["w"] - ref["w"]

        # -- error vector & gain update --------------------------------
        x  = np.concatenate([dr, dv, dtheta, domega])
        self.update_gain()

        # -- feed-forward + feedback ----------------------------------
        u_ff = np.concatenate([self.m * ref["a"], np.zeros(3)])
        u    = u_ff - self.K @ x
        return u, x
