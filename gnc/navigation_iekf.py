"""
navigation_iekf.py — Right-Invariant Extended Kalman Filter (RI-EKF)

Implements the right-invariant EKF paradigm of Barrau & Bonnabel (2017)
for spacecraft pose estimation from IMU + relative pose sensor.

State: X = (R, v, p, b_g, b_a) on SE_2(3) × ℝ⁶
  R   ∈ SO(3)   — attitude (body-to-inertial)
  v   ∈ ℝ³     — velocity
  p   ∈ ℝ³     — position
  b_g ∈ ℝ³     — gyroscope bias
  b_a ∈ ℝ³     — accelerometer bias

Error state ξ ∈ ℝ¹⁵ defined on the right-invariant tangent space.

The key advantage over a standard EKF: the linearised error dynamics
(A matrix) depend only on the estimated state, not on the true state,
giving improved consistency and convergence guarantees.

References
----------
Barrau, A. & Bonnabel, S. (2017). The Invariant Extended Kalman Filter
  as a Stable Observer. *IEEE Transactions on Automatic Control*, 62(4).
Hartley, R. et al. (2020). Contact-aided Invariant Extended Kalman
  Filtering for Legged Robot State Estimation. *IJRR*.
"""

import numpy as np
from dataclasses import dataclass, field
from .dual_quaternion import (
    quat_mul, quat_normalize, quat_from_small_angle,
    quat_to_small_angle, dq_from_pose, dq_error_left,
    quat_to_rot, rot_to_quat, skew,
)


# ---------------------------------------------------------------------------
# Noise / tuning configuration
# ---------------------------------------------------------------------------

@dataclass
class IEKFConfig:
    # IMU propagation noise (continuous-time spectral densities)
    gyro_noise_density:      float = 2e-4    # rad/s/√Hz
    accel_noise_density:     float = 2e-3    # m/s²/√Hz
    gyro_bias_instability:   float = 1e-6    # rad/s²/√Hz
    accel_bias_instability:  float = 1e-5    # m/s³/√Hz

    # Pose-sensor measurement noise (std dev)
    pose_pos_noise:          float = 5e-3    # m
    pose_att_noise:          float = 5e-4    # rad

    # Initial covariance (diagonal std dev)
    init_pos_std:            float = 1.0     # m
    init_vel_std:            float = 0.1     # m/s
    init_att_std:            float = 1e-2    # rad
    init_bg_std:             float = 1e-4    # rad/s
    init_ba_std:             float = 1e-3    # m/s²


# ---------------------------------------------------------------------------
# Helper: SO(3) exponential (Rodrigues)
# ---------------------------------------------------------------------------

def _exp_so3(phi: np.ndarray) -> np.ndarray:
    a = np.linalg.norm(phi)
    if a < 1e-9:
        return np.eye(3) + skew(phi)
    K = skew(phi / a)
    return np.eye(3) + np.sin(a) * K + (1.0 - np.cos(a)) * (K @ K)


def _J_so3(phi: np.ndarray) -> np.ndarray:
    """Left Jacobian of SO(3)."""
    a = np.linalg.norm(phi)
    if a < 1e-9:
        return np.eye(3) + 0.5 * skew(phi)
    K = skew(phi / a)
    return (np.eye(3)
            + (1.0 - np.cos(a)) / a * K
            + (1.0 - np.sin(a) / a) * (K @ K))


# ---------------------------------------------------------------------------
# Right-Invariant EKF
# ---------------------------------------------------------------------------

class InvariantEKF:
    """
    Right-Invariant EKF for 6-DOF spacecraft proximity navigation.

    Propagation: IMU integration with bias random-walk model.
    Update:      Right-invariant innovation from a pose sensor (LIDAR / camera).

    The 15-dimensional error covariance P is propagated via the
    continuous-time Lyapunov equation, discretised with Euler:

        Ṗ = F P + P Fᵀ + Q_c      →    P_{k+1} = Φ P_k Φᵀ + Q_d

    where Φ ≈ I + F·Δt  and  Q_d ≈ Q_c·Δt (first-order ZOH).

    Error-state layout (15-dim):
        ξ[0:3]   — rotation error   φ
        ξ[3:6]   — velocity error   δv
        ξ[6:9]   — position error   δp
        ξ[9:12]  — gyro bias        δb_g
        ξ[12:15] — accel bias       δb_a
    """

    def __init__(self, cfg: IEKFConfig, dt: float):
        self.cfg = cfg
        self.dt  = float(dt)

        # ----- Estimated state ----------------------------------------
        self.R_hat  = np.eye(3, dtype=float)          # attitude matrix
        self.v_hat  = np.zeros(3, dtype=float)        # velocity
        self.r_hat  = np.zeros(3, dtype=float)        # position
        self.w_hat  = np.zeros(3, dtype=float)        # angular rate (IMU-corrected)
        self.bg_hat = np.zeros(3, dtype=float)        # gyro bias
        self.ba_hat = np.zeros(3, dtype=float)        # accel bias

        # ----- Error covariance (15×15) -------------------------------
        s = cfg
        P0_diag = np.concatenate([
            np.full(3, s.init_att_std**2),
            np.full(3, s.init_vel_std**2),
            np.full(3, s.init_pos_std**2),
            np.full(3, s.init_bg_std**2),
            np.full(3, s.init_ba_std**2),
        ])
        self.P = np.diag(P0_diag)

        # ----- Continuous-time process noise --------------------------
        sg  = cfg.gyro_noise_density**2
        sa  = cfg.accel_noise_density**2
        sbg = cfg.gyro_bias_instability**2
        sba = cfg.accel_bias_instability**2
        Qc_diag = np.concatenate([
            np.full(3, sg),   # rotation
            np.full(3, sa),   # velocity
            np.zeros(3),      # position (no direct noise)
            np.full(3, sbg),  # gyro bias
            np.full(3, sba),  # accel bias
        ])
        self.Qc = np.diag(Qc_diag)

        # ----- Measurement noise (pose sensor) ------------------------
        R_diag = np.concatenate([
            np.full(3, cfg.pose_att_noise**2),
            np.full(3, cfg.pose_pos_noise**2),
        ])
        self.R_noise = np.diag(R_diag)   # 6×6

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    @property
    def q_hat(self) -> np.ndarray:
        return rot_to_quat(self.R_hat)

    @q_hat.setter
    def q_hat(self, q: np.ndarray):
        self.R_hat = quat_to_rot(quat_normalize(q))

    def state(self) -> dict:
        return dict(
            q   = self.q_hat.copy(),
            r   = self.r_hat.copy(),
            v   = self.v_hat.copy(),
            w   = self.w_hat.copy(),
            bg  = self.bg_hat.copy(),
            ba  = self.ba_hat.copy(),
            P   = self.P.copy(),
        )

    # ------------------------------------------------------------------
    # Propagation  (IMU integration + covariance prediction)
    # ------------------------------------------------------------------

    def propagate(self, gyro_meas: np.ndarray, accel_meas: np.ndarray):
        """
        Propagate state and covariance one IMU step.

        Parameters
        ----------
        gyro_meas  : (3,) gyroscope measurement  [rad/s]
        accel_meas : (3,) accelerometer measurement [m/s²]  (body frame,
                     gravity NOT removed — assumes near-zero gravity in
                     the CW relative frame, consistent with orbital dynamics)
        """
        dt = self.dt
        R  = self.R_hat
        w  = gyro_meas  - self.bg_hat    # corrected angular rate
        a  = accel_meas - self.ba_hat    # corrected specific force

        # --- State integration (RK4 for attitude, Euler for v, p) ----
        # Attitude: Rodrigues exponential update
        dR    = _exp_so3(w * dt)
        R_new = R @ dR

        # Velocity + position: symplectic Euler (sufficient for 0.1–0.2 s)
        a_world  = R @ a                 # specific force in world frame
        v_new    = self.v_hat + a_world * dt
        r_new    = self.r_hat + self.v_hat * dt   # use old v for symplecticity

        self.R_hat  = R_new
        self.v_hat  = v_new
        self.r_hat  = r_new
        self.w_hat  = w.copy()

        # Biases: exponential decay random-walk (small regularisation)
        self.bg_hat *= (1.0 - 1e-5 * dt)
        self.ba_hat *= (1.0 - 1e-5 * dt)

        # --- Continuous-time system matrix F (15×15) ------------------
        # Right-invariant formulation: F depends on estimated state
        F = np.zeros((15, 15), dtype=float)

        #  φ̇  = -[w]×  φ  - δb_g
        F[0:3, 0:3]  = -skew(w)
        F[0:3, 9:12] = -np.eye(3)       # gyro bias coupling

        #  δv̇  = -R [a]× φ  - R δb_a
        F[3:6, 0:3]  = -R @ skew(a)
        F[3:6, 12:15] = -R              # accel bias coupling

        #  δṗ  = δv
        F[6:9, 3:6]  = np.eye(3)

        #  ḃ_g = 0  (random walk — captured by Qc)
        #  ḃ_a = 0

        # --- Discrete transition Φ ≈ I + F·dt ------------------------
        Phi = np.eye(15) + F * dt

        # --- Discrete process noise Q_d = Qc·dt ----------------------
        Qd = self.Qc * dt

        # --- Covariance prediction ------------------------------------
        self.P = Phi @ self.P @ Phi.T + Qd

        # Enforce symmetry (numerical hygiene)
        self.P = 0.5 * (self.P + self.P.T)

    # ------------------------------------------------------------------
    # Update  (right-invariant innovation from pose sensor)
    # ------------------------------------------------------------------

    def update_pose(self, q_meas: np.ndarray, r_meas: np.ndarray):
        """
        Right-invariant EKF update from an absolute pose measurement.

        The innovation is defined on the Lie group:
            δX = X̂⁻¹ ⊗ X_meas   (right error)

        which gives an innovation vector in se(3) via the log map.

        Parameters
        ----------
        q_meas : (4,) quaternion (w,x,y,z) — measured attitude
        r_meas : (3,) measured position [m]
        """
        R_meas = quat_to_rot(quat_normalize(q_meas))
        p_meas = np.asarray(r_meas, dtype=float)

        # Right-invariant innovation: δR = R̂ᵀ R_meas, δp = R̂ᵀ (p_meas - p̂)
        dR   = self.R_hat.T @ R_meas
        dp   = self.R_hat.T @ (p_meas - self.r_hat)

        # Log map of dR to get φ innovation
        phi_inn = self._log_so3(dR)    # (3,)
        innov   = np.concatenate([phi_inn, dp])   # (6,)

        # --- Observation matrix H (6×15) ------------------------------
        # Maps error state ξ to the right-invariant observation
        H = np.zeros((6, 15), dtype=float)
        H[0:3, 0:3]  = np.eye(3)     # rotation error → attitude meas
        H[3:6, 6:9]  = np.eye(3)     # position error → position meas

        # --- Innovation covariance S = H P Hᵀ + R -------------------
        S = H @ self.P @ H.T + self.R_noise    # (6×6)

        # --- Kalman gain K = P Hᵀ S⁻¹ (6×15)ᵀ → (15×6) ------------
        try:
            K = self.P @ H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return   # singular S — skip update

        # --- Error state correction ξ = K · innov -------------------
        xi = K @ innov    # (15,)

        # --- State update via exponential map ------------------------
        phi_corr  = xi[0:3]
        dv_corr   = xi[3:6]
        dp_corr   = xi[6:9]
        dbg_corr  = xi[9:12]
        dba_corr  = xi[12:15]

        self.R_hat  = self.R_hat  @ _exp_so3(phi_corr)
        self.v_hat  = self.v_hat  + dv_corr
        self.r_hat  = self.r_hat  + dp_corr
        self.bg_hat = self.bg_hat + dbg_corr
        self.ba_hat = self.ba_hat + dba_corr

        # Normalise attitude
        q_tmp       = rot_to_quat(self.R_hat)
        self.R_hat  = quat_to_rot(q_tmp)

        # --- Covariance update: Joseph form (numerically stable) ------
        I_KH = np.eye(15) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R_noise @ K.T
        self.P = 0.5 * (self.P + self.P.T)

    # ------------------------------------------------------------------
    # Internal helper
    # ------------------------------------------------------------------

    @staticmethod
    def _log_so3(R: np.ndarray) -> np.ndarray:
        """Logarithm map SO(3) → ℝ³ (axis-angle vector)."""
        c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
        a = np.arccos(c)
        if a < 1e-9:
            return np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]]) / 2.0
        return a / (2.0 * np.sin(a)) * np.array([
            R[2,1] - R[1,2],
            R[0,2] - R[2,0],
            R[1,0] - R[0,1],
        ])
