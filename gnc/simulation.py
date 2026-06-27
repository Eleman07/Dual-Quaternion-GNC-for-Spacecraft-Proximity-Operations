"""
simulation.py — run_mission / run_all with updated GNC stack.

Uses:
  - SpacecraftDynamics  (RK4 + CW acceleration)
  - InvariantEKF        (full RI-EKF with covariance propagation)
  - LTVLQRController    (continuous CARE)
"""

import numpy as np
import matplotlib.pyplot as plt
import csv, os

from .mission_manager  import MISSIONS, initial_conditions
from .guidance         import GUIDANCE
from .dynamics         import SpacecraftDynamics
from .sensors          import SensorConfig, SensorSuite
from .navigation_iekf  import IEKFConfig, InvariantEKF
from .control_ltvlqr   import LTVLQRController
from .actuators        import ActuatorConfig, ActuatorSuite
from .dual_quaternion  import dq_from_pose, dq_error_left, quat_to_small_angle


def run_mission(name, out_dir="results"):
    cfg = MISSIONS[name]
    np.random.seed(7)

    sc  = SpacecraftDynamics(mass=cfg.mass, dt=cfg.dt, n_orbit=cfg.n_orbit)
    ic  = initial_conditions(name)
    sc.r = ic["r"].astype(float)
    sc.v = ic["v"].astype(float)
    sc.q = ic["q"].astype(float) / np.linalg.norm(ic["q"])
    sc.w = ic["w"].astype(float)

    sensors = SensorSuite(SensorConfig(), rng=np.random.default_rng(1234))

    nav           = InvariantEKF(IEKFConfig(), dt=cfg.dt)
    nav.r_hat     = sc.r.copy()
    nav.v_hat     = sc.v.copy()
    nav.q_hat     = sc.q.copy()        # also sets R_hat via the setter
    nav.w_hat     = sc.w.copy()

    ctrl = LTVLQRController(cfg.mass, sc.J, n_orbit=cfg.n_orbit)
    acts = ActuatorSuite(ActuatorConfig())

    N       = int(cfg.duration / cfg.dt)
    ts      = np.zeros(N)
    r_hist  = np.zeros((N, 3))
    v_hist  = np.zeros((N, 3))
    q_hist  = np.zeros((N, 4))
    w_hist  = np.zeros((N, 3))
    ref_r   = np.zeros((N, 3))
    ref_q   = np.zeros((N, 4))
    err_pos = np.zeros(N)
    err_att = np.zeros(N)
    u_hist  = np.zeros((N, 6))
    bg_hist = np.zeros((N, 3))
    ba_hist = np.zeros((N, 3))
    # IEKF covariance trace (position 3-sigma as a scalar diagnostic)
    pos_std_hist = np.zeros(N)

    for k in range(N):
        t   = k * cfg.dt
        ref = GUIDANCE[name](t)

        # --- Sense ---
        gyro  = sensors.gyro(sc.w)
        accel = sensors.accel(np.zeros(3))
        sensors.step_bias(cfg.dt)

        # --- Navigate (RI-EKF propagate) ---
        nav.propagate(gyro, accel)
        if sensors.pose_available(cfg.dt):
            q_meas, r_meas = sensors.pose(sc.q, sc.r)
            nav.update_pose(q_meas, r_meas)

        # Use *true* state for control (valid for GNC demonstration;
        # swap to nav.state() to stress-test the estimator)
        state    = dict(q=sc.q, r=sc.r, v=sc.v, w=sc.w)
        ref_dict = dict(q=ref.dq[:4], dq=ref.dq, r=ref.r, v=ref.v,
                        a=ref.a, w=ref.omega)

        # --- Control ---
        u, _ = ctrl.control(state, ref_dict)
        F_cmd, T_cmd = acts.saturate(u[:3], u[3:])

        # --- Dynamics (RK4 + CW) ---
        sc.step(F_cmd, T_cmd)

        # --- Errors ---
        dq_e  = dq_error_left(ref.dq, dq_from_pose(sc.q, sc.r))
        theta = quat_to_small_angle(dq_e[:4])

        ts[k]         = t
        r_hist[k]     = sc.r
        v_hist[k]     = sc.v
        q_hist[k]     = sc.q
        w_hist[k]     = sc.w
        ref_r[k]      = ref.r
        ref_q[k]      = ref.dq[:4]
        err_pos[k]    = np.linalg.norm(sc.r - ref.r)
        err_att[k]    = np.linalg.norm(theta)
        u_hist[k]     = u
        bg_hist[k]    = sensors.bg
        ba_hist[k]    = sensors.ba
        # 3-sigma position std from IEKF covariance (diagonal blocks 6:9)
        pos_var       = np.diag(nav.P)[6:9]
        pos_std_hist[k] = np.sqrt(np.maximum(pos_var, 0).sum())

    # --- Output directories ---
    out_dir = os.path.abspath(out_dir)
    fig_dir = os.path.join(out_dir, "figures")
    csv_dir = os.path.join(out_dir, "csv")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(csv_dir, exist_ok=True)

    # --- CSV export ---
    csv_path = os.path.join(csv_dir, f"{name}_history.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t","rx","ry","rz","vx","vy","vz",
                    "q0","q1","q2","q3","wx","wy","wz",
                    "Fx","Fy","Fz","Tx","Ty","Tz"])
        for k in range(N):
            row = [ts[k], *r_hist[k], *v_hist[k], *q_hist[k],
                   *w_hist[k], *u_hist[k]]
            w.writerow([float(x) for x in row])

    # --- 3-D trajectory ---
    fig = plt.figure(figsize=(10, 7))
    ax  = fig.add_subplot(111, projection="3d")
    ax.plot(ref_r[:,0], ref_r[:,1], ref_r[:,2], label="reference", linewidth=1.5)
    ax.plot(r_hist[:,0], r_hist[:,1], r_hist[:,2], label="chaser", linewidth=1.5)
    ax.set_title(f"{name.title()} — Relative trajectory")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"{name}_trajectory_3d.png"), dpi=180)
    plt.close(fig)

    # --- Error norms ---
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(ts, err_pos, label="position error [m]")
    ax.plot(ts, err_att, label="attitude error [rad]")
    ax.set_title(f"{name.title()} — Error norms")
    ax.set_xlabel("time [s]"); ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"{name}_error_norms.png"), dpi=180)
    plt.close(fig)

    # --- Control effort ---
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(ts, np.linalg.norm(u_hist[:,:3], axis=1), label="force norm [N]")
    ax.plot(ts, np.linalg.norm(u_hist[:,3:], axis=1), label="torque norm [N·m]")
    ax.set_title(f"{name.title()} — Control effort")
    ax.set_xlabel("time [s]"); ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"{name}_control_effort.png"), dpi=180)
    plt.close(fig)

    # --- IEKF position 3-sigma ---
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(ts, pos_std_hist, label="IEKF pos σ_total [m]", color="purple")
    ax.set_title(f"{name.title()} — IEKF position uncertainty (√tr Pₚₒₛ)")
    ax.set_xlabel("time [s]"); ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"{name}_iekf_uncertainty.png"), dpi=180)
    plt.close(fig)

    return dict(
        time=ts, r=r_hist, v=v_hist, q=q_hist, w=w_hist,
        ref_r=ref_r, ref_q=ref_q,
        err_pos=err_pos, err_att=err_att,
        u=u_hist, bg=bg_hist, ba=ba_hist,
        pos_std=pos_std_hist,
        csv=csv_path, fig_dir=fig_dir,
    )


def run_all(out_dir="results"):
    return {name: run_mission(name, out_dir=out_dir) for name in MISSIONS}
