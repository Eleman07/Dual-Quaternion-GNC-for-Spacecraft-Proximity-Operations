# Dual-Quaternion GNC Framework

A complete Guidance, Navigation & Control (GNC) architecture for
spacecraft proximity operations (tracking, rendezvous, and docking),
built on the **dual-quaternion** (DQ) representation of SE(3).

Intended for use as a simulation and visualisation platform supporting a
PhD dissertation in Aerospace Engineering.

---

## Scientific framework

### Pose representation — Dual Quaternions on SE(3)

Rigid-body poses are encoded as unit dual quaternions

    q̂ = q_r + ε q_d,   q_r ∈ S³,  q_d ∈ ℝ⁴

where ε² = 0 (dual unit).  This representation is:

* **Singularity-free** — unlike Euler angles, valid globally.
* **Compact** — 8 scalars encode full SE(3) pose vs. 12 for a rotation
  matrix + translation vector.
* **Algebraically closed** — composition, inversion, and logarithm are
  closed-form (see `gnc/dual_quaternion.py`).

Key operations implemented:
- `dq_mul`, `dq_inv`      — SE(3) group product / inverse
- `dq_error_left`         — left-invariant error  δq̂ = q̂_ref⁻¹ ⊗ q̂
- `dq_log`, `dq_exp`      — Lie algebra map ↔ se(3)
- `dq_to_matrix`          — 4×4 homogeneous transform for OpenGL

References: Kenwright (2012); Daniilidis (1999); Sola et al. (2018).

### Guidance

Three polynomial / trigonometric reference generators:

| Scenario    | Profile                                   | Notes                         |
|-------------|-------------------------------------------|-------------------------------|
| Tracking    | Elliptic CW orbit + slow attitude sinusoids | Persistent tracking load     |
| Rendezvous  | Quadratic (1-s)² approach from 250 m      | Final approach R-bar          |
| Docking     | Cubic (1-s)³ from 40 m                    | Soft docking constraint       |

All references are expressed in the **Clohessy-Wiltshire (CW)** local
orbital frame (LVLH), consistent with the linearised dynamics.

### Dynamics

Translational: Euler integration of

    ṙ = v,   v̇ = F/m + a_CW(r, v; n)

Rotational (Euler's equation):

    J ω̇ = τ − ω × J ω

where J is the inertia dyadic.  Time integration uses a first-order
symplectic Euler step, sufficient for validation at Δt ≤ 0.2 s.

### Navigation — Invariant EKF (IEKF)

The `InvariantEKF` (`gnc/navigation_iekf.py`) follows the
**right-invariant EKF** paradigm of Barrau & Bonnabel (2017):

* Propagation via gyro/accelerometer integration with bias random-walk.
* Update from a pose sensor (e.g. LIDAR relative navigation) at 10 Hz.
* State error defined on the Lie group, giving improved linearisation
  consistency vs. a conventional EKF.

### Control — LTV-LQR

The `LTVLQRController` (`gnc/control_ltvlqr.py`) solves the
**continuous-time algebraic Riccati equation** (CARE) at each step:

    Pṁin  s.t.  Ȧᵀ P + P A − P B R⁻¹ Bᵀ P + Q = 0
    K = R⁻¹ Bᵀ P

State vector x ∈ ℝ¹²: [δr, δv, δθ, δω].
The attitude error δθ is obtained via the DQ log map — maintaining
geometric consistency with the global pose representation.

Actuator saturation is enforced: |F| ≤ 40 N, |τ| ≤ 12 N·m.


---

## Repository layout

```
Project80_DQ_GNC/
├── main.py               — CLI: run simulations, save CSV + figures
├── view.py               — CLI: launch ModernGL 3-D viewer
├── gnc/
│   ├── dual_quaternion.py  — SE(3) dual-quaternion algebra
│   ├── lie_algebra.py      — so(3) / se(3) hat / vee / exp / log
│   ├── se3.py              — PoseSE3 dataclass + compose / inverse
│   ├── orbital_dynamics.py — CW equations & elliptic reference
│   ├── guidance.py         — Tracking / rendezvous / docking generators
│   ├── dynamics.py         — SpacecraftDynamics (Euler integration)
│   ├── sensors.py          — Gyro + accel + pose sensor simulation
│   ├── navigation_iekf.py  — Invariant EKF
│   ├── control_ltvlqr.py   — LTV-LQR via continuous ARE
│   ├── actuators.py        — Force / torque saturation
│   ├── mission_manager.py  — Scenario configs & initial conditions
│   └── simulation.py       — run_mission / run_all + matplotlib export
├── viewer/
│   ├── __init__.py         — exports DQViewer
│   ├── renderer.py         — ModernGL WindowConfig (DQViewer)
│   ├── camera.py           — OrbitCamera (spherical coords)
│   ├── shaders.py          — GLSL sources (mesh, trail, skybox, gizmo)
│   └── skybox.py           — stub (skybox built in renderer)
├── assets/
│   ├── galaxy-night-landscape.jpg  — equirectangular skybox
│   ├── spacecraft.glb, target.glb, earth.glb  — placeholder GLB models
│   └── ASSET_SOURCES.md    — free/CC0 asset references
├── scenarios/              — thin wrappers for per-scenario entry points
├── tests/
│   ├── test_dual_quaternion.py — DQ algebra: 16 unit tests
│   └── test_orbital_dynamics.py — CW, RK4, IEKF: 8 unit tests
├── papers/                 — scientific PDF report
└── results/
    ├── csv/                — time-history CSVs (t, r, v, q, ω, F, τ)
    └── figures/            — trajectory, error, and control plots (PNG)
```

---

## Quick start

```bash
# 1. Install Python dependencies
pip install numpy scipy matplotlib moderngl moderngl-window pillow

# 2. Run unit tests (24 tests)
python -m pytest tests/ -v

# 3. Run all three simulations and save results
python main.py --scenario all

# 3. Launch the 3-D viewer (rendezvous scenario, 2× speed)
python view.py --scenario rendezvous --speed 2

# 4. View a different scenario
python view.py --scenario docking --speed 1
```

### Viewer controls

| Action        | Control                     |
|---------------|-----------------------------|
| Orbit         | Left-mouse drag             |
| Pan           | Right-mouse drag            |
| Zoom          | Scroll wheel                |
| Pause/resume  | `SPACE`                     |
| Rewind        | `R`                         |
| Speed ×2 / ÷2 | `+` / `-`                   |
| Quit          | `ESC`                       |

---

## Dependencies

| Package            | Purpose                                  | Version tested |
|--------------------|------------------------------------------|----------------|
| numpy              | Numerical arrays                         | ≥ 1.24         |
| scipy              | Continuous CARE solver (linalg.solve_continuous_are) | ≥ 1.10 |
| matplotlib         | 2-D result plots                         | ≥ 3.7          |
| moderngl           | OpenGL 3.3 core context                  | ≥ 5.10         |
| moderngl-window    | Cross-platform windowing + input events  | ≥ 3.1          |
| pillow             | Texture image loading                    | ≥ 9.0          |

All dependencies are available on PyPI and free / open-source.

---

## Replacing placeholder assets

The `.glb` files in `assets/` are minimal placeholders.  Replace them
with high-fidelity NASA 3-D models (links in `assets/ASSET_SOURCES.md`)
for publication-quality renders.  The viewer currently uses procedural
spheres for geometry; to load `.glb` meshes, use `self.load_scene()` in
`viewer/renderer.py` after registering the asset directory with
`mglw.resources.register_scene_dir`.

---

## References

1. Kenwright, B. (2012). *A Beginners Guide to Dual-Quaternions.*
2. Daniilidis, K. (1999). Hand-Eye Calibration Using Dual Quaternions. *IJRR*.
3. Sola, J., Deray, J., & Atchuthan, D. (2018). *A micro Lie theory for state estimation in robotics.* arXiv:1812.01537.
4. Barrau, A. & Bonnabel, S. (2017). The Invariant Extended Kalman Filter as a Stable Observer. *IEEE TAC*.
5. Clohessy, W. H. & Wiltshire, R. S. (1960). Terminal Guidance System for Satellite Rendezvous. *Journal of the Aerospace Sciences*.
6. Wie, B. (2008). *Space Vehicle Dynamics and Control* (2nd ed.). AIAA.
