#!/usr/bin/env python3
"""
view.py — Launch the ModernGL / moderngl-window 3-D viewer for Project80.

Usage
-----
    python view.py [--scenario {tracking,rendezvous,docking}]
                   [--speed SPEED]
                   [--no-sim]      # open viewer with placeholder data

The script:
  1. Runs the selected GNC simulation (or loads pre-existing CSV results).
  2. Injects the trajectory arrays into DQViewer._sim_data.
  3. Calls moderngl_window.run_window_config(DQViewer).

Controls
--------
  LMB drag  — orbit      RMB drag — pan       Scroll — zoom
  SPACE      — pause      R        — rewind     +/-    — speed
  ESC        — quit
"""

import argparse
import sys
import os
import numpy as np

# ── Ensure project root is on path ────────────────────────────────────────────
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# ── Parse arguments ───────────────────────────────────────────────────────────
ap = argparse.ArgumentParser(description="Project80 DQ-GNC 3-D Viewer")
ap.add_argument(
    "--scenario",
    choices=["tracking", "rendezvous", "docking"],
    default="rendezvous",
    help="GNC scenario to visualise (default: rendezvous)",
)
ap.add_argument(
    "--speed",
    type=float,
    default=2.0,
    help="Initial playback speed multiplier (default: 2.0)",
)
ap.add_argument(
    "--no-sim",
    action="store_true",
    help="Skip simulation; open viewer with placeholder data",
)
ap.add_argument(
    "--out",
    default="results",
    help="Results output directory (default: results)",
)
# NOTE: moderngl_window.run_window_config() does its OWN argparse pass later
# (for -wnd/-fs/-vs/-r/-hd/-s/-c/--size/--size_mult/--backend) by reading
# sys.argv again. If we don't separate "our" args from "its" args here,
# anything we already consumed (--scenario, --speed, --no-sim, --out) shows
# up to moderngl_window's parser as "unrecognized arguments" and crashes.
# parse_known_args() lets us keep only the leftover argv for that later pass.
args, _mglw_argv = ap.parse_known_args()

# ── Run or load simulation ────────────────────────────────────────────────────

if args.no_sim:
    print("[view] Using placeholder trajectory data.")
    N = 300
    t = np.linspace(0, 260, N)
    r = np.column_stack([
        40 * np.cos(2 * np.pi * t / 260),
        0.7 * 40 * np.sin(2 * np.pi * t / 260),
        8 * np.sin(np.pi * t / 260),
    ]).astype(np.float32)
    q = np.tile([1.0, 0.0, 0.0, 0.0], (N, 1)).astype(np.float32)
    sim_data = dict(r=r, q=q, ref_r=r * 1.05, ref_q=q, time=t)

else:
    # Check for existing CSV first to avoid re-running
    csv_path = os.path.join(_ROOT, args.out, "csv",
                            f"{args.scenario}_history.csv")
    if os.path.isfile(csv_path):
        print(f"[view] Loading existing results from {csv_path}")
        import csv as _csv
        rows = []
        with open(csv_path, newline="") as f:
            reader = _csv.DictReader(f)
            for row in reader:
                rows.append({k: float(v) for k, v in row.items()})
        ts  = np.array([row["t"]  for row in rows], dtype=np.float64)
        r_h = np.array([[row["rx"], row["ry"], row["rz"]] for row in rows], dtype=np.float32)
        q_h = np.array([[row["q0"], row["q1"], row["q2"], row["q3"]] for row in rows], dtype=np.float32)
        # Reference not stored in CSV — regenerate quickly
        from gnc.guidance import GUIDANCE
        from gnc.mission_manager import MISSIONS
        cfg = MISSIONS[args.scenario]
        ref_r = np.zeros_like(r_h)
        ref_q = np.zeros((len(ts), 4), dtype=np.float32)
        ref_q[:, 0] = 1.0
        for i, t in enumerate(ts):
            ref = GUIDANCE[args.scenario](t)
            ref_r[i] = ref.r.astype(np.float32)
            ref_q[i] = ref.dq[:4].astype(np.float32)
        sim_data = dict(r=r_h, q=q_h, ref_r=ref_r, ref_q=ref_q, time=ts)
    else:
        print(f"[view] Running '{args.scenario}' simulation …")
        from gnc.simulation import run_mission
        result = run_mission(args.scenario, out_dir=os.path.join(_ROOT, args.out))
        sim_data = dict(
            r=result["r"].astype(np.float32),
            q=result["q"].astype(np.float32),
            ref_r=result["ref_r"].astype(np.float32),
            ref_q=result["ref_q"].astype(np.float32),
            time=result["time"],
        )
        print(f"[view] Simulation complete — {len(sim_data['time'])} frames.")

# ── Inject data and launch viewer ─────────────────────────────────────────────

try:
    import moderngl_window as mglw
    from viewer.renderer import DQViewer
except ImportError as exc:
    sys.exit(f"[view] ERROR: {exc}\n"
             "Install dependencies:  pip install moderngl moderngl-window pillow")

DQViewer._sim_data = sim_data
DQViewer._speed    = args.speed   # picked up in __init__

print(f"[view] Launching viewer — scenario={args.scenario}, "
      f"frames={len(sim_data['time'])}, speed={args.speed}×")
print("       Controls: LMB=orbit  RMB=pan  Scroll=zoom  "
      "SPACE=pause  R=rewind  +/-=speed  ESC=quit")
sys.argv = [sys.argv[0]] + _mglw_argv

mglw.run_window_config(DQViewer)