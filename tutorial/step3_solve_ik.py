"""
TUTORIAL STEP 3 — Solve IK along the heart, save joint trajectory
==================================================================

For each waypoint on the heart curve (step 2), solve IK (step 1) to
get a joint vector. Warm-start each frame from the previous solution
so the joint trajectory is smooth.

Outputs:
  - data/heart_joints.npy        (N, 5)  joint trajectory, radians
  - data/heart_targets.npy       (N, 3)  the EE target points
  - data/heart_ee_reached.npy    (N, 3)  what FK says we actually hit
  - data/heart_ik_errors.npy     (N,)    per-frame position residual (m)

Run with:

    python step3_solve_ik.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from step1_kinematics import ee_pos, ik, ARM_JOINT_NAMES
from step2_heart_trajectory import heart_3d


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-points", type=int, default=200,
                    help="number of heart waypoints")
    ap.add_argument("--scale", type=float, default=0.05,
                    help="heart size in meters (default 5 cm)")
    ap.add_argument("--cx", type=float, default=0.20)
    ap.add_argument("--cy", type=float, default=0.00)
    ap.add_argument("--cz", type=float, default=0.13)
    ap.add_argument("--plane", default="YZ", choices=["YZ", "XZ", "XY"])
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "data")
    args = ap.parse_args()

    target_pts = heart_3d(n_points=args.n_points,
                          scale=args.scale,
                          center=(args.cx, args.cy, args.cz),
                          plane=args.plane)
    print(f"Heart trajectory: {args.n_points} points, "
          f"plane={args.plane}, center=({args.cx},{args.cy},{args.cz}), "
          f"scale={args.scale*100:.1f} cm")
    print(f"  bbox: min={target_pts.min(0).round(3)}  "
          f"max={target_pts.max(0).round(3)}")

    q = np.zeros(5)
    joints = np.zeros((args.n_points, 5))
    reached = np.zeros((args.n_points, 3))
    errors = np.zeros(args.n_points)
    failures = 0

    for i, p_target in enumerate(target_pts):
        q, ok, iters, err = ik(p_target, q_init=q)
        joints[i] = q
        reached[i] = ee_pos(q)
        errors[i] = err
        if not ok:
            failures += 1
        if i % 25 == 0:
            print(f"  [{i:3d}/{args.n_points}]  target={p_target.round(4)}  "
                  f"reached={reached[i].round(4)}  err={err*1000:.4f} mm  "
                  f"iters={iters}")

    print(f"\nDone. Mean err={errors.mean()*1000:.4f} mm  "
          f"max err={errors.max()*1000:.4f} mm  "
          f"failures={failures}")

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "heart_joints.npy", joints)
    np.save(args.out / "heart_targets.npy", target_pts)
    np.save(args.out / "heart_ee_reached.npy", reached)
    np.save(args.out / "heart_ik_errors.npy", errors)
    print(f"Wrote {args.out}/heart_*.npy")
    print(f"Joint order: {ARM_JOINT_NAMES}")


if __name__ == "__main__":
    main()
