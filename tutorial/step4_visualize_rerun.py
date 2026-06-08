"""
TUTORIAL STEP 4 — Animate the heart in the rerun 3D viewer
===========================================================

Loads the full SO-101 STL meshes via rerun's native Asset3D support
(no trimesh needed) and animates the arm tracing the heart shape.

What you see:
  - Fully rendered 3D SO-101 (every STL from the URDF)
  - Red dashed curve: the target heart trajectory
  - Cyan trail: where the EE has actually been
  - Yellow sphere: current EE position
  - Time-series plots of joint angles + EE coordinates

Run:
    python step4_visualize_rerun.py            # opens live rerun viewer
    python step4_visualize_rerun.py --save data/heart.rrd    # save recording

DEPENDENCY: numpy + rerun-sdk (pip install rerun-sdk).
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import rerun as rr

from step1_kinematics import fk, ee_pos, ARM_JOINT_NAMES


PROJECT_ROOT = Path(__file__).resolve().parent.parent
URDF_PATH = PROJECT_ROOT / "urdf" / "so101" / "so101_new_calib.urdf"
ASSETS_DIR = URDF_PATH.parent / "assets"

# Chain of LINKS (one extra link per joint frame plus base)
LINK_NAMES = [
    "base_link",         # frames[0]: world identity
    "shoulder_link",     # frames[1]: after shoulder_pan
    "upper_arm_link",    # frames[2]: after shoulder_lift
    "lower_arm_link",    # frames[3]: after elbow_flex
    "wrist_link",        # frames[4]: after wrist_flex
    "gripper_link",      # frames[5]: after wrist_roll
    "gripper_frame_link",# frames[6]: after fixed gripper_tip
]


# ──────────────────────────────────────────────────────────────────
# Parse the URDF <link><visual> blocks (mesh path + local origin).
# Tiny parser using xml.etree (Python stdlib) — no urdfpy needed.
# ──────────────────────────────────────────────────────────────────
def _parse_triplet(s, default=(0.0, 0.0, 0.0)):
    if s is None:
        return np.array(default, float)
    return np.array([float(x) for x in s.split()], float)


def Rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)

def Ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)

def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def rpy_to_R(r, p, y):
    return Rz(y) @ Ry(p) @ Rx(r)


def parse_link_visuals(urdf_path):
    """Return {link_name: [(stl_abs_path, R_3x3, t_3), ...]}."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    out = {}
    for link in root.findall("link"):
        name = link.get("name")
        items = []
        for v in link.findall("visual"):
            mesh = v.find("geometry/mesh")
            if mesh is None:
                continue
            fname = mesh.get("filename").lstrip("./")
            # URDF references "assets/foo.stl" relative to its own folder.
            abs_path = (urdf_path.parent / fname).resolve()
            origin = v.find("origin")
            xyz = _parse_triplet(origin.get("xyz") if origin is not None else None)
            rpy = _parse_triplet(origin.get("rpy") if origin is not None else None)
            R = rpy_to_R(*rpy)
            items.append((abs_path, R, xyz))
        out[name] = items
    return out


# ──────────────────────────────────────────────────────────────────
# Rerun helpers
# ──────────────────────────────────────────────────────────────────
def log_static_scene(link_visuals, joint_axes_size=0.025):
    """Log the static parts of the scene (meshes, ground, etc.)."""
    rr.log("/world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("/world/ground",
           rr.Boxes3D(centers=[[0, 0, -0.001]], sizes=[[1.0, 1.0, 0.001]],
                      colors=[[60, 60, 60]]),
           static=True)
    # Log every link's static-local Asset3Ds. Their world transform is
    # updated per frame via /world/arm/<link>.
    for link_name in LINK_NAMES:
        for i, (stl, R_local, t_local) in enumerate(link_visuals.get(link_name, [])):
            entity = f"/world/arm/{link_name}/visual_{i}"
            rr.log(entity, rr.Asset3D(path=str(stl)), static=True)
            T = np.eye(4); T[:3, :3] = R_local; T[:3, 3] = t_local
            rr.log(entity,
                   rr.Transform3D(translation=t_local, mat3x3=R_local,
                                  axis_length=0.0),
                   static=True)


def log_arm_pose(q, axis_length=0.02):
    """Per-frame: update every link's world transform from FK."""
    frames = fk(q, return_all=True)
    for i, link_name in enumerate(LINK_NAMES):
        T = frames[i]
        rr.log(f"/world/arm/{link_name}",
               rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3],
                              axis_length=axis_length))


# ──────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joints-npy", type=Path,
                    default=PROJECT_ROOT / "data" / "heart_joints.npy")
    ap.add_argument("--targets-npy", type=Path,
                    default=PROJECT_ROOT / "data" / "heart_targets.npy")
    ap.add_argument("--rate", type=float, default=30.0,
                    help="playback rate in Hz (controls timeline spacing)")
    ap.add_argument("--save", type=Path, default=None,
                    help="if set, write a .rrd recording (no live viewer)")
    args = ap.parse_args()

    if not args.joints_npy.exists():
        raise SystemExit(
            f"\n[error] missing {args.joints_npy}\n"
            f"Run step 3 first:\n"
            f"    python {PROJECT_ROOT}/tutorial/step3_solve_ik.py\n"
        )

    joints = np.load(args.joints_npy)
    targets = np.load(args.targets_npy)
    n = len(joints)
    print(f"Loaded {n} frames.")

    link_visuals = parse_link_visuals(URDF_PATH)
    print(f"Loaded URDF visuals: "
          f"{sum(len(v) for v in link_visuals.values())} STL meshes across "
          f"{len(link_visuals)} links.")

    rr.init("so101_heart_demo", spawn=args.save is None)
    if args.save is not None:
        rr.save(str(args.save))

    log_static_scene(link_visuals)

    # Log the heart target curve as a static reference line + dots.
    rr.log("/world/heart/target_line",
           rr.LineStrips3D([np.vstack([targets, targets[:1]])],  # close loop
                           colors=[[255, 60, 80]], radii=0.0018),
           static=True)
    rr.log("/world/heart/target_points",
           rr.Points3D(targets, colors=[[255, 60, 80]], radii=0.003),
           static=True)

    ee_trail = []
    for k in range(n):
        rr.set_time("frame", sequence=k)
        rr.set_time("time", timestamp=k / args.rate)

        q = joints[k]
        log_arm_pose(q)

        ee = ee_pos(q)
        ee_trail.append(ee.copy())
        if len(ee_trail) >= 2:
            rr.log("/world/heart/ee_trail",
                   rr.LineStrips3D([np.asarray(ee_trail)],
                                   colors=[[80, 200, 255]], radii=0.0022))
        rr.log("/world/heart/ee_now",
               rr.Points3D([ee], colors=[[255, 230, 80]], radii=0.007))

        # Scalar plots
        for jn, jv in zip(ARM_JOINT_NAMES, q):
            rr.log(f"/joints/{jn}", rr.Scalars(float(np.rad2deg(jv))))
        for axis_name, val in zip("xyz", ee):
            rr.log(f"/ee_position/{axis_name}", rr.Scalars(float(val)))

        if k % 25 == 0:
            print(f"  frame {k:3d}/{n}  q(deg)={np.round(np.rad2deg(q),1).tolist()}  "
                  f"ee={ee.round(3).tolist()}")

    print(f"\nDone. {n} frames logged.")
    if args.save:
        print(f"Saved rerun recording -> {args.save}")
    else:
        print("Live rerun viewer is open — scrub the timeline at the top.")


if __name__ == "__main__":
    main()
