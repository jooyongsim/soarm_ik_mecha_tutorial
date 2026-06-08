"""
TUTORIAL STEP 5 — Drive RViz with the heart trajectory
=======================================================

Publishes at 30 Hz:
  - /joint_states     (sensor_msgs/JointState)            — moves the arm
  - /heart_target     (visualization_msgs/Marker, LINE_STRIP) — red heart (latched)
  - /ee_trail         (visualization_msgs/Marker, LINE_STRIP) — bright trail
                       Grows as the arm moves, persists across loops so
                       the full heart shape stays drawn after one lap.
  - /ee_now           (visualization_msgs/Marker, SPHERE)  — current EE

Run with conda DEACTIVATED and ROS2 sourced:

    conda deactivate
    source /opt/ros/humble/setup.bash
    # in terminal A:
    ros2 launch so101_tutorial_heart/launch/display.launch.py
    # in terminal B:
    python3 so101_tutorial_heart/tutorial/step5_ros2_heart_publisher.py --loop

DEPENDENCY: rclpy + sensor_msgs + visualization_msgs + numpy
            (all available in ROS2 desktop install).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
# Make step1_kinematics importable
sys.path.insert(0, str(PROJECT_ROOT / "tutorial"))
from step1_kinematics import ee_pos, ARM_JOINT_NAMES   # noqa: E402

GRIPPER_NAME = "gripper"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joints-npy", type=Path,
                    default=DATA_DIR / "heart_joints.npy")
    ap.add_argument("--targets-npy", type=Path,
                    default=DATA_DIR / "heart_targets.npy")
    ap.add_argument("--rate", type=float, default=30.0)
    ap.add_argument("--loop", action="store_true")
    args = ap.parse_args()

    if not args.joints_npy.exists():
        raise SystemExit(
            f"\n[error] missing {args.joints_npy}\n"
            f"Run step 3 first:\n"
            f"    python {PROJECT_ROOT}/tutorial/step3_solve_ik.py\n"
        )

    try:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import JointState
        from visualization_msgs.msg import Marker
        from geometry_msgs.msg import Point
    except ImportError as e:
        raise SystemExit(
            "rclpy not available. Deactivate conda first, then "
            "`source /opt/ros/$ROS_DISTRO/setup.bash`."
        ) from e

    joints_arm = np.load(args.joints_npy)            # (N, 5) radians
    targets = np.load(args.targets_npy)               # (N, 3) m  (reference)
    n = joints_arm.shape[0]

    # Pre-compute the ACTUAL EE positions from FK (vs the IK targets).
    # These match `targets` to micrometers; using FK results is honest.
    ee_reached = np.stack([ee_pos(joints_arm[i]) for i in range(n)])
    print(f"Loaded {n} frames; pre-computed FK trail "
          f"(mean target-vs-reached error {np.linalg.norm(ee_reached-targets,axis=1).mean()*1000:.4f} mm).")

    rclpy.init()
    node: Node = rclpy.create_node("heart_publisher")
    # Use default QoS (RELIABLE / VOLATILE) for everything — matches what
    # RViz's Marker display expects out of the box. We publish all three
    # marker topics on every frame so RViz always has fresh data, even if
    # it subscribed after the publisher started.
    joint_pub = node.create_publisher(JointState, "/joint_states", 10)
    target_pub = node.create_publisher(Marker, "/heart_target", 10)
    trail_pub = node.create_publisher(Marker, "/ee_trail", 10)
    now_pub = node.create_publisher(Marker, "/ee_now", 10)

    joint_names = list(ARM_JOINT_NAMES) + [GRIPPER_NAME]

    # Reference heart marker (red). Republished every frame so RViz always
    # has a fresh copy regardless of when it subscribed.
    target_msg = Marker()
    target_msg.header.frame_id = "base_link"
    target_msg.ns = "heart_target"
    target_msg.id = 0
    target_msg.type = Marker.LINE_STRIP
    target_msg.action = Marker.ADD
    target_msg.scale.x = 0.003
    target_msg.color.r = 1.0
    target_msg.color.g = 0.25
    target_msg.color.b = 0.35
    target_msg.color.a = 1.0
    target_msg.pose.orientation.w = 1.0           # ← required, else RViz drops the marker
    target_msg.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                         for p in np.vstack([targets, targets[:1]])]
    print("Heart target prepared (will be republished each frame).")

    # Build the EE trail marker (grows as frames go by, persists across loops).
    trail_msg = Marker()
    trail_msg.header.frame_id = "base_link"
    trail_msg.ns = "ee_trail"
    trail_msg.id = 1
    trail_msg.type = Marker.LINE_STRIP
    trail_msg.action = Marker.ADD
    trail_msg.scale.x = 0.0035          # 3.5 mm line — clearly visible
    trail_msg.color.r = 1.0             # bright yellow → cyan gradient via alpha
    trail_msg.color.g = 0.95
    trail_msg.color.b = 0.2
    trail_msg.color.a = 1.0
    trail_msg.pose.orientation.w = 1.0

    # Current-EE marker (sphere)
    now_msg = Marker()
    now_msg.header.frame_id = "base_link"
    now_msg.ns = "ee_now"
    now_msg.id = 2
    now_msg.type = Marker.SPHERE
    now_msg.action = Marker.ADD
    now_msg.scale.x = now_msg.scale.y = now_msg.scale.z = 0.012
    now_msg.color.r = 1.0
    now_msg.color.g = 0.95
    now_msg.color.b = 0.2
    now_msg.color.a = 1.0
    now_msg.pose.orientation.w = 1.0

    period = 1.0 / args.rate
    i = 0
    laps = 0
    # Convert pre-computed FK trail to geometry_msgs/Point once.
    ee_points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                 for p in ee_reached]

    while rclpy.ok():
        now = node.get_clock().now().to_msg()

        # JointState (6-vec: 5 arm joints + gripper=0)
        js = JointState()
        js.header.stamp = now
        js.name = joint_names
        q6 = np.concatenate([joints_arm[i], [0.0]])
        js.position = q6.tolist()
        joint_pub.publish(js)

        # Reference heart (republished every frame for QoS robustness)
        target_msg.header.stamp = now
        target_pub.publish(target_msg)

        # EE trail — grow point-by-point on first lap, stay at full heart
        # afterward. Closes the loop on the final point of the first lap
        # so the heart looks closed in RViz.
        if laps == 0 and i >= 1:
            # LINE_STRIP needs ≥2 points to render
            trail_msg.points = ee_points[: i + 1]
        elif laps >= 1:
            trail_msg.points = ee_points + [ee_points[0]]   # closed heart
        else:
            # First-ever frame: stub with 2 identical points so RViz doesn't
            # complain about a 1-point LINE_STRIP.
            trail_msg.points = [ee_points[0], ee_points[0]]
        trail_msg.header.stamp = now
        trail_pub.publish(trail_msg)

        # Sphere at current EE
        ee_xyz = ee_reached[i]
        now_msg.header.stamp = now
        now_msg.pose.position.x = float(ee_xyz[0])
        now_msg.pose.position.y = float(ee_xyz[1])
        now_msg.pose.position.z = float(ee_xyz[2])
        now_pub.publish(now_msg)

        if i % 30 == 0:
            print(f"  lap {laps}  frame {i:3d}/{n}  "
                  f"q(deg)={np.round(np.rad2deg(joints_arm[i]),1).tolist()}  "
                  f"ee={ee_xyz.round(3).tolist()}")

        i += 1
        if i >= n:
            laps += 1
            if not args.loop:
                # Publish full closed heart one last time, then exit.
                trail_msg.points = ee_points + [ee_points[0]]
                trail_msg.header.stamp = node.get_clock().now().to_msg()
                trail_pub.publish(trail_msg)
                target_msg.header.stamp = trail_msg.header.stamp
                target_pub.publish(target_msg)
                break
            i = 0   # restart but DO NOT clear trail — heart persists

        rclpy.spin_once(node, timeout_sec=period)

    # Republish the target marker one more time so RViz keeps it.
    target_pub.publish(target_msg)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
