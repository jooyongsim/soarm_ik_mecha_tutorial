# SO-101 Heart-Drawing Tutorial

A self-contained 5-step tutorial that teaches forward and inverse
kinematics on the SO-ARM 101 by **drawing a heart in 3D**. The same code
runs in two viewers:

1. **Rerun** (offline, single `pip install rerun-sdk`) — full 3D
   rendering of the SO-101 STL meshes + animated heart, scrub the
   timeline.
2. **RViz2** (ROS2 Humble) — same arm, same heart, native ROS pipeline.
   The yellow trail accumulates as the arm moves and **persists** so
   you watch the heart shape build up and stay visible.

## What's in the folder

```
so101_tutorial_heart/
├── tutorial/
│   ├── step1_kinematics.py        FK + IK, inline URDF table, pure numpy
│   ├── step2_heart_trajectory.py  3D heart parametric curve
│   ├── step3_solve_ik.py          IK at every heart waypoint → .npy
│   ├── step4_visualize_rerun.py   Animated rerun view (with STL meshes)
│   └── step5_ros2_heart_publisher.py   /joint_states + markers for RViz
├── urdf/so101/                    Self-contained URDF + STL meshes
├── launch/display.launch.py       robot_state_publisher + rviz2
├── config/heart.rviz              RViz layout with RobotModel + markers
└── data/                          Generated: heart_*.npy, heart_demo.rrd
```

The entire kinematics implementation fits in **one ~150-line file**
([step1_kinematics.py](tutorial/step1_kinematics.py)) — no `ikpy`, no
`urdfpy`, no `roboticstoolbox`. The 6 URDF parameters per joint are
inlined as a Python table at the top of step 1 so students can read
every number that drives the math.

## Requirements

| Path | Install |
|---|---|
| Step 1, 2, 3 (math + IK eval)    | `pip install numpy`                                  |
| Step 4 (rerun viewer)            | `pip install rerun-sdk` (numpy comes along)          |
| Step 5 (RViz)                    | ROS2 Humble (or newer) — `apt install ros-humble-desktop` |

Nothing else. No `ikpy`, no `urdfpy`, no `trimesh`, no `roboticstoolbox`,
no `pinocchio`. Python ≥ 3.10.

## Run it

### Path A — Rerun (no ROS needed)

```bash
pip install numpy rerun-sdk

cd so101_tutorial_heart

python tutorial/step1_kinematics.py            # smoke test FK + IK
python tutorial/step3_solve_ik.py              # solve IK for 200 heart pts
python tutorial/step4_visualize_rerun.py       # live 3D viewer
```

`step4` opens a window where the full 3D SO-101 (every STL from the
URDF) traces a heart with a yellow trail. Use the timeline at the top to
scrub forward/back. Add `--save data/heart.rrd` to save a recording.

### Path B — RViz2 (ROS2 Humble)

```bash
# 1) one-time prep — in conda or whatever env has numpy:
python tutorial/step3_solve_ik.py              # → data/heart_joints.npy + targets.npy

# 2) terminal A — launch RViz with the SO-101 URDF (no conda)
source /opt/ros/humble/setup.bash
ros2 launch so101_tutorial_heart/launch/display.launch.py

# 3) terminal B — drive the heart (no conda)
source /opt/ros/humble/setup.bash
python3 so101_tutorial_heart/tutorial/step5_ros2_heart_publisher.py --loop
```

What you see in RViz:
* **Robot model** — the SO-101 moving (driven by `/joint_states`)
* **Red dashed heart** — the target curve (`/heart_target`)
* **Bright yellow trail** — where the EE has actually been (`/ee_trail`)
  Grows on lap 1, then stays fully drawn on every subsequent lap
* **Yellow sphere** — current EE position (`/ee_now`)

### Why two terminals?

The launch starts `robot_state_publisher` + `rviz2`. The dataset/heart
publisher is a separate node so you can swap it out (try
[so_arm_ik_ros/scripts/dataset_to_jointstate.py](../so_arm_ik_ros/scripts/dataset_to_jointstate.py)
to drive the same RViz with a real LeRobot dataset instead).

## The math in one screen

```
T_joint(θ)  = Translate(xyz) · RPY(rpy) · Rodrigues(axis, θ)         ← per-joint local
T_base_EE   = ∏ T_joint_i(θ_i) · T_tip                                ← forward kinematics
J(q)[:,i]   ≈ ( p(q + εeᵢ) − p(q − εeᵢ) ) / 2ε                         ← numerical Jacobian
Δq          = Jᵀ (JJᵀ + λ²I)⁻¹ (p* − p(q))                            ← damped LS step
q ← clip(q + Δq, lower, upper)                                        ← joint-limit clamp
adapt λ: shrink ÷2 on success, grow ×2 on stall                       ← LM heuristic
```

Every line above corresponds to a function in
[step1_kinematics.py](tutorial/step1_kinematics.py). The numbers
underneath (e.g. `xyz = (-0.11257, -0.028, 0)` for the elbow joint)
come from the [URDF](urdf/so101/so101_new_calib.urdf) and are listed in
the `JOINTS` table at the top of step 1.

## What's in each step

| Step | File | What it teaches |
|---|---|---|
| 1 | `step1_kinematics.py`        | URDF table, Rodrigues, FK chain product, numerical Jacobian, DLS-IK with LM damping |
| 2 | `step2_heart_trajectory.py`  | 3D parametric curve: `x = 16 sin³(t)`, `y = 13 cos(t) − 5 cos(2t) − 2 cos(3t) − cos(4t)`, placed in the YZ plane in front of the arm |
| 3 | `step3_solve_ik.py`          | Loop over heart waypoints, warm-start each IK from the previous solution, save joint trajectory |
| 4 | `step4_visualize_rerun.py`   | Parse URDF `<visual>` blocks, log STL meshes with per-frame link transforms — fully rendered arm |
| 5 | `step5_ros2_heart_publisher.py` | Publish `/joint_states`, `/heart_target`, `/ee_trail`, `/ee_now`. RViz does the rendering |

## Numerical sanity check

| metric | value |
|---|---|
| IK position error, mean | 0.0001 mm |
| IK position error, max  | 0.0008 mm |
| IK iterations, mean     | ~3 per frame (warm-started) |
| Failures                | 0 / 200 frames |

The IK converges to micrometer accuracy on every heart waypoint. The
"5-DOF null-space" issue (different joint configs reaching the same
position) doesn't show up much here because warm-starting keeps the
solver in one continuous branch around the loop.

## References / credits

* URDF + STL meshes: [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)
* Heart curve: the classical "Cardiac function" parametric form
* Rerun viewer: [rerun.io](https://rerun.io)
* This tutorial is a derivative of two companion projects in the same
  workspace: [`so_arm_ik_ros/`](../so_arm_ik_ros/) (uses ikpy) and
  [`so_arm_ik_scratch/`](../so_arm_ik_scratch/) (from-scratch kinematics,
  no inline URDF).
