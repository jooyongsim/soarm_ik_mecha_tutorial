"""
TUTORIAL STEP 1 — Forward & Inverse Kinematics for the SO-ARM 101
==================================================================

This single file implements everything we need:
    - FK:  given joint angles → end-effector position
    - IK:  given EE position  → joint angles

DEPENDENCY: only `numpy`.

The URDF parameters are inlined as a Python table below — that way you
can read every number that drives the math without parsing XML.

Run this file alone to see a smoke test:

    python step1_kinematics.py
"""

from __future__ import annotations

import numpy as np

# ──────────────────────────────────────────────────────────────────
# 1) URDF parameter table (copied from
#    urdf/so101/so101_new_calib.urdf — TheRobotStudio/SO-ARM100).
#
# Each row describes one joint in the chain base_link → gripper_tip.
# Order matters: base to tip, top to bottom.
#
#    origin_xyz : translation parent_frame → joint_frame  (m)
#    origin_rpy : rotation     parent_frame → joint_frame  (rad)
#    axis       : rotation axis of this joint, in joint_frame
#    limits     : (lower, upper) joint variable bounds
#    type       : "revolute" or "fixed"
# ──────────────────────────────────────────────────────────────────
JOINTS = [
    # name              origin_xyz                                 origin_rpy                           axis       limits                type
    ("shoulder_pan",    (+0.0388353, -0.0,         +0.0624),       (+3.14159,  0.0,        -3.14159),   (0, 0, 1), (-1.91986, +1.91986), "revolute"),
    ("shoulder_lift",   (-0.0303992, -0.0182778,   -0.0542),       (-1.5708,  -1.5708,     +0.0),       (0, 0, 1), (-1.74533, +1.74533), "revolute"),
    ("elbow_flex",      (-0.11257,   -0.028,       +0.0),          (+0.0,     +0.0,        +1.5708),    (0, 0, 1), (-1.69,    +1.69),    "revolute"),
    ("wrist_flex",      (-0.1349,    +0.0052,      +0.0),          (+0.0,     +0.0,        -1.5708),    (0, 0, 1), (-1.65806, +1.65806), "revolute"),
    ("wrist_roll",      (+0.0,       -0.0611,      +0.0181),       (+1.5708,  +0.0486795,  +3.14159),   (0, 0, 1), (-2.74385, +2.84121), "revolute"),
    ("gripper_tip",     (-0.0079,    -0.000218121, -0.0981274),    (+0.0,     +3.14159,    +0.0),       (0, 0, 0), (0, 0),               "fixed"),
]

# Indices of active (movable) joints — the 5 revolute joints above.
ACTIVE = [i for i, j in enumerate(JOINTS) if j[5] == "revolute"]
ARM_JOINT_NAMES = tuple(JOINTS[i][0] for i in ACTIVE)
LIMITS_LOWER = np.array([JOINTS[i][4][0] for i in ACTIVE])
LIMITS_UPPER = np.array([JOINTS[i][4][1] for i in ACTIVE])


# ──────────────────────────────────────────────────────────────────
# 2) Three rotation primitives — about X, Y, Z by an angle θ.
#
#    Right-hand rule:  curl your right fingers from +x to +y;
#    thumb points along +z. Positive θ rotates accordingly.
# ──────────────────────────────────────────────────────────────────
def Rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)

def Ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)

def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


# ──────────────────────────────────────────────────────────────────
# 3) URDF roll-pitch-yaw → 3×3 rotation.
#
#    URDF uses *extrinsic xyz* Euler angles, equivalent to
#       R = Rz(yaw) · Ry(pitch) · Rx(roll)
# ──────────────────────────────────────────────────────────────────
def rpy(r, p, y):
    return Rz(y) @ Ry(p) @ Rx(r)


# ──────────────────────────────────────────────────────────────────
# 4) Axis-angle (Rodrigues) — rotate by θ about a unit vector û.
#
#    R(û, θ) = I + sin(θ) · [û]× + (1 − cos(θ)) · [û]×²
#
#    For SO-101 every joint axis is (0, 0, 1), so this degenerates to
#    Rz(θ). The general formula is used anyway for correctness.
# ──────────────────────────────────────────────────────────────────
def rodrigues(axis, theta):
    a = np.asarray(axis, float)
    n = np.linalg.norm(a)
    if n == 0:
        return np.eye(3)
    x, y, z = a / n
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    s, c = np.sin(theta), np.cos(theta)
    return np.eye(3) + s * K + (1 - c) * (K @ K)


# ──────────────────────────────────────────────────────────────────
# 5) Compose a 4×4 SE(3) from 3×3 R and 3-vector t.
# ──────────────────────────────────────────────────────────────────
def T_from_Rt(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


# ──────────────────────────────────────────────────────────────────
# 6) One joint's local transform.
#
#    T_joint(θ) = Translate(origin_xyz)
#               · Rpy(origin_rpy)
#               · Rodrigues(axis, θ)
#
#    The first two factors come straight from the URDF and are
#    constant. The third factor is the only thing that depends on θ.
# ──────────────────────────────────────────────────────────────────
def joint_T(joint, theta):
    name, xyz, rpy_vals, axis, limits, jtype = joint
    T_origin = T_from_Rt(rpy(*rpy_vals), np.asarray(xyz))
    if jtype == "fixed":
        return T_origin
    T_var = T_from_Rt(rodrigues(axis, theta), np.zeros(3))
    return T_origin @ T_var


# ──────────────────────────────────────────────────────────────────
# 7) Forward kinematics.
#
#    Walk the joint chain, multiplying 4×4 transforms left to right.
#    Input q is the 5-vector of *active* joint angles.
# ──────────────────────────────────────────────────────────────────
def fk(q, return_all=False):
    q = np.asarray(q, float)
    T = np.eye(4)
    frames = [T.copy()]
    k = 0
    for joint in JOINTS:
        if joint[5] == "fixed":
            T = T @ joint_T(joint, 0.0)
        else:
            T = T @ joint_T(joint, q[k])
            k += 1
        if return_all:
            frames.append(T.copy())
    return frames if return_all else T


def ee_pos(q):
    """End-effector XYZ in base_link frame."""
    return fk(q)[:3, 3]


# ──────────────────────────────────────────────────────────────────
# 8) Numerical Jacobian of EE position (central differences).
#
#    J[:, i] ≈ ( p(q + ε·eᵢ) − p(q − ε·eᵢ) ) / (2ε)
#
#    Returns a 3 × n_active matrix; 30 µs per call for SO-101.
# ──────────────────────────────────────────────────────────────────
def position_jacobian(q, eps=1e-6):
    q = np.asarray(q, float)
    n = len(q)
    J = np.zeros((3, n))
    for i in range(n):
        qp = q.copy(); qp[i] += eps
        qm = q.copy(); qm[i] -= eps
        J[:, i] = (ee_pos(qp) - ee_pos(qm)) / (2 * eps)
    return J


# ──────────────────────────────────────────────────────────────────
# 9) Damped least-squares (Levenberg-Marquardt) inverse kinematics.
#
#    e(q) = p* − p(q)                       # 3-vector residual
#    J(q) = ∂p/∂q                            # 3 × n Jacobian
#    Δq   = Jᵀ · (J Jᵀ + λ² I)⁻¹ · e         # damped pseudo-inverse step
#    q   ← clip(q + Δq, lower, upper)        # update + joint-limit clamp
#
#    λ adapts: shrink ÷2 on improvement, grow ×2 on stall.
# ──────────────────────────────────────────────────────────────────
def ik(target_xyz, q_init=None, tol=1e-6, max_iter=200,
       lam_init=0.05, lam_factor=2.0, step_clip=0.3):
    target = np.asarray(target_xyz, float)
    q = np.zeros(len(ACTIVE)) if q_init is None else np.asarray(q_init, float).copy()
    q = np.clip(q, LIMITS_LOWER, LIMITS_UPPER)

    lam = lam_init
    err = target - ee_pos(q)
    err_norm = np.linalg.norm(err)
    I3 = np.eye(3)

    for it in range(max_iter):
        if err_norm < tol:
            return q, True, it, err_norm
        J = position_jacobian(q)
        try:
            dq = J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * I3, err)
        except np.linalg.LinAlgError:
            lam *= lam_factor
            continue
        m = np.max(np.abs(dq))
        if m > step_clip:
            dq *= step_clip / m
        q_try = np.clip(q + dq, LIMITS_LOWER, LIMITS_UPPER)
        err_try = target - ee_pos(q_try)
        if np.linalg.norm(err_try) < err_norm:
            q, err = q_try, err_try
            err_norm = np.linalg.norm(err)
            lam = max(lam / lam_factor, 1e-6)
        else:
            lam *= lam_factor
            if lam > 1e3:
                break

    return q, err_norm < tol, max_iter, err_norm


# ──────────────────────────────────────────────────────────────────
# Smoke test
# ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Active joints :", ARM_JOINT_NAMES)
    print("Limits lower  :", LIMITS_LOWER.round(3))
    print("Limits upper  :", LIMITS_UPPER.round(3))

    print("\n[FK demo]")
    p0 = ee_pos(np.zeros(5))
    print(f"  q = 0 (home)          → EE = {p0.round(4)} m")
    q = np.deg2rad([10, -20, 30, -15, 45])
    p = ee_pos(q)
    print(f"  q = {np.round(np.rad2deg(q),0)}° → EE = {p.round(4)} m")

    print("\n[IK demo]")
    target = np.array([0.20, 0.05, 0.10])
    q_sol, ok, it, err = ik(target)
    p_sol = ee_pos(q_sol)
    print(f"  target XYZ : {target}")
    print(f"  reached    : {p_sol.round(5)}  (err = {err*1000:.4e} mm, iters = {it})")
    print(f"  q solution : {np.rad2deg(q_sol).round(1)}°")
