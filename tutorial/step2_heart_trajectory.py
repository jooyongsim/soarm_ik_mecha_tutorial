"""
TUTORIAL STEP 2 — A 3D heart-shaped trajectory for the EE
==========================================================

The famous parametric heart curve (2D):

    x_2d(t) = 16 sin³(t)
    y_2d(t) = 13 cos(t) − 5 cos(2t) − 2 cos(3t) − cos(4t)

We:
  - normalize so the maximum |coord| is 1,
  - scale to a comfortable size (~6 cm),
  - position it in the *YZ plane* in front of the arm so the heart
    "faces" the user — same workspace the SO-101 reaches comfortably.

The trajectory is purely a function of t. No kinematics here yet — IK
is solved in step 3.
"""

from __future__ import annotations

import numpy as np


def heart_3d(n_points: int = 200,
             scale: float = 0.05,
             center: tuple[float, float, float] = (0.18, 0.0, 0.12),
             plane: str = "YZ") -> np.ndarray:
    """Return (n_points, 3) array of XYZ samples around the heart.

    plane='YZ' (default): heart lies in the YZ plane (constant X).
                          Looks like a "♥" when viewed from +X.
    plane='XZ':           heart lies in the XZ plane (constant Y).
    plane='XY':           heart on the table (constant Z).
    """
    t = np.linspace(0.0, 2 * np.pi, n_points, endpoint=False)
    u = 16.0 * np.sin(t) ** 3
    v = (13.0 * np.cos(t)
         - 5.0 * np.cos(2 * t)
         - 2.0 * np.cos(3 * t)
         - 1.0 * np.cos(4 * t))
    # Normalize so max(|u|,|v|) == 1
    m = max(np.max(np.abs(u)), np.max(np.abs(v)))
    u /= m
    v /= m

    pts = np.zeros((n_points, 3))
    cx, cy, cz = center
    if plane == "YZ":
        pts[:, 0] = cx
        pts[:, 1] = cy + scale * u
        pts[:, 2] = cz + scale * v
    elif plane == "XZ":
        pts[:, 0] = cx + scale * u
        pts[:, 1] = cy
        pts[:, 2] = cz + scale * v
    elif plane == "XY":
        pts[:, 0] = cx + scale * u
        pts[:, 1] = cy + scale * v
        pts[:, 2] = cz
    else:
        raise ValueError(f"unknown plane {plane!r}")
    return pts


if __name__ == "__main__":
    pts = heart_3d(n_points=12)
    print("First 12 samples of the heart curve (m):")
    for p in pts:
        print(f"  {p.round(4)}")
    print(f"\nBounding box: "
          f"min={pts.min(0).round(4)}  max={pts.max(0).round(4)}")
    print(f"All points are roughly 18 cm forward from base_link "
          f"(within the SO-101 reach).")
