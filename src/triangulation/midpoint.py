"""Midpoint (optimal ray-intersection) triangulation.

Finds the 3D point that minimises the sum of squared distances to all
back-projected rays — equivalent to the "linear eigen" / "midpoint" method.

Reference: Hartley & Sturm, "Triangulation", CVIU 1997.
"""

from __future__ import annotations

import numpy as np


def _camera_center(P: np.ndarray) -> np.ndarray:
    """Recover camera centre C from (3×4) projection matrix via SVD null space.

    P @ [C; 1] = 0  →  C = last row of Vt, dehomogenised.
    """
    _, _, Vt = np.linalg.svd(P)
    C_h = Vt[-1]                   # (4,) homogeneous camera centre
    return C_h[:3] / C_h[3]        # (3,)


def _ray_direction(P: np.ndarray, u: float, v: float) -> np.ndarray:
    """Unit direction of the back-projected ray through pixel (u, v).

    Uses pseudo-inverse: X = P⁺ @ x̃  gives a point on the ray.
    Direction = X - camera_centre.
    """
    x_h = np.array([u, v, 1.0], dtype=np.float64)
    X_h = np.linalg.pinv(P) @ x_h   # (4,) homogeneous world point
    X = X_h[:3] / X_h[3]
    C = _camera_center(P)
    d = X - C
    return d / np.linalg.norm(d)


def triangulate_midpoint(
    points_2d: np.ndarray,
    proj_matrices: list[np.ndarray],
) -> np.ndarray:
    """Find the 3D point minimising sum-of-squared distances to back-projected rays.

    For each camera i with centre C_i and unit ray direction d_i the distance
    from a point X to the ray is:
        dist²(X) = ‖(I − dᵢdᵢᵀ)(X − Cᵢ)‖²

    Summing and setting the gradient to zero yields the linear system::

        [Σ (I − dᵢdᵢᵀ)] X  =  Σ (I − dᵢdᵢᵀ) Cᵢ

    Args:
        points_2d: (N, 2) observed pixel coordinates.
        proj_matrices: list of N (3, 4) projection matrices.

    Returns:
        (3,) 3D point estimate.
    """
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)

    for (u, v), P in zip(points_2d, proj_matrices):
        C = _camera_center(P)
        d = _ray_direction(P, u, v)
        M = I3 - np.outer(d, d)     # projection onto plane ⊥ to d
        A += M
        b += M @ C

    return np.linalg.solve(A, b)


def ray_distances(
    point_3d: np.ndarray,
    points_2d: np.ndarray,
    proj_matrices: list[np.ndarray],
) -> np.ndarray:
    """Distance from *point_3d* to each back-projected ray (in world units).

    Useful for diagnosing triangulation quality: large values indicate
    an outlier camera or poor geometry.

    Args:
        point_3d: (3,) world point.
        points_2d: (N, 2) pixel observations.
        proj_matrices: list of N (3, 4) projection matrices.

    Returns:
        (N,) array of distances in world coordinate units.
    """
    X = np.asarray(point_3d, dtype=np.float64)
    dists: list[float] = []
    for (u, v), P in zip(points_2d, proj_matrices):
        C = _camera_center(P)
        d = _ray_direction(P, u, v)
        diff = X - C
        dist = float(np.linalg.norm(diff - np.dot(diff, d) * d))
        dists.append(dist)
    return np.array(dists)
