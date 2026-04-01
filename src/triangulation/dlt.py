"""DLT (Direct Linear Transform) triangulation.

Reference: Hartley & Zisserman, "Multiple View Geometry", Ch. 12.
"""

from __future__ import annotations

import numpy as np
from itertools import combinations


def triangulate_dlt(
    points_2d: np.ndarray,
    proj_matrices: list[np.ndarray],
) -> np.ndarray:
    """Triangulate a 3D point from N≥2 views using the linear DLT method.

    For each view i with projection matrix P_i and observed pixel x_i = (u_i, v_i):
        u_i * P_i[2] - P_i[0]  ) @ X = 0
        v_i * P_i[2] - P_i[1]  )
    Stack into A @ X = 0 and solve via SVD (minimum-norm solution).

    Args:
        points_2d: (N, 2) observed pixel coordinates per view.
        proj_matrices: list of N (3, 4) projection matrices.

    Returns:
        (3,) 3D point in world coordinates.

    Raises:
        ValueError: if fewer than 2 views are provided.
    """
    n = len(points_2d)
    if n < 2:
        raise ValueError(f"DLT requires at least 2 views, got {n}")

    pts = np.asarray(points_2d, dtype=np.float64)
    rows: list[np.ndarray] = []
    for (u, v), P in zip(pts, proj_matrices):
        rows.append(u * P[2] - P[0])   # shape (4,)
        rows.append(v * P[2] - P[1])

    A = np.stack(rows)  # (2N, 4)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]                          # null-space vector
    return X[:3] / X[3]


def reprojection_error(
    point_3d: np.ndarray,
    point_2d: np.ndarray,
    P: np.ndarray,
) -> float:
    """Euclidean reprojection error of *point_3d* onto one camera.

    Args:
        point_3d: (3,) world point.
        point_2d: (2,) observed pixel.
        P: (3, 4) projection matrix.

    Returns:
        Reprojection error in pixels.
    """
    X_h = np.array([*point_3d, 1.0], dtype=np.float64)
    x_proj = P @ X_h
    x_proj = x_proj[:2] / x_proj[2]
    return float(np.linalg.norm(x_proj - np.asarray(point_2d, dtype=np.float64)))


def reprojection_errors(
    point_3d: np.ndarray,
    points_2d: np.ndarray,
    proj_matrices: list[np.ndarray],
) -> np.ndarray:
    """Compute per-camera reprojection errors.

    Args:
        point_3d: (3,) world point.
        points_2d: (N, 2) observed pixels.
        proj_matrices: list of N (3, 4) projection matrices.

    Returns:
        (N,) array of reprojection errors in pixels.
    """
    return np.array([
        reprojection_error(point_3d, pts, P)
        for pts, P in zip(points_2d, proj_matrices)
    ])


def triangulate_dlt_ransac(
    points_2d: np.ndarray,
    proj_matrices: list[np.ndarray],
    threshold: float = 2.0,
    max_iter: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """RANSAC-based DLT triangulation for N≥3 views.

    Iterates over camera pairs, triangulates from each pair, counts inliers
    based on reprojection error across all cameras. Then refines using all
    inlier cameras.

    Args:
        points_2d: (N, 2) observed pixel coordinates.
        proj_matrices: list of N (3, 4) projection matrices.
        threshold: max reprojection error (pixels) to be counted as inlier.
        max_iter: max RANSAC iterations (pairs to try).

    Returns:
        point_3d: (3,) best estimate.
        inlier_mask: (N,) boolean array — True for inlier cameras.
    """
    n = len(points_2d)
    if n < 3:
        raise ValueError(f"RANSAC requires at least 3 views, got {n}")

    pts = np.asarray(points_2d, dtype=np.float64)
    all_pairs = list(combinations(range(n), 2))
    n_iter = min(max_iter, len(all_pairs))

    best_inliers = np.zeros(n, dtype=bool)
    best_X: np.ndarray | None = None

    for i, j in all_pairs[:n_iter]:
        try:
            X_cand = triangulate_dlt(
                pts[[i, j]],
                [proj_matrices[i], proj_matrices[j]],
            )
        except (np.linalg.LinAlgError, ZeroDivisionError):
            continue

        errs = reprojection_errors(X_cand, pts, proj_matrices)
        inliers = errs < threshold

        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers
            best_X = X_cand

    # Refine using all inlier cameras
    if best_inliers.sum() >= 2:
        inlier_idx = np.where(best_inliers)[0]
        best_X = triangulate_dlt(
            pts[inlier_idx],
            [proj_matrices[k] for k in inlier_idx],
        )

    # Fallback: use all cameras
    if best_X is None:
        best_X = triangulate_dlt(pts, proj_matrices)
        best_inliers = np.ones(n, dtype=bool)

    return best_X, best_inliers
