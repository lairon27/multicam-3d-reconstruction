"""Tests for triangulation module (Etap 4).

Strategy: synthetic 3D scene with known projection matrices.
    known 3D point → project to 2D → triangulate → compare.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.triangulation.dlt import (
    reprojection_error,
    reprojection_errors,
    triangulate_dlt,
    triangulate_dlt_ransac,
)
from src.triangulation.midpoint import ray_distances, triangulate_midpoint
from src.calibration.parse_epfl import (
    back_project_ground,
    build_projection_matrix,
    build_all_projection_matrices,
    parse_epfl_calibration,
    project_to_image,
)

CALIB_PATH = "data/calibration/calibration_4p.txt"


# Synthetic camera factory

def make_camera(
    position: np.ndarray,
    target: np.ndarray | None = None,
    focal: float = 600.0,
    cx: float = 320.0,
    cy: float = 240.0,
) -> np.ndarray:
    """Build a (3, 4) projection matrix for a camera at *position* looking at *target*.

    Uses a simple pinhole model K @ [R | t].
    """
    if target is None:
        target = np.zeros(3)

    pos = np.asarray(position, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)

    # z-axis: towards target
    z = tgt - pos
    z = z / np.linalg.norm(z)

    # x-axis: world-up × z (handle near-parallel case)
    world_up = np.array([0.0, 1.0, 0.0])
    if abs(np.dot(z, world_up)) > 0.99:
        world_up = np.array([1.0, 0.0, 0.0])
    x = np.cross(world_up, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)

    R = np.stack([x, y, z])                   # (3, 3)
    t = -R @ pos                               # (3,)
    K = np.array([[focal, 0, cx],
                  [0, focal, cy],
                  [0,     0,  1]], dtype=np.float64)
    return K @ np.column_stack([R, t])         # (3, 4)


@pytest.fixture(scope="module")
def synthetic_scene():
    """4 cameras placed around the origin + several 3D test points."""
    radius = 8.0
    cameras = [
        make_camera([radius, 0,       5.0]),
        make_camera([-radius, 0,      5.0]),
        make_camera([0,  radius,      5.0]),
        make_camera([0, -radius,      5.0]),
    ]
    # Points: origin, on each axis, and one off-axis
    points_3d = np.array([
        [0.0,  0.0,  0.0],
        [1.0,  0.0,  0.5],
        [-1.0, 1.5,  0.3],
        [0.5, -0.5,  1.0],
        [2.0,  2.0,  2.0],
    ])
    return cameras, points_3d


def project_all(point_3d: np.ndarray, cameras: list[np.ndarray]) -> np.ndarray:
    """Project one 3D point into all cameras → (N, 2)."""
    X_h = np.append(point_3d, 1.0)
    pts = []
    for P in cameras:
        x = P @ X_h
        pts.append(x[:2] / x[2])
    return np.array(pts)


# DLT triangulation tests

class TestDLT:
    def test_exact_reconstruction_2_views(self, synthetic_scene):
        cameras, points = synthetic_scene
        for X_true in points:
            pts_2d = project_all(X_true, cameras[:2])
            X_est = triangulate_dlt(pts_2d, cameras[:2])
            np.testing.assert_allclose(X_est, X_true, atol=1e-6,
                                       err_msg=f"2-view DLT failed for {X_true}")

    def test_exact_reconstruction_4_views(self, synthetic_scene):
        cameras, points = synthetic_scene
        for X_true in points:
            pts_2d = project_all(X_true, cameras)
            X_est = triangulate_dlt(pts_2d, cameras)
            np.testing.assert_allclose(X_est, X_true, atol=1e-6,
                                       err_msg=f"4-view DLT failed for {X_true}")

    def test_noisy_reconstruction_within_tolerance(self, synthetic_scene):
        cameras, points = synthetic_scene
        rng = np.random.default_rng(42)
        for X_true in points:
            pts_2d = project_all(X_true, cameras)
            pts_noisy = pts_2d + rng.normal(0, 0.5, pts_2d.shape)  # 0.5px noise
            X_est = triangulate_dlt(pts_noisy, cameras)
            assert np.linalg.norm(X_est - X_true) < 0.15, (
                f"Noisy DLT error too large: {np.linalg.norm(X_est - X_true):.4f}"
            )

    def test_requires_at_least_2_views(self):
        with pytest.raises(ValueError, match="2 views"):
            triangulate_dlt(np.zeros((1, 2)), [np.eye(3, 4)])

    def test_reprojection_error_exact(self, synthetic_scene):
        cameras, points = synthetic_scene
        for X_true in points:
            pts_2d = project_all(X_true, cameras[:1])
            err = reprojection_error(X_true, pts_2d[0], cameras[0])
            assert err < 1e-6

    def test_reprojection_errors_shape(self, synthetic_scene):
        cameras, points = synthetic_scene
        X_true = points[0]
        pts_2d = project_all(X_true, cameras)
        errs = reprojection_errors(X_true, pts_2d, cameras)
        assert errs.shape == (4,)
        np.testing.assert_allclose(errs, 0.0, atol=1e-6)


# RANSAC triangulation tests

class TestRANSAC:
    def test_recovers_point_with_one_outlier(self, synthetic_scene):
        cameras, points = synthetic_scene
        X_true = points[1]
        pts_2d = project_all(X_true, cameras).copy()
        pts_2d[2] += np.array([50.0, 80.0])  # corrupt camera 2

        X_est, inliers = triangulate_dlt_ransac(
            pts_2d, cameras, threshold=3.0, max_iter=50
        )
        np.testing.assert_allclose(X_est, X_true, atol=0.01,
                                   err_msg="RANSAC failed with one outlier")
        assert not inliers[2], "Outlier camera should be rejected"
        assert inliers.sum() >= 3, "At least 3 cameras should be inliers"

    def test_requires_at_least_3_views(self):
        with pytest.raises(ValueError, match="3 views"):
            triangulate_dlt_ransac(np.zeros((2, 2)), [np.eye(3, 4)] * 2)

    def test_returns_correct_types(self, synthetic_scene):
        cameras, points = synthetic_scene
        pts_2d = project_all(points[0], cameras)
        X_est, inliers = triangulate_dlt_ransac(pts_2d, cameras)
        assert X_est.shape == (3,)
        assert inliers.shape == (4,)
        assert inliers.dtype == bool


# Midpoint triangulation tests

class TestMidpoint:
    def test_exact_reconstruction(self, synthetic_scene):
        cameras, points = synthetic_scene
        for X_true in points:
            pts_2d = project_all(X_true, cameras)
            X_est = triangulate_midpoint(pts_2d, cameras)
            np.testing.assert_allclose(X_est, X_true, atol=1e-5,
                                       err_msg=f"Midpoint failed for {X_true}")

    def test_noisy_reconstruction(self, synthetic_scene):
        cameras, points = synthetic_scene
        rng = np.random.default_rng(0)
        for X_true in points:
            pts_2d = project_all(X_true, cameras) + rng.normal(0, 0.5, (4, 2))
            X_est = triangulate_midpoint(pts_2d, cameras)
            assert np.linalg.norm(X_est - X_true) < 0.15

    def test_ray_distances_exact(self, synthetic_scene):
        cameras, points = synthetic_scene
        X_true = points[0]
        pts_2d = project_all(X_true, cameras)
        dists = ray_distances(X_true, pts_2d, cameras)
        assert dists.shape == (4,)
        np.testing.assert_allclose(dists, 0.0, atol=1e-5)

    def test_ray_distances_outlier(self, synthetic_scene):
        cameras, points = synthetic_scene
        X_true = points[0]
        pts_2d = project_all(X_true, cameras).copy()
        pts_2d[1] += 100.0  # large perturbation on camera 1
        dists = ray_distances(X_true, pts_2d, cameras)
        assert dists[1] > dists[0], "Perturbed camera should have larger ray distance"


# DLT vs Midpoint consistency

def test_dlt_midpoint_agree_noisefree(synthetic_scene):
    cameras, points = synthetic_scene
    for X_true in points:
        pts_2d = project_all(X_true, cameras)
        X_dlt = triangulate_dlt(pts_2d, cameras)
        X_mid = triangulate_midpoint(pts_2d, cameras)
        np.testing.assert_allclose(X_dlt, X_mid, atol=1e-4,
                                   err_msg="DLT and midpoint diverge for noise-free data")


def test_dlt_midpoint_agree_noisy(synthetic_scene):
    cameras, points = synthetic_scene
    rng = np.random.default_rng(7)
    for X_true in points:
        pts_2d = project_all(X_true, cameras) + rng.normal(0, 1.0, (4, 2))
        X_dlt = triangulate_dlt(pts_2d, cameras)
        X_mid = triangulate_midpoint(pts_2d, cameras)
        # Both should be close to each other even if not identical
        assert np.linalg.norm(X_dlt - X_mid) < 0.5, (
            f"DLT and midpoint diverge too much under noise: "
            f"{np.linalg.norm(X_dlt - X_mid):.4f}"
        )


# EPFL calibration: back_project_ground and build_projection_matrix

@pytest.fixture(scope="module")
def epfl_cameras():
    return parse_epfl_calibration(CALIB_PATH)


class TestEPFLCalibration:
    def test_back_project_inverts_project(self, epfl_cameras):
        """back_project_ground ∘ project_to_image ≈ identity."""
        for i, cam in enumerate(epfl_cameras):
            H_g = cam["ground_homography"]
            for gx, gy in [(10.0, 20.0), (50.0, 30.0), (0.0, 0.0)]:
                u, v = project_to_image(H_g, gx, gy)
                gx2, gy2 = back_project_ground(H_g, u, v)
                assert abs(gx2 - gx) < 1e-6, f"Cam {i}: X round-trip error"
                assert abs(gy2 - gy) < 1e-6, f"Cam {i}: Y round-trip error"

    def test_build_projection_matrix_cameras_0_1(self, epfl_cameras):
        for i in [0, 1]:
            P = build_projection_matrix(epfl_cameras[i])
            assert P is not None, f"Camera {i} should have a projection matrix"
            assert P.shape == (3, 4)

    def test_build_projection_matrix_returns_none_for_2_3(self, epfl_cameras):
        for i in [2, 3]:
            P = build_projection_matrix(epfl_cameras[i])
            assert P is None, f"Camera {i} should return None (degenerate head plane)"

    def test_build_all_projection_matrices_length(self, epfl_cameras):
        Ps = build_all_projection_matrices(epfl_cameras)
        assert len(Ps) == 4
        assert Ps[0] is not None
        assert Ps[1] is not None
        assert Ps[2] is None
        assert Ps[3] is None

    def test_projection_matrix_projects_ground_correctly(self, epfl_cameras):
        """P @ [X, Y, 0, 1]^T should be proportional to H_g @ [X, Y, 1]^T."""
        for i in [0, 1]:
            cam = epfl_cameras[i]
            P = build_projection_matrix(cam)
            H_g = cam["ground_homography"]

            test_points = [(10.0, 20.0), (30.0, 5.0), (50.0, 50.0)]
            for gx, gy in test_points:
                # project via H_g
                p_h = H_g @ np.array([gx, gy, 1.0])
                u_h, v_h = p_h[0] / p_h[2], p_h[1] / p_h[2]

                # project via P (Z=0)
                p_P = P @ np.array([gx, gy, 0.0, 1.0])
                u_P, v_P = p_P[0] / p_P[2], p_P[1] / p_P[2]

                assert abs(u_P - u_h) < 1e-4, (
                    f"Cam {i} u mismatch: P={u_P:.4f}, H_g={u_h:.4f}"
                )
                assert abs(v_P - v_h) < 1e-4, (
                    f"Cam {i} v mismatch: P={v_P:.4f}, H_g={v_h:.4f}"
                )

    def test_triangulation_with_epfl_cameras(self, epfl_cameras):
        """Triangulate a synthetic ground point using EPFL cameras 0 and 1."""
        P0 = build_projection_matrix(epfl_cameras[0])
        P1 = build_projection_matrix(epfl_cameras[1])
        assert P0 is not None and P1 is not None

        # Pick a ground point visible in both cameras
        gx, gy, gz = 30.0, 30.0, 0.0
        X_true = np.array([gx, gy, gz])

        u0, v0 = project_to_image(epfl_cameras[0]["ground_homography"], gx, gy)
        u1, v1 = project_to_image(epfl_cameras[1]["ground_homography"], gx, gy)

        pts_2d = np.array([[u0, v0], [u1, v1]])
        X_est = triangulate_dlt(pts_2d, [P0, P1])

        # Ground plane: X and Y should recover well; Z ≈ 0
        assert abs(X_est[0] - gx) < 0.5, f"X error: {abs(X_est[0]-gx):.4f}"
        assert abs(X_est[1] - gy) < 0.5, f"Y error: {abs(X_est[1]-gy):.4f}"
        assert abs(X_est[2] - gz) < 0.5, f"Z error: {abs(X_est[2]-gz):.4f}"
