"""Tests for EPFL calibration parser (Etap 2)."""

import numpy as np
import pytest

from src.calibration.parse_epfl import (
    parse_epfl_calibration,
    project_to_image,
    project_points_to_image,
)

CALIB_PATH = "data/calibration/calibration_4p.txt"


@pytest.fixture(scope="module")
def cameras():
    return parse_epfl_calibration(CALIB_PATH)


def test_num_cameras(cameras):
    assert len(cameras) == 4


def test_ground_homography_present_for_all(cameras):
    for i, cam in enumerate(cameras):
        assert cam["ground_homography"] is not None, f"Camera {i} missing ground homography"


def test_ground_homography_shape(cameras):
    for i, cam in enumerate(cameras):
        assert cam["ground_homography"].shape == (3, 3), f"Camera {i} wrong shape"


def test_ground_homography_dtype(cameras):
    for cam in cameras:
        assert cam["ground_homography"].dtype == np.float64


def test_head_homography_cameras_0_1(cameras):
    for i in [0, 1]:
        assert cameras[i]["head_homography"] is not None, f"Camera {i} missing head homography"
        assert cameras[i]["head_homography"].shape == (3, 3)
        assert cameras[i]["head_plane_height"] is None


def test_degenerate_head_plane_cameras_2_3(cameras):
    for i in [2, 3]:
        assert cameras[i]["head_homography"] is None, f"Camera {i} should have no head homography"
        assert cameras[i]["head_plane_height"] == pytest.approx(0.0), (
            f"Camera {i} head_plane_height should be 0.0"
        )


def test_project_to_image_returns_floats(cameras):
    H = cameras[0]["ground_homography"]
    u, v = project_to_image(H, 0.0, 0.0)
    assert isinstance(u, float)
    assert isinstance(v, float)


def test_project_to_image_finite(cameras):
    """Projected coordinates should be finite for a valid homography."""
    for i, cam in enumerate(cameras):
        H = cam["ground_homography"]
        u, v = project_to_image(H, 10.0, 10.0)
        assert np.isfinite(u), f"Camera {i}: u not finite"
        assert np.isfinite(v), f"Camera {i}: v not finite"


def test_project_points_vectorised_matches_single(cameras):
    """Vectorised projection must match point-by-point results."""
    H = cameras[0]["ground_homography"]
    pts = np.array([[0.0, 0.0], [10.0, 5.0], [-5.0, 20.0]])
    batch = project_points_to_image(H, pts)
    for j, (x, y) in enumerate(pts):
        u, v = project_to_image(H, x, y)
        assert batch[j, 0] == pytest.approx(u, rel=1e-9)
        assert batch[j, 1] == pytest.approx(v, rel=1e-9)


def test_project_known_value_camera0(cameras):
    """Sanity-check: project (0,0) through camera 0 ground homography.

    H @ [0, 0, 1]^T = last column of H.
    u = H[0,2] / H[2,2],  v = H[1,2] / H[2,2]
    """
    H = cameras[0]["ground_homography"]
    u_expected = H[0, 2] / H[2, 2]
    v_expected = H[1, 2] / H[2, 2]
    u, v = project_to_image(H, 0.0, 0.0)
    assert u == pytest.approx(u_expected)
    assert v == pytest.approx(v_expected)
