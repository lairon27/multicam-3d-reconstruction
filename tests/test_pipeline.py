"""Tests for the reconstruction pipeline (Etap 5)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.calibration.parse_epfl import parse_epfl_calibration, project_to_image
from src.detection.keypoints import Detection
from src.reconstruction.pipeline import (
    FrameResult,
    PersonResult,
    ReconstructionPipeline,
    fuse_ground_detections,
    match_cross_camera,
    save_results,
)

CALIB_PATH = "data/calibration/calibration_4p.txt"


# helpers

def _det(foot_u: float, foot_v: float, conf: float = 0.8) -> Detection:
    return Detection(
        bbox=(foot_u - 10, foot_v - 50, foot_u + 10, foot_v),
        confidence=conf,
        foot_point=(foot_u, foot_v),
    )


def _ground_pts(*xy_pairs: tuple[float, float]) -> np.ndarray:
    return np.array(list(xy_pairs))


# match_cross_camera

class TestMatchCrossCamera:

    def test_perfect_two_camera_match(self):
        gp = {
            0: _ground_pts((10., 20.), (30., 40.)),
            1: _ground_pts((10.1, 20.1), (30.1, 40.1)),
        }
        matched = match_cross_camera(gp, max_dist=1.0)
        assert len(matched) == 2
        for m in matched:
            assert 0 in m and 1 in m

    def test_unmatched_detection_becomes_new_person(self):
        gp = {
            0: _ground_pts((10., 20.)),           # 1 detection
            1: _ground_pts((10., 20.), (90., 90.)),  # 2nd is far away
        }
        matched = match_cross_camera(gp, max_dist=1.0)
        assert len(matched) == 2

    def test_distance_beyond_threshold_not_matched(self):
        gp = {
            0: _ground_pts((10., 10.)),
            1: _ground_pts((100., 100.)),
        }
        matched = match_cross_camera(gp, max_dist=1.0)
        # Two separate persons, one per camera
        assert len(matched) == 2
        persons_cam0 = [m for m in matched if 0 in m and 1 not in m]
        persons_cam1 = [m for m in matched if 1 in m and 0 not in m]
        assert len(persons_cam0) == 1
        assert len(persons_cam1) == 1

    def test_empty_input(self):
        assert match_cross_camera({}) == []

    def test_single_camera(self):
        gp = {0: _ground_pts((5., 5.), (15., 15.))}
        matched = match_cross_camera(gp, max_dist=1.0)
        assert len(matched) == 2
        assert all(0 in m for m in matched)

    def test_four_cameras_four_persons(self):
        rng = np.random.default_rng(0)
        base = np.array([[10., 10.], [20., 20.], [30., 30.], [40., 40.]])
        gp = {i: base + rng.normal(0, 0.05, base.shape) for i in range(4)}
        matched = match_cross_camera(gp, max_dist=1.0)
        assert len(matched) == 4
        for m in matched:
            assert len(m) == 4, f"Person seen in only {len(m)} cameras: {m}"

    def test_returns_valid_det_indices(self):
        gp = {
            0: _ground_pts((10., 10.), (20., 20.), (30., 30.)),
            1: _ground_pts((10.1, 10.1), (20.1, 20.1), (30.1, 30.1)),
        }
        matched = match_cross_camera(gp, max_dist=1.0)
        for m in matched:
            for cam_id, det_idx in m.items():
                assert 0 <= det_idx < len(gp[cam_id])


# fuse_ground_detections

@pytest.fixture(scope="module")
def epfl_calib():
    from src.calibration.parse_epfl import build_all_projection_matrices
    cams = parse_epfl_calibration(CALIB_PATH)
    Ps = build_all_projection_matrices(cams)
    return cams, Ps


class TestFuseGroundDetections:

    def test_returns_list(self, epfl_calib):
        cams, Ps = epfl_calib
        u0, v0 = project_to_image(cams[0]["ground_homography"], 30., 30.)
        u1, v1 = project_to_image(cams[1]["ground_homography"], 30., 30.)
        dets = {0: [_det(u0, v0)], 1: [_det(u1, v1)]}
        persons = fuse_ground_detections(dets, cams, Ps, max_dist=50.)
        assert isinstance(persons, list)
        assert len(persons) >= 1

    def test_empty_detections(self, epfl_calib):
        cams, Ps = epfl_calib
        assert fuse_ground_detections({}, cams, Ps) == []

    def test_position_3d_shape(self, epfl_calib):
        cams, Ps = epfl_calib
        u0, v0 = project_to_image(cams[0]["ground_homography"], 25., 25.)
        persons = fuse_ground_detections({0: [_det(u0, v0)]}, cams, Ps)
        assert persons[0].position_3d.shape == (3,)

    def test_ground_xy_close_to_truth(self, epfl_calib):
        """Ground XY should be close to the projected ground truth."""
        cams, Ps = epfl_calib
        gx, gy = 35., 25.
        u0, v0 = project_to_image(cams[0]["ground_homography"], gx, gy)
        u1, v1 = project_to_image(cams[1]["ground_homography"], gx, gy)
        dets = {0: [_det(u0, v0)], 1: [_det(u1, v1)]}
        persons = fuse_ground_detections(dets, cams, Ps, max_dist=50.)
        assert len(persons) == 1
        xy = persons[0].ground_xy
        assert abs(xy[0] - gx) < 0.5, f"X error: {abs(xy[0]-gx):.4f}"
        assert abs(xy[1] - gy) < 0.5, f"Y error: {abs(xy[1]-gy):.4f}"

    def test_ground_method_z_is_zero(self, epfl_calib):
        cams, Ps = epfl_calib
        u0, v0 = project_to_image(cams[0]["ground_homography"], 20., 20.)
        persons = fuse_ground_detections(
            {0: [_det(u0, v0)]}, cams, Ps, triangulation="ground"
        )
        assert persons[0].position_3d[2] == pytest.approx(0.0)

    def test_dlt_method_returns_3d(self, epfl_calib):
        cams, Ps = epfl_calib
        gx, gy = 30., 30.
        u0, v0 = project_to_image(cams[0]["ground_homography"], gx, gy)
        u1, v1 = project_to_image(cams[1]["ground_homography"], gx, gy)
        dets = {0: [_det(u0, v0)], 1: [_det(u1, v1)]}
        persons = fuse_ground_detections(dets, cams, Ps, max_dist=50., triangulation="dlt")
        assert persons[0].position_3d.shape == (3,)
        # X, Y should be approximately correct
        assert abs(persons[0].position_3d[0] - gx) < 1.0
        assert abs(persons[0].position_3d[1] - gy) < 1.0

    def test_reprojection_errors_computed_for_cameras_with_P(self, epfl_calib):
        """Cameras 0 and 1 should produce reprojection errors; 2 and 3 should not."""
        cams, Ps = epfl_calib
        u0, v0 = project_to_image(cams[0]["ground_homography"], 30., 30.)
        u1, v1 = project_to_image(cams[1]["ground_homography"], 30., 30.)
        u2, v2 = project_to_image(cams[2]["ground_homography"], 30., 30.)
        dets = {
            0: [_det(u0, v0)],
            1: [_det(u1, v1)],
            2: [_det(u2, v2)],
        }
        persons = fuse_ground_detections(dets, cams, Ps, max_dist=50.)
        assert len(persons) == 1
        errs = persons[0].reprojection_errors
        assert 0 in errs, "Camera 0 (has P) should have reprojection error"
        assert 1 in errs, "Camera 1 (has P) should have reprojection error"
        assert 2 not in errs, "Camera 2 (no P) should not have reprojection error"

    def test_n_cameras_field(self, epfl_calib):
        cams, Ps = epfl_calib
        u0, v0 = project_to_image(cams[0]["ground_homography"], 30., 30.)
        u1, v1 = project_to_image(cams[1]["ground_homography"], 30., 30.)
        dets = {0: [_det(u0, v0)], 1: [_det(u1, v1)]}
        persons = fuse_ground_detections(dets, cams, Ps, max_dist=50.)
        assert persons[0].n_cameras == 2


# PersonResult / FrameResult serialisation

def test_person_result_to_dict():
    pr = PersonResult(
        person_id=0,
        position_3d=np.array([1., 2., 0.]),
        ground_xy=np.array([1., 2.]),
        camera_detections={0: _det(100., 200.)},
        reprojection_errors={0: 1.5},
        n_cameras=1,
    )
    d = pr.to_dict()
    assert d["person_id"] == 0
    assert d["position_3d"] == [1., 2., 0.]
    assert d["reprojection_errors"]["0"] == pytest.approx(1.5)
    assert "camera_detections" in d


def test_frame_result_properties():
    pr1 = PersonResult(0, np.zeros(3), np.zeros(2), {}, {0: 2., 1: 4.}, 2)
    pr2 = PersonResult(1, np.zeros(3), np.zeros(2), {}, {0: 6.}, 1)
    fr = FrameResult(frame_id=10, persons=[pr1, pr2], n_cameras_active=2)

    assert fr.n_persons == 2
    assert fr.mean_reprojection_error == pytest.approx(4.0)

    d = fr.to_dict()
    assert d["frame_id"] == 10
    assert d["n_persons"] == 2
    assert d["n_cameras_active"] == 2


def test_frame_result_no_reprojection_errors():
    pr = PersonResult(0, np.zeros(3), np.zeros(2), {}, {}, 1)
    fr = FrameResult(0, [pr], 1)
    assert fr.mean_reprojection_error is None


def test_save_results_creates_valid_json(tmp_path):
    pr = PersonResult(0, np.array([1., 2., 0.]), np.array([1., 2.]), {}, {0: 1.5}, 1)
    fr = FrameResult(frame_id=42, persons=[pr], n_cameras_active=1)
    out = tmp_path / "results.json"
    save_results([fr], out)

    assert out.exists()
    data = json.loads(out.read_text())
    assert data["total_frames"] == 1
    assert data["total_person_detections"] == 1
    assert data["frames"][0]["frame_id"] == 42


# ReconstructionPipeline

@pytest.fixture(scope="module")
def pipeline():
    return ReconstructionPipeline(
        calib_path=CALIB_PATH,
        triangulation="ground",
        max_dist_m=50.0,
    )


class TestReconstructionPipeline:

    def test_init_loads_four_cameras(self, pipeline):
        assert len(pipeline.cameras) == 4

    def test_init_projection_matrices(self, pipeline):
        assert pipeline.proj_matrices[0] is not None
        assert pipeline.proj_matrices[1] is not None
        assert pipeline.proj_matrices[2] is None
        assert pipeline.proj_matrices[3] is None

    def test_process_frame_detections_empty(self, pipeline):
        result = pipeline.process_frame_detections(frame_id=0, detections={})
        assert isinstance(result, FrameResult)
        assert result.n_persons == 0

    def test_process_frame_detections_synthetic(self, pipeline):
        cams = pipeline.cameras
        gx, gy = 30., 30.
        dets = {}
        for cam_id in [0, 1]:
            u, v = project_to_image(cams[cam_id]["ground_homography"], gx, gy)
            dets[cam_id] = [_det(u, v)]

        result = pipeline.process_frame_detections(frame_id=100, detections=dets)
        assert isinstance(result, FrameResult)
        assert result.frame_id == 100
        assert result.n_persons >= 1
        p = result.persons[0]
        assert abs(p.ground_xy[0] - gx) < 0.5
        assert abs(p.ground_xy[1] - gy) < 0.5

    def test_process_frame_detections_multiple_persons(self, pipeline):
        cams = pipeline.cameras
        ground_truth = [(20., 20.), (40., 20.), (20., 40.), (40., 40.)]
        dets = {0: [], 1: []}
        for gx, gy in ground_truth:
            for cam_id in [0, 1]:
                u, v = project_to_image(cams[cam_id]["ground_homography"], gx, gy)
                dets[cam_id].append(_det(u, v))

        result = pipeline.process_frame_detections(frame_id=200, detections=dets)
        assert result.n_persons == 4

    def test_n_cameras_active_counted(self, pipeline):
        cams = pipeline.cameras
        u0, v0 = project_to_image(cams[0]["ground_homography"], 30., 30.)
        dets = {0: [_det(u0, v0)], 1: [], 2: [], 3: []}
        result = pipeline.process_frame_detections(0, dets)
        assert result.n_cameras_active == 1

    @pytest.mark.slow
    def test_process_videos_returns_frame_results(self, pipeline):
        videos = [f"data/4p-c{i}.avi" for i in range(4)]
        results = pipeline.process_videos(videos, max_frames=5, step=1)
        assert len(results) == 5
        for r in results:
            assert isinstance(r, FrameResult)
            assert r.frame_id >= 0

    @pytest.mark.slow
    def test_process_videos_detects_persons_in_middle_frames(self):
        """Frames 1500+ should have ≥1 person detected in at least one camera."""
        pipe = ReconstructionPipeline(
            calib_path=CALIB_PATH,
            conf_threshold=0.25,
            triangulation="ground",
        )
        # Open each video at frame 1500 manually, detect, reconstruct
        import cv2
        from src.calibration.parse_epfl import build_all_projection_matrices
        from src.reconstruction.pipeline import fuse_ground_detections

        cams = pipe.cameras
        Ps = build_all_projection_matrices(cams)
        dets = {}
        for cam_id in range(4):
            cap = cv2.VideoCapture(f"data/4p-c{cam_id}.avi")
            cap.set(cv2.CAP_PROP_POS_FRAMES, 1500)
            ret, frame = cap.read()
            cap.release()
            if ret:
                dets[cam_id] = pipe.detector.detect_frame(frame)

        result = pipe.process_frame_detections(1500, dets)
        assert result.n_persons >= 1, (
            f"Expected ≥1 person at frame 1500, got {result.n_persons}"
        )
