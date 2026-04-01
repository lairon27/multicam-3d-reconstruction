"""Tests for detection module (Etap 3).

Avoids loading any neural network — uses synthetic detections only.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.detection.keypoints import (
    COCO_KEYPOINT_NAMES,
    Detection,
    PersonDetector,
)
from src.visualization.reprojection import draw_detections, draw_reprojected_points


# Detection dataclass

def _make_detection(with_keypoints: bool = True) -> Detection:
    kp = None
    if with_keypoints:
        kp = np.zeros((17, 3), dtype=np.float32)
        kp[15] = [100.0, 200.0, 0.9]  # left_ankle visible
        kp[16] = [110.0, 202.0, 0.85]  # right_ankle visible
    return Detection(
        bbox=(50.0, 30.0, 160.0, 220.0),
        confidence=0.87,
        foot_point=(105.0, 201.0),
        keypoints=kp,
    )


def test_detection_to_dict_round_trip():
    det = _make_detection(with_keypoints=True)
    d = det.to_dict()
    det2 = Detection.from_dict(d)

    assert det2.bbox == pytest.approx(det.bbox)
    assert det2.confidence == pytest.approx(det.confidence)
    assert det2.foot_point == pytest.approx(det.foot_point)
    assert det2.keypoints is not None
    assert det2.keypoints.shape == (17, 3)
    np.testing.assert_allclose(det2.keypoints, det.keypoints, atol=1e-5)


def test_detection_to_dict_no_keypoints():
    det = _make_detection(with_keypoints=False)
    d = det.to_dict()
    assert "keypoints" not in d
    det2 = Detection.from_dict(d)
    assert det2.keypoints is None


def test_detection_dict_has_required_keys():
    det = _make_detection()
    d = det.to_dict()
    assert "bbox" in d
    assert "confidence" in d
    assert "foot_point" in d


def test_coco_keypoints_count():
    assert len(COCO_KEYPOINT_NAMES) == 17


# foot_point estimation (unit tests for _foot_point static method)

def test_foot_from_bbox_when_no_keypoints():
    foot = PersonDetector._foot_point(0.0, 100.0, 200.0, None)
    assert foot == pytest.approx((50.0, 200.0))


def test_foot_from_both_ankles():
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[15] = [80.0, 190.0, 0.9]
    kp[16] = [100.0, 192.0, 0.8]
    foot = PersonDetector._foot_point(60.0, 120.0, 200.0, kp)
    assert foot == pytest.approx((90.0, 191.0))


def test_foot_from_single_ankle():
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[15] = [80.0, 190.0, 0.9]   # left ankle visible
    kp[16] = [100.0, 192.0, 0.1]  # right ankle NOT visible
    foot = PersonDetector._foot_point(60.0, 120.0, 200.0, kp)
    assert foot == pytest.approx((80.0, 190.0))


def test_foot_falls_back_to_bbox_when_ankles_invisible():
    kp = np.zeros((17, 3), dtype=np.float32)  # all conf == 0
    foot = PersonDetector._foot_point(20.0, 80.0, 150.0, kp)
    assert foot == pytest.approx((50.0, 150.0))


# visualization

@pytest.fixture
def blank_frame() -> np.ndarray:
    return np.zeros((288, 360, 3), dtype=np.uint8)


def test_draw_detections_returns_same_shape(blank_frame):
    dets = [_make_detection(with_keypoints=True)]
    vis = draw_detections(blank_frame, dets)
    assert vis.shape == blank_frame.shape
    assert vis is not blank_frame  # must be a copy


def test_draw_detections_no_keypoints(blank_frame):
    dets = [_make_detection(with_keypoints=False)]
    vis = draw_detections(blank_frame, dets)
    assert vis.shape == blank_frame.shape


def test_draw_detections_empty_list(blank_frame):
    vis = draw_detections(blank_frame, [])
    np.testing.assert_array_equal(vis, blank_frame)


def test_draw_reprojected_points(blank_frame):
    pts = np.array([[100.0, 80.0], [200.0, 150.0]])
    vis = draw_reprojected_points(blank_frame, pts, labels=["P0", "P1"])
    assert vis.shape == blank_frame.shape
    assert vis is not blank_frame


# integration: real video + model

VIDEO_PATH = "data/4p-c0.avi"


@pytest.mark.slow
def test_detect_single_frame_real_video():
    """Run YOLOv8n-pose on a frame where people are visible (camera 0, frame 1500)."""
    import cv2
    cap = cv2.VideoCapture(VIDEO_PATH)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 1500)
    ret, frame = cap.read()
    cap.release()
    assert ret, "Cannot read camera 0 video at frame 1500"

    detector = PersonDetector(model_name="yolov8n-pose", conf_threshold=0.25)
    dets = detector.detect_frame(frame)

    # EPFL lab scene — 4 people present in this frame
    assert len(dets) >= 1, f"Expected >= 1 detection, got {len(dets)}"
    for d in dets:
        assert 0 < d.confidence <= 1.0
        x1, y1, x2, y2 = d.bbox
        assert x2 > x1 and y2 > y1
        assert d.keypoints is None or d.keypoints.shape == (17, 3)


@pytest.mark.slow
def test_detect_video_yields_frames():
    """Check that detect_video yields the correct number of frames."""
    detector = PersonDetector(model_name="yolov8n-pose", conf_threshold=0.3)
    results = list(detector.detect_video(VIDEO_PATH, max_frames=5, step=1))
    assert len(results) == 5
    for frame_id, dets in results:
        assert isinstance(frame_id, int)
        assert isinstance(dets, list)
