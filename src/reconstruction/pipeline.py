"""End-to-end multi-camera 3D reconstruction pipeline.

Flow per frame:
    video frames → detect persons (YOLOv8) → back-project foot-points
    to ground plane → match across cameras (Hungarian) → fuse / triangulate
    → FrameResult with 3D person positions.

Two entry-points:
    ReconstructionPipeline.process_videos()               — on-the-fly detection
    ReconstructionPipeline.process_from_detections_json() — pre-computed JSONs
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.calibration.parse_epfl import (
    back_project_ground,
    build_all_projection_matrices,
    parse_epfl_calibration,
    project_to_image,
)
from src.detection.keypoints import Detection, PersonDetector
from src.triangulation.dlt import triangulate_dlt
from src.triangulation.midpoint import triangulate_midpoint

# Result dataclasses

@dataclasses.dataclass
class PersonResult:
    """3D reconstruction result for one person in one frame.

    Attributes:
        person_id: index within the frame (0-based).
        position_3d: (3,) world-coordinate position [X, Y, Z].
            Z ≈ 0 for ground-plane method; may be non-zero for DLT/midpoint.
        ground_xy: (2,) averaged ground-plane position from inverse homography.
        camera_detections: which cameras saw this person and their Detection objects.
        reprojection_errors: pixel reprojection error per camera (only for cameras
            that have a projection matrix, i.e. cameras 0 and 1 in the 4p sequence).
        n_cameras: number of cameras that contributed a detection.
    """

    person_id: int
    position_3d: np.ndarray
    ground_xy: np.ndarray
    camera_detections: dict[int, Detection]
    reprojection_errors: dict[int, float]
    n_cameras: int

    def to_dict(self) -> dict:
        return {
            "person_id": self.person_id,
            "position_3d": self.position_3d.tolist(),
            "ground_xy": self.ground_xy.tolist(),
            "n_cameras": self.n_cameras,
            "camera_detections": {
                str(k): v.to_dict() for k, v in self.camera_detections.items()
            },
            "reprojection_errors": {
                str(k): round(v, 4) for k, v in self.reprojection_errors.items()
            },
        }


@dataclasses.dataclass
class FrameResult:
    """Reconstruction result for one video frame (all cameras combined).

    Attributes:
        frame_id: frame index in the video.
        persons: list of PersonResult for each detected person.
        n_cameras_active: number of cameras that had at least one detection.
    """

    frame_id: int
    persons: list[PersonResult]
    n_cameras_active: int

    @property
    def n_persons(self) -> int:
        return len(self.persons)

    @property
    def mean_reprojection_error(self) -> float | None:
        errors = [
            e
            for p in self.persons
            for e in p.reprojection_errors.values()
        ]
        return float(np.mean(errors)) if errors else None

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame_id,
            "n_persons": self.n_persons,
            "n_cameras_active": self.n_cameras_active,
            "mean_reprojection_error": self.mean_reprojection_error,
            "persons": [p.to_dict() for p in self.persons],
        }


# Cross-camera matching (public — also used by tests)

def match_cross_camera(
    ground_pts: dict[int, np.ndarray],
    max_dist: float = 50.0,
) -> list[dict[int, int]]:
    """Match foot-point ground positions across cameras with Hungarian algorithm.

    For each frame:
    1. The camera with the most detections is used as the reference.
    2. Each other camera's detections are matched to the reference using the
       Hungarian algorithm on Euclidean ground-plane distances.
    3. Detections that exceed *max_dist* from any reference person are added
       as new persons.

    Args:
        ground_pts: ``{cam_id: (N_i, 2)}`` ground-plane positions per camera.
            Only cameras with non-empty arrays should be included.
        max_dist: maximum ground distance (m) to consider two detections the
            same person.

    Returns:
        List of ``{cam_id: det_idx}`` dicts — one dict per person.
        ``det_idx`` is the index into the camera's detection list.
    """
    if not ground_pts:
        return []

    # Reference = camera with most detections
    ref_cam = max(ground_pts, key=lambda k: len(ground_pts[k]))
    ref_pts = ground_pts[ref_cam]

    persons: list[dict[int, int]] = [{ref_cam: j} for j in range(len(ref_pts))]
    # Keep anchor positions
    anchors: list[np.ndarray] = [ref_pts[j].copy() for j in range(len(ref_pts))]

    for cam_id, cam_pts in ground_pts.items():
        if cam_id == ref_cam or len(cam_pts) == 0:
            continue

        n_pers = len(persons)
        n_det = len(cam_pts)

        # Cost matrix: persons × detections
        cost = np.array([
            [np.linalg.norm(anchors[pi] - cam_pts[di]) for di in range(n_det)]
            for pi in range(n_pers)
        ])

        row_ind, col_ind = linear_sum_assignment(cost)

        matched_det: set[int] = set()
        for pi, di in zip(row_ind, col_ind):
            if cost[pi, di] <= max_dist:
                persons[pi][cam_id] = di
                matched_det.add(di)

        # Unmatched detections → new persons
        for di in range(n_det):
            if di not in matched_det:
                persons.append({cam_id: di})
                anchors.append(cam_pts[di].copy())

    return persons


# Ground-position fusion

def fuse_ground_detections(
    detections: dict[int, list[Detection]],
    cameras: list[dict],
    proj_matrices: list[np.ndarray | None],
    max_dist: float = 50.0,
    triangulation: str = "ground",
) -> list[PersonResult]:
    """Match detections across cameras and compute 3D person positions.

    Args:
        detections: ``{cam_id: [Detection, ...]}`` for this frame.
        cameras: camera dicts from :func:`~src.calibration.parse_epfl.parse_epfl_calibration`.
        proj_matrices: per-camera (3, 4) projection matrices; ``None`` for
            cameras without a head-plane homography (cameras 2, 3 in 4p).
        max_dist: max ground distance (ground-plane units) for cross-camera matching.
            For the EPFL 4p dataset 1 unit ≈ 2.8 cm, so 50 units ≈ 1.4 m.
        triangulation: ``'ground'`` (default) | ``'dlt'`` | ``'midpoint'``.
            ``'dlt'`` and ``'midpoint'`` use cameras with available P matrices
            (cameras 0 and 1); fall back to ground if fewer than 2 are available.

    Returns:
        List of :class:`PersonResult` objects, one per matched person.
    """
    if not detections:
        return []

    # back-project foot-points to ground plane
    ground_pts: dict[int, np.ndarray] = {}
    for cam_id, dets in detections.items():
        if not dets:
            continue
        H_g = cameras[cam_id]["ground_homography"]
        ground_pts[cam_id] = np.array([
            back_project_ground(H_g, d.foot_point[0], d.foot_point[1])
            for d in dets
        ])

    if not ground_pts:
        return []

    # match across cameras
    matched_persons = match_cross_camera(ground_pts, max_dist)

    # Step 3: compute 3D positions
    results: list[PersonResult] = []
    for person_id, cam_to_idx in enumerate(matched_persons):
        cam_dets: dict[int, Detection] = {}
        all_ground: list[np.ndarray] = []
        foot_pts_2d: list[tuple[float, float]] = []
        valid_P: list[np.ndarray] = []

        for cam_id, det_idx in cam_to_idx.items():
            det = detections[cam_id][det_idx]
            cam_dets[cam_id] = det
            all_ground.append(ground_pts[cam_id][det_idx])
            if proj_matrices[cam_id] is not None:
                foot_pts_2d.append(det.foot_point)
                valid_P.append(proj_matrices[cam_id])

        mean_ground = np.mean(all_ground, axis=0)
        position_3d = _compute_3d(mean_ground, foot_pts_2d, valid_P, triangulation)

        # Reprojection errors (only for cameras with P)
        repr_errs: dict[int, float] = {}
        for cam_id, det in cam_dets.items():
            P = proj_matrices[cam_id]
            if P is None:
                continue
            x_proj = P @ np.array([*position_3d, 1.0])
            x_proj = x_proj[:2] / x_proj[2]
            repr_errs[cam_id] = float(np.linalg.norm(x_proj - np.array(det.foot_point)))

        results.append(PersonResult(
            person_id=person_id,
            position_3d=position_3d,
            ground_xy=mean_ground,
            camera_detections=cam_dets,
            reprojection_errors=repr_errs,
            n_cameras=len(cam_dets),
        ))

    return results


def _compute_3d(
    mean_ground: np.ndarray,
    foot_pts_2d: list[tuple[float, float]],
    valid_P: list[np.ndarray],
    method: str,
) -> np.ndarray:
    """Compute 3D world position.

    Falls back to ground-plane (Z=0) if fewer than 2 cameras with P are available.
    """
    if method in ("dlt", "midpoint") and len(valid_P) >= 2:
        pts = np.array(foot_pts_2d)
        try:
            if method == "dlt":
                return triangulate_dlt(pts, valid_P)
            return triangulate_midpoint(pts, valid_P)
        except np.linalg.LinAlgError:
            pass  # fall through to ground plane

    return np.array([mean_ground[0], mean_ground[1], 0.0])


# Pipeline class

class ReconstructionPipeline:
    """Multi-camera 3D person reconstruction pipeline.

    Args:
        calib_path: path to EPFL calibration ``.txt`` file.
        model_name: YOLOv8 model for on-the-fly detection.
        conf_threshold: person detection confidence threshold.
        max_dist_m: maximum ground distance (m) for cross-camera matching.
        triangulation: ``'ground'`` | ``'dlt'`` | ``'midpoint'``.
        head_height: head-plane height in metres (used to recover projection
            matrices from homographies; 1.7 m is a sensible default).
        device: PyTorch device string for YOLOv8 inference.
    """

    def __init__(
        self,
        calib_path: str,
        model_name: str = "yolov8n-pose",
        conf_threshold: float = 0.3,
        max_dist_m: float = 50.0,
        triangulation: str = "ground",
        head_height: float = 1.7,
        device: str = "",
    ) -> None:
        self.cameras = parse_epfl_calibration(calib_path)
        self.proj_matrices = build_all_projection_matrices(self.cameras, head_height)
        self._detector: PersonDetector | None = None
        self._model_name = model_name
        self._conf = conf_threshold
        self._device = device
        self.max_dist_m = max_dist_m
        self.triangulation = triangulation

    @property
    def detector(self) -> PersonDetector:
        """Lazy-initialise the detector (avoids loading model unless needed)."""
        if self._detector is None:
            self._detector = PersonDetector(
                self._model_name, self._conf, self._device
            )
        return self._detector

    # public API

    def process_frame_detections(
        self,
        frame_id: int,
        detections: dict[int, list[Detection]],
    ) -> FrameResult:
        """Reconstruct 3D positions from pre-computed detections for one frame.

        Args:
            frame_id: frame index (for bookkeeping).
            detections: ``{cam_id: [Detection, ...]}`` for this frame.

        Returns:
            :class:`FrameResult` with 3D person positions.
        """
        n_active = sum(1 for dets in detections.values() if dets)
        persons = fuse_ground_detections(
            detections,
            self.cameras,
            self.proj_matrices,
            self.max_dist_m,
            self.triangulation,
        )
        return FrameResult(frame_id=frame_id, persons=persons, n_cameras_active=n_active)

    def process_videos(
        self,
        video_paths: list[str],
        max_frames: int | None = None,
        step: int = 1,
    ) -> list[FrameResult]:
        """Run end-to-end reconstruction on N synchronized video files.

        Reads one frame from each camera per iteration (assuming perfect
        temporal synchronisation, as in the EPFL dataset).

        Args:
            video_paths: per-camera video paths (in camera-index order).
            max_frames: stop after this many *processed* frames.
            step: process every N-th frame.

        Returns:
            List of :class:`FrameResult` objects.
        """
        caps = []
        for i, path in enumerate(video_paths):
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise FileNotFoundError(f"Cannot open video: {path}")
            caps.append(cap)

        results: list[FrameResult] = []
        frame_id = 0
        processed = 0

        try:
            while True:
                frames: dict[int, np.ndarray] = {}
                for cam_id, cap in enumerate(caps):
                    ret, frame = cap.read()
                    if not ret:
                        return results      # any camera exhausted → stop
                    frames[cam_id] = frame

                if frame_id % step == 0:
                    dets = {
                        cam_id: self.detector.detect_frame(frame)
                        for cam_id, frame in frames.items()
                    }
                    results.append(self.process_frame_detections(frame_id, dets))
                    processed += 1
                    if max_frames is not None and processed >= max_frames:
                        break

                frame_id += 1
        finally:
            for cap in caps:
                cap.release()

        return results

    def process_from_detections_json(
        self,
        json_dir: str | Path,
        max_frames: int | None = None,
    ) -> list[FrameResult]:
        """Load pre-computed detection JSONs and run reconstruction.

        Expects files ``cam0.json``, ``cam1.json``, … in *json_dir*
        (produced by ``scripts/run_detection.py``).

        Reconstruction runs only on frame IDs present in **all** available
        camera JSON files (temporal intersection).

        Args:
            json_dir: directory containing ``cam{i}.json`` files.
            max_frames: stop after this many frames.

        Returns:
            List of :class:`FrameResult` objects.
        """
        json_dir = Path(json_dir)
        cam_frames: dict[int, dict[int, list[Detection]]] = {}

        for cam_id in range(len(self.cameras)):
            path = json_dir / f"cam{cam_id}.json"
            if not path.exists():
                print(f"[WARN] {path} not found — camera {cam_id} excluded")
                continue
            cam_frames[cam_id] = _load_detection_json(path)
            print(f"  cam{cam_id}: {len(cam_frames[cam_id])} frames loaded")

        if not cam_frames:
            print("[ERROR] No detection JSON files found.")
            return []

        # Frame IDs present in all available cameras
        frame_id_sets = [set(fd.keys()) for fd in cam_frames.values()]
        common_ids = sorted(set.intersection(*frame_id_sets))
        if max_frames is not None:
            common_ids = common_ids[:max_frames]

        print(f"  {len(common_ids)} frames to reconstruct "
              f"(across {len(cam_frames)} cameras)")

        results: list[FrameResult] = []
        for frame_id in common_ids:
            dets = {
                cam_id: cam_frames[cam_id].get(frame_id, [])
                for cam_id in cam_frames
            }
            results.append(self.process_frame_detections(frame_id, dets))

        return results


# I/O helpers

def _load_detection_json(path: Path) -> dict[int, list[Detection]]:
    """Load a ``cam{i}.json`` file produced by ``scripts/run_detection.py``."""
    with open(path) as f:
        data = json.load(f)
    return {
        frame["frame_id"]: [Detection.from_dict(d) for d in frame["detections"]]
        for frame in data["frames"]
    }


def save_results(results: list[FrameResult], output_path: str | Path) -> None:
    """Serialise reconstruction results to a JSON file.

    Args:
        results: list of :class:`FrameResult` objects.
        output_path: output ``.json`` path.
    """
    frames_data = [r.to_dict() for r in results]
    n_persons_total = sum(d["n_persons"] for d in frames_data)
    all_errors = [
        e
        for d in frames_data
        for p in d["persons"]
        for e in p["reprojection_errors"].values()
    ]
    payload: dict = {
        "total_frames": len(frames_data),
        "total_person_detections": n_persons_total,
        "mean_reprojection_error_px": (
            round(float(np.mean(all_errors)), 4) if all_errors else None
        ),
        "frames": frames_data,
    }
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved → {output_path}  ({len(frames_data)} frames, "
          f"{n_persons_total} person-detections)")
