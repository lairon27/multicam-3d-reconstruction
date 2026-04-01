"""Person detector based on YOLOv8 (bounding boxes + optional pose keypoints)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

# COCO-17 keypoint names
COCO_KEYPOINT_NAMES: list[str] = [
    "nose",
    "left_eye", "right_eye",
    "left_ear", "right_ear",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
]

LEFT_ANKLE_IDX = 15
RIGHT_ANKLE_IDX = 16
_KP_CONF_THRESH = 0.3


@dataclasses.dataclass
class Detection:
    """Single-person detection result for one frame.

    Attributes:
        bbox: (x1, y1, x2, y2) in pixel coordinates.
        confidence: detection confidence score.
        foot_point: estimated ground-contact point (u, v) — used for
            triangulation via ground-plane homography.
            Derived from ankle keypoints when visible, otherwise
            falls back to the bottom-centre of the bounding box.
        keypoints: (17, 3) array of [x, y, conf] per COCO joint, or None.
        track_id: optional tracker ID.
    """

    bbox: tuple[float, float, float, float]
    confidence: float
    foot_point: tuple[float, float]
    keypoints: np.ndarray | None = None
    track_id: int | None = None

    def to_dict(self) -> dict:
        d: dict = {
            "bbox": list(self.bbox),
            "confidence": float(self.confidence),
            "foot_point": list(self.foot_point),
        }
        if self.keypoints is not None:
            d["keypoints"] = self.keypoints.tolist()
        if self.track_id is not None:
            d["track_id"] = self.track_id
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Detection:
        kp = d.get("keypoints")
        return cls(
            bbox=tuple(d["bbox"]),  # type: ignore[arg-type]
            confidence=d["confidence"],
            foot_point=tuple(d["foot_point"]),  # type: ignore[arg-type]
            keypoints=np.array(kp, dtype=np.float32) if kp is not None else None,
            track_id=d.get("track_id"),
        )


class PersonDetector:
    """YOLOv8-based person detector.

    Supports two modes:
        - ``yolov8n-pose`` (default): bounding boxes **and** 17 COCO pose
          keypoints. Recommended for 3D reconstruction because ankle keypoints
          give a better ground-contact estimate than bbox bottom.
        - ``yolov8n`` / ``yolov8s`` etc.: bounding boxes only.

    Args:
        model_name: ultralytics model identifier (downloaded on first use).
        conf_threshold: minimum detection confidence.
        device: ``'cpu'``, ``'cuda'``, ``'mps'``, or ``''`` (auto).
    """

    def __init__(
        self,
        model_name: str = "yolov8n-pose",
        conf_threshold: float = 0.3,
        device: str = "",
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(model_name)
        self.conf_threshold = conf_threshold
        self.device = device
        self._has_pose = "pose" in model_name

    # public API

    def detect_frame(self, frame: np.ndarray) -> list[Detection]:
        """Run detection on a single BGR frame.

        Args:
            frame: (H, W, 3) BGR image as returned by ``cv2.VideoCapture``.

        Returns:
            List of :class:`Detection` objects, one per detected person.
        """
        results = self.model(
            frame,
            conf=self.conf_threshold,
            classes=[0],
            verbose=False,
            device=self.device,
        )

        detections: list[Detection] = []
        for r in results:
            boxes = r.boxes
            kps = r.keypoints if self._has_pose else None

            for idx in range(len(boxes)):
                x1, y1, x2, y2 = boxes.xyxy[idx].cpu().numpy().tolist()
                conf = float(boxes.conf[idx].cpu())

                kp_arr: np.ndarray | None = None
                if kps is not None and kps.data is not None and idx < len(kps.data):
                    kp_arr = kps.data[idx].cpu().numpy().astype(np.float32)

                foot = self._foot_point(x1, x2, y2, kp_arr)
                detections.append(Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=conf,
                    foot_point=foot,
                    keypoints=kp_arr,
                ))

        return detections

    def detect_video(
        self,
        video_path: str | Path,
        max_frames: int | None = None,
        step: int = 1,
    ) -> Iterator[tuple[int, list[Detection]]]:
        """Yield ``(frame_id, detections)`` for each processed frame.

        Args:
            video_path: path to an ``.avi`` / ``.mp4`` video file.
            max_frames: stop after this many *processed* frames (``None`` = all).
            step: process every N-th frame (default 1 = every frame).
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        frame_id = 0
        processed = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_id % step == 0:
                    yield frame_id, self.detect_frame(frame)
                    processed += 1
                    if max_frames is not None and processed >= max_frames:
                        break
                frame_id += 1
        finally:
            cap.release()

    # helpers

    @staticmethod
    def _foot_point(
        x1: float, x2: float, y2: float,
        kp: np.ndarray | None,
    ) -> tuple[float, float]:
        """Estimate the ground-contact (foot) point.

        Priority:
        1. Mid-point of both ankles if both are visible.
        2. Visible ankle if only one is visible.
        3. Bottom-centre of bounding box as fallback.
        """
        bbox_foot = ((x1 + x2) / 2.0, y2)

        if kp is None:
            return bbox_foot

        l_ankle = kp[LEFT_ANKLE_IDX]
        r_ankle = kp[RIGHT_ANKLE_IDX]
        l_vis = l_ankle[2] > _KP_CONF_THRESH
        r_vis = r_ankle[2] > _KP_CONF_THRESH

        if l_vis and r_vis:
            return (
                float((l_ankle[0] + r_ankle[0]) / 2),
                float((l_ankle[1] + r_ankle[1]) / 2),
            )
        if l_vis:
            return float(l_ankle[0]), float(l_ankle[1])
        if r_vis:
            return float(r_ankle[0]), float(r_ankle[1])
        return bbox_foot
