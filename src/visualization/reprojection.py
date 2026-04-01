"""Draw 2D detections on frames and reproject 3D points back to image plane.

Detection-level functions (Etap 3)
------------------------------------
draw_detections          bboxes + skeleton + foot dots on a single frame
draw_reprojected_points  generic 2D point overlay
make_detection_grid      save a static grid of sample frames

Reconstruction overlay (Etap 6)
---------------------------------
overlay_reconstruction   draw reprojected 3D positions per person
render_topview_cv2       render a bird's-eye map as a BGR image
"""

from __future__ import annotations

import cv2
import numpy as np

from src.detection.keypoints import Detection

# ── person colour palette (BGR, consistent with plot_3d.py hex palette) ──────
_PERSON_PALETTE_BGR: list[tuple[int, int, int]] = [
    (75,  25,  230),   # 0 red
    (75,  180, 60),    # 1 green
    (216, 99,  67),    # 2 blue
    (49,  130, 245),   # 3 orange
    (244, 212, 66),    # 4 cyan
    (145, 30,  145),   # 5 purple
    (230, 50,  240),   # 6 magenta
    (70,  239, 191),   # 7 lime
]


def person_color_bgr(person_id: int) -> tuple[int, int, int]:
    """BGR colour for a given person ID (consistent across all visualizations)."""
    return _PERSON_PALETTE_BGR[person_id % len(_PERSON_PALETTE_BGR)]

# COCO-17 skeleton edges (index pairs)
COCO_SKELETON: list[tuple[int, int]] = [
    (0, 1), (0, 2), (1, 3), (2, 4),            # face
    (5, 6),                                       # shoulders
    (5, 7), (7, 9), (6, 8), (8, 10),            # arms
    (11, 12),                                     # hips
    (5, 11), (6, 12),                             # torso sides
    (11, 13), (13, 15), (12, 14), (14, 16),     # legs
]

# distinct colours per track / detection index
_PALETTE: list[tuple[int, int, int]] = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
    (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
    (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
    (100, 115, 255), (132, 56, 255), (82, 0, 133), (255, 0, 170),
]


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    draw_bbox: bool = True,
    draw_keypoints: bool = True,
    draw_foot: bool = True,
) -> np.ndarray:
    """Return an annotated copy of *frame* with detections overlaid.

    Args:
        frame: BGR image (H, W, 3).
        detections: detections for this frame.
        draw_bbox: draw bounding rectangles with confidence label.
        draw_keypoints: draw pose skeleton when keypoints are available.
        draw_foot: draw the foot contact point (yellow dot).

    Returns:
        Annotated BGR frame (same shape as input).
    """
    vis = frame.copy()

    for i, det in enumerate(detections):
        color = _PALETTE[i % len(_PALETTE)]
        x1, y1, x2, y2 = (int(v) for v in det.bbox)

        if draw_bbox:
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label = f"p{i} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(vis, (x1, y1 - th - 6), (x1 + tw + 2, y1), color, -1)
            cv2.putText(vis, label, (x1 + 1, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

        if draw_keypoints and det.keypoints is not None:
            _draw_skeleton(vis, det.keypoints, color)

        if draw_foot:
            fu, fv = int(det.foot_point[0]), int(det.foot_point[1])
            cv2.circle(vis, (fu, fv), 6, (0, 255, 255), -1)
            cv2.circle(vis, (fu, fv), 6, (0, 0, 0), 1)

    return vis


def draw_reprojected_points(
    frame: np.ndarray,
    points_2d: np.ndarray,
    color: tuple[int, int, int] = (0, 128, 255),
    radius: int = 6,
    labels: list[str] | None = None,
) -> np.ndarray:
    """Draw 2D reprojected points (from triangulated 3D) on *frame*.

    Args:
        frame: BGR image.
        points_2d: (N, 2) array of pixel coordinates.
        color: circle colour (BGR).
        radius: circle radius in pixels.
        labels: optional list of N label strings.

    Returns:
        Annotated copy.
    """
    vis = frame.copy()
    for idx, (u, v) in enumerate(points_2d):
        pt = (int(u), int(v))
        cv2.circle(vis, pt, radius, color, -1)
        cv2.circle(vis, pt, radius, (255, 255, 255), 1)
        if labels and idx < len(labels):
            cv2.putText(vis, labels[idx], (pt[0] + 8, pt[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return vis


def make_detection_grid(
    video_path: str,
    detections_by_frame: dict[int, list[Detection]],
    output_path: str,
    n_cols: int = 4,
    n_rows: int = 1,
) -> None:
    """Save a grid of sample frames showing detections.

    Selects ``n_cols * n_rows`` evenly-spaced frames from
    *detections_by_frame* and saves them as a single image.

    Args:
        video_path: source video to read frames from.
        detections_by_frame: ``{frame_id: [Detection, ...]}``.
        output_path: path for the saved grid image (PNG/JPG).
        n_cols: columns in the grid.
        n_rows: rows in the grid.
    """
    n_samples = n_cols * n_rows
    frame_ids = sorted(detections_by_frame.keys())
    step = max(1, len(frame_ids) // n_samples)
    sample_ids = frame_ids[::step][:n_samples]

    cap = cv2.VideoCapture(video_path)
    tiles: list[np.ndarray] = []
    for fid in sample_ids:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ret, frame = cap.read()
        if not ret:
            continue
        vis = draw_detections(frame, detections_by_frame[fid])
        tiles.append(vis)
    cap.release()

    if not tiles:
        return

    # pad to full grid if needed
    while len(tiles) < n_samples:
        tiles.append(np.zeros_like(tiles[0]))

    rows = [np.hstack(tiles[r * n_cols:(r + 1) * n_cols]) for r in range(n_rows)]
    grid = np.vstack(rows)
    cv2.imwrite(output_path, grid)
    print(f"Detection grid saved → {output_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Reconstruction overlay (Etap 6)
# ──────────────────────────────────────────────────────────────────────────────

def overlay_reconstruction(
    frame: np.ndarray,
    persons: "list[PersonResult]",
    cam_id: int,
    camera: dict,
    P: np.ndarray | None = None,
) -> np.ndarray:
    """Draw reconstructed 3D positions (reprojected to image) on a camera frame.

    For each person:
    - Projects ``position_3d`` back to image via *P* (if available) or via the
      ground homography (Z=0).
    - Draws a coloured filled circle at the reprojected position.
    - If the person was detected in this camera: draws the bounding box,
      skeleton, detected foot-point (⊕), and an error-vector line from the
      detected foot to the reprojected position.
    - Adds a small label with person ID and reprojection error.
    - If the person was **not** detected in this camera, shows a hollow circle
      (prediction only) to indicate where the person *should* appear.

    Args:
        frame: BGR source image.
        persons: persons from a :class:`~src.reconstruction.pipeline.FrameResult`.
        cam_id: which camera this frame belongs to.
        camera: camera calibration dict (must contain ``'ground_homography'``).
        P: (3, 4) projection matrix for this camera, or ``None``.

    Returns:
        Annotated BGR frame (copy of *frame*).
    """
    from src.calibration.parse_epfl import project_to_image  # local import avoids circular

    vis = frame.copy()
    H_g = camera["ground_homography"]
    H, W = frame.shape[:2]

    for person in persons:
        color = person_color_bgr(person.person_id)
        gx, gy = float(person.ground_xy[0]), float(person.ground_xy[1])

        # ── compute reprojected pixel position ────────────────────────────────
        try:
            if P is not None:
                x_h = P @ np.array([*person.position_3d, 1.0])
                u_r, v_r = float(x_h[0] / x_h[2]), float(x_h[1] / x_h[2])
            else:
                u_r, v_r = project_to_image(H_g, gx, gy)
        except Exception:
            continue

        ur, vr = int(round(u_r)), int(round(v_r))
        in_bounds = 0 <= ur < W and 0 <= vr < H

        # ── person detected in this camera ────────────────────────────────────
        if cam_id in person.camera_detections:
            det = person.camera_detections[cam_id]

            # bounding box
            x1, y1, x2, y2 = (int(v) for v in det.bbox)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            # skeleton
            if det.keypoints is not None:
                _draw_skeleton(vis, det.keypoints, color)

            # detected foot (yellow cross)
            fu, fv = int(det.foot_point[0]), int(det.foot_point[1])
            cv2.drawMarker(vis, (fu, fv), (0, 255, 255),
                           cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)

            # error vector: detection → reprojection
            if in_bounds:
                cv2.line(vis, (fu, fv), (ur, vr), color, 1, cv2.LINE_AA)

            # reprojected position (filled circle)
            if in_bounds:
                cv2.circle(vis, (ur, vr), 8, color, -1)
                cv2.circle(vis, (ur, vr), 8, (255, 255, 255), 1)

            # label
            if in_bounds:
                err = person.reprojection_errors.get(cam_id)
                label = f"P{person.person_id}"
                if err is not None:
                    label += f" {err:.1f}px"
                (tw, th), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1
                )
                cv2.rectangle(vis, (ur + 1, vr - th - 7),
                              (ur + tw + 5, vr - 1), color, -1)
                cv2.putText(vis, label, (ur + 3, vr - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)

        # ── person NOT detected — show prediction only ────────────────────────
        elif in_bounds:
            cv2.circle(vis, (ur, vr), 8, color, 1)          # hollow
            cv2.putText(vis, f"P{person.person_id}?",
                        (ur + 10, vr + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

    return vis


def render_topview_cv2(
    persons: "list[PersonResult]",
    trajectories: "dict[int, list[tuple[float, float]]]",
    bounds: tuple[tuple[float, float], tuple[float, float]],
    canvas_size: int = 300,
) -> np.ndarray:
    """Render a top-view bird's-eye BGR image.

    Shows current person positions (filled circles) and trajectory tails
    (fading coloured lines).  Drawn entirely with OpenCV — no matplotlib
    required, suitable for real-time rendering inside the video loop.

    Args:
        persons: persons in the **current** frame.
        trajectories: ``{person_id: [(x, y), …]}`` history (most-recent last).
        bounds: ``((xmin, xmax), (ymin, ymax))`` of the ground coordinate system.
        canvas_size: output image side length in pixels.

    Returns:
        ``(canvas_size, canvas_size, 3)`` BGR image.
    """
    (xmin, xmax), (ymin, ymax) = bounds
    xrange = max(xmax - xmin, 1e-6)
    yrange = max(ymax - ymin, 1e-6)
    pad = 18

    canvas = np.full((canvas_size, canvas_size, 3), 245, dtype=np.uint8)

    # grid lines
    for frac in (0.25, 0.5, 0.75):
        gx = int(pad + frac * (canvas_size - 2 * pad))
        gy = int(pad + frac * (canvas_size - 2 * pad))
        cv2.line(canvas, (gx, pad), (gx, canvas_size - pad), (210, 210, 210), 1)
        cv2.line(canvas, (pad, gy), (canvas_size - pad, gy), (210, 210, 210), 1)

    # border
    cv2.rectangle(canvas, (pad - 1, pad - 1),
                  (canvas_size - pad, canvas_size - pad), (160, 160, 160), 1)

    def to_px(gx: float, gy: float) -> tuple[int, int]:
        px = int(pad + (gx - xmin) / xrange * (canvas_size - 2 * pad))
        # flip Y so +Y is upward
        py = int(canvas_size - pad - (gy - ymin) / yrange * (canvas_size - 2 * pad))
        return px, py

    # trajectory tails (fading)
    for pid, hist in trajectories.items():
        if len(hist) < 2:
            continue
        color = person_color_bgr(pid)
        pts = [to_px(x, y) for x, y in hist]
        n = len(pts)
        for k in range(1, n):
            alpha = k / n
            c = tuple(int(v * alpha + 245 * (1 - alpha)) for v in color)
            cv2.line(canvas, pts[k - 1], pts[k], c, 1, cv2.LINE_AA)

    # current positions
    for person in persons:
        color = person_color_bgr(person.person_id)
        gx, gy = float(person.ground_xy[0]), float(person.ground_xy[1])
        px, py = to_px(gx, gy)
        cv2.circle(canvas, (px, py), 7, color, -1)
        cv2.circle(canvas, (px, py), 7, (255, 255, 255), 1)
        cv2.putText(canvas, str(person.person_id), (px + 9, py + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                    cv2.LINE_AA)

    # title label
    cv2.putText(canvas, "Top view", (pad, canvas_size - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1)

    return canvas


# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────

# Forward-declare PersonResult type for annotations (avoid circular import)
# The actual class is imported lazily inside overlay_reconstruction.
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from src.reconstruction.pipeline import PersonResult


def _draw_skeleton(
    frame: np.ndarray,
    keypoints: np.ndarray,
    color: tuple[int, int, int],
    conf_thresh: float = 0.3,
) -> None:
    """Draw skeleton joints and limbs in-place on *frame*."""
    for x, y, conf in keypoints:
        if conf > conf_thresh:
            cv2.circle(frame, (int(x), int(y)), 3, color, -1)

    for i, j in COCO_SKELETON:
        xi, yi, ci = keypoints[i]
        xj, yj, cj = keypoints[j]
        if ci > conf_thresh and cj > conf_thresh:
            cv2.line(frame, (int(xi), int(yi)), (int(xj), int(yj)), color, 2)
