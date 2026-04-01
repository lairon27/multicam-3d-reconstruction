#!/usr/bin/env python3
"""Generate all visualizations from reconstruction results.

Outputs (saved to assets/ by default)
--------------------------------------
reconstruction.mp4          annotated 4-camera grid + live top-view
reconstruction.gif           short animated GIF (for README)
trajectories_topview.png     bird's-eye trajectory plot
trajectories_3d.png          3D space-time trajectory plot
reprojection_errors.png      error box-plot + histogram (if errors available)

Prerequisites
-------------
Run the pipeline first:
    python scripts/run_detection.py [--max-frames N]
    python scripts/reconstruct.py   [--triangulation dlt]

Then:
    python scripts/visualize.py
    python scripts/visualize.py --max-frames 500
    python scripts/visualize.py --no-video      # plots only
    python scripts/visualize.py --triangulation dlt  # for error plot
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration.parse_epfl import (
    build_all_projection_matrices,
    parse_epfl_calibration,
)
from src.reconstruction.pipeline import FrameResult, PersonResult
from src.visualization.plot_3d import (
    get_ground_bounds,
    plot_3d_trajectories,
    plot_reprojection_error_stats,
    plot_topview_trajectories,
)
from src.visualization.reprojection import overlay_reconstruction, render_topview_cv2

CALIB_PATH = "data/calibration/calibration_4p.txt"
CAMERA_VIDEOS = [f"data/4p-c{i}.avi" for i in range(4)]
RECONSTRUCTION_JSON = "data/reconstruction.json"
OUTPUT_DIR = "assets"


# helpers

def load_results(json_path: str, max_frames: int | None) -> list[FrameResult]:
    """Load FrameResult objects from a reconstruction JSON file."""
    with open(json_path) as f:
        data = json.load(f)

    results = []
    for fd in data["frames"]:
        persons = []
        for pd in fd["persons"]:
            from src.detection.keypoints import Detection

            cam_dets: dict[int, Detection] = {}
            for k, v in pd.get("camera_detections", {}).items():
                cam_dets[int(k)] = Detection.from_dict(v)

            repr_errs = {int(k): v for k, v in pd.get("reprojection_errors", {}).items()}

            persons.append(PersonResult(
                person_id=pd["person_id"],
                position_3d=np.array(pd["position_3d"]),
                ground_xy=np.array(pd["ground_xy"]),
                camera_detections=cam_dets,
                reprojection_errors=repr_errs,
                n_cameras=pd["n_cameras"],
            ))

        results.append(FrameResult(
            frame_id=fd["frame_id"],
            persons=persons,
            n_cameras_active=fd["n_cameras_active"],
        ))

    if max_frames is not None:
        results = results[:max_frames]
    return results


class _VideoSeeker:
    """Lazy-seek VideoCapture: seeks only when needed (avoids re-opening)."""

    def __init__(self, path: str) -> None:
        self.cap = cv2.VideoCapture(path)
        self._pos: int = -1

    def get(self, frame_id: int) -> np.ndarray | None:
        if frame_id != self._pos + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ret, frame = self.cap.read()
        self._pos = frame_id if ret else self._pos
        return frame if ret else None

    def release(self) -> None:
        self.cap.release()


def _assemble_grid(
    cam_frames: dict[int, np.ndarray],
    result: FrameResult,
    cameras: list[dict],
    proj_matrices: list[np.ndarray | None],
    trajectories: dict[int, deque],
    bounds: tuple,
    topview_size: int,
) -> np.ndarray:
    """Build the 2×2 annotated camera grid with top-view panel.

    Layout (W × H):
        cam0 | cam1 | top-view
        cam2 | cam3 |  (same height)
    """
    annotated: dict[int, np.ndarray] = {}
    for cam_id in range(4):
        frame = cam_frames.get(cam_id)
        if frame is None:
            h = next(
                (f.shape[0] for f in cam_frames.values() if f is not None), 288
            )
            w = next(
                (f.shape[1] for f in cam_frames.values() if f is not None), 360
            )
            frame = np.zeros((h, w, 3), dtype=np.uint8)

        ann = overlay_reconstruction(
            frame,
            result.persons,
            cam_id,
            cameras[cam_id],
            proj_matrices[cam_id],
        )
        # camera-id label
        cv2.putText(ann, f"Cam {cam_id}  f={result.frame_id}",
                    (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                    cv2.LINE_AA)
        annotated[cam_id] = ann

    # 2×2 grid
    row0 = np.hstack([annotated[0], annotated[1]])
    row1 = np.hstack([annotated[2], annotated[3]])
    grid = np.vstack([row0, row1])          # (2H, 2W, 3)

    grid_h, grid_w = grid.shape[:2]

    # top-view (square canvas, then resize to full grid height)
    traj_dict = {pid: list(q) for pid, q in trajectories.items()}
    tv = render_topview_cv2(result.persons, traj_dict, bounds, canvas_size=topview_size)
    tv_resized = cv2.resize(tv, (topview_size, grid_h))

    return np.hstack([grid, tv_resized])


# main

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate 3D reconstruction visualizations")
    p.add_argument("--input",  default=RECONSTRUCTION_JSON,
                   help="Reconstruction JSON (default: %(default)s)")
    p.add_argument("--calib",  default=CALIB_PATH)
    p.add_argument("--output-dir", default=OUTPUT_DIR)
    p.add_argument("--max-frames", type=int, default=None,
                   help="Use at most N frames from the reconstruction")
    p.add_argument("--no-video", action="store_true",
                   help="Skip MP4/GIF generation (plots only)")
    p.add_argument("--no-plots", action="store_true",
                   help="Skip matplotlib plots (video only)")
    p.add_argument("--topview-size", type=int, default=360,
                   help="Side length of the top-view panel in the video (px)")
    p.add_argument("--gif-fps",  type=int, default=8,
                   help="Frames per second of the output GIF")
    p.add_argument("--gif-frames", type=int, default=60,
                   help="Max number of frames to include in the GIF")
    p.add_argument("--trail-len", type=int, default=60,
                   help="Number of past positions to show in the top-view trail")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── load data ─────────────────────────────────────────────────────────────
    if not Path(args.input).exists():
        print(f"[ERROR] Reconstruction file not found: {args.input}")
        print("  Run:  python scripts/reconstruct.py  first.")
        sys.exit(1)

    print(f"Loading {args.input} …")
    results = load_results(args.input, args.max_frames)
    print(f"  {len(results)} frames loaded")

    if not results:
        print("[ERROR] No frames to visualize.")
        sys.exit(1)

    cameras = parse_epfl_calibration(args.calib)
    proj_matrices = build_all_projection_matrices(cameras)
    bounds = get_ground_bounds(results)
    print(f"  Ground bounds  X: {bounds[0]}  Y: {bounds[1]}")

    if not args.no_plots:
        print("\nGenerating static plots …")
        plot_topview_trajectories(
            results, str(out_dir / "trajectories_topview.png")
        )
        plot_3d_trajectories(
            results, str(out_dir / "trajectories_3d.png")
        )
        plot_reprojection_error_stats(
            results, str(out_dir / "reprojection_errors.png")
        )

    if args.no_video:
        print("Skipping video/GIF (--no-video).")
        return

    # check videos exist
    missing = [v for v in CAMERA_VIDEOS if not Path(v).exists()]
    if missing:
        print(f"[WARN] Videos not found: {missing} — skipping video generation.")
        return

    seekers = [_VideoSeeker(v) for v in CAMERA_VIDEOS]
    trajectories: dict[int, deque] = {}
    gif_frames: list[np.ndarray] = []
    gif_sample_step = max(1, len(results) // args.gif_frames)

    # Determine output frame size from first result
    sample_frame = seekers[0].get(results[0].frame_id)
    if sample_frame is None:
        print("[WARN] Cannot read first video frame — skipping video.")
        return

    fh, fw = sample_frame.shape[:2]
    grid_w = fw * 2 + args.topview_size
    grid_h = fh * 2
    seekers[0].cap.set(cv2.CAP_PROP_POS_FRAMES, results[0].frame_id)  # reset

    video_path = str(out_dir / "reconstruction.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_path, fourcc, 15.0, (grid_w, grid_h))

    print(f"\nRendering video {grid_w}×{grid_h} → {video_path}")
    print(f"  {len(results)} frames  |  GIF every {gif_sample_step} frame(s)")

    for idx, result in enumerate(results):
        # read frames from all cameras
        cam_frames: dict[int, np.ndarray | None] = {}
        for cam_id, seeker in enumerate(seekers):
            cam_frames[cam_id] = seeker.get(result.frame_id)

        # update trajectory history
        for person in result.persons:
            pid = person.person_id
            if pid not in trajectories:
                trajectories[pid] = deque(maxlen=args.trail_len)
            trajectories[pid].append(tuple(person.ground_xy))

        # assemble annotated grid
        grid = _assemble_grid(
            cam_frames,
            result,
            cameras,
            proj_matrices,
            trajectories,
            bounds,
            args.topview_size,
        )
        writer.write(grid)

        # collect GIF frames
        if idx % gif_sample_step == 0:
            gif_frames.append(grid.copy())

        if idx % 50 == 0:
            n_p = result.n_persons
            print(f"  {idx:5d}/{len(results)}  frame={result.frame_id}  "
                  f"persons={n_p}")

    writer.release()
    for s in seekers:
        s.release()
    print(f"Video saved → {video_path}")

    gif_path = str(out_dir / "reconstruction.gif")
    _save_gif(gif_frames, gif_path, fps=args.gif_fps)


def _save_gif(frames: list[np.ndarray], path: str, fps: int = 8) -> None:
    """Save a list of BGR frames as an animated GIF using Pillow."""
    if not frames:
        return
    try:
        from PIL import Image
    except ImportError:
        print("[WARN] Pillow not installed — skipping GIF. "
              "Install with: pip install Pillow")
        return

    # Scale down for a smaller GIF
    scale = 0.5
    pil_frames = []
    for bgr in frames:
        h, w = bgr.shape[:2]
        small = cv2.resize(bgr, (int(w * scale), int(h * scale)))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        pil_frames.append(Image.fromarray(rgb))

    duration_ms = int(1000 / fps)
    pil_frames[0].save(
        path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"GIF saved → {path}  ({len(pil_frames)} frames @ {fps} fps)")


if __name__ == "__main__":
    main()
