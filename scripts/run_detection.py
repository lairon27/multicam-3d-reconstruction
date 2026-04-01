#!/usr/bin/env python3
"""Run YOLOv8 person detection on all EPFL camera videos and save results.

Outputs one JSON file per camera to data/detections/.

Usage:
    # full run (all frames, every frame)
    python scripts/run_detection.py

    # quick test: first 200 frames, every 5th frame
    python scripts/run_detection.py --max-frames 200 --step 5

    # bbox-only model
    python scripts/run_detection.py --model yolov8n

    # save sample image for visual inspection (camera 0)
    python scripts/run_detection.py --max-frames 500 --sample-grid
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detection.keypoints import Detection, PersonDetector
from src.visualization.reprojection import make_detection_grid

DEFAULT_VIDEO_DIR = "data"
DEFAULT_VIDEO_GLOB = "4p-c*.avi"


def _discover_videos(video_dir: str, pattern: str) -> list[Path]:
    """Return sorted list of video files matching *pattern* inside *video_dir*."""
    return sorted(Path(video_dir).glob(pattern))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Detect persons in EPFL multi-camera videos (YOLOv8)"
    )
    p.add_argument(
        "videos", nargs="*",
        help="Video file paths. If omitted, all files matching --pattern inside "
             "--video-dir are used automatically.",
    )
    p.add_argument("--video-dir", default=DEFAULT_VIDEO_DIR,
                   help="Directory to search for videos (default: %(default)s)")
    p.add_argument("--pattern", default=DEFAULT_VIDEO_GLOB,
                   help="Glob pattern for auto-discovery (default: %(default)s)")
    p.add_argument("--model", default="yolov8n-pose",
                   help="YOLOv8 model name (default: yolov8n-pose)")
    p.add_argument("--conf", type=float, default=0.3,
                   help="Confidence threshold (default: 0.3)")
    p.add_argument("--max-frames", type=int, default=None,
                   help="Stop after this many processed frames per camera")
    p.add_argument("--step", type=int, default=1,
                   help="Process every N-th frame (default: 1)")
    p.add_argument("--output", default="data/detections",
                   help="Output directory for JSON files")
    p.add_argument("--device", default="",
                   help="Device: cpu | cuda | mps | '' (auto)")
    p.add_argument("--sample-grid", action="store_true",
                   help="Save a visual sample grid for each camera to assets/")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve video list: explicit paths take priority, otherwise auto-discover
    if args.videos:
        camera_videos = [Path(v) for v in args.videos]
    else:
        camera_videos = _discover_videos(args.video_dir, args.pattern)

    if not camera_videos:
        print(f"[ERROR] No videos found in '{args.video_dir}' matching '{args.pattern}'")
        print("  Pass paths explicitly:  python run_detection.py data/cam0.avi data/cam1.avi ...")
        sys.exit(1)

    print(f"Model : {args.model}")
    print(f"Conf  : {args.conf}  step={args.step}  max_frames={args.max_frames}")
    print(f"Videos: {len(camera_videos)} found")
    print(f"Output: {out_dir}\n")

    detector = PersonDetector(
        model_name=args.model,
        conf_threshold=args.conf,
        device=args.device,
    )

    for cam_id, video_path in enumerate(camera_videos):
        if not video_path.exists():
            print(f"[SKIP] Camera {cam_id}: {video_path} not found")
            continue

        print(f"Camera {cam_id}: {video_path}")
        frames_data: list[dict] = []
        detections_by_frame: dict[int, list[Detection]] = {}

        for frame_id, dets in detector.detect_video(
            video_path,
            max_frames=args.max_frames,
            step=args.step,
        ):
            frames_data.append({
                "frame_id": frame_id,
                "detections": [d.to_dict() for d in dets],
            })
            detections_by_frame[frame_id] = dets

            if frame_id % 200 == 0:
                counts = [len(d) for d in detections_by_frame.values()]
                avg = sum(counts) / len(counts) if counts else 0
                print(f"  frame {frame_id:5d}  "
                      f"this_frame={len(dets)}  avg_per_frame={avg:.1f}")

        # save JSON
        out_path = out_dir / f"cam{cam_id}.json"
        payload = {
            "camera_id": cam_id,
            "video_path": str(video_path),
            "model": args.model,
            "conf_threshold": args.conf,
            "step": args.step,
            "total_frames_processed": len(frames_data),
            "frames": frames_data,
        }
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"  → {out_path}  ({len(frames_data)} frames)")

        # optional visual grid
        if args.sample_grid and detections_by_frame:
            Path("assets").mkdir(exist_ok=True)
            grid_path = f"assets/detections_cam{cam_id}.jpg"
            make_detection_grid(
                str(video_path),
                detections_by_frame,
                grid_path,
                n_cols=4,
                n_rows=2,
            )

    print("\nDone.")


if __name__ == "__main__":
    main()
