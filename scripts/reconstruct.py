#!/usr/bin/env python3
"""End-to-end 3D person reconstruction pipeline.

Two modes
---------
offline (default)
    Load pre-computed detection JSONs from ``data/detections/``
    (produced by ``scripts/run_detection.py``).  Much faster — no GPU needed.

online
    Run YOLOv8 detection on-the-fly while reading videos.

Examples
--------
# Offline, all frames, ground-plane method:
    python scripts/reconstruct.py

# Offline, first 300 frames, DLT triangulation:
    python scripts/reconstruct.py --max-frames 300 --triangulation dlt

# Online, every 5th frame, midpoint method:
    python scripts/reconstruct.py --mode online --step 5 --triangulation midpoint

# Offline with custom output path:
    python scripts/reconstruct.py --output data/results_dlt.json --triangulation dlt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.reconstruction.pipeline import ReconstructionPipeline, save_results

CALIB_PATH = "data/calibration/calibration_4p.txt"
DETECTION_DIR = "data/detections"
CAMERA_VIDEOS = [f"data/4p-c{i}.avi" for i in range(4)]
DEFAULT_OUTPUT = "data/reconstruction.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Multi-camera 3D person reconstruction (EPFL dataset)"
    )
    p.add_argument(
        "--mode", choices=["offline", "online"], default="offline",
        help="offline: use pre-computed detection JSONs  |  online: detect on-the-fly",
    )
    p.add_argument(
        "--detections", default=DETECTION_DIR,
        help="Detection JSON directory (offline mode, default: %(default)s)",
    )
    p.add_argument("--calib", default=CALIB_PATH)
    p.add_argument("--output", default=DEFAULT_OUTPUT)
    p.add_argument("--max-frames", type=int, default=None,
                   help="Process at most N frames")
    p.add_argument("--step", type=int, default=1,
                   help="Process every N-th frame (online mode only)")
    p.add_argument(
        "--triangulation", choices=["ground", "dlt", "midpoint"], default="ground",
        help="3D method: ground=inverse-homography (Z=0), "
             "dlt/midpoint=full 3D using cameras 0+1  (default: %(default)s)",
    )
    p.add_argument("--max-dist", type=float, default=50.0,
                   help="Max ground distance (m) for cross-camera person matching")
    p.add_argument("--head-height", type=float, default=1.7,
                   help="Head-plane height (m) used to reconstruct projection matrices")
    p.add_argument("--conf", type=float, default=0.3,
                   help="Detection confidence threshold (online mode)")
    p.add_argument("--model", default="yolov8n-pose",
                   help="YOLOv8 model name (online mode)")
    p.add_argument("--device", default="",
                   help="PyTorch device: cpu | cuda | mps | '' (auto)")
    return p.parse_args()


def print_summary(results) -> None:
    n = len(results)
    if n == 0:
        print("No frames processed.")
        return

    n_persons = [r.n_persons for r in results]
    all_errs = [
        e for r in results for p in r.persons for e in p.reprojection_errors.values()
    ]
    n_cams = [r.n_cameras_active for r in results]

    print(f"\n{'─' * 48}")
    print(f"  Frames processed      : {n}")
    print(f"  Persons/frame  avg    : {np.mean(n_persons):.2f}  "
          f"(max {max(n_persons)}, min {min(n_persons)})")
    print(f"  Active cameras/frame  : {np.mean(n_cams):.2f}")
    if all_errs:
        print(f"  Reprojection error    : "
              f"mean={np.mean(all_errs):.2f} px  "
              f"median={np.median(all_errs):.2f} px  "
              f"p95={np.percentile(all_errs, 95):.2f} px")
    else:
        print("  Reprojection error    : n/a "
              "(use --triangulation dlt/midpoint for errors)")
    print(f"{'─' * 48}")


def main() -> None:
    args = parse_args()

    print(f"Calibration   : {args.calib}")
    print(f"Mode          : {args.mode}")
    print(f"Triangulation : {args.triangulation}")
    print(f"Max dist (m)  : {args.max_dist}")
    print(f"Head height   : {args.head_height} m")

    pipeline = ReconstructionPipeline(
        calib_path=args.calib,
        model_name=args.model,
        conf_threshold=args.conf,
        max_dist_m=args.max_dist,
        triangulation=args.triangulation,
        head_height=args.head_height,
        device=args.device,
    )

    if args.mode == "offline":
        print(f"Detections dir: {args.detections}\n")
        results = pipeline.process_from_detections_json(
            args.detections,
            max_frames=args.max_frames,
        )
    else:
        missing = [v for v in CAMERA_VIDEOS if not Path(v).exists()]
        if missing:
            print(f"[ERROR] Missing videos: {missing}")
            sys.exit(1)
        print("Running on-the-fly detection (this is slow)…\n")
        results = pipeline.process_videos(
            CAMERA_VIDEOS,
            max_frames=args.max_frames,
            step=args.step,
        )

    if not results:
        print("[WARN] No results produced — nothing to save.")
        return

    print_summary(results)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    save_results(results, args.output)


if __name__ == "__main__":
    main()
