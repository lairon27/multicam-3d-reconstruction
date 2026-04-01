# Multi-Camera 3D Person Reconstruction

End-to-end pipeline that localises pedestrians in **3D space** from four synchronized cameras using geometric computer vision — calibration, 2D detection, cross-camera matching, and triangulation.

![Reconstruction demo](assets/reconstruction.gif)

---

## Pipeline

```
4 × raw video
      │
      ▼
┌─────────────────────┐
│  YOLOv8-pose        │  2D bounding boxes + 17 COCO keypoints
│  (per camera)       │  foot contact point via ankle keypoints
└──────────┬──────────┘
           │  Detection  (foot pixel u, v)
           ▼
┌─────────────────────┐
│  Back-projection    │  H_g⁻¹ · [u, v, 1]ᵀ  →  ground (X, Y)
│  via homography     │  (EPFL ground-plane calibration)
└──────────┬──────────┘
           │  Ground coordinates per camera
           ▼
┌─────────────────────┐
│  Cross-camera       │  Hungarian algorithm on Euclidean ground distance
│  person matching    │  threshold ≈ 1.4 m
└──────────┬──────────┘
           │  Person clusters  {cam_id → det_idx}
           ▼
┌─────────────────────┐
│  3D reconstruction  │  ground method : inverse homography (Z = 0)
│                     │  DLT           : Direct Linear Transform (SVD)
│                     │  midpoint      : least-squares ray intersection
└──────────┬──────────┘
           │  PersonResult  (position_3d, ground_xy, reprojection_errors)
           ▼
┌─────────────────────┐
│  Visualization      │  annotated video + top-view map + trajectory plots
└─────────────────────┘
```

---

## Results

Dataset: **EPFL Laboratory 4-person sequence** (4 cameras, 3915 frames, 288 × 360 px)

| Metric | Value |
|--------|-------|
| Frames processed | 500 |
| Persons detected / frame (avg) | 6.05 |
| Active cameras / frame (avg) | 1.83 |
| Mean reprojection error (DLT) | **9.19 px** |
| Median reprojection error | **5.19 px** |
| p95 reprojection error | 32.23 px |

### Top-view trajectories

![Top-view trajectories](assets/trajectories_topview.png)

### 3D space-time trajectories

![3D trajectories](assets/trajectories_3d.png)

### Reprojection error distribution

![Reprojection errors](assets/reprojection_errors.png)

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download videos

```bash
cd data/
wget https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/4p-c0.avi
wget https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/4p-c1.avi
wget https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/4p-c2.avi
wget https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/4p-c3.avi
```

### 3. Run detection (saves JSONs — GPU optional)

```bash
python scripts/run_detection.py --max-frames 500
```

### 4. Run reconstruction

```bash
# Ground-plane method (fast, Z = 0):
python scripts/reconstruct.py

# Full 3D with DLT triangulation:
python scripts/reconstruct.py --triangulation dlt --max-frames 500
```

### 5. Generate visualizations

```bash
python scripts/visualize.py
# outputs → assets/reconstruction.mp4 + .gif + trajectory/error plots
```

---

## Project Structure

```
multicam-3d-reconstruction/
├── src/
│   ├── calibration/
│   │   └── parse_epfl.py        # EPFL homography parser, back-projection, P matrix
│   ├── detection/
│   │   └── keypoints.py         # YOLOv8-pose wrapper, Detection dataclass
│   ├── triangulation/
│   │   ├── dlt.py               # DLT triangulation + RANSAC
│   │   └── midpoint.py          # least-squares midpoint method
│   ├── reconstruction/
│   │   └── pipeline.py          # cross-camera matching, fusion, ReconstructionPipeline
│   └── visualization/
│       ├── plot_3d.py            # matplotlib trajectory + error plots
│       └── reprojection.py      # OpenCV overlay + top-view renderer
├── scripts/
│   ├── run_detection.py          # CLI: detect on all cameras, save JSONs
│   ├── reconstruct.py            # CLI: offline/online reconstruction
│   └── visualize.py              # CLI: generate all visual outputs
├── tests/                        # 68 unit tests (pytest)
├── data/
│   └── calibration/
│       └── calibration_4p.txt   # EPFL camera calibration (included)
├── assets/                       # generated outputs (GIF, plots, video)
├── requirements.txt
└── LICENSE                       # MIT
```

---

## Calibration Details

The EPFL calibration provides, for each camera:

- **Ground homography H_g** (3×3): maps ground-plane coordinates → image pixels
- **Head homography H_h** (3×3), or scalar `0` for degenerate cameras

For cameras 0 and 1, a full **3×4 projection matrix P** is recovered:

```
P = [H_g[:,0] | H_g[:,1] | p3 | H_g[:,2]]

where  p3 = (α_h · H_h[:,2] − H_g[:,2]) / head_height
       α_h estimated via least squares from H_g ≈ α_h · H_h
```

Cameras 2 and 3 have a degenerate head plane (`height = 0`), so only ground-plane back-projection is available.

---

## Triangulation Methods

| Method | Description | Requires |
|--------|-------------|----------|
| `ground` | Inverse homography, Z = 0 | 1+ cameras |
| `dlt` | Direct Linear Transform (SVD null-space) | 2+ cameras with P |
| `midpoint` | Least-squares ray intersection | 2+ cameras with P |

---

## Running Tests

```bash
# Fast unit tests (~0.5 s):
pytest tests/ -m "not slow"

# Full suite including real video:
pytest tests/
```

---

## License

[MIT](LICENSE)
