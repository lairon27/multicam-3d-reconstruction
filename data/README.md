# Data

Video files are **not committed** to git (excluded via `.gitignore`).

## EPFL Multi-Camera Pedestrian Dataset (4-person sequence)

| File | URL |
|------|-----|
| Camera 0 | https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/4p-c0.avi |
| Camera 1 | https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/4p-c1.avi |
| Camera 2 | https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/4p-c2.avi |
| Camera 3 | https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/4p-c3.avi |

Place downloaded `.avi` files in this `data/` directory.

## Calibration

`data/calibration/calibration_4p.txt` — homography matrices for all 4 cameras (already included).

## Verify OpenCV can read the videos

```python
import cv2
cap = cv2.VideoCapture("data/4p-c0.avi")
ret, frame = cap.read()
print(ret, frame.shape)   # should print: True (480, 640, 3) or similar
cap.release()
```

If OpenCV fails to read, re-encode with FFmpeg:

```bash
ffmpeg -i data/4p-c0.avi -c:v libx264 data/4p-c0.mp4
```
