"""Parse EPFL multi-camera calibration files and build projection matrices.

Supports the EPFL ground-plane / head-plane homography format used in the
Laboratory and Terrace pedestrian datasets.  Provides utilities for forward
projection (ground → image), back-projection (image → ground), and recovery
of full 3×4 projection matrices from the two homographies.
"""

import numpy as np


def parse_epfl_calibration(filepath: str) -> list[dict]:
    """Parse EPFL multi-camera calibration file.

    Returns list of dicts per camera with keys:
        - 'ground_homography': 3x3 np.array (or None)
        - 'head_homography': 3x3 np.array (or None)
        - 'head_plane_height': float (or None) — if head plane is degenerate
    """
    with open(filepath, 'r') as f:
        lines = f.readlines()

    cameras = []
    current_camera = {}
    reading = None
    matrix_rows = []

    for line in lines:
        line = line.strip()

        if not line:
            continue

        if line.startswith('# Camera'):
            if current_camera:
                cameras.append(current_camera)
            current_camera = {
                'ground_homography': None,
                'head_homography': None,
                'head_plane_height': None,
            }
            reading = None
            matrix_rows = []
            continue

        if 'Ground plane homography' in line:
            reading = 'ground'
            matrix_rows = []
            continue

        if 'Head plane homography' in line:
            reading = 'head'
            matrix_rows = []
            continue

        if 'Head plane height' in line:
            reading = 'head_height'
            continue

        # skip comment / decoration lines
        if line.startswith('#'):
            continue

        # parse data
        if reading in ('ground', 'head'):
            try:
                row = [float(x) for x in line.split()]
            except ValueError:
                continue
            if len(row) == 3:
                matrix_rows.append(row)
            if len(matrix_rows) == 3:
                key = f'{reading}_homography'
                current_camera[key] = np.array(matrix_rows, dtype=np.float64)
                matrix_rows = []
                reading = None

        elif reading == 'head_height':
            try:
                current_camera['head_plane_height'] = float(line)
            except ValueError:
                pass
            reading = None

    if current_camera:
        cameras.append(current_camera)

    return cameras


def project_to_image(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """Project a ground-plane point to image pixel coordinates via homography.

    The EPFL homography maps from top-view (ground plane) coordinates (x, y)
    to image pixel coordinates (u, v):

        [u*w, v*w, w]^T = H @ [x, y, 1]^T
        u = (H @ p)[0] / (H @ p)[2]
        v = (H @ p)[1] / (H @ p)[2]

    Args:
        H: 3x3 homography matrix (ground-plane → image).
        x: Ground-plane X coordinate.
        y: Ground-plane Y coordinate.

    Returns:
        (u, v): image pixel coordinates (float).
    """
    p = H @ np.array([x, y, 1.0], dtype=np.float64)
    return float(p[0] / p[2]), float(p[1] / p[2])


def project_points_to_image(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Vectorised version of project_to_image for an (N, 2) array of points.

    Args:
        H: 3x3 homography matrix.
        points: (N, 2) array of ground-plane (x, y) coordinates.

    Returns:
        (N, 2) array of image pixel coordinates.
    """
    pts = np.hstack([points, np.ones((len(points), 1), dtype=np.float64)])  # (N, 3)
    projected = (H @ pts.T).T  # (N, 3)
    return projected[:, :2] / projected[:, 2:3]


def back_project_ground(H_g: np.ndarray, u: float, v: float) -> tuple[float, float]:
    """Back-project an image point onto the ground plane (Z=0) via inverse homography.

    Inverse of :func:`project_to_image`: given a foot-point observation (u, v)
    in the image, recover the (X, Y) ground-plane position.

    Args:
        H_g: 3×3 ground-plane homography (ground → image).
        u: image column (pixels).
        v: image row (pixels).

    Returns:
        (X, Y): ground-plane coordinates in the same units as the calibration
        (metres for the EPFL dataset).
    """
    H_inv = np.linalg.inv(H_g)
    p = H_inv @ np.array([u, v, 1.0], dtype=np.float64)
    return float(p[0] / p[2]), float(p[1] / p[2])


def build_projection_matrix(
    cam: dict,
    head_height: float = 1.7,
) -> np.ndarray | None:
    """Reconstruct the 3×4 projection matrix P from EPFL homographies.

    The EPFL calibration provides:
    - H_g (3×3): ground-plane (Z=0) homography.  H_g = α_g · [p1 | p2 | p4]
    - H_h (3×3): head-plane  (Z=h) homography.   H_h = α_h · [p1 | p2 | p3·h + p4]

    Setting α_g = 1, we recover::

        p1 = H_g[:,0],  p2 = H_g[:,1],  p4 = H_g[:,2]
        α_h  = (H_h[:,0:2] · H_g[:,0:2]) / ‖H_h[:,0:2]‖²   (least-squares)
        p3   = (α_h · H_h[:,2] - H_g[:,2]) / head_height

    This relies on knowing the physical head-plane height *h* (``head_height``).
    For the EPFL 4-person lab sequence, 1.7 m is a reasonable default.

    Cameras 2 and 3 in the 4p sequence have a degenerate head plane; this
    function returns ``None`` for them.

    Args:
        cam: camera dict as returned by :func:`parse_epfl_calibration`.
        head_height: physical height of the head plane above the ground (m).

    Returns:
        (3, 4) projection matrix, or ``None`` if H_h is not available.
    """
    H_g: np.ndarray = cam["ground_homography"]
    H_h: np.ndarray | None = cam["head_homography"]

    if H_h is None:
        return None

    # Estimate relative scale α_h via least-squares over columns 0 and 1
    # (those columns correspond to p1 and p2, identical up to scale in both Hs)
    Hh_01 = H_h[:, :2].ravel()
    Hg_01 = H_g[:, :2].ravel()
    alpha_h = float(np.dot(Hh_01, Hg_01) / np.dot(Hh_01, Hh_01))

    # Recover the depth column
    p3 = (alpha_h * H_h[:, 2] - H_g[:, 2]) / head_height

    # Assemble P = [p1 | p2 | p3 | p4]
    P = np.column_stack([H_g[:, 0], H_g[:, 1], p3, H_g[:, 2]])  # (3, 4)

    # Normalise sign so that det(left 3×3) > 0 (camera in front of scene)
    if np.linalg.det(P[:, :3]) < 0:
        P = -P

    return P


def build_all_projection_matrices(
    cameras: list[dict],
    head_height: float = 1.7,
) -> list[np.ndarray | None]:
    """Return a list of projection matrices for all cameras.

    Wraps :func:`build_projection_matrix` for every camera in the calibration.

    Args:
        cameras: list of camera dicts from :func:`parse_epfl_calibration`.
        head_height: physical head-plane height (m).

    Returns:
        List of (3, 4) arrays (or ``None`` for cameras with degenerate head planes).
    """
    return [build_projection_matrix(cam, head_height) for cam in cameras]
