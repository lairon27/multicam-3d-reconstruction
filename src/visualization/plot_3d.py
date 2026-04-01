"""Static matplotlib visualizations of 3D reconstruction results.

Functions
---------
plot_topview_trajectories   bird's-eye (X-Y) trajectory plot
plot_3d_trajectories        3D space-time trajectory plot
plot_reprojection_error_stats  box-plot + histogram of reprojection errors
get_ground_bounds           compute XY extent of a result set
"""

from __future__ import annotations

from collections import defaultdict

import matplotlib
matplotlib.use("Agg")   # non-interactive — safe for scripts / servers
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers 3d projection

from src.reconstruction.pipeline import FrameResult

# ── shared colour palette (hex, consistent with BGR palette in reprojection.py)
PERSON_COLORS_HEX: list[str] = [
    "#e6194b",  # 0 – red
    "#3cb44b",  # 1 – green
    "#4363d8",  # 2 – blue
    "#f58231",  # 3 – orange
    "#42d4f4",  # 4 – cyan
    "#911eb4",  # 5 – purple
    "#f032e6",  # 6 – magenta
    "#bfef45",  # 7 – lime
]


def person_color(person_id: int) -> str:
    """Return the hex colour string for a given person ID."""
    return PERSON_COLORS_HEX[person_id % len(PERSON_COLORS_HEX)]


# ──────────────────────────────────────────────────────────────────────────────

def get_ground_bounds(
    results: list[FrameResult],
    padding: float = 3.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Compute the XY extent of all person positions in *results*.

    Returns:
        ``((xmin, xmax), (ymin, ymax))`` with *padding* added on every side.
    """
    xs, ys = [], []
    for r in results:
        for p in r.persons:
            xs.append(float(p.ground_xy[0]))
            ys.append(float(p.ground_xy[1]))
    if not xs:
        return (0.0, 60.0), (0.0, 60.0)
    return (
        (min(xs) - padding, max(xs) + padding),
        (min(ys) - padding, max(ys) + padding),
    )


# ──────────────────────────────────────────────────────────────────────────────

def plot_topview_trajectories(
    results: list[FrameResult],
    output_path: str,
    figsize: tuple[float, float] = (10, 9),
) -> None:
    """Bird's-eye (X-Y) trajectory plot coloured by person ID.

    - Solid line : trajectory over time.
    - Circle (○) : start position.
    - Star   (★) : end position.
    - Marker size encodes the number of cameras that saw the person.

    Args:
        results: list of :class:`~src.reconstruction.pipeline.FrameResult`.
        output_path: save path (PNG, JPG, …).
        figsize: matplotlib figure size in inches.
    """
    xlim, ylim = get_ground_bounds(results)

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Ground X (m)", fontsize=12)
    ax.set_ylabel("Ground Y (m)", fontsize=12)
    ax.set_title("Top-view person trajectories", fontsize=14)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3, linestyle="--")

    # collect per-person (x, y, n_cams) lists
    traj: dict[int, list[tuple[float, float, int]]] = defaultdict(list)
    for r in results:
        for p in r.persons:
            traj[p.person_id].append((
                float(p.ground_xy[0]),
                float(p.ground_xy[1]),
                p.n_cameras,
            ))

    patches = []
    for pid in sorted(traj):
        data = traj[pid]
        color = person_color(pid)
        xs, ys, cams = zip(*data)

        # trajectory line
        ax.plot(xs, ys, color=color, linewidth=1.4, alpha=0.75, zorder=2)

        # scatter: size ∝ n_cameras
        sizes = [20 * c for c in cams]
        ax.scatter(xs, ys, s=sizes, color=color, alpha=0.4, zorder=3)

        # start / end markers
        ax.scatter(xs[0],  ys[0],  s=120, color=color,
                   marker="o",  zorder=5, edgecolors="white", linewidths=1)
        ax.scatter(xs[-1], ys[-1], s=160, color=color,
                   marker="*",  zorder=5, edgecolors="white", linewidths=0.5)

        patches.append(mpatches.Patch(color=color, label=f"Person {pid}"))

    ax.legend(handles=patches, fontsize=10, loc="best")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Top-view trajectories → {output_path}")


# ──────────────────────────────────────────────────────────────────────────────

def plot_3d_trajectories(
    results: list[FrameResult],
    output_path: str,
    use_time_axis: bool = True,
    elev: float = 25.0,
    azim: float = -60.0,
) -> None:
    """3D matplotlib trajectory plot.

    Args:
        results: reconstruction results.
        output_path: save path.
        use_time_axis: if True the Z-axis encodes frame number → space-time
            view even when ``position_3d[2] ≈ 0`` (ground method).
            If False uses the actual reconstruction Z (DLT / midpoint).
        elev: elevation angle for the 3D view.
        azim: azimuth angle for the 3D view.
    """
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    traj: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
    for r in results:
        for p in r.persons:
            z = float(r.frame_id) if use_time_axis else float(p.position_3d[2])
            traj[p.person_id].append((
                float(p.ground_xy[0]),
                float(p.ground_xy[1]),
                z,
            ))

    patches = []
    for pid in sorted(traj):
        data = traj[pid]
        color = person_color(pid)
        xs, ys, zs = zip(*data)
        ax.plot(xs, ys, zs, color=color, linewidth=1.2, alpha=0.85)
        ax.scatter(xs, ys, zs, color=color, s=6, alpha=0.5)
        patches.append(mpatches.Patch(color=color, label=f"Person {pid}"))

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Frame" if use_time_axis else "Z (m)")
    ax.set_title(
        "Person trajectories — space-time" if use_time_axis else "3D person trajectories"
    )
    ax.view_init(elev=elev, azim=azim)
    ax.legend(handles=patches)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"3D trajectories → {output_path}")


# ──────────────────────────────────────────────────────────────────────────────

def plot_reprojection_error_stats(
    results: list[FrameResult],
    output_path: str,
) -> None:
    """Box-plot + histogram of reprojection errors per camera.

    Only cameras that have a projection matrix (cameras 0 and 1 in the EPFL
    4-person sequence) produce reprojection errors; this function is a no-op
    when no errors are present (e.g. pure ground-plane method).

    Args:
        results: reconstruction results.
        output_path: save path.
    """
    errors_by_cam: dict[int, list[float]] = defaultdict(list)
    for r in results:
        for p in r.persons:
            for cam_id, err in p.reprojection_errors.items():
                errors_by_cam[cam_id].append(float(err))

    if not errors_by_cam:
        print("[INFO] No reprojection errors — skipping error plot "
              "(run with --triangulation dlt or midpoint for errors).")
        return

    cam_ids = sorted(errors_by_cam)
    all_errors = [e for cid in cam_ids for e in errors_by_cam[cid]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # ── box plot ──────────────────────────────────────────────────────────────
    bp = ax1.boxplot(
        [errors_by_cam[c] for c in cam_ids],
        labels=[f"Cam {c}" for c in cam_ids],
        patch_artist=True,
        medianprops=dict(color="white", linewidth=2),
    )
    for patch, cid in zip(bp["boxes"], cam_ids):
        patch.set_facecolor(person_color(cid))
        patch.set_alpha(0.7)

    for i, (cid, vals) in enumerate(zip(cam_ids, [errors_by_cam[c] for c in cam_ids])):
        med = np.median(vals)
        ax1.text(i + 1, med + 0.4, f"{med:.1f} px", ha="center", fontsize=8,
                 color="black", fontweight="bold")

    ax1.set_ylabel("Reprojection error (px)")
    ax1.set_title("Error per camera")
    ax1.grid(True, alpha=0.3, axis="y")
    ax1.set_ylim(bottom=0)

    # ── histogram ─────────────────────────────────────────────────────────────
    ax2.hist(all_errors, bins=50, color="#4363d8", edgecolor="white",
             alpha=0.8, linewidth=0.5)
    mean_e  = np.mean(all_errors)
    med_e   = np.median(all_errors)
    p95_e   = np.percentile(all_errors, 95)
    ax2.axvline(mean_e, color="#e6194b",  linestyle="--", linewidth=1.5,
                label=f"mean   = {mean_e:.2f} px")
    ax2.axvline(med_e,  color="#f58231",  linestyle="--", linewidth=1.5,
                label=f"median = {med_e:.2f} px")
    ax2.axvline(p95_e,  color="#3cb44b",  linestyle=":",  linewidth=1.5,
                label=f"p95    = {p95_e:.2f} px")
    ax2.set_xlabel("Reprojection error (px)")
    ax2.set_ylabel("Count")
    ax2.set_title("Error distribution (all cameras)")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        f"Reprojection errors  ·  N={len(all_errors)} observations  "
        f"·  mean={mean_e:.2f} px  ·  median={med_e:.2f} px",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Reprojection error stats → {output_path}")
