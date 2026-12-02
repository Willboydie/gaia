"""
COMP0241 Task 2: centre of the AO, its movement over time, and its height.

Main entry point for later stages:
    from ao_position.main import measure
    ao = measure(img)                         # 2a: image-only
    ao.centroid, ao.ellipse, ao.mask
    ao = measure(img, calib, diameter=D, floor=plane)   # 2c: + metric 3D
    ao.centre_3d, ao.distance, ao.height

CLI (2b, trajectory of the centre from a static camera):
    python -m ao_position.main video.mp4 --plot traj.png [--every 2]
        [--calib calib.npz --diameter 1.0] [--motion] [--colour-prior p.npz]

Method notes (for the report):
  2a  Centroid = first image moments of the mask (m10/m00, m01/m00).
      Also reported: fitted-ellipse centre, and the projection of the true
      sphere centre (these differ slightly under perspective).
  2b  Run 2a on every frame, plot x(t), y(t) and the 2D path, and quantify the
      swing: std, peak-to-peak, dominant frequency (FFT). With calibration
      and the AO diameter, pixel motion is converted to metres.
  2c  Sphere silhouette -> 3D centre. Every silhouette ray r_i makes the same
      angle alpha with the direction a to the sphere centre (a cone), so
      r_i . a = cos(alpha). Solving r_i . v = 1 (least squares, v = a/cos)
      gives a and alpha; with known radius R, distance d = R / sin(alpha) and
      C = d a. Height of the AO's lowest point above the floor:
          h = n . C + h0 - R        (floor plane: n . X + h0 = 0)
      The lowest pixel of the silhouette is NOT the lowest point of the
      sphere under perspective, which is why the 3D centre is used instead.
      Floor plane from a chessboard lying on the floor (solvePnP), or from a
      known camera height and pitch. Validate against tape / LiDAR / D455.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from image_segmentation.main import segment  # noqa: E402
from image_segmentation.motion import motion_prior, sample_frames  # noqa: E402


# ================================================================= data types
@dataclass
class Calib:
    K: np.ndarray                       # 3x3 intrinsics
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))  # distortion

    @staticmethod
    def load(path: str) -> "Calib":
        """npz with keys K (or mtx / camera_matrix) and dist (optional)."""
        d = np.load(path)
        K = next(d[k] for k in ("K", "mtx", "camera_matrix") if k in d)
        dist = next((d[k] for k in ("dist", "D", "dist_coeffs") if k in d),
                    np.zeros(5))
        return Calib(np.asarray(K, float), np.asarray(dist, float).ravel())


@dataclass
class Floor:
    """Floor plane in camera coords: height(X) = n . X + h0 (metres, up +)."""
    n: np.ndarray
    h0: float

    def height(self, X: np.ndarray) -> float:
        return float(self.n @ X + self.h0)


@dataclass
class AO:
    mask: np.ndarray                    # HxW uint8, 255 = AO
    centroid: tuple | None              # (x, y) px, image moments  [2a]
    ellipse: tuple | None               # ((cx,cy),(w,h),angle) px
    area_px: int = 0
    # metric, only with calib + diameter
    centre_3d: np.ndarray | None = None  # (X,Y,Z) m, camera frame
    centre_px: tuple | None = None       # projection of the 3D centre
    distance: float | None = None        # camera -> centre, m
    radius_px: float | None = None
    # only with a floor plane as well
    height: float | None = None          # floor -> AO lowest point, m  [2c]
    height_centre: float | None = None   # floor -> AO centre, m

    @property
    def found(self) -> bool:
        return self.centroid is not None


# ================================================================= 2a centroid
def centroid(mask: np.ndarray) -> tuple | None:
    """Centroid (x, y) of a binary mask from image moments."""
    m = cv2.moments((mask > 0).astype(np.uint8), binaryImage=True)
    if m["m00"] == 0:
        return None
    return (m["m10"] / m["m00"], m["m01"] / m["m00"])


# ================================================================= 2c geometry
def _silhouette_points(mask: np.ndarray, img: np.ndarray | None,
                       margin: int = 3) -> np.ndarray:
    """Mask outline points, excluding those on the frame edge or black
    padding (there the outline is the image boundary, not the AO's)."""
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.empty((0, 2))
    p = max(cnts, key=cv2.contourArea)[:, 0, :]
    H, W = mask.shape
    ok = ((p[:, 0] >= margin) & (p[:, 0] < W - margin) &
          (p[:, 1] >= margin) & (p[:, 1] < H - margin))
    if img is not None:
        g = img if img.ndim == 2 else img.max(axis=2)
        pad = cv2.dilate((g <= 4).astype(np.uint8), np.ones((2 * margin + 1,) * 2, np.uint8))
        ok &= pad[p[:, 1], p[:, 0]] == 0
    return p[ok].astype(np.float64)


def _rays(px: np.ndarray, calib: Calib) -> np.ndarray:
    """Pixels -> unit viewing rays in the camera frame (undistorted)."""
    n = cv2.undistortPoints(px.reshape(-1, 1, 2), calib.K, calib.dist).reshape(-1, 2)
    r = np.column_stack([n, np.ones(len(n))])
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def sphere_from_silhouette(px: np.ndarray, calib: Calib, radius: float):
    """3D centre of a sphere of known radius from silhouette pixels.

    Returns (C, alpha) or None. Robust to a partial outline (AO cut off)."""
    if len(px) < 10:
        return None
    r = _rays(px, calib)
    keep = np.ones(len(r), bool)
    for _ in range(3):  # least squares + outlier rejection
        v, *_ = np.linalg.lstsq(r[keep], np.ones(keep.sum()), rcond=None)
        res = np.abs(r @ v - 1)
        mad = np.median(res[keep]) + 1e-12
        keep = res < max(4 * mad, 1e-4)
    cos_a = 1.0 / np.linalg.norm(v)
    if not 0 < cos_a < 1:
        return None
    a = v * cos_a
    alpha = np.arccos(cos_a)
    return a * radius / np.sin(alpha), alpha


def floor_from_chessboard(img: np.ndarray, calib: Calib, pattern=(9, 6),
                          square: float = 0.025) -> Floor | None:
    """Floor plane from a chessboard lying flat on the floor.
    pattern = inner corners (cols, rows); square = edge length in metres."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCorners(g, pattern)
    if not ok:
        return None
    # Refinement window must stay well below the corner spacing: a board on
    # the floor is strongly foreshortened, and a too-large window drags each
    # corner towards its neighbours.
    grid = corners.reshape(pattern[1], pattern[0], 2)
    spacing = min(np.linalg.norm(np.diff(grid, axis=0), axis=-1).min(),
                  np.linalg.norm(np.diff(grid, axis=1), axis=-1).min())
    win = int(np.clip(0.4 * spacing, 2, 11))
    corners = cv2.cornerSubPix(g, corners, (win, win), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
    obj = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    obj[:, :2] = np.mgrid[:pattern[0], :pattern[1]].T.reshape(-1, 2) * square
    ok, rvec, tvec = cv2.solvePnP(obj, corners, calib.K, calib.dist)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    n, t = R[:, 2], tvec.ravel()
    if n @ (-t) < 0:          # normal must point towards the camera side (up)
        n = -n
    return Floor(n, float(-n @ t))


def floor_from_pose(cam_height: float, pitch_deg: float) -> Floor:
    """Floor plane from camera height above the floor (m) and pitch (deg,
    + = tilted up; 0 = level, 90 = looking straight up). Assumes no roll."""
    th = np.deg2rad(pitch_deg)
    up = np.array([0.0, -np.cos(th), np.sin(th)])  # camera: x right, y down, z fwd
    return Floor(up, float(cam_height))


# ================================================================= main entry
def measure(img: np.ndarray, calib: Calib | None = None,
            diameter: float | None = None, floor: Floor | None = None,
            mask: np.ndarray | None = None, prior: np.ndarray | None = None) -> AO:
    """Everything later stages need about the AO in one frame.

    img: BGR frame (raw; pass `calib` with distortion, don't pre-undistort
         unless you then pass a Calib with zero distortion).
    calib + diameter (m): adds 3D centre / distance.   + floor: adds height.
    mask: reuse a precomputed mask instead of calling segment().
    prior: AO-location prior for segment() (e.g. a motion prior, video).
    """
    if mask is None:
        mask, ell = segment(img, return_ellipse=True, prior=prior)
    else:
        ell = None
    c = centroid(mask)
    ao = AO(mask=mask, centroid=c, ellipse=ell, area_px=int((mask > 0).sum()))
    if c is None or calib is None or diameter is None:
        return ao

    sph = sphere_from_silhouette(_silhouette_points(mask, img), calib, diameter / 2)
    if sph is None:
        return ao
    C, alpha = sph
    ao.centre_3d, ao.distance = C, float(np.linalg.norm(C))
    p, _ = cv2.projectPoints(C.reshape(1, 3), np.zeros(3), np.zeros(3), calib.K, calib.dist)
    ao.centre_px = tuple(p.ravel())
    ao.radius_px = float(calib.K[0, 0] * np.tan(alpha))
    if floor is not None:
        ao.height_centre = floor.height(C)
        ao.height = ao.height_centre - diameter / 2
    return ao


# ================================================================= 2b tracking
def track(video: str, every: int = 1, max_frames: int | None = None,
          calib: Calib | None = None, diameter: float | None = None,
          verbose: bool = True, motion: bool = False) -> dict:
    """Centroid of the AO in every `every`-th frame of a video.

    motion: build a motion prior from frames spread over the video first
        (static camera; helps when the AO's colour does not stand out).
    Returns dict of arrays: t (s), x, y (px, NaN if not found), and X, Y, Z
    (m, camera frame) if calib + diameter given."""
    prior = motion_prior(sample_frames(video)) if motion else None
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise IOError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    out = {k: [] for k in ("t", "x", "y", "X", "Y", "Z")}
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and len(out["t"]) >= max_frames):
            break
        if i % every == 0:
            ao = measure(frame, calib, diameter, prior=prior)
            x, y = ao.centroid if ao.found else (np.nan, np.nan)
            X, Y, Z = ao.centre_3d if ao.centre_3d is not None else (np.nan,) * 3
            for k, v in zip(out, (i / fps, x, y, X, Y, Z)):
                out[k].append(v)
            if verbose and len(out["t"]) % 25 == 0:
                print(f"frame {i}/{n_total or '?'}", flush=True)
        i += 1
    cap.release()
    res = {k: np.asarray(v, float) for k, v in out.items()}
    res["fps"] = fps / every
    return res


def _interp_nan(v: np.ndarray) -> np.ndarray:
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return v
    idx = np.arange(len(v))
    return np.interp(idx, idx[ok], v[ok])


def _dominant_period(d: np.ndarray, fps: float) -> float | None:
    """Period of the strongest oscillation: zero-padded FFT + parabolic peak
    interpolation (raw FFT resolution is only 1/duration)."""
    nfft = 8 * int(2 ** np.ceil(np.log2(len(d))))
    P = np.abs(np.fft.rfft(d * np.hanning(len(d)), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / fps)
    lo = max(1, int(1.5 * nfft / len(d)))  # ignore < 1.5 cycles per recording
    j = lo + int(np.argmax(P[lo:]))
    if 0 < j < len(P) - 1:
        a, b, c = np.log(P[j - 1:j + 2] + 1e-30)
        j = j + 0.5 * (a - c) / (a - 2 * b + c)
    fj = j * f[1]
    return float(1 / fj) if fj > 0 else None


def swing_stats(traj: dict) -> dict:
    """Quantify movement of the centre: std, peak-to-peak, dominant period."""
    stats = {"n_frames": len(traj["t"]),
             "n_missing": int(np.isnan(traj["x"]).sum())}
    keys = ["x", "y"] + (["X", "Y", "Z"] if np.isfinite(traj["X"]).any() else [])
    for k in keys:
        v = _interp_nan(traj[k])
        if not np.isfinite(v).any():
            continue
        d = v - np.nanmean(v)
        stats[f"{k}_std"] = float(np.std(d))
        stats[f"{k}_p2p"] = float(np.ptp(d))
        if len(d) >= 16:
            stats[f"{k}_period_s"] = _dominant_period(d, traj["fps"])
    return stats


def plot_trajectory(traj: dict, out: str | None = None, title: str = ""):
    import matplotlib
    if out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, x, y = traj["t"], traj["x"], traj["y"]
    metric = np.isfinite(traj["X"]).any()
    ncol = 3 if metric else 2
    fig, ax = plt.subplots(1, ncol, figsize=(5 * ncol, 4.2))

    ax[0].plot(t, x - np.nanmean(x), label="x")
    ax[0].plot(t, y - np.nanmean(y), label="y")
    ax[0].set(xlabel="time (s)", ylabel="offset from mean (px)",
              title="Centroid vs time")
    ax[0].legend(); ax[0].grid(alpha=0.3)

    sc = ax[1].scatter(x, y, c=t, s=6, cmap="viridis")
    ax[1].plot(x, y, lw=0.5, c="grey", alpha=0.5)
    ax[1].set(xlabel="x (px)", ylabel="y (px)", title="Centroid path (image)")
    ax[1].invert_yaxis(); ax[1].set_aspect("equal", adjustable="datalim")
    fig.colorbar(sc, ax=ax[1], label="time (s)")

    if metric:
        for k in "XYZ":
            v = traj[k]
            ax[2].plot(t, 1000 * (v - np.nanmean(v)), label=k)
        ax[2].set(xlabel="time (s)", ylabel="offset from mean (mm)",
                  title="3D centre vs time (camera frame)")
        ax[2].legend(); ax[2].grid(alpha=0.3)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=150)
        plt.close(fig)
    else:
        plt.show()


# ================================================================= CLI
if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Task 2: AO centre trajectory / height")
    ap.add_argument("input", help="video (2b) or image (2a/2c)")
    ap.add_argument("--every", type=int, default=1, help="process every n-th frame")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--calib", help="npz with K and dist")
    ap.add_argument("--diameter", type=float, help="AO diameter in metres")
    ap.add_argument("--floor-img", help="image of a chessboard on the floor")
    ap.add_argument("--pattern", type=int, nargs=2, default=(9, 6))
    ap.add_argument("--square", type=float, default=0.025, help="square size (m)")
    ap.add_argument("--cam-height", type=float, help="camera height above floor (m)")
    ap.add_argument("--pitch", type=float, default=0.0, help="camera pitch (deg, + up)")
    ap.add_argument("--plot", default="", help="save plot here (else show)")
    ap.add_argument("--save", default="", help="save trajectory to .npz")
    ap.add_argument("--motion", action="store_true", help="use a motion prior (video)")
    ap.add_argument("--colour-prior", help="learned colour prior .npz (train_prior.py)")
    a = ap.parse_args()

    calib = Calib.load(a.calib) if a.calib else None
    if a.colour_prior:
        from image_segmentation.main import set_colour_prior
        set_colour_prior(a.colour_prior)
    is_video = Path(a.input).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    if is_video:
        traj = track(a.input, a.every, a.max_frames, calib, a.diameter, motion=a.motion)
        print(json.dumps(swing_stats(traj), indent=2))
        if a.save:
            np.savez(a.save, **traj)
        plot_trajectory(traj, a.plot or None, Path(a.input).name)
    else:
        img = cv2.imread(a.input)
        floor = None
        if calib is not None and a.floor_img:
            floor = floor_from_chessboard(cv2.imread(a.floor_img), calib,
                                          tuple(a.pattern), a.square)
            print("floor:", "found" if floor else "chessboard NOT found")
        elif a.cam_height is not None:
            floor = floor_from_pose(a.cam_height, a.pitch)
        ao = measure(img, calib, a.diameter, floor)
        print(f"centroid (px):       {ao.centroid}")
        print(f"ellipse centre (px): {ao.ellipse[0] if ao.ellipse else None}")
        if ao.centre_3d is not None:
            print(f"3D centre proj (px): {ao.centre_px}")
            print(f"3D centre (m):       {np.round(ao.centre_3d, 3)}")
            print(f"distance (m):        {ao.distance:.3f}")
        if ao.height is not None:
            print(f"height of centre (m): {ao.height_centre:.3f}")
            print(f"height of bottom (m): {ao.height:.3f}")
