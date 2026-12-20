#!/usr/bin/env python3
"""Per-frame angular velocity from a 2 s lookback.

A pool of 300 corners is born on the inner disc. Each frame flows every live
point in one Lucas-Kanade step from where it was 2 s earlier (from frame 0
during the first 2 s). Points that already have that history go into one
plain, unweighted Kabsch fit: no RANSAC, no prediction, no window scaling.
A point that left the inner disc or failed the forward-backward check is
dropped, and that slot is filled with a new corner.

The reported rate is the projection: the Kabsch rotation vector projected on
the spin axis, theta = a . v. The spin axis a is the mean of the Kabsch
rotation vectors so far, so it needs no look-ahead: of every one since the
start (default), or of those in the last --axis-window seconds. The Kabsch angle
|v| is saved too (omega_kabsch_deg_s); it also counts rotation about other
axes, which follows the globe's own movement and adds about 13 degrees a turn.

The sphere centre and radius come from --centre:

    cone      cone fit to rays through the AOTracker ellipse (_globe_fast):
              the projection of the sphere's 3D centre, radius f tan alpha.
              Corrects the perspective offset of the 2D centres (default)
    tracker   AOTracker ellipse centre, mean semi-axis
    moments   centroid_trajectory_height.moments_centroid of the tracker mask, radius of the
              circle with the mask's area (as pipeline.py does for Task 2)
    ellipse   centroid_trajectory_height.fit_ellipse of the tracker mask, mean semi-axis

The camera model is chosen with --camera (add it to the command below).
The calibration was captured at 640x480 and the video is 1280x800, so K is
mapped to the video's pixels. Distortion is on normalised coordinates and
does not change.

    calibrated     right camera; 640x480 is a 4:3 centre crop of the 1280x800 sensor scaled
                   by 0.6: K scaled by 5/3, principal point shifted by the
                   crop (default; the only mapping with square pixels and no
                   padding)
    calibrated-left  left camera of the same pair, same crop mapping
    calibrated-x2  640x480 is the 640x400 binned mode with 40 px bars top and
                   bottom: K scaled by 2
    assumed        focal 800 px, principal point at the image centre

The run stops after one full turn, and is scored against it. --period is that
turn in seconds, from rotation.period_check (default: full_rotation.mp4).

Frames stay in order: the disc tracker and the point ages depend on the
previous frame. OpenCV and BLAS use every core, and the next frames are
decoded on a side thread while the current one is measured.

From final-project/:

    C:\\Users\\Admin\\miniconda3\\python.exe -m rotation.lookback
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from queue import Queue

_CORES = os.cpu_count() or 1
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, str(_CORES))

import cv2
import numpy as np

cv2.setUseOptimized(True)
cv2.setNumThreads(_CORES)

from rotation.time_budget import FOCAL, VIDEO, AOTracker, Calib, _globe, sphere_from_silhouette  # noqa: E402
from centroid_trajectory_height.main import fit_ellipse, moments_centroid  # noqa: E402
from rotation.compare_trackers import (  # noqa: E402
    FB_THR,
    INNER,
    LK,
    Globe,
    kabsch,
    lift,
    project,
    rays,
    rot_angle,
)

N_POINTS = 300
GAP_S = 2.0
MIN_DIST = 10
QUALITY = 0.005
BLOCK = 7
PERIOD_S = 464.7664949324523
OUT = __import__("pathlib").Path(__file__).resolve().parent / "out" / "lookback"
PREFETCH = 32
# Right camera, calibration RMS 0.239 px, in the pixels of 640x480 photos.
K_CAL = np.array([[529.5689719, 0.0, 378.87953885],
                  [0.0, 530.11494434, 228.94430362],
                  [0.0, 0.0, 1.0]])
D_CAL = np.array([0.01343499, -0.03646539, 0.00174531, 0.00294715, 0.0])
# Left camera of the same stereo pair, calibration RMS 0.118 px, same 640x480 photos.
K_LEFT = np.array([[543.25929842, 0.0, 335.88958778],
                   [0.0, 544.52871332, 235.22355898],
                   [0.0, 0.0, 1.0]])
D_LEFT = np.array([0.02863599, -0.04025886, 0.00029009, 0.001505, 0.0])
CAL_SIZE = (640, 480)
CAMERAS = ("calibrated", "calibrated-left", "calibrated-x2", "assumed")
CENTRES = ("cone", "tracker", "moments", "ellipse")


def _map_k(scale_x: float, scale_y: float, shift_x: float, shift_y: float,
           K_cal: np.ndarray = K_CAL) -> np.ndarray:
    """K for video pixels u = scale * u_cal + shift."""
    fx, fy, cx, cy = K_cal[0, 0], K_cal[1, 1], K_cal[0, 2], K_cal[1, 2]
    return np.array([[fx * scale_x, 0, cx * scale_x + shift_x],
                     [0, fy * scale_y, cy * scale_y + shift_y],
                     [0, 0, 1.0]])


SENSOR = (1280, 800)


def _camera(name: str, width: int, height: int) -> Calib:
    """Camera for a video of width x height.

    A frame wider than the sensor's 16:10 (e.g. a 1920x1080 edit) is taken to be
    the 1280x800 frame scaled to the full height, with black bars at the sides.
    """
    sw, sh = SENSOR
    if name != "assumed" and (width, height) != SENSOR and width * sh > height * sw:
        k = height / sh
        inner = _camera(name, sw, sh)
        K = inner.K.copy()
        K[:2] *= k
        K[0, 2] += (width - sw * k) / 2
        return Calib(K, np.asarray(inner.dist).copy())
    cw, ch = CAL_SIZE
    if name == "calibrated":
        # 4:3 centre crop of the sensor, scaled to 640x480
        scale = height / ch
        return Calib(_map_k(scale, scale, (width - cw * scale) / 2, 0.0), D_CAL.copy())
    if name == "calibrated-left":
        # left camera, same 4:3 centre crop
        scale = height / ch
        return Calib(_map_k(scale, scale, (width - cw * scale) / 2, 0.0, K_LEFT), D_LEFT.copy())
    if name == "calibrated-x2":
        # 640x400 binned, 40 px bars above and below to make 480 rows
        scale = width / cw
        bar = (ch - height / scale) / 2
        return Calib(_map_k(scale, scale, 0.0, -bar * scale), D_CAL.copy())
    if name == "assumed":
        return Calib(np.array([[FOCAL, 0, width / 2], [0, FOCAL, height / 2], [0, 0, 1.0]]))
    raise ValueError(f"camera must be one of {CAMERAS}")


def _flow(src: np.ndarray, dst: np.ndarray, pts: np.ndarray):
    """One pyramidal step from src to dst, with a forward-backward check."""
    if len(pts) == 0:
        return np.empty((0, 2), np.float32), np.empty(0, bool)
    p = np.ascontiguousarray(pts, np.float32).reshape(-1, 1, 2)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(src, dst, p, None, **LK)
    pb, stb, _ = cv2.calcOpticalFlowPyrLK(dst, src, p1, None, **LK)
    fb = np.linalg.norm((pb - p).reshape(-1, 2), axis=1)
    ok = (st.ravel() == 1) & (stb.ravel() == 1) & (fb < FB_THR)
    return p1.reshape(-1, 2), ok


def _birth_mask(globe, exclude: np.ndarray) -> np.ndarray | None:
    """Inner disc, with kept points blocked out."""
    if globe.inner is None:
        return None
    mask = globe.inner.copy()
    for x, y in exclude:
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        cv2.circle(mask, (int(round(float(x))), int(round(float(y)))), MIN_DIST, 0, -1)
    return mask


def _corners(grey: np.ndarray, globe, n: int, exclude: np.ndarray) -> np.ndarray:
    if globe is None or n <= 0:
        return np.empty((0, 2), np.float32)
    mask = _birth_mask(globe, exclude)
    if mask is None:
        return np.empty((0, 2), np.float32)
    found = cv2.goodFeaturesToTrack(grey, int(n), QUALITY, MIN_DIST, mask=mask, blockSize=BLOCK)
    if found is None:
        return np.empty((0, 2), np.float32)
    return found.reshape(-1, 2).astype(np.float32)


def _centre_ellipse(method: str, ell, mask):
    """Ellipse ((cx, cy), (w, h), angle) whose centre and mean radius set the sphere."""
    if ell is None or method == "tracker":
        return ell
    if method == "moments":
        x, y = moments_centroid(mask)
        r = float(np.sqrt(cv2.countNonZero(mask) / np.pi))
        return (x, y), (2 * r, 2 * r), 0.0
    if method == "ellipse":
        return fit_ellipse(mask)
    raise ValueError(f"centre must be one of {CENTRES}")


def _globe_from_tracker(ell, mask, calib):
    """Sphere for the lift, using the tracker ellipse centre and its mean radius.

    The centre is the one AOTracker returns, the same point tracker_test draws.
    The ray through that pixel and the radius fix the sphere. No second fit.
    """
    if ell is None:
        return None
    (cx, cy), (w, h), _ang = ell
    radius = 0.25 * (float(w) + float(h))
    if not np.isfinite(radius) or radius < 2:
        return None
    c = np.array([float(cx), float(cy)], np.float64)
    direction = rays(c.reshape(1, 2), calib)[0]
    alpha = np.arctan(radius / float(calib.K[0, 0]))
    sine = float(np.sin(alpha))
    if sine < 1e-6:
        return None
    gmask = mask if getattr(mask, "dtype", None) == np.uint8 else (mask > 0).astype(np.uint8) * 255
    inner = np.zeros(gmask.shape[:2], np.uint8)
    cv2.circle(inner, (int(round(c[0])), int(round(c[1]))),
               max(1, int(INNER * radius)), 255, -1)
    return Globe(gmask, direction / sine, c, radius, cv2.bitwise_and(inner, gmask))


def _globe_fast(ell, mask, image, calib):
    """Sphere from the tracked ellipse. The full silhouette walk is the fallback."""
    if ell is None:
        globe, _ms = _globe(mask, image, calib)
        return globe
    (cx, cy), (w, h), ang = ell
    theta = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    a, b = float(w) / 2.0, float(h) / 2.0
    rad = np.deg2rad(float(ang))
    ca, sa = np.cos(rad), np.sin(rad)
    ct, st = np.cos(theta), np.sin(theta)
    px = np.column_stack([cx + a * ct * ca - b * st * sa, cy + a * ct * sa + b * st * ca])
    sph = sphere_from_silhouette(px, calib, 1.0)
    if sph is None:
        globe, _ms = _globe(mask, image, calib)
        return globe
    centre, alpha = sph
    c = project(np.asarray(centre, np.float64).reshape(1, 3), calib)[0]
    radius = float(calib.K[0, 0] * np.tan(float(alpha)))
    gmask = mask if getattr(mask, "dtype", None) == np.uint8 else (mask > 0).astype(np.uint8) * 255
    inner = np.zeros(gmask.shape[:2], np.uint8)
    if np.isfinite(radius) and radius >= 2:
        cv2.circle(inner, (int(round(float(c[0]))), int(round(float(c[1])))),
                   max(1, int(INNER * radius)), 255, -1)
    return Globe(gmask, np.asarray(centre, np.float64), np.asarray(c, np.float64),
                 radius, cv2.bitwise_and(inner, gmask))


def _inside(xy: np.ndarray, globe) -> np.ndarray:
    centre = np.asarray(globe.centre_px, np.float64)
    limit = (INNER * float(globe.radius_px)) ** 2
    d = xy.astype(np.float64) - centre
    return d[:, 0] ** 2 + d[:, 1] ** 2 <= limit


def _decompose(R: np.ndarray):
    """Axis and unsigned angle of a rotation."""
    cos_a = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    angle = float(np.arccos(cos_a))
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], np.float64)
    scale = 2.0 * np.sin(angle)
    if abs(scale) < 1e-8:
        return np.array([0.0, 0.0, 1.0]), angle
    axis = axis / scale
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        return np.array([0.0, 0.0, 1.0]), angle
    return axis / norm, angle


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], np.float64)
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


def _advance(R: np.ndarray, omega_rad_s: float, dt: float) -> np.ndarray:
    """Last rotation, turned further by ω Δt about the same axis."""
    axis, angle = _decompose(R)
    return _rodrigues(axis, angle + omega_rad_s * dt)


def _flow_from(xy, hist, ok_all, sel, src, dst, ref_slot, now_slot):
    """Flow `sel` from hist[:, ref_slot] on `src` onto `dst`. Write successes."""
    if len(sel) == 0 or src is None:
        return
    p1, ok = _flow(src, dst, hist[sel, ref_slot])
    hit = sel[ok]
    xy[hit] = p1[ok]
    hist[hit, now_slot] = p1[ok]
    ok_all[hit] = True


def _save(path, arrays: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.stem + ".writing.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _save_agree_plot(frames, pct, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 4.2), constrained_layout=True)
    ax.plot(frames, pct, color="C0", lw=0.6)
    ax.set(xlabel="frame number", ylabel="agreer pairs (%)", ylim=(0, 100))
    ax.set_title("pairs that agree with last rotation advanced by ω Δt")
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _save_plot(t, omega, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 4.2), constrained_layout=True)
    ax.plot(t, omega, color="C0", lw=0.6)
    ax.set(xlabel="seconds from the first frame", ylabel="angular velocity (deg/s)")
    ax.set_title("2 s lookback")
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _decode(cap, queue: Queue, limit: int | None):
    n = 0
    while limit is None or n < limit:
        ok, frame = cap.read()
        if not ok:
            break
        queue.put(frame)
        n += 1
    queue.put(None)
    cap.release()


def run(limit: int | None = None, camera: str = "calibrated", centre: str = "cone",
        video=VIDEO, axis_window_s: float | None = None, period_s: float = PERIOD_S,
        tag: str = "") -> int:
    video = __import__("pathlib").Path(video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"cannot open {video}", flush=True)
        return 1
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Frame 0 through the similarity return: one full rotation, not the rest of the clip.
    n_turn = int(round(period_s * fps)) + 1
    n_cap = min(n_video, n_turn if limit is None else limit)
    gap = max(1, int(round(GAP_S * fps)))
    nslots = gap + 1
    calib = _camera(camera, width, height)
    print(f"{video.name}  first rotation, {n_cap} frames at {fps:.3f} fps  "
          f"gap {gap} frames  cores {_CORES}  camera {camera}  "
          f"f ({calib.K[0, 0]:.1f}, {calib.K[1, 1]:.1f})  "
          f"c ({calib.K[0, 2]:.1f}, {calib.K[1, 2]:.1f})  dist {np.round(calib.dist, 4).tolist()}  "
          f"centre {centre}",
          flush=True)

    frames = Queue(maxsize=PREFETCH)
    threading.Thread(target=_decode, args=(cap, frames, n_cap), daemon=True).start()

    xy = np.full((N_POINTS, 2), np.nan, np.float32)
    hist = np.full((N_POINTS, nslots, 2), np.nan, np.float32)
    birth = np.full(N_POINTS, -1, np.int32)
    used = np.zeros(N_POINTS, bool)
    ring_grey: list = [None] * nslots
    ring_globe: list = [None] * nslots

    frame = np.empty(n_cap, np.int32)
    t_s = np.full(n_cap, np.nan)
    ref_frame = np.full(n_cap, -1, np.int32)
    dt_s = np.full(n_cap, np.nan)
    angle = np.full(n_cap, np.nan)
    omega = np.full(n_cap, np.nan)
    angle_k = np.full(n_cap, np.nan)
    omega_k = np.full(n_cap, np.nan)
    rotvec = np.full((n_cap, 3), np.nan)
    spin = np.full((n_cap, 3), np.nan)
    rv_sum = np.zeros(3)
    rv_win = np.zeros(3)
    alive = np.zeros(n_cap, np.int32)
    total = np.zeros(n_cap, np.int32)
    inlier = np.full(n_cap, np.nan)
    n_replaced = np.zeros(n_cap, np.int32)
    cx = np.full(n_cap, np.nan)
    cy = np.full(n_cap, np.nan)
    radius = np.full(n_cap, np.nan)
    pair0 = np.full((n_cap, N_POINTS, 3), np.nan, np.float32)
    pair1 = np.full((n_cap, N_POINTS, 3), np.nan, np.float32)

    tracker = AOTracker()
    stem = f"{video.stem}{'_' + tag if tag else ''}_w2s_{camera}" + ("" if centre == "tracker" else f"_{centre}")
    win = None
    if axis_window_s is not None:
        win = max(1, int(round(axis_window_s * fps)))
        stem += f"_axis{axis_window_s:g}s"
    out_npz = OUT / f"{stem}.npz"
    out_json = OUT / f"{stem}.json"
    out_plot = OUT / f"{stem}.png"
    t_run = time.perf_counter()
    done = 0
    timing = {k: 0.0 for k in ("segment", "disc", "klt", "kabsch", "replace")}
    timing_n = 0
    timing_report = None
    accuracy_report = None

    save_pairs = False

    def checkpoint():
        sl = slice(0, done)
        arrays = dict(
            frame=frame[sl], t_s=t_s[sl], ref_frame=ref_frame[sl], dt_s=dt_s[sl],
            angle_deg=angle[sl], omega_deg_s=omega[sl],
            angle_kabsch_deg=angle_k[sl], omega_kabsch_deg_s=omega_k[sl],
            rotvec=rotvec[sl], spin_axis=spin[sl], alive=alive[sl], total=total[sl],
            inlier_ratio=inlier[sl], n_replaced=n_replaced[sl], cx=cx[sl], cy=cy[sl],
            radius=radius[sl],
        )
        if save_pairs:
            arrays["pair0"] = pair0[sl]
            arrays["pair1"] = pair1[sl]
        _save(out_npz, arrays)
        meta = {
            "video": video.name,
            "fps": fps,
            "camera": camera,
            "K": calib.K.tolist(),
            "dist": np.asarray(calib.dist).ravel().tolist(),
            "focal_px": float(calib.K[0, 0]),
            "fit": "Kabsch rotation vector projected on the running mean Kabsch axis "
                   "(omega_deg_s); "
                   "plain unweighted Kabsch angle in omega_kabsch_deg_s",
            "centre_method": centre,
            "axis_window_s": axis_window_s,
            "gap_s": GAP_S,
            "gap_frames": gap,
            "n_points": N_POINTS,
            "inner": INNER,
            "similarity_period_s": period_s,
            "cores": _CORES,
            "frames_done": done,
            "frames_expected": n_cap,
            "elapsed_s": time.perf_counter() - t_run,
            "timing_ms": timing_report,
            "accuracy": accuracy_report,
        }
        out_json.write_text(json.dumps(meta, indent=1), encoding="utf-8")

    while done < n_cap:
        image = frames.get()
        if image is None:
            break
        t = done
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        t0 = time.perf_counter()
        mask, ell = tracker.update(image)
        t1 = time.perf_counter()
        if centre == "cone":
            globe = _globe_fast(ell, mask, image, calib) if mask is not None else None
        else:
            globe = _globe_from_tracker(_centre_ellipse(centre, ell, mask), mask, calib)
        t2 = time.perf_counter()
        now = t % nslots
        if win is not None and t - win >= 0 and np.all(np.isfinite(rotvec[t - win])):
            rv_win -= rotvec[t - win]           # trailing window: frames t-win+1 .. t
        frame[t] = t
        t_s[t] = t / fps
        total[t] = int(used.sum())

        if globe is not None:
            cx[t] = float(globe.centre_px[0])
            cy[t] = float(globe.centre_px[1])
            radius[t] = float(globe.radius_px)

        t_klt = time.perf_counter()
        t_kabsch = t_klt
        t_replace = t_klt
        if t == 0 and globe is not None:
            found = _corners(grey, globe, N_POINTS, np.empty((0, 2)))
            take = min(len(found), N_POINTS)
            used[:take] = True
            birth[:take] = 0
            xy[:take] = found[:take]
            hist[:take, 0] = found[:take]
            total[t] = take
            t_replace = time.perf_counter()
        elif t > 0 and globe is not None:
            if t < gap:
                eligible = used & (birth == 0)
                ref = 0
            else:
                eligible = used & (birth <= (t - gap))
                ref = t - gap
            young = used & ~eligible
            ok_all = np.zeros(N_POINTS, bool)
            ref_slot = ref % nslots
            _flow_from(xy, hist, ok_all, np.flatnonzero(eligible),
                       ring_grey[ref_slot], grey, ref_slot, now)
            # Points younger than the lookback share the previous frame, so
            # they are one flow rather than one pyramid build each. The fit
            # itself still steps from the frame 2 s earlier.
            if young.any():
                prev = (t - 1) % nslots
                _flow_from(xy, hist, ok_all, np.flatnonzero(young),
                           ring_grey[prev], grey, prev, now)
            t_kabsch = time.perf_counter()

            finite = ok_all & np.all(np.isfinite(xy), axis=1)
            inside = np.zeros(N_POINTS, bool)
            inside[finite] = _inside(xy[finite], globe)
            in_fit = eligible & finite & inside
            ref_globe = ring_globe[ref_slot]
            n_fit = int(in_fit.sum())
            alive[t] = n_fit
            if ref_globe is not None and n_fit >= 3:
                sel = np.flatnonzero(in_fit)
                p0 = hist[sel, ref_slot].astype(np.float64)
                p1 = xy[sel].astype(np.float64)
                n0 = lift(p0, ref_globe, calib)
                n1 = lift(p1, globe, calib)
                good = np.all(np.isfinite(n0), axis=1) & np.all(np.isfinite(n1), axis=1)
                pair0[t, sel] = n0
                pair1[t, sel] = n1
                dt = (t - ref) / fps
                ref_frame[t] = ref
                dt_s[t] = dt
                if int(good.sum()) >= 3 and dt > 0 and ref_globe.radius_px > 1:
                    fitted = kabsch(n0[good], n1[good])
                    k_axis, k_angle = _decompose(fitted)
                    angle_k[t] = np.degrees(k_angle)
                    omega_k[t] = angle_k[t] / dt
                    rotvec[t] = k_axis * k_angle
                    rv_sum += rotvec[t]
                    rv_win += rotvec[t]
                    a = (rv_sum if win is None else rv_win)
                    a = a / np.linalg.norm(a)
                    spin[t] = a
                    angle[t] = np.degrees(float(rotvec[t] @ a))
                    omega[t] = angle[t] / dt
            t_replace = time.perf_counter()

            failed = used & ~finite
            left = used & finite & ~inside
            retire = (failed | left) & used
            n_new = int(retire.sum())
            used[retire] = False
            birth[retire] = -1
            stay = xy[used]
            found = _corners(grey, globe, n_new, stay)
            free = np.flatnonzero(~used)
            take = min(len(found), len(free))
            if take:
                dest = free[:take]
                used[dest] = True
                birth[dest] = t
                xy[dest] = found[:take]
                hist[dest, now] = found[:take]
            n_replaced[t] = take
            total[t] = int(used.sum())

        t_end = time.perf_counter()
        timing["segment"] += t1 - t0
        timing["disc"] += t2 - t1
        timing["klt"] += t_kabsch - t_klt
        timing["kabsch"] += t_replace - t_kabsch
        timing["replace"] += t_end - t_replace
        timing_n += 1

        ring_grey[now] = grey
        ring_globe[now] = globe
        done = t + 1
        if done % 300 == 0 or done == n_cap:
            elapsed = time.perf_counter() - t_run
            rate = done / elapsed
            eta = (n_cap - done) / rate if rate else float("nan")
            print(f"  frame {done}/{n_cap}  t={t_s[t]:.1f}s  "
                  f"omega {omega[t]:.3f} deg/s  "
                  f"alive {alive[t]}/{total[t]}  "
                  f"{1000 / rate:.1f} ms/frame  eta {eta / 60:.1f} min", flush=True)
            checkpoint()

    names = (
        ("segment", "segmentation and centre"),
        ("disc", f"centre ({centre}) and disc"),
        ("klt", "KLT, 2 s lookback"),
        ("kabsch", "Kabsch and projection"),
        ("replace", "replace lost points"),
    )
    total_s = sum(timing.values()) or 1.0
    timing_report = [
        {"section": label, "mean_ms": 1000.0 * timing[key] / timing_n,
         "share_pct": 100.0 * timing[key] / total_s}
        for key, label in names
    ]
    def integrate(ang_deg, om):
        out = 0.0
        if gap < done and np.isfinite(ang_deg[gap]):
            out = float(ang_deg[gap])
        if gap + 1 < done:
            out += float(np.nansum(om[gap + 1:done]) / fps)
        return out

    truth = 360.0 / period_s

    def rms(om):
        return float(np.sqrt(np.nanmean((om[gap:done] - truth) ** 2))) if done > gap else None

    # The same reading with one axis for the whole turn (needs the turn first).
    whole = rv_sum / (np.linalg.norm(rv_sum) or 1.0)
    angle_pw = np.degrees(rotvec[:done] @ whole)
    omega_pw = angle_pw / dt_s[:done]
    cum = integrate(angle, omega)
    cum_k = integrate(angle_k, omega_k)
    cum_pw = integrate(angle_pw, omega_pw)
    implied = None if cum <= 0 else 360.0 * period_s / cum
    accuracy_report = {
        "ground_truth": "one full turn, 360° in the similarity period",
        "similarity_period_s": period_s,
        "angle_deg": cum,
        "angle_error_deg": cum - 360.0,
        "implied_period_s": implied,
        "period_error_pct": None if implied is None else 100.0 * (implied - period_s) / period_s,
        "omega_mean_deg_s": float(np.nanmean(omega[gap:done])) if done > gap else None,
        "omega_truth_deg_s": truth,
        "omega_rms_error_deg_s": rms(omega),
        "kabsch_angle_deg": cum_k,
        "kabsch_angle_error_deg": cum_k - 360.0,
        "kabsch_omega_rms_error_deg_s": rms(omega_k),
        "whole_turn_projection_angle_deg": cum_pw,
        "whole_turn_projection_angle_error_deg": cum_pw - 360.0,
        "whole_turn_projection_omega_rms_error_deg_s": rms(omega_pw),
        "spin_axis_final": whole.tolist(),
        "spin_axis_drift_deg": float(np.degrees(np.nanmax(np.arccos(np.clip(
            spin[gap:done] @ whole, -1, 1))))) if done > gap else None,
        "centre_px_std": [float(np.nanstd(cx[:done])), float(np.nanstd(cy[:done]))],
        "radius_px_median": float(np.nanmedian(radius[:done])),
    }
    save_pairs = True
    checkpoint()
    _save_plot(t_s[:done], omega[:done], out_plot)
    width_name = max(len(row["section"]) for row in timing_report)
    print(f"\n{'section':<{width_name}}  mean ms   share")
    for row in timing_report:
        print(f"{row['section']:<{width_name}}  {row['mean_ms']:7.2f}  {row['share_pct']:5.1f}%")
    measured = sum(r["mean_ms"] for r in timing_report)
    print(f"{'measured total':<{width_name}}  {measured:7.2f}")
    acc = accuracy_report
    print(f"\nground truth     360.00° in {period_s:.2f} s  ({truth:.3f} °/s)")
    implied_s = "n/a" if acc["implied_period_s"] is None else f"{acc['implied_period_s']:.2f} s"
    implied_pct = "n/a" if acc["period_error_pct"] is None else f"{acc['period_error_pct']:+.2f}%"
    print(f"projection       {acc['angle_deg']:.2f}°  error {acc['angle_error_deg']:+.2f}°  "
          f"implied {implied_s}  ({implied_pct})  rate RMS {acc['omega_rms_error_deg_s']:.4f} °/s")
    print(f"  whole-turn axis {cum_pw:.2f}°  error {cum_pw - 360:+.2f}°  "
          f"rate RMS {acc['whole_turn_projection_omega_rms_error_deg_s']:.4f} °/s")
    print(f"plain Kabsch     {cum_k:.2f}°  error {cum_k - 360:+.2f}°  "
          f"rate RMS {acc['kabsch_omega_rms_error_deg_s']:.4f} °/s")
    elapsed = time.perf_counter() - t_run
    print(f"wrote {out_npz}  ({done} frames, {elapsed / 60:.1f} min)", flush=True)
    return 0


def main() -> int:
    limit = None
    camera = "calibrated"
    args = sys.argv[1:]
    if "--limit" in args:
        limit = int(args[args.index("--limit") + 1])
    if "--camera" in args:
        camera = args[args.index("--camera") + 1]
    centre = "cone"
    if "--centre" in args:
        centre = args[args.index("--centre") + 1]
    if camera not in CAMERAS:
        print(f"--camera must be one of {CAMERAS}", flush=True)
        return 2
    if centre not in CENTRES:
        print(f"--centre must be one of {CENTRES}", flush=True)
        return 2
    video = VIDEO
    if "--video" in args:
        video = args[args.index("--video") + 1]
    axis_window_s = None
    if "--axis-window" in args:
        axis_window_s = float(args[args.index("--axis-window") + 1])
    period_s = PERIOD_S
    if "--period" in args:
        period_s = float(args[args.index("--period") + 1])
    tag = ""
    if "--tag" in args:
        tag = args[args.index("--tag") + 1]
    return run(limit, camera, centre, video, axis_window_s, period_s, tag)


if __name__ == "__main__":
    sys.exit(main())
